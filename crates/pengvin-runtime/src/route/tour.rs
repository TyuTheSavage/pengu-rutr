//! SET_ENTITY_COORDS from the tick hung or crashed the title in about one call of twenty, so the engine's teleport places the player.
//! `PAUSE_CLOCK` hangs the title and is never called.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use pengvin_probe::Mutex;
use pengvin_probe::facts::{Checkpoint, RouteStep};

pub(crate) use super::cells;
use super::{Scene, World, stamp, stretch_end};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Height {
    Feet(f32),
    Air(Option<f32>),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stop {
    pub(crate) name: String,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: Height,
    pub(crate) heading: Option<f32>,
    pub(crate) dwell: Option<u32>,
}

impl Stop {
    fn at(&self) -> [f32; 3] {
        let z = match self.z {
            Height::Feet(z) => z,
            Height::Air(h) => h.unwrap_or(AIR_M),
        };
        [self.x, self.y, z]
    }

    fn radians(&self) -> f32 {
        self.heading.unwrap_or(0.0).to_radians()
    }
}

pub(super) fn number(s: &str, what: &str) -> Result<f32, String> {
    s.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{what} `{s}` is not a number"))
}

fn height(s: &str) -> Result<Height, String> {
    let s = s.trim();
    match s.strip_prefix("air") {
        Some("") => Ok(Height::Air(None)),
        Some(h) => Ok(Height::Air(Some(number(h.trim_start_matches(':'), "air height")?))),
        None => Ok(Height::Feet(number(s, "z")?)),
    }
}

fn heading(s: &str) -> Result<Option<f32>, String> {
    if s.trim() == "-" { Ok(None) } else { number(s, "heading").map(Some) }
}

pub(super) fn stop(name: &str, parts: &[&str], dwell: Option<u32>) -> Result<Stop, String> {
    Ok(Stop {
        name: name.into(),
        x: number(parts[0], "x")?,
        y: number(parts[1], "y")?,
        z: height(parts[2])?,
        heading: parts.get(3).map(|h| heading(h)).transpose()?.flatten(),
        dwell,
    })
}

fn parse_place(s: &str) -> Result<Stop, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if !(3..=4).contains(&parts.len()) {
        return Err(format!("`{s}`: want x,y,z or x,y,z,heading"));
    }
    stop("teleport", &parts, None)
}

pub(crate) fn parse_tour(text: &str) -> Result<Vec<Stop>, String> {
    let mut stops = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let words: Vec<&str> =
            line.split('#').next().unwrap_or_default().split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let at = |e: String| format!("line {}: {e}", n + 1);
        if !(4..=6).contains(&words.len()) {
            return Err(at(format!(
                "{} words; want name x y z [heading|- [dwell]]",
                words.len()
            )));
        }
        let dwell = match words.get(5) {
            None => 600,
            Some(d) => d
                .parse::<u32>()
                .map_err(|e| at(format!("dwell `{d}` is not a count of ticks: {e}")))?,
        };
        let parts = &words[1..words.len().min(5)];
        stops.push(stop(words[0], parts, Some(dwell)).map_err(at)?);
    }
    if stops.is_empty() {
        return Err("no stops".into());
    }
    Ok(stops)
}

#[derive(Debug, Clone)]
pub(crate) struct Switches {
    stops: Vec<Stop>,
    what: &'static str,
    spin: u32,
    stick: f32,
    aim: Aim,
    wheel: Option<Wheel>,
    look_down: u32,
    clock: Option<(u32, u32)>,
}

pub(super) const READY_TICKS: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aim {
    #[default]
    Off,
    Steady,
    Random,
}

pengvin_core::choices!(Aim {
    Aim::Off => "Off",
    Aim::Steady => "Steady",
    Aim::Random => "Random",
});

fn draw(stop: usize, cycle: u64, which: u64) -> u64 {
    let mut z = (stop as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ cycle.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ which;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_aim(stop: usize, aimed: u128) -> (bool, u128, f32) {
    let unit = |v: u64| (v % 10_000) as f32 / 10_000.0;
    let mut t = 0u128;
    for cycle in 0..10_000u64 {
        let on = 600 + u128::from(draw(stop, cycle, 0) % 900);
        let off = 300 + u128::from(draw(stop, cycle, 1) % 600);
        let dx = unit(draw(stop, cycle, 2)) * 0.6 - 0.3;
        // Only the turn's speed is jittered: a pitch up then back down did not come back level, so the tour drifted to the sky.
        if aimed < t + on {
            return (true, aimed - t, dx);
        }
        if aimed < t + on + off {
            return (false, 0, dx);
        }
        t += on + off;
    }
    (false, 0, 0.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wheel {
    At(f32, f32),
    Cycle,
}

pengvin_core::choices!(open Wheel {
    Wheel::Cycle => "Cycle",
});

impl fmt::Display for Wheel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::At(x, y) => write!(f, "{x},{y}"),
            Self::Cycle => f.write_str("cycle"),
        }
    }
}

impl serde::Serialize for Wheel {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Wheel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        if text == "cycle" {
            return Ok(Self::Cycle);
        }
        let xy = text.split_once(',').and_then(|(x, y)| {
            Some((x.trim().parse::<f32>().ok()?, y.trim().parse::<f32>().ok()?))
        });
        match xy {
            Some((x, y)) if (-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y) => {
                Ok(Self::At(x, y))
            }
            _ => Err(serde::de::Error::custom(format!(
                "`{text}` is not \"cycle\" or x,y from -1 to 1"
            ))),
        }
    }
}

impl Wheel {
    fn at(self, i: usize) -> (f32, f32) {
        match self {
            Wheel::At(x, y) => (x, y),
            Wheel::Cycle => {
                let a = (i % 8) as f32 * std::f32::consts::FRAC_PI_4;
                (a.sin(), a.cos())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    hour: u32,
    minute: u32,
}

pengvin_core::text!(Clock);

impl Clock {
    pub const NOON: Self = Self { hour: 12, minute: 0 };
}

impl fmt::Display for Clock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{:02}", self.hour, self.minute)
    }
}

impl serde::Serialize for Clock {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Clock {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        let (h, m) = text.split_once(':').unwrap_or((&text, "0"));
        match (h.trim().parse::<u32>(), m.trim().parse::<u32>()) {
            (Ok(hour), Ok(minute)) if hour < 24 && minute < 60 => Ok(Self { hour, minute }),
            _ => Err(serde::de::Error::custom(format!("`{text}` is not an hour, h or h:m"))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Spot {
    text: String,
    stop: Stop,
}

impl PartialEq for Spot {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl serde::Serialize for Spot {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.text)
    }
}

impl<'de> serde::Deserialize<'de> for Spot {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        let stop = parse_place(&text).map_err(serde::de::Error::custom)?;
        Ok(Self { text, stop })
    }
}

pengvin_core::bounded!(
    pub struct SpinStick(f32) = 0.7,
    stick if (-1.0..=1.0).contains(&stick),
    "a stick from -1 to 1"
);

const WHEEL_MS: u128 = 1700;
/// LB alone until `WHEEL_OPEN_MS`: the wheel opens first, so the stick is not read as a camera turn (pushed on the same tick, the camera looked up at the sky).
const WHEEL_OPEN_MS: u128 = 400;
const WHEEL_PICK_MS: u128 = 1200;
const WHEEL_LET_GO_MS: u128 = 1400;

/// The wheel's first opening of a run is slower; pointed before it opened, the stick pitched the camera up and nothing was picked.
fn wheel_lead(stop: usize) -> u128 {
    if stop == 0 { 1100 } else { 0 }
}
/// A wheel that opened late let the stick pitch the camera up at the sky for the rest of a run; the stick only turns, so the pitch is set once per stop.
const AIM_PITCH: f32 = -0.1;
const LOOK_DOWN_PITCH: f32 = -1.4;
const LOOK_LEVEL_MS: u128 = 2000;
const RELEVEL_EVERY_MS: u128 = 250;
const AIM_EVERY_MS: u128 = 500;
const FIRE_MS: u128 = 120;
pub(super) const AFTER_TICKS: u32 = 500;
const AIR_M: f32 = 200.0;
const STILL_TICKS: u32 = 60;
const ARRIVE_M: f32 = 5.0;
/// A scene's `go` that ends farther than this from its stop was pulled back by the title, as a save's late
/// spawn does after the teleport.
const PULLED_M: f32 = 50.0;
/// Placings after a pull-back before the route is lost.
const PULLED_TRIES: u8 = 3;
const TELEPORT_WAIT_MS: u128 = 60_000;
const FRAME_COUNTS_MOST_MS: u128 = 100;
const WALL_WAIT_MOST_MS: u128 = 30 * 60_000;
const TELEPORT_RETRY_TICKS: u32 = 60;
const FALL_MAX: u32 = 1800;
const FELL_THROUGH: f32 = -100.0;
const MIDDLE: f32 = 1.03;

impl Switches {
    fn plain(stops: Vec<Stop>, what: &'static str) -> Self {
        Switches {
            stops,
            what,
            spin: 0,
            stick: 0.0,
            aim: Aim::Off,
            wheel: None,
            look_down: 0,
            clock: None,
        }
    }

    pub(crate) fn sets_camera(&self) -> bool {
        self.spin > 0 || self.aim != Aim::Off || self.look_down > 0
    }

    fn pans(&self) -> bool {
        self.spin > 0 && (self.aim == Aim::Off || super::checking_view())
    }

    pub(crate) fn fixed_pan(&self, i: usize) -> bool {
        self.what == "tour" && self.pans() && self.stops.get(i).is_some_and(|stop| matches!(stop.z, Height::Feet(_)))
    }

    pub(crate) fn asked() -> Option<Switches> {
        Self::from(crate::settings::settings().script.as_ref()?)
            .map_err(|why| {
                tracing::error!("script hook: not installed: {why}");
                super::lost(why);
            })
            .ok()
            .flatten()
    }

    fn from(script: &crate::script_hook::Script) -> Result<Option<Switches>, String> {
        use super::Route;
        let (stops, what) = match &script.route {
            Route::Here => {
                let here = Stop {
                    name: "here".into(),
                    x: 0.0,
                    y: 0.0,
                    z: Height::Feet(0.0),
                    heading: None,
                    dwell: Some(0),
                };
                (vec![here], "here")
            }
            Route::Teleport(spot) => (vec![spot.stop.clone()], "teleport"),
            Route::Tour(file) => {
                let stops = file.read().and_then(|text| parse_tour(&text));
                (stops.map_err(|e| format!("{file}: {e}"))?, "tour")
            }
            Route::RushHour | Route::Downtown | Route::Flight(_) | Route::Scene(_) => {
                return Ok(None);
            }
            Route::Fly(never) => match *never {},
        };
        Ok(Some(Switches {
            spin: if what == "teleport" { 0 } else { script.spin },
            look_down: script.look_down,
            stick: script.spin_stick.get(),
            aim: script.aim,
            wheel: script.weapon_wheel,
            clock: script.clock.map(|clock| (clock.hour, clock.minute)),
            ..Switches::plain(stops, what)
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Patience {
    last: u128,
    wall: u128,
    spent: u128,
    frames: u32,
}

impl Patience {
    fn new(now: u128) -> Self {
        Patience { last: now, wall: 0, spent: 0, frames: 0 }
    }

    fn tick(&mut self, now: u128) {
        let took = now.saturating_sub(self.last);
        self.last = now;
        self.wall += took;
        self.spent += took.min(FRAME_COUNTS_MOST_MS);
        self.frames += 1;
    }

    fn lasts(&self, most: u128, wall_most: u128) -> bool {
        self.spent < most && self.wall < wall_most
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Trip {
    stop: usize,
    waited: u32,
    begun: bool,
    recovered: bool,
    asked: u32,
    patience: Patience,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fall {
    stop: usize,
    waited: u32,
    last: f32,
    still: u32,
    from: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    Wait,
    Place(usize),
    Teleport(Trip),
    Fall(Fall),
    /// Arrived; standing still until the place has loaded, so the spin draws a loaded place.
    Load(usize),
    Dwell(usize, u32),
    Done,
}

/// The wait for gameplay ends the route this long after it began, or after the last shader the title waited for.
const OPENING_STUCK_MS: u128 = 240_000;
/// New shaders make that wait longer until this long after it began.
const OPENING_MOST_MS: u128 = 900_000;

#[derive(Default)]
pub(crate) struct Opening {
    visible_since: Option<u128>,
    waiting: Option<&'static str>,
    waited_for: Vec<&'static str>,
    patience: Option<Patience>,
    shaders: Option<[u64; 2]>,
}

impl Opening {
    pub(super) fn reset(&mut self) {
        self.visible_since = None;
    }

    pub(super) fn ready(
        &mut self,
        waiting: Option<&'static str>,
        shaders: u64,
        now: u128,
    ) -> Result<bool, String> {
        let patience = self.patience.get_or_insert_with(|| Patience::new(now));
        patience.tick(now);
        if let Some(reason) = waiting.filter(|reason| !self.waited_for.contains(reason)) {
            self.waited_for.push(reason);
            patience.spent = 0;
        }
        let [first, last] = self.shaders.get_or_insert([shaders; 2]);
        if shaders > *last {
            *last = shaders;
            if patience.wall < OPENING_MOST_MS {
                patience.spent = 0;
            }
        }
        if !patience.lasts(OPENING_STUCK_MS, WALL_WAIT_MOST_MS) {
            let reason = waiting.unwrap_or("a stable gameplay camera");
            let built = *last - *first;
            return Err(format!(
                "Timed out waiting for {reason} after {} frames in {} s, in which {built} shaders the title waited for became ready",
                patience.frames,
                patience.wall / 1000
            ));
        }
        if let Some(reason) = waiting {
            if self.waiting != waiting {
                tracing::info!("script route: waiting for {reason}");
            }
            self.waiting = waiting;
            self.reset();
            return Ok(false);
        }
        self.waiting = None;
        Ok(now.saturating_sub(*self.visible_since.get_or_insert(now)) >= 3000)
    }
}

#[derive(Default)]
pub(super) struct Ready {
    ticks: u32,
    opening: Opening,
}

impl Ready {
    pub(super) fn up() -> Self {
        Ready { ticks: READY_TICKS, opening: Opening::default() }
    }

    pub(super) fn tick(&mut self, what: &str, frame: u32, ped_exists: bool) -> bool {
        if !ped_exists {
            if self.ticks >= READY_TICKS {
                tracing::info!(
                    "script {what}: the player ped is gone, {}; waiting for it again",
                    stamp(frame)
                );
            }
            self.opening.reset();
            self.ticks = 0;
            return false;
        }
        self.ticks = self.ticks.saturating_add(1);
        if self.ticks == READY_TICKS {
            tracing::info!("script {what}: the player ped is up, {}", stamp(frame));
        }
        self.ticks >= READY_TICKS
    }

    // Loading can return the player to spawn after a successful teleport. Standalone
    // routes check at the end of warmup, while measured views wait before counting ticks.
    pub(super) fn opened(&mut self, world: &dyn World, now: u128, placing: bool) -> Result<bool, String> {
        if !placing && !super::checking_view() {
            return Ok(true);
        }
        self.opening.ready(world.scene_wait(), world.title_shaders(), now)
    }
}

pub(crate) struct Machine {
    sw: Switches,
    ms: fn() -> u128,
    us: fn() -> u64,
    ready: Ready,
    ticks: u64,
    phase: Phase,
    clock_set: bool,
    spin_from: Option<u128>,
    spin_turn: u32,
    aim_down: bool,
    leveled: bool,
    looked_down: bool,
    relevels: u128,
    pan: Option<Pan>,
    load: Option<Load>,
    loading_ms: u128,
    replacing: bool,
    /// Placings made after the title pulled a scene's player back.
    pulled: u8,
    cost: Cost,
    /// Whether the last stop's leaving ends the route; a scene's step does not.
    ends: bool,
}

static MACHINE: Mutex<Option<Machine>> = Mutex::new(None);

static STICK: AtomicU32 = AtomicU32::new(0);
static TOURING: AtomicBool = AtomicBool::new(false);
static STICK_Y: AtomicU32 = AtomicU32::new(0);
static LEFT_TRIGGER: AtomicU32 = AtomicU32::new(0);
/// The aim presses a route has made so far.
pub(crate) static AIM_PRESSES: AtomicU64 = AtomicU64::new(0);
static RIGHT_TRIGGER: AtomicU32 = AtomicU32::new(0);
static LEFT_SHOULDER: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TourPad {
    pub right_x: f32,
    pub right_y: f32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_shoulder: bool,
}

pub fn tour_stick() -> Option<f32> {
    tour_pad().map(|p| p.right_x)
}

pub fn tour_pad() -> Option<TourPad> {
    let bits = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Relaxed));
    TOURING.load(Ordering::Relaxed).then(|| TourPad {
        right_x: bits(&STICK),
        right_y: bits(&STICK_Y),
        left_trigger: bits(&LEFT_TRIGGER),
        right_trigger: bits(&RIGHT_TRIGGER),
        left_shoulder: LEFT_SHOULDER.load(Ordering::Relaxed),
    })
}

fn hold(axis: &AtomicU32, value: f32) {
    axis.store(value.to_bits(), Ordering::Relaxed);
}

fn release_pad() {
    for axis in [&STICK, &STICK_Y, &LEFT_TRIGGER, &RIGHT_TRIGGER] {
        hold(axis, 0.0);
    }
    LEFT_SHOULDER.store(false, Ordering::Relaxed);
}

pub(crate) fn start(sw: Switches) {
    crate::script_hook::process_ms();
    let stops: Vec<String> = sw.stops.iter().map(|s| s.name.clone()).collect();
    tracing::info!(
        "script {}: {} stop(s) [{}] from {AFTER_TICKS} ticks after the player ped is up for {READY_TICKS}",
        sw.what,
        stops.len(),
        stops.join(", "),
    );
    TOURING.store(matches!(sw.what, "tour" | "here") && sw.spin > 0, Ordering::Relaxed);
    *MACHINE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Machine::new(sw));
}

pub(crate) fn wants_chain() -> bool {
    MACHINE.try_lock().is_ok_and(|m| {
        m.as_ref().is_some_and(|m| {
            matches!(m.phase, Phase::Place(_))
                || (m.phase == Phase::Wait && !m.sw.stops.is_empty())
        })
    })
}

pub(crate) fn tick(frame: u32, ped_exists: bool, world: &dyn World) {
    let Ok(mut machine) = MACHINE.try_lock() else {
        return;
    };
    if let Some(m) = machine.as_mut() {
        m.tick(frame, ped_exists, world);
    }
}

/// One turn of the camera at the default stick, without a stall.
pub const SPIN_TURN_MS: u32 = 11_300;
/// A frame longer than this pans the camera no further than one this long: after a stall the pan carries on from where it was, it does not jump ahead.
const PAN_STEP_MOST_US: u64 = 50_000;
/// Before a stop's spin the player stands still until the place has loaded: collision around the player, and
/// fewer than `LOAD_QUIET_UNSHOWN` reads of texture memory not yet shown in a `LOAD_WINDOW_MS` window;
/// never less than `LOAD_LEAST_MS`, never more than `LOAD_MOST_MS` with a frame counting at most
/// `FRAME_COUNTS_MOST_MS`, nor than `LOAD_WALL_MOST_MS` on the clock over all the placings of a stop.
const LOAD_LEAST_MS: u128 = 2_000;
const LOAD_MOST_MS: u128 = 20_000;
const LOAD_WALL_MOST_MS: u128 = 120_000;
const LOAD_WINDOW_MS: u128 = 1_000;
const LOAD_QUIET_UNSHOWN: u64 = 100;

/// The camera's pan through a stop's spin, set from the tour each frame. The stick turned the camera only on frames
/// the title drew, so a stop that stalled ended short of its turn; the pan always turns as far as the stick would have
/// without a stall, at the stick's speed, and a stall only delays it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pan {
    /// Radians a microsecond, signed as the stick.
    rate: f64,
    /// Radians to turn.
    goal: f64,
    turned: f64,
    last_us: u64,
    started_us: u64,
    frames: u32,
    step_most_us: u64,
}

impl Pan {
    /// As far and as fast as the stick at `stick` turned the camera in `spin_ms` without a stall.
    fn new(stick: f32, spin_ms: u32, now_us: u64) -> Self {
        let per_us = std::f64::consts::TAU / (f64::from(SPIN_TURN_MS) * 1000.0);
        let rate = per_us * f64::from(stick) / f64::from(SpinStick::default().get());
        Pan {
            rate,
            goal: rate.abs() * f64::from(spin_ms) * 1000.0,
            turned: 0.0,
            last_us: now_us,
            started_us: now_us,
            frames: 0,
            step_most_us: 0,
        }
    }

    fn done(&self) -> bool {
        self.turned >= self.goal
    }

    /// Moves the pan on to `now_us` and gives the camera's heading relative to the player, radians in (-pi, pi].
    fn step(&mut self, now_us: u64) -> f32 {
        let since = now_us.saturating_sub(self.last_us);
        self.last_us = now_us;
        self.frames += 1;
        self.step_most_us = self.step_most_us.max(since);
        self.turned =
            (self.turned + self.rate.abs() * since.min(PAN_STEP_MOST_US) as f64).min(self.goal);
        self.heading()
    }

    /// Headings turn counter-clockwise; the stick pushed right turned the camera clockwise.
    fn heading(&self) -> f32 {
        use std::f64::consts::{PI, TAU};
        let a = (-self.rate.signum() * self.turned).rem_euclid(TAU);
        (if a > PI { a - TAU } else { a }) as f32
    }

    /// How far the pan has come, in the stick's milliseconds, for the spin's turn lines.
    fn as_ms(&self) -> u128 {
        if self.rate == 0.0 {
            return 0;
        }
        (self.turned / self.rate.abs() / 1000.0).round() as u128
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loaded {
    Waiting,
    Ready,
    TimedOut,
}

/// The wait at a stop for the place to load.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Load {
    from_ms: u128,
    window_ms: u128,
    window_unshown: Option<u64>,
    /// Reads of unshown texture memory in the last closed window.
    last: Option<u64>,
    windows: u32,
    patience: Patience,
}

impl Load {
    fn new(now_ms: u128, unshown: Option<u64>) -> Self {
        Load {
            from_ms: now_ms,
            window_ms: now_ms,
            window_unshown: unshown,
            last: None,
            windows: 0,
            patience: Patience::new(now_ms),
        }
    }

    fn lasts(&self) -> bool {
        self.patience.lasts(LOAD_MOST_MS, LOAD_WALL_MOST_MS)
    }

    /// One frame of the wait. Gives the reads of the window that closed on this frame (`Some(None)` when the
    /// count is unknown), and whether the place has loaded. Without the count, collision and the least wait decide.
    fn tick(
        &mut self,
        now_ms: u128,
        unshown: Option<u64>,
        collision: bool,
    ) -> (Option<Option<u64>>, Loaded) {
        self.patience.tick(now_ms);
        let mut closed = None;
        if now_ms.saturating_sub(self.window_ms) >= LOAD_WINDOW_MS {
            let reads = unshown.zip(self.window_unshown).map(|(now, was)| now.saturating_sub(was));
            closed = Some(reads);
            self.last = reads;
            self.windows += 1;
            self.window_ms = now_ms;
            self.window_unshown = unshown;
        }
        let quiet = unshown.is_none()
            || (self.windows > 0 && self.last.is_some_and(|n| n < LOAD_QUIET_UNSHOWN));
        let waited = now_ms.saturating_sub(self.from_ms);
        let verdict = if waited >= LOAD_LEAST_MS && collision && quiet {
            Loaded::Ready
        } else if !self.lasts() {
            Loaded::TimedOut
        } else {
            Loaded::Waiting
        };
        (closed, verdict)
    }
}

/// The time of the tour's own calls into the title over a stop's wait and spin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Cost {
    total_us: u64,
    most_us: u64,
    calls: u32,
}

pub(super) fn checkpoint(stop: usize, name: &str, step: RouteStep) {
    if step != RouteStep::Left {
        pengvin_probe::name(u32::from(Checkpoint::CODE), stop as u64, name);
    }
    pengvin_probe::emit!(Checkpoint { id: stop as u64, step });
}

fn at(p: [f32; 3]) -> String {
    format!("x={:.3} y={:.3} z={:.3}", p[0], p[1], p[2])
}

fn count(reads: Option<u64>) -> String {
    reads.map_or_else(|| "?".to_owned(), |n| n.to_string())
}

/// Where a scene's `go` ended once its place loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ended {
    There,
    /// Pulled back by the title: place again.
    Again,
    /// Pulled back on every placing: the route is lost.
    Lost,
}

/// Judges a finished `go` at `p` against its stop; `pulled` counts the placings already made after pull-backs.
fn ended_at(stop: &Stop, p: [f32; 3], pulled: &mut u8) -> Ended {
    if (p[0] - stop.x).hypot(p[1] - stop.y) <= PULLED_M {
        Ended::There
    } else if *pulled < PULLED_TRIES {
        *pulled += 1;
        Ended::Again
    } else {
        Ended::Lost
    }
}

impl Machine {
    pub(crate) fn new(sw: Switches) -> Machine {
        Machine {
            sw,
            ms: crate::script_hook::process_ms,
            us: || crate::script_hook::process_us() as u64,
            ready: Ready::default(),
            ticks: 0,
            phase: Phase::Wait,
            clock_set: false,
            spin_from: None,
            spin_turn: 0,
            aim_down: false,
            leveled: false,
            looked_down: false,
            relevels: 0,
            pan: None,
            load: None,
            loading_ms: 0,
            replacing: false,
            pulled: 0,
            cost: Cost::default(),
            ends: true,
        }
    }

    /// One `go` of a scene: the player placed at once (the scene waited for the world), the clock left to the
    /// scene, and done once the place has loaded, without ending the route. `ms` is the scene's clock.
    pub(crate) fn go(stop: Stop, ms: fn() -> u128) -> Machine {
        let sw = Switches::plain(vec![Stop { dwell: Some(0), ..stop }], "scene");
        Machine {
            ready: Ready::up(),
            phase: Phase::Place(0),
            clock_set: true,
            ends: false,
            ms,
            ..Machine::new(sw)
        }
    }

    /// Arrived and loaded, or lost on the way (the route then says so).
    pub(crate) fn finished(&self) -> bool {
        self.phase == Phase::Done
    }

    fn label(&self, stop: usize) -> String {
        let name = &self.sw.stops[stop].name;
        match self.sw.what {
            "teleport" => "script teleport:".into(),
            "scene" => format!("script scene: go {name}:"),
            _ => format!("script tour: stop {}/{} {name}:", stop + 1, self.sw.stops.len()),
        }
    }

    fn say(&self, stop: usize, frame: u32, what: fmt::Arguments<'_>) {
        tracing::info!("{} {what}, {}", self.label(stop), stamp(frame));
    }

    fn warn(&self, stop: usize, frame: u32, what: fmt::Arguments<'_>) {
        tracing::warn!("{} {what}, {}", self.label(stop), stamp(frame));
    }

    fn lose(&mut self, why: impl fmt::Display) {
        self.phase = Phase::Done;
        super::lost(why);
    }

    fn stays(&self, stop: usize) -> String {
        self.sw.stops[stop].dwell.map_or_else(|| "stays".to_owned(), |d| format!("stays {d} ticks"))
    }

    /// Runs one of the tour's own calls into the title and counts its time, for the stop's line of added work.
    fn timed<R>(&mut self, call: impl FnOnce() -> R) -> R {
        let from = (self.us)();
        let r = call();
        let took = (self.us)().saturating_sub(from);
        self.cost.total_us += took;
        self.cost.most_us = self.cost.most_us.max(took);
        self.cost.calls += 1;
        r
    }

    fn set_clock_once(&mut self, frame: u32, world: &dyn World) {
        if std::mem::replace(&mut self.clock_set, true) {
            return;
        }
        let what = self.sw.what;
        let (h, m) = world.clock();
        if let Some((sh, sm)) = self.sw.clock {
            world.set_clock(sh, sm);
            let (nh, nm) = world.clock();
            tracing::info!(
                "script {what}: clock was {h:02}:{m:02} at the first arrival; set to {sh:02}:{sm:02}, reads {nh:02}:{nm:02}, {}",
                stamp(frame)
            );
        } else {
            tracing::info!(
                "script {what}: clock {h:02}:{m:02} at the first arrival, {}",
                stamp(frame)
            );
        }
    }

    fn pan_camera(&mut self, world: &dyn World, i: usize, heading: f32, rate: f32) {
        let origin = self.sw.stops[i].radians();
        self.timed(|| {
            let relative = if super::checking_view() {
                use std::f32::consts::{PI, TAU};
                (origin + heading - world.heading(world.player()) + PI).rem_euclid(TAU) - PI
            } else {
                heading
            };
            world.cam_relative(relative, AIM_PITCH, rate);
        });
    }

    fn aligned(&self, world: &dyn World, i: usize) -> bool {
        let (sin, cos) = self.sw.stops[i].radians().sin_cos();
        let (up, level) = AIM_PITCH.sin_cos();
        world.camera_forward().is_some_and(|[x, y, z]| {
            level * (cos * y - sin * x) + up * z >= 5f32.to_radians().cos()
        })
    }

    fn check_pan(&mut self, i: usize, p: [f32; 3]) -> bool {
        let stop = &self.sw.stops[i];
        if !self.sw.fixed_pan(i) || (p[0] - stop.x).hypot(p[1] - stop.y) <= ARRIVE_M {
            return true;
        }
        release_pad();
        self.pan = None;
        self.spin_from = None;
        if self.replacing {
            TOURING.store(false, Ordering::Relaxed);
            let why = format!("{} the player moved away to {}", self.label(i), at(p));
            self.lose(why);
        } else {
            tracing::info!("{} the player moved to {}; placing again", self.label(i), at(p));
            self.replacing = true;
            self.phase = Phase::Place(i);
        }
        false
    }

    fn advance_spin_turns(&mut self, stop: usize, frame: u32, spin_ms: u128) {
        let total = self.sw.spin / SPIN_TURN_MS;
        if total == 0 {
            return;
        }
        if self.spin_turn == 0 {
            self.spin_turn = 1;
            self.say(stop, frame, format_args!("spin turn 1/{total}"));
        }
        while self.spin_turn <= total
            && spin_ms >= u128::from(self.spin_turn) * u128::from(SPIN_TURN_MS)
        {
            let done = self.spin_turn;
            self.say(stop, frame, format_args!("spin turn {done}/{total} done"));
            self.spin_turn += 1;
            if done < total {
                self.say(stop, frame, format_args!("spin turn {}/{total}", done + 1));
            }
        }
    }

    pub(crate) fn tick(&mut self, frame: u32, ped_exists: bool, world: &dyn World) {
        if !self.ready.tick(self.sw.what, frame, ped_exists) {
            return;
        }
        if self.phase == Phase::Wait {
            let placing = self.ticks + 1 == u64::from(AFTER_TICKS) && self.sw.fixed_pan(0);
            match self.ready.opened(world, (self.ms)(), placing) {
                Ok(true) => {}
                Ok(false) => return,
                Err(reason) => {
                    self.lose(reason);
                    return;
                }
            }
        }
        self.ticks += 1;
        self.step(frame, world);
    }

    fn step(&mut self, frame: u32, world: &dyn World) {
        match self.phase {
            Phase::Wait => {
                if self.sw.stops.is_empty() || self.ticks < u64::from(AFTER_TICKS) {
                    return;
                }
                world.max_wanted_level(0);
                tracing::info!(
                    "script {}: before the first stop: maximum wanted level 0, {}",
                    self.sw.what,
                    stamp(frame)
                );
                self.phase = if self.sw.what == "here" { Phase::Load(0) } else { Phase::Place(0) };
                self.step(frame, world);
            }
            Phase::Place(i) => self.place(frame, world, i),
            Phase::Teleport(trip) => self.teleport(frame, world, trip),
            Phase::Fall(fall) => self.fall(frame, world, fall),
            Phase::Load(i) => self.load(frame, world, i),
            Phase::Dwell(i, waited) => self.dwell(frame, world, i, waited + 1),
            Phase::Done => {}
        }
    }

    fn place(&mut self, frame: u32, world: &dyn World, i: usize) {
        let stop = &self.sw.stops[i];
        checkpoint(i, &stop.name, RouteStep::Going);
        self.say(i, frame, format_args!("placing; title chain {}", crate::script_hook::chain()));
        let ped = world.player();
        let place = stop.at();
        world.invincible(ped, true);
        world.start_teleport(place, stop.radians());
        let heading = stop.heading;
        self.say(i, frame, format_args!("teleport started to {} heading={heading:?}", at(place)));
        self.phase = Phase::Teleport(Trip {
            stop: i,
            waited: 0,
            begun: false,
            recovered: false,
            asked: 0,
            patience: Patience::new((self.ms)()),
        });
    }

    fn teleport(&mut self, frame: u32, world: &dyn World, mut trip: Trip) {
        let i = trip.stop;
        trip.waited += 1;
        trip.patience.tick((self.ms)());
        let active = world.teleport_active();
        trip.begun |= active;
        let asked = self.sw.stops[i].at();
        let p = world.coords(world.player());
        let away = (p[0] - asked[0]).hypot(p[1] - asked[1]);
        self.phase = Phase::Teleport(trip);
        let waited = trip.waited;
        if waited < 3 {
            return;
        }
        let elapsed = trip.patience.wall;
        let waiting = trip.patience.lasts(TELEPORT_WAIT_MS, WALL_WAIT_MOST_MS);
        let there = away <= ARRIVE_M;
        // Under way, the player is at the place for a few ticks and then put back, so a place reached meanwhile is not an arrival.
        if active && waiting {
            if !there && !trip.recovered && trip.patience.spent >= TELEPORT_WAIT_MS / 2 {
                world.stop_teleport();
                world.request_collision(asked);
                let asked = waited.saturating_sub(TELEPORT_RETRY_TICKS);
                self.phase = Phase::Teleport(Trip { recovered: true, asked, ..trip });
            }
            return;
        }
        if there {
            let why = if active {
                world.stop_teleport();
                "still active: stopped"
            } else if trip.begun {
                "the engine's teleport ended"
            } else {
                "it never began"
            };
            let done = world.teleport_done();
            let z = self.sw.stops[i].z;
            self.phase = match z {
                Height::Feet(_) => {
                    let stays = self.stays(i);
                    self.say(i, frame, format_args!(
                        "arrived after {waited} ticks ({why}; update says done {done}) at {}; {stays}",
                        at(p)
                    ));
                    Phase::Load(i)
                }
                Height::Air(h) => {
                    self.say(i, frame, format_args!(
                        "let go after {waited} ticks ({why}) at {}",
                        at(p)
                    ));
                    let from = h.unwrap_or(AIR_M);
                    Phase::Fall(Fall { stop: i, waited: 0, last: p[2], still: 0, from })
                }
            };
            return;
        }
        if waiting {
            if waited - trip.asked >= TELEPORT_RETRY_TICKS {
                let how = if trip.begun { "the engine's teleport ended away" } else { "it never began" };
                self.warn(i, frame, format_args!(
                    "not at the stop after {waited} ticks ({how}): at {} asked {}; asking the engine's teleport again",
                    at(p),
                    at(asked)
                ));
                world.request_collision(asked);
                world.start_teleport(asked, self.sw.stops[i].radians());
                self.phase = Phase::Teleport(Trip { asked: waited, ..trip });
            }
            return;
        }
        if active {
            world.stop_teleport();
        }
        let how = if trip.begun { "it began and ended away" } else { "it never began" };
        self.warn(i, frame, format_args!(
            "did not arrive after {waited} ticks, {elapsed} ms ({how}): at {} asked {}; the tour stops here, did not arrive",
            at(p),
            at(asked)
        ));
        let state = if active {
            "still moving"
        } else if trip.begun {
            "stopped short"
        } else {
            "never started"
        };
        let name = &self.sw.stops[i].name;
        let why = format!("Stop {} {name}: {state} after {elapsed} ms, {away:.1} m from target", i + 1);
        self.lose(why);
    }

    fn fall(&mut self, frame: u32, world: &dyn World, fall: Fall) {
        let Fall { stop: i, from, .. } = fall;
        let waited = fall.waited + 1;
        let p = world.coords(world.player());
        let still = if (p[2] - fall.last).abs() < 0.02 { fall.still + 1 } else { 0 };
        self.phase = Phase::Fall(Fall { waited, last: p[2], still, ..fall });
        if still >= STILL_TICKS && p[2] > from - 2.0 {
            self.warn(i, frame, format_args!(
                "HELD in the air at {} for {still} ticks (no world under it?); on to the next stop",
                at(p)
            ));
            self.phase = Phase::Dwell(i, 1);
            return;
        }
        if waited.is_multiple_of(30) {
            world.request_collision(p);
        }
        let ended = if still >= STILL_TICKS {
            format!(
                "settled after {waited} ticks at {} (feet about z={:.3} if standing)",
                at(p),
                p[2] - MIDDLE
            )
        } else if p[2] < FELL_THROUGH {
            format!("FELL THROUGH: at {} after {waited} ticks", at(p))
        } else if waited >= FALL_MAX {
            format!("NOT settled after {waited} ticks, at {}", at(p))
        } else {
            return;
        };
        self.say(i, frame, format_args!("{ended}; {}", self.stays(i)));
        self.phase = Phase::Load(i);
    }

    fn load(&mut self, frame: u32, world: &dyn World, i: usize) {
        let now = (self.ms)();
        let Some(mut load) = self.load else {
            self.set_clock_once(frame, world);
            self.cost = Cost::default();
            if self.sw.pans() {
                self.pan_camera(world, i, 0.0, 0.0);
            }
            let unshown = self.timed(|| world.unshown());
            let mut load = Load::new(now, unshown);
            load.patience.wall = self.loading_ms;
            self.load = Some(load);
            self.say(i, frame, format_args!(
                "waits for the place to load: collision, under {LOAD_QUIET_UNSHOWN} reads of unshown texture memory in {LOAD_WINDOW_MS} ms, \
                 {LOAD_LEAST_MS} to {LOAD_MOST_MS} ms (a frame counts at most {FRAME_COUNTS_MOST_MS} ms), at most {LOAD_WALL_MOST_MS} ms on the clock"
            ));
            return;
        };
        let align = self.sw.pans() && super::checking_view();
        if align {
            self.pan_camera(world, i, 0.0, 1.0);
        }
        let collision = self.timed(|| world.collision_loaded(world.player()));
        let unshown = self.timed(|| world.unshown());
        let (closed, verdict) = load.tick(now, unshown, collision);
        let collision = if collision { "loaded" } else { "not loaded" };
        if let Some(reads) = closed {
            self.say(i, frame, format_args!(
                "loading: {} reads of unshown texture memory in the last window, collision {collision}",
                count(reads)
            ));
        }
        self.load = Some(load);
        let done = match verdict {
            Loaded::Waiting => return,
            Loaded::Ready => "loaded",
            Loaded::TimedOut => "NOT loaded",
        };
        if align && !self.aligned(world, i) {
            if now.saturating_sub(load.from_ms) >= LOAD_MOST_MS && !load.lasts() {
                release_pad();
                let why = format!("{} the camera did not align before the turn", self.label(i));
                self.lose(why);
            }
            return;
        }
        self.say(i, frame, format_args!(
            "{done} after {} ms over {} frames (collision {collision}, last window {} reads of unshown texture memory)",
            now.saturating_sub(load.from_ms),
            load.patience.frames,
            count(load.last)
        ));
        self.load = None;
        self.loading_ms = load.patience.wall;
        if self.sw.fixed_pan(i) && !self.check_pan(i, world.coords(world.player())) {
            return;
        }
        super::marker();
        checkpoint(i, &self.sw.stops[i].name, RouteStep::Arrived);
        self.phase = Phase::Dwell(i, 0);
    }

    fn start_spin(&mut self, frame: u32, i: usize, wheel_ms: u128, look_ms: u128) {
        self.pan = None;
        self.spin_from = Some((self.ms)());
        self.spin_turn = 0;
        self.aim_down = false;
        self.leveled = false;
        self.looked_down = false;
        self.relevels = 0;
        let how = if self.sw.pans() {
            "pans the camera as the right stick at"
        } else {
            "holds the right stick at"
        };
        let wheel = self.sw.wheel.map_or(String::new(), |w| {
            let (x, y) = w.at(i);
            format!(" after {wheel_ms} ms on the weapon wheel at ({x:.2}, {y:.2})")
        });
        let look = if look_ms > 0 {
            format!(" and {look_ms} ms looking at the ground, {LOOK_LEVEL_MS} ms level")
        } else {
            String::new()
        };
        let aim = match self.sw.aim {
            Aim::Off => "",
            Aim::Steady => ", aiming and firing",
            Aim::Random => ", aiming and firing on and off",
        };
        let (stick, spin) = (self.sw.stick, self.sw.spin);
        self.say(i, frame, format_args!("{how} {stick} for {spin} ms{wheel}{look}{aim}"));
    }

    fn dwell(&mut self, frame: u32, world: &dyn World, i: usize, waited: u32) {
        self.phase = Phase::Dwell(i, waited);
        if self.sw.fixed_pan(i) && waited.is_multiple_of(60) && self.spin_from.is_some() {
            let p = self.timed(|| world.coords(world.player()));
            if !self.check_pan(i, p) {
                return;
            }
        }
        let wheel_ms = if self.sw.wheel.is_none() { 0 } else { wheel_lead(i) + WHEEL_MS };
        let look_ms = u128::from(self.sw.look_down);
        let look_all = if look_ms > 0 { look_ms + LOOK_LEVEL_MS } else { 0 };
        if waited == 1 && (self.sw.spin > 0 || look_ms > 0) {
            self.start_spin(frame, i, wheel_ms, look_ms);
        }
        let elapsed = self.spin_from.map(|from| (self.ms)().saturating_sub(from));
        let pans = self.sw.pans();
        let spinning = elapsed.is_some_and(|e| {
            if e < wheel_ms + look_all || !pans {
                e < wheel_ms + look_all + u128::from(self.sw.spin)
            } else {
                !self.pan.is_some_and(|p| p.done())
            }
        });
        if super::checking_view()
            && self.sw.what == "tour"
            && self.sw.spin > 0
            && let Some(e) = elapsed
        {
            let fraction = self.pan.filter(|p| p.goal > 0.0).map_or_else(
                || {
                    let spun = e.saturating_sub(wheel_ms + look_all) as f64;
                    (spun / f64::from(self.sw.spin)).min(1.0)
                },
                |p| p.turned / p.goal,
            );
            let part = ((i as f64 + fraction) * 1000.0 / self.sw.stops.len() as f64) as u32;
            let scene = if self.sw.aim == Aim::Off { Scene::Spin } else { Scene::Aim };
            let boundary = self.sw.stops.len() <= 50 && (waited == 1 || !spinning);
            if (super::advance(part) || boundary)
                && let Err(reason) = world.observe(scene)
            {
                release_pad();
                self.lose(reason);
                return;
            }
        }
        if let Some(e) = elapsed.filter(|_| spinning) {
            if e < wheel_ms {
                let (x, y) = self.sw.wheel.map_or((0.0, 0.0), |w| w.at(i));
                let step = e.saturating_sub(wheel_lead(i));
                let pointing =
                    e >= wheel_lead(i) && (WHEEL_OPEN_MS..WHEEL_LET_GO_MS).contains(&step);
                LEFT_SHOULDER.store(step < WHEEL_PICK_MS, Ordering::Relaxed);
                hold(&STICK, if pointing { x } else { 0.0 });
                hold(&STICK_Y, if pointing { y } else { 0.0 });
            } else if e < wheel_ms + look_ms {
                release_pad();
                if !self.looked_down {
                    self.looked_down = true;
                    world.cam_relative(0.0, LOOK_DOWN_PITCH, 0.0);
                    self.say(i, frame, format_args!("looks at the ground for {look_ms} ms"));
                }
            } else if e < wheel_ms + look_all {
                if !self.leveled {
                    self.leveled = true;
                    self.say(i, frame, format_args!("looks straight again"));
                }
                let due = (e - wheel_ms - look_ms) / RELEVEL_EVERY_MS + 1;
                if self.relevels < due {
                    self.relevels = due;
                    world.cam_relative(0.0, AIM_PITCH, 0.0);
                }
            } else {
                self.spin(frame, world, i, e - wheel_ms - look_all, pans);
            }
        }
        if !spinning && self.spin_from.take().is_some() {
            self.advance_spin_turns(i, frame, u128::from(self.sw.spin));
            if let Some(pan) = self.pan.take() {
                let Cost { total_us, most_us, calls } = self.cost;
                self.say(i, frame, format_args!(
                    "pan: {:.1} degrees in {} ms over {} frames, longest frame {} ms (a frame counts at most {} ms); \
                     added work {total_us} us in {calls} calls, most {most_us} us in one",
                    pan.turned.to_degrees(),
                    ((self.us)().saturating_sub(pan.started_us)) / 1000,
                    pan.frames,
                    pan.step_most_us / 1000,
                    PAN_STEP_MOST_US / 1000,
                ));
            }
            if self.sw.spin > 0 {
                self.say(i, frame, format_args!("spin ended"));
            }
            if self.looked_down && !self.leveled {
                self.leveled = true;
                world.cam_relative(0.0, AIM_PITCH, 0.0);
                self.say(i, frame, format_args!("looks straight again"));
            }
            release_pad();
        }
        let Some(dwell) = self.sw.stops[i].dwell else {
            if waited.is_multiple_of(1800) {
                let p = world.coords(world.player());
                self.say(i, frame, format_args!("still at {} after {waited} ticks", at(p)));
            }
            return;
        };
        if waited < dwell || spinning {
            return;
        }
        let p = world.coords(world.player());
        if !self.ends {
            match ended_at(&self.sw.stops[i], p, &mut self.pulled) {
                Ended::There => {
                    self.say(i, frame, format_args!("there at {}", at(p)));
                    self.phase = Phase::Done;
                }
                Ended::Again => {
                    self.say(i, frame, format_args!(
                        "the title pulled the player back to {}; placing again ({}/{PULLED_TRIES})", at(p), self.pulled
                    ));
                    self.phase = Phase::Place(i);
                }
                Ended::Lost => {
                    self.phase = Phase::Done;
                    crate::route::lost(format_args!(
                        "{} the title pulled the player back to {} after {PULLED_TRIES} retries", self.label(i), at(p)
                    ));
                }
            }
            return;
        }
        stretch_end();
        self.say(i, frame, format_args!("leaves at {}", at(p)));
        if !self.check_pan(i, p) {
            return;
        }
        self.replacing = false;
        self.loading_ms = 0;
        checkpoint(i, &self.sw.stops[i].name, RouteStep::Left);
        self.phase = if i + 1 < self.sw.stops.len() {
            Phase::Place(i + 1)
        } else {
            tracing::info!("script {}: done, {}", self.sw.what, stamp(frame));
            release_pad();
            TOURING.store(false, Ordering::Relaxed);
            super::ended(super::End::Done);
            Phase::Done
        };
    }

    fn spin(&mut self, frame: u32, world: &dyn World, i: usize, held_ms: u128, pans: bool) {
        LEFT_SHOULDER.store(false, Ordering::Relaxed);
        hold(&STICK_Y, 0.0);
        let spin_ms = if pans {
            let now = (self.us)();
            let (stick, spin) = (self.sw.stick, self.sw.spin);
            let pan = self.pan.get_or_insert_with(|| Pan::new(stick, spin, now));
            let elapsed_ms = u128::from(now.saturating_sub(pan.started_us) / 1000);
            let (input, blend) = if super::checking_view() && self.sw.aim == Aim::Off {
                (stick, 0.01)
            } else if stick != 0.0 && super::camera_nudge_due(elapsed_ms) {
                (0.5 * stick.signum(), 1.0)
            } else {
                (0.0, 1.0)
            };
            hold(&STICK, input);
            let heading = pan.step(now);
            let spin_ms = pan.as_ms();
            self.pan_camera(world, i, heading, blend);
            spin_ms
        } else {
            hold(&STICK, self.sw.stick);
            held_ms
        };
        self.advance_spin_turns(i, frame, spin_ms);
        if self.sw.aim == Aim::Off {
            return;
        }
        if !pans && !self.leveled {
            self.leveled = true;
            world.cam_relative(0.0, AIM_PITCH, 0.0);
            self.say(i, frame, format_args!("levels the camera before aiming"));
        }
        let (aiming, into, dx) = match self.sw.aim {
            Aim::Random => random_aim(i, spin_ms),
            _ => (true, spin_ms, 0.0),
        };
        if !pans && self.sw.aim == Aim::Random {
            hold(&STICK, (self.sw.stick + dx).clamp(-1.0, 1.0));
        }
        if aiming && !self.aim_down {
            super::marker();
            AIM_PRESSES.fetch_add(1, Ordering::Relaxed);
            self.say(i, frame, format_args!("aims"));
        }
        self.aim_down = aiming;
        let fire = aiming && into % AIM_EVERY_MS < FIRE_MS;
        hold(&LEFT_TRIGGER, if aiming { 1.0 } else { 0.0 });
        hold(&RIGHT_TRIGGER, if fire { 1.0 } else { 0.0 });
    }
}

use std::borrow::Cow;
use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use pengvin_core::measurement::view::{Scene, View};
use pengvin_core::paths::Place;
use pengvin_probe::{Mutex, MutexGuard};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::script_hook::{Cells, Native, Natives, rendered_camera};

pub mod downtown;
pub(crate) mod flight;
pub(crate) mod hold;
pub(crate) mod rush_hour;
pub mod scene;
pub(crate) mod tour;
pub(crate) mod view_phase;

pub use tour::{Aim, Clock, SPIN_TURN_MS, SpinStick, Spot, Wheel};

pub fn driver_pad() -> Option<pengvin_mod::input::Pad> {
    rush_hour::driver_pad().or_else(scene::walking)
}

const CAMERA_INTERVAL_MS: u128 = 10_000;
const CAMERA_NUDGE_MS: u128 = 200;

// A scripted heading alone leaves the player idle. Brief right-stick input
// keeps the title from taking the camera for a cinematic shot.
fn camera_nudge_due(elapsed_ms: u128) -> bool {
    elapsed_ms % CAMERA_INTERVAL_MS < CAMERA_NUDGE_MS
}

pub fn camera_nudge() -> bool {
    downtown::camera_nudge() || scene::camera_nudge()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route<F> {
    Here,
    RushHour,
    Downtown,
    Teleport(Spot),
    Tour(Text<Tours>),
    Flight(Text<Flights>),
    Scene(Text<Scenes>),
    Fly(F),
}

impl<F> pengvin_core::config::Setting for Route<F> {
    fn shape() -> pengvin_core::config::Shape {
        pengvin_core::config::Shape::Text
    }
}

impl<F> Route<F> {
    pub fn split(self) -> Result<Route<std::convert::Infallible>, F> {
        Ok(match self {
            Self::Here => Route::Here,
            Self::RushHour => Route::RushHour,
            Self::Downtown => Route::Downtown,
            Self::Teleport(spot) => Route::Teleport(spot),
            Self::Tour(text) => Route::Tour(text),
            Self::Flight(text) => Route::Flight(text),
            Self::Scene(text) => Route::Scene(text),
            Self::Fly(fly) => return Err(fly),
        })
    }
}

pub trait BuiltIn: Copy + PartialEq + 'static {
    const ALL: &'static [(&'static str, Self, &'static str)];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tours {
    Tour,
    Spin,
}

impl BuiltIn for Tours {
    const ALL: &'static [(&'static str, Self, &'static str)] = &[
        ("tour", Self::Tour, include_str!("../../../../config/routes/tour.txt")),
        ("spin", Self::Spin, include_str!("../../../../config/routes/spin.txt")),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flights {
    Streets,
}

impl BuiltIn for Flights {
    const ALL: &'static [(&'static str, Self, &'static str)] =
        &[("streets", Self::Streets, include_str!("../../../../config/routes/streets.txt"))];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenes {
    Downtown,
}

impl BuiltIn for Scenes {
    const ALL: &'static [(&'static str, Self, &'static str)] =
        &[("downtown", Self::Downtown, include_str!("../../../../config/scenes/downtown.txt"))];
}

const BUILT_IN: &str = "built-in:";

#[derive(Debug, Clone, PartialEq)]
pub enum Text<B> {
    BuiltIn(B),
    File(Place),
}

impl<B: BuiltIn> Text<B> {
    fn built_in(which: B) -> (&'static str, &'static str) {
        B::ALL
            .iter()
            .find(|(_, built_in, _)| *built_in == which)
            .map_or(("", ""), |&(name, _, text)| (name, text))
    }

    pub(crate) fn read(&self) -> Result<Cow<'static, str>, String> {
        match self {
            Self::BuiltIn(which) => Ok(Cow::Borrowed(Self::built_in(*which).1)),
            Self::File(file) => std::fs::read_to_string(file)
                .map(Cow::Owned)
                .map_err(|error| error.to_string()),
        }
    }
}

impl<B: BuiltIn> fmt::Display for Text<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BuiltIn(which) => write!(f, "{BUILT_IN}{}", Self::built_in(*which).0),
            Self::File(file) => file.fmt(f),
        }
    }
}

impl<B: BuiltIn> Serialize for Text<B> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de, B: BuiltIn> Deserialize<'de> for Text<B> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        let Some(name) = text.strip_prefix(BUILT_IN) else {
            return Ok(Self::File(Place::new(text)));
        };
        B::ALL
            .iter()
            .find(|(known, ..)| *known == name)
            .map(|&(_, which, _)| Self::BuiltIn(which))
            .ok_or_else(|| {
                let known: Vec<String> =
                    B::ALL.iter().map(|(known, ..)| format!("{BUILT_IN}{known}")).collect();
                serde::de::Error::custom(format!("`{text}` is not {} or a file", known.join(", ")))
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum End {
    Done,
    Lost(String),
}

static VIEW: OnceLock<fn(View)> = OnceLock::new();
static PROGRESS: OnceLock<fn(u32)> = OnceLock::new();
static POSITION: AtomicU32 = AtomicU32::new(0);
static MARKER: OnceLock<fn()> = OnceLock::new();
static LISTENER: OnceLock<fn(&End)> = OnceLock::new();
static ENDED: AtomicBool = AtomicBool::new(false);
static GRAPHICS_STAMP: OnceLock<fn() -> String> = OnceLock::new();
static COUNTERS: OnceLock<fn() -> (u64, u64)> = OnceLock::new();
static TITLE_SHADERS: OnceLock<fn() -> u64> = OnceLock::new();
static STRETCH_END: OnceLock<fn()> = OnceLock::new();

pub fn on_view(listener: fn(View)) {
    let _ = VIEW.set(listener);
}

pub fn on_progress(listener: fn(u32)) {
    let _ = PROGRESS.set(listener);
}

pub fn on_marker(listener: fn()) {
    let _ = MARKER.set(listener);
}

pub fn on_end(listener: fn(&End)) {
    let _ = LISTENER.set(listener);
}

pub fn set_graphics_stamp(stamp: fn() -> String) {
    let _ = GRAPHICS_STAMP.set(stamp);
}

pub fn set_counters(counters: fn() -> (u64, u64)) {
    let _ = COUNTERS.set(counters);
}

/// `count` gives the shaders the title waited for and got, since the start.
pub fn set_title_shaders(count: fn() -> u64) {
    let _ = TITLE_SHADERS.set(count);
}

fn title_shaders() -> u64 {
    TITLE_SHADERS.get().map_or(0, |count| count())
}

pub fn set_stretch_end(end: fn()) {
    let _ = STRETCH_END.set(end);
}

pub(crate) fn checking_view() -> bool {
    VIEW.get().is_some()
}

/// The aim presses the running route has made so far (0 without one).
pub fn aim_presses() -> u64 {
    tour::AIM_PRESSES.load(Ordering::Relaxed)
}

pub fn ended(end: End) {
    if ENDED.swap(true, Ordering::SeqCst) {
        return;
    }
    pengvin_core::cuts::ROUTE.store(false, Ordering::Relaxed);
    if let Some(listener) = LISTENER.get() {
        listener(&end);
    }
}

/// Whether the route has ended, done or lost.
pub(crate) fn over() -> bool {
    ENDED.load(Ordering::SeqCst)
}

pub fn lost(why: impl fmt::Display) {
    ended(End::Lost(why.to_string()));
}

fn marker() {
    pengvin_core::cuts::ROUTE.store(true, Ordering::Relaxed);
    if let Some(f) = MARKER.get() {
        f();
    }
}

pub(crate) fn stretch_end() {
    if let Some(end) = STRETCH_END.get() {
        end();
    }
}

fn advance(permille: u32) -> bool {
    let permille = permille.min(1000);
    let previous = POSITION.fetch_max(permille, Ordering::Relaxed);
    if permille <= previous {
        return false;
    }
    if let Some(report) = PROGRESS.get() {
        report(permille);
    }
    previous / 50 != permille / 50
}

fn observe(n: &Natives<'_>, scene: Scene, target: Option<[f32; 3]>) -> Result<(), String> {
    let Some(report) = VIEW.get() else { return Ok(()) };
    if !downtown::visible(n, scene != Scene::Flight) {
        return Err("The route lost the gameplay camera".into());
    }
    let [camera, _, _, forward] =
        rendered_camera(n).ok_or("The camera position was unavailable")?;
    let player = n.coords(n.player());
    let view = View {
        at_us: 0,
        scene,
        player,
        camera,
        forward,
        target,
        nearby_vehicles: None,
        police_engaged: None,
    };
    if !view.valid() {
        return Err("The camera left the requested scene".into());
    }
    report(view);
    Ok(())
}

pub(crate) fn unshown() -> Option<u64> {
    COUNTERS.get().map(|counters| counters().1)
}

pub(crate) fn stamp(frame: u32) -> String {
    let counted = COUNTERS.get().map_or_else(String::new, |counters| {
        let (presents, unshown) = counters();
        format!(" presents={presents} unshown={unshown}")
    });
    let graphics = GRAPHICS_STAMP.get().map_or_else(String::new, |stamp| stamp());
    format!("frame={frame} pms={}{counted}{graphics}", crate::script_hook::process_ms())
}

pub(crate) type Ped = [u64; 2];

#[track_caller]
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) const DENSITY: [Native; 5] = [
    Native::SetPedDensityThisFrame,
    Native::SetScenarioPedDensityThisFrame,
    Native::SetVehicleDensityThisFrame,
    Native::SetRandomVehicleDensityThisFrame,
    Native::SetParkedVehicleDensityThisFrame,
];

pub(crate) fn cells(values: &[u64]) -> Cells {
    let mut c = Cells([0; 16]);
    c.0[..values.len()].copy_from_slice(values);
    c
}

pub(crate) const fn f(value: f32) -> u64 {
    value.to_bits() as u64
}

pub(crate) fn vector(at: [f32; 3]) -> [u64; 2] {
    [f(at[0]) | f(at[1]) << 32, f(at[2])]
}

pub(crate) fn unpack([xy, z]: [u64; 2]) -> [f32; 3] {
    [f32::from_bits(xy as u32), f32::from_bits((xy >> 32) as u32), f32::from_bits(z as u32)]
}

pub(crate) fn call(n: &Natives<'_>, native: Native, args: &[u64], results: usize) -> [u64; 2] {
    let result = n.call(native, &mut cells(args), args.len(), results);
    [result.0[0], result.0[1]]
}

pub(crate) fn flag(n: &Natives<'_>, native: Native, args: &[u64]) -> bool {
    call(n, native, args, 1)[0] & 0xff != 0
}

pub(crate) fn located(n: &Natives<'_>, [a, b]: Ped, alive: bool) -> [f32; 3] {
    unpack(call(n, Native::GetEntityCoords, &[a, b, u64::from(alive)], 2))
}

pub(crate) fn put(n: &Natives<'_>, [a, b]: Ped, at: [f32; 3]) {
    let [xy, z] = vector(at);
    call(n, Native::SetEntityCoordsNoOffset, &[a, b, xy, z, 0, 0, 0, 0], 0);
}

pub(crate) fn turn_to(n: &Natives<'_>, [a, b]: Ped, heading: f32) {
    call(n, Native::SetEntityHeading, &[a, b, f(heading)], 0);
}

pub(crate) fn vehicle_of(n: &Natives<'_>, [a, b]: Ped) -> Ped {
    call(n, Native::GetVehiclePedIsUsing, &[a, b, 0], 2)
}

/// Places `ped` directly into the driver's seat via `SET_PED_INTO_VEHICLE`.
/// Only call when the ped is not already running an enter-vehicle task: cutting an
/// active entry animation short aborts its action/task state mid-transition and faults
/// inside the title.
pub(crate) fn seat(n: &Natives<'_>, [a, b]: Ped, [c, d]: Ped) {
    call(n, Native::SetPedIntoVehicle, &[a, b, c, d, u64::from(u32::MAX)], 0);
}

pub(crate) trait World {
    fn scene_wait(&self) -> Option<&'static str> {
        None
    }
    fn observe(&self, _scene: Scene) -> Result<(), String> {
        Ok(())
    }
    fn camera(&self) -> Option<[[f32; 3]; 2]> {
        None
    }
    fn player(&self) -> Ped {
        [0; 2]
    }
    fn coords(&self, _ped: Ped) -> [f32; 3] {
        [0.0; 3]
    }
    fn on_foot(&self, _ped: Ped) -> bool { false }
    fn freeze(&self, _ped: Ped, _on: bool) {}
    fn request_collision(&self, _at: [f32; 3]) {}
    fn max_wanted_level(&self, _level: i32) {}
    fn invincible(&self, _ped: Ped, _on: bool) {}
    fn start_teleport(&self, _at: [f32; 3], _radians: f32) {}
    fn teleport_active(&self) -> bool {
        false
    }
    fn teleport_done(&self) -> bool {
        true
    }
    fn stop_teleport(&self) {}
    fn clock(&self) -> (i64, i64) {
        (0, 0)
    }
    fn set_clock(&self, _h: u32, _m: u32) {}
    fn set_weather(&self, _name: u32) {}
    fn heading(&self, _ped: Ped) -> f32 {
        0.0
    }
    fn camera_forward(&self) -> Option<[f32; 3]> {
        None
    }
    fn cam_relative(&self, _heading: f32, _pitch: f32, _rate: f32) {}
    fn collision_loaded(&self, _ped: Ped) -> bool {
        true
    }
    /// Reads of texture memory not yet shown, counted since the start.
    fn unshown(&self) -> Option<u64> {
        None
    }
    /// Shaders the title waited for and got, counted since the start.
    fn title_shaders(&self) -> u64 {
        0
    }
    /// The simulation's speed: 1 is normal, 0 stands it still.
    fn time_scale(&self, _scale: f32) {}
    /// The wind's speed; a negative one hands the wind back to the title.
    fn wind_speed(&self, _speed: f32) {}
    /// For a ped, the title keeps one hiding per script that asked (+0x3c259a0 keys it by the calling
    /// script), and the tick runs on whichever script calls first in a frame.
    fn player_visible(&self, _ped: Ped, _on: bool) {}
    fn player_shown(&self, _ped: Ped) -> bool {
        true
    }
    /// No new pedestrians or traffic this frame; the title asks again every frame.
    fn no_population(&self) {}
    /// Removes what the title may remove (its own pedestrians and traffic) within `radius` of `at`.
    fn clear_area(&self, _at: [f32; 3], _radius: f32) {}
    /// Empties the streets of the title's own population: its road traffic, then the pedestrians within
    /// `radius` of `at`.
    fn clear_streets(&self, _at: [f32; 3], _radius: f32) {}
}

impl World for Natives<'_> {
    fn scene_wait(&self) -> Option<&'static str> {
        downtown::scene_wait(self)
    }
    fn title_shaders(&self) -> u64 {
        title_shaders()
    }
    fn observe(&self, scene: Scene) -> Result<(), String> {
        observe(self, scene, None)
    }
    fn camera(&self) -> Option<[[f32; 3]; 2]> {
        rendered_camera(self).map(|[at, _, _, forward]| [at, forward])
    }
    fn player(&self) -> Ped {
        call(self, Native::PlayerPedId, &[], 2)
    }
    fn coords(&self, ped: Ped) -> [f32; 3] {
        located(self, ped, true)
    }
    fn on_foot(&self, ped: Ped) -> bool {
        ped[0] != 0 && vehicle_of(self, ped)[0] == 0
    }
    fn freeze(&self, [a, b]: Ped, on: bool) {
        call(self, Native::FreezeEntityPosition, &[a, b, u64::from(on)], 0);
    }
    fn request_collision(&self, at: [f32; 3]) {
        call(self, Native::RequestCollisionAtCoord, &vector(at), 0);
    }
    fn max_wanted_level(&self, level: i32) {
        call(self, Native::SetMaxWantedLevel, &[u64::from(level as u32)], 0);
    }
    fn invincible(&self, [a, b]: Ped, on: bool) {
        call(self, Native::SetEntityInvincible, &[a, b, u64::from(on)], 0);
    }
    /// The player (a byte: 0 is the player's ped, +0x4b0330) at +0, a vector at +8, the heading
    /// in radians at +18h (the title wraps it by 2 pi), five flags (dwords) at +20h..+40h.
    fn start_teleport(&self, at: [f32; 3], radians: f32) {
        let [xy, z] = vector(at);
        call(self, Native::StartPlayerTeleport, &[0, xy, z, f(radians), 0, 0, 0, 0, 0], 0);
    }
    fn teleport_active(&self) -> bool {
        flag(self, Native::IsPlayerTeleportActive, &[])
    }
    fn teleport_done(&self) -> bool {
        flag(self, Native::UpdatePlayerTeleport, &[0])
    }
    fn stop_teleport(&self) {
        call(self, Native::StopPlayerTeleport, &[], 0);
    }
    fn clock(&self) -> (i64, i64) {
        let read = |native| call(self, native, &[], 1)[0] as i64;
        (read(Native::GetClockHours), read(Native::GetClockMinutes))
    }
    fn set_clock(&self, h: u32, m: u32) {
        call(self, Native::SetClockTime, &[u64::from(h), u64::from(m), 0, 0], 0);
    }
    fn set_weather(&self, name: u32) {
        call(self, Native::SetWeatherType, &[u64::from(name), 1, 1, 0, 0, 0, 0], 0);
    }
    fn heading(&self, ped: Ped) -> f32 {
        f32::from_bits(call(self, Native::GetHeading, &ped, 1)[0] as u32)
    }
    fn camera_forward(&self) -> Option<[f32; 3]> {
        rendered_camera(self).map(|axes| axes[3])
    }
    fn cam_relative(&self, heading: f32, pitch: f32, rate: f32) {
        call(self, Native::SetCamRelative, &[f(heading), f(pitch), f(rate)], 0);
    }
    fn collision_loaded(&self, ped: Ped) -> bool {
        flag(self, Native::HasCollisionLoadedAroundEntity, &ped)
    }
    fn unshown(&self) -> Option<u64> {
        unshown()
    }
    fn time_scale(&self, scale: f32) {
        call(self, Native::SetTimeScale, &[f(scale)], 0);
    }
    fn wind_speed(&self, speed: f32) {
        call(self, Native::SetWindSpeed, &[f(speed)], 0);
    }
    fn player_visible(&self, [a, b]: Ped, on: bool) {
        call(self, Native::SetEntityVisible, &[a, b, u64::from(on)], 0);
    }
    fn player_shown(&self, ped: Ped) -> bool {
        flag(self, Native::IsEntityVisible, &ped)
    }
    fn no_population(&self) {
        for native in DENSITY {
            call(self, native, &[f(0.0)], 0);
        }
    }
    /// The vector in two cells, then the radius and the flag (`0x0B5C0583`, the one seen to clear vehicles).
    fn clear_area(&self, at: [f32; 3], radius: f32) {
        let [xy, z] = vector(at);
        call(self, Native::ClearArea, &[xy, z, f(radius), 0x0B5C_0583], 0);
    }
    /// Through the title's own population: CLEAR_AREA over 300 m also deleted entities the title still
    /// held, and it faulted within 50 ms (+0x35b72af, writing through a deleted entity's part).
    fn clear_streets(&self, at: [f32; 3], radius: f32) {
        call(self, Native::ClearAmbientRoadPopulation, &[], 0);
        let [xy, z] = vector(at);
        call(self, Native::ClearAreaOfPeds, &[xy, z, f(radius), 0, 0, 0], 0);
    }
}

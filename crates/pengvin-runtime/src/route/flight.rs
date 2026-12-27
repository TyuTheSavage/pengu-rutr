//! The player is teleported, not carried along: SET_ENTITY_COORDS_NO_OFFSET from every tick blocked the title after about 175 calls and its hang watchdog crashed it 30 s later.
//! While the camera flies, StopRendering calls returning to +0x18edde6 are held back by a detour.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use pengvin_core::bench_stats::ShaderObjectCache;
use pengvin_core::measurement::rush_hour::{COOLDOWN, DURATION, WARMUP};
use pengvin_game::pad_effects::BenchmarkControl;
use pengvin_gpu::hud::{BenchmarkLayer, Labels, Report, ResultsExport};
use pengvin_probe::Mutex;

use super::{Ped, Scene, World, call, flag, lock, put, rush_hour, stamp, turn_to, vector};
use crate::script_hook::{LOCK_ENTER, LOCK_LEAVE, Native, Natives, SCRIPT_LOCK};
use crate::settings::{SessionView, settings};

pub use pengvin_core::bench_stats::Segment as BenchmarkSegment;
pub use pengvin_core::measurement::benchmark::ResultsExport as BenchmarkExportAck;
pub use pengvin_core::measurement::benchmark::{
    BenchmarkAvailability, BenchmarkOrigin, BenchmarkResultsAction,
};
pub use pengvin_game::pad_effects::benchmark_controls_player;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Waypoint {
    pub(crate) name: String,
    pub(crate) at: [f32; 3],
    pub(crate) heading: f32,
    pub(crate) pitch: f32,
    pub(crate) seconds: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Area {
    pub(crate) name: Option<String>,
    pub(crate) route: Vec<Waypoint>,
    pub(crate) player: Option<[f32; 3]>,
}

pub(crate) fn parse_route(text: &str) -> Result<Vec<Area>, String> {
    let mut areas = Vec::<Area>::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let bad = |why: &str| format!("line {}: {why}: {line}", n + 1);
        let [name, rest @ ..] = &parts[..] else {
            unreachable!("a line that is not empty has a word");
        };
        if *name == "area" {
            let [area] = rest[..] else {
                return Err(bad("want area NAME"));
            };
            if areas.first().is_some_and(|a| a.name.is_none()) {
                return Err(bad(
                    "waypoints or a `player` line before the first `area` line",
                ));
            }
            areas.push(Area {
                name: Some(area.to_owned()),
                route: Vec::new(),
                player: None,
            });
            continue;
        }
        let v: Vec<f32> = rest
            .iter()
            .map(|p| p.parse::<f32>().ok().filter(|v| v.is_finite()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("not numbers after the name"))?;
        if areas.is_empty() {
            areas.push(Area {
                name: None,
                route: Vec::new(),
                player: None,
            });
        }
        let area = areas.last_mut().expect("an area");
        if *name == "player" {
            let [x, y, z] = v[..] else {
                return Err(bad("want player x y z"));
            };
            if area.player.replace([x, y, z]).is_some() {
                return Err(bad("a second `player` line in one area"));
            }
            continue;
        }
        let [x, y, z, heading, pitch, seconds] = v[..] else {
            return Err(bad("want name x y z heading pitch seconds"));
        };
        if !(-89.0..=89.0).contains(&pitch) {
            return Err(bad("pitch outside -89..89 degrees"));
        }
        let route = &mut area.route;
        if seconds < 0.0 || (!route.is_empty() && seconds <= 0.0) {
            return Err(bad(
                "a leg takes more than 0 seconds (an area's first line: 0 or more)",
            ));
        }
        route.push(Waypoint {
            name: (*name).to_owned(),
            at: [x, y, z],
            heading,
            pitch,
            seconds,
        });
    }
    if areas.is_empty() {
        return Err("fewer than two waypoints".into());
    }
    if let Some(a) = areas.iter().find(|a| a.route.len() < 2) {
        return Err(format!(
            "fewer than two waypoints in {}",
            a.name.as_deref().unwrap_or("the file")
        ));
    }
    if areas[0].player.is_none() {
        return Err(format!(
            "no `player x y z` line in {}",
            areas[0].name.as_deref().unwrap_or("the file")
        ));
    }
    Ok(areas)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pose {
    pub(crate) at: [f32; 3],
    pub(crate) heading: f32,
    pub(crate) pitch: f32,
    pub(crate) velocity: [f32; 3],
}

fn hold(route: &[Waypoint]) -> f32 {
    route[0].seconds
}
fn length(route: &[Waypoint]) -> f32 {
    route.iter().map(|w| w.seconds).sum()
}

pub(crate) struct Measurement {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) has_markers: bool,
}

pub(crate) fn measurement(route: &[Waypoint]) -> Result<Measurement, String> {
    let mut time = 0.0;
    let mut start = None;
    let mut end = None;
    for waypoint in route {
        time += f64::from(waypoint.seconds);
        match waypoint.name.as_str() {
            "measured" if start.is_none() && end.is_none() => start = Some(time),
            "cooldown" if start.is_some() && end.is_none() => end = Some(time),
            "measured" | "cooldown" => {
                return Err("duplicate or misordered benchmark marker".into());
            }
            _ => {}
        }
    }
    let window = Measurement {
        start: start.unwrap_or_else(|| f64::from(hold(route))),
        end: end.unwrap_or(time),
        has_markers: end.is_some(),
    };
    if window.start >= window.end || end == Some(time) {
        return Err("benchmark markers must enclose measurement and leave a cooldown leg".into());
    }
    Ok(window)
}

fn turn(a: f32, b: f32) -> f32 {
    (b - a + 180.0).rem_euclid(360.0) - 180.0
}

fn values(w: &Waypoint, near: f32) -> [f32; 5] {
    [
        w.at[0],
        w.at[1],
        w.at[2],
        near + turn(near, w.heading),
        w.pitch,
    ]
}

/// Speed is capped at 3 times the slower leg's (as Fritsch and Carlson) so a long slow leg between fast ones is not overshot and run back; applied to the whole vector, not each value.
fn rates(route: &[Waypoint], i: usize) -> [f32; 5] {
    if i == 0 {
        if hold(route) > 0.0 {
            return [0.0; 5];
        }
        let (a, b) = (&route[0], &route[1]);
        let (p, q) = (values(a, a.heading), values(b, a.heading));
        return std::array::from_fn(|k| (q[k] - p[k]) / b.seconds);
    }
    if i + 1 == route.len() {
        return [0.0; 5];
    }
    let (before, after) = (&route[i - 1], &route[i + 1]);
    let h = route[i].heading;
    let (p, c, q) = (values(before, h), values(&route[i], h), values(after, h));
    let (s, t) = (route[i].seconds, after.seconds);
    let speed = |v: [f32; 5]| v[0].hypot(v[1]).hypot(v[2]);
    let m = [0, 1, 2, 3, 4].map(|k| (q[k] - p[k]) / (s + t));
    let leg =
        |a: [f32; 5], b: [f32; 5], dt: f32| speed([0, 1, 2, 3, 4].map(|k| (b[k] - a[k]) / dt));
    let most = 3.0 * leg(p, c, s).min(leg(c, q, t));
    let fast = speed(m);
    if fast > most {
        m.map(|v| v * most / fast)
    } else {
        m
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Knot {
    pub(crate) at: [f32; 3],
    pub(crate) velocity: [f32; 3],
    view: [f32; 2],
    view_rate: [f32; 2],
}

impl Knot {
    fn new([x, y, z, heading, pitch]: [f32; 5], [vx, vy, vz, turning, tilting]: [f32; 5]) -> Self {
        Knot {
            at: [x, y, z],
            velocity: [vx, vy, vz],
            view: [heading, pitch],
            view_rate: [turning, tilting],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Leg {
    pub(crate) seconds: f32,
    pub(crate) start: Knot,
    pub(crate) end: Knot,
}

impl Leg {
    pub(crate) fn new(route: &[Waypoint], i: usize) -> Self {
        let (a, b) = (&route[i], &route[i + 1]);
        Leg {
            seconds: b.seconds,
            start: Knot::new(values(a, a.heading), rates(route, i)),
            end: Knot::new(values(b, a.heading), rates(route, i + 1)),
        }
    }

    pub(crate) fn pose(&self, f: f32) -> Pose {
        let span = self.seconds;
        let (f2, f3) = (f * f, f * f * f);
        let value = |p: f32, m: f32, q: f32, n: f32| {
            (2.0 * f3 - 3.0 * f2 + 1.0) * p
                + (f3 - 2.0 * f2 + f) * span * m
                + (3.0 * f2 - 2.0 * f3) * q
                + (f3 - f2) * span * n
        };
        let rate = |p: f32, m: f32, q: f32, n: f32| {
            (6.0 * f2 - 6.0 * f) * (p - q) / span
                + (3.0 * f2 - 4.0 * f + 1.0) * m
                + (3.0 * f2 - 2.0 * f) * n
        };
        let (a, b) = (&self.start, &self.end);
        let view = |k: usize| value(a.view[k], a.view_rate[k], b.view[k], b.view_rate[k]);
        Pose {
            at: std::array::from_fn(|k| value(a.at[k], a.velocity[k], b.at[k], b.velocity[k])),
            heading: view(0),
            pitch: view(1),
            velocity: std::array::from_fn(|k| rate(a.at[k], a.velocity[k], b.at[k], b.velocity[k])),
        }
    }
}

fn stationary_pose(w: &Waypoint) -> Pose {
    Pose {
        at: w.at,
        heading: w.heading,
        pitch: w.pitch,
        velocity: [0.0; 3],
    }
}

pub(crate) fn pose(route: &[Waypoint], t: f32) -> Pose {
    let mut s = t - hold(route);
    if s < 0.0 {
        return stationary_pose(&route[0]);
    }
    for i in 0..route.len() - 1 {
        let seconds = route[i + 1].seconds;
        if s < seconds {
            return Leg::new(route, i).pose(s / seconds);
        }
        s -= seconds;
    }
    stationary_pose(&route[route.len() - 1])
}

fn area_at(areas: &[Area], t: f32) -> (usize, f32) {
    let mut s = t;
    for (k, a) in areas.iter().enumerate() {
        if s < length(&a.route) || k + 1 == areas.len() {
            return (k, s);
        }
        s -= length(&a.route);
    }
    unreachable!("a flight has an area")
}

pub(super) fn flight_pose(areas: &[Area], t: f32) -> Pose {
    let (k, s) = area_at(areas, t);
    pose(&areas[k].route, s)
}

fn total(areas: &[Area]) -> f32 {
    areas.iter().map(|a| length(&a.route)).sum()
}

fn mark(areas: &[Area], k: usize) -> Option<f32> {
    let a = areas.get(k / 2)?;
    let end = if k.is_multiple_of(2) {
        hold(&a.route)
    } else {
        length(&a.route)
    };
    Some(total(&areas[..k / 2]) + end)
}

const AFTER: Duration = Duration::from_secs(20);
const AFTER_TICKS: u32 = 300;
const FOV: f32 = 60.0;
const LOG_EVERY: Duration = Duration::from_secs(5);

pub(crate) const SITES: [(&str, usize, &[u8]); 7] = [
    (
        "GetScriptCamDirector",
        DIRECTOR,
        &[0x48, 0x8b, 0x05, 0xb9, 0x76, 0xb1, 0x04, 0xc3],
    ),
    // `push rsi; push rdi; sub rsp, 28h`, then -1 unless the byte at CREATE_ALLOWED is 1, then the body at +0x0f; these bytes cover what CREATE_BODY skips.
    (
        "camScriptDirector::CreateCamera",
        CREATE,
        &[
            0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0xcb, 0xc4, 0x10, 0x05, 0x01, 0x75,
            0x66, 0x48, 0x89, 0xcf, 0x89, 0xd1, 0xba, 0x88, 0xce, 0x12,
        ],
    ),
    (
        "camScriptDirector::DestroyCamera",
        DESTROY,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce, 0x89, 0xd1, 0xe8, 0x8f,
            0x77, 0x34, 0xfc, 0x48, 0x85, 0xc0, 0x74, 0x57, 0x48, 0x8d,
        ],
    ),
    (
        "camBaseDirector::StartRendering",
        START,
        &[
            0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x85, 0xd2, 0x75, 0x15,
            0xc7, 0x81, 0x58, 0x02, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        ],
    ),
    ("camBaseDirector::StopRendering", STOP, STOP_BYTES),
    (
        "Streaming_SetFocusPosAndVel",
        FOCUS,
        &[
            0xc7, 0x05, 0xb6, 0x6f, 0x3f, 0x08, 0x02, 0x00, 0x00, 0x00, 0xc5, 0xf8, 0x28, 0x01,
            0xc5, 0xf8, 0x29, 0x05, 0xba, 0x6f, 0x3f, 0x08, 0xc5, 0xf8,
        ],
    ),
    (
        "Streaming_ClearFocus",
        CLEAR_FOCUS,
        &[
            0xc7, 0x05, 0x16, 0x1a, 0x2d, 0x05, 0x00, 0x00, 0x00, 0x00, 0xc3,
        ],
    ),
];

const DIRECTOR: usize = 0x4ee_7630;
const CREATE: usize = 0x5a7_34c0;
const DESTROY: usize = 0x57f_3240;
const START: usize = 0x5b7_edc0;
const STOP: usize = 0x18e_dfa0;
/// The return address of the override's call to STOP, made only when its list of rendering scripts is empty: the one stop held back.
const HELD_FROM: usize = 0x18e_dde6;
const STOP_BYTES: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x85, 0xd2, 0x75, 0x17,
    0xc7, 0x81, 0x58, 0x02, 0x00, 0x00, 0x03, 0x00,
];
const FOCUS: usize = 0x275_ff60;
const CLEAR_FOCUS: usize = 0x588_5500;
/// The byte CreateCamera wants at 1; its only writer of a 1 (+0x670e67) runs in a task registered under 0x6b55d06a, and the world runs with it 0. The body does not read it.
const CREATE_ALLOWED: usize = 0xab7_f998;
const CREATE_BODY: usize = CREATE + 0x0f;
const FOCUS_STATE: usize = 0xab5_6f20;
const RENDER_STATE: usize = 0x258;
const DEFAULT_SCRIPTED_CAMERA: u32 = 0x0192_86a9;

#[repr(C, align(16))]
struct Float4([f32; 4]);

/// # Safety
/// `body` is the code after such a prologue, ending in its epilogue.
#[unsafe(naked)]
unsafe extern "win64" fn past_check(_dir: usize, _metadata: u32, _body: usize) -> i32 {
    core::arch::naked_asm!("push rsi", "push rdi", "sub rsp, 0x28", "jmp r8")
}

static GUARDED: AtomicUsize = AtomicUsize::new(0);
static STOP_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static GUARD_BASE: AtomicUsize = AtomicUsize::new(0);
static HELD_BACK: AtomicU32 = AtomicU32::new(0);

pub(crate) fn disarm() {
    super::view_phase::clear();
    GUARDED.store(0, Ordering::Release);
}

/// # Safety
/// The title at `base` is mapped, SITES matched, and no title thread runs yet.
pub(crate) unsafe fn install_guard(base: usize) -> Result<(), pengvin_loader::detour::DetourError> {
    GUARD_BASE.store(base, Ordering::Relaxed);
    // SAFETY: STOP_BYTES' first 12 are whole instructions, no branch, nothing PC-relative.
    unsafe {
        pengvin_loader::detour::detour(
            base + STOP,
            &STOP_BYTES[..12],
            &[],
            stop_entry as *const () as usize,
            &STOP_ORIGINAL,
        )
    }
}

#[unsafe(naked)]
extern "win64" fn stop_entry() {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {f}", f = sym stop_guarded)
}

extern "win64" fn stop_guarded(dir: usize, blend_ms: u32, flag: u8, from: usize) {
    if dir != 0 && dir == GUARDED.load(Ordering::Acquire) {
        let from = from.wrapping_sub(GUARD_BASE.load(Ordering::Relaxed));
        if from != HELD_FROM {
            // Not the stop that was read: it goes on, the flight retakes the screen (`retakes=`) and the run does not count.
            tracing::warn!(
                "camera flight: let through a stop of the script camera, blend {blend_ms} ms, called from +{from:#x}"
            );
        } else {
            let n = HELD_BACK.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 5 {
                tracing::warn!(
                    "camera flight: held back the title's stop of the script camera ({n}), blend {blend_ms} ms, called from +{from:#x}"
                );
            }
            return;
        }
    }
    // SAFETY: the function as it was, stored by the detour before it went in.
    let original: extern "win64" fn(usize, u32, u8) =
        unsafe { std::mem::transmute(STOP_ORIGINAL.load(Ordering::Acquire)) };
    original(dir, blend_ms, flag);
}

struct Title(usize);

impl Title {
    fn director(&self) -> usize {
        // SAFETY: SITES checked this leaf at install.
        let f: extern "win64" fn() -> usize = unsafe { std::mem::transmute(self.0 + DIRECTOR) };
        f()
    }
    fn locked<R>(&self, f: impl FnOnce() -> R) -> R {
        let enter: extern "win64" fn(usize) = unsafe { std::mem::transmute(self.0 + LOCK_ENTER) };
        let leave: extern "win64" fn(usize) = unsafe { std::mem::transmute(self.0 + LOCK_LEAVE) };
        enter(self.0 + SCRIPT_LOCK);
        let r = f();
        leave(self.0 + SCRIPT_LOCK);
        r
    }
    fn create(&self, dir: usize) -> i32 {
        // SAFETY: SITES checked the prologue and the check this skips; the thunk builds the same
        // frame; `dir` is the live director.
        self.locked(|| unsafe { past_check(dir, DEFAULT_SCRIPTED_CAMERA, self.0 + CREATE_BODY) })
    }
    fn destroy(&self, dir: usize, camera: i32) {
        // SAFETY: as above; it does nothing for a handle the director does not own.
        let f: extern "win64" fn(usize, i32) = unsafe { std::mem::transmute(self.0 + DESTROY) };
        self.locked(|| f(dir, camera));
    }
    fn render(&self, dir: usize, on: bool) {
        // SAFETY: as above.
        let f: extern "win64" fn(usize, u32, u8) =
            unsafe { std::mem::transmute(self.0 + if on { START } else { STOP }) };
        f(dir, 0, 1);
    }
    fn read(&self, at: usize) -> u32 {
        // SAFETY: a u32 in the title's `.data` or in the live director.
        unsafe { (at as *const u32).read_volatile() }
    }
    fn streaming_focus(&self) -> u32 {
        self.read(self.0 + FOCUS_STATE)
    }
    fn focus(&self, at: [f32; 3], velocity: [f32; 3]) {
        let (p, v) = (
            Float4([at[0], at[1], at[2], 0.0]),
            Float4([velocity[0], velocity[1], velocity[2], 0.0]),
        );
        // SAFETY: checked at install; both 16-byte aligned, as it reads them.
        let f: extern "win64" fn(*const Float4, *const Float4) =
            unsafe { std::mem::transmute(self.0 + FOCUS) };
        f(&p, &v);
    }
    fn clear_focus(&self) {
        // SAFETY: checked at install.
        let f: extern "win64" fn() = unsafe { std::mem::transmute(self.0 + CLEAR_FOCUS) };
        f();
    }
}

fn camera_call(n: &Natives<'_>, native: Native, camera: i32, rest: &[u64], retc: usize) -> u64 {
    let mut args = vec![u64::from(camera as u32)];
    args.extend_from_slice(rest);
    call(n, native, &args, retc)[0]
}

fn place(n: &Natives<'_>, camera: i32, p: &Pose) {
    camera_call(n, Native::SetCamCoord, camera, &vector(p.at), 0);
    // Radians (pitch, roll, heading), rotation order 2, a flag 0.
    let rot = vector([p.pitch.to_radians(), 0.0, p.heading.to_radians()]);
    camera_call(n, Native::SetCamRot, camera, &[rot[0], rot[1], 2, 0], 0);
}

fn halt(w: &impl World) {
    if w.teleport_active() {
        w.stop_teleport();
    }
}

fn say(frame: u32, what: std::fmt::Arguments<'_>) {
    tracing::info!("camera flight: {what}, {}", stamp(frame));
}

fn warn(frame: u32, what: std::fmt::Arguments<'_>) {
    tracing::warn!("camera flight: {what}, {}", stamp(frame));
}

fn xyz(p: [f32; 3]) -> String {
    format!("x={:.1} y={:.1} z={:.1}", p[0], p[1], p[2])
}

fn xy(p: [f32; 3]) -> String {
    format!("x={:.1} y={:.1}", p[0], p[1])
}

const ARRIVE_M: f32 = 5.0;
const TELEPORT_RETRY_TICKS: u32 = 60;
const TELEPORT_MAX_TICKS: u32 = 900;
// A faster load spends the tick cap sooner than the title takes to end the teleport, so the cap also waits this long.
const TELEPORT_MAX_WAIT: Duration = Duration::from_secs(60);
const BENCHMARK_BOOT_LIMIT: Duration = Duration::from_secs(120);
/// The title's intro can start after gameplay is first reported, and its
/// camera then takes the benchmark flight over. Wait for the loading screen to
/// clear and the screen to fade in, steadily, for this long before starting.
const INTRO_SETTLE: Duration = Duration::from_secs(3);
const CAMERA_EXCHANGE_LIMIT: Duration = Duration::from_secs(2);
const ACCEPT_PULSE: Duration = Duration::from_millis(200);
/// The cap a returning flight puts back.
const TITLE_MAX_WANTED_LEVEL: i32 = 5;
const RESULTS_IDLE: Duration = Duration::from_secs(60);
const RESULTS_KEYS: [u8; 6] = [0x25, 0x26, 0x27, 0x28, 0x0d, 0x08];
const BENCHMARK_PREPARATION_TIMEOUT: Duration = Duration::from_secs(30);
const BENCHMARK_PREPARATION_NOTICE: Duration = Duration::from_secs(6);

pub const BENCHMARK_CLOCK: (u32, u32) = (17, 45);
pub const BENCHMARK_WEATHER: &str = "sunny";
pub const BENCHMARK_MAX_WANTED_LEVEL: i32 = 0;
pub const BENCHMARK_INVINCIBLE: bool = true;

static BENCHMARK_FRONTEND: OnceLock<Mutex<Option<BenchmarkFrontend>>> = OnceLock::new();
static BENCHMARK_HOOKS: OnceLock<BenchmarkFlightHooks> = OnceLock::new();
static SESSION_HOOKS: OnceLock<BenchmarkSessionHooks> = OnceLock::new();
static RESULTS_HOOKS: OnceLock<BenchmarkResultsHooks> = OnceLock::new();
static RUN_INDEX: AtomicU64 = AtomicU64::new(0);
static RESULTS_SILENT: AtomicBool = AtomicBool::new(false);
static SCREEN: Mutex<Screen> = Mutex::new(Screen {
    keys: ResultsInput { held: 0, activity: None, action: None },
    card: None,
    landing: None,
});
static PRESENT_COUNT_READER: OnceLock<fn() -> u64> = OnceLock::new();
static PRESENT_ID_READER: OnceLock<fn() -> Option<u64>> = OnceLock::new();
static BENCHMARK_READY: AtomicBool = AtomicBool::new(false);
/// Whether a run was asked for and is not done; until then no flight code runs on the script thread.
static BENCHMARK_ACTIVATED: AtomicBool = AtomicBool::new(false);
static BENCHMARK_LOADING: AtomicBool = AtomicBool::new(false);
static ASKS: AtomicU64 = AtomicU64::new(0);
static BENCHMARK_PREPARING: AtomicBool = AtomicBool::new(false);
static BENCHMARK_PREPARATION: Mutex<Option<BenchmarkPreparation>> = Mutex::new(None);
static BENCHMARK_PREPARATION_ERROR: Mutex<Option<(Instant, Arc<str>)>> = Mutex::new(None);
static FLIGHT: Mutex<Option<Flight>> = Mutex::new(None);

fn boot_limit() -> Duration {
    BENCHMARK_HOOKS.get().and_then(|hooks| hooks.boot_limit).unwrap_or(BENCHMARK_BOOT_LIMIT)
}

struct BenchmarkFrontend {
    since: Instant,
    press: FrontendPress,
}

enum FrontendPress {
    Ready,
    HeldUntil(Instant),
    Sent,
}

impl BenchmarkFrontend {
    fn new(since: Instant) -> Self {
        Self { since, press: FrontendPress::Ready }
    }

    fn accept(&mut self, now: Instant, in_menu: bool, focused: bool) -> bool {
        if now.duration_since(self.since) >= boot_limit() {
            return false;
        }
        if !in_menu {
            self.press = FrontendPress::Ready;
            return false;
        }
        match self.press {
            FrontendPress::Ready if focused => {
                self.press = FrontendPress::HeldUntil(now + ACCEPT_PULSE);
                tracing::info!("benchmark startup: accepting observed frontend state");
                true
            }
            FrontendPress::HeldUntil(until) if focused && now < until => true,
            FrontendPress::HeldUntil(_) => {
                self.press = FrontendPress::Sent;
                false
            }
            FrontendPress::Ready | FrontendPress::Sent => false,
        }
    }
}

pub fn benchmark_menu_accept(focused: bool) -> bool {
    let Some(frontend) = BENCHMARK_FRONTEND.get() else {
        return false;
    };
    lock(frontend).as_mut().is_some_and(|frontend| {
        frontend.accept(Instant::now(), rico::keyboard_events::capture().menu, focused)
    })
}

fn stop_benchmark_menu_accept() {
    if let Some(frontend) = BENCHMARK_FRONTEND.get() {
        *lock(frontend) = None;
    }
}

struct Teleport {
    to: [f32; 3],
    radians: f32,
    waited: u32,
    asked: u32,
    since: Instant,
}

enum Arrival {
    Under,
    There { at: [f32; 3], was_active: bool, acknowledged: bool },
    Not([f32; 3]),
}

impl Teleport {
    fn new(w: &impl World, to: [f32; 3], radians: f32) -> Self {
        w.start_teleport(to, radians);
        Teleport { to, radians, waited: 0, asked: 0, since: Instant::now() }
    }

    fn capped(&self) -> bool {
        self.waited >= TELEPORT_MAX_TICKS && self.since.elapsed() >= TELEPORT_MAX_WAIT
    }

    fn step(&mut self, w: &impl World, require_ended: bool) -> Arrival {
        self.waited += 1;
        if self.waited < 3 {
            return Arrival::Under;
        }
        let active = w.teleport_active();
        let p = w.coords(w.player());
        let there = at_destination(p, self.to);
        // Under way, the player is at the place for a few ticks and then put back: only an ended teleport, or one at the cap, arrives.
        if active && !self.capped() {
            return Arrival::Under;
        }
        if !there || (active && require_ended) {
            if self.capped() {
                if active {
                    w.stop_teleport();
                }
                return Arrival::Not(p);
            }
            if self.waited - self.asked >= TELEPORT_RETRY_TICKS {
                self.asked = self.waited;
                w.start_teleport(self.to, self.radians);
            }
            return Arrival::Under;
        }
        if active {
            w.stop_teleport();
        }
        let acknowledged = w.teleport_done();
        Arrival::There { at: p, was_active: active, acknowledged }
    }
}

enum Phase {
    Wait { since: Option<Instant>, ticks: u32 },
    BenchmarkStart { since: Instant, ready_since: Option<Instant> },
    CaptureLook { since: Instant },
    Teleport { trip: Teleport, loading_since: Option<Instant> },
    Load { since: Instant, intro_since: Option<Instant>, ready_at: Option<Instant> },
    Fly(Flying),
    Drive(Box<rush_hour::Run>),
    Results,
    ExitRequested,
    RestoreRequested,
    Restore(Teleport),
    RestoreLoad { since: Instant },
    RestoreLook { since: Instant },
    Done,
}

struct Flying {
    camera: i32,
    director: usize,
    player: Ped,
    made: Instant,
    marks: usize,
    area: usize,
    moving: Option<(usize, Teleport)>,
    retakes: u32,
    logged: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkRunOutcome {
    Completed,
    /// Map to the contract's `interrupted` reason, alongside any route or camera event.
    Interrupted,
    /// The route finished with fewer than two accepted samples. Report `missing_samples` in v1.
    NoPresentProgress { accepted_presents: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkFlightEvent {
    SegmentStarted { segment: BenchmarkSegment },
    SegmentEnded { segment: BenchmarkSegment },
    CameraRetaken,
    RouteAborted,
    RunEnded { outcome: BenchmarkRunOutcome },
}

/// Child-side callbacks installed before title startup. Callbacks must return without panicking.
#[derive(Debug, Clone, Copy)]
pub struct BenchmarkFlightHooks {
    pub boot_limit: Option<Duration>,
    /// Launcher's absolute Linux CLOCK_MONOTONIC timestamp in nanoseconds.
    pub origin_ns: u64,
    pub route_hash: fn(String),
    /// Timestamp is in nanoseconds since `origin_ns`. The sink assigns the run-wide sequence.
    pub event: fn(u64, BenchmarkFlightEvent),
    /// Count accepted base presents in the half-open interval since `origin_ns`, including pending sink writes.
    pub accepted_presents: fn(start_ns: u64, end_ns: u64) -> u64,
    /// Stop the other producers and flush their evidence through the terminal flight event before returning.
    pub flush: fn(),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkSessionEvent {
    RunStarted,
    Flight(BenchmarkFlightEvent),
    MeasureOpened,
    MeasureClosed,
    FocusLost { start_ns: u64 },
    FlightFinished,
    StartupTimedOut,
}

#[derive(Debug, Clone, Copy)]
pub struct BenchmarkSessionHooks {
    pub session: fn() -> Result<SessionView, String>,
    pub prepare: fn() -> Result<(), String>,
    pub observe_shader_object_cache: fn() -> Option<ShaderObjectCache>,
    pub start_present_sampling: fn(&BenchmarkStart),
    pub stop_present_sampling: fn(run_id: &str),
    pub event: fn(run_id: &str, at_ns: u64, event: BenchmarkSessionEvent),
}

pub struct BenchmarkStart<'a> {
    pub run_id: &'a str,
    pub epoch: u64,
    pub origin: BenchmarkOrigin,
    pub launch: bool,
    pub shader_object_cache: Option<&'a ShaderObjectCache>,
}

#[derive(Debug)]
pub struct BenchmarkResults {
    pub rush_hour: Option<pengvin_core::measurement::rush_hour::Breakdown>,
    pub run_id: String,
    pub origin: BenchmarkOrigin,
    pub samples: Vec<pengvin_core::bench_stats::FrameSample>,
    pub windows: Vec<pengvin_core::bench_stats::SegmentWindow>,
    /// The run's HUD level changes, frozen with its samples.
    pub hud_changes: Vec<(u64, pengvin_core::hud::Level)>,
    /// Whether the measured part had generated frames, when known.
    pub frame_generation: Option<bool>,
    /// The measured average with the generated frames counted, for a run that kept frame generation on.
    pub shown_fps: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct BenchmarkResultsHooks {
    pub show: fn(BenchmarkResults) -> Report,
    pub update_export: fn(run_id: &str, acknowledgement: BenchmarkExportAck),
    /// Lets a run still saving its export finish before the results card ends the title.
    pub before_exit: fn(),
}

#[derive(Default)]
struct Screen {
    keys: ResultsInput,
    card: Option<Card>,
    landing: Option<Arc<BenchmarkAvailability>>,
}

struct Card {
    report: Arc<Report>,
    export: ResultsExport,
    focus: usize,
}

impl Card {
    fn input(&mut self, key: u8) -> Option<BenchmarkResultsAction> {
        let actions = self.report.data.origin.actions();
        let count = actions.len();
        match key {
            0x25 | 0x26 => self.focus = (self.focus + count - 1) % count,
            0x27 | 0x28 => self.focus = (self.focus + 1) % count,
            0x0d => return Some(actions[self.focus]),
            0x08 => return Some(BenchmarkResultsAction::BackToGame),
            _ => {}
        }
        None
    }
}

impl Screen {
    fn show(&mut self, report: Report) {
        self.keys.activity = None;
        self.keys.action = None;
        self.card = Some(Card { report: Arc::new(report), export: ResultsExport::Saving, focus: 0 });
    }

    fn exported(&mut self, run_id: &str, export: ResultsExport) {
        if let Some(card) = self.card.as_mut().filter(|card| card.report.data.run_id == run_id) {
            card.export = export;
            self.keys.activity = Some(Instant::now());
        }
    }

    fn poll(&mut self, down: &[u8], now: Instant) -> bool {
        let visible = self.card.is_some();
        self.keys.poll(down, now, |key| self.card.as_mut()?.input(key));
        if self.keys.action.is_some() {
            self.card = None;
        }
        visible
    }

    fn report(&self, curtain: bool) -> Option<BenchmarkLayer> {
        if curtain {
            return Some(BenchmarkLayer::Curtain);
        }
        let card = self.card.as_ref()?;
        Some(BenchmarkLayer::Results(card.report.clone(), card.export, card.focus, labels()))
    }
}

#[derive(Default)]
struct ResultsInput {
    held: u8,
    activity: Option<Instant>,
    action: Option<BenchmarkResultsAction>,
}

impl ResultsInput {
    fn poll(
        &mut self,
        down: &[u8],
        now: Instant,
        mut input: impl FnMut(u8) -> Option<BenchmarkResultsAction>,
    ) {
        let held = RESULTS_KEYS
            .iter()
            .enumerate()
            .fold(0, |held, (index, key)| held | (u8::from(down.contains(key)) << index));
        let pressed = held & !std::mem::replace(&mut self.held, held);
        if self.activity.is_none() || self.action.is_some() {
            return;
        }
        for (index, key) in RESULTS_KEYS.into_iter().enumerate() {
            if pressed & (1 << index) != 0 {
                self.activity = Some(now);
                self.action = input(key);
                if self.action.is_some() {
                    break;
                }
            }
        }
    }

    fn next_action(
        &mut self,
        now: Instant,
        origin: BenchmarkOrigin,
    ) -> Option<BenchmarkResultsAction> {
        let idle = origin == BenchmarkOrigin::CommandLine
            && self.activity.is_some_and(|at| now.duration_since(at) >= RESULTS_IDLE);
        let action = self
            .action
            .take()
            .filter(|&action| action != BenchmarkResultsAction::ExitTitle || origin.allows_exit())
            .or_else(|| idle.then_some(BenchmarkResultsAction::ExitTitle));
        if action.is_some() {
            self.activity = None;
        }
        action
    }
}

pub fn benchmark_results_visible() -> bool {
    requested() && lock(&SCREEN).card.is_some()
}

pub fn set_landing_hint(availability: Option<BenchmarkAvailability>) {
    let mut screen = lock(&SCREEN);
    if screen.landing.as_deref() != availability.as_ref() {
        screen.landing = availability.map(Arc::new);
    }
}

fn labels() -> Labels {
    use rico::keyboard_events::{nintendo, pad_first, playstation};

    if !pad_first() {
        Labels::Keyboard
    } else if playstation() {
        Labels::PlayStation
    } else if nintendo() {
        Labels::Nintendo
    } else {
        Labels::Xbox
    }
}

pub fn benchmark_layer() -> BenchmarkLayer {
    if requested() {
        if let Some(layer) = lock(&SCREEN).report(benchmark_curtain_active()) {
            return layer;
        }
        if let Some(reason) = benchmark_preparation_error() {
            return BenchmarkLayer::PreparationError(reason);
        }
    }
    if let Some(view) = rico::keyboard_events::typing_view() {
        return BenchmarkLayer::Typing(view);
    }
    if title_menu_open()
        && let Some(hint) = &lock(&SCREEN).landing
    {
        return BenchmarkLayer::Landing(hint.clone(), labels());
    }
    BenchmarkLayer::None
}

pub fn install_benchmark_results_hooks(
    hooks: BenchmarkResultsHooks,
) -> Result<(), BenchmarkResultsHooks> {
    RESULTS_HOOKS.set(hooks)
}

pub fn set_benchmark_results_silent(silent: bool) {
    RESULTS_SILENT.store(silent, Ordering::Release);
}

pub fn show_benchmark_results(results: BenchmarkResults) {
    if let Some(hooks) = RESULTS_HOOKS.get() {
        let report = (hooks.show)(results);
        lock(&SCREEN).show(report);
    }
}

pub fn update_benchmark_results_export(run_id: &str, acknowledgement: BenchmarkExportAck) {
    if let Some(hooks) = RESULTS_HOOKS.get() {
        (hooks.update_export)(run_id, acknowledgement);
        lock(&SCREEN).exported(run_id, acknowledgement);
    }
}

pub fn benchmark_results_key(key: u8) -> bool {
    RESULTS_KEYS.contains(&key)
}

pub fn poll_benchmark_results_keys(down: &[u8]) -> bool {
    // No card before a run was asked for: the input poll pays one load in normal play.
    requested() && RESULTS_HOOKS.get().is_some() && lock(&SCREEN).poll(down, Instant::now())
}

pub fn install_benchmark_session_hooks(
    hooks: BenchmarkSessionHooks,
) -> Result<(), BenchmarkSessionHooks> {
    SESSION_HOOKS.set(hooks)
}

/// Install the benchmark evidence sink for this title process.
pub fn install_benchmark_flight_hooks(
    hooks: BenchmarkFlightHooks,
) -> Result<(), BenchmarkFlightHooks> {
    BENCHMARK_HOOKS.set(hooks)
}

/// Hash the actual parsed bytes with the benchmark contract's route identity domain.
pub fn benchmark_route_hash(bytes: &[u8]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"pengvin-benchmark-route-v1\0");
    hash.update(crate::flight_check::DENSE_CITY_AREA.as_bytes());
    hash.update(b"\0");
    hash.update(bytes);
    hash.finalize().to_hex().to_string()
}

pub fn builtin_benchmark_route_hash() -> String {
    rush_hour::hash()
}

pub(crate) fn requested() -> bool {
    BENCHMARK_ACTIVATED.load(Ordering::SeqCst)
}

/// A benchmark was asked for: the flight starts ticking, and a held script hook is released.
pub fn activate() {
    ASKS.fetch_add(1, Ordering::SeqCst);
    BENCHMARK_ACTIVATED.store(true, Ordering::SeqCst);
    crate::script_hook::release_held();
}

pub(crate) fn asks() -> u64 {
    ASKS.load(Ordering::SeqCst)
}

pub(crate) fn settled(landing_armed: bool) -> bool {
    !landing_armed
        && story_hold().is_none()
        && !BENCHMARK_PREPARING.load(Ordering::SeqCst)
        && !BENCHMARK_LOADING.load(Ordering::SeqCst)
        && lock(&BENCHMARK_PREPARATION).is_none()
        && lock(&BENCHMARK_PREPARATION_ERROR)
            .as_ref()
            .is_none_or(|(until, _)| Instant::now() >= *until)
}

pub(crate) fn stand_down() {
    BENCHMARK_ACTIVATED.store(false, Ordering::SeqCst);
}

pub fn benchmark_title_build_id(info: &pengvin_pe::ImageInfo) -> String {
    let codeview = info
        .codeview
        .as_ref()
        .map_or_else(|| "no-codeview".to_owned(), pengvin_pe::CodeViewInfo::symbol_key);
    format!("pe-{:08x}-{:08x}-{codeview}", info.timestamp, info.size_of_image)
}

pub(crate) fn configure_benchmark_probe(sample: fn() -> u64) {
    let _ = PRESENT_COUNT_READER.set(sample);
}

/// Read the most recently assigned run-local base present attempt ID, if one exists.
pub fn install_benchmark_present_id_reader(
    reader: fn() -> Option<u64>,
) -> Result<(), fn() -> Option<u64>> {
    PRESENT_ID_READER.set(reader)
}

fn latest_present_id() -> Option<u64> {
    PRESENT_ID_READER.get().and_then(|reader| reader())
}

fn present_count() -> Option<u64> {
    PRESENT_COUNT_READER.get().map(|reader| reader())
}

pub(crate) fn enable_benchmark() {
    BENCHMARK_READY.store(true, Ordering::Release);
}

pub fn benchmark_curtain_active() -> bool {
    BENCHMARK_LOADING.load(Ordering::Acquire) || BENCHMARK_PREPARING.load(Ordering::Acquire)
}

pub fn benchmark_preparation_error() -> Option<Arc<str>> {
    // Only a requested run can fail to prepare: every present before one pays a load, not the lock.
    if !requested() {
        return None;
    }
    lock(&BENCHMARK_PREPARATION_ERROR)
        .as_ref()
        .filter(|(until, _)| Instant::now() < *until)
        .map(|(_, reason)| Arc::clone(reason))
}

pub fn benchmark_availability() -> BenchmarkAvailability {
    if BENCHMARK_READY.load(Ordering::Acquire)
        && BENCHMARK_HOOKS.get().is_some()
        && SESSION_HOOKS.get().is_some()
    {
        BenchmarkAvailability::Available
    } else {
        BenchmarkAvailability::Unavailable("benchmark instrumentation is unavailable".into())
    }
}

pub(super) fn benchmark_conditions(n: &impl World, ped: Ped) {
    n.set_clock(BENCHMARK_CLOCK.0, BENCHMARK_CLOCK.1);
    n.set_weather(super::downtown::joaat(BENCHMARK_WEATHER.as_bytes()));
    n.max_wanted_level(BENCHMARK_MAX_WANTED_LEVEL);
    n.invincible(ped, BENCHMARK_INVINCIBLE);
}

enum Course {
    RushHour,
    Camera { file: String, areas: Vec<Area> },
}

impl Course {
    fn start(&self) -> ([f32; 3], f32) {
        match self {
            Self::RushHour => (rush_hour::START, std::f32::consts::FRAC_PI_2),
            Self::Camera { areas, .. } => {
                let (to, pose) = benchmark_start(&areas[0]).expect("a certified warmup start");
                (to, pose.heading.to_radians())
            }
        }
    }
}

struct BenchmarkRoute {
    course: Course,
    hash: String,
    window: Measurement,
    session_id: String,
    last_run: u64,
    shader_object_cache: Option<ShaderObjectCache>,
}

fn benchmark_route(session: SessionView, launch: bool) -> Result<BenchmarkRoute, String> {
    if session.session_id.trim().is_empty() {
        return Err("the benchmark session has no ID".into());
    }
    let (course, hash, window) = if launch && !session.route_path.as_os_str().is_empty() {
        let file = session.route_path.display().to_string();
        let source = std::fs::read_to_string(&session.route_path)
            .map_err(|why| format!("reading benchmark route {file}: {why}"))?;
        let hash = benchmark_route_hash(source.as_bytes());
        let areas = parse_route(&source)?;
        let [area] = areas.as_slice() else {
            return Err("a benchmark needs one continuous route".into());
        };
        if benchmark_start(area).is_none() {
            return Err("the benchmark player spawn must start beneath the warmup camera".into());
        }
        let window = measurement(&area.route)?;
        if !window.has_markers
            || window.start <= 0.0
            || hold(&area.route) != 0.0
            || Duration::try_from_secs_f32(length(&area.route)).is_err()
        {
            return Err("a benchmark needs a moving warmup and both measurement markers".into());
        }
        (Course::Camera { file, areas }, hash, window)
    } else {
        let window = Measurement {
            start: f64::from(WARMUP),
            end: f64::from(WARMUP + DURATION),
            has_markers: true,
        };
        (Course::RushHour, builtin_benchmark_route_hash(), window)
    };
    Ok(BenchmarkRoute {
        course,
        hash,
        window,
        session_id: session.session_id,
        last_run: session.last_run,
        shader_object_cache: None,
    })
}

impl BenchmarkFlightHooks {
    fn now(self) -> u64 {
        let absolute_ns = pengvin_linux::clock::monotonic().as_nanos() as u64;
        absolute_ns.saturating_sub(self.origin_ns)
    }

    fn emit(self, event: BenchmarkFlightEvent) {
        (self.event)(self.now(), event);
    }
}

#[derive(Clone, Copy)]
enum BenchmarkPhase {
    Warmup,
    Measured { start_ns: u64 },
    Cooldown { measured_start_ns: u64, start_ns: u64 },
}

struct Benchmark {
    hooks: BenchmarkFlightHooks,
    phase: BenchmarkPhase,
    measured: f32,
    cooldown: f32,
    landed: bool,
    run_id: String,
    shader_object_cache: Option<ShaderObjectCache>,
    started: bool,
    unfocused_since_ns: Option<u64>,
}

impl Benchmark {
    fn new(route: &BenchmarkRoute, hooks: BenchmarkFlightHooks) -> Self {
        let index = RUN_INDEX
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |index| {
                index.max(route.last_run).checked_add(1)
            })
            .expect("benchmark run index exhausted")
            .max(route.last_run)
            + 1;
        (hooks.route_hash)(route.hash.clone());
        Self {
            hooks,
            phase: BenchmarkPhase::Warmup,
            measured: route.window.start as f32,
            cooldown: route.window.end as f32,
            landed: false,
            run_id: format!("{}-{index}", route.session_id),
            shader_object_cache: route.shader_object_cache.clone(),
            started: false,
            unfocused_since_ns: None,
        }
    }

    fn start_run(&mut self, origin: BenchmarkOrigin, launch: bool) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let epoch = self.hooks.now();
        if let Some(session) = SESSION_HOOKS.get() {
            (session.start_present_sampling)(&BenchmarkStart {
                run_id: &self.run_id,
                epoch,
                origin,
                launch,
                shader_object_cache: self.shader_object_cache.as_ref(),
            });
        }
        self.record(epoch, BenchmarkSessionEvent::RunStarted);
    }

    fn record(&self, at_ns: u64, event: BenchmarkSessionEvent) {
        if let Some(session) = SESSION_HOOKS.get() {
            (session.event)(&self.run_id, at_ns, event);
        }
    }

    fn emit(&self, at_ns: u64, event: BenchmarkFlightEvent) {
        match event {
            BenchmarkFlightEvent::SegmentStarted { segment } => pengvin_core::cuts::lap::flying(Some(segment)),
            BenchmarkFlightEvent::RouteAborted | BenchmarkFlightEvent::RunEnded { .. } => pengvin_core::cuts::lap::flying(None),
            BenchmarkFlightEvent::SegmentEnded { .. } | BenchmarkFlightEvent::CameraRetaken => {}
        }
        (self.hooks.event)(at_ns, event);
        self.record(at_ns, BenchmarkSessionEvent::Flight(event));
    }

    fn emit_now(&self, event: BenchmarkFlightEvent) {
        self.emit(self.hooks.now(), event);
    }

    fn end_focus_loss(&mut self, now: u64) {
        if let Some(start_ns) = self.unfocused_since_ns.take() {
            self.record(now, BenchmarkSessionEvent::FocusLost { start_ns });
        }
    }

    fn set_curtain(&self, shown: bool, reason: &str, reveal: Option<(u32, Pose)>) {
        update_curtain(&BENCHMARK_LOADING, shown, || {
            let at_ns = self.hooks.now();
            let present_id = latest_present_id();
            let present_count = present_count();
            tracing::info!(
                event = "benchmark_curtain",
                run_id = %self.run_id,
                at_ns,
                present_id,
                present_count,
                shown,
                reason,
                "benchmark loading curtain changed"
            );
            if let Some((frame, pose)) = reveal {
                tracing::info!(
                    event = "benchmark_first_flight_pose",
                    run_id = %self.run_id,
                    at_ns,
                    present_id,
                    present_count,
                    frame,
                    camera_xyz = ?pose.at,
                    heading_deg = pose.heading,
                    pitch_deg = pose.pitch,
                    velocity_mps = ?pose.velocity,
                    speed_mps = speed(pose.velocity),
                    "benchmark first flight pose at curtain-off"
                );
            }
        });
    }

    fn advance(&mut self, time: f32, now: u64, loading: bool, focused: bool) -> Option<f32> {
        if focused {
            self.end_focus_loss(now);
        } else {
            self.unfocused_since_ns.get_or_insert(now);
        }
        if loading {
            return None;
        }
        let (at, from, to, phase, session) = match self.phase {
            BenchmarkPhase::Warmup if time >= self.measured => (
                self.measured,
                BenchmarkSegment::Warmup,
                BenchmarkSegment::Measured,
                BenchmarkPhase::Measured { start_ns: now },
                BenchmarkSessionEvent::MeasureOpened,
            ),
            BenchmarkPhase::Measured { start_ns } if time >= self.cooldown => (
                self.cooldown,
                BenchmarkSegment::Measured,
                BenchmarkSegment::Cooldown,
                BenchmarkPhase::Cooldown { measured_start_ns: start_ns, start_ns: now },
                BenchmarkSessionEvent::MeasureClosed,
            ),
            _ => return None,
        };
        tracing::info!(
            event = "benchmark_measurement_boundary",
            run_id = %self.run_id,
            at_ns = now,
            present_id = latest_present_id(),
            present_count = present_count(),
            opened = to == BenchmarkSegment::Measured,
            route_seconds = at,
            "benchmark measured window changed"
        );
        self.emit(now, BenchmarkFlightEvent::SegmentEnded { segment: from });
        self.record(now, session);
        self.emit(now, BenchmarkFlightEvent::SegmentStarted { segment: to });
        self.phase = phase;
        Some(at)
    }

    fn close(&self) -> Option<BenchmarkEnd> {
        let BenchmarkPhase::Cooldown { measured_start_ns, start_ns } = self.phase else {
            return None;
        };
        let now = self.hooks.now();
        self.emit(now, BenchmarkFlightEvent::SegmentEnded { segment: BenchmarkSegment::Cooldown });
        self.record(now, BenchmarkSessionEvent::FlightFinished);
        Some(BenchmarkEnd::Finished { start_ns: measured_start_ns, end_ns: start_ns })
    }
}

fn update_curtain(curtain: &AtomicBool, shown: bool, record: impl FnOnce()) {
    if curtain.swap(shown, Ordering::AcqRel) != shown {
        record();
    }
}

fn speed([x, y, z]: [f32; 3]) -> f32 {
    x.hypot(y).hypot(z)
}

fn benchmark_start(area: &Area) -> Option<([f32; 3], Pose)> {
    let player = area.player?;
    let camera = pose(&area.route, 0.0);
    (player[..2] == camera.at[..2]).then_some((player, camera))
}

fn at_destination(p: [f32; 3], to: [f32; 3]) -> bool {
    (p[0] - to[0]).hypot(p[1] - to[1]) <= ARRIVE_M
}

#[derive(Debug, PartialEq)]
enum Warmup {
    Loading,
    Displaced,
    Ready([f32; 3]),
}

fn warmup_streaming(
    ped_exists: bool,
    in_menu: bool,
    elapsed: Duration,
    destination: [f32; 3],
    loaded_position: impl FnOnce() -> Option<[f32; 3]>,
) -> Result<Warmup, &'static str> {
    if in_menu || !ped_exists {
        return Err("the player left gameplay while loading the warmup");
    }
    if elapsed >= boot_limit() {
        return Err("warmup streaming timed out");
    }
    // The title can restore the save position after acknowledging the teleport.
    Ok(match loaded_position() {
        None => Warmup::Loading,
        Some(p) if at_destination(p, destination) => Warmup::Ready(p),
        Some(_) => Warmup::Displaced,
    })
}

enum BenchmarkEnd {
    Interrupted,
    Finished { start_ns: u64, end_ns: u64 },
}

pub(crate) struct BenchmarkExit {
    hooks: BenchmarkFlightHooks,
    end: BenchmarkEnd,
    run_id: String,
}

impl BenchmarkExit {
    pub(crate) fn request(self) {
        let hooks = self.hooks;
        self.dispatch(
            hooks.accepted_presents,
            |event| hooks.emit(event),
            hooks.flush,
            || pengvin_win32::psm::end_title("Benchmark flight ended"),
        );
    }

    fn dispatch(
        self,
        accepted_presents: impl FnOnce(u64, u64) -> u64,
        emit: impl FnOnce(BenchmarkFlightEvent),
        flush: impl FnOnce(),
        shutdown: impl FnOnce(),
    ) {
        let outcome = match self.end {
            BenchmarkEnd::Interrupted => BenchmarkRunOutcome::Interrupted,
            BenchmarkEnd::Finished { start_ns, end_ns } => match accepted_presents(start_ns, end_ns) {
                accepted_presents @ 0..=1 => {
                    BenchmarkRunOutcome::NoPresentProgress { accepted_presents }
                }
                _ => BenchmarkRunOutcome::Completed,
            },
        };
        let event = BenchmarkFlightEvent::RunEnded { outcome };
        emit(event);
        if let Some(session) = SESSION_HOOKS.get().filter(|_| !self.run_id.is_empty()) {
            let flight = BenchmarkSessionEvent::Flight(event);
            (session.event)(&self.run_id, self.hooks.now(), flight);
            (session.stop_present_sampling)(&self.run_id);
        }
        if self.run_id.is_empty() {
            flush();
            shutdown();
        }
    }
}

pub(crate) struct Flight {
    course: Course,
    phase: Phase,
    benchmark: Option<Benchmark>,
    return_to: Option<PlayerPosition>,
    origin: BenchmarkOrigin,
    launch: bool,
}

struct PlayerPosition {
    ped: Ped,
    at: [f32; 3],
    heading: f32,
    look: Option<rico::turn::SavedPlayerLook>,
    clock: Option<(u32, u32)>,
    weather: Option<std::num::NonZeroU32>,
    conditions_applied: bool,
    _control: BenchmarkControl,
}

static STORY_HOLD: Mutex<Option<[f32; 3]>> = Mutex::new(None);

fn story_hold() -> pengvin_probe::MutexGuard<'static, Option<[f32; 3]>> {
    STORY_HOLD.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn story_saves_held() -> bool {
    benchmark_controls_player() || story_hold().is_some()
}

pub fn story_save_loaded() {
    if story_hold().take().is_some() {
        tracing::info!("benchmark: a story save was loaded, story saves are written again");
    }
}

fn release_story_hold(ped_exists: bool, n: &Natives<'_>) {
    if !ped_exists || benchmark_controls_player() {
        return;
    }
    let Some(home) = *story_hold() else {
        return;
    };
    if !at_destination(n.coords(n.player()), home) {
        return;
    }
    let mut hold = story_hold();
    if *hold == Some(home) {
        *hold = None;
        tracing::info!(
            "benchmark: the player is back where the benchmark took them, story saves are written again"
        );
    }
}

impl PlayerPosition {
    fn capture(n: &Natives<'_>) -> Self {
        let ped = n.player();
        let at = n.coords(ped);
        let heading = n.heading(ped);
        let (hours, minutes) = n.clock();
        let clock = ((0..24).contains(&hours) && (0..60).contains(&minutes))
            .then_some((hours as u32, minutes as u32));
        Self {
            ped,
            at,
            heading,
            look: None,
            clock,
            weather: std::num::NonZeroU32::new(call(n, Native::GetWeather, &[], 1)[0] as u32),
            conditions_applied: false,
            _control: BenchmarkControl::take(),
        }
    }

    fn restore_conditions(&mut self, n: &Natives<'_>, same_player: bool) {
        if !std::mem::take(&mut self.conditions_applied) {
            return;
        }
        // The bridge cannot read seconds, the weather blend, or invincibility; write them back.
        if let Some((hours, minutes)) = self.clock {
            n.set_clock(hours, minutes);
        }
        if let Some(weather) = self.weather {
            n.set_weather(weather.get());
        }
        n.max_wanted_level(TITLE_MAX_WANTED_LEVEL);
        if same_player {
            n.invincible(self.ped, false);
        }
    }
}

pub(crate) fn benchmark_gameplay_ready(ped_exists: bool, n: &Natives<'_>) -> bool {
    ped_exists && n.collision_loaded(n.player())
}

// During initial loading the title can briefly report collision around a temporary
// player, then return to the frontend. Never capture that position for restore.
fn ready_for_warmup(
    since: &mut Option<Instant>,
    origin: BenchmarkOrigin,
    ready: bool,
    now: Instant,
) -> bool {
    if !ready {
        *since = None;
        return false;
    }
    origin == BenchmarkOrigin::InGame
        || now.duration_since(*since.get_or_insert(now)) >= Duration::from_secs(5)
}

/// The intro settle timer: reset whenever any of the title's intro conditions
/// is false, otherwise report whether they have held for `INTRO_SETTLE`.
fn intro_settle(
    since: Option<Instant>,
    loading: bool,
    faded_in: bool,
    load_scene: bool,
    now: Instant,
) -> (Option<Instant>, bool) {
    if loading || !faded_in || load_scene {
        return (None, false);
    }
    let since = since.unwrap_or(now);
    (Some(since), now.duration_since(since) >= INTRO_SETTLE)
}

fn label(areas: &[Area], k: usize) -> String {
    let name = areas[k].name.as_deref().unwrap_or("the route");
    format!("area {}/{} {name}", k + 1, areas.len())
}

pub(crate) fn asked() -> Option<Flight> {
    let script = settings().script.as_ref()?;
    if script.route == super::Route::RushHour {
        let start = Phase::BenchmarkStart { since: Instant::now(), ready_since: None };
        return Some(Flight::new(Course::RushHour, start, BenchmarkOrigin::CommandLine));
    }
    let super::Route::Flight(text) = &script.route else {
        return None;
    };
    if script.benchmark_flight {
        let setup = SESSION_HOOKS
            .get()
            .ok_or_else(|| "no benchmark session hooks".to_owned())
            .and_then(|hooks| (hooks.session)())
            .and_then(|session| benchmark_route(session, true));
        return match (setup, BENCHMARK_HOOKS.get()) {
            (Ok(route), Some(&hooks)) => Some(Flight {
                launch: true,
                ..Flight::benchmark(route, hooks, BenchmarkOrigin::CommandLine)
            }),
            (Err(why), _) => {
                tracing::error!(%why, "benchmark startup is unavailable");
                None
            }
            (_, None) => {
                tracing::error!("benchmark startup has no evidence sink");
                None
            }
        };
    }
    let file = text.to_string();
    match text.read().and_then(|t| parse_route(&t)) {
        Ok(areas) => {
            let wait = Phase::Wait { since: None, ticks: 0 };
            Some(Flight::new(Course::Camera { file, areas }, wait, BenchmarkOrigin::InGame))
        }
        Err(why) => {
            tracing::error!("camera flight: off: {file}: {why}");
            super::lost(format_args!("{file}: {why}"));
            None
        }
    }
}

pub(crate) fn abort_setup() {
    if let Some(&hooks) = BENCHMARK_HOOKS.get() {
        hooks.emit(BenchmarkFlightEvent::RouteAborted);
        BenchmarkExit { hooks, end: BenchmarkEnd::Interrupted, run_id: String::new() }.request();
    } else {
        pengvin_win32::psm::end_title("Benchmark flight setup failed");
    }
}

pub(crate) fn start(flight: Flight) {
    crate::script_hook::process_ms();
    match &flight.course {
        Course::RushHour => tracing::info!("Rush hour: {DURATION} s of gameplay"),
        Course::Camera { file, areas } => tracing::info!(
            "camera flight: {} areas from {file}, {} s in all",
            areas.len(),
            total(areas)
        ),
    }
    let mut slot = lock(&FLIGHT);
    if let Phase::BenchmarkStart { since, .. } = flight.phase
        && flight.launch
    {
        // The input poll sees the frontend before the script hook can tick.
        BENCHMARK_FRONTEND.get_or_init(|| Mutex::new(Some(BenchmarkFrontend::new(since))));
    }
    *slot = Some(flight);
}

pub fn request_benchmark() -> Result<(), String> {
    request_benchmark_from(BenchmarkOrigin::InGame)
}

pub fn request_benchmark_from(origin: BenchmarkOrigin) -> Result<(), String> {
    request(BenchmarkRequest::Start(origin))
}

#[derive(Clone, Copy)]
enum BenchmarkRequest {
    Start(BenchmarkOrigin),
    RunAgain,
}

struct BenchmarkPreparation {
    request: BenchmarkRequest,
    deadline: Instant,
    route: mpsc::Receiver<Result<BenchmarkRoute, String>>,
}

impl BenchmarkPreparation {
    fn poll(&self, now: Instant) -> Option<Result<BenchmarkRoute, String>> {
        match self.route.try_recv() {
            Ok(route) => Some(route),
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err("Benchmark preparation stopped.".into()))
            }
            Err(mpsc::TryRecvError::Empty) if now >= self.deadline => {
                Some(Err("Benchmark preparation timed out.".into()))
            }
            Err(mpsc::TryRecvError::Empty) => None,
        }
    }
}

fn request(request: BenchmarkRequest) -> Result<(), String> {
    if let BenchmarkAvailability::Unavailable(why) = benchmark_availability() {
        return Err(why);
    }
    let session = SESSION_HOOKS.get().ok_or("no benchmark session hooks")?;
    let mut pending = lock(&BENCHMARK_PREPARATION);
    if pending.is_some() {
        return Err("benchmark preparation is already in progress".into());
    }
    benchmark_request_origin(&lock(&FLIGHT), request)?;
    let (ready, route) = mpsc::channel();
    std::thread::Builder::new()
        .name("benchmark-prepare".into())
        .spawn(move || {
            // Run again is prepared already; the call still refuses it when the evidence worker is gone.
            let route = (session.prepare)().and_then(|()| {
                let mut route = benchmark_route((session.session)()?, false)?;
                route.shader_object_cache = (session.observe_shader_object_cache)();
                Ok(route)
            });
            let _ = ready.send(route);
        })
        .map_err(|why| format!("could not start benchmark preparation: {why}"))?;
    *lock(&BENCHMARK_PREPARATION_ERROR) = None;
    BENCHMARK_PREPARING.store(true, Ordering::SeqCst);
    let deadline = Instant::now() + BENCHMARK_PREPARATION_TIMEOUT;
    *pending = Some(BenchmarkPreparation { request, deadline, route });
    drop(pending);
    // After the lock drops: activate() bumps ASKS, so a hold that read the older count releases the hook again.
    activate();
    Ok(())
}

fn service_benchmark_preparation() {
    let mut pending = lock(&BENCHMARK_PREPARATION);
    let Some(preparation) = pending.as_ref() else { return };
    let Some(route) = preparation.poll(Instant::now()) else { return };
    let request = preparation.request;
    *pending = None;
    let result = route.and_then(|route| {
        let hooks = *BENCHMARK_HOOKS.get().ok_or("no benchmark evidence sink")?;
        replace_with_benchmark(&mut lock(&FLIGHT), hooks, request, || Ok(route))
    });
    if let Err(why) = result {
        tracing::warn!(%why, "benchmark preparation failed");
        let until = Instant::now() + BENCHMARK_PREPARATION_NOTICE;
        *lock(&BENCHMARK_PREPARATION_ERROR) = Some((until, why.into()));
        if matches!(request, BenchmarkRequest::RunAgain)
            && let Err(why) = restore_after_benchmark()
        {
            tracing::warn!(%why, "could not restore after benchmark preparation failed");
        }
    }
    BENCHMARK_PREPARING.store(false, Ordering::Release);
}

fn benchmark_request_origin(
    slot: &Option<Flight>,
    request: BenchmarkRequest,
) -> Result<BenchmarkOrigin, String> {
    if slot.as_ref().is_some_and(|flight| !matches!(flight.phase, Phase::Done | Phase::Results)) {
        return Err("a camera flight is already active".into());
    }
    match request {
        BenchmarkRequest::Start(origin) => Ok(origin),
        BenchmarkRequest::RunAgain => slot
            .as_ref()
            .filter(|flight| matches!(flight.phase, Phase::Results))
            .map(|flight| flight.origin)
            .ok_or_else(|| "no benchmark report is ready to repeat".into()),
    }
}

fn replace_with_benchmark(
    slot: &mut Option<Flight>,
    hooks: BenchmarkFlightHooks,
    request: BenchmarkRequest,
    route: impl FnOnce() -> Result<BenchmarkRoute, String>,
) -> Result<(), String> {
    let origin = benchmark_request_origin(slot, request)?;
    let mut flight = Flight::benchmark(route()?, hooks, origin);
    if let Some(previous) = slot.as_mut() {
        flight.return_to = previous.return_to.take();
    }
    *slot = Some(flight);
    Ok(())
}

/// The return teleport needs a running world; an open menu would stall it until the tick cap.
fn title_menu_open() -> bool {
    rico::keyboard_events::capture().menu
}

pub fn restore_after_benchmark() -> Result<(), String> {
    let mut slot = lock(&FLIGHT);
    let flight = slot.as_mut().ok_or("no benchmark flight")?;
    flight.request_restore()?;
    if matches!(flight.phase, Phase::RestoreRequested) && !title_menu_open() {
        BENCHMARK_LOADING.store(true, Ordering::Release);
    }
    Ok(())
}

fn service_results(
    flight: &mut Flight,
    keys: &mut ResultsInput,
    silent: bool,
    now: Instant,
) -> Option<BenchmarkResultsAction> {
    let action = if silent && flight.launch && flight.origin == BenchmarkOrigin::CommandLine {
        Some(BenchmarkResultsAction::ExitTitle)
    } else {
        keys.next_action(now, flight.origin)
    };
    if action == Some(BenchmarkResultsAction::ExitTitle) {
        flight.phase = Phase::ExitRequested;
    }
    action
}

pub(crate) fn service_benchmark_results() {
    service_benchmark_preparation();
    let action = {
        let mut slot = lock(&FLIGHT);
        let Some(flight) = slot.as_mut().filter(|flight| matches!(flight.phase, Phase::Results))
        else {
            return;
        };
        let silent = RESULTS_SILENT.load(Ordering::Acquire);
        service_results(flight, &mut lock(&SCREEN).keys, silent, Instant::now())
    };
    let result = match action {
        Some(BenchmarkResultsAction::BackToGame) => restore_after_benchmark(),
        Some(BenchmarkResultsAction::RunAgain) => {
            request(BenchmarkRequest::RunAgain).or_else(|why| {
                tracing::error!(%why, "benchmark restart failed");
                restore_after_benchmark()
            })
        }
        Some(BenchmarkResultsAction::ExitTitle) => {
            if let Some(hooks) = RESULTS_HOOKS.get() {
                (hooks.before_exit)();
            }
            pengvin_win32::psm::end_title("Benchmark results closed");
            Ok(())
        }
        None => return,
    };
    if let Err(why) = result {
        tracing::error!(%why, "benchmark results action failed");
    }
}

pub(crate) fn tick(
    frame: u32,
    ped_exists: bool,
    n: &Natives<'_>,
    tick_world: bool,
) -> (bool, bool, Option<BenchmarkExit>) {
    if tick_world {
        release_story_hold(ped_exists, n);
    }
    let Ok(mut flight) = FLIGHT.try_lock() else {
        return (true, false, None);
    };
    let Some(flight) = flight.as_mut().filter(|flight| !matches!(flight.phase, Phase::Done)) else {
        return (false, false, None);
    };
    let exit = tick_world.then(|| flight.tick(frame, ped_exists, n)).flatten();
    let looking = match &mut flight.phase {
        Phase::Drive(run) => ped_exists && run.needs_script(n),
        _ => false,
    };
    (true, looking, exit)
}

impl Flight {
    fn new(course: Course, phase: Phase, origin: BenchmarkOrigin) -> Self {
        Flight { course, phase, benchmark: None, return_to: None, origin, launch: false }
    }

    fn benchmark(
        route: BenchmarkRoute,
        hooks: BenchmarkFlightHooks,
        origin: BenchmarkOrigin,
    ) -> Self {
        let benchmark = Some(Benchmark::new(&route, hooks));
        let start = Phase::BenchmarkStart { since: Instant::now(), ready_since: None };
        Flight { benchmark, ..Flight::new(route.course, start, origin) }
    }

    fn request_restore(&mut self) -> Result<(), String> {
        if !matches!(self.phase, Phase::Results) {
            return Err("no benchmark report is ready to leave".into());
        }
        self.phase = if self.return_to.is_some() { Phase::RestoreRequested } else { Phase::Done };
        Ok(())
    }

    fn finish(&mut self, end: BenchmarkEnd) -> Option<BenchmarkExit> {
        super::view_phase::clear();
        self.phase = if self.benchmark.is_some() { Phase::Results } else { Phase::Done };
        if let Some(benchmark) = &mut self.benchmark {
            benchmark.end_focus_loss(benchmark.hooks.now());
            benchmark.set_curtain(false, "flight_ended", None);
        } else {
            BENCHMARK_LOADING.store(false, Ordering::Release);
        }
        stop_benchmark_menu_accept();
        rico::turn::cancel_player_look_exchange();
        let b = self.benchmark.take()?;
        Some(BenchmarkExit { hooks: b.hooks, end, run_id: b.run_id })
    }

    fn abort(&mut self) -> Option<BenchmarkExit> {
        if self.benchmark.is_none() && matches!(self.course, Course::RushHour) {
            super::lost("Rush hour could not reach the starting point");
        }
        if let Some(b) = &self.benchmark {
            b.emit_now(BenchmarkFlightEvent::RouteAborted);
        }
        self.finish(BenchmarkEnd::Interrupted)
    }

    fn startup_timed_out(&mut self) -> Option<BenchmarkExit> {
        if let Some(b) = &self.benchmark {
            b.record(b.hooks.now(), BenchmarkSessionEvent::StartupTimedOut);
        }
        self.abort()
    }

    fn tick(&mut self, frame: u32, ped_exists: bool, n: &Natives<'_>) -> Option<BenchmarkExit> {
        let title = Title(n.title_base());
        let in_menu = self.benchmark.is_some() && rico::keyboard_events::capture().menu;
        match &mut self.phase {
            Phase::Done | Phase::Results | Phase::ExitRequested => {}
            Phase::BenchmarkStart { since, ready_since } => {
                if let Some(benchmark) = &mut self.benchmark {
                    benchmark.start_run(self.origin, self.launch);
                }
                let gameplay =
                    pengvin_win32::window::focused() && benchmark_gameplay_ready(ped_exists, n);
                let ready = !in_menu && gameplay;
                if ready && ready_since.is_none() {
                    stop_benchmark_menu_accept();
                }
                if ready_for_warmup(ready_since, self.origin, ready, Instant::now()) {
                    if let Some(benchmark) = &self.benchmark {
                        benchmark.set_curtain(true, "prepare_warmup", None);
                    }
                    if self.benchmark.is_some() && self.return_to.is_none() {
                        let state = PlayerPosition::capture(n);
                        if !state.at.into_iter().chain([state.heading]).all(f32::is_finite) {
                            tracing::error!("benchmark startup: gameplay position could not be saved");
                            return self.abort();
                        }
                        story_hold().get_or_insert(state.at);
                        self.return_to = Some(state);
                        if rico::turn::request_player_look_snapshot() {
                            self.phase = Phase::CaptureLook { since: Instant::now() };
                            return None;
                        }
                        tracing::warn!("benchmark startup: the player camera snapshot is unavailable");
                    }
                    self.teleport_to_start(frame, n, None);
                } else if since.elapsed() >= boot_limit() {
                    tracing::error!(
                        "benchmark startup: timed out waiting for gameplay or a new frontend state"
                    );
                    return self.startup_timed_out();
                }
            }
            Phase::CaptureLook { since } => {
                if !ped_exists || in_menu {
                    return self.abort();
                }
                if let Some(look) = rico::turn::take_player_look_snapshot() {
                    self.return_to.as_mut().expect("a saved player").look = Some(look);
                    self.teleport_to_start(frame, n, None);
                } else if since.elapsed() >= CAMERA_EXCHANGE_LIMIT {
                    rico::turn::cancel_player_look_exchange();
                    tracing::warn!("benchmark startup: the player camera snapshot timed out");
                    self.teleport_to_start(frame, n, None);
                }
            }
            Phase::Wait { since, ticks } => {
                if !ped_exists || in_menu {
                    (*since, *ticks) = (None, 0);
                    return None;
                }
                let up = *since.get_or_insert_with(Instant::now);
                *ticks += 1;
                if up.elapsed() < AFTER || *ticks < AFTER_TICKS {
                    return None;
                }
                let Course::Camera { areas, .. } = &self.course else { unreachable!() };
                let to = areas[0].player.expect("the first area has a player place");
                say(frame, format_args!("the player sent to {}", xyz(to)));
                let trip = Teleport::new(n, to, 0.0);
                self.phase = Phase::Teleport { trip, loading_since: None };
            }
            Phase::Teleport { trip, loading_since } => {
                let expired = loading_since.is_some_and(|since| since.elapsed() >= boot_limit());
                let loading = self.benchmark.is_some() || matches!(self.course, Course::RushHour);
                if loading && (in_menu || !ped_exists || expired) {
                    if expired {
                        tracing::error!(
                            "benchmark warmup collision streaming timed out during teleport retry"
                        );
                    }
                    halt(n);
                    return self.abort();
                }
                let waited = trip.waited + 1;
                match trip.step(n, loading) {
                    Arrival::Under => {}
                    Arrival::Not(p) => {
                        tracing::error!(
                            "camera flight: off: the player is not at its place after {waited} ticks (at {}), {}",
                            xy(p),
                            stamp(frame)
                        );
                        return self.abort();
                    }
                    Arrival::There { at: p, was_active, acknowledged } => {
                        say(frame, format_args!("the player arrived after {waited} ticks at {}", xyz(p)));
                        if let Some(benchmark) = &self.benchmark {
                            tracing::info!(
                                event = "benchmark_teleport_completed",
                                run_id = %benchmark.run_id,
                                at_ns = benchmark.hooks.now(),
                                frame,
                                destination_xyz = ?trip.to,
                                player_xyz = ?p,
                                waited_ticks = waited,
                                teleport_was_active = was_active,
                                teleport_update_acknowledged = acknowledged,
                                "benchmark player arrived at the warmup start"
                            );
                        }
                        if !loading {
                            return self.begin_flight(frame, n, &title);
                        }
                        n.request_collision(trip.to);
                        self.phase = Phase::Load {
                            since: loading_since.unwrap_or_else(Instant::now),
                            intro_since: None,
                            ready_at: None,
                        };
                    }
                }
            }
            Phase::Load { since, intro_since, ready_at } => {
                let to = self.course.start().0;
                if ready_at.is_some_and(|at| at.elapsed() >= boot_limit()) {
                    tracing::error!("benchmark startup: the title's intro did not settle");
                    return self.startup_timed_out();
                }
                // Once collision is ready, the intro has its own budget:
                // passing zero keeps the collision timeout out of the wait.
                let elapsed = if ready_at.is_some() { Duration::ZERO } else { since.elapsed() };
                let streaming = warmup_streaming(ped_exists, in_menu, elapsed, to, || {
                    if title.streaming_focus() != 0 {
                        return None;
                    }
                    let ped = n.player();
                    n.collision_loaded(ped).then(|| n.coords(ped))
                });
                match streaming {
                    Ok(Warmup::Loading) => *intro_since = None,
                    Ok(Warmup::Displaced) => {
                        *intro_since = None;
                        let started = *since;
                        tracing::warn!(
                            "benchmark player moved during streaming, retrying the warmup teleport"
                        );
                        self.teleport_to_start(frame, n, Some(started));
                    }
                    Ok(Warmup::Ready(position)) => {
                        let now = Instant::now();
                        // The intro budget starts when collision first reports
                        // ready: slow streaming must not eat into it.
                        ready_at.get_or_insert(now);
                        // The title's intro can begin after gameplay is first
                        // reported; its camera then takes the flight over.
                        // Wait for the loading screen to clear and the screen
                        // to fade in, steadily, before starting.
                        let loading = flag(n, Native::GetIsLoadingScreenActive, &[]);
                        let faded_in = flag(n, Native::IsScreenFadedIn, &[]);
                        let load_scene = flag(n, Native::IsLoadSceneActive, &[]);
                        let (intro_from, settled) =
                            intro_settle(*intro_since, loading, faded_in, load_scene, now);
                        *intro_since = intro_from;
                        if !settled {
                            return None;
                        }
                        if matches!(self.course, Course::RushHour) {
                            if let Some(state) = &mut self.return_to {
                                state.conditions_applied = true;
                            }
                            self.phase = Phase::Drive(Box::new(rush_hour::Run::prepare(n)));
                            return None;
                        }
                        let benchmark = self.benchmark.as_ref().expect("benchmark streaming phase");
                        tracing::info!(
                            event = "benchmark_streaming_ready",
                            run_id = %benchmark.run_id,
                            at_ns = benchmark.hooks.now(),
                            frame,
                            player_xyz = ?position,
                            readiness_signal = "HAS_COLLISION_LOADED_AROUND_ENTITY",
                            collision_loaded = true,
                            loading_screen = loading,
                            screen_faded_in = faded_in,
                            load_scene_active = load_scene,
                            intro_settled = settled,
                            "benchmark warmup collision is ready"
                        );
                        return self.begin_flight(frame, n, &title);
                    }
                    Err(why) => {
                        tracing::error!(%why, "benchmark warmup streaming failed");
                        return self.abort();
                    }
                }
            }
            Phase::RestoreRequested => {
                let state = self.return_to.as_mut().expect("a saved gameplay position");
                if !ped_exists || n.player() != state.ped {
                    state.restore_conditions(n, false);
                    tracing::error!("benchmark restore: the original player is unavailable");
                    self.finish(BenchmarkEnd::Interrupted);
                    self.phase = Phase::Done;
                    self.return_to = None;
                } else if title_menu_open() {
                    // Never dim the menu the player has to close before the world runs again.
                    BENCHMARK_LOADING.store(false, Ordering::Release);
                } else {
                    state.restore_conditions(n, true);
                    let (at, heading) = (state.at, state.heading);
                    BENCHMARK_LOADING.store(true, Ordering::Release);
                    self.phase = Phase::Restore(Teleport::new(n, at, heading));
                }
            }
            Phase::Restore(tp) => {
                if title_menu_open() {
                    halt(n);
                    BENCHMARK_LOADING.store(false, Ordering::Release);
                    self.phase = Phase::RestoreRequested;
                    return None;
                }
                if !ped_exists {
                    halt(n);
                    self.finish_restore(false);
                    return None;
                }
                match tp.step(n, true) {
                    Arrival::Under => {}
                    Arrival::There { .. } => {
                        let at = self.return_to.as_ref().expect("a saved gameplay position").at;
                        n.request_collision(at);
                        self.phase = Phase::RestoreLoad { since: Instant::now() };
                    }
                    Arrival::Not(_) => {
                        tracing::error!("benchmark restore: the return teleport failed");
                        self.finish_restore(false);
                    }
                }
            }
            Phase::RestoreLoad { since } => {
                let state = self.return_to.as_mut().expect("a saved gameplay position");
                if !ped_exists || n.player() != state.ped || since.elapsed() >= BENCHMARK_BOOT_LIMIT
                {
                    tracing::error!(
                        "benchmark restore: the original player or collision is unavailable"
                    );
                    self.finish_restore(false);
                } else if n.collision_loaded(state.ped) {
                    put(n, state.ped, state.at);
                    turn_to(n, state.ped, state.heading);
                    if let Some(look) = state.look.take() {
                        rico::turn::restore_player_look(look);
                        self.phase = Phase::RestoreLook { since: Instant::now() };
                    } else {
                        self.finish_restore(false);
                    }
                }
            }
            Phase::RestoreLook { since } => {
                if let Some(applied) = rico::turn::player_look_restored() {
                    self.finish_restore(applied);
                } else if since.elapsed() >= CAMERA_EXCHANGE_LIMIT {
                    self.finish_restore(false);
                }
            }
            Phase::Drive(run) => match run.tick(n, ped_exists && !in_menu) {
                Ok(rush_hour::Step::Loading) => {}
                Ok(rush_hour::Step::Settling) => {
                    if let Some(b) = &self.benchmark {
                        b.set_curtain(false, "warmup_ready", None);
                    }
                }
                Ok(rush_hour::Step::Started) => {
                    if let Some(b) = &self.benchmark {
                        b.emit_now(warmup_started());
                    }
                }
                Ok(rush_hour::Step::Playing(time)) => {
                    if let Some(b) = &mut self.benchmark {
                        b.advance(time, b.hooks.now(), false, pengvin_win32::window::focused());
                    }
                    if time < WARMUP + DURATION + COOLDOWN {
                        return None;
                    }
                    run.release(n);
                    if let Some(b) = &self.benchmark {
                        let Some(closed) = b.close() else {
                            return self.abort();
                        };
                        return self.finish(closed);
                    }
                    self.phase = Phase::Done;
                    super::ended(super::End::Done);
                }
                Err(why) => {
                    run.release(n);
                    tracing::error!(%why, "Rush hour interrupted");
                    if self.benchmark.is_none() {
                        super::lost(why);
                    }
                    return self.abort();
                }
            },
            Phase::Fly(f) => {
                let Course::Camera { areas, .. } = &self.course else { unreachable!() };
                let loading = self.benchmark.is_some() && benchmark_curtain_active();
                let mut t = if loading { 0.0 } else { f.made.elapsed().as_secs_f32() };
                let removed = ped_exists
                    && camera_call(n, Native::DoesCamExist, f.camera, &[], 1) as u32 == 0;
                if !ped_exists || removed || in_menu {
                    end(f, n, &title, ped_exists);
                    let why = if !ped_exists {
                        "the player's ped went away"
                    } else if removed {
                        if let Some(b) = &self.benchmark {
                            b.emit_now(BenchmarkFlightEvent::CameraRetaken);
                        }
                        "the title removed the camera"
                    } else {
                        "the title opened its menu"
                    };
                    tracing::error!(in_menu, "camera flight: lost: {why} {t:.1} s in, {}", stamp(frame));
                    super::lost(format_args!("{why} {t:.1} s in"));
                    return self.abort();
                }
                if let Some(b) = &mut self.benchmark {
                    if title.read(f.director + RENDER_STATE) > 1 {
                        end(f, n, &title, true);
                        b.emit_now(BenchmarkFlightEvent::CameraRetaken);
                        tracing::error!(
                            "camera flight: lost: the title stopped rendering the script camera, {}",
                            stamp(frame)
                        );
                        return self.abort();
                    }
                    let focused = pengvin_win32::window::focused();
                    if let Some(at) = b.advance(t, b.hooks.now(), loading, focused) {
                        f.made = Instant::now().checked_sub(Duration::from_secs_f32(at)).unwrap();
                        t = at;
                    }
                }
                while let Some(at) = mark(areas, f.marks)
                    && t >= at
                {
                    let (k, starts) = (f.marks / 2, f.marks % 2 == 0);
                    if starts || areas[k].name.is_some() {
                        super::stretch_end();
                    }
                    if f.marks == 0 {
                        say(frame, format_args!("start"));
                    }
                    if areas[k].name.is_some() {
                        let (area, at) = (label(areas, k), n.coords(f.player));
                        if starts && f.moving.as_ref().is_some_and(|m| m.0 == k) {
                            let at = xy(at);
                            warn(frame, format_args!("{area}: the player is not at its place at the start (at {at})"));
                        }
                        let what = if starts { "start" } else { "done" };
                        say(frame, format_args!("{area}: {what}, the player at {}", xyz(at)));
                    }
                    f.marks += 1;
                }
                let k = area_at(areas, t).0;
                if k != f.area {
                    f.area = k;
                    if let Some(to) = areas[k].player {
                        if let Some((j, _)) = f.moving.take() {
                            halt(n);
                            let area = label(areas, j);
                            warn(frame, format_args!("{area}: the player's teleport was not done at the cut"));
                        }
                        n.freeze(f.player, false);
                        f.moving = Some((k, Teleport::new(n, to, 0.0)));
                        say(frame, format_args!("{}: the player sent to {}", label(areas, k), xyz(to)));
                    }
                }
                if let Some((k, tp)) = &mut f.moving {
                    let (area, waited) = (label(areas, *k), tp.waited + 1);
                    let arrival = tp.step(n, false);
                    if let Arrival::There { at: p, .. } | Arrival::Not(p) = arrival {
                        n.freeze(f.player, true);
                        f.moving = None;
                        if matches!(arrival, Arrival::There { .. }) {
                            let at = xyz(p);
                            say(frame, format_args!("{area}: the player arrived after {waited} ticks at {at}"));
                        } else {
                            let at = xy(p);
                            warn(frame, format_args!("{area}: the player is not at its place after {waited} ticks (at {at})"));
                        }
                    }
                }
                if t >= total(areas) {
                    if let Some(b) = &mut self.benchmark
                        && matches!(b.phase, BenchmarkPhase::Cooldown { .. })
                        && !b.landed
                    {
                        let last = areas[0].route.last().expect("a parsed route has waypoints");
                        let last = stationary_pose(last);
                        super::view_phase::clear();
                        place(n, f.camera, &last);
                        title.focus(last.at, last.velocity);
                        b.landed = true;
                        return None;
                    }
                    if let Some(closed) = self.benchmark.as_ref().and_then(Benchmark::close) {
                        end(f, n, &title, true);
                        say(frame, format_args!("done, retimed={}", super::view_phase::retimed_count()));
                        return self.finish(closed);
                    }
                    end(f, n, &title, true);
                    if areas.last().is_some_and(|a| a.name.is_none()) {
                        super::stretch_end();
                    }
                    let held_back = HELD_BACK.load(Ordering::Relaxed);
                    say(
                        frame,
                        format_args!(
                            "done, retakes={}, held_back={held_back}, retimed={}",
                            f.retakes,
                            super::view_phase::retimed_count()
                        ),
                    );
                    super::ended(super::End::Done);
                    return self.finish(BenchmarkEnd::Interrupted);
                }
                let p = flight_pose(areas, t);
                if self.benchmark.is_none()
                    && super::checking_view()
                    && super::advance((t * 1000.0 / total(areas)) as u32)
                    && let Err(reason) = super::observe(n, Scene::Flight, Some(p.at))
                {
                    super::lost(reason);
                    return self.abort();
                }
                place(n, f.camera, &p);
                if !loading && f.moving.is_none() {
                    let start = total(&areas[..k]);
                    let route = &areas[k].route;
                    let moving_window = start + hold(route)..start + length(route);
                    super::view_phase::record(n, f.camera, &p, areas, f.made, moving_window);
                } else {
                    super::view_phase::clear();
                }
                title.focus(p.at, p.velocity);
                let state = title.read(f.director + RENDER_STATE);
                if state > 1 {
                    title.render(f.director, true);
                    f.retakes += 1;
                    if f.retakes <= 5 {
                        let retakes = f.retakes;
                        warn(frame, format_args!("the title stopped rendering it (state {state}) past the guard; taken back ({retakes})"));
                    }
                }
                if f.logged.elapsed() >= LOG_EVERY {
                    f.logged = Instant::now();
                    let (at, heading, pitch) = (xyz(p.at), p.heading, p.pitch);
                    say(frame, format_args!("t={t:.1} {at} heading={heading:.1} pitch={pitch:.1}"));
                }
                if loading && let Some(benchmark) = &self.benchmark {
                    f.made = Instant::now();
                    benchmark.set_curtain(false, "warmup_ready", Some((frame, p)));
                }
            }
        }
        None
    }

    fn teleport_to_start(&mut self, frame: u32, n: &Natives<'_>, loading_since: Option<Instant>) {
        let (to, heading) = self.course.start();
        tracing::info!(event = "benchmark_teleport_requested", frame, destination_xyz = ?to,
            heading_rad = heading, "benchmark requested teleport to the warmup start");
        self.phase = Phase::Teleport { trip: Teleport::new(n, to, heading), loading_since };
    }

    fn finish_restore(&mut self, camera_restored: bool) {
        rico::turn::cancel_player_look_exchange();
        if !camera_restored {
            tracing::warn!("benchmark restore: the original player camera restore is unproven");
        }
        self.return_to = None;
        self.phase = Phase::Done;
        BENCHMARK_LOADING.store(false, Ordering::Release);
    }

    fn begin_flight(&mut self, frame: u32, n: &Natives<'_>, title: &Title) -> Option<BenchmarkExit> {
        match self.begin(frame, n, title) {
            Ok(flying) => {
                super::marker();
                self.phase = Phase::Fly(flying);
                if let Some(b) = &self.benchmark {
                    b.emit_now(warmup_started());
                }
                None
            }
            Err(why) => {
                tracing::error!("camera flight: off: {why}, {}", stamp(frame));
                self.abort()
            }
        }
    }

    fn begin(&mut self, frame: u32, n: &Natives<'_>, title: &Title) -> Result<Flying, String> {
        let Course::Camera { areas, .. } = &self.course else { unreachable!() };
        let director = title.director();
        if director < 0x10000 {
            return Err(format!("no script camera director ({director:#x})"));
        }
        let allowed = title.read(title.0 + CREATE_ALLOWED) & 0xff;
        let camera = title.create(director);
        if camera < 0 {
            return Err(format!(
                "the title made no script camera (create flag {allowed}, entered past it)"
            ));
        }
        let focus_was = title.streaming_focus();
        let p = flight_pose(areas, 0.0);
        camera_call(n, Native::SetCamFov, camera, &[u64::from(FOV.to_bits())], 0);
        place(n, camera, &p);
        camera_call(n, Native::SetCamActive, camera, &[1], 0);
        HELD_BACK.store(0, Ordering::Relaxed);
        super::view_phase::reset_count();
        GUARDED.store(director, Ordering::Release);
        title.render(director, true);
        title.focus(p.at, p.velocity);
        let player = n.player();
        benchmark_conditions(n, player);
        if let Some(benchmark) = &self.benchmark {
            if let Some(state) = &mut self.return_to {
                state.conditions_applied = true;
            }
            tracing::info!(
                event = "benchmark_launch_conditions",
                run_id = %benchmark.run_id,
                at_ns = benchmark.hooks.now(),
                clock = %format_args!("{:02}:{:02}:00", BENCHMARK_CLOCK.0, BENCHMARK_CLOCK.1),
                weather = BENCHMARK_WEATHER,
                max_wanted_level = BENCHMARK_MAX_WANTED_LEVEL,
                invincible = BENCHMARK_INVINCIBLE,
                "benchmark applied fixed launch conditions"
            );
        }
        n.freeze(player, true);
        tracing::info!(
            "camera flight: camera {camera} at {} (create flag {allowed}, focus mode was {focus_was}), the player frozen; {}",
            areas[0].name.as_deref().unwrap_or(&areas[0].route[0].name),
            stamp(frame)
        );
        let now = Instant::now();
        Ok(Flying {
            camera,
            director,
            player,
            made: now,
            marks: 0,
            area: 0,
            moving: None,
            retakes: 0,
            logged: now,
        })
    }
}

fn warmup_started() -> BenchmarkFlightEvent {
    BenchmarkFlightEvent::SegmentStarted { segment: BenchmarkSegment::Warmup }
}

fn end(f: &Flying, n: &Natives<'_>, title: &Title, player: bool) {
    disarm();
    title.render(f.director, false);
    title.destroy(f.director, f.camera);
    title.clear_focus();
    if player {
        if f.moving.is_some() {
            halt(n);
        }
        n.freeze(f.player, false);
    }
}

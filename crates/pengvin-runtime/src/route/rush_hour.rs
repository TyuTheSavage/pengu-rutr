use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use pengvin_core::measurement::rush_hour::{
    COOLDOWN, DRIVE, DURATION, EXIT, GETAWAY, SCENES, WARMUP,
};
use pengvin_core::measurement::view::{Scene, View, distance};
use pengvin_mod::input::{PAD_A, PAD_LEFT_SHOULDER, PAD_Y, Pad};
use pengvin_probe::Mutex;
use pengvin_probe::facts::RouteStep;

use super::downtown::{self, Spawning};
use super::flight::{BENCHMARK_CLOCK, BENCHMARK_WEATHER};
use super::{DENSITY, Ped, World, call, cells, f, flag, vector, vehicle_of};
use crate::script_hook::{Native, Natives, rendered_camera};

mod gear;
mod lane;
mod pursuit;

use pursuit::Pursuit;

pub(super) const START: [f32; 3] = [-736., -6.7, -0.2];
const TEMPESTA: u64 = 0xC5DF_EB18_0225_A12A;
const THRAX: u64 = 0x9861_6824_B640_027A;
const PICKUP: [f32; 3] = [-446.95, -248.2, 2.4];
const APPROACH: f32 = 96.;
const LAUNCH: f32 = GETAWAY as f32;
const FAST_KMH: f32 = 300.;
const FAST_SECONDS: u32 = 12;
const CAR: [f32; 3] = [-792.8, -17.5, 2.15];
const DOOR: [f32; 3] = [-794.45, -17.35, 2.2];
const ENTER: f32 = 13.35;
const ENTER_REACH: f32 = 1.8;
const DEPARTURE: f32 = DRIVE as f32 - 0.2;
const ENTRY_GRACE: f32 = 1.5;
const PARK: f32 = EXIT as f32 - 0.4;
const STOP: [f32; 3] = [-446.9, -149., 2.2];
const LOAD_WAIT: Duration = Duration::from_secs(30);
// A weapon task that never ends must be given up while the player's own sidearm can still replace the pistol.
const _: () = assert!(downtown::TASK_WAIT.as_secs() < LOAD_WAIT.as_secs());

static ACTIVE: AtomicBool = AtomicBool::new(false);
static PAD: Mutex<Option<Pad>> = Mutex::new(None);

pub fn driver_pad() -> Option<Pad> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    *PAD.lock().unwrap_or_else(|e| e.into_inner())
}

fn controls(value: Option<Pad>) {
    *PAD.lock().unwrap_or_else(|e| e.into_inner()) = value;
    ACTIVE.store(value.is_some(), Ordering::Release);
}

#[derive(serde::Serialize)]
pub struct GameplayReport {
    duration_s: u32,
    on_foot_m: u32,
    driving_m: u32,
    driving_s: u32,
    top_speed_kmh: u32,
    above_300_kmh_s: u32,
    lights: usize,
    c4_charges: [usize; 2],
    detonation_ms: [u32; 2],
}

impl GameplayReport {
    pub fn passes(&self) -> bool {
        self.duration_s == DURATION as u32
            && (115..=165).contains(&self.on_foot_m)
            && (2800..=3100).contains(&self.driving_m)
            && (320..=360).contains(&self.top_speed_kmh)
            && self.above_300_kmh_s >= FAST_SECONDS
            && self.lights == SIGNALS.len()
            && self.driving_s == EXIT - DRIVE + DURATION as u32 - GETAWAY
            && self.c4_charges == [5, 3]
            && self.detonation_ms[0] < self.detonation_ms[1]
    }
}

pub fn check() -> Result<GameplayReport, crate::flight_check::Error> {
    use crate::flight_check::Error::InvalidRoute;
    if ![ROAD, HIGHWAY]
        .into_iter()
        .all(|points| points.array_windows().all(|[a, b]| a.time < b.time))
        || HIGHWAY.last().unwrap().time < DURATION + COOLDOWN + 0.12
        || distance(pursuit::target(LAUNCH), road(LAUNCH).at) > 1.
        || !SIGNALS.array_windows().all(|[a, b]| a.time < b.time)
        || !SCENES.array_windows().all(|[a, b]| a.1 < b.1)
        || !pursuit::valid()
        || distance(on_foot(DEPARTURE), CAR) > 2.5
        || distance(road(PARK).at, pursuit::target(PARK)) > 1.
        || road(PARK).velocity[0].hypot(road(PARK).velocity[1]) > 1.5
    {
        return Err(InvalidRoute("Inconsistent gameplay timeline".into()));
    }
    let mut walked = 0.;
    let mut driven = 0.;
    let mut fastest = 0f32;
    let mut highway_frames = 0;
    for i in 1..=(60. * DURATION) as u32 {
        let time = i as f32 / 60.;
        let previous = (i - 1) as f32 / 60.;
        if time < DEPARTURE {
            walked += distance(on_foot(time), on_foot(previous));
        } else if time > PARK && time <= LAUNCH {
            walked += distance(pursuit::target(time), pursuit::target(previous));
        } else {
            let p = road(time);
            let step = distance(road(previous).at, p.at);
            let speed = p.velocity[0].hypot(p.velocity[1]);
            let valid = if time > LAUNCH {
                highway_frames += u32::from(3.6 * speed >= FAST_KMH);
                step < 1.7 && speed <= 100. && (time < LAUNCH + 1. || speed >= 6.)
            } else {
                step <= 1. && speed <= 45. && (time < 20. || time > 47. || speed >= 5.)
            };
            if !valid {
                return Err(InvalidRoute(format!(
                    "Invalid driving segment at {time:.2} s"
                )));
            }
            driven += step;
            fastest = fastest.max(speed);
        }
    }
    let lights = SIGNALS
        .iter()
        .filter(|s| {
            let p = road(s.time);
            let [x, y] = s.center;
            let [a, b] = s.entrance;
            (p.at[0] - x).hypot(p.at[1] - y) < 28.
                && (x - a) * p.velocity[0] + (y - b) * p.velocity[1] > 0.
        })
        .count();
    Ok(GameplayReport {
        duration_s: DURATION as u32,
        on_foot_m: walked.round() as u32,
        driving_m: driven.round() as u32,
        driving_s: EXIT - DRIVE + DURATION as u32 - GETAWAY,
        above_300_kmh_s: highway_frames / 60,
        top_speed_kmh: (3.6 * fastest).round() as u32,
        lights,
        c4_charges: pursuit::CHARGES,
        detonation_ms: pursuit::DETONATIONS.map(|t| (t * 1000.).round() as u32),
    })
}

pub(super) fn hash() -> String {
    let mut hash = blake3::Hasher::new_derive_key("pengvin rush hour v3");
    hash.update(include_bytes!("rush_hour.rs"));
    hash.update(include_bytes!("rush_hour/pursuit.rs"));
    hash.update(include_bytes!("rush_hour/gear.rs"));
    hash.update(include_bytes!("rush_hour/lane.rs"));
    for seconds in [WARMUP, LAUNCH, DURATION, COOLDOWN] {
        hash.update(&seconds.to_le_bytes());
    }
    for (_, start) in SCENES {
        hash.update(&start.to_le_bytes());
    }
    hash.update(BENCHMARK_WEATHER.as_bytes());
    hash.update(&BENCHMARK_CLOCK.0.to_le_bytes());
    hash.update(&BENCHMARK_CLOCK.1.to_le_bytes());
    hash.finalize().to_hex().to_string()
}

#[derive(Clone, Copy)]
struct Point {
    time: f32,
    at: [f32; 3],
    velocity: [f32; 2],
}

const fn point(time: f32, x: f32, y: f32, z: f32, vx: f32, vy: f32) -> Point {
    Point {
        time,
        at: [x, y, z],
        velocity: [vx, vy],
    }
}

const ROAD: &[Point] = &[
    point(DEPARTURE, CAR[0], CAR[1], 2.2, 0., 0.),
    point(20., -793.4, -7., 2.2, -0.2, 9.),
    point(23., -793.9, 31., 2.1, 0., 12.),
    point(24.5, -793.9, 48., 2.1, 0., 9.),
    point(26.3, -783., 58.3, 2.1, 10., 0.),
    point(29., -729., 61.2, 2.5, 30., 0.5),
    point(32., -624., 62.6, 2.7, 40., 0.4),
    point(35., -535., 63., 2.6, 20., -0.7),
    point(37.5, -497., 61.1, 2.5, 10., 0.8),
    point(39.2, -486.8, 50., 2.5, 1., -11.),
    point(42., -475., -12., 2.4, 6., -30.),
    point(44., -461.8, -74., 2.2, 6.1, -29.),
    point(46., -451.5, -124., 2.2, 3.9, -19.),
    point(48.68, STOP[0], STOP[1], STOP[2], 0.14, -0.78),
    point(49.1, -446.84, -149.3, 2.1, 0.14, -0.7),
];

const HIGHWAY: &[Point] = &[
    point(LAUNCH, PICKUP[0], PICKUP[1], PICKUP[2], 0., 0.),
    point(106.9, -443.4, -262., 2.5, 1.55, -15.28),
    point(108.32, -442.6, -289., 2.6, 0.47, -19.91),
    point(109.71, -442.75, -312.1, 2.6, -2.03, -11.93),
    point(110.51, -446.1, -319.2, 2.6, -6.62, -6.28),
    point(111.38, -454.3, -322.8, 2.6, -12.08, -2.19),
    point(113.08, -484., -322.9, 2.2, -23.36, 0.77),
    point(113.98, -507., -323.6, 2.4, -26.57, -3.61),
    point(115.02, -535., -329.4, 2.6, -27.83, -4.73),
    point(115.62, -552., -331.2, 2.6, -28.49, -1.65),
    point(116.22, -569., -332.1, 2.7, -28.21, -2.17),
    point(117.34, -601., -336.8, 3.3, -29.44, -5.48),
    point(118.35, -632., -342.1, 6.6, -31.95, -4.28),
    point(119.49, -670., -345.4, 11.9, -34.67, -2.04),
    point(120.41, -703., -347., 15.2, -37.23, -1.41),
    point(121.17, -732., -347., 16.9, -38.77, 2.53),
    point(121.91, -761., -344., 18.8, -39.74, 3.55),
    point(122.58, -788., -341.7, 20.5, -40.81, 5.48),
    point(123.24, -815., -336., 22.5, -40.66, 10.78),
    point(124.2, -853., -325.3, 27.6, -38.29, 10.22),
    point(125.09, -886., -319.2, 31., -36.04, 2.17),
    point(125.78, -910., -320.7, 33.1, -32.94, -6.22),
    point(126.64, -936., -330.1, 33.9, -27.83, -15.67),
    point(127.53, -958.4, -348., 33.8, -22.02, -24.06),
    point(128.49, -975.7, -375., 33.7, -13.95, -32.54),
    point(129.69, -989., -420., 33.2, -10.55, -41.47),
    point(130.85, -1004., -471., 31.6, -15.97, -46.06),
    point(131.97, -1026.8, -524., 30.2, -25.55, -48.19),
    point(132.78, -1050., -564., 29.9, -30.47, -51.43),
    point(134.15, -1091.7, -642., 29.9, -29.42, -63.04),
    point(135.42, -1129., -729., 26.7, -31.13, -73.23),
    point(136.11, -1151.2, -781., 23.3, -32.32, -77.48),
    point(137.77, -1203., -916., 14.3, -30.81, -83.99),
    point(139.16, -1246., -1034., 11.1, -30.93, -85.45),
    point(140.85, -1298.5, -1179., 8.9, -31.52, -86.21),
    point(141.96, -1333.5, -1275., 10.1, -31.04, -86.71),
    point(143.41, -1377.2, -1401., 11.2, -29.62, -87.04),
    point(144.27, -1402.1, -1476., 10.5, -27.7, -87.5),
    point(145.14, -1426.1, -1552., 10.4, -29.21, -86.66),
    point(146.01, -1453.5, -1627., 10.9, -32.71, -86.56),
    point(146.86, -1481.13, -1701., 11.8, -31.95, -86.92),
    point(147.52, -1501.39, -1758., 10.6, -28.9, -85.84),
    point(148.18, -1518.52, -1815., 10.1, -22.43, -87.89),
    point(148.76, -1529.38, -1867., 10.1, -14.94, -90.96),
    point(149.23, -1534.91, -1910., 10.1, -8.56, -91.88),
    point(150.42, -1537.78, -2020., 10.1, 1.67, -92.93),
    point(151.33, -1536., -2105., 11.1, 0.99, -94.02),
    point(152.15, -1536., -2182., 14.1, 0., -93.),
];

fn road(t: f32) -> Point {
    let route = if t >= LAUNCH { HIGHWAY } else { ROAD };
    let k = route
        .partition_point(|p| p.time < t)
        .clamp(1, route.len() - 1);
    let (a, b) = (route[k - 1], route[k]);
    let seconds = b.time - a.time;
    let s = ((t - a.time) / seconds).clamp(0., 1.);
    let mut point = a;
    for i in 0..2 {
        let d = b.at[i] - a.at[i];
        let u = seconds * a.velocity[i];
        let v = seconds * b.velocity[i];
        let c = 3. * d - 2. * u - v;
        let e = u + v - 2. * d;
        point.at[i] += s * (u + s * (c + s * e));
        point.velocity[i] = (u + s * (2. * c + s * 3. * e)) / seconds;
    }
    point.at[2] += s * (b.at[2] - a.at[2]);
    point
}

/// The on-foot view the route plays in, whatever view the save starts in: the nearest of the title's three.
/// The pursuit aims and steers from the camera, and from a farther view it lost the trail. Held on foot only:
/// held in the car it also brings the car's camera in.
const VIEW: u64 = 0;

fn hold_view(n: &Natives<'_>, on_foot: bool) {
    if on_foot {
        call(n, Native::SetFollowView, &[VIEW], 0);
    } else {
        call(n, Native::ClearFollowView, &[], 0);
    }
}

/// The on-foot view the title shows, 0 to 2 nearest to farthest.
fn follow_view(n: &Natives<'_>) -> Option<u64> {
    (0..3).find(|&mode| flag(n, Native::InFollowView, &[mode]))
}

fn rain(n: &Natives<'_>, value: f32) {
    call(n, Native::Rain, &[f(value)], 0);
}

fn traffic(n: &Natives<'_>) {
    for native in DENSITY {
        let density = match native {
            Native::SetRandomVehicleDensityThisFrame | Native::SetVehicleDensityThisFrame => 0.38,
            _ => 1.,
        };
        call(n, native, &[f(density)], 0);
    }
}

fn velocity(n: &Natives<'_>, [a, b]: Ped, x: f32, y: f32) -> f32 {
    let [xy_before, z] = call(n, Native::GetEntityVelocity, &[a, b, u32::MAX as u64], 2);
    let [xy, _] = vector([x, y, 0.]);
    call(n, Native::SetEntityVelocity, &[a, b, xy, z], 0);
    f32::from_bits(xy_before as u32).hypot(f32::from_bits((xy_before >> 32) as u32))
}

fn turn(radians: f32) -> f32 {
    (radians + PI).rem_euclid(TAU) - PI
}

fn nearby(n: &Natives<'_>, ped: Ped, kind: Native, mut visit: impl FnMut(Ped)) {
    let mut result = cells(&[]);
    let address = result.0.as_mut_ptr() as u64;
    let args = [ped[0], ped[1], address, u32::MAX as u64];
    let count = if kind == Native::NearbyPeds { 4 } else { 3 };
    call(n, kind, &args[..count], 0);
    let array = result.0[0];
    let mut header = [0u8; 40];
    if !pengvin_loader::title_read::read(array, &mut header) {
        return;
    }
    let count = u64::from_le_bytes(header[16..24].try_into().unwrap());
    if !(1..=512).contains(&count) {
        return;
    }
    let mut buf = [0u8; 16 * 48];
    let data = &mut buf[..16 * count.min(48) as usize];
    if !pengvin_loader::title_read::read(array.saturating_add(40), data) {
        return;
    }
    for item in data.as_chunks::<16>().0 {
        let entity = [
            u64::from_le_bytes(item[..8].try_into().unwrap()),
            u64::from_le_bytes(item[8..].try_into().unwrap()),
        ];
        if entity != ped
            && entity != [0, 0]
            && call(n, Native::DoesEntityExist, &entity, 1)[0] & 0xff != 0
        {
            visit(entity);
        }
    }
}

struct Signal {
    time: f32,
    center: [f32; 2],
    entrance: [f32; 2],
}

const fn signal(time: f32, x: f32, y: f32, from_x: f32, from_y: f32) -> Signal {
    Signal {
        time,
        center: [x, y],
        entrance: [from_x, from_y],
    }
}

const GARAGE_APPROACH: Signal = signal(DEPARTURE, -795.75, -75.25, -812.59, -75.5);

const SIGNALS: &[Signal] = &[
    signal(20., -796., -8., -796., -24.),
    signal(30.7, -670., 60., -688., 60.),
    signal(38.2, -484., 65., -502., 62.),
    signal(43.1, -465., -47., -471., -22.),
    signal(110.4, -440.2, -320., -440.5, -300.8),
    signal(116.2, -569., -329.5, -551.3, -331.2),
];

#[derive(Default)]
struct Lights {
    next: f32,
    active: [Option<u64>; SIGNALS.len() + 1],
}

impl Lights {
    fn advance(&mut self, n: &Natives<'_>, t: f32) {
        if t < self.next {
            return;
        }
        self.next = t + 0.25;
        let signals = std::iter::once((&GARAGE_APPROACH, DEPARTURE + WARMUP))
            .chain(SIGNALS.iter().map(|signal| (signal, 12.)));
        for ((signal, lead), active) in signals.zip(&mut self.active) {
            let seconds = signal.time - t;
            if seconds < -2.5 {
                if let Some(id) = active.take() {
                    call(n, Native::ResetJunction, &[id], 0);
                }
            } else if seconds < lead && active.is_none() {
                let [x, y] = signal.center;
                let [a, b] = vector([x, y, 2.]);
                let mut id = 0u64;
                if call(n, Native::Junction, &[a, b, (&raw mut id) as u64], 1)[0] & 255 == 0
                    || id == 0
                {
                    continue;
                }
                let [x, y] = signal.entrance;
                let [a, b] = vector([x, y, 2.]);
                if call(
                    n,
                    Native::Green,
                    &[id, a, b, ((seconds + 3.) * 1000.) as u64],
                    1,
                )[0] & 255
                    != 0
                {
                    tracing::info!(t, id, at = signal.time, "Green light");
                    *active = Some(id);
                }
            }
        }
    }
}

#[derive(Default)]
struct Driver {
    speed: f32,
    fast_seconds: f32,
    peak_kmh: f32,
    contact: Option<(f32, f32)>,
}

impl Driver {
    fn steer(
        &mut self,
        n: &Natives<'_>,
        car: Ped,
        t: f32,
        dt: f32,
        p: Point,
    ) -> Result<(), String> {
        let (before, after) = drive(n, car, t, n.coords(car), p);
        if t >= DURATION {
            return Ok(());
        }
        if t >= LAUNCH {
            let kmh = before * 3.6;
            self.peak_kmh = self.peak_kmh.max(kmh);
            if kmh >= FAST_KMH {
                self.fast_seconds += dt.min(0.1);
            }
        }
        let force = f32::from_bits(call(n, Native::Impact, &car, 1)[0] as u32);
        let loss = self.speed - before;
        self.speed = after;
        if self.contact.is_some_and(|(start, _)| t - start > 0.2) {
            self.contact = None;
        }
        if force > 0. && self.contact.is_none() {
            self.contact = Some((t, 0.));
            tracing::info!(t, force, "Rush hour: contact");
        }
        let mut lost_speed = loss;
        if let Some((_, accumulated)) = &mut self.contact {
            *accumulated += loss.max(0.);
            lost_speed = *accumulated;
        }
        if lost_speed > 6. || self.contact.is_some() && lost_speed > 4. {
            return Err(format!(
                "The car lost {:.0} km/h in a collision at {t:.1} s",
                lost_speed * 3.6
            ));
        }
        Ok(())
    }
}

fn drive(n: &Natives<'_>, car: Ped, t: f32, at: [f32; 3], target: Point) -> (f32, f32) {
    let [a, b] = car;
    let [vx, vy] = target.velocity;
    let [x, y] = pursue(
        [target.at[0] - at[0], target.at[1] - at[1]],
        target.velocity,
    );
    let [nx, ny] = road(t + 0.12).velocity;
    let heading = f32::from_bits(call(n, Native::GetHeading, &car, 1)[0] as u32);
    let yaw = turn((-nx).atan2(ny) - heading);
    let rotational = (yaw * 9.).clamp(-1.6, 1.6);
    call(
        n,
        Native::SetEntityAngularVelocity,
        &[a, b, 0, f(rotational)],
        0,
    );
    let before = velocity(n, car, x, y);
    let acceleration = (nx.hypot(ny) - vx.hypot(vy)) / 0.12;
    controls(Some(Pad {
        left_trigger: (-acceleration * 0.085).clamp(0., 0.9),
        right_trigger: (0.28 + acceleration * 0.09).clamp(0., 1.),
        left_x: (-yaw * 2.).clamp(-1., 1.),
        ..Pad::default()
    }));
    (before, x.hypot(y))
}

/// The velocity that takes the car back to the route: the route's own, plus 3 m/s for each metre the car is `off` it.
/// After a long frame the car is far behind, because the route's clock went on and the title's world did not. The extra
/// speed may then reach 20 m/s, so that the car is back before the next check of its place, but only up to 100 m/s in
/// all, the fastest the car is known to take, and never less than the 8 m/s it always had.
fn pursue([dx, dy]: [f32; 2], [vx, vy]: [f32; 2]) -> [f32; 2] {
    let most = (100. - vx.hypot(vy)).clamp(8., 20.);
    let (dx, dy) = (dx * 3., dy * 3.);
    let correction = 1. / (dx.hypot(dy) / most).max(1.);
    [vx + dx * correction, vy + dy * correction]
}

fn on_foot(t: f32) -> [f32; 3] {
    let stops = [
        (-WARMUP, START),
        (-6.65, [-736.8, -6.7, 0.7]),
        (-3., [-756.5, -6.55, 0.7]),
        (-2., [-759.5, -6.55, 0.7]),
        (0., [-768.8, -6.45, 0.75]),
        (3.35, [-786., -6.6, 2.4]),
        (4.6, [-790., -10., 2.4]),
        (10.9, [-790., -10., 2.4]),
        (12.35, [-794., -13.8, 2.4]),
        (ENTER, DOOR),
    ];
    path(&stops, t)
}

pub(super) fn press_enter(last: f32, t: f32, start: f32) -> bool {
    (last < start && t >= start) || (start..start + 0.4).contains(&t)
}

fn trigger_enter(entered_at: &mut Option<f32>, last: f32, t: f32, at: [f32; 3]) -> bool {
    if entered_at.is_none() && t >= ENTER && distance(at, DOOR) <= ENTER_REACH {
        *entered_at = Some(t);
    }
    entered_at.is_some_and(|start| press_enter(last, t, start))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Boarding {
    Seated,
    Wait,
    MissedDoor,
    TimedOut,
}

fn boarding_state(in_car: bool, at: [f32; 3], parked: [f32; 3], t: f32, start: f32) -> Boarding {
    if in_car {
        Boarding::Seated
    } else if distance(at, parked) > 4. {
        Boarding::MissedDoor
    } else if t >= start + ENTRY_GRACE {
        Boarding::TimedOut
    } else {
        Boarding::Wait
    }
}

fn path(stops: &[(f32, [f32; 3])], t: f32) -> [f32; 3] {
    for &[(a, from), (b, to)] in stops.array_windows() {
        if t <= b {
            return std::array::from_fn(|k| {
                from[k] + (to[k] - from[k]) * ((t - a) / (b - a)).clamp(0., 1.)
            });
        }
    }
    stops.last().unwrap().1
}

fn ease(t: f32, start: f32, end: f32) -> f32 {
    let u = ((t - start) / (end - start)).clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn look(t: f32) -> (f32, f32) {
    let keys = [
        (-WARMUP, FRAC_PI_2, -0.06),
        (1.6, FRAC_PI_2, -0.095),
        (4.8, 2.54, -0.06),
        (6.2, 2.51, -0.036),
        (6.46, 2.52, -0.032),
        (7.72, 3.6, -0.076),
        (8.19, 3.605, -0.07),
        (9.42, 2.44, 0.084),
        (10.46, 2.43, 0.078),
        (12.1, 2.69, -0.19),
        (12.75, 2.76, -0.12),
        (14.6, 4.50, -0.115),
        (16.3, TAU - 0.085, -0.08),
    ];
    for &[(a, x, y), (b, u, v)] in keys.array_windows() {
        if t <= b {
            let f = ease(t, a, b);
            return (x + (u - x) * f, y + (v - y) * f);
        }
    }
    (TAU - 0.085, -0.08)
}

#[derive(Default)]
struct LookStick {
    x: f32,
    y: f32,
    vault: Option<f32>,
    entered_at: Option<f32>,
}

impl LookStick {
    fn follow(&mut self, t: f32, dt: f32, forward: [f32; 3], pad: &mut Pad) -> f32 {
        let yaw = (-forward[0]).atan2(forward[1]);
        let pitch = forward[2].clamp(-1., 1.).asin();
        let (u, v) = look(t + 0.27);
        let axis = |error: f32, gain: f32| {
            let size = error.abs();
            if size < 0.015 {
                return 0.;
            }
            (0.19 + gain * (size - 0.015)).min(0.94).copysign(error)
        };
        let alpha = 1. - (-dt * 14.).exp();
        self.x += (axis(
            turn(yaw - u),
            if (4.7..11.).contains(&t) { 1.65 } else { 1.12 },
        ) - self.x)
            * alpha;
        self.y += (axis(v - pitch, 1.9) - self.y) * alpha;
        if (1.3..16.8).contains(&t) {
            pad.right_x = self.x;
            pad.right_y = self.y;
        }
        yaw
    }
}

fn reset_movement(n: &Natives<'_>, ped: Ped) {
    call(n, Native::ResetMove, &ped, 0);
    call(n, Native::ResetMinMove, &ped, 0);
}

fn walk(
    n: &Natives<'_>,
    ped: Ped,
    last: f32,
    t: f32,
    at: [f32; 3],
    stick: &mut LookStick,
    dt: f32,
    forward: [f32; 3],
) {
    let mut input = Pad::default();
    let yaw = stick.follow(t, dt, forward, &mut input);
    let shots = [6.22, 8.02, 9.8, 10.35];
    let aim = (5.32..6.85).contains(&t) || (7.23..8.6).contains(&t) || (9.06..10.8).contains(&t);
    if at[0] <= -757.7 && t < -0.6 && stick.vault.is_none() {
        stick.vault = Some(t);
        tracing::info!(?at, t, "Vaulting the gate");
    }
    if stick.vault.is_some_and(|start| t - start < 0.23) {
        input.buttons = PAD_A;
    }
    if aim {
        call(n, Native::PreserveClip, &[ped[0], ped[1], 1], 0);
        input.left_trigger = 1.;
        if shots.into_iter().any(|at| (at..at + 0.21).contains(&t)) {
            input.right_trigger = 1.;
        }
    } else if trigger_enter(&mut stick.entered_at, last, t, at) {
        input.buttons |= PAD_Y;
    }

    if stick.entered_at.is_none() {
        let to = on_foot(t + 0.35);
        let (dx, dy) = (to[0] - at[0], to[1] - at[1]);
        let running = (-6.65..4.1).contains(&t) || (11.1..12.95).contains(&t);
        let scale = (dx.hypot(dy) / if running { 6. } else { 4.5 })
            .max(0.35)
            .recip();
        let vx = if (-6.6..3.1).contains(&t) {
            (dx * scale).min(-2.)
        } else {
            dx * scale
        };
        let vy = dy * scale;
        let (s, c) = yaw.sin_cos();
        input.left_x = ((vx * c + vy * s) / 3.).clamp(-1., 1.);
        input.left_y = ((-vx * s + vy * c) / 3.).clamp(-1., 1.);
        if running {
            let length = input.left_x.hypot(input.left_y).max(0.01);
            input.left_x /= length;
            input.left_y /= length;
            call(n, Native::MinMove, &[ped[0], ped[1], f(2.1)], 0);
            call(n, Native::SetMoveBlend, &[ped[0], ped[1], f(2.2)], 0);
        }
        if !aim {
            velocity(n, ped, vx, vy);
        }
    }
    controls(Some(input));
}

/// Whether the check that fell due at `due` may give its verdict at `t`. A long frame throws the car and the player
/// back, because the route's clock went on and the title's world did not, and for the half second after it ended
/// they are still catching up: a verdict then would end the run for the frame, not for what the gameplay does. It
/// is given 0.9 s after it fell due at the latest, so that every second keeps its verdict.
fn settled(due: f32, long_frame_ended: Option<f32>, t: f32) -> bool {
    t >= due && (long_frame_ended.is_none_or(|end| t - end >= 0.5) || t - due >= 0.9)
}

/// When the route looks at the gameplay and when it judges it: a look each second, and a verdict for each look.
struct Checks {
    next: f32,
    /// When the look fell due that found the gameplay off the route just after a long frame: its verdict waits.
    owed: Option<f32>,
}

/// What a tick has to judge.
struct Turn {
    /// This tick takes the second's look.
    look: bool,
    /// The look that fell due then has waited and gets its verdict in this tick.
    owed: Option<f32>,
}

impl Turn {
    fn judges(&self) -> bool {
        self.look || self.owed.is_some()
    }
}

/// What comes of the gameplay a tick has seen.
#[derive(Debug, PartialEq)]
enum Ruling {
    /// The gameplay is on the route. The looks that fell due at these times have their verdict, the one that waited
    /// first, and the view the tick saw is reported for each: the host wants one view for each second.
    Passed([Option<f32>; 2]),
    /// The look found the gameplay off the route just after a long frame: its verdict waits.
    Waits,
    /// The gameplay has left the route and the run ends.
    Left,
}

impl Checks {
    /// What this tick has to judge. A verdict that waits falls due when the gameplay has settled, and at the next
    /// look or when the route is `over` at the latest: no look goes without one.
    fn turn(&mut self, t: f32, long_frame_ended: Option<f32>, over: bool) -> Turn {
        if over {
            return Turn {
                look: false,
                owed: self.owed.take(),
            };
        }
        let look = t >= self.next;
        if look {
            self.next = t.floor() + 1.;
        }
        let owed = self
            .owed
            .take_if(|due| look || settled(*due, long_frame_ended, t));
        Turn { look, owed }
    }

    /// The ruling on what the tick of `turn` saw, `left` when the gameplay is off the route. A look that finds the
    /// gameplay on the route has its verdict at once, also just after a long frame, and its view is the one of
    /// that moment. Only a look that finds it off the route within half a second of a long frame waits, once.
    fn rule(&mut self, turn: &Turn, t: f32, long_frame_ended: Option<f32>, left: bool) -> Ruling {
        if !left {
            return Ruling::Passed([turn.owed, turn.look.then_some(t)]);
        }
        if turn.look && turn.owed.is_none() && !settled(t, long_frame_ended, t) {
            self.owed = Some(t);
            return Ruling::Waits;
        }
        Ruling::Left
    }
}

pub(super) enum Step {
    Loading,
    Settling,
    Started,
    Playing(f32),
}

pub(super) struct Run {
    ped: Ped,
    waiting: Instant,
    checked: std::collections::HashSet<u64>,
    spawn: Option<(usize, Spawning)>,
    spawn_error: Option<String>,
    waiting_for: Option<&'static str>,
    car: Option<Ped>,
    getaway: Option<Ped>,
    started: Option<Instant>,
    last: f32,
    checks: Checks,
    /// When the last frame of 100 ms or more ended.
    long_frame_ended: Option<f32>,
    settled: Option<Instant>,
    driver: Driver,
    lane: lane::Lane,
    stick: LookStick,
    lights: Lights,
    pursuit: Pursuit,
    /// The on-foot view is held: the player is out of the route's car.
    view_held: bool,
    /// The player finished entering the active car for the current driving leg.
    boarded: bool,
    /// Waiting for an in-progress natural entry animation to finish past departure.
    waiting_entry: bool,
}

impl Run {
    pub(super) fn prepare(n: &Natives<'_>) -> Self {
        let ped = n.player();
        super::flight::benchmark_conditions(n, ped);
        tracing::info!(saved = ?follow_view(n), played = VIEW, "Rush hour: on-foot view");
        hold_view(n, true);
        rain(n, 0.85);
        call(n, Native::SetPedCanRagdoll, &[ped[0], ped[1], 0], 0);
        n.request_collision(CAR);
        n.clear_area(CAR, 4.);
        for step in 1..=35 {
            n.clear_area(road(DEPARTURE + 0.27 * step as f32).at, 2.5);
        }
        controls(Some(Pad::default()));
        Self {
            ped,
            waiting: Instant::now(),
            checked: Default::default(),
            spawn: None,
            spawn_error: None,
            waiting_for: None,
            car: None,
            getaway: None,
            started: None,
            last: -WARMUP,
            checks: Checks {
                next: -WARMUP,
                owed: None,
            },
            long_frame_ended: None,
            settled: None,
            driver: Driver::default(),
            lane: lane::Lane::new(n),
            stick: LookStick::default(),
            lights: Lights {
                next: -WARMUP,
                ..Lights::default()
            },
            pursuit: Pursuit::new(n, ped),
            view_held: true,
            boarded: false,
            waiting_entry: false,
        }
    }

    fn spawn_car(&mut self, n: &Natives<'_>) -> Result<(), downtown::RouteError> {
        if let Some((thread, task)) = &mut self.spawn {
            if *thread == n.script_thread()
                && let Some(car) = task.poll(n)?
            {
                self.spawn = None;
                self.checked.clear();
                if self.car.is_some() {
                    self.getaway = Some(car);
                } else {
                    self.car = Some(car);
                }
                let [a, b] = car;
                call(n, Native::LockState, &[a, b, 1], 0);
                call(n, Native::VehicleNeedsKeys, &[a, b, 0], 0);
                call(n, Native::VehicleNeverUnlocks, &[a, b, 0], 0);
                n.invincible(car, true);
                tracing::info!(at=?n.coords(car), "Rush hour: car created");
            }
        } else if let Ok(program) = downtown::current_program(n)
            && self.checked.insert(program)
            && let Ok(token) = downtown::vehicle_task_token(program)
        {
            let task = if self.car.is_none() {
                self.pursuit.equip(n, token);
                downtown::spawn_vehicle(n, TEMPESTA, CAR, 0., token)?
            } else {
                n.clear_area(PICKUP, 3.);
                downtown::spawn_vehicle(n, THRAX, PICKUP, PI, token)?
            };
            self.spawn = Some((n.script_thread(), task));
            tracing::info!(program, "Rush hour: creating car");
        }
        Ok(())
    }

    fn needs_car(&self) -> bool {
        self.car.is_none() || self.last >= 65. && self.getaway.is_none()
    }

    pub(super) fn needs_script(&mut self, n: &Natives<'_>) -> bool {
        self.pursuit.arrive(n);
        if self.spawn_error.is_some() || !self.needs_car() {
            return self.pursuit.arming();
        }
        if let Err(e) = self.spawn_car(n) {
            self.spawn_error = Some(e.to_string());
            return false;
        }
        self.needs_car() || self.pursuit.arming()
    }

    fn await_boarding(
        &mut self,
        n: &Natives<'_>,
        car: Ped,
        at: [f32; 3],
        t: f32,
        start: f32,
        in_car: bool,
    ) -> Result<bool, String> {
        if self.boarded {
            return Ok(true);
        }
        let parked = n.coords(car);
        match boarding_state(in_car, at, parked, t, start) {
            Boarding::Seated => {
                if self.waiting_entry {
                    tracing::info!(t, wait = t - start, "Rush hour: entry finished");
                }
                self.boarded = true;
                self.waiting_entry = false;
                self.driver = Driver::default();
                Ok(true)
            }
            Boarding::Wait => {
                if !self.waiting_entry {
                    self.waiting_entry = true;
                    tracing::info!(t, ?at, ?parked, "Rush hour: waiting for entry");
                }
                controls(Some(Pad::default()));
                Ok(false)
            }
            Boarding::MissedDoor => Err(format!("Missed the driver's door at {at:?}")),
            Boarding::TimedOut => Err(format!(
                "Did not finish entering the car by {t:.1} s at {at:?}"
            )),
        }
    }

    fn load(&mut self, n: &Natives<'_>) -> Result<Step, String> {
        let resource = if let Some(car) = self.car {
            if let Some(why) = downtown::scene_wait(n) {
                if why == "the gameplay camera" && self.waiting_for != Some(why) {
                    controls(Some(Pad {
                        left_y: 0.5,
                        ..Default::default()
                    }));
                }
                why
            } else if call(n, Native::HasCollisionLoadedAroundEntity, &car, 1)[0] & 0xff == 0 {
                "collision around the car"
            } else if self.pursuit.arming() {
                "the weapons"
            } else {
                let Some(settled) = self.settled else {
                    controls(Some(Pad::default()));
                    self.settled = Some(Instant::now());
                    return Ok(Step::Settling);
                };
                let delay = settled.elapsed().as_secs_f32();
                if (1.35..2.52).contains(&delay) {
                    controls(Some(Pad {
                        buttons: PAD_LEFT_SHOULDER,
                        right_y: 1.,
                        ..Default::default()
                    }));
                } else {
                    controls(Some(Pad::default()));
                    n.cam_relative(turn(FRAC_PI_2 - n.heading(n.player())), -0.06, 0.);
                }
                if delay < 4.5 {
                    return Ok(Step::Loading);
                }
                self.pursuit.armed(n)?;
                tracing::info!(player=?n.coords(self.ped), car=?n.coords(car), "Rush hour ready");
                rain(n, 0.);
                self.started = Some(Instant::now());
                return Ok(Step::Started);
            }
        } else if self.spawn.is_some() {
            "the car"
        } else {
            "a vehicle script"
        };
        self.settled = None;
        if self.waiting_for != Some(resource) {
            self.waiting_for = Some(resource);
            tracing::info!(resource, "Rush hour: waiting");
        }
        if self.waiting.elapsed() > LOAD_WAIT {
            return Err(format!("Timed out waiting for {resource}"));
        }
        Ok(Step::Loading)
    }

    pub(super) fn tick(&mut self, n: &Natives<'_>, playing: bool) -> Result<Step, String> {
        if !playing || n.player() != self.ped {
            return Err("The player left gameplay".into());
        }
        if let Some(error) = self.spawn_error.take() {
            return Err(error);
        }
        let Some(started) = self.started else {
            traffic(n);
            return self.load(n);
        };
        let elapsed = started.elapsed().as_secs_f32();
        let t = elapsed - WARMUP;
        traffic(n);
        let first = self.car.expect("the car is ready");
        let car = if t >= APPROACH {
            self.getaway
                .filter(|id| flag(n, Native::DoesEntityExist, id))
                .ok_or("The getaway car is missing")?
        } else {
            first
        };
        let at = n.coords(self.ped);
        let out = vehicle_of(n, self.ped) != car;
        if out != self.view_held {
            self.view_held = out;
            hold_view(n, out);
        }
        if t >= 0. && self.last < 0. {
            super::stretch_end();
            super::marker();
        }
        if t >= DURATION && self.last < DURATION {
            self.pursuit.finish()?;
            let seconds = self.driver.fast_seconds;
            tracing::info!(
                seconds,
                peak_kmh = self.driver.peak_kmh,
                "Rush hour: above 300 km/h"
            );
            if seconds < FAST_SECONDS as f32 {
                return Err("The getaway car did not sustain 300 km/h".into());
            }
            super::stretch_end();
            super::marker();
        }
        for (scene, &(name, start)) in SCENES.iter().enumerate() {
            let end = SCENES.get(scene + 1).map_or(DURATION, |next| next.1 as f32);
            for (at, step) in [(start as f32, RouteStep::Arrived), (end, RouteStep::Left)] {
                if self.last < at && t >= at {
                    super::tour::checkpoint(scene, name, step);
                }
            }
        }
        self.lights.advance(n, t);
        self.lane.reserve(n, self.ped, first, self.getaway, t);
        if t < DURATION && (out || (PARK - 1.0..PARK + 3.).contains(&t)) {
            self.lane.cross(n, self.ped, at, first, self.getaway, t);
        } else {
            self.lane.resume(n);
        }
        if (t >= 4.1 && self.last < 4.1) || (t >= 12.95 && self.last < 12.95) {
            reset_movement(n, self.ped);
        }
        if t >= 10.8 && self.last < 10.8 {
            call(n, Native::PreserveClip, &[self.ped[0], self.ped[1], 0], 0);
        }
        let last = self.last;
        let dt = t - last;
        self.last = t;
        if dt >= 0.1 && t >= 0. {
            self.long_frame_ended = Some(t);
        }
        if last < 42. && t >= 42. {
            n.max_wanted_level(5);
        }
        let target = if t < DEPARTURE {
            self.boarded = false;
            self.waiting_entry = false;
            let [_, _, _, forward] = rendered_camera(n).ok_or("Missing gameplay camera")?;
            if t < ENTER
                && !self.stick.vault.is_some_and(|start| t - start < 2.4)
                && [Native::IsPedJumping, Native::IsVaulting]
                    .into_iter()
                    .any(|kind| call(n, kind, &self.ped, 1)[0] & 255 != 0)
            {
                return Err(format!("The player jumped at {t:.1} s near {at:?}"));
            }
            walk(n, self.ped, last, t, at, &mut self.stick, dt, forward);
            on_foot(t)
        } else if (PARK..LAUNCH).contains(&t) {
            self.boarded = false;
            self.waiting_entry = false;
            self.pursuit.tick(n, first, at, last, t)?;
            pursuit::target(t)
        } else {
            let start = if t >= LAUNCH { LAUNCH } else { DEPARTURE };
            let goal = road(t);
            if self.await_boarding(n, car, at, t, start, !out)? {
                self.driver.steer(n, car, t, dt, goal)?;
            }
            goal.at
        };
        let ended = self.long_frame_ended;
        let turn = self.checks.turn(t, ended, t >= DURATION);
        if (0.0..DURATION).contains(&t) {
            super::advance((t * 1000. / DURATION) as u32);
        }
        if !turn.judges() {
            return Ok(Step::Playing(elapsed));
        }
        let [camera, _, _, forward] = rendered_camera(n).ok_or("The gameplay camera is missing")?;
        let mut traffic = 0;
        nearby(n, self.ped, Native::NearbyVehicles, |other| {
            if other != car && !self.lane.cleared.contains(&other) {
                traffic += 1;
            }
        });
        let view = View {
            at_us: 0,
            scene: Scene::RushHour,
            player: at,
            camera,
            forward,
            target: Some(target),
            nearby_vehicles: Some(traffic),
            police_engaged: Some(self.pursuit.police_engaged()),
        };
        let in_car = vehicle_of(n, self.ped) == car;
        let driving = (DRIVE as f32..PARK).contains(&t) || t >= LAUNCH;
        if turn.look {
            tracing::info!(
                t,
                ?at,
                ?target,
                ?camera,
                ?forward,
                ?in_car,
                running = call(n, Native::IsRunning, &self.ped, 1)[0] & 255 != 0,
                sprinting = call(n, Native::IsSprinting, &self.ped, 1)[0] & 255 != 0,
                engine = in_car && call(n, Native::EngineRunning, &car, 1)[0] & 255 != 0,
                kmh = if in_car {
                    let [v, _] = call(
                        n,
                        Native::GetEntityVelocity,
                        &[car[0], car[1], u32::MAX as u64],
                        2,
                    );
                    3.6 * f32::from_bits(v as u32).hypot(f32::from_bits((v >> 32) as u32))
                } else {
                    0.
                },
                nearby = traffic,
                cleared = self.lane.cleared.len(),
                view = ?follow_view(n),
                "Rush hour"
            );
        }
        let left = !view.valid()
            || !downtown::visible(n, true)
            || (driving && !in_car && !self.waiting_entry)
            || ((53.0..APPROACH).contains(&t) && in_car);
        match self.checks.rule(&turn, t, ended, left) {
            // A view is only reported once it has passed: the host takes one outside the limits as a broken reading.
            Ruling::Passed(looks) => {
                for _ in looks.into_iter().flatten().filter(|due| *due >= 0.) {
                    if let Some(report) = super::VIEW.get() {
                        report(view);
                    }
                }
            }
            Ruling::Waits => {}
            Ruling::Left => {
                return Err(format!(
                    "Gameplay diverged at {t:.1} s: player {at:?}, target {target:?}, camera {camera:?}, driving {in_car}"
                ));
            }
        }
        Ok(Step::Playing(elapsed))
    }

    pub(super) fn release(&mut self, n: &Natives<'_>) {
        controls(None);
        call(n, Native::ClearFollowView, &[], 0);
        for id in self.lights.active.iter().flatten() {
            call(n, Native::ResetJunction, &[*id], 0);
        }
        self.lane.resume(n);
        rain(n, -1.);
        let [a, b] = self.ped;
        let present = call(n, Native::DoesEntityExist, &self.ped, 1)[0] & 255 != 0;
        if present {
            call(n, Native::SetPedCanRagdoll, &[a, b, 1], 0);
            reset_movement(n, self.ped);
            self.pursuit.restore(n);
            if (5.32..10.8).contains(&self.last) {
                call(n, Native::PreserveClip, &[a, b, 0], 0);
            }
        }
        for mut car in [self.car, self.getaway].into_iter().flatten() {
            if !flag(n, Native::DoesEntityExist, &car) {
                continue;
            }
            if present && vehicle_of(n, self.ped) == car {
                call(n, Native::ClearPedTasks, &[a, b, 0, 0], 0);
            }
            n.invincible(car, false);
            call(n, Native::ReleaseEntity, &[(&raw mut car) as u64], 0);
        }
    }
}

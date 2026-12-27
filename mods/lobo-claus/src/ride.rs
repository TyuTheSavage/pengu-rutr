//! His place in the back of a vehicle: the bed of a pickup, the trunk of a car, whatever is flat back there, the seat
//! behind the rider of a motorbike, or the handlebars of a bicycle.

use pengvin_mod::Host;

use crate::title::{Player, Vec3};

use crate::animal::{Animal, bone, ground_hit, has_bone};
use crate::figure::MIDDLE;

const ENTERING: u64 = 0x27C8_5A03_06D9_6E51;
const CLOSEST_VEHICLE: u64 = 0xC9BA_E7E4_AD0B_A2FC;
const DIMENSIONS: u64 = 0x2FAB_5818_2347_222A;
const TO_WORLD: u64 = 0x4F1E_D7B7_E766_0CD7;
const TO_LOCAL: u64 = 0xD365_1963_B683_94E5;
const SPEED_VECTOR: u64 = 0x95BE_623A_0D24_F67E;
const HELICOPTER: u64 = 0x6241_EB3F_464A_92E9;
const PLANE: u64 = 0x5350_7852_9427_C5E3;
const SEAT_FREE: u64 = 0x355B_131B_1FAD_3E4E;
const UPRIGHT: u64 = 0x2B04_D9A7_0909_5027;

/// The bones of a bike's rear seat, and of a car's front one, which no bike has.
const REAR_SEAT: &str = "seat_r";
const CAR_SEAT: &str = "seat_dside_f";
/// What only a bicycle has, and its two grips.
const PEDAL: &str = "pedal_l";
const GRIPS: [&str; 2] = ["hbgrip_l", "hbgrip_r"];
/// How far ahead of the grips he sits. In a basket he stands farther ahead: so much higher than the wheel is its floor.
const ON_BARS: f32 = 0.16;
const IN_BASKET: f32 = 0.30;
const FLOOR: f32 = 0.42;
/// How far he sinks down where he sits: his feet are under him.
const SITS: f32 = 0.10;
/// How far he leans back behind a rider, and how far behind the middle of the seat he sits: his beak would touch them.
const LEANS: f32 = 0.24;
const BEHIND: f32 = 0.10;
/// How far apart the places are that are looked at from the rear end on, and how many.
const STEP: f32 = 0.15;
const STEPS: usize = 17;
/// What still counts as flat, from one place to the next.
const FLAT: f32 = 0.07;

#[derive(Clone, Copy)]
pub struct Ride {
    host: Host,
    vehicle: Animal,
    /// Where his middle is, seen from the vehicle: to its right, ahead and up.
    pub spot: Vec3,
    pub on: Spot,
    /// How far the handlebars are turned, and he with them.
    pub turned: f32,
}

/// What kind of place he has.
#[derive(Clone, Copy, PartialEq)]
pub enum Spot {
    /// Flat and roomy: he stands, dances and looks back.
    Bed,
    /// Behind the rider, where a passenger would sit.
    Seat,
    /// On the handlebars or in the basket ahead of them: how far from the middle of the grips, ahead and up.
    Bars(f32, f32),
}

fn cells(at: Vec3) -> [u64; 2] {
    [
        u64::from(at.x.to_bits()) | u64::from(at.y.to_bits()) << 32,
        at.z.to_bits().into(),
    ]
}

fn vector([xy, z]: [u64; 2]) -> Option<Vec3> {
    let [x, y, z] = [xy as u32, (xy >> 32) as u32, z as u32].map(f32::from_bits);
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some(Vec3::new(x, y, z))
}

fn turned(host: Host, native: u64, vehicle: Animal, at: Vec3) -> Option<Vec3> {
    let ([a, b], [xy, z]) = (vehicle.cells(), cells(at));
    // SAFETY: on the script thread, as every function here; the vehicle and a place.
    vector(unsafe { host.natives().call::<2>(native, &[a, b, xy, z]) }?)
}

/// The corners of a model's box.
pub fn box_of(host: Host, model: u64) -> Option<(Vec3, Vec3)> {
    #[repr(C, align(16))]
    #[derive(Default)]
    struct Corner([u64; 2]);
    let (mut low, mut high) = (Corner::default(), Corner::default());
    // SAFETY: as above; the model, and room for both corners.
    unsafe {
        host.natives().call_void(
            DIMENSIONS,
            &[model, &raw mut low as u64, &raw mut high as u64],
        )
    };
    vector(low.0).zip(vector(high.0))
}

/// The same of a vehicle he could ride on.
fn size(host: Host, model: u64) -> Option<(Vec3, Vec3)> {
    let (low, high) = box_of(host, model)?;
    // nothing on two wheels, nothing broken
    (high.x - low.x > 1.2 && high.y - low.y > 1.5).then_some((low, high))
}

/// The vehicle the player is in, or reaches for the door of.
pub fn players(host: Host, me: &Player) -> Option<[u64; 2]> {
    if !me.is_on_foot() {
        return me.vehicle();
    }
    // SAFETY: on the script thread, as every function here; the player's body.
    let id = unsafe { host.natives().call::<2>(ENTERING, &me.cells()) }?;
    (id != [0; 2]).then_some(id)
}

/// Whether somebody stands where they could get into a vehicle.
pub fn is_beside_one(host: Host, here: Vec3) -> bool {
    let Some(vehicle) = closest(host, here) else {
        return false;
    };
    let corners = vehicle.model().and_then(|model| box_of(host, model));
    corners
        .zip(turned(host, TO_LOCAL, vehicle, here))
        .is_some_and(|((low, high), me)| {
            me.x > low.x - 1.5 && me.x < high.x + 1.5 && me.y > low.y - 0.5 && me.y < high.y + 0.5
        })
}

/// The vehicle that is nearest to a place.
fn closest(host: Host, here: Vec3) -> Option<Animal> {
    let [xy, z] = cells(here);
    // SAFETY: as above; a place, how far, any model, all kinds.
    let id = unsafe {
        host.natives()
            .call::<2>(CLOSEST_VEHICLE, &[xy, z, 7f32.to_bits().into(), 0, 70])
    }?;
    Some(Animal::new(host, id)).filter(|vehicle| id != [0; 2] && vehicle.exists())
}

/// The middle between the grips of a bicycle, seen from it, and how far they are turned.
fn grips(host: Host, bike: Animal) -> Option<(Vec3, f32)> {
    let [left, right] = GRIPS.map(|name| {
        has_bone(host, bike.cells(), name)
            .then(|| bone(host, bike.cells(), name))
            .flatten()
            .and_then(|at| turned(host, TO_LOCAL, bike, at))
    });
    let (left, right) = (left?, right?);
    Some((
        crate::lobo::mix(left, right, 0.5),
        (right.y - left.y).atan2(right.x - left.x),
    ))
}

/// Whether he sits on the handlebars or stands in a basket.
fn bars(host: Host, bike: Animal, middle: Vec3, but: Animal) -> Spot {
    let wheel = bone(host, bike.cells(), "wheel_lf")
        .and_then(|at| turned(host, TO_LOCAL, bike, at))
        .map_or(f32::MAX, |at| at.z);
    let floor = |x: f32| {
        let at = |z: f32| turned(host, TO_WORLD, bike, Vec3::new(x, middle.y + IN_BASKET, z));
        let hit = ground_hit(host, at(middle.z + 0.2)?, at(wheel)?, but)?;
        turned(host, TO_LOCAL, bike, hit)
            .map(|hit| hit.z)
            .filter(|z| *z > wheel + FLOOR)
    };
    match (floor(0.0), floor(0.12)) {
        (Some(a), Some(b)) => Spot::Bars(IN_BASKET, a.min(b) + MIDDLE - middle.z),
        _ => Spot::Bars(ON_BARS, MIDDLE - SITS),
    }
}

/// Where he sits behind the rider of a bike, seen from it.
fn seat(host: Host, bike: Animal, model: u64, but: Animal) -> Option<Vec3> {
    if !has_bone(host, bike.cells(), REAR_SEAT) || has_bone(host, bike.cells(), CAR_SEAT) {
        return None;
    }
    let seat = turned(host, TO_LOCAL, bike, bone(host, bike.cells(), REAR_SEAT)?)?;
    let (_, high) = box_of(host, model)?;
    // the top of it, which is not quite where the bone is
    let from = turned(host, TO_WORLD, bike, Vec3::new(0.0, seat.y, high.z + 0.2))?;
    let to = turned(host, TO_WORLD, bike, Vec3::new(0.0, seat.y, seat.z - 0.2))?;
    let top = ground_hit(host, from, to, but)
        .and_then(|hit| turned(host, TO_LOCAL, bike, hit))
        .map(|hit| hit.z)
        .filter(|top| (top - seat.z).abs() < 0.15)
        .unwrap_or(seat.z);
    Some(Vec3::new(0.0, seat.y - BEHIND, top + MIDDLE - SITS))
}

impl Ride {
    /// The vehicle whose rear half the player stands at.
    pub fn behind(host: Host, here: Vec3, but: Animal) -> Option<Self> {
        let vehicle = closest(host, here)?;
        let (low, high) = size(host, vehicle.model()?)?;
        let me = turned(host, TO_LOCAL, vehicle, here)?;
        let there = me.y < low.y + (high.y - low.y) * 0.45
            && me.y > low.y - 1.8
            && me.x > low.x - 1.3
            && me.x < high.x + 1.3;
        there
            .then(|| Self::on(host, vehicle.cells(), but))
            .flatten()
    }

    /// A place for him on this vehicle.
    pub fn on(host: Host, id: [u64; 2], but: Animal) -> Option<Self> {
        let vehicle = Animal::new(host, id);
        let model = vehicle.model()?;
        // SAFETY: as above; the model, and a yes or no.
        let is = |native| {
            unsafe { host.natives().call::<1>(native, &[model]) }
                .is_some_and(|[yes]| yes & 0xFF != 0)
        };
        if is(HELICOPTER) || is(PLANE) {
            return None;
        }
        if has_bone(host, id, PEDAL)
            && let Some((middle, turned)) = grips(host, vehicle)
        {
            let on = bars(host, vehicle, middle, but);
            let mut ride = Self {
                host,
                vehicle,
                spot: middle,
                on,
                turned,
            };
            ride.steer();
            return Some(ride);
        }
        if let Some(spot) = seat(host, vehicle, model, but) {
            let ride = Self {
                host,
                vehicle,
                spot,
                on: Spot::Seat,
                turned: 0.0,
            };
            return Some(ride).filter(Self::is_his);
        }
        let (low, high) = size(host, model)?;
        let mut heights = [None; STEPS];
        for (i, height) in heights.iter_mut().enumerate() {
            let y = low.y + 0.25 + STEP * i as f32;
            let (from, to) = (
                turned(host, TO_WORLD, vehicle, Vec3::new(0.0, y, high.z + 0.4))?,
                turned(host, TO_WORLD, vehicle, Vec3::new(0.0, y, low.z + 0.15))?,
            );
            *height = ground_hit(host, from, to, but)
                .and_then(|hit| turned(host, TO_LOCAL, vehicle, hit))
                .map(|hit| hit.z);
        }
        let (at, height) = place(&heights)?;
        Some(Self {
            host,
            vehicle,
            spot: Vec3::new(0.0, low.y + 0.25 + STEP * at, height + MIDDLE),
            on: Spot::Bed,
            turned: 0.0,
        })
    }

    /// The handlebars turn, and his place with them.
    pub fn steer(&mut self) {
        if let Spot::Bars(ahead, up) = self.on
            && let Some((middle, turned)) = grips(self.host, self.vehicle)
        {
            self.turned = turned;
            self.spot = Vec3::new(
                middle.x - turned.sin() * ahead,
                middle.y + turned.cos() * ahead,
                middle.z + up,
            );
        }
    }

    /// How far he leans back there by himself.
    pub fn leans(&self) -> f32 {
        if self.on == Spot::Seat { LEANS } else { 0.0 }
    }

    pub fn cells(&self) -> [u64; 2] {
        self.vehicle.cells()
    }

    /// Nobody sits where he does.
    fn is_his(&self) -> bool {
        let [a, b] = self.vehicle.cells();
        // SAFETY: as above; the vehicle, and the seat beside or behind the driver's.
        self.on != Spot::Seat
            || unsafe { self.host.natives().call::<1>(SEAT_FREE, &[a, b, 0]) }
                .is_some_and(|[yes]| yes & 0xFF != 0)
    }

    /// Still there, his, and the right way up.
    pub fn is_good(&self) -> bool {
        let [a, b] = self.vehicle.cells();
        self.vehicle.exists()
            && self.is_his()
            // SAFETY: as above; the vehicle, and how far it may lean, in degrees.
            && unsafe { self.host.natives().call::<1>(UPRIGHT, &[a, b, 80f32.to_bits().into()]) }
                .is_some_and(|[yes]| yes & 0xFF != 0)
    }

    /// Where his place is in the world.
    pub fn place(&self) -> Option<Vec3> {
        turned(self.host, TO_WORLD, self.vehicle, self.spot)
    }

    /// Nothing solid is on his way through the air from there. The vehicle itself does not count.
    pub fn is_open_from(&self, from: Vec3, but: Animal) -> bool {
        let Some(place) = self.place() else {
            return false;
        };
        let above = |at: Vec3| Vec3::new(at.x, at.y, at.z + 1.2);
        ground_hit(self.host, above(from), above(place), but)
            .is_none_or(|hit| crate::animal::flat(hit, place) < 3.5)
    }

    pub fn heading(&self) -> Option<f32> {
        self.vehicle.heading()
    }

    /// A place in the world as seen from the vehicle, and the other way round.
    pub fn to_local(self, at: Vec3) -> Option<Vec3> {
        turned(self.host, TO_LOCAL, self.vehicle, at)
    }

    pub fn to_world(self, at: Vec3) -> Option<Vec3> {
        turned(self.host, TO_WORLD, self.vehicle, at)
    }

    /// How fast it goes, ahead.
    pub fn speed(&self) -> f32 {
        let [a, b] = self.vehicle.cells();
        // SAFETY: as above; the vehicle, and yes to its own directions.
        unsafe { self.host.natives().call::<2>(SPEED_VECTOR, &[a, b, 1]) }
            .and_then(vector)
            .map_or(0.0, |speed| speed.y)
    }
}

/// The lowest flat stretch, which is the bed of a pickup and the trunk of a car: its middle, in steps, and its height.
fn place(heights: &[Option<f32>]) -> Option<(f32, f32)> {
    let mut best: Option<(usize, usize, f32)> = None;
    let mut first = 0;
    while first < heights.len() {
        let mut last = first;
        while let (Some(Some(a)), Some(Some(b))) = (heights.get(last), heights.get(last + 1))
            && (a - b).abs() < FLAT
        {
            last += 1;
        }
        if let (Some(low), true) = (heights[first], last >= first + 2)
            && best.is_none_or(|(_, _, height)| low < height - 0.1)
        {
            best = Some((first, last, low));
        }
        first = last + 1;
    }
    let (first, last, _) = best?;
    // in a long bed far from the tailgate, which would hide him from the camera behind
    let at = ((first + last) as f32 / 2.0).max(last as f32 - 2.0);
    heights[at as usize].map(|height| (at, height))
}

/// How the ride throws him about.
#[derive(Clone, Copy, Default)]
pub struct Sway {
    speed: f32,
    heading: Option<f32>,
    /// Back, and to the right, in the vehicle's directions.
    back: f32,
    right: f32,
}

impl Sway {
    /// Returns how far he leans back and to the right.
    pub fn go_on(&mut self, speed: f32, heading: f32, dt: f32) -> (f32, f32) {
        let dt = dt.max(1e-3);
        let faster = (speed - self.speed) / dt;
        let turning = self
            .heading
            .map_or(0.0, |was| crate::body::around(heading - was) / dt);
        (self.speed, self.heading) = (speed, Some(heading));
        let soft = (dt * 5.0).min(1.0);
        self.back += ((faster * 0.035).clamp(-0.35, 0.35) - self.back) * soft;
        self.right += ((speed * turning * 0.035).clamp(-0.4, 0.4) - self.right) * soft;
        (self.back, self.right)
    }
}

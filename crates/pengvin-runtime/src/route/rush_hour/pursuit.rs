use pengvin_core::measurement::rush_hour::{COMBAT, ESCAPE, EXIT};
use pengvin_mod::input::{PAD_DPAD_RIGHT, PAD_X, PAD_Y, Pad};

use super::{
    LAUNCH, LookStick, Native, Natives, PARK, PICKUP, Ped, STOP, World, call, controls, distance,
    f, flag, nearby, path, press_enter, rendered_camera, reset_movement, turn, vector,
};

use super::gear::{C4, PISTOL, WEAPONS, Weapon, current, select};
use crate::route::downtown::{Spawning, hold_task};

const BOARD: f32 = 100.85;
const PLANT: f32 = 52.8;
const DROPS: [f32; 4] = [PLANT, 54.5, 56.2, 57.9];
const TOSS: f32 = 60.5;
const DRAW: f32 = COMBAT as f32 + 1.0;
const VOLLEY: f32 = 63.55;
const CLIP: u32 = 15;
const DETONATE: f32 = 70.55;
const FLEE: f32 = ESCAPE as f32;
const CROSSING: [f32; 3] = [78.08, 79.72, 81.36];
const SECOND: f32 = 87.9;
const BURSTS: [(f32, f32, f32); 2] = [(73.7, 74.1, FLEE), (89.25, 89.55, 92.)];
pub(super) const CHARGES: [usize; 2] = [DROPS.len() + 1, CROSSING.len()];
pub(super) const DETONATIONS: [f32; 2] = [DETONATE, SECOND];

const TRAIL: &[(f32, [f32; 3])] = &[
    (PARK, STOP),
    (51.65, [-445.5, -148., 2.4]),
    (53.3, [-445., -149.6, 2.4]),
    (54.5, [-445., -149.6, 2.4]),
    (56.6, [-441.7, -152., 2.4]),
    (59.1, [-443.5, -164., 2.4]),
    (DRAW, [-446.4, -167., 2.4]),
    (VOLLEY, [-446.6, -166., 2.4]),
    (68.8, [-447.4, -167., 2.4]),
    (DETONATE, [-448.5, -169., 2.4]),
    (72.65, [-448.5, -169., 2.4]),
    (FLEE, [-449.5, -175., 2.4]),
    (78.75, [-449.2, -178., 2.4]),
    (80., [-449., -183., 2.5]),
    (83., [-448.5, -200., 2.5]),
    (86.4, [-447., -207., 2.5]),
    (92., [-447., -214., 2.6]),
    (93.65, [-447., -217., 2.6]),
    (95., [-449.1, -222., 2.7]),
    (96., [-450.15, -227., 2.7]),
    (98.45, [-449.25, -239.2, 2.8]),
    (99.85, [-445.4, -244., 2.8]),
    (BOARD, [-445.2, -248., 2.8]),
    (LAUNCH, PICKUP),
];

pub(super) fn target(t: f32) -> [f32; 3] {
    path(TRAIL, t)
}

pub(super) fn valid() -> bool {
    TRAIL
        .array_windows()
        .all(|&[(a, from), (b, to)]| b > a && distance(from, to) <= 6. * (b - a))
        && distance(target(PLANT), STOP) < 3.
        && distance(target(DETONATE), STOP) > 16.
        && DROPS
            .array_windows()
            .chain(CROSSING.array_windows())
            .all(|&[a, b]| b - a > 1.5)
        && DROPS[3] + 1.5 < TOSS
        && TOSS < DRAW
        && DRAW < VOLLEY
        && VOLLEY < DETONATE
        && DETONATE < FLEE
        && FLEE < CROSSING[0]
        && CROSSING[2] < SECOND
        && SECOND < BOARD
        && BOARD + 3. < LAUNCH
}

#[derive(Default)]
struct Police {
    focus: Option<Ped>,
    next_scan: f32,
    engaged: bool,
    wanted: bool,
}

impl Police {
    fn track(
        &mut self,
        n: &Natives<'_>,
        ped: Ped,
        t: f32,
        camera: [f32; 3],
        ahead: [f32; 3],
    ) -> Option<[f32; 3]> {
        let bearing = |p: [f32; 3]| (camera[0] - p[0]).atan2(p[1] - camera[1]);
        let angle = |p| turn(bearing(p) - bearing(ahead)).abs();
        let band = 46f32.to_radians();
        self.focus = self
            .focus
            .filter(|p| flag(n, Native::DoesEntityExist, p) && !flag(n, Native::IsDead, p));
        if t >= self.next_scan {
            self.next_scan = t + 0.16;
            self.focus = self.focus.filter(|&p| angle(n.coords(p)) < band + 0.08);
            let mut best = if self.focus.is_some() { 0. } else { band };
            nearby(n, ped, Native::NearbyPeds, |p| {
                if !flag(n, Native::IsCop, &p) || flag(n, Native::IsDead, &p) {
                    return;
                }
                if !self.engaged && flag(n, Native::InCombat, &[p[0], p[1], ped[0], ped[1]]) {
                    self.engaged = true;
                    tracing::info!(t, "Rush hour: police engaged");
                }
                let pos = n.coords(p);
                let error = angle(pos);
                if error < best && (7.0..53.).contains(&distance(pos, camera)) {
                    best = error;
                    self.focus = Some(p);
                }
            });
        }
        self.focus.map(|p| {
            let mut pos = n.coords(p);
            pos[2] += 0.28;
            pos
        })
    }
}

/// The shots of a burst, by the rounds in the clip at each tick: a reload within the burst fills the clip again, so
/// its first and last counts alone can hide every shot.
struct Burst {
    clip: u32,
    shots: u32,
}

impl Burst {
    fn read(&mut self, clip: u32) {
        self.shots += self.clip.saturating_sub(clip);
        self.clip = clip;
    }
}

pub(super) struct Pursuit {
    ped: Ped,
    original: u64,
    pistol: Weapon,
    c4: Weapon,
    /// The weapons on their way, with the script thread that asked for each.
    giving: Vec<(usize, u64, Spawning)>,
    crossing_fire: bool,
    stick: LookStick,
    police: Police,
    charges: u64,
    used: u64,
    burst: Option<Burst>,
    reloaded: bool,
    exploded: bool,
}

impl Pursuit {
    pub(super) fn new(n: &Natives<'_>, ped: Ped) -> Self {
        Self {
            ped,
            original: current(n, ped),
            pistol: Weapon::new(n, ped, PISTOL),
            c4: Weapon::new(n, ped, C4),
            giving: Vec::new(),
            crossing_fire: false,
            stick: LookStick::default(),
            police: Police::default(),
            charges: 0,
            used: 0,
            burst: None,
            reloaded: false,
            exploded: false,
        }
    }

    pub(super) fn equip(&mut self, n: &Natives<'_>, token: u32) {
        for weapon in [&mut self.pistol, &mut self.c4] {
            let Some(task) = weapon.equip(n, self.ped, token) else {
                continue;
            };
            match hold_task(n, task, "give weapon") {
                Ok(task) => self.giving.push((n.script_thread(), weapon.hash, task)),
                Err(e) => tracing::warn!(weapon = weapon.hash, "Rush hour: {e}"),
            }
        }
    }

    pub(super) fn arming(&self) -> bool {
        !self.giving.is_empty()
    }

    pub(super) fn arrive(&mut self, n: &Natives<'_>) {
        let [a, b] = self.ped;
        self.giving.retain_mut(|(thread, weapon, task)| {
            if *thread != n.script_thread() {
                // The script that asked may be gone, and only its thread may end the task.
                return !task.expired();
            }
            let Some(ended) = task.ended(n) else {
                return true;
            };
            let carried = flag(n, Native::CarryingWeapon, &[a, b, *weapon]);
            tracing::info!(weapon = *weapon, ?ended, carried, "Rush hour: weapon given");
            false
        });
    }

    /// Checks the weapons before the drive. A player who could not take the pistol uses the sidearm carried instead.
    pub(super) fn armed(&mut self, n: &Natives<'_>) -> Result<(), String> {
        let [a, b] = self.ped;
        let group = |weapon: u64| call(n, Native::WeaponGroup, &[weapon], 1)[0] as u32;
        if !self.c4.carried(n, self.ped) {
            return Err("The player could not be given the C4".into());
        }
        if !self.pistol.carried(n, self.ped) {
            let sidearms = group(PISTOL);
            self.pistol = WEAPONS
                .iter()
                .map(|&weapon| u64::from(weapon))
                .filter(|&weapon| {
                    flag(n, Native::CarryingWeapon, &[a, b, weapon]) && group(weapon) == sidearms
                })
                .map(|weapon| Weapon::new(n, self.ped, weapon))
                .find(Weapon::takes_ammo)
                .ok_or("The player could not be given the pistol")?;
            tracing::info!(weapon = self.pistol.hash, "Rush hour: using the player's own sidearm");
        }
        Ok(())
    }

    pub(super) fn restore(&mut self, n: &Natives<'_>) {
        call(n, Native::ClearWantedLevel, &self.ped, 0);
        self.c4.restore(n, self.ped);
        self.pistol.restore(n, self.ped);
        if self.original != 0 {
            select(n, self.ped, self.original);
        }
    }

    pub(super) fn police_engaged(&self) -> bool {
        self.police.engaged
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        if !self.exploded || !self.crossing_fire {
            return Err("The two C4 detonations were not confirmed".into());
        }
        if !self.police.wanted {
            return Err("The police search did not start".into());
        }
        Ok(())
    }

    fn actions(
        &mut self,
        n: &Natives<'_>,
        car: Ped,
        at: [f32; 3],
        last: f32,
        t: f32,
    ) -> Result<(), String> {
        let crossed = |s| last < s && t >= s;
        if crossed(50.) {
            n.invincible(car, false);
        }
        for (aim, _, end) in BURSTS {
            if crossed(aim) {
                // The reserve AmmoCount does not fall when the pistol fires; the clip does.
                self.burst = self
                    .pistol
                    .clip_count(n, self.ped)
                    .map(|clip| Burst { clip, shots: 0 });
            } else if ((aim..end).contains(&t) || crossed(end))
                && let Some(burst) = &mut self.burst
                && let Some(clip) = self.pistol.clip_count(n, self.ped)
            {
                burst.read(clip);
            }
            if crossed(end) {
                let shots = self.burst.take().map_or(0, |burst| burst.shots);
                if shots == 0 {
                    return Err(format!("No pistol shots after the explosion at {aim:.1} s"));
                }
                tracing::info!(
                    t,
                    shots,
                    police_engaged = self.police.engaged,
                    "Rush hour: burst"
                );
            }
        }
        let crossing_stock = CROSSING.len() as u64 + self.c4.reserve();
        if crossed(51.65) || crossed(FLEE) {
            let needed = if t < FLEE {
                CHARGES[0] as u64
            } else {
                crossing_stock
            };
            self.charges = self.c4.refill(n, self.ped, needed)?;
            select(n, self.ped, C4);
            self.used = 0;
            tracing::info!(t, stock = self.charges, "Rush hour: armed");
        }
        if (51.65..63.).contains(&t) || (FLEE..84.).contains(&t) {
            self.c4.remember(n, self.ped);
            let stock = self.c4.count(n, self.ped).ok_or("Missing C4 ammunition")?;
            let spent = self.charges.saturating_sub(stock);
            if self.used != spent {
                self.used = spent;
                tracing::info!(t, spent, ?at, "Rush hour: C4");
            }
        }
        if crossed(60.) {
            self.charges = self.used + self.c4.refill(n, self.ped, crossing_stock + 1)?;
        }
        if [57.3, VOLLEY, DETONATE, FLEE, SECOND]
            .into_iter()
            .any(crossed)
        {
            let wanted = call(n, Native::GetWantedLevel, &self.ped, 1)[0] as u32;
            tracing::info!(t, wanted, "Rush hour: sighting");
            if wanted > 0 {
                self.police.wanted = true;
                let [a, b] = self.ped;
                let incident = call(n, Native::WantedIncident, &[a, b, 0, 0], 1)[0] as i32;
                if incident >= 0 {
                    let id = incident as u64;
                    call(n, Native::DispatchAlways, &[id, 1], 0);
                    call(n, Native::DispatchDelay, &[id, f(0.)], 0);
                    call(n, Native::DispatchPolice, &[id, 1], 0);
                }
                call(n, Native::ReportSpotted, &[a, b, 0], 0);
            }
        }
        if crossed(DRAW) || crossed(83.5) {
            let expected = CHARGES[usize::from(t >= FLEE)];
            if self.used != expected as u64 {
                return Err(format!("Placed {} of {expected} C4 charges", self.used));
            }
            self.pistol
                .refill(n, self.ped, if t < FLEE { 60 } else { 8 })?;
            select(n, self.ped, self.pistol.hash);
        }
        if (DRAW..VOLLEY).contains(&t) {
            self.pistol.remember(n, self.ped);
        }
        if crossed(VOLLEY) {
            let clip = self.pistol.load(n, self.ped, CLIP);
            tracing::info!(t, ?clip, "Rush hour: pistol loaded");
        }
        if (SECOND..SECOND + 2.).contains(&t) && !self.crossing_fire {
            let [a, b] = vector([-449., -188., 2.4]);
            if flag(n, Native::ExplosionNearby, &[u32::MAX as u64, a, b, f(15.)]) {
                self.crossing_fire = true;
                tracing::info!(t, "Rush hour: crossing explosion");
            }
        }
        if (VOLLEY..DETONATE).contains(&t)
            && !self.reloaded
            && flag(n, Native::IsReloading, &self.ped)
        {
            self.reloaded = true;
            tracing::info!(t, "Rush hour: reloading");
        }
        if crossed(DETONATE) && !self.reloaded {
            return Err("The pistol did not reload before detonation".into());
        }
        if t >= DETONATE && !self.exploded {
            if flag(n, Native::DoesEntityExist, &car) && flag(n, Native::OnFire, &car) {
                self.exploded = true;
                tracing::info!(t, "Rush hour: car on fire");
            } else if t > 72.65 {
                return Err("The C4 did not ignite the car".into());
            }
        }
        Ok(())
    }

    pub(super) fn tick(
        &mut self,
        n: &Natives<'_>,
        car: Ped,
        at: [f32; 3],
        last: f32,
        t: f32,
    ) -> Result<(), String> {
        self.actions(n, car, at, last, t)?;
        let [camera, _, _, forward] = rendered_camera(n).ok_or("Missing gameplay camera")?;
        let yaw = (-forward[0]).atan2(forward[1]);
        let pitch = forward[2].clamp(-1., 1.).asin();
        let mut pad = Pad::default();
        if t >= BOARD {
            if last < BOARD {
                reset_movement(n, self.ped);
            }
            if press_enter(last, t, BOARD) {
                pad.buttons = PAD_Y;
            }
            controls(Some(pad));
            return Ok(());
        }
        if t < EXIT as f32 + 0.15 {
            pad.left_trigger = 0.5;
        } else if t < 49.61 {
            pad.buttons = PAD_Y;
        } else if DROPS
            .iter()
            .chain(&CROSSING)
            .any(|&start| (start..start + 0.53).contains(&t))
        {
            pad.buttons = PAD_X;
        } else if DETONATIONS
            .into_iter()
            .any(|start| (last < start && t >= start) || (start..start + 0.09).contains(&t))
        {
            pad.buttons = PAD_DPAD_RIGHT;
        }
        let Some((movement, mut look)) = direction(t, at) else {
            controls(Some(pad));
            return Ok(());
        };
        if (TOSS..TOSS + 0.52).contains(&t) {
            pad.right_trigger = 1.;
        }
        let burst = BURSTS
            .into_iter()
            .find(|&(aim, _, end)| (aim..end).contains(&t));
        let aim = (60.0..61.35).contains(&t) || (62.15..69.6).contains(&t) || burst.is_some();
        if (DRAW..73.7).contains(&t) && flag(n, Native::DoesEntityExist, &car) {
            look = n.coords(car);
            look[2] += if t < DETONATE {
                0.12
            } else if t < 72.65 {
                0.16
            } else {
                0.4
            };
        }
        if (86.4..89.25).contains(&t) {
            look = [-448., -189., 0.42];
        }
        if (VOLLEY..92.).contains(&t) {
            let officer = self.police.track(n, self.ped, t, camera, look);
            if let Some((_, start, _)) = burst {
                look = officer.unwrap_or(look);
                if t >= start && (t - start) % 0.49 < 0.14 {
                    pad.right_trigger = 1.;
                }
            }
        }
        if aim {
            pad.left_trigger = 1.;
            if (VOLLEY..68.8).contains(&t) && (t - VOLLEY) % 0.316 < 0.14 {
                pad.right_trigger = 1.;
            }
        }
        let [a, b] = self.ped;
        if let Movement::Sprint(..) = movement {
            call(n, Native::MinMove, &[a, b, f(2.1)], 0);
            call(n, Native::SetMoveBlend, &[a, b, f(2.2)], 0);
        } else {
            reset_movement(n, self.ped);
        }
        let (x, y, strength) = match movement {
            Movement::Walk(x, y, strength) => (x, y, strength),
            Movement::Sprint(x, y) => (x, y, 1.),
            Movement::Stop => (at[0], at[1], 0.),
        };
        let (dx, dy) = (x - at[0], y - at[1]);
        let scale = strength / dx.hypot(dy).max(1.45);
        let (s, c) = yaw.sin_cos();
        pad.left_x = (dx * c + dy * s) * scale;
        pad.left_y = (-dx * s + dy * c) * scale;
        let [dx, dy, dz] = std::array::from_fn(|i| look[i] - camera[i]);
        let axis = |error: f32, gain: f32| {
            if error.abs() < 0.009 {
                0.
            } else {
                (0.21 + gain * (error.abs() - 0.009))
                    .min(0.94)
                    .copysign(error)
            }
        };
        let alpha = 1. - (-(t - last) * 16.).exp();
        let horizontal = axis(turn(yaw - (-dx).atan2(dy)), if aim { 3.2 } else { 1.5 });
        let vertical = axis(dz.atan2(dx.hypot(dy)) - pitch, 2.1);
        self.stick.x += (horizontal - self.stick.x) * alpha;
        self.stick.y += (vertical - self.stick.y) * alpha;
        pad.right_x = self.stick.x;
        pad.right_y = self.stick.y;
        controls(Some(pad));
        Ok(())
    }
}

enum Movement {
    Stop,
    Walk(f32, f32, f32),
    Sprint(f32, f32),
}

fn direction(t: f32, at: [f32; 3]) -> Option<(Movement, [f32; 3])> {
    use Movement::*;
    Some(match t {
        ..51.65 => return None,
        ..PLANT => (Walk(-445., -149.6, 0.66), [-444., -172., 0.]),
        ..54.5 => (Stop, [-459., -160., 0.]),
        ..56.6 => (Walk(-440., -154., 1.), [-435., -175., 1.]),
        ..59.1 => (Sprint(-444., -166.), [-445., -201., 1.]),
        ..59.95 => (Walk(-446., -167., 1.), [-464., -156., 1.]),
        ..DRAW => (Walk(-446.4, -167., 0.94), [-438., -146., 0.]),
        ..62.15 => (Walk(-446.4, -167., 0.94), STOP),
        ..VOLLEY => (Walk(-446.6, -165., 0.78), STOP),
        ..68.8 => (Walk(-447.4, -167., 0.68), STOP),
        ..69.6 => (Walk(-448.2, -168., 0.85), STOP),
        ..DETONATE => (Walk(-448.5, -169., 0.9), STOP),
        ..72.65 => (Stop, STOP),
        ..73.7 => (Walk(-450., -173., 1.), STOP),
        ..74.1 => (Walk(-449.7, -173.5, 0.86), [-445., -143., 2.]),
        ..FLEE => (Walk(-449.5, -175., 0.86), [-445., -143., 2.]),
        ..78.75 => (Walk(-449., -182., 1.), [-480., -180., 1.]),
        ..84.8 => {
            let pace = if at[1] > -200. {
                Sprint(-448., -209.)
            } else {
                Walk(-447., -209., 1.)
            };
            (pace, [-446., -221., 0.])
        }
        ..86.4 => (Walk(-447., -209., 1.), [-481., -206., 0.]),
        ..88. => (Walk(-447., -209., 0.74), [-444., -173., 2.]),
        ..88.85 => (Walk(-447., -212., 0.66), [-444., -170., 2.]),
        ..92. => (Walk(-447., -216., 0.7), [-444., -170., 2.]),
        ..93.65 => (Walk(-447., -219., 1.), [-480., -225., 1.]),
        ..98.45 => {
            let x = if at[1] > -227. { -450.15 } else { -449.25 };
            let y = at[1] - 4.5;
            let pace = if at[1] >= target(t)[1] - 1. {
                Sprint(x, y)
            } else {
                Walk(x, y, 1.)
            };
            (pace, [x, -265., 0.])
        }
        ..99.85 => (Sprint(-444.2, -244.8), [-444., -254., 1.]),
        _ => (Walk(-445.15, -248.35, 1.), [-446., -257., 1.]),
    })
}

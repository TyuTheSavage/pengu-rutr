//! How he flies to the player: round in a wide curve, beside them while they run, and down in front of them.

use std::f32::consts::TAU;

use crate::title::Vec3;

use crate::animal::{ahead_of, flat, toward};
use crate::body::around;

/// How fast he glides back, how fast he can go after somebody, and how near the player he lands.
const GLIDE: f32 = 3.4;
const FASTEST: f32 = 15.0;
const LANDS: f32 = 1.6;
/// The fastest he turns, back from a shot and on his way after somebody.
const TURN: f32 = 1.7;
const CHASE: f32 = 4.0;
/// How far he leans into a curve, for how fast he turns.
const LEAN: f32 = -0.3;
/// From this far on he stays up in the air, until he is this near.
const UP: f32 = 10.0;
const DOWN: f32 = 6.0;
/// How high he flies then.
const HEIGHT: f32 = 1.3;
/// Somebody faster than this is not landed at, but flown beside: slower, he can waddle after them.
const RUNS: f32 = 4.2;

/// The player: where they are, how they move, and whether he can land there.
#[derive(Clone, Copy)]
pub struct Goal {
    pub at: Vec3,
    pub speed: Vec3,
    pub water: bool,
}

pub struct Glide {
    /// The way round he goes, how fast he turns now, how long he has flown, and how long a wall still holds him up.
    side: f32,
    rate: f32,
    t: f32,
    bumped: f32,
    /// How much higher than usual he flies, over what was in his way, and for how long things have been.
    over: f32,
    pub stuck: f32,
    /// He stays up in the air.
    pub up: bool,
}

impl Glide {
    /// `off` is how far round the player is from where he looks.
    pub fn begin(off: f32, up: bool) -> Self {
        Self {
            side: 1f32.copysign(off),
            rate: 0.0,
            t: 0.0,
            bumped: 0.0,
            over: 0.0,
            stuck: 0.0,
            up,
        }
    }

    pub fn bump(&mut self) {
        self.bumped = 0.7;
        self.over = (self.over + 0.8).min(6.0);
    }

    /// Flies on, `height` above what he would stand on. Returns how far he leans into the curve, and how far forward.
    pub fn go_on(
        &mut self,
        at: Vec3,
        speed: &mut Vec3,
        heading: &mut f32,
        goal: Goal,
        height: f32,
        dt: f32,
    ) -> (f32, f32) {
        let runs = goal.speed.x.hypot(goal.speed.y);
        let beside = runs > RUNS || goal.water;
        self.t += dt;
        self.bumped -= dt;
        self.stuck = if self.bumped > 0.0 {
            self.stuck + dt
        } else {
            (self.stuck - dt * 0.5).max(0.0)
        };
        self.over = (self.over - dt * 0.4).max(0.0);

        // beside somebody who runs, and a little ahead, since he sees them a moment late
        let to = if beside && runs > 0.5 {
            let (x, y) = (goal.speed.x / runs, goal.speed.y / runs);
            Vec3::new(
                goal.at.x + goal.speed.x * 0.25 + y * 1.4,
                goal.at.y + goal.speed.y * 0.25 - x * 1.4,
                goal.at.z,
            )
        } else if beside {
            // somebody who floats: next to them, on the side he is on, not over their head
            let (x, y) = (at.x - goal.at.x, at.y - goal.at.y);
            let off = x.hypot(y);
            let (x, y) = if off > 0.05 {
                (x / off, y / off)
            } else {
                (1.0, 0.0)
            };
            Vec3::new(goal.at.x + x * LANDS, goal.at.y + y * LANDS, goal.at.z)
        } else {
            goal.at
        };
        let far = flat(at, to);
        let left = (far - if beside { 0.0 } else { LANDS }).max(0.0);
        if beside || left > UP {
            self.up = true;
            self.t = self.t.min(2.0);
        } else if left < DOWN {
            self.up = false;
        }

        let mut off = around(toward(at, to) - *heading);
        let mut there = false;
        if self.up {
            // straight to his place, where he is as fast as they are
            let bumped = if self.bumped > 0.0 { 0.1 } else { 1.0 };
            let (x, y) = (
                (goal.speed.x + (to.x - at.x) * 1.3) * bumped,
                (goal.speed.y + (to.y - at.y) * 1.3) * bumped,
            );
            let slower = ((runs + 8.0).min(FASTEST) / x.hypot(y).max(0.01)).min(1.0);
            let grip = (dt * 2.6).min(1.0);
            speed.x += (x * slower - speed.x) * grip;
            speed.y += (y * slower - speed.y) * grip;
            // and he looks where he goes
            off = if speed.x.hypot(speed.y) > 0.8 {
                around((-speed.x).atan2(speed.y) - *heading)
            } else {
                0.0
            };
            let wanted = (off * 5.0).clamp(-CHASE, CHASE);
            self.rate += (wanted - self.rate) * (dt * 8.0).min(1.0);
            *heading += self.rate * dt;
        } else {
            if off.abs() > 2.2 && off * self.side < 0.0 {
                // the player is right behind him: on the way he began, not to and fro
                off += self.side * TAU;
            }
            let wanted = (off * 2.0).clamp(-TURN, TURN);
            self.rate += (wanted - self.rate) * (dt * 3.5).min(1.0);
            *heading += self.rate * dt;

            there = left < 0.15 && off.abs() < 1.2;
            let pace = if there {
                0.0
            } else if self.bumped > 0.0 {
                0.5
            } else if off.abs() < 1.2 {
                // and no slower than somebody who walks on
                GLIDE.min(0.7 + left * 1.4).max(runs)
            } else {
                GLIDE
            };
            let ahead = ahead_of(*heading, pace, 0.0);
            let grip = (dt * 2.8).min(1.0);
            speed.x += (ahead.x - speed.x) * grip;
            speed.y += (ahead.y - speed.y) * grip;
        }

        let rise = if self.up {
            ((HEIGHT + self.over - height) * 1.8).clamp(-2.5, 3.2)
        } else if there || self.t > 9.0 {
            -1.5
        } else {
            // down as slowly as the way back is long, so that he touches the ground when he is there
            let way = left + off.abs() * GLIDE / TURN;
            -(height / (way / GLIDE + 0.5)).clamp(0.3, 3.0)
        };
        speed.z += (rise - speed.z) * (dt * 4.0).min(1.0);
        let flies = speed.x.hypot(speed.y);
        (LEAN * self.rate, -((flies - GLIDE) * 0.06).clamp(0.0, 0.6))
    }
}

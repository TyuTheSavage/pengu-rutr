//! How he waddles after the player: with quick small steps, rocking from side to side, to a place beside them.

use std::f32::consts::PI;

use crate::title::Vec3;

use crate::animal::{ahead_of, flat, toward};
use crate::body::{Pose, around};
use crate::figure::{Feet, Limbs, MIDDLE};
use crate::flight::Goal;

/// As fast as his short legs go. The title's own walk brings him along at half a meter a second.
const FASTEST: f32 = 4.4;
/// How quickly he gets faster and slower, and how fast he turns at most.
const PUSH: f32 = 5.5;
const TURN: f32 = 4.5;
/// How far beside a player who walks he keeps, and how far from one who stands he stops.
const BESIDE: f32 = 1.4;
const AHEAD: f32 = 0.4;
const STOPS: f32 = 1.8;
/// The same for a stroll, and how fast he goes then.
const ARRIVES: f32 = 0.12;
const STROLLS: f32 = 0.6;
/// Slower than this the player stands.
const STANDS: f32 = 0.5;
/// How high a step he climbs, and how far down he goes.
const CLIMBS: f32 = 0.55;
const DROPS: f32 = 1.6;
/// Nearer than this to the player he is with them, whatever is beside him.
const WITH: f32 = 2.6;
/// How long something may be in his way until he takes his wings.
const PATIENCE: f32 = 1.6;
/// How far ahead he looks for it, and the ways round it he tries.
const FEELS: f32 = 0.6;
/// As near as his belly comes to it.
const BELLY: f32 = 0.28;
const ROUND: [f32; 7] = [0.0, 0.5, -0.5, 1.0, -1.0, 1.8, -1.8];

/// How it goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goes {
    On,
    /// He is with the player, who stands.
    There,
    /// He does not get there on foot.
    Stuck,
}

pub struct Waddle {
    at: Vec3,
    heading: f32,
    rate: f32,
    pace: f32,
    /// How many steps he has made, and how much of the rocking there is.
    steps: f32,
    rocks: f32,
    /// How far beside the straight way he goes, until when, and how long things have been in his way.
    round: f32,
    holds: f32,
    held: f32,
    /// He is not after somebody: only a few steps, to a place he likes.
    strolls: bool,
}

impl Waddle {
    pub fn begin(at: Vec3, heading: f32, pace: f32) -> Self {
        Self {
            at,
            heading,
            rate: 0.0,
            pace,
            steps: 0.0,
            rocks: 0.0,
            round: 0.0,
            holds: 0.0,
            held: 0.0,
            strolls: false,
        }
    }

    pub fn stroll(at: Vec3, heading: f32) -> Self {
        Self {
            strolls: true,
            ..Self::begin(at, heading, 0.0)
        }
    }

    pub fn speed(&self) -> Vec3 {
        ahead_of(self.heading, self.pace, 0.0)
    }

    /// How far from a place he stops.
    fn stops(&self) -> f32 {
        if self.strolls { ARRIVES } else { STOPS }
    }

    /// Nothing holds him up here, whatever is beside him.
    fn is_with(&self, near: f32) -> bool {
        !self.strolls && near <= WITH
    }

    /// Where he wants to be, and how fast he is there.
    fn wants(&self, goal: Goal) -> (Vec3, f32) {
        let runs = goal.speed.x.hypot(goal.speed.y);
        if runs < STANDS {
            let off = toward(goal.at, self.at);
            return (plus(goal.at, ahead_of(off, self.stops(), 0.0)), 0.0);
        }
        // on the side he is on already, and a little ahead: behind them the camera would not show him
        let (x, y) = (goal.speed.x / runs, goal.speed.y / runs);
        let side = (self.at.x - goal.at.x) * y - (self.at.y - goal.at.y) * x;
        let side = BESIDE.copysign(side);
        let to = Vec3::new(
            goal.at.x + y * side + x * AHEAD,
            goal.at.y - x * side + y * AHEAD,
            goal.at.z,
        );
        (to, runs)
    }

    /// One moment. `ground` is how high the ground is at a place seen from a height, and `free` whether nothing solid is
    /// between two places.
    pub fn go_on(
        &mut self,
        goal: Goal,
        dt: f32,
        ground: impl Fn(Vec3) -> Option<f32>,
        free: impl Fn(Vec3, Vec3) -> bool,
    ) -> Goes {
        let (to, runs) = self.wants(goal);
        let left = flat(self.at, to);
        let near = flat(self.at, goal.at);
        if runs == 0.0 && (left < 0.2 || near < self.stops()) && self.pace < 0.35 {
            return Goes::There;
        }
        let way = toward(self.at, to);
        let mut pace = if runs == 0.0 {
            if near < self.stops() {
                0.0
            } else {
                (left * 1.8).max(0.3)
            }
        } else {
            // as fast as they are when he is beside them, and faster while he is behind
            let along = ahead_of(way, 1.0, 0.0);
            let ahead = (along.x * goal.speed.x + along.y * goal.speed.y).max(0.0);
            let part = (left / 0.8).min(1.0);
            (runs * (1.0 - part) + ahead * part + left * 0.9).max(0.0)
        }
        .min(if self.strolls { STROLLS } else { FASTEST });

        // a look at what is in his way, and round it
        self.holds -= dt;
        if self.holds <= 0.0 && pace > 0.0 {
            self.holds = 0.12;
            let far = (FEELS + self.pace * 0.3).min(left.max(BELLY));
            let side = if self.round < 0.0 { -1.0 } else { 1.0 };
            let opens = ROUND.into_iter().map(|off| off * side).find(|off| {
                let next = plus(self.at, ahead_of(way + off, far, 0.0));
                self.steps_to(next, &ground)
                    .is_some_and(|next| free(self.at, next))
            });
            match opens {
                Some(off) => {
                    if off != 0.0 {
                        self.holds = 0.3;
                    }
                    self.round = off;
                    self.held = if off == 0.0 || self.is_with(near) {
                        (self.held - 0.12).max(0.0)
                    } else {
                        self.held + 0.12
                    };
                }
                None => {
                    if !self.is_with(near) {
                        self.held += 0.4;
                    }
                    self.pace = self.pace.min(0.3);
                }
            }
        }
        if self.held > PATIENCE {
            return Goes::Stuck;
        }

        let way = if left < 0.35 && runs > 0.0 {
            // beside them he looks where they go
            (-goal.speed.x).atan2(goal.speed.y)
        } else {
            way
        };
        let off = around(way + self.round - self.heading);
        let wanted = (off * 6.0).clamp(-TURN, TURN);
        self.rate += (wanted - self.rate) * (dt * 10.0).min(1.0);
        self.heading += self.rate * dt;
        // he turns before he goes
        pace *= off.cos().max(0.12);
        self.pace += (pace - self.pace).clamp(-PUSH * 1.6 * dt, PUSH * dt);

        let next = plus(self.at, self.speed_for(dt));
        let belly = plus(self.at, ahead_of(self.heading, BELLY, 0.0));
        let open =
            self.pace < 0.05 || free(self.at, self.steps_to(belly, &ground).unwrap_or(belly));
        match self.steps_to(next, &ground).filter(|_| open) {
            Some(next) => {
                // up a step at once, down a little later
                let off = next.z - self.at.z;
                let by = (off * (1.0 - (-16.0 * dt).exp())).max(-5.0 * dt);
                self.at = Vec3::new(next.x, next.y, self.at.z + by);
            }
            None => {
                self.pace = 0.0;
                if !self.is_with(near) {
                    self.held += dt;
                }
            }
        }
        self.step(dt);
        Goes::On
    }

    fn step(&mut self, dt: f32) {
        let moves = ((self.pace + self.rate.abs() * 0.12) / 0.4).min(1.0);
        self.rocks += (moves - self.rocks) * (dt * 7.0).min(1.0);
        self.steps += self.quick() * moves.max(0.2) * dt;
    }

    /// How many steps he makes in a second.
    fn quick(&self) -> f32 {
        1.9 + 1.05 * self.pace
    }

    /// Stands where he is, or turns there with small steps. `ground` is how high the ground is.
    pub fn stand(&mut self, looks: Option<f32>, ground: Option<f32>, dt: f32) {
        let off = looks.map_or(0.0, |looks| around(looks - self.heading));
        let wanted = (off * 5.0).clamp(-3.2, 3.2);
        self.rate += (wanted - self.rate) * (dt * 10.0).min(1.0);
        self.heading += self.rate * dt;
        self.pace = (self.pace - PUSH * 1.6 * dt).max(0.0);
        if let Some(ground) = ground {
            self.at.z += (ground + MIDDLE - self.at.z) * (1.0 - (-16.0 * dt).exp());
        }
        self.step(dt);
    }

    fn speed_for(&self, dt: f32) -> Vec3 {
        ahead_of(self.heading, self.pace * dt, 0.0)
    }

    /// Where he would stand there, if he can go there.
    fn steps_to(&self, next: Vec3, ground: &impl Fn(Vec3) -> Option<f32>) -> Option<Vec3> {
        let feet = self.at.z - MIDDLE;
        let high = ground(Vec3::new(next.x, next.y, feet + CLIMBS + 0.1))?;
        (-DROPS..CLIMBS)
            .contains(&(high - feet))
            .then_some(Vec3::new(next.x, next.y, high + MIDDLE))
    }

    /// How far up he is in the middle of a step.
    fn up(&self) -> f32 {
        let beat = (self.steps * PI).sin();
        beat * beat * (0.022 + 0.045 * (self.pace / FASTEST).min(1.0)) * self.rocks
    }

    /// What his feet and wings do meanwhile: he holds the wings a little out, and one higher than the other.
    pub fn limbs(&self) -> Limbs {
        let beat = (self.steps * PI).sin() * self.rocks;
        let fast = (self.pace / FASTEST).min(1.0);
        let out = 0.05 + (0.20 + 0.45 * fast) * self.rocks;
        Limbs {
            wings: [out + beat * 0.16, out - beat * 0.16],
            feet: Feet::Stand(self.up()),
            steps: self.steps,
            stride: (self.pace / self.quick() / 2.0).min(0.10) * self.rocks,
            lift: (0.030 + 0.035 * fast) * self.rocks,
            ..Limbs::default()
        }
    }

    /// How he is shown: up with every step, over to the foot he stands on, and a little ahead of his feet.
    pub fn pose(&self) -> Pose {
        let beat = (self.steps * PI).sin();
        let fast = (self.pace / FASTEST).min(1.0);
        Pose {
            at: Vec3::new(self.at.x, self.at.y, self.at.z + self.up()),
            pitch: -0.18 * fast,
            roll: beat * (0.21 - 0.05 * fast) * self.rocks,
            heading: self.heading + (self.steps * PI).cos() * 0.11 * self.rocks,
        }
    }
}

fn plus(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

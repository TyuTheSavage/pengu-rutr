//! How he is shown. Whatever he does next begins where he is, as he stands and as fast as he moves: no jumps, no jolts.

use std::f32::consts::{PI, TAU};

use crate::title::Vec3;

use crate::animal::On;
use crate::figure::{Figure, Limbs};

/// An angle as the shorter way round.
pub fn around(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// Where the middle of his body is, and how it is turned.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pose {
    pub at: Vec3,
    pub pitch: f32,
    pub roll: f32,
    pub heading: f32,
}

impl Pose {
    /// Upright at a place.
    pub fn stands(at: Vec3, heading: f32) -> Self {
        Self {
            at,
            heading,
            ..Self::default()
        }
    }

    fn cells(self) -> [f32; 6] {
        [
            self.at.x,
            self.at.y,
            self.at.z,
            self.pitch,
            self.roll,
            self.heading,
        ]
    }

    /// How far this is from another one, the shorter way round for the angles.
    fn less(self, other: Self) -> [f32; 6] {
        let (a, b) = (self.cells(), other.cells());
        std::array::from_fn(|i| {
            if i < 3 {
                a[i] - b[i]
            } else {
                around(a[i] - b[i])
            }
        })
    }

    fn plus(self, off: [f32; 6]) -> Self {
        Self {
            at: Vec3::new(self.at.x + off[0], self.at.y + off[1], self.at.z + off[2]),
            pitch: self.pitch + off[3],
            roll: self.roll + off[4],
            heading: self.heading + off[5],
        }
    }
}

/// How far he still is from where he should be, and how that shrinks to nothing.
#[derive(Clone, Copy, Default)]
struct Ease {
    off: [f32; 6],
    speed: [f32; 6],
    quick: f32,
}

impl Ease {
    fn go_on(&mut self, dt: f32) -> [f32; 6] {
        let fades = (-self.quick * dt).exp();
        for (off, speed) in self.off.iter_mut().zip(&mut self.speed) {
            let push = *speed + self.quick * *off;
            *off = (*off + push * dt) * fades;
            *speed = (*speed - self.quick * push * dt) * fades;
        }
        self.off
    }
}

/// Farther than this he does not glide over: he was put somewhere else.
const FAR: f32 = 6.0;

pub struct Body {
    pub figure: Figure,
    /// What he does with his head, wings and feet.
    pub limbs: Limbs,
    /// Where he really is. What carries him may have moved on since he was last shown.
    is: Vec3,
    shown: Pose,
    speed: [f32; 6],
    ease: Ease,
    /// Something else begins: how quickly he goes over to it, and how fast that moves by itself.
    turns: Option<(f32, Vec3)>,
}

impl Body {
    pub fn new(figure: Figure) -> Self {
        Self {
            figure,
            limbs: Limbs::default(),
            is: Vec3::default(),
            shown: Pose::default(),
            speed: [0.0; 6],
            ease: Ease::default(),
            turns: None,
        }
    }

    pub fn shown(&self) -> Pose {
        Pose {
            at: self.is,
            ..self.shown
        }
    }

    /// Where he is at the start of this moment.
    pub fn is_at(&mut self, at: Vec3) {
        self.is = at;
    }

    /// Puts him somewhere else, at once.
    pub fn put(&mut self, pose: Pose) {
        (self.shown, self.is) = (pose, pose.at);
        self.speed = [0.0; 6];
        (self.ease, self.turns) = (Ease::default(), None);
        self.figure.pose(pose, &self.limbs, 0.0);
    }

    /// What is shown next is something else, which moves at `speed` itself. The larger `quick`, the sooner he is there:
    /// after 4 / `quick` seconds next to nothing is left.
    pub fn turn_to(&mut self, quick: f32, speed: Vec3) {
        self.turns = Some((quick, speed));
    }

    fn saw(&mut self, now: Pose, dt: f32) {
        let went = now.less(self.shown);
        let jumped = went[..3].iter().any(|off| off.abs() > 2.0);
        self.speed = went.map(|off| if jumped { 0.0 } else { off / dt.max(1e-3) });
        self.shown = now;
    }

    /// How far beside `wanted` he is shown in this moment.
    fn off(&mut self, wanted: Pose, dt: f32) -> [f32; 6] {
        if let Some((quick, speed)) = self.turns.take() {
            self.shown.at = self.is;
            let mut off = self.shown.less(wanted);
            for (off, speed) in off.iter_mut().zip(self.speed) {
                // he would have gone on for this moment too
                *off += speed * dt;
            }
            self.ease = Ease::default();
            if off[..3].iter().all(|off| off.abs() < FAR) {
                let itself = [speed.x, speed.y, speed.z, 0.0, 0.0, 0.0];
                self.ease = Ease {
                    off,
                    speed: std::array::from_fn(|i| self.speed[i] - itself[i]),
                    quick,
                };
            }
        }
        let off = self.ease.go_on(dt);
        self.saw(wanted.plus(off), dt);
        self.is = self.shown.at;
        off
    }

    /// Shows him somewhere in the world.
    pub fn show(&mut self, wanted: Pose, dt: f32) {
        self.off(wanted, dt);
        self.figure.pose(self.shown, &self.limbs, dt);
    }

    /// Shows him on something that carries him, and that moves on by itself between two of our moments. `spot` is how he
    /// is on it, seen from there; `wanted` the same in the world.
    pub fn show_on(&mut self, who: On, heading: f32, spot: Pose, wanted: Pose, dt: f32) {
        let mut off = self.off(wanted, dt);
        let (sin, cos) = heading.sin_cos();
        (off[0], off[1]) = (off[0] * cos + off[1] * sin, off[1] * cos - off[0] * sin);
        self.figure
            .ride(who, spot.plus(off), self.shown, &self.limbs, dt);
    }
}

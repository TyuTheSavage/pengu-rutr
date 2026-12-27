//! A penguin made of props of our own: his body, and what turns on it. The title only draws them, he moves by himself.

use std::f32::consts::{PI, TAU};

use crate::title::Vec3;

use crate::animal::{Animal, On};
use crate::body::{Pose, around};
use crate::sound::FLAPS;

/// His pieces, as `model/prop.py` names them: body, head, tip of the hat, wings and feet, left ones first.
pub const LOBO: [u64; 7] = [
    BODY,
    0x542E_CE2F_D665_4285,
    0xD56F_A235_49BD_BF0E,
    WINGS[0],
    WINGS[1],
    0xD1AC_9A07_1D46_5FD3,
    0x369F_6F95_22CD_6485,
];
/// The pieces of one of the others, who only move their wings.
pub const PENGUIN: [u64; 3] = [0xAC60_9A20_1642_22E3, WINGS[0], WINGS[1]];
const BODY: u64 = 0x52F9_0AC4_5412_50AB;
const WINGS: [u64; 2] = [0x80B9_4904_0621_CFAB, 0xEDC8_DAE3_09F3_AEC6];

/// How high the middle of a penguin is above the ground while he stands.
pub const MIDDLE: f32 = 0.300;
/// Where the pieces turn, seen from his middle: the right ones, the left ones are mirrored.
const NECK: Vec3 = Vec3::new(0.0, 0.020, 0.135);
const SHOULDER: Vec3 = Vec3::new(0.098, 0.027, 0.125);
const HIP: Vec3 = Vec3::new(0.066, -0.010, -0.215);
/// The tip of the hat, seen from the neck, and its weight, seen from there.
const TIP: Vec3 = Vec3::new(-0.020, -0.072, 0.263);
const BALL: [f32; 3] = [-0.045, -0.095, -0.090];
/// The end of the beak, seen from the neck.
const BEAK: Vec3 = Vec3::new(0.0, 0.200, 0.090);

/// How far his legs stretch when he goes up on them.
const STRETCH: f32 = 0.045;
/// How quickly his head, his wings and his legs follow what he does.
const FOLLOWS: f32 = 14.0;
/// How often the tip of the hat swings in a second, how soon that ends, and how far it goes.
const SWINGS: f32 = 2.0;
const CALMS: f32 = 0.24;
const FARTHEST: f32 = 0.75;

/// What his feet do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Feet {
    /// They stay on the ground, his middle is so far above where it is when he stands.
    Stand(f32),
    /// They hang, turned so far up.
    Hang(f32),
}

/// What he does with his head, wings and feet, whatever his body does.
#[derive(Clone, Copy, Debug)]
pub struct Limbs {
    /// Where he looks, seen from his body: to the left, and up.
    pub look: f32,
    pub nod: f32,
    /// How far each wing is open, and whether they beat.
    pub wings: [f32; 2],
    pub beats: bool,
    pub feet: Feet,
    /// How many steps he has made, how long they are to each side, and how high.
    pub steps: f32,
    pub stride: f32,
    pub lift: f32,
}

impl Default for Limbs {
    fn default() -> Self {
        Self {
            look: 0.0,
            nod: 0.0,
            wings: [0.05; 2],
            beats: false,
            feet: Feet::Stand(0.0),
            steps: 0.0,
            stride: 0.0,
            lift: 0.0,
        }
    }
}

impl Limbs {
    /// In the air, on his wings or not.
    pub fn flies(beats: bool) -> Self {
        Self {
            wings: [if beats { 0.8 } else { 0.55 }; 2],
            beats,
            feet: Feet::Hang(if beats { -0.75 } else { -0.3 }),
            ..Self::default()
        }
    }
}

/// How a piece is fastened to his body: where, and pitch, roll and heading.
type Joint = (Vec3, Vec3);

/// How his pieces are right now.
#[derive(Clone, Debug, Default)]
struct Motion {
    look: f32,
    nod: f32,
    wings: [f32; 2],
    beats: f32,
    beat: f32,
    /// How much his feet hang, and how far they are turned up then.
    hangs: f32,
    toes: f32,
    swing: Swing,
    begun: bool,
}

/// The tip of his hat: a weight on a spring, which stays behind what carries it.
#[derive(Clone, Debug, Default)]
struct Swing {
    was: Option<[f32; 3]>,
    speed: [f32; 3],
    /// How far it is turned about each axis, and how fast it turns.
    turned: [f32; 3],
    turns: [f32; 3],
}

impl Swing {
    fn go_on(&mut self, at: [f32; 3], heading: f32, dt: f32) {
        let was = self.was.replace(at).unwrap_or(at);
        let went: [f32; 3] = std::array::from_fn(|i| at[i] - was[i]);
        if dt <= 0.0 || went.iter().any(|went| went.abs() > 60.0 * dt + 0.3) {
            self.speed = [0.0; 3];
            return;
        }
        // the place of what carries him is a little unsteady: only what lasts moves the hat
        let soft = 1.0 - (-14.0 * dt).exp();
        let mut push = [0.0; 3];
        for i in 0..3 {
            let by = (went[i] / dt - self.speed[i]) * soft;
            self.speed[i] += by;
            push[i] = (-by / dt).clamp(-28.0, 28.0);
        }
        let (sin, cos) = heading.sin_cos();
        let push = [
            push[0] * cos + push[1] * sin,
            push[1] * cos - push[0] * sin,
            push[2],
        ];
        let heavy: f32 = BALL.iter().map(|by| by * by).sum();
        let pull = [
            BALL[1] * push[2] - BALL[2] * push[1],
            BALL[2] * push[0] - BALL[0] * push[2],
            BALL[0] * push[1] - BALL[1] * push[0],
        ];
        let quick = TAU * SWINGS;
        // in steps that a spring can take, however slowly the title draws
        let parts = (dt / 0.01).ceil().max(1.0);
        let dt = dt / parts;
        for _ in 0..parts as usize {
            for (i, pull) in pull.iter().enumerate() {
                let back = quick * quick * self.turned[i] + 2.0 * CALMS * quick * self.turns[i];
                self.turns[i] += (pull / heavy * 0.35 - back) * dt;
                self.turned[i] += self.turns[i] * dt;
                if self.turned[i].abs() > FARTHEST {
                    self.turned[i] = self.turned[i].clamp(-FARTHEST, FARTHEST);
                    self.turns[i] = 0.0;
                }
            }
        }
    }
}

/// A place on him, turned as he is: about his front, then up and down, then round.
fn turned(at: Vec3, pitch: f32, roll: f32, heading: f32) -> Vec3 {
    let (sin, cos) = roll.sin_cos();
    let (x, z) = (at.x * cos + at.z * sin, at.z * cos - at.x * sin);
    let (sin, cos) = pitch.sin_cos();
    let (y, z) = (at.y * cos - z * sin, at.y * sin + z * cos);
    let (sin, cos) = heading.sin_cos();
    Vec3::new(x * cos - y * sin, x * sin + y * cos, z)
}

/// Where a place beside him is on him: `turned` the other way, without a heading.
fn seen_from(at: Vec3, pitch: f32, roll: f32) -> Vec3 {
    let (sin, cos) = pitch.sin_cos();
    let (y, z) = (at.y * cos + at.z * sin, at.z * cos - at.y * sin);
    let (sin, cos) = roll.sin_cos();
    Vec3::new(at.x * cos - z * sin, y, at.x * sin + z * cos)
}

impl Motion {
    fn go_on(&mut self, pose: Pose, limbs: &Limbs, dt: f32) {
        let soft = if self.begun {
            1.0 - (-FOLLOWS * dt).exp()
        } else {
            1.0
        };
        self.begun = true;
        let to = |now: &mut f32, wanted: f32| *now += (wanted - *now) * soft;
        to(&mut self.look, limbs.look);
        to(&mut self.nod, limbs.nod);
        to(&mut self.wings[0], limbs.wings[0]);
        to(&mut self.wings[1], limbs.wings[1]);
        to(&mut self.beats, f32::from(limbs.beats));
        match limbs.feet {
            Feet::Stand(_) => to(&mut self.hangs, 0.0),
            Feet::Hang(toes) => {
                to(&mut self.hangs, 1.0);
                to(&mut self.toes, toes);
            }
        }
        self.beat = (self.beat + dt * TAU / FLAPS as f32) % TAU;
        let tip = turned(plus(NECK, TIP), pose.pitch, pose.roll, pose.heading);
        let tip = plus(pose.at, tip);
        self.swing.go_on([tip.x, tip.y, tip.z], pose.heading, dt);
    }

    fn head(&self, pose: Pose) -> Joint {
        // his head stays level while his body rocks, but not in a somersault
        let pitch = around(pose.pitch);
        let part = (1.6 - pitch.abs() * 2.0).clamp(0.0, 1.0);
        (
            NECK,
            Vec3::new(
                (self.nod - pitch * 0.6 * part).clamp(-0.9, 0.6),
                -pose.roll.clamp(-0.4, 0.4) * 0.6 * part,
                self.look.clamp(-1.25, 1.25),
            ),
        )
    }

    fn tip(&self, head: Joint) -> Joint {
        let at = plus(head.0, turned(TIP, head.1.x, head.1.y, head.1.z));
        let [x, y, z] = self.swing.turned;
        (at, Vec3::new(head.1.x + x, head.1.y + y, head.1.z + z))
    }

    fn wing(&self, side: usize, late: f32) -> Joint {
        let way = [-1.0, 1.0][side];
        let beat = self.beat + late;
        let open = self.wings[side] + beat.sin() * 0.6 * self.beats;
        (
            Vec3::new(SHOULDER.x * way, SHOULDER.y, SHOULDER.z),
            Vec3::new(beat.cos() * 0.18 * self.beats, -way * open, 0.0),
        )
    }

    fn foot(&self, side: usize, pose: Pose, limbs: &Limbs) -> Joint {
        let way = [-1.0, 1.0][side];
        let beat = limbs.steps * PI;
        let (ahead, up) = (
            beat.cos() * way * limbs.stride,
            (-beat.sin() * way).max(0.0) * limbs.lift,
        );
        let raised = match limbs.feet {
            Feet::Stand(raised) => raised.min(STRETCH),
            Feet::Hang(_) => 0.0,
        };
        let hip = Vec3::new(HIP.x * way, HIP.y, HIP.z);
        let stands = Vec3::new(hip.x, hip.y + ahead, hip.z + up - raised);
        // on the ground they do not lean with him
        let (pitch, roll) = (pose.pitch.clamp(-0.5, 0.5), pose.roll.clamp(-0.5, 0.5));
        let stands = seen_from(stands, pitch, roll);
        let mix = |a: f32, b: f32| a + (b - a) * self.hangs;
        (
            Vec3::new(
                mix(stands.x, hip.x),
                mix(stands.y, hip.y),
                mix(stands.z, hip.z),
            ),
            Vec3::new(mix(-pitch - up * 5.0, self.toes), mix(-roll, 0.0), 0.0),
        )
    }
}

fn plus(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

pub struct Figure {
    /// His body, which carries the others.
    root: Animal,
    head: Option<[Animal; 2]>,
    wings: [Animal; 2],
    feet: Option<[Animal; 2]>,
    motion: Motion,
    /// How much later than others his wings beat.
    pub late: f32,
}

impl Figure {
    /// Puts one together from what the title has made, `whole` for lobo claus himself. None while something is missing.
    pub fn build(made: &mut Vec<(u64, Animal)>, whole: bool) -> Option<Self> {
        let models: &[u64] = if whole { &LOBO } else { &PENGUIN };
        let all = models
            .iter()
            .map(|model| made.iter().position(|(made, _)| made == model))
            .collect::<Option<Vec<_>>>()?;
        let pieces: Vec<Animal> = all.iter().map(|&i| made[i].1).collect();
        let mut i = 0;
        made.retain(|_| {
            i += 1;
            !all.contains(&(i - 1))
        });
        for piece in &pieces {
            piece.freeze(true);
            piece.touch_nothing();
        }
        let (root, head, wings, feet) = match pieces[..] {
            [root, head, tip, left, right, one, other] => {
                (root, Some([head, tip]), [left, right], Some([one, other]))
            }
            [root, left, right] => (root, None, [left, right], None),
            _ => return None,
        };
        Some(Self {
            root,
            head,
            wings,
            feet,
            motion: Motion::default(),
            late: 0.0,
        })
    }

    fn pieces(&self) -> impl Iterator<Item = Animal> {
        self.head
            .into_iter()
            .chain([self.wings])
            .chain(self.feet)
            .flatten()
            .chain([self.root])
    }

    /// What the title knows as his body.
    pub fn root(&self) -> Animal {
        self.root
    }

    pub fn exists(&self) -> bool {
        self.pieces().all(|piece| piece.exists())
    }

    pub fn remove(self) {
        for piece in self.pieces() {
            if piece.exists() {
                piece.remove_thing();
            }
        }
    }

    /// Stands him somewhere in the world.
    pub fn pose(&mut self, pose: Pose, limbs: &Limbs, dt: f32) {
        self.root.pose(pose.at, pose.pitch, pose.roll, pose.heading);
        self.join(pose, limbs, dt);
    }

    /// Fastens him to what carries him: `spot` seen from there, `world` the same in the world.
    pub fn ride(&mut self, on: On, spot: Pose, world: Pose, limbs: &Limbs, dt: f32) {
        self.root
            .ride(on, spot.at, spot.pitch, spot.roll, spot.heading);
        self.join(world, limbs, dt);
    }

    fn join(&mut self, pose: Pose, limbs: &Limbs, dt: f32) {
        self.motion.go_on(pose, limbs, dt);
        let (root, motion) = (self.root.cells(), &self.motion);
        let fasten = |piece: Animal, (at, turned): Joint| {
            piece.ride(On::Thing(root), at, turned.x, turned.y, turned.z)
        };
        if let Some([head, tip]) = self.head {
            let joint = motion.head(pose);
            fasten(head, joint);
            fasten(tip, motion.tip(joint));
        }
        for (side, wing) in self.wings.into_iter().enumerate() {
            fasten(wing, motion.wing(side, self.late));
        }
        for (side, foot) in self.feet.into_iter().flatten().enumerate() {
            fasten(foot, motion.foot(side, pose, limbs));
        }
    }

    /// Puts a thing across his beak.
    pub fn in_beak(&self, thing: Animal) {
        if let Some([head, _]) = self.head {
            thing.ride(On::Thing(head.cells()), BEAK, 0.0, 0.0, 0.0);
        }
    }
}

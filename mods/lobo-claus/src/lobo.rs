//! lobo claus himself: he hangs about near the player, waddles after them, flies when he is left behind, dances when patted, and is shot
//! like a basketball.

use std::f32::consts::{PI, TAU};

use pengvin_mod::Host;

use crate::title::{Character, Game, Player, Vec3};

use crate::animal::{
    self, Animal, How, On, ahead_of, beside, bone, flat, play_clip, roll, stop_clip, toward,
};
use crate::body::{Body, Pose, around};
use crate::buttons::{self, Wish};
use crate::figure::{Feet, Figure, Limbs, MIDDLE};
use crate::flight::{Glide, Goal};
use crate::prompts;
use crate::ride::{self, Ride, Spot, Sway};
use crate::sound::{Sound, Voice};
use crate::waddle::{Goes, Waddle};

/// Close enough to pick up, and to pat.
const REACH: f32 = 3.5;
/// How far from the middle of the picture he may be, as a cosine, until something can be done with him, and until it no
/// longer can. And beside a vehicle, in meters beside where the player looks.
const VIEW: (f32, f32) = (0.6, 0.45);
const LOOK: (f32, f32) = (0.8, 1.1);
/// From how far he sees that a player who stands still looks at him, and how far beside him that may be: then he stays.
const NOTICES: f32 = 4.5;
const NOTICED: f32 = 1.3;
/// He comes to the player in hops of at most this length, which take this long each and are this high.
const HOP_LONG: f32 = 1.2;
const HOP_TIME: f32 = 0.32;
const HOP_HIGH: f32 = 0.15;
/// How long the hand stays, and how long he dances.
const PATTED: f32 = 4.0;
const DANCE: f32 = 6.0;
/// How far ahead of the player he stands for it, and to be picked up: there the hands meet him.
const UNDER_HAND: f32 = 0.57;
const AT_FEET: f32 = 0.58;
/// When the hand with the cookie is at his beak, how long he chews on a bite, how many he needs, and when both are done.
pub const REACHES: f32 = 1.1;
const BITE: f32 = 0.75;
const NODS: u32 = 4;
const EATS: f32 = 5.4;
/// How a cookie lies in the player's hand: along the fingers, under the thumb. The bone for things to hold will not do, some
/// clips move it away from the hand.
pub const HAND: &str = "SKEL_R_Hand";
pub const IN_HAND: (Vec3, Vec3) = (Vec3::new(0.15, 0.02, -0.045), Vec3::new(0.0, 0.0, 0.0));
/// Farther than this he flies after the player, and sooner after somebody who drives off.
const LEFT_BEHIND: f32 = 13.0;
const DRIVES_OFF: (f32, f32) = (6.0, 3.2);
/// From this far on he waddles after somebody who stands, and after somebody who walks away.
const WADDLES: (f32, f32) = (6.5, 3.2);
const WALKS: f32 = 0.6;
/// From this far on he gets off a parked vehicle: farther than from its back to its doors.
const GETS_OFF: f32 = 7.0;
/// Out of sight from here on.
const LOST: f32 = 45.0;
/// When the hands have him, when they go up to the chest, and when they let him go, in seconds of the clips.
const GRAB: f32 = 0.18;
const TO_CHEST: f32 = 0.55;
const RELEASE: f32 = 0.82;
/// How far his middle is ahead of the player's wrists.
const PALM: f32 = 0.08;
/// How far below his middle the hands have him.
const BODY_UP: f32 = 0.035;
const GRAVITY: f32 = 9.8;
/// How long the hop into a vehicle takes at least, how fast he flies there from farther off, and from how far he does.
const HOP: f32 = 0.55;
const BOARDS: f32 = 6.5;
const ABOARD: f32 = 25.0;
/// From here on he needs his wings for it.
const WINGS: f32 = 3.0;
/// How long a dance in the vehicle takes, with the rest after it.
const ROUND: f32 = DANCE + 1.2;
/// How fast he leaves the hands after a tap and with a full bar, and how long that takes to fill.
const WEAKEST: f32 = 3.0;
const STRONGEST: f32 = 8.5;
const WIND_UP: f32 = 1.2;

/// How quickly he goes over to something else: quicker for what is quick itself.
const SOFT: f32 = 9.0;
const BRISK: f32 = 15.0;

const PICK_UP: (&str, &str) = (
    "gameplay@interaction_prop@pickup@med_bball@default@stand@2h@hold_rh@ground",
    "base",
);
const HOLD: (&str, &str) = ("gameplay@sports@basketball@proto@aim", "aim_med_0");
const SHOOT: (&str, &str) = (
    "gameplay@sports@basketball@proto@loco@shots@from_idle@jump_shot@ball_up",
    "shot_fwd_0",
);
pub const PAT: &str = "pat_01";
pub const EAT: (&str, &str) = (
    "ambient@iteminteraction@eat@multibite@donut@righthand@male",
    "bite_a",
);
/// Between two strolls he stands about, at least so long and at most so much longer.
const RESTS: (f64, f64) = (3.5, 8.0);
/// How far from the player he strolls, and how long he tries to get to a place.
const ROAMS: (f32, f32) = (1.5, 3.8);
const TRIES: f64 = 9.0;
/// Nearer than this he makes room for the player.
const TOO_NEAR: f32 = 0.42;

/// Why he is in the air.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flight {
    /// Shot or tumbling: he falls, opens his wings and glides back.
    Thrown,
    /// After the player, who went away.
    Follows,
    /// Only let go: he flutters down where he is.
    Dropped,
}

/// What the player turns to him for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask {
    Pat,
    Lift,
    Share,
}

enum Mood {
    /// Near the player, a few steps here and there.
    Around {
        waddle: Waddle,
        /// Where he strolls to, since when, and when he does so next.
        stroll: Option<(Vec3, f64)>,
        next: f64,
        /// Where he turns to.
        looks: Option<f32>,
    },
    /// On foot after the player.
    Waddles { waddle: Waddle },
    /// The player drove off, or is where he cannot get: he waits to be on foot with them again.
    Away { next: f64 },
    /// The player turns to him, to pat him or to pick him up, and he hops there from where he was.
    Asked { since: f64, what: Ask, from: Pose },
    /// He holds still under the hand, then dances.
    Patted {
        since: f64,
        stands: Pose,
        hand: Option<f64>,
    },
    /// They share a cookie: one goes from hand to beak, and both eat.
    Shares {
        since: f64,
        stands: Pose,
        /// From when both cookies are there.
        starts: Option<f64>,
        /// How far it is: the reach, the beak has it, the player eats too, all gone.
        step: u8,
        bites: u32,
    },
    /// The player bends down for him.
    Lifted { since: f64, stands: Pose },
    /// In both hands.
    Held {
        since: f64,
        /// The shot that is about to come: since when, and how strong.
        shot: Option<(f64, f32)>,
        /// How far the throw is wound up, from 0 to 1.
        wound: Option<f32>,
        /// Whether the player stands behind a vehicle he fits on, and when that was last looked at.
        rear: bool,
        looked: f64,
    },
    /// The jump shot, until the hands let go.
    Aimed { since: f64, power: f32 },
    /// In the back of a vehicle: he hops in, and dances while it drives.
    Riding {
        ride: Ride,
        since: f64,
        /// Where he jumped from, as seen from the vehicle.
        from: Pose,
        /// How long he is on his way into it.
        hop: f32,
        landed: bool,
        sway: Sway,
        /// How long he has danced, whether he flies there, and how long the wheels have been off the ground.
        danced: f32,
        flies: bool,
        air: f32,
    },
    Flying {
        at: Vec3,
        speed: Vec3,
        heading: f32,
        spin: f32,
        why: Flight,
        flaps: bool,
        /// From when his wings are open.
        glide: Option<Glide>,
    },
}

pub struct Lobo {
    host: Host,
    pub body: Body,
    mood: Mood,
    /// He has just come into the world, and nobody has seen him yet.
    new: bool,
    /// When it was last looked whether the player stands beside a vehicle, and whether they do.
    parked: (f64, bool),
    /// He is near, and on the screen.
    in_reach: bool,
    /// Until when he has turned to the player who looks at him.
    greeted: f64,
    /// When he last looked for a place on the vehicle the player is in.
    looked: f64,
    /// Where the player was, and how they move.
    was: Option<Vec3>,
    moves: Vec3,
    pub voice: Voice,
    /// Grows with each use, for places and times that look like chance.
    dice: u32,
    /// Things he needs made, and the cookies that are there.
    pub orders: Vec<u64>,
    cookies: Vec<Animal>,
    /// Clips whose files were still loading.
    wanted: Option<([u64; 2], (&'static str, &'static str), How)>,
}

impl Lobo {
    pub fn new(host: Host, figure: Figure, voice: Voice) -> Self {
        Self {
            host,
            body: Body::new(figure),
            mood: Mood::Away { next: 0.0 },
            new: true,
            parked: (0.0, false),
            in_reach: false,
            greeted: 0.0,
            looked: 0.0,
            was: None,
            moves: Vec3::default(),
            voice,
            dice: 5,
            orders: Vec::new(),
            cookies: Vec::new(),
            wanted: None,
        }
    }

    /// He was in the team before the sleigh, and just got out of the harness: a somersault, then he glides to the player.
    pub fn breaks_free(
        host: Host,
        figure: Figure,
        voice: Voice,
        stands: Pose,
        here: Vec3,
        time: f64,
        dt: f32,
    ) -> Self {
        let mut lobo = Self::new(host, figure, voice);
        lobo.new = false;
        lobo.greeted = time;
        lobo.was = Some(here);
        lobo.body.put(stands);
        lobo.voice.say(Sound::Whee, stands.at);
        let speed = ahead_of(stands.heading, 1.6, 5.4);
        lobo.fly(stands.at, speed, stands.heading, Flight::Thrown, BRISK, dt);
        lobo
    }

    pub fn leave(mut self, me: &Player) {
        self.voice.hush();
        self.drop_cookies();
        if self.is_in_hands() {
            stop_clip(self.host, me.cells(), HOLD.0, HOLD.1);
        } else if matches!(self.mood, Mood::Shares { .. }) {
            stop_clip(self.host, me.cells(), EAT.0, EAT.1);
        }
        self.body.figure.remove();
    }

    /// A thing is made.
    pub fn gets(&mut self, thing: Animal) {
        self.cookies.push(thing);
        if !matches!(self.mood, Mood::Asked { .. } | Mood::Shares { .. }) {
            self.drop_cookies();
        }
    }

    pub fn drop_cookies(&mut self) {
        for cookie in self.cookies.drain(..) {
            cookie.remove_thing();
        }
    }

    fn is_in_hands(&self) -> bool {
        matches!(
            self.mood,
            Mood::Lifted { .. } | Mood::Held { .. } | Mood::Aimed { .. }
        )
    }

    /// He only stands about somewhere, and nobody looks.
    pub fn is_unseen(&self) -> bool {
        matches!(
            self.mood,
            Mood::Around { .. } | Mood::Waddles { .. } | Mood::Away { .. }
        ) && self
            .body
            .figure
            .root()
            .position()
            .is_none_or(|at| !animal::is_on_screen(self.host, at))
    }

    fn play(&mut self, who: [u64; 2], clip: (&'static str, &'static str), how: How) {
        if !play_clip(self.host, who, clip.0, clip.1, how) {
            self.wanted = Some((who, clip, how));
        }
    }

    /// What the player can do with him now.
    pub fn can(&self) -> u8 {
        match self.mood {
            Mood::Around { .. } | Mood::Waddles { .. } | Mood::Patted { .. } => {
                u8::from(self.in_reach) * (buttons::REACH | buttons::HEAD)
            }
            Mood::Riding { .. } => u8::from(self.in_reach) * buttons::REACH,
            Mood::Asked {
                what: Ask::Lift, ..
            }
            | Mood::Lifted { .. }
            | Mood::Held { .. }
            | Mood::Aimed { .. } => buttons::HELD,
            _ => 0,
        }
    }

    /// What the screen says about that.
    pub fn prompts(&self) -> u8 {
        if let Mood::Held {
            shot: None, rear, ..
        } = self.mood
        {
            let down = if rear {
                prompts::STOW
            } else {
                prompts::PUT_DOWN
            };
            return prompts::THROW | down;
        }
        let can = self.can();
        if can & buttons::HELD != 0 {
            return 0;
        }
        (u8::from(can & buttons::HEAD != 0) * (prompts::PET | prompts::SHARE))
            | (u8::from(can & buttons::REACH != 0) * prompts::PICK_UP)
    }

    /// How far the throw is wound up, for the bar on the screen.
    pub fn power(&self) -> Option<f32> {
        match self.mood {
            Mood::Held { wound, .. } => wound,
            _ => None,
        }
    }

    /// The player bends down for him: they would walk away from their own hands.
    pub fn needs_the_player_still(&self) -> bool {
        matches!(
            self.mood,
            Mood::Asked { .. } | Mood::Lifted { .. } | Mood::Shares { .. }
        )
    }

    /// One moment of his life.
    #[expect(clippy::too_many_lines, reason = "one arm for each thing he does")]
    pub fn live(&mut self, me: &Player, here: Vec3, wish: Wish, time: f64, dt: f32) {
        if let Some((who, clip, how)) = self.wanted.take() {
            self.play(who, clip, how);
        }
        let animal = self.body.figure.root();
        let Some(his) = animal.position() else {
            return;
        };
        self.see(here, dt);
        self.body.is_at(his);
        self.body.limbs = Limbs::default();
        self.voice.follow(his, dt);
        if self.new {
            self.new = false;
            self.arrive(me, here, time, dt);
            return;
        }
        let (on_foot, far) = (me.is_on_foot(), flat(his, here));
        let near = on_foot
            && far < REACH + if self.in_reach { 0.4 } else { 0.0 }
            && (his.z - here.z).abs() < 1.6;
        let walks = matches!(self.mood, Mood::Waddles { .. });
        let free = walks || matches!(self.mood, Mood::Around { .. });
        let rides = matches!(self.mood, Mood::Riding { landed: true, .. });
        let dances = matches!(self.mood, Mood::Patted { hand: Some(hand), .. } if time - hand > f64::from(PATTED));
        if time - self.parked.0 > 0.25 {
            self.parked = (time, ride::is_beside_one(self.host, here));
        }
        // whatever can be done with him can be done at the same moments, and a little longer than it takes to begin
        let was = self.in_reach;
        // on the way beside the player he leaves them their buttons: A is not a pat while they walk
        let on_the_way = walks && self.moves.x.hypot(self.moves.y) > WALKS;
        self.in_reach = ((free && !on_the_way || dances) && near
            || rides && on_foot && far < REACH)
            // with a weapon out the same buttons reload it
            && !animal::is_armed(self.host, me.cells())
            && (if self.parked.1 && !rides {
                    // the button that pats him opens the door too: here he has to be meant
                    animal::looks_at(self.host, his, if was { LOOK.1 } else { LOOK.0 })
                } else {
                    let side = if was { VIEW.1 } else { VIEW.0 };
                    animal::camera_place(self.host)
                        .zip(animal::camera(self.host))
                        .is_some_and(|(from, (_, heading))| {
                            (toward(from, his) - heading).cos() > side
                        })
                });
        let follows = matches!(
            self.mood,
            Mood::Flying {
                why: Flight::Follows,
                ..
            }
        );
        if (free || follows) && far < ABOARD && time - self.looked > 0.3 {
            // the player gets into something: he comes along in the back of it
            self.looked = time;
            if let Some(ride) = ride::players(self.host, me)
                .and_then(|vehicle| Ride::on(self.host, vehicle, animal))
                .filter(|ride| ride.is_good() && ride.is_open_from(his, animal))
            {
                self.board(ride, time);
                return;
            }
        }
        if (wish.lift || wish.pat || wish.share) && self.in_reach && !rides {
            self.body.turn_to(BRISK, Vec3::default());
            let what = if wish.lift {
                Ask::Lift
            } else if wish.share {
                Ask::Share
            } else {
                Ask::Pat
            };
            match what {
                Ask::Lift => self.voice.say(Sound::Huh, his),
                Ask::Share => {
                    self.voice.say(Sound::Hey, his);
                    self.drop_cookies();
                    self.orders = vec![crate::COOKIE; 2];
                }
                Ask::Pat => {}
            }
            self.mood = Mood::Asked {
                since: time,
                what,
                from: self.body.shown(),
            };
        }
        match &mut self.mood {
            Mood::Around {
                waddle,
                stroll,
                next,
                looks,
            } => {
                let host = self.host;
                let heading = waddle.pose().heading;
                let runs = self.moves.x.hypot(self.moves.y);
                let swims = me.is_swimming();
                let wet = animal::water(host, his).is_some_and(|high| high > his.z);
                let ground = Game(host).ground_below(Vec3::new(his.x, his.y, his.z + 0.2));
                if far > LEFT_BEHIND
                    || !on_foot && far > DRIVES_OFF.0 && runs > DRIVES_OFF.1
                    || (his.z - here.z).abs() > 4.0
                    || swims && far > 4.0
                    || !swims && wet
                {
                    self.voice.say(Sound::Hey, his);
                    // up from the steps he was making, toward the player
                    let speed = ahead_of(heading, 0.8, 3.0);
                    self.fly(his, speed, heading, Flight::Follows, BRISK, dt);
                    return;
                }
                if ground.is_some_and(|ground| his.z > ground + MIDDLE + 0.6) {
                    // what he stood on is gone
                    self.fly(his, Vec3::default(), heading, Flight::Dropped, SOFT, dt);
                    return;
                }
                let leaves = runs > WALKS
                    && (here.x - his.x) * self.moves.x + (here.y - his.y) * self.moves.y > 0.0;
                if on_foot && !swims && far > if leaves { WADDLES.1 } else { WADDLES.0 } {
                    self.waddle(Pose::stands(his, heading), 0.0);
                    return;
                }
                let noticed =
                    on_foot && far < NOTICES && runs < 0.7 && animal::looks_at(host, his, NOTICED);
                if noticed && time > self.greeted {
                    // he stays and looks back
                    self.greeted = time + 1.5;
                    let way = toward(his, here);
                    if around(way - heading).abs() > 0.5 {
                        *looks = Some(way);
                    }
                    *stroll = None;
                    *next = next.max(time + 3.0);
                }
                let crowded = on_foot && far < TOO_NEAR && stroll.is_none();
                if crowded || time > *next && stroll.is_none() {
                    let (way, more) = roll(&mut self.dice);
                    let (_, part) = roll(&mut self.dice);
                    *next = time + RESTS.0 + f64::from(more) * RESTS.1;
                    let to = if crowded {
                        ahead_of(toward(here, his), 1.3, 0.0)
                    } else {
                        ahead_of(way, ROAMS.0 + (ROAMS.1 - ROAMS.0) * part, 0.0)
                    };
                    let to = Vec3::new(here.x + to.x, here.y + to.y, his.z);
                    let level = Game(host)
                        .ground_below(Vec3::new(to.x, to.y, his.z + 0.4))
                        .is_some_and(|ground| (ground + MIDDLE - his.z).abs() < 0.5);
                    let up = |at: Vec3| Vec3::new(at.x, at.y, at.z + 0.1);
                    if level && !animal::wall_between(host, up(his), up(to), animal) {
                        *waddle = Waddle::stroll(his, heading);
                        *stroll = Some((to, time));
                    }
                }
                if let Some((to, since)) = *stroll {
                    let goal = Goal {
                        at: to,
                        speed: Vec3::default(),
                        water: false,
                    };
                    let goes = waddle.go_on(
                        goal,
                        dt,
                        |at| Game(host).ground_below(at),
                        walks_free(host, animal),
                    );
                    if goes != Goes::On || time - since > TRIES {
                        *stroll = None;
                        // sometimes he looks what the player does
                        let (_, part) = roll(&mut self.dice);
                        *looks = (part < 0.6).then(|| toward(his, here));
                    }
                } else {
                    waddle.stand(
                        *looks,
                        ground.filter(|ground| (ground + MIDDLE - his.z).abs() < 0.6),
                        dt,
                    );
                }
                let (pose, mut limbs) = (waddle.pose(), waddle.limbs());
                if on_foot
                    && far < NOTICES
                    && (noticed
                        || self.greeted > time
                        || stroll.is_none() && time as f32 % 11.0 > 5.0)
                {
                    (limbs.look, limbs.nod) = at_face(his, pose.heading, here);
                } else {
                    // he looks about: this way for a while, then that way
                    let t = time as f32;
                    let glance = (t * 0.9).sin() + (t * 0.37).sin();
                    limbs.look = smooth((glance.abs() - 0.35) / 0.3).copysign(glance) * 0.8;
                    limbs.nod = (t * 0.53).sin() * 0.12;
                }
                self.body.limbs = limbs;
                self.body.show(pose, dt);
                self.voice.chat(his, time);
            }
            Mood::Waddles { waddle } => {
                let host = self.host;
                let goal = Goal {
                    at: here,
                    speed: self.moves,
                    water: me.is_swimming(),
                };
                let goes = waddle.go_on(
                    goal,
                    dt,
                    |at| Game(host).ground_below(at),
                    walks_free(host, animal),
                );
                let (pose, speed) = (waddle.pose(), waddle.speed());
                let left = far > LEFT_BEHIND
                    || !on_foot && far > DRIVES_OFF.0
                    || (his.z - here.z).abs() > 4.0
                    || goal.water && far > 4.0
                    || !goal.water && animal::water(host, his).is_some_and(|high| high > his.z);
                if left || goes == Goes::Stuck {
                    self.voice.say(Sound::Hey, his);
                    let speed = Vec3::new(speed.x, speed.y, 3.0);
                    self.fly(his, speed, pose.heading, Flight::Follows, BRISK, dt);
                    return;
                }
                self.body.limbs = waddle.limbs();
                if far < NOTICES {
                    // up at them now and then
                    let part = smooth(((time as f32 * 0.8).sin() - 0.2) / 0.3);
                    let (look, nod) = at_face(his, pose.heading, here);
                    (self.body.limbs.look, self.body.limbs.nod) = (look * part, nod * part);
                }
                self.body.show(pose, dt);
                if goes == Goes::There {
                    self.stay(pose, time + 1.5, Some(toward(his, here)));
                    return;
                }
                self.voice.chat(his, time);
            }
            Mood::Away { next } => {
                if time > *next {
                    *next = time + 1.0;
                    if on_foot {
                        self.arrive(me, here, time, dt);
                    }
                }
            }
            Mood::Asked { since, what, from } => {
                let (t, what, from) = ((time - *since) as f32, *what, *from);
                let lift = what == Ask::Lift;
                let way = toward(here, from.at);
                let ahead = ahead_of(way, if lift { AT_FEET } else { UNDER_HAND }, 0.0);
                let (x, y) = (here.x + ahead.x, here.y + ahead.y);
                let ground = Game(self.host)
                    .ground_below(Vec3::new(x, y, here.z + 0.5))
                    .filter(|ground| (ground - here.z).abs() < 1.8);
                let (Some(ground), true) = (ground, on_foot && far < REACH + 1.0) else {
                    let shown = self.body.shown();
                    self.fly(
                        shown.at,
                        Vec3::default(),
                        shown.heading,
                        Flight::Dropped,
                        BRISK,
                        dt,
                    );
                    return;
                };
                // for the hand on his head he looks at the player; to be picked up he turns his back
                let stands = Pose::stands(
                    Vec3::new(x, y, ground + MIDDLE),
                    if lift { way } else { way + PI },
                );
                let turned = turn(me, way, 9.0, dt);
                let there = hops(&mut self.body, from, stands, t, dt);
                if !there || (!turned && t < 1.0) {
                    return;
                }
                if lift {
                    self.play(me.cells(), PICK_UP, How::Once);
                    self.mood = Mood::Lifted {
                        since: time,
                        stands,
                    };
                } else if what == Ask::Share {
                    self.mood = Mood::Shares {
                        since: time,
                        stands,
                        starts: None,
                        step: 0,
                        bites: 0,
                    };
                } else {
                    self.mood = Mood::Patted {
                        since: time,
                        stands,
                        hand: None,
                    };
                }
            }
            Mood::Patted {
                since,
                stands,
                hand,
            } => {
                let stands = *stands;
                if hand.is_none() && play_clip(self.host, me.cells(), pats(me), PAT, How::Once) {
                    *hand = Some(time);
                    self.voice.say(Sound::Coo, his);
                }
                let patting = hand.map_or(0.0, |hand| (time - hand) as f32);
                if patting > PATTED + DANCE || time - *since > 20.0 || far > REACH + 2.0 {
                    self.stay(stands, time, None);
                    return;
                }
                if patting > PATTED && patting - dt <= PATTED {
                    self.voice.say(Sound::Song, his);
                }
                let t = patting - PATTED;
                let (hop, lean, turned) = if t > 0.0 {
                    dance(t, DANCE)
                } else {
                    // under the hand he leans into it a little
                    let ease = (patting / 0.6)
                        .min((PATTED - patting) / 0.6)
                        .clamp(0.0, 1.0);
                    (0.0, (patting * TAU * 0.45).sin() * 0.07 * ease, 0.0)
                };
                let spins = (SPIN.0 - 0.3..SPIN.1 - 0.1).contains(&(t / DANCE));
                // he throws his wings about, and looks up under the hand
                self.body.limbs = Limbs {
                    nod: if t > 0.0 { hop } else { 0.18 },
                    look: -lean,
                    wings: if t > 0.0 {
                        [0.35 + lean * 2.2, 0.35 - lean * 2.2]
                    } else {
                        [0.12; 2]
                    },
                    beats: spins,
                    feet: Feet::Stand(hop),
                    ..Limbs::default()
                };
                self.body.show(
                    Pose {
                        at: Vec3::new(stands.at.x, stands.at.y, stands.at.z + hop),
                        pitch: 0.0,
                        roll: lean,
                        heading: stands.heading + turned,
                    },
                    dt,
                );
            }
            Mood::Shares {
                since,
                stands,
                starts,
                step,
                bites,
            } => {
                let stands = *stands;
                let t = starts.map_or(-1.0, |starts| (time - starts) as f32);
                // the cookies are there soon, and the hand's clip too
                if starts.is_none()
                    && let [mine, _] = self.cookies[..]
                    && play_clip(self.host, me.cells(), pats(me), PAT, How::Once)
                {
                    *starts = Some(time);
                    mine.put_in_hand(me.cells(), HAND, IN_HAND.0, IN_HAND.1);
                }
                let over = t > EATS + 1.4 || starts.is_none() && time - *since > 3.0;
                if over || far > REACH + 2.0 {
                    self.drop_cookies();
                    stop_clip(self.host, me.cells(), EAT.0, EAT.1);
                    self.stay(stands, time, None);
                    return;
                }
                if *step == 0 && t > REACHES {
                    *step = 1;
                    if let Some(mine) = self.cookies.first() {
                        mine.loosen();
                        self.body.figure.in_beak(*mine);
                    }
                    self.voice.say(Sound::Mep, his);
                } else if *step == 1 && t > REACHES + 0.5 {
                    *step = 2;
                    stop_clip(self.host, me.cells(), pats(me), PAT);
                    if let Some(theirs) = self.cookies.get(1) {
                        theirs.put_in_hand(me.cells(), HAND, IN_HAND.0, IN_HAND.1);
                    }
                    if !play_clip(self.host, me.cells(), EAT.0, EAT.1, How::Arms) {
                        self.wanted = Some((me.cells(), EAT, How::Arms));
                    }
                } else if *step == 2 && t > EATS {
                    *step = 3;
                    for cookie in self.cookies.drain(..) {
                        cookie.remove_thing();
                    }
                    stop_clip(self.host, me.cells(), EAT.0, EAT.1);
                    self.voice.say(Sound::Wawek, his);
                }
                // he pecks at it, a bite with each nod, and wiggles when it is gone
                let eats = t - REACHES - 0.7;
                let nods = eats / BITE;
                let (mut bow, mut hop, mut lean) = (0.0, 0.0, 0.0);
                // up at the hand, until the cookie is his
                let mut nod = if t < REACHES {
                    0.3 * smooth(t / 0.5)
                } else {
                    0.0
                };
                if eats > 0.0 && nods < NODS as f32 {
                    nod = -(nods.fract() * PI).sin().powi(2) * 0.65;
                    bow = nod * 0.3;
                    if (nods + 0.5) as u32 > *bites {
                        *bites += 1;
                        self.voice.noise(Sound::Munch, his);
                        if *bites == NODS
                            && let Some(mine) = self.cookies.first()
                        {
                            mine.loosen();
                            mine.hide_thing(here);
                        }
                    }
                } else if t > EATS {
                    let ease = smooth(((t - EATS) / 0.3).min((EATS + 1.4 - t) / 0.3));
                    lean = ((t - EATS) * TAU * 2.6).sin() * 0.2 * ease;
                    hop = ((t - EATS) * TAU * 2.6).sin().powi(2) * 0.05 * ease;
                }
                self.body.limbs = Limbs {
                    nod,
                    wings: [0.08 + lean * 2.0 + hop * 8.0, 0.08 - lean * 2.0 + hop * 8.0],
                    feet: Feet::Stand(hop),
                    ..Limbs::default()
                };
                self.body.show(
                    Pose {
                        at: Vec3::new(stands.at.x, stands.at.y, stands.at.z + hop),
                        pitch: bow,
                        roll: lean,
                        heading: stands.heading,
                    },
                    dt,
                );
            }
            Mood::Lifted { since, stands } => {
                let (t, stands) = ((time - *since) as f32, *stands);
                let hands = hands(self.host, me).unwrap_or(stands.at);
                let went = smooth((t - GRAB) / 0.14);
                if t < GRAB && far > 1.5 {
                    // the player is off after all
                    self.fly(
                        stands.at,
                        Vec3::default(),
                        stands.heading,
                        Flight::Dropped,
                        BRISK,
                        dt,
                    );
                    return;
                }
                let heading = me.heading().unwrap_or(stands.heading);
                let looks = stands.heading + around(heading - stands.heading) * went;
                self.body.limbs = held(went, 0.0);
                self.carry(
                    me,
                    here,
                    Pose::stands(mix(stands.at, hands, went), looks),
                    dt,
                );
                if t > TO_CHEST {
                    self.hold(me, time);
                }
            }
            Mood::Held {
                since,
                shot,
                wound,
                rear,
                looked,
            } => {
                let t = (time - *since) as f32;
                let heading = me.heading().unwrap_or_default();
                let hands = hands(self.host, me).unwrap_or(his);
                if t > 0.4 && shot.is_none() {
                    *wound = wish.winds.map(|held| (held / WIND_UP).min(1.0));
                    *shot = wish.shot.map(|held| {
                        let power = (held / WIND_UP).min(1.0);
                        *wound = Some(power);
                        (time, WEAKEST + (STRONGEST - WEAKEST) * power)
                    });
                }
                let (shot, wound, stowable) = (*shot, *wound, *rear);
                if on_foot && time - *looked > 0.25 {
                    *looked = time;
                    *rear = Ride::behind(self.host, here, animal).is_some();
                }
                let lost = !on_foot || Animal::new(self.host, me.cells()).has_no_hands();
                if lost || wish.lift {
                    stop_clip(self.host, me.cells(), HOLD.0, HOLD.1);
                    // into the back of the vehicle the player stands behind, or gets into
                    let ride = if !on_foot {
                        ride::players(self.host, me)
                            .and_then(|vehicle| Ride::on(self.host, vehicle, animal))
                    } else if stowable {
                        Ride::behind(self.host, here, animal)
                    } else {
                        None
                    };
                    if let Some(ride) = ride {
                        self.board(ride, time);
                    } else {
                        let speed = ahead_of(heading, 0.8, 0.5);
                        self.fly(his, speed, heading, Flight::Dropped, SOFT, dt);
                    }
                    return;
                }
                // he is alive, and looks about a little
                let calm = if wound.is_some() {
                    0.0
                } else {
                    0.3 * smooth(t)
                };
                let looks = (t * 0.8).sin() * (t * 0.31).sin() * calm;
                let mut pose = Pose::stands(hands, heading + looks * 0.3);
                self.body.limbs = held(1.0, looks * 3.0);
                if let Some(power) = wound {
                    // he ducks for it, and trembles the more is in it
                    let shakes = power * power;
                    pose.at.z -= 0.05 * smooth(power);
                    pose.roll = (t * TAU * 11.0).sin() * 0.05 * shakes;
                    pose.pitch = (t * TAU * 8.0).sin() * 0.02 * shakes;
                    // the wings go back like a spring
                    self.body.limbs.wings = [0.3 + 0.9 * power; 2];
                    self.body.limbs.nod = -0.25 * power;
                }
                self.carry(me, here, pose, dt);
                if let Some((asked, power)) = shot {
                    let way = animal::camera(self.host).map_or(heading, |(_, heading)| heading);
                    if turn(me, way, 16.0, dt) || time - asked > 0.4 {
                        stop_clip(self.host, me.cells(), HOLD.0, HOLD.1);
                        self.voice.hush();
                        self.mood = Mood::Aimed { since: time, power };
                        self.play(me.cells(), SHOOT, How::Once);
                    }
                    return;
                }
                if wound.is_some()
                    && let Some((_, way)) = animal::camera(self.host)
                {
                    turn(me, way, 11.0, dt);
                }
                self.voice.chat(his, time);
            }
            Mood::Aimed { since, power } => {
                let (t, power) = ((time - *since) as f32, *power);
                let heading = me.heading().unwrap_or_default();
                if t > RELEASE {
                    let (pitch, heading) = animal::camera(self.host).unwrap_or((0.0, heading));
                    // a shot goes up however flat the camera looks
                    let up = (pitch + 0.95).clamp(0.5, 1.35);
                    self.voice.say(Sound::Whee, his);
                    let speed = ahead_of(heading, power * up.cos(), power * up.sin());
                    self.fly(his, speed, heading, Flight::Thrown, 22.0, dt);
                    return;
                }
                let hands = hands(self.host, me).unwrap_or(his);
                self.body.limbs = held(1.0, 0.0);
                self.carry(me, here, Pose::stands(hands, heading), dt);
            }
            Mood::Riding {
                ride,
                since,
                from,
                hop,
                landed,
                sway,
                danced,
                flies,
                air,
            } => {
                let t = (time - *since) as f32;
                ride.steer();
                // in the back of a car he looks at the camera, on a bike where they go
                let sits = ride.on != Spot::Bed;
                let front = if sits { ride.turned } else { PI };
                let (Some(place), Some(heading), true) =
                    (ride.place(), ride.heading(), ride.is_good())
                else {
                    self.hop_off(here, dt);
                    return;
                };
                if t < *hop {
                    let went = t / *hop;
                    let at = mix(from.at, ride.spot, went);
                    let up = 0.6 + (flat(from.at, ride.spot) * 0.1).min(1.4);
                    let at = Vec3::new(at.x, at.y, at.z + (went * PI).sin() * up);
                    // he looks where he goes, and turns to the camera behind for the landing
                    let way = toward(from.at, ride.spot);
                    let looks = way + around(front - way) * smooth((went - 0.45) / 0.55);
                    let Some(world) = ride.to_world(at) else {
                        return;
                    };
                    self.body.limbs = Limbs::flies(*flies);
                    if *flies {
                        self.voice.flap(world, time);
                    }
                    self.body.show_on(
                        On::Vehicle(ride.cells()),
                        heading,
                        Pose::stands(at, looks),
                        Pose::stands(world, heading + looks),
                        dt,
                    );
                    return;
                }
                if !*landed {
                    *landed = true;
                    self.voice.say(Sound::Plop, his);
                    // what is left of the fall goes into his legs
                    let ahead = ahead_of(heading, ride.speed(), 0.0);
                    self.body.turn_to(BRISK, ahead);
                }
                if wish.lift && self.in_reach {
                    self.voice.say(Sound::Huh, his);
                    self.hold(me, time);
                    return;
                }
                if on_foot && far > GETS_OFF {
                    self.hop_off(here, dt);
                    return;
                }
                let mine = me.vehicle();
                let speed = ride.speed();
                if mine == Some(ride.cells()) || speed.abs() > 1.0 {
                    if *danced == 0.0 {
                        // once when they set off: after that the radio has the word
                        self.voice.say(Sound::Song, his);
                    }
                    *danced += dt;
                } else if *danced % ROUND < DANCE && *danced > 0.0 {
                    // parked: he ends this dance, stands, and begins anew with the next drive
                    *danced += dt;
                } else {
                    *danced = 0.0;
                }
                let off = mine == Some(ride.cells())
                    && !Game(self.host).is_on_all_wheels(ride.cells())
                    && speed.abs() > 5.0;
                let before = *air;
                *air = if off { *air + dt } else { 0.0 };
                let jumps = *air > 0.25;
                let cheers = before <= 0.25 && jumps;
                let (hop, lean, turned) = match *danced % ROUND {
                    t if t < DANCE && *danced > 0.0 && sits => rocks(t, DANCE),
                    t if t < DANCE && *danced > 0.0 => dance(t, DANCE),
                    _ => (0.0, 0.0, 0.0),
                };
                let (back, mut right) = sway.go_on(speed, heading, dt);
                if sits {
                    // the bike leans into the curve already, and he with it
                    right *= 0.3;
                }
                // he looks back at the player's camera, so what throws him about is turned with him
                let facing = front + turned;
                let (sin, cos) = facing.sin_cos();
                let spot = Pose {
                    at: Vec3::new(ride.spot.x, ride.spot.y, ride.spot.z + hop),
                    pitch: back * cos + right * sin + ride.leans(),
                    roll: lean + right * cos - back * sin,
                    heading: facing,
                };
                let world = Pose {
                    at: Vec3::new(place.x, place.y, place.z + hop),
                    heading: heading + facing,
                    ..spot
                };
                // his wings balance him
                let tips = (spot.roll * 2.2).clamp(-0.7, 0.7);
                let out = 0.18 + (spot.roll.abs() + spot.pitch.abs()).min(0.5) * 0.7;
                self.body.limbs = Limbs {
                    look: -spot.roll,
                    wings: [(out + tips).max(0.03), (out - tips).max(0.03)],
                    beats: jumps,
                    feet: if sits {
                        Feet::Hang(0.55)
                    } else {
                        Feet::Stand(hop)
                    },
                    ..Limbs::default()
                };
                let on = On::Vehicle(ride.cells());
                self.body.show_on(on, heading, spot, world, dt);
                if cheers {
                    self.voice.say(Sound::Whee, his);
                }
            }
            Mood::Flying {
                at,
                speed,
                heading,
                spin,
                why,
                flaps,
                glide,
            } => {
                let ground = Game(self.host).ground_below(Vec3::new(at.x, at.y, at.z + 0.5));
                let follows = *why == Flight::Follows;
                *flaps |= speed.z <= -1.0 || follows;
                let (mut lean, mut bow) = (0.0, 0.0);
                if *flaps {
                    // wings out, beat by beat
                    let beat = (time as f32 * TAU * 2.2).sin();
                    if *why == Flight::Dropped {
                        speed.z += (-1.6 + beat * 0.7 - speed.z) * (dt * 4.0).min(1.0);
                    } else {
                        let glide = glide.get_or_insert_with(|| {
                            Glide::begin(around(toward(*at, here) - *heading), follows)
                        });
                        // up in the air he keeps above the player's feet too
                        let feet = here.z - 1.0;
                        let below =
                            ground.map_or(
                                feet,
                                |ground| {
                                    if glide.up { ground.max(feet) } else { ground }
                                },
                            );
                        let goal = Goal {
                            at: here,
                            speed: self.moves,
                            water: me.is_swimming(),
                        };
                        (lean, bow) =
                            glide.go_on(*at, speed, heading, goal, at.z - below - MIDDLE, dt);
                        speed.z += beat * 2.5 * dt;
                    }
                    lean += (time as f32 * TAU * 1.1).sin() * 0.08;
                    *spin -= around(*spin) * (dt * 6.0).min(1.0);
                    self.voice.flap(*at, time);
                } else {
                    speed.z -= GRAVITY * dt;
                    *spin -= 7.0 * dt * (speed.z / 6.0).clamp(0.0, 1.0);
                }
                let mut to = Vec3::new(
                    at.x + speed.x * dt,
                    at.y + speed.y * dt,
                    at.z + speed.z * dt,
                );
                if blocked(self.host, *at, to, *speed, animal) {
                    (speed.x, speed.y) = (-speed.x * 0.4, -speed.y * 0.4);
                    if let Some(glide) = glide {
                        glide.bump();
                    }
                } else {
                    let up = glide.as_ref().is_some_and(|glide| glide.up);
                    if let (true, Some(ground)) = (up, ground) {
                        to.z = to.z.max(ground + MIDDLE);
                    }
                    *at = to;
                }
                let stuck = glide.as_ref().is_some_and(|glide| glide.stuck > 2.5);
                let up = glide.as_ref().is_some_and(|glide| glide.up);
                let (at, heading, speed) = (*at, *heading, *speed);
                let pose = Pose {
                    at,
                    pitch: *spin + bow,
                    roll: lean,
                    heading,
                };
                if stuck || flat(at, here) > LOST {
                    // he does not get there this way
                    if on_foot {
                        self.arrive(me, here, time, dt);
                    } else {
                        self.mood = Mood::Away { next: time + 1.0 };
                    }
                    return;
                }
                if let Some(ground) =
                    ground.filter(|ground| !up && at.z <= ground + MIDDLE && speed.z < 0.0)
                {
                    let stands = Pose::stands(Vec3::new(at.x, at.y, ground + MIDDLE), heading);
                    self.body.show(stands, dt);
                    self.voice.say(Sound::Plop, at);
                    if on_foot && self.moves.x.hypot(self.moves.y) > WALKS && !me.is_swimming() {
                        // on at once, on foot
                        self.waddle(stands, speed.x.hypot(speed.y));
                        return;
                    }
                    self.body.turn_to(BRISK, Vec3::default());
                    self.stay(stands, time + 1.5, Some(toward(at, here)));
                    return;
                }
                self.body.limbs = Limbs::flies(*flaps);
                self.body.show(pose, dt);
            }
        }
    }

    /// How the player moves.
    fn see(&mut self, here: Vec3, dt: f32) {
        let was = self.was.replace(here).unwrap_or(here);
        let by = |now: f32, was: f32| (now - was) / dt.max(1e-3);
        let moves = Vec3::new(by(here.x, was.x), by(here.y, was.y), by(here.z, was.z));
        // put somewhere else, that is no way to move
        let moves = if moves.length() > 120.0 {
            Vec3::default()
        } else {
            moves
        };
        self.moves = mix(self.moves, moves, (dt * 8.0).min(1.0));
    }

    /// On foot after the player, from where he stands.
    fn waddle(&mut self, stands: Pose, pace: f32) {
        self.mood = Mood::Waddles {
            waddle: Waddle::begin(stands.at, stands.heading, pace),
        };
    }

    /// Near the player from now on, where he stands. He turns to where he `looks`.
    fn stay(&mut self, stands: Pose, next: f64, looks: Option<f32>) {
        self.mood = Mood::Around {
            waddle: Waddle::begin(stands.at, stands.heading, 0.0),
            stroll: None,
            next: next + 1.5,
            looks,
        };
    }

    /// In the player's hands, which go up to the chest with him.
    fn hold(&mut self, me: &Player, time: f64) {
        self.play(me.cells(), HOLD, How::Arms);
        self.body.turn_to(SOFT, self.moves);
        self.mood = Mood::Held {
            since: time,
            shot: None,
            wound: None,
            rear: false,
            looked: time,
        };
    }

    /// Shows him with the player, who may move on by themselves between two of our moments.
    fn carry(&mut self, me: &Player, here: Vec3, pose: Pose, dt: f32) {
        let heading = me.heading().unwrap_or_default();
        let (sin, cos) = heading.sin_cos();
        let (x, y) = (pose.at.x - here.x, pose.at.y - here.y);
        let spot = Pose {
            at: Vec3::new(x * cos + y * sin, y * cos - x * sin, pose.at.z - here.z),
            heading: pose.heading - heading,
            ..pose
        };
        self.body
            .show_on(On::Person(me.cells()), heading, spot, pose, dt);
    }

    /// Into the air.
    fn fly(&mut self, at: Vec3, speed: Vec3, heading: f32, why: Flight, quick: f32, dt: f32) {
        self.body.figure.root().loosen();
        self.body.turn_to(quick, speed);
        let at = mix(at, plus(at, speed), dt);
        self.body.limbs = Limbs::flies(why != Flight::Thrown);
        self.body.show(Pose::stands(at, heading), dt);
        self.mood = Mood::Flying {
            at,
            speed,
            heading,
            spin: 0.0,
            why,
            flaps: false,
            glide: None,
        };
    }

    /// He comes flying from behind the camera, or is just there where that is not possible.
    fn arrive(&mut self, me: &Player, here: Vec3, time: f64, dt: f32) {
        let animal = self.body.figure.root();
        let back = animal::camera(self.host).map_or(0.0, |(_, heading)| heading) + PI;
        let head = Vec3::new(here.x, here.y, here.z + 0.7);
        let from = [0.0, 0.5, -0.5, 1.0, -1.0]
            .into_iter()
            .map(|side| {
                let way = ahead_of(back + side, 14.0, 3.0);
                Vec3::new(here.x + way.x, here.y + way.y, here.z + way.z)
            })
            .find(|from| !animal::wall_between(self.host, head, *from, animal));
        if let Some(from) = from {
            let heading = toward(from, here);
            self.body.put(Pose::stands(from, heading));
            let speed = ahead_of(heading, 6.0, 0.0);
            self.fly(from, speed, heading, Flight::Follows, BRISK, dt);
        } else if let Some(at) = beside(self.host, me, here, 1.8) {
            let stands = Pose::stands(at, toward(at, here));
            self.body.figure.root().loosen();
            self.body.put(stands);
            self.stay(stands, time, None);
        } else {
            self.mood = Mood::Away { next: time + 1.0 };
        }
    }

    /// Into the back of a vehicle, from the hands or from wherever he is.
    fn board(&mut self, ride: Ride, time: f64) {
        let shown = self.body.shown();
        let heading = ride.heading().unwrap_or_default();
        let from = Pose {
            at: ride.to_local(shown.at).unwrap_or(ride.spot),
            heading: shown.heading - heading,
            ..shown
        };
        let far = flat(from.at, ride.spot);
        self.voice.say(Sound::Wawek, shown.at);
        self.body
            .turn_to(BRISK, ahead_of(heading, ride.speed(), 0.0));
        self.mood = Mood::Riding {
            ride,
            since: time,
            from,
            hop: (far / BOARDS).max(HOP),
            landed: false,
            sway: Sway::default(),
            danced: 0.0,
            flies: far > WINGS,
            air: 0.0,
        };
    }

    /// Off the vehicle, and back to the player through the air.
    fn hop_off(&mut self, here: Vec3, dt: f32) {
        let shown = self.body.shown();
        self.voice.say(Sound::Hey, shown.at);
        let heading = toward(shown.at, here);
        let speed = ahead_of(heading, 2.0, 4.5);
        self.fly(shown.at, speed, heading, Flight::Thrown, BRISK, dt);
    }
}

/// Comes from where he was in a few hops. True once he stands there.
fn hops(body: &mut Body, from: Pose, to: Pose, t: f32, dt: f32) -> bool {
    let (far, turns) = (flat(from.at, to.at), around(to.heading - from.heading));
    let count = if far < 0.1 && turns.abs() < 0.3 {
        0.0
    } else {
        (far / HOP_LONG).ceil().max(1.0)
    };
    let went = if count == 0.0 {
        1.0
    } else {
        (t / (count * HOP_TIME)).min(1.0)
    };
    let up = (went * count * PI).sin().powi(2) * HOP_HIGH;
    let at = mix(from.at, to.at, went);
    body.limbs = Limbs {
        wings: [0.05 + up * 3.5; 2],
        feet: Feet::Stand(up),
        ..Limbs::default()
    };
    body.show(
        Pose::stands(
            Vec3::new(at.x, at.y, at.z + up),
            from.heading + turns * smooth(went),
        ),
        dt,
    );
    went >= 1.0
}

/// How he turns his head to look up at the player, who is `here`.
fn at_face(his: Vec3, heading: f32, here: Vec3) -> (f32, f32) {
    let up = here.z + 0.65 - (his.z + 0.25);
    (
        around(toward(his, here) - heading).clamp(-1.1, 1.1),
        (up.atan2(flat(his, here).max(0.3)) * 0.6).clamp(-0.3, 0.45),
    )
}

/// How he is in the player's hands, once he is `there`.
fn held(there: f32, look: f32) -> Limbs {
    Limbs {
        look,
        wings: [0.05 + 0.4 * there; 2],
        feet: if there > 0.3 {
            Feet::Hang(-0.25)
        } else {
            Feet::Stand(0.0)
        },
        ..Limbs::default()
    }
}

/// Whether he can walk from one place to another, over the steps he can climb.
fn walks_free(host: Host, animal: Animal) -> impl Fn(Vec3, Vec3) -> bool {
    move |from, to| {
        let up = |at: Vec3| Vec3::new(at.x, at.y, at.z + 0.16);
        !animal::wall_between(host, up(from), up(to), animal)
    }
}

/// The clips of a hand on a big dog's head, which is as high as his.
pub fn pats(me: &Player) -> &'static str {
    if me.character() == Some(Character::Lucia) {
        "gameplay@creatures@land@mammal@dog@x-large@interaction@female@pat"
    } else {
        "gameplay@creatures@land@mammal@dog@x-large@interaction@male@pat"
    }
}

/// Turns the player that way, `quick` for how soon. True when they look there.
pub fn turn(me: &Player, way: f32, quick: f32, dt: f32) -> bool {
    let Some(heading) = me.heading() else {
        return true;
    };
    let off = around(way - heading);
    if off.abs() < 0.01 {
        return true;
    }
    // no faster than a person can
    let by = (off * (1.0 - (-quick * dt).exp())).clamp(-9.0 * dt, 9.0 * dt);
    me.set_heading(heading + by);
    off.abs() < 0.12
}

/// Between the palms of the player's hands.
fn hands(host: Host, me: &Player) -> Option<Vec3> {
    let (left, right) = (
        bone(host, me.cells(), "SKEL_L_Hand")?,
        bone(host, me.cells(), "SKEL_R_Hand")?,
    );
    let (middle, ahead) = (mix(left, right, 0.5), me.forward()?);
    Some(Vec3::new(
        middle.x + ahead.x * PALM,
        middle.y + ahead.y * PALM,
        middle.z - BODY_UP,
    ))
}

/// Whether something solid is on the way.
fn blocked(host: Host, at: Vec3, to: Vec3, speed: Vec3, animal: Animal) -> bool {
    let long = speed.x.hypot(speed.y);
    if long < 0.3 {
        return false;
    }
    // as far ahead as he is wide
    let to = Vec3::new(
        to.x + speed.x / long * 0.25,
        to.y + speed.y / long * 0.25,
        to.z,
    );
    animal::wall_between(host, at, to, animal)
}

fn plus(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

pub fn mix(a: Vec3, b: Vec3, part: f32) -> Vec3 {
    Vec3::new(
        a.x + (b.x - a.x) * part,
        a.y + (b.y - a.y) * part,
        a.z + (b.z - a.z) * part,
    )
}

/// From 0 to 1 without a jolt at either end.
pub fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The part of the dance in which he spins, with his wings out.
const SPIN: (f32, f32) = (0.55, 0.90);

/// The waddle: how high he hops, how far he leans, and how far he has turned.
fn dance(t: f32, long: f32) -> (f32, f32, f32) {
    // it grows from nothing and ends in nothing
    let ease = smooth((t / 0.5).min((long - t) / 0.5));
    let beat = t * TAU * 1.6;
    let spin = smooth((t / long - SPIN.0) / (SPIN.1 - SPIN.0)) * TAU;
    (
        beat.sin().powi(2) * 0.08 * ease,
        beat.sin() * 0.26 * ease,
        (beat * 0.5).sin() * 0.45 * ease + spin,
    )
}

/// What is left of the dance while he sits: he rocks from side to side and looks about.
fn rocks(t: f32, long: f32) -> (f32, f32, f32) {
    let ease = smooth((t / 0.5).min((long - t) / 0.5));
    let beat = t * TAU * 1.6;
    (
        0.0,
        beat.sin() * 0.10 * ease,
        (beat * 0.25).sin() * 0.35 * ease,
    )
}

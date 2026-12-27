//! How he comes into the world. A snowman stands somewhere near the player, wherever that is. Whoever shares a cookie with
//! him hears bells: Santa comes down from the sky, drawn by penguins with lobo claus ahead of them. They land behind the
//! snowman, lobo claus breaks free, and the others fly on.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use pengvin_mod::Host;

use crate::title::{Game, Player, Vec3};

use crate::COOKIE;
use crate::animal::{
    self, Animal, How, ahead_of, flat, play_clip, stop_clip, toward, wall_between,
};
use crate::body::{Pose, around};
use crate::figure::{self, Feet, Figure, Limbs, MIDDLE};
use crate::lobo::{EAT, HAND, IN_HAND, Lobo, mix, smooth, turn};
use crate::ride::box_of;
use crate::sound::{Sound, Voice};

/// `SNOWMAN`: he waits for a cookie.
pub const SNOWMAN: u64 = 0x7475_CF12_A70F_63A0;
/// `prop_am_excon_sleigh_01a`, with Santa in it.
pub const SLEIGH: u64 = 0xE8FD_DEEB_91AE_4AF3;
/// `prop_am_fairylight_01d`: a string of lights of 1.48 m. The team is harnessed with them, two at a time.
pub const LIGHTS: u64 = 0x365E_6A1F_C881_3740;
const LONG: f32 = 1.48;
/// How long he takes to fade, when nobody came or once Santa is off again, and how long after that he stays.
const FADES: f32 = 2.5;
const STAYS: f32 = 2.0;
/// The player takes the cookie out of a pocket and holds it out to somebody who stands: when it is out, when the arm goes
/// on, and how long that takes. How fast the cookie goes from there to his mouth, and how long he eats.
const TAKES_OUT: (&str, &str) = (
    "gameplay@interaction_ped@handover@sml_item_generic@hand@give@default@stand@pocket@rh",
    "front_rf_enter",
);
const HOLDS_OUT: (&str, &str) = (
    "gameplay@interaction_ped@handover@sml_item_generic@hand@give@default@stand@to_stand@hold_rh_mid@rh",
    "front_rf_base",
);
const OUT: f32 = 0.45;
const ARM: f32 = 0.75;
const OVER: f32 = 0.45;
const FLIES: f32 = 2.6;
const EATS: f32 = 1.0;
/// His mouth, as parts of how tall he is: how high, and how far ahead of his middle.
const MOUTH: (f32, f32) = (0.75, 0.13);
const ON_ROAD: u64 = 0x03AC_94F6_EDA4_0B54;

/// He stands at the edge of the road that is nearest to where the player came into the world, and looks at it. So far off a
/// road still counts as near, looked for from ring to ring; so near he never stands; and so far along the road there may be
/// a better place for him, step by step.
const ROADS: f32 = 100.0;
const APART: f32 = 1.2;
const AT_ONCE: u32 = 12;
/// From a parking lot, or where a lane has no room for him, a street this near will do. Without one he stands near the player.
const STREETS: f32 = 40.0;
const CLOSEST: f32 = 7.0;
const ALONG: f32 = 4.0;
const STEPS: u32 = 31;
/// From the edge of the road to his middle.
const EDGE: f32 = 0.9;
/// The angle between two seeds of a sunflower.
const GOLDEN: f32 = 2.399_963;
const NODE: u64 = 0x34DB_CCAB_DC30_02B3;
/// The title only knows roads with traffic. A lane up to a house is known by what it is made of, the same as those roads,
/// and by its shape: so narrow and so long at least, unlike a yard or a parking lot.
const MADE_OF: u64 = 0x004F_7197_441A_49C1;
const ASPHALT: [u32; 2] = [0x3147_D27C, 0x03A8_480D];
const NARROW: f32 = 11.0;
const LONG_ENOUGH: f32 = 16.0;
/// So far around him there is no roof.
const OPEN: f32 = 2.5;

/// In the wild: how far he stands from the player, and how much farther where there is no room for him. Always looked for in
/// the same order, so that the same save has him in the same place. In how many directions, too.
const FROM: f32 = 12.0;
const FARTHER: f32 = 5.0;
const RINGS: u32 = 3;
const DIRECTIONS: u32 = 24;
/// How far behind him they land, and how near the player has to come.
const BEHIND: f32 = 6.5;
const NEAR: f32 = 2.3;
/// The team is made ready when the player is this near.
const READY: f32 = 12.0;
/// How loud he jingles while he waits, next to the sleigh: just so that one can notice.
const JINGLES: f32 = 0.3;

/// Pairs of penguins, how far the first is behind lobo claus, how far apart they are, and how far to each side.
const PAIRS: usize = 4;
const FIRST: f32 = 1.15;
const PAIR: f32 = 0.95;
const BESIDE: f32 = 0.42;
/// From the last pair to the bow of the sleigh, and how high above its runners they fly.
const LINE: f32 = 0.5;
const ABOVE: f32 = 0.8;

/// Where the strings are fastened: how high above a penguin's middle, how high at the bow and how far to its sides.
const CHEST: f32 = 0.03;
const BOW: (f32, f32) = (0.45, 0.2);

/// The way is known from so far before the place where he stops to so far behind it, meter by meter.
const COMES: f32 = 170.0;
const GOES: f32 = 190.0;
/// They touch the ground so far before it, and leave it so far behind it.
const TOUCH: f32 = 13.0;
/// How steeply they come down and go up: rather gently, or over whatever is there.
const STEEP: [(f32, f32); 3] = [(0.45, 0.6), (0.9, 1.1), (1.8, 2.0)];
const LIFT: f32 = 2.5;
/// How far they turn in the air, and over how long a way.
const TURNS: f32 = 1.25;
const CURVE: f32 = 90.0;
/// The same for the way back up: sooner and farther round, across the sky before the player.
const TURNS_BACK: f32 = 2.0;
const CURVE_BACK: f32 = 42.0;
const HIGHEST: f32 = 36.0;
/// How fast they come, how hard they brake, and how they get away again.
const FAST: f32 = 21.0;
const BRAKES: f32 = 3.8;
const STARTS: f32 = 2.6;
const LEAVES: f32 = 15.0;

/// How long he pulls at the harness until it gives, and when the others go on.
const TUGS: f32 = 3.0;
const ON: f32 = 5.6;

/// The way they take: down out of the sky, along the ground and up again.
struct Way {
    /// Where he stops, and how the ground is there.
    points: Vec<(Vec3, f32)>,
}

/// How high above the ground they are, `x` meters before or behind it.
fn rises(x: f32, steep: f32) -> f32 {
    let x = x.max(0.0);
    steep * x * x / (x + 16.0)
}

impl Way {
    /// `side` is the way the curves go: 1 to the left coming in and to the right going out, both away from the player.
    fn new(stop: Vec3, heading: f32, side: f32, steep: (f32, f32)) -> Self {
        let looks = |s: f32| {
            let turned = if s < 0.0 {
                TURNS * smooth((-s - TOUCH) / CURVE)
            } else {
                -TURNS_BACK * smooth((s - LIFT) / CURVE_BACK)
            };
            heading + side * turned
        };
        // going away they stay low enough to be watched
        let up = |s: f32| {
            let high = rises(s - LIFT, steep.1);
            HIGHEST * high / (HIGHEST + high)
        };
        let high = |s: f32| rises(-s - TOUCH, steep.0) + up(s);
        let (back, on) = (COMES as i32, GOES as i32);
        let mut points = vec![(Vec3::default(), 0.0); (back + on + 1) as usize];
        for step in [-1i32, 1] {
            let (mut at, mut s) = (stop, 0);
            while (-back..=on).contains(&s) {
                let way = looks(s as f32);
                points[(s + back) as usize] = (Vec3::new(at.x, at.y, stop.z + high(s as f32)), way);
                let ahead = ahead_of(looks(s as f32 + step as f32 * 0.5), step as f32, 0.0);
                (at.x, at.y) = (at.x + ahead.x, at.y + ahead.y);
                s += step;
            }
        }
        Self { points }
    }

    /// Lies the part on the ground on the real ground, which is given for each meter of it.
    fn lie(&mut self, first: i32, ground: &[f32]) {
        let (Some(start), Some(end)) = (ground.first(), ground.last()) else {
            return;
        };
        let from = first + COMES as i32;
        let stop = self.points[COMES as usize].0.z;
        for (i, (at, _)) in self.points.iter_mut().enumerate() {
            let k = i as i32 - from;
            let ground = if k < 0 {
                *start
            } else {
                *ground.get(k as usize).unwrap_or(end)
            };
            at.z += ground - stop;
        }
    }

    /// The place `s` meters along, its heading, and how steeply it goes up there.
    fn at(&self, s: f32) -> (Vec3, f32, f32) {
        let i = (s + COMES).clamp(0.0, self.points.len() as f32 - 1.001);
        let (k, part) = (i as usize, i.fract());
        let ((a, looks), (b, then)) = (self.points[k], self.points[k + 1]);
        let before = self.points[k.saturating_sub(1)].0;
        let next = self.points[(k + 2).min(self.points.len() - 1)].0;
        let (here, there) = ((b.z - before.z) / 2.0, (next.z - a.z) / 2.0);
        (
            mix(a, b, part),
            looks + around(then - looks) * part,
            (here + (there - here) * part).atan(),
        )
    }
}

/// Where he is `t` seconds before he stops.
fn before(t: f32) -> f32 {
    let brakes = FAST / BRAKES;
    if t < brakes {
        -BRAKES * t * t / 2.0
    } else {
        -(FAST * FAST / BRAKES / 2.0) - FAST * (t - brakes)
    }
}

/// How far they are `t` seconds after they set off again.
fn after(t: f32) -> f32 {
    let quick = LEAVES / STARTS;
    let gains = t.min(quick);
    STARTS * gains * gains / 2.0 + LEAVES * (t - quick).max(0.0)
}

/// How long they fly in: from as far off as the way is known.
fn flies() -> f32 {
    FAST / BRAKES + (COMES - 12.0 - FAST * FAST / BRAKES / 2.0) / FAST
}

/// How good a place has to be: with nothing on the ground either, with room for the sleigh, or any.
#[derive(Clone, Copy, PartialEq)]
enum Choice {
    Best,
    Good,
    Any,
}

struct Place {
    snowman: Vec3,
    /// Where he looks, if not at the player.
    looks: Option<f32>,
    way: Way,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// One with traffic. Only these are looked for when there was no room beside a lane.
    Street,
    /// One that the title does not know as a road.
    Lane,
}

/// What is known of the road.
#[derive(Clone, Copy)]
enum Road {
    /// Looked for in so many places, each a little farther from the player than the last.
    Sought(u32, Kind),
    /// A place on it, where it leads, and how many places beside it have been tried.
    Found(Vec3, f32, u32, Kind),
    /// There is none, or no room beside it.
    None,
}

#[derive(Clone, Copy, PartialEq)]
enum Step {
    /// He waits for a cookie.
    Waits,
    /// The player holds it out to him, since then once the cookie is there.
    Gives(f64, Option<f64>),
    /// The team is on its way since then, or as soon as it is made.
    Comes(f64, Option<f64>),
    Stands(f64),
    Goes(f64),
    /// Nobody came in time, so many seconds ago.
    Fades(f32),
}

pub struct Arrival {
    host: Host,
    place: Option<Place>,
    /// What has been asked for, and what is there.
    asked: Vec<u64>,
    snowman: Option<Animal>,
    /// The pieces of the team, until all are there.
    pieces: Vec<(u64, Animal)>,
    lobo: Option<Figure>,
    team: Vec<Figure>,
    /// Their wings beat.
    flies: bool,
    sleigh: Option<Animal>,
    /// The strings of the left row and the right one by turns, from the front on.
    lights: Vec<Animal>,
    /// When he broke free of them.
    freed: Option<f64>,
    cookie: Option<Animal>,
    /// It is in the player's hand, or on its way to his mouth since then and from there. How often he bit.
    in_hand: bool,
    held_out: Option<f64>,
    handed: Option<(f64, Vec3)>,
    bites: u32,
    step: Step,
    voice: Option<Voice>,
    rings: f64,
    /// When the next place is tried, and once they come when the title is kept awake next.
    next: f64,
    /// Where the player came into the world, or nearly.
    home: Vec3,
    road: Road,
    /// How many of them in the wild.
    wild: u32,
    near: bool,
}

impl Arrival {
    pub fn new(host: Host, voice: Voice, home: Vec3) -> Self {
        Self {
            host,
            place: None,
            asked: Vec::new(),
            snowman: None,
            pieces: Vec::new(),
            lobo: None,
            team: Vec::new(),
            flies: false,
            sleigh: None,
            lights: Vec::new(),
            freed: None,
            cookie: None,
            in_hand: false,
            held_out: None,
            handed: None,
            bites: 0,
            step: Step::Waits,
            voice: Some(voice),
            rings: 0.0,
            next: 0.0,
            home,
            road: Road::Sought(0, Kind::Lane),
            wild: 0,
            near: false,
        }
    }

    /// The player may give him a cookie now.
    pub fn takes_a_cookie(&self) -> bool {
        self.near && self.step == Step::Waits
    }

    /// The snowman only waits, and nobody looks.
    pub fn is_unseen(&self, here: Vec3) -> bool {
        self.step == Step::Waits
            && self.place.as_ref().is_none_or(|place| {
                !animal::is_on_screen(self.host, place.snowman) || flat(place.snowman, here) > 80.0
            })
    }

    /// He stands there and nobody is about to share a cookie with him.
    pub fn waits(&self) -> bool {
        self.step == Step::Waits && self.place.is_some() && self.snowman.is_some() && !self.near
    }

    /// Nobody came in time.
    pub fn fade(&mut self) {
        self.step = Step::Fades(0.0);
    }

    pub fn is_faded(&self) -> bool {
        matches!(self.step, Step::Fades(t) if t > FADES)
    }

    pub fn needs_the_player_still(&self) -> bool {
        matches!(self.step, Step::Gives(..))
    }

    pub fn hush(&mut self, dt: f32) {
        if let Some(voice) = &mut self.voice {
            voice.hush();
            voice.fade(dt);
        }
    }

    /// Something was made, or not. False when it was not for this.
    pub fn gets(&mut self, model: u64, made: Option<[u64; 2]>) -> bool {
        let Some(i) = self.asked.iter().position(|asked| *asked == model) else {
            return false;
        };
        self.asked.swap_remove(i);
        let Some(thing) = made.map(|id| Animal::new(self.host, id)) else {
            return true;
        };
        if figure::LOBO.contains(&model) || figure::PENGUIN.contains(&model) {
            self.pieces.push((model, thing));
            return true;
        }
        thing.freeze(true);
        match model {
            SNOWMAN => {
                self.snowman = Some(thing);
            }
            SLEIGH => {
                thing.touch_nothing();
                self.sleigh = Some(thing);
            }
            LIGHTS => {
                thing.touch_nothing();
                self.lights.push(thing);
            }
            _ => self.cookie = Some(thing),
        }
        true
    }

    pub fn remove(&mut self) {
        for thing in [self.snowman.take(), self.sleigh.take(), self.cookie.take()]
            .into_iter()
            .flatten()
            .chain(self.lights.drain(..))
            .chain(self.pieces.drain(..).map(|(_, piece)| piece))
        {
            thing.remove_thing();
        }
        for bird in self.team.drain(..).chain(self.lobo.take()) {
            bird.remove();
        }
        self.place = None;
        self.near = false;
    }

    /// One moment. Returns what has to be made, and lobo claus once he is free.
    pub fn live(
        &mut self,
        me: &Player,
        here: Vec3,
        gives: bool,
        time: f64,
        dt: f32,
    ) -> (Vec<u64>, Option<Lobo>) {
        if let Some(voice) = &mut self.voice {
            let at = self.place.as_ref().map_or(here, |place| place.snowman);
            voice.follow(at, dt);
        }
        if !matches!(self.step, Step::Waits | Step::Fades(_)) && time > self.next && me.is_on_foot()
        {
            // who stands and watches them sees them to the end
            self.next = time + 10.0;
            animal::stay_awake(self.host);
        }
        let mut orders = Vec::new();
        let mut free = None;
        match self.step {
            Step::Waits => orders = self.wait(me, here, gives, time),
            Step::Gives(since, holds) => self.give(me, since, holds, time, dt),
            Step::Comes(since, None) => {
                let there = self.asked.is_empty() || time - since > 25.0;
                if there {
                    self.step = Step::Comes(since, Some(time));
                    let at = self.place.as_ref().map_or(here, |place| place.snowman);
                    self.get_ready();
                    self.show(before(flies()), 1.0, 0.0, at, time, dt);
                } else {
                    self.ring(None, time);
                }
            }
            Step::Comes(_, Some(starts)) => {
                let left = flies() - (time - starts) as f32;
                self.show(before(left.max(0.0)), 1.0, 0.0, here, time, dt);
                if left <= 0.0 {
                    self.step = Step::Stands(time);
                    self.say(Sound::Huh);
                }
            }
            Step::Stands(since) => {
                let t = (time - since) as f32;
                self.show(0.0, 0.0, t, here, time, dt);
                for (at, sound) in [(0.9, Sound::Mep), (1.9, Sound::Wawek)] {
                    if t >= at && t - dt < at {
                        self.say(sound);
                    }
                }
                if t > TUGS && self.voice.is_some() {
                    free = self.breaks_free(here, time, dt);
                }
                if t > ON {
                    self.step = Step::Goes(time);
                }
            }
            Step::Fades(t) => {
                self.step = Step::Fades(t + dt);
                self.thin_out((t + dt) / FADES);
            }
            Step::Goes(since) => {
                let t = (time - since) as f32;
                let s = after(t);
                self.show(s, 1.0, 0.0, here, time, dt);
                let fades = (t - STAYS) / FADES;
                if fades > 1.0 {
                    if let Some(snowman) = self.snowman.take() {
                        snowman.remove_thing();
                    }
                } else if fades > 0.0 {
                    self.thin_out(fades);
                }
                if s > GOES - 5.0 {
                    if let Some(sleigh) = self.sleigh.take() {
                        sleigh.remove_thing();
                    }
                    for string in self.lights.drain(..) {
                        string.remove_thing();
                    }
                    for bird in self.team.drain(..) {
                        bird.remove();
                    }
                }
            }
        }
        (orders, free)
    }

    /// So much of the snowman has gone, from 0 to 1.
    fn thin_out(&self, part: f32) {
        if let Some(snowman) = self.snowman {
            // above half the title shows him whole
            snowman.show_through(0.5 - part / 2.0);
        }
    }

    /// Puts the team together from its pieces.
    fn get_ready(&mut self) {
        self.lobo = Figure::build(&mut self.pieces, true);
        while let Some(mut bird) = Figure::build(&mut self.pieces, false) {
            // not all of them at the same beat
            bird.late = (self.team.len() % 4) as f32 * 0.8;
            self.team.push(bird);
        }
        for (_, piece) in self.pieces.drain(..) {
            piece.remove_thing();
        }
    }

    /// The others go on, and he never came: the title did not make him.
    pub fn lost_him(&self) -> bool {
        matches!(self.step, Step::Goes(_)) && self.lobo.is_none()
    }

    /// Whether nothing of it is left.
    pub fn is_over(&self) -> bool {
        matches!(self.step, Step::Goes(_))
            && self.sleigh.is_none()
            && self.team.is_empty()
            && self.snowman.is_none()
    }

    fn say(&mut self, sound: Sound) {
        let Some((at, ..)) = self.place.as_ref().map(|place| place.way.at(0.0)) else {
            return;
        };
        if let Some(voice) = &mut self.voice {
            voice.say(sound, at);
        }
    }

    /// The bells of the sleigh, from where it is, or from high up before it is seen.
    fn ring(&mut self, at: Option<Vec3>, time: f64) {
        if time < self.rings {
            return;
        }
        self.rings = time + 1.2;
        let from = at.or_else(|| {
            self.place
                .as_ref()
                .map(|place| place.way.at(before(flies())).0)
        });
        if let (Some(voice), Some(from)) = (&mut self.voice, from) {
            voice.far_noise(Sound::Bells, from, 190.0, 1.0);
        }
    }

    fn wait(&mut self, me: &Player, here: Vec3, gives: bool, time: f64) -> Vec<u64> {
        self.near = false;
        let mut orders = Vec::new();
        let Some(place) = &self.place else {
            if time < self.next {
                return orders;
            }
            self.next = time + 0.02;
            self.place = self.look(me, here);
            if self.place.is_some() && self.snowman.is_none() && !self.asked.contains(&SNOWMAN) {
                self.asked.push(SNOWMAN);
                orders.push(SNOWMAN);
            }
            if let (Some(place), Some(snowman)) = (&self.place, self.snowman) {
                set_down(self.host, snowman, place, here);
            }
            return orders;
        };
        let far = flat(place.snowman, here);
        let Some(snowman) = self.snowman else {
            return orders;
        };
        if self.rings == 0.0 {
            self.rings = time;
            set_down(self.host, snowman, place, here);
        }
        let chest = Vec3::new(place.snowman.x, place.snowman.y, place.snowman.z + 0.9);
        if time > self.rings {
            // a jingle now and then, so that he is found
            self.rings = time + 7.0;
            if let Some(voice) = &mut self.voice {
                voice.far_noise(Sound::Bells, chest, 60.0, JINGLES);
            }
        }
        if far < READY && self.pieces.is_empty() && self.asked.is_empty() {
            orders = vec![COOKIE, SLEIGH];
            for (dictionary, _) in [TAKES_OUT, HOLDS_OUT, EAT] {
                crate::spawn::load_clips(animal::joaat(dictionary).into());
            }
            orders.extend(figure::LOBO);
            orders.extend([figure::PENGUIN; PAIRS * 2].as_flattened());
            orders.extend([LIGHTS; (PAIRS + 1) * 2]);
            self.asked.clone_from(&orders);
        }
        self.near = me.is_on_foot()
            && far < NEAR
            && (place.snowman.z + 1.0 - here.z).abs() < 1.2
            && animal::looks_at(self.host, chest, 0.9);
        if self.near && gives {
            self.step = Step::Gives(time, None);
            self.near = false;
            // before the player's eyes, wherever they stand now
            let (snowman, him) = (place.snowman, Animal::new(self.host, me.cells()));
            let seen = self
                .landing(snowman, toward(here, snowman), him, Choice::Best)
                .or_else(|| self.landing(snowman, toward(here, snowman), him, Choice::Good))
                .or_else(|| self.landing(snowman, toward(here, snowman), him, Choice::Any));
            if let (Some(way), Some(place)) = (seen, &mut self.place) {
                place.way = way;
            }
        }
        orders
    }

    fn give(&mut self, me: &Player, since: f64, holds: Option<f64>, time: f64, dt: f32) {
        let Some((snowman, here)) = self
            .place
            .as_ref()
            .map(|place| place.snowman)
            .zip(me.position())
        else {
            return;
        };
        let turned = turn(me, toward(here, snowman), 9.0, dt);
        let Some(holds) = holds else {
            if turned
                && self.cookie.is_some()
                && play_clip(self.host, me.cells(), TAKES_OUT.0, TAKES_OUT.1, How::Once)
            {
                self.step = Step::Gives(since, Some(time));
            } else if time - since > 8.0 {
                self.step = Step::Comes(time, None);
            }
            return;
        };
        let t = (time - holds) as f32;
        if let Some(cookie) = self.cookie {
            if t > OUT && !self.in_hand {
                self.in_hand = true;
                cookie.put_in_hand(me.cells(), HAND, IN_HAND.0, IN_HAND.1);
            }
            if t > ARM
                && self.held_out.is_none()
                && (t > ARM + 1.0
                    || play_clip(self.host, me.cells(), HOLDS_OUT.0, HOLDS_OUT.1, How::Once))
            {
                self.held_out = Some(time);
            }
            if self.handed.is_none()
                && self
                    .held_out
                    .is_some_and(|since| (time - since) as f32 > OVER)
            {
                let from = cookie.position().unwrap_or(here);
                cookie.loosen();
                cookie.freeze(true);
                self.handed = Some((time, from));
            }
        }
        if let (Some((left, from)), Some(cookie)) = (self.handed, self.cookie) {
            let (mouth, face) = self.mouth(snowman, here);
            let far = flat(from, mouth).max(0.3);
            let (t, takes) = ((time - left) as f32, far / FLIES);
            let way = smooth(t / takes);
            let at = mix(from, mouth, way);
            let high = (way * PI).sin() * far * 0.15;
            cookie.stand_thing(Vec3::new(at.x, at.y, at.z + high), face);
            let eats = t - takes;
            if eats > self.bites as f32 * EATS * 0.5 && self.bites < 2 {
                self.bites += 1;
                if let Some(voice) = &mut self.voice {
                    voice.noise(Sound::Munch, mouth);
                }
            }
            if eats > EATS {
                self.cookie = None;
                cookie.remove_thing();
                stop_clip(self.host, me.cells(), HOLDS_OUT.0, HOLDS_OUT.1);
                self.rings = 0.0;
                self.step = Step::Comes(time, None);
            }
        }
    }

    /// Where the snowman's mouth is, and which way he looks.
    fn mouth(&self, at: Vec3, here: Vec3) -> (Vec3, f32) {
        // the title keeps him with his face to the back
        let face = self
            .snowman
            .and_then(|snowman| snowman.heading())
            .map_or_else(|| toward(at, here), |heading| heading + PI);
        let tall = box_of(self.host, SNOWMAN).map_or(1.5, |(low, high)| high.z - low.z);
        let ahead = ahead_of(face, tall * MOUTH.1, tall * MOUTH.0);
        (
            Vec3::new(at.x + ahead.x, at.y + ahead.y, at.z + ahead.z),
            face,
        )
    }

    /// Shows the team with lobo claus at `s`. `moves` is 0 while they stand, which they have done for `t` seconds.
    fn show(&mut self, s: f32, moves: f32, t: f32, here: Vec3, time: f64, dt: f32) {
        let Some(place) = &self.place else { return };
        let way = &place.way;
        let pose = |s: f32, side: f32, who: usize| {
            let (at, heading, climbs) = way.at(s);
            let (right, high) = (
                ahead_of(heading - FRAC_PI_2, side, 0.0),
                rises(-s - TOUCH, 0.5) + rises(s - LIFT, 0.5),
            );
            let air = smooth(high / 1.5);
            // on the ground they hop along with their steps, and while they stand they look about
            let step = s / 0.55 + who as f32 * 0.37;
            let runs = moves * (1.0 - air) * smooth(s.abs() / 0.6);
            let idle = (1.0 - moves) * smooth(t);
            let beat = time as f32 * 1.7 + who as f32 * 2.1;
            let floats = air * (ABOVE + (time as f32 * 3.1 + who as f32).sin() * 0.06);
            let hops = (step * PI).sin().powi(2) * 0.09 * runs;
            let limbs = if air > 0.02 {
                Limbs::flies(true)
            } else {
                Limbs {
                    look: (beat * 0.71).sin() * 0.6 * idle,
                    wings: [0.10 + 0.5 * runs; 2],
                    feet: Feet::Stand(hops),
                    steps: step,
                    stride: 0.09 * runs,
                    lift: 0.05 * runs,
                    ..Limbs::default()
                }
            };
            (
                Pose {
                    at: Vec3::new(
                        at.x + right.x,
                        at.y + right.y,
                        at.z + MIDDLE + floats + hops,
                    ),
                    pitch: climbs * 0.8 - 0.3 * air,
                    roll: (step * PI).sin() * 0.16 * runs + beat.sin() * 0.05 * idle,
                    heading: heading + (beat * 0.43).sin() * 0.35 * idle,
                },
                limbs,
            )
        };
        let chest = |at: Vec3| Vec3::new(at.x, at.y, at.z + CHEST);
        // what each row's string runs along
        let mut rows = [const { Vec::new() }; 2];
        if let Some(bird) = &mut self.lobo {
            let (mut now, mut limbs) = pose(s, 0.0, 0);
            self.flies = limbs.beats;
            if moves == 0.0 {
                // first a look back at what holds him, then he pulls at it, harder each time
                let looks = smooth((t - 0.2) / 0.3) * (1.0 - smooth((t - 0.9) / 0.25));
                let pulls = smooth((t - 1.0) / (TUGS - 1.0));
                let tug = ((t - 1.0).max(0.0) * PI * 2.4).sin().powi(2) * pulls;
                let (_, way, _) = way.at(0.0);
                let ahead = ahead_of(way, tug * 0.16, tug * 0.10);
                now = Pose {
                    at: Vec3::new(now.at.x + ahead.x, now.at.y + ahead.y, now.at.z + ahead.z),
                    pitch: -0.35 * tug,
                    roll: ((t - 1.0).max(0.0) * 21.0).sin() * 0.14 * pulls,
                    heading: way + 2.3 * looks,
                };
                // his feet run, and he does not get anywhere
                let runs = smooth((t - 1.0) / 0.4);
                limbs = Limbs {
                    look: 0.5 * looks,
                    wings: [0.1 + 0.9 * tug; 2],
                    feet: Feet::Stand(tug * 0.10),
                    steps: (t - 1.0).max(0.0) * 6.0,
                    stride: 0.08 * runs,
                    lift: 0.05 * runs,
                    ..Limbs::default()
                };
            }
            for row in &mut rows {
                row.push(chest(now.at));
            }
            bird.pose(now, &limbs, dt);
        }
        for (i, bird) in self.team.iter_mut().enumerate() {
            let (back, side) = (
                FIRST + (i / 2) as f32 * PAIR,
                if i % 2 == 0 { BESIDE } else { -BESIDE },
            );
            let shown = pose(s - back, side, i + 1);
            rows[i % 2].push(chest(shown.0.at));
            bird.pose(shown.0, &shown.1, dt);
        }
        self.string(s, &rows, time);
        let Some(place) = &self.place else { return };
        let way = &place.way;
        let Some(sleigh) = self.sleigh else { return };
        let (low, _) = box_of(self.host, SLEIGH).unwrap_or_default();
        // the title keeps it with its bow to the back
        let long = -low.y;
        let back = FIRST + (PAIRS - 1) as f32 * PAIR + LINE + long;
        let (at, heading, climbs) = way.at(s - back);
        sleigh.stand(Vec3::new(at.x, at.y, at.z - low.z), climbs, heading);
        if moves > 0.0 {
            self.ring(Some(at), time);
            let near = self
                .lobo
                .as_ref()
                .or(self.team.first())
                .filter(|_| self.flies)
                .and_then(|bird| bird.root().position());
            if let (Some(voice), Some(near)) =
                (&mut self.voice, near.filter(|_| at.distance(here) < 30.0))
            {
                voice.flap(near, time);
            }
        }
    }

    /// Hangs the strings of lights along both rows, to the bow of the sleigh.
    fn string(&self, s: f32, rows: &[Vec<Vec3>; 2], time: f64) {
        let Some(place) = &self.place else { return };
        let (bow, heading, _) = place.way.at(s - FIRST - (PAIRS - 1) as f32 * PAIR - LINE);
        let mut strings = self.lights.iter();
        for (row, side) in rows.iter().zip([1.0, -1.0]) {
            let mut strings = strings.by_ref().take(PAIRS + 1);
            if let (Some(freed), Some(&first)) = (self.freed, row.first())
                && let Some(loose) = strings.next()
            {
                // the end he was at swings out beside them, and drags along or hangs down in the air
                let t = (time - freed) as f32;
                let swings = smooth(t / 0.7);
                let ground = place.way.at(s - FIRST).0.z;
                let high = (first.z - ground - 0.03).clamp(0.0, LONG * 0.75);
                let sways = (time as f32 * 2.3 + side).sin() * 0.12 * swings;
                let way = heading - side * (0.35 + 2.1 * swings + sways);
                let along = LONG * LONG - high * high;
                let to = ahead_of(way, along.sqrt(), -high * smooth(t / 0.45));
                loose.stretch(
                    first,
                    Vec3::new(first.x + to.x, first.y + to.y, first.z + to.z),
                );
            }
            let end = ahead_of(heading - FRAC_PI_2, side * BOW.1, BOW.0);
            let end = Vec3::new(bow.x + end.x, bow.y + end.y, bow.z + end.z);
            let next = row.iter().skip(1).chain([&end]);
            for ((from, to), string) in row.iter().zip(next).zip(strings) {
                string.stretch(*from, *to);
            }
        }
    }

    /// The harness gives, and he tumbles out of it.
    fn breaks_free(&mut self, here: Vec3, time: f64, dt: f32) -> Option<Lobo> {
        let bird = self.lobo.take()?;
        self.freed = Some(time);
        let (at, heading, _) = self.place.as_ref()?.way.at(0.0);
        let stands = Pose::stands(Vec3::new(at.x, at.y, at.z + MIDDLE), heading);
        // the others still have their bells
        let voice = self.voice.take()?;
        self.voice = Some(voice.another());
        Some(Lobo::breaks_free(
            self.host, bird, voice, stands, here, time, dt,
        ))
    }

    /// One try for a place where a snowman can stand and a sleigh can land: beside the road, or near the player in the wild.
    fn look(&mut self, me: &Player, now: Vec3) -> Option<Place> {
        let me = Animal::new(self.host, me.cells());
        let here = self.home;
        match self.road {
            Road::Sought(first, kind) => {
                if first == 0
                    && self
                        .ground(beside(here, 0.0, 0.0, 1.0), here.z, 4.0)
                        .is_none()
                {
                    // the world is not there yet, or the player has only now been put into it
                    self.home = now;
                    return None;
                }
                // as the seeds of a sunflower lie: all over, from the middle outward
                let far = |i: u32| APART * (i as f32).sqrt();
                let last = first + AT_ONCE;
                let found = (first..last).find_map(|i| {
                    let (at, found) =
                        self.road_at(beside(here, i as f32 * GOLDEN, far(i), 0.0), kind)?;
                    Some((i, at, found))
                });
                self.road = match found {
                    _ if far(first) > if kind == Kind::Lane { ROADS } else { STREETS } => {
                        Road::None
                    }
                    Some((_, at, Kind::Street)) => self
                        .leads(at)
                        .map_or(Road::None, |way| Road::Found(at, way, 0, Kind::Street)),
                    Some((i, at, Kind::Lane)) => match self.lane(at) {
                        Ok(way) => Road::Found(at, way, 0, Kind::Lane),
                        Err(true) => Road::Sought(i + 1, Kind::Street),
                        Err(false) => Road::Sought(i + 1, kind),
                    },
                    None => Road::Sought(last, kind),
                };
                None
            }
            Road::Found(at, way, tried, kind) => {
                self.road = if tried + 1 < STEPS * 2 {
                    Road::Found(at, way, tried + 1, kind)
                } else if kind == Kind::Lane {
                    Road::Sought(1, Kind::Street)
                } else {
                    Road::None
                };
                // here first, then farther and farther both ways; on the player's side of the road, then across
                let i = (tried / 2).div_ceil(2) as f32;
                let along = i * ALONG * if tried / 2 % 2 == 0 { 1.0 } else { -1.0 };
                let on = self.ground(beside(at, way, along, 3.0), at.z, 3.0)?;
                let left = around(toward(on, here) - way) > 0.0;
                let side = if left == (tried % 2 == 0) { 1.0 } else { -1.0 };
                self.by_the_road(on, way + side * FRAC_PI_2, kind, me)
            }
            Road::None => self.look_around(me),
        }
    }

    /// The road there, on the ground or somewhat above the player. It only counts as one at its own height.
    fn road_at(&self, at: Vec3, kind: Kind) -> Option<(Vec3, Kind)> {
        [3.0, 15.0].into_iter().find_map(|up| {
            let z = Game(self.host).ground_below(Vec3::new(at.x, at.y, at.z + up))?;
            let at = Vec3::new(at.x, at.y, z);
            if self.on_road(at) {
                Some((at, Kind::Street))
            } else {
                (kind == Kind::Lane && self.on_asphalt(at)).then_some((at, Kind::Lane))
            }
        })
    }

    /// Where a lane leads there: the way in which its asphalt goes on for longest. If it is none, whether it is too wide.
    fn lane(&self, at: Vec3) -> Result<f32, bool> {
        const STEP: f32 = 0.8;
        const WAYS: usize = 12;
        let run = |way: f32| {
            let mut z = at.z;
            (1..25)
                .take_while(|i| {
                    let next = beside(at, way, *i as f32 * STEP, 0.0);
                    Game(self.host)
                        .ground_below(Vec3::new(next.x, next.y, z + 1.0))
                        .is_some_and(|low| {
                            z = low;
                            self.on_asphalt(Vec3::new(next.x, next.y, low))
                        })
                })
                .count() as f32
                * STEP
        };
        let mut all = [0.0; WAYS];
        for (i, long) in all.iter_mut().enumerate() {
            let way = i as f32 / WAYS as f32 * PI;
            *long = run(way) + run(way + PI);
        }
        let longest = (0..WAYS)
            .max_by(|a, b| all[*a].total_cmp(&all[*b]))
            .unwrap_or(0);
        if all[(longest + WAYS / 2) % WAYS] > NARROW {
            Err(true)
        } else if all[longest] < LONG_ENOUGH {
            Err(false)
        } else {
            Ok(longest as f32 / WAYS as f32 * PI)
        }
    }

    /// Where the road leads there.
    fn leads(&self, at: Vec3) -> Option<f32> {
        #[repr(C, align(16))]
        struct Answer([f32; 4]);
        let (mut node, mut way) = (Answer([0.0; 4]), 0.0f32);
        // SAFETY: on the script thread; a place, room for the 16 bytes of the node's own and for its heading, and which
        // nodes count: all.
        unsafe {
            self.host.natives().call::<1>(
                NODE,
                &[
                    u64::from(at.x.to_bits()) | u64::from(at.y.to_bits()) << 32,
                    at.z.to_bits().into(),
                    &raw mut node as u64,
                    &raw mut way as u64,
                    1,
                ],
            )
        }
        .filter(|[yes]| yes & 0xFF != 0 && way.is_finite())
        .map(|_| way)
    }

    /// A place at the edge of the road, that way from a place on it.
    fn by_the_road(&mut self, on: Vec3, way: f32, kind: Kind, me: Animal) -> Option<Place> {
        const STEP: f32 = 0.4;
        let street = |far: f32| self.on_road(beside(on, way, far, 0.0));
        let road = |far: f32| match kind {
            Kind::Street => street(far),
            Kind::Lane => self.on_asphalt(beside(on, way, far, 0.0)),
        };
        // where a lane ends in a street it leads another way
        if !road(0.0) || kind == Kind::Lane && street(0.0) {
            return None;
        }
        // to its edge, and not onto the strip between two halves of it
        let edge = (1..60).map(|i| i as f32 * STEP).find(|far| !road(*far))?;
        if (1..16).any(|i| road(edge + i as f32 * STEP)) {
            return None;
        }
        let snowman = self.ground(beside(on, way, edge + EDGE, 2.0), on.z, 3.0)?;
        if flat(snowman, self.home) < CLOSEST {
            return None;
        }
        // a lane may go on under a house or into a garage
        if kind == Kind::Lane && (self.is_covered(on, me) || self.is_covered(snowman, me)) {
            return None;
        }
        if self.is_cramped(snowman, me) {
            return None;
        }
        let line = self.landing(snowman, way, me, Choice::Any)?;
        Some(Place {
            snowman,
            looks: Some(way + PI),
            way: line,
        })
    }

    /// Whether there is a roof over a place or close to it.
    fn is_covered(&self, at: Vec3, me: Animal) -> bool {
        (0..6).any(|i| {
            let by = beside(at, i as f32 / 6.0 * TAU, OPEN, 1.0);
            wall_between(self.host, by, beside(by, 0.0, 0.0, 25.0), me)
        })
    }

    /// Whether something is above him, or too near to him.
    fn is_cramped(&self, snowman: Vec3, me: Animal) -> bool {
        let blocked = |a: Vec3, b: Vec3| wall_between(self.host, a, b, me);
        blocked(
            beside(snowman, 0.0, 0.0, 0.4),
            beside(snowman, 0.0, 0.0, 25.0),
        ) || (0..3).any(|i| {
            let way = i as f32 / 3.0 * PI;
            blocked(
                beside(snowman, way, -0.8, 0.7),
                beside(snowman, way, 0.8, 0.7),
            )
        })
    }

    /// A place somewhere around the player.
    fn look_around(&mut self, me: Animal) -> Option<Place> {
        let here = self.home;
        let all = RINGS * DIRECTIONS;
        let nth = self.wild;
        self.wild += 1;
        let one = nth % all;
        // first the best places, then good ones, then any, and only then farther away
        let round = nth / all % 9;
        let choice = [Choice::Best, Choice::Good, Choice::Any][(round % 3) as usize];
        let picky = choice != Choice::Any;
        let way = (one % DIRECTIONS) as f32 / DIRECTIONS as f32 * TAU;
        let far = FROM + (one / DIRECTIONS + round / 3 * RINGS) as f32 * FARTHER;
        let snowman = self.ground(beside(here, way, far, 2.0), here.z - 1.0, 4.0)?;
        // a crossing counts as no road itself
        if self.on_road(snowman)
            || picky
                && (0..4).any(|i| self.on_road(beside(snowman, i as f32 * FRAC_PI_2, 5.0, 0.0)))
        {
            return None;
        }
        if self.is_cramped(snowman, me) {
            return None;
        }
        let line = self.landing(snowman, way, me, choice)?;
        Some(Place {
            snowman,
            looks: None,
            way: line,
        })
    }

    /// A way for the sleigh to land behind the snowman, for somebody who looks at him that way. Unless any
    /// will do it has room on all sides, and comes out of the sky before their eyes.
    fn landing(&self, snowman: Vec3, way: f32, me: Animal, choice: Choice) -> Option<Way> {
        let picky = choice != Choice::Any;
        let host = self.host;
        let blocked = |a: Vec3, b: Vec3| wall_between(host, a, b, me);
        for i in 0..if picky { 3 } else { 8 } {
            // farther and farther round
            let turned = (i + 1) / 2 * if i % 2 == 0 { 1 } else { -1 };
            let away = way + turned as f32 * PI / 4.0;
            let Some(middle) = self.ground(beside(snowman, away, BEHIND, 2.0), snowman.z, 1.2)
            else {
                continue;
            };
            if blocked(
                beside(snowman, away, 0.9, 1.1),
                beside(middle, 0.0, 0.0, 1.1),
            ) {
                continue;
            }
            for side in [1.0f32, -1.0] {
                let heading = away + side * FRAC_PI_2;
                // the middle of the team is behind the snowman
                let stop = beside(middle, heading, 3.5, 0.0);
                let flat = Way::new(stop, heading, side, STEEP[0]);
                let Some(ground) = self.strip(&flat, middle.z, choice) else {
                    continue;
                };
                // the sleigh is wide, and higher than they are
                let wide = if picky { 1.8 } else { 0.9 };
                let first = -(TOUCH as i32) - 2;
                let roomy = (first..=5).step_by(3).all(|s| {
                    let (at, looks, _) = flat.at(s as f32);
                    let at = Vec3::new(at.x, at.y, ground[(s - first) as usize] + 1.0);
                    !blocked(
                        beside(at, looks - FRAC_PI_2, -wide, 0.0),
                        beside(at, looks - FRAC_PI_2, wide, 0.3),
                    ) && !blocked(at, beside(at, 0.0, 0.0, 3.0))
                });
                if !roomy {
                    continue;
                }
                for steep in STEEP {
                    // out of the sky behind him, or from the player's side where only that way is free
                    let curves = [side, -side];
                    for &curve in &curves[..if picky { 1 } else { 2 }] {
                        let mut line = Way::new(stop, heading, curve, steep);
                        line.lie(first, &ground);
                        let over = |s: i32, up: f32| beside(line.at(s as f32).0, 0.0, 0.0, up);
                        let clear = |from: i32, to: i32, step: usize| {
                            // what lies on the ground is in their way too
                            let low = if choice == Choice::Best && step < 9 {
                                0.35
                            } else {
                                1.0
                            };
                            (from..to).step_by(step).all(|s| {
                                let to = s + step as i32;
                                !blocked(over(s, 1.0), over(to, 1.0))
                                    && (low == 1.0 || !blocked(over(s, low), over(to, low)))
                            })
                        };
                        if clear(first, 5, 8) && clear(5, 145, 14) && clear(first - 140, first, 14)
                        {
                            return Some(line);
                        }
                    }
                }
            }
        }
        None
    }

    /// The ground along the part of the way that they run, if it is even enough and wide enough.
    fn strip(&self, line: &Way, level: f32, choice: Choice) -> Option<Vec<f32>> {
        let first = -(TOUCH as i32) - 2;
        let mut last = None;
        let mut all = Vec::new();
        for s in first..=5 {
            let (at, heading, _) = line.at(s as f32);
            let mut highest = f32::MIN;
            let sides: &[f32] = if s % 3 == 0 {
                &[0.0, -0.9, 0.9]
            } else {
                &[0.0]
            };
            for side in sides {
                let by = ahead_of(heading - FRAC_PI_2, *side, 0.0);
                let from = Vec3::new(at.x + by.x, at.y + by.y, last.unwrap_or(level) + 1.2);
                let z = self
                    .ground(
                        from,
                        last.unwrap_or(level),
                        if choice == Choice::Best { 0.25 } else { 0.45 },
                    )?
                    .z;
                highest = highest.max(z);
            }
            if s % 4 == 0 && choice != Choice::Any && self.on_road(Vec3::new(at.x, at.y, highest)) {
                return None;
            }
            last = Some(highest);
            all.push(highest);
        }
        Some(all)
    }

    /// Dry ground below a place, no more than `within` from this height.
    fn ground(&self, from: Vec3, level: f32, within: f32) -> Option<Vec3> {
        let z = Game(self.host).ground_below(from)?;
        let at = Vec3::new(from.x, from.y, z);
        ((z - level).abs() < within && !self.under_water(at)).then_some(at)
    }

    fn under_water(&self, at: Vec3) -> bool {
        animal::water(self.host, at).is_some_and(|high| high > at.z - 0.05)
    }

    /// Whether the ground there is what roads are made of.
    fn on_asphalt(&self, at: Vec3) -> bool {
        let (mut z, mut made_of, mut more) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        // SAFETY: on the script thread; a place somewhat above the ground, what to look for: the ground itself, and room
        // for all three answers.
        unsafe {
            self.host.natives().call::<1>(
                MADE_OF,
                &[
                    u64::from(at.x.to_bits()) | u64::from(at.y.to_bits()) << 32,
                    (at.z + 1.0).to_bits().into(),
                    1,
                    0,
                    z.as_mut_ptr() as u64,
                    made_of.as_mut_ptr() as u64,
                    more.as_mut_ptr() as u64,
                ],
            )
        }
        .is_some_and(|[yes]| yes & 0xFF != 0)
            && ASPHALT.contains(&(made_of[0] as u32))
    }

    fn on_road(&self, at: Vec3) -> bool {
        // SAFETY: as above; a place, and no vehicle.
        unsafe {
            self.host.natives().call::<1>(
                ON_ROAD,
                &[
                    u64::from(at.x.to_bits()) | u64::from(at.y.to_bits()) << 32,
                    at.z.to_bits().into(),
                    0,
                    0,
                ],
            )
        }
        .is_some_and(|[yes]| yes & 0xFF != 0)
    }
}

/// So far from a place in a direction, and so far up.
fn beside(from: Vec3, way: f32, by: f32, up: f32) -> Vec3 {
    let ahead = ahead_of(way, by, up);
    Vec3::new(from.x + ahead.x, from.y + ahead.y, from.z + ahead.z)
}

/// Stands the snowman in his place.
fn set_down(host: Host, thing: Animal, place: &Place, here: Vec3) {
    let at = place.snowman;
    // the title keeps him with his face to the back
    let heading = place.looks.unwrap_or_else(|| toward(at, here)) + PI;
    let low = box_of(host, SNOWMAN).map_or(0.0, |(low, _)| low.z);
    thing.stand_thing(Vec3::new(at.x, at.y, at.z - low), heading);
}

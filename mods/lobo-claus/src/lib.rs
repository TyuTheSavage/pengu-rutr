//! lobo claus, a penguin in a Santa hat: he stays near the player, dances when patted and can be shot like a basketball.

mod animal;
mod arrival;
mod body;
mod buttons;
mod figure;
mod flight;
mod lobo;
mod looks;
mod prompts;
mod ride;
mod season;
mod sound;
mod spawn;
mod title;
mod waddle;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pengvin_mod::config::ConfigId;
use pengvin_mod::input::Pad;
use pengvin_mod::overlay::Overlay;
use pengvin_mod::phone::PhoneState;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

use animal::Animal;
use arrival::{Arrival, LIGHTS, SLEIGH, SNOWMAN};
use buttons::{Buttons, GIFT, HELD, Wish, quiet_feet, quiet_fists};
use figure::Figure;
use lobo::Lobo;
use prompts::Prompts;
use sound::Voice;
use spawn::{Order, Spawner};
use title::{Game, Player, Vec3};

/// `prop_am_dogcookie_snack_01a`: one for each of them.
pub const COOKIE: u64 = 0xC20A_6145_0760_97B7;

struct LoboClaus {
    host: Host,
    looks: Mutex<Option<looks::Looks>>,
    lobo: ConfigId,
    spawner: Arc<Spawner>,
    buttons: Arc<Buttons>,
    /// How far the throw is wound up, from 0 to 1. Below that no bar is on the screen.
    power: AtomicU32,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    time: f64,
    lobo: Pet,
    /// The team that brought him, until it is out of sight.
    team: Option<Box<Arrival>>,
    /// The player shared a cookie with the snowman: he is theirs, until a save is loaded.
    got: bool,
    /// How long the snowman has been standing there, and whether he has gone since.
    waited: f32,
    missed: bool,
    /// Where the player came into the world.
    home: Vec3,
    /// His time of the year is over.
    over: bool,
    /// The title loads.
    loads: bool,
    prompts: Option<Prompts>,
    /// The pieces of him that are there, while he is made without the sleigh.
    pieces: Vec<(u64, Animal)>,
    next: f64,
    /// Until when the world is left to settle after the player was away.
    settles: f64,
    /// Time and wishes he has not lived yet.
    owed: f32,
    wish: Wish,
}

/// How long it takes until he is asked for again when the title did not make him.
const AGAIN: f64 = 20.0;

/// How long a snowman stands there before he fades, in seconds.
const PATIENCE: f32 = 180.0;

/// How long after a load nothing is asked for, in seconds.
const SETTLES: f64 = 3.0;

#[derive(Default)]
enum Pet {
    #[default]
    None,
    Ordered(f64),
    Coming(Box<Arrival>),
    Here(Box<Lobo>),
}

unsafe extern "C" fn each_thread(user: usize, _thread: usize, _frame: u32) -> bool {
    // SAFETY: the spawner that `register` handed over, which the mod keeps until it has shut down.
    let spawner = unsafe { &*(user as *const Spawner) };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| spawner.look())).unwrap_or(false)
}

impl NativeMod for LoboClaus {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_MOUSE_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        let lobo = host
            .config()
            .register_bool(
                "lobo",
                "lobo claus",
                "They say a snowman near you would do anything for a cookie.",
                true,
                None,
                0,
            )
            .ok_or("PengVIn did not take the setting")?;
        let spawner = Arc::new(Spawner::new(host)?);
        let over = season::is_over();

        let buttons = Arc::new(Buttons::default());
        Ok(Self {
            host,
            looks: Mutex::new(if over {
                None
            } else {
                Some(looks::Looks::lay_out(host)?)
            }),
            lobo,
            spawner,
            buttons,
            power: AtomicU32::new((-1f32).to_bits()),
            state: Mutex::new(State {
                over,
                ..State::default()
            }),
        })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        // SAFETY: the spawner lives as long as the mod, and PengVIn drops the observer when the mod stops.
        unsafe {
            host.memory_ext()
                .register_script_observer(each_thread, Arc::as_ptr(&self.spawner) as usize)
        }
        .map(|_| ())
        .ok_or_else(|| "PengVIn did not let the mod see the title's scripts".into())
    }

    fn tick(&self, _frame: u32, dt: f64, player_ready: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *state;
        state.time += dt.min(0.1);
        if self.leaving() {
            // the player still seems to be there, but what is asked for now would end the title
            self.spawner.let_go();
            self.begin_anew(state);
        }
        state.loads |= self.loads();
        let wish = self.buttons.wish();
        self.dress();
        let game = Game(self.host);
        let Some(me) = game
            .player()
            .filter(|_| player_ready && !game.is_switching_character() && !self.paused())
        else {
            self.buttons.allow(0);
            self.power.store((-1f32).to_bits(), Ordering::Relaxed);
            if let Some(prompts) = &mut state.prompts {
                prompts.show(0, false);
            }
            if player_ready {
                // only the menu, or the other character's turn
                self.spawner.present(true);
            } else {
                self.begin_anew(state);
            }
            if let Pet::Here(lobo) = &mut state.lobo {
                lobo.voice.hush();
                lobo.voice.fade(dt.min(0.1) as f32);
            }
            if let Pet::Coming(arrival) = &mut state.lobo {
                arrival.hush(dt.min(0.1) as f32);
            }
            return;
        };
        let Some(here) = me.position() else { return };
        if std::mem::take(&mut state.loads) || state.home == Vec3::default() {
            // another life: he has to be found again
            state.got = false;
            (state.waited, state.missed) = (0.0, false);
            state.home = here;
            state.team = None;
            if let Pet::Here(lobo) = std::mem::take(&mut state.lobo) {
                lobo.leave(&me);
            }
        }
        if !self.spawner.present(false) {
            // no word from the title for a while: a save was loaded, perhaps
            self.begin_anew(state);
            self.spawner.present(false);
        }
        self.arrivals(state);
        // the title may ask twice for one picture: nothing has moved in between
        state.owed += dt.min(0.1) as f32;
        state.wish.add(wish);
        if state.owed > 0.002 {
            let (dt, wish) = (
                std::mem::take(&mut state.owed),
                std::mem::take(&mut state.wish),
            );
            self.pet(state, &me, here, wish, dt);
        }
        let power = match &state.lobo {
            Pet::Here(lobo) => lobo.power(),
            _ => None,
        };
        self.power
            .store(power.unwrap_or(-1.0).to_bits(), Ordering::Relaxed);
        // with the phone out its buttons are the phone's, and in a scene they are the scene's
        let his =
            self.host.phone().state().flags & PhoneState::HOME == 0 && !animal::is_scene(self.host);
        let (can, says, still) = match &state.lobo {
            Pet::Here(lobo) if his => (lobo.can(), lobo.prompts(), lobo.needs_the_player_still()),
            Pet::Coming(arrival) if his => {
                let takes = u8::from(arrival.takes_a_cookie());
                (
                    takes * GIFT,
                    takes * prompts::SHARE,
                    arrival.needs_the_player_still(),
                )
            }
            _ => (0, 0, false),
        };
        self.buttons.allow(can);
        state
            .prompts
            .get_or_insert_with(|| Prompts::new(self.host))
            .show(says, self.buttons.on_pad());
        if can & HELD != 0 {
            quiet_fists(self.host);
        }
        if still {
            quiet_feet(self.host);
        }
        if state.time >= state.next {
            state.next = state.time + 0.5;
            // nobody sees him vanish, and whatever he does he does to the end
            state.over |= season::is_over()
                && match &state.lobo {
                    Pet::Here(lobo) => state.team.is_none() && lobo.is_unseen(),
                    Pet::Coming(arrival) => arrival.is_unseen(here),
                    _ => true,
                };
        }
    }

    fn on_key(&self, key: u8, down: bool, repeats: u16, _modifiers: u8) -> bool {
        self.buttons.key(key, down, repeats)
    }

    fn on_mouse(&self, buttons: u8, dx: i32, dy: i32, _wheel: i32) -> bool {
        self.buttons.mouse(buttons, dx.abs() + dy.abs());
        false
    }

    fn on_gamepad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        self.buttons.pad(slot, connected, pad)
    }

    fn overlay(&self, screen: &Overlay) {
        let power = f32::from_bits(self.power.load(Ordering::Relaxed));
        if power >= 0.0 {
            bar(screen, power);
        }
    }
}

/// The power of the throw: a candy cane that fills up.
fn bar(screen: &Overlay, power: f32) {
    let (w, h) = (screen.height * 0.26, screen.height * 0.016);
    let (x, y) = ((screen.width - w) / 2.0, screen.height * 0.86);
    let edge = h * 0.28;
    screen.rect(
        x - edge,
        y - edge,
        w + edge * 2.0,
        h + edge * 2.0,
        [0.0, 0.0, 0.0, 0.55],
        h,
    );
    let long = (w * power).max(h);
    screen.rect(x, y, long, h, [0.83, 0.09, 0.13, 1.0], h / 2.0);
    // the stripes end where the bar's round end begins
    screen.push_clip(x + h * 0.4, y, (long - h * 0.8).max(0.0), h);
    let step = h * 1.5;
    let mut at = x - h;
    while at < x + long + h {
        screen.line(
            at,
            y + h * 1.2,
            at + h * 1.2,
            y - h * 0.2,
            [1.0, 1.0, 1.0, 0.95],
            h * 0.42,
        );
        at += step;
    }
    screen.pop_clip();
}

impl LoboClaus {
    /// Hands his looks to the title as soon as it takes them.
    fn dress(&self) {
        let mut looks = self.looks.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(done) = looks.as_ref().and_then(looks::Looks::hand_over) {
            *looks = None;
            if let Err(why) = done {
                self.host.log(LogLevel::Warn, &format!("no looks: {why}"));
            }
        }
    }

    /// The player was away. What is on its way belongs to a world that may be gone.
    fn begin_anew(&self, state: &mut State) {
        self.spawner.forget();
        state.settles = state.time + SETTLES;
        if let Pet::Coming(arrival) = &mut state.lobo {
            arrival.remove();
            state.lobo = Pet::None;
        } else if let Pet::Ordered(_) = state.lobo {
            state.lobo = Pet::None;
        }
        for (_, piece) in state.pieces.drain(..) {
            piece.remove_thing();
        }
        if let Some(team) = &mut state.team {
            team.remove();
            state.team = None;
        }
    }

    /// Takes over what the title has finished.
    fn arrivals(&self, state: &mut State) {
        for (model, animal) in self.spawner.finished() {
            if let Pet::Coming(arrival) = &mut state.lobo {
                if let Err(why) = &animal {
                    self.host
                        .log(LogLevel::Warn, &format!("no {model:#x}: {why}"));
                }
                if arrival.gets(model, animal.as_ref().ok().copied()) {
                    continue;
                }
            }
            if [COOKIE, LIGHTS, SLEIGH, SNOWMAN].contains(&model) {
                match (animal, &mut state.lobo) {
                    (Ok(id), Pet::Here(lobo)) if model == COOKIE => {
                        lobo.gets(Animal::new(self.host, id));
                    }
                    (Ok(id), _) => Animal::new(self.host, id).remove_thing(),
                    (Err(why), _) => self
                        .host
                        .log(LogLevel::Warn, &format!("no {model:#x}: {why}")),
                }
                continue;
            }
            match (animal, &state.lobo) {
                (Ok(id), Pet::Ordered(_)) => {
                    state.pieces.push((model, Animal::new(self.host, id)));
                    if let Some(figure) = Figure::build(&mut state.pieces, true) {
                        self.host.log(LogLevel::Info, "lobo claus is here");
                        // he shows himself when he comes flying in
                        state.lobo = Pet::Here(Box::new(Lobo::new(
                            self.host,
                            figure,
                            Voice::new(self.host),
                        )));
                    }
                }
                (Ok(id), _) => Animal::new(self.host, id).remove_thing(),
                (Err(why), ordered) => {
                    self.host
                        .log(LogLevel::Warn, &format!("no lobo claus: {why}"));
                    if let Pet::Ordered(_) = ordered {
                        self.begin_anew(state);
                        state.settles = state.time + AGAIN;
                    }
                }
            }
        }
    }

    /// lobo claus's part.
    fn pet(&self, state: &mut State, me: &Player, here: Vec3, wish: Wish, dt: f32) {
        let time = state.time;
        if !self.host.config().get_bool(self.lobo) || state.over {
            match std::mem::take(&mut state.lobo) {
                Pet::Here(lobo) => lobo.leave(me),
                Pet::Coming(mut arrival) => arrival.remove(),
                Pet::Ordered(_) => self.begin_anew(state),
                Pet::None => {}
            }
            if let Some(mut team) = state.team.take() {
                team.remove();
            }
            return;
        }
        if let Some(team) = &mut state.team {
            team.live(me, here, false, time, dt);
            if team.is_over() {
                team.remove();
                state.team = None;
            }
        }
        match &mut state.lobo {
            Pet::Here(lobo) if lobo.body.figure.exists() => {
                lobo.live(me, here, wish, time, dt);
                let models = std::mem::take(&mut lobo.orders);
                self.order(&models, here);
            }
            Pet::Here(_) => {
                if let Pet::Here(lobo) = std::mem::take(&mut state.lobo) {
                    lobo.leave(me);
                }
            }
            Pet::Coming(arrival) if arrival.is_faded() => {
                arrival.remove();
                state.lobo = Pet::None;
            }
            Pet::Coming(arrival) => {
                if arrival.waits() {
                    state.waited += dt;
                    if state.waited > PATIENCE {
                        state.missed = true;
                        arrival.fade();
                    }
                }
                let (models, free) = arrival.live(me, here, wish.share, time, dt);
                self.order(&models, here);
                if let Some(lobo) = free {
                    let coming = std::mem::replace(&mut state.lobo, Pet::Here(Box::new(lobo)));
                    if let Pet::Coming(arrival) = coming {
                        state.team = Some(arrival);
                    }
                    state.got = true;
                } else if arrival.lost_him() {
                    // the cookie was given: he comes by himself then
                    if let Pet::Coming(arrival) = std::mem::take(&mut state.lobo) {
                        state.team = Some(arrival);
                    }
                    state.got = true;
                }
            }
            Pet::Ordered(since) if time - *since > 45.0 => self.begin_anew(state),
            Pet::Ordered(_) => {}
            Pet::None if time < state.settles => {}
            Pet::None if state.missed => {}
            Pet::None if !state.got => {
                state.lobo = Pet::Coming(Box::new(Arrival::new(
                    self.host,
                    Voice::new(self.host),
                    state.home,
                )));
            }
            // the title took him away, on a mission perhaps: he just comes back
            Pet::None => {
                if me.is_on_foot() {
                    self.order(&figure::LOBO, here);
                    state.lobo = Pet::Ordered(time);
                }
            }
        }
    }

    /// Has these made, under the ground until they are needed.
    fn order(&self, models: &[u64], here: Vec3) {
        for &model in models {
            self.spawner.order(Order {
                model,
                at: Vec3::new(here.x, here.y, here.z - 40.0),
            });
        }
    }

    /// Whether the title is on its way out of this world: the screen goes black, or the loading screen is up.
    fn leaving(&self) -> bool {
        [
            0x1847_72FF_FD0C_6410,
            0x20D0_07B8_0AB8_D37F,
            0x6F9A_64F3_8E2B_40A7,
        ]
        .into_iter()
        // SAFETY: on the script thread; no arguments, and a yes or no.
        .any(|native| {
            unsafe { self.host.natives().call::<1>(native, &[]) }
                .is_some_and(|[yes]| yes & 0xFF != 0)
        })
    }

    /// Whether the loading screen is up.
    fn loads(&self) -> bool {
        // SAFETY: as above.
        unsafe { self.host.natives().call::<1>(0x6F9A_64F3_8E2B_40A7, &[]) }
            .is_some_and(|[yes]| yes & 0xFF != 0)
    }

    /// Whether the pause menu is open: the title's scripts go on behind it.
    fn paused(&self) -> bool {
        // SAFETY: on the script thread; no arguments, and more than 0 while paused.
        unsafe { self.host.natives().call::<1>(0x720E_1FEE_B8C2_F549, &[]) }
            .is_some_and(|[flags]| flags as i32 > 0)
    }
}

declare_mod!(LoboClaus);

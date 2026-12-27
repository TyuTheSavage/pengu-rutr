//! A scene: a short file of steps run once the world is up (go to a place, set the clock and the weather,
//! wait, take a named shot), after which the route ends. A visual bug becomes a file anyone reruns to see the
//! same view before and after a fix. The grammar is at the top of `config/scenes/downtown.txt`.
//!
//! A shot is asked here on the script tick and taken by the presenter on the next frame it shows
//! (`pengvin-gpu`'s `shot`), which writes the file and then says so; the scene waits for that before its next
//! step, so a step after a shot never runs before the picture exists.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::hold::Hold;
use super::tour::{self, AFTER_TICKS, Machine, Ready, Stop};
use super::{End, World, stamp};

/// A shot not written in this long loses the run: the presenter stopped presenting, or the read never came back.
const SHOT_MOST_MS: u128 = 30_000;

const TAKE_MOST_MS: u128 = 600_000;

const SOON_TICKS: u32 = 60;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    Go(Stop),
    Clock(u32, u32),
    Weather(String),
    Wait(u128),
    Shot(String),
    Freeze(bool),
    Empty(bool),
    Population(bool),
    HidePlayer(bool),
    Task(u32),
    Take(String, u32),
    Soon,
}

fn word_name(word: &str) -> bool {
    !word.is_empty() && !word.starts_with('.') && word.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn step(words: &[&str]) -> Result<Step, String> {
    let (&verb, rest) = words.split_first().ok_or("no step")?;
    let one = |what: &str| match rest {
        [word] => Ok(*word),
        _ => Err(format!("`{verb}` takes {what}, got {} words", rest.len())),
    };
    match verb {
        "go" => {
            if !(4..=5).contains(&rest.len()) {
                return Err(format!("`go` takes NAME X Y Z [HEADING|-], got {} words", rest.len()));
            }
            tour::stop(rest[0], &rest[1..], Some(0)).map(Step::Go)
        }
        "clock" => {
            let text = one("H:MM")?;
            let (h, m) = text.split_once(':').unwrap_or((text, "0"));
            match (h.parse::<u32>(), m.parse::<u32>()) {
                (Ok(h), Ok(m)) if h < 24 && m < 60 => Ok(Step::Clock(h, m)),
                _ => Err(format!("clock `{text}` is not H:MM from 0:00 to 23:59")),
            }
        }
        "weather" => {
            let name = one("a weather's name")?;
            if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(format!("weather `{name}` is not a name"));
            }
            Ok(Step::Weather(name.to_ascii_lowercase()))
        }
        "wait" => {
            let seconds = tour::number(one("SECONDS")?, "seconds")?;
            if !(0.0..=3600.0).contains(&seconds) {
                return Err(format!("wait {seconds}: want 0 to 3600 seconds"));
            }
            Ok(Step::Wait((f64::from(seconds) * 1000.0).round() as u128))
        }
        "shot" => {
            let name = one("NAME")?;
            if !word_name(name) {
                return Err(format!("shot `{name}`: a name is letters, digits, `_`, `-` and `.`, not first"));
            }
            Ok(Step::Shot(name.into()))
        }
        "take" => {
            let (name, amount) = match rest {
                [name] => (*name, "1"),
                [name, amount] => (*name, *amount),
                _ => return Err(format!("`take` takes NAME [AMOUNT], got {} words", rest.len())),
            };
            if !word_name(name) {
                return Err(format!("take `{name}`: a name is letters, digits, `_`, `-` and `.`, not first"));
            }
            let amount = amount.parse().map_err(|_| format!("take {name}: `{amount}` is not a whole number"))?;
            Ok(Step::Take(name.into(), amount))
        }
        "soon" => rest.is_empty().then_some(Step::Soon).ok_or_else(|| "`soon` takes nothing".into()),
        "freeze" => match rest {
            [] | ["on"] => Ok(Step::Freeze(true)),
            ["off"] => Ok(Step::Freeze(false)),
            _ => Err("`freeze` takes nothing, on or off".into()),
        },
        "player" => match rest {
            ["hide"] => Ok(Step::HidePlayer(true)),
            ["show"] => Ok(Step::HidePlayer(false)),
            _ => Err("`player` takes hide or show".into()),
        },
        "population" => match rest {
            ["on"] => Ok(Step::Population(true)),
            ["off"] => Ok(Step::Population(false)),
            _ => Err("`population` takes on or off".into()),
        },
        "task" => one("NUMBER")?.parse().map(Step::Task).map_err(|why| format!("`task`: {why}")),
        "empty" => match rest {
            [] | ["on"] => Ok(Step::Empty(true)),
            ["off"] => Ok(Step::Empty(false)),
            _ => Err("`empty` takes nothing, on or off".into()),
        },
        _ => Err(format!("`{verb}` is not a step: soon, go, clock, weather, wait, shot, task, take, freeze, empty, population or player")),
    }
}

pub(crate) fn parse(text: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut names = std::collections::HashSet::new();
    for (n, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let at = |e: String| format!("line {}: {e}", n + 1);
        let step = step(&words).map_err(at)?;
        if let Step::Shot(name) = &step
            && !names.insert(name.clone())
        {
            return Err(at(format!("a second shot named `{name}`")));
        }
        steps.push(step);
    }
    if steps.is_empty() {
        return Err("no steps".into());
    }
    Ok(steps)
}

#[derive(Debug, Default)]
enum Asked {
    #[default]
    Idle,
    Wanted(PathBuf),
    /// The presenter has it; the number is this taking's turn, which its answer must carry.
    Taking(u64),
    Taken(Result<PathBuf, String>),
}

/// The hand-over of a shot between who asks (the script tick, or the title's own screenshot call) and the
/// presenter, which takes it.
#[derive(Debug, Default)]
pub struct Shots {
    asked: Mutex<Asked>,
    /// Told at each shot taken, for an asker that waits.
    taken: Condvar,
    /// Shots handed to the presenter so far: each taking's turn, so no two share one.
    turns: AtomicU64,
}

impl Shots {
    pub const fn new() -> Self {
        Self { asked: Mutex::new(Asked::Idle), taken: Condvar::new(), turns: AtomicU64::new(0) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Asked> {
        self.asked.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn ask(&self, path: PathBuf) {
        *self.lock() = Asked::Wanted(path);
    }

    /// Asks for a shot at `path` and waits until the presenter has written it, `most` at the longest. Never
    /// from the presenter's own thread: it would wait for itself. A shot not taken in time is given up, so
    /// one that ends later answers nobody.
    pub fn ask_and_wait(&self, path: PathBuf, most: Duration) -> Result<PathBuf, String> {
        let mut asked = self.lock();
        if !matches!(*asked, Asked::Idle) {
            return Err("another shot is being taken".into());
        }
        *asked = Asked::Wanted(path);
        let (mut asked, _) = self
            .taken
            .wait_timeout_while(asked, most, |asked| !matches!(asked, Asked::Taken(_)))
            .unwrap_or_else(|e| e.into_inner());
        match std::mem::take(&mut *asked) {
            Asked::Taken(result) => result,
            _ => Err(format!("no frame was shown and written in {} ms", most.as_millis())),
        }
    }

    /// For the presenter: the file the frame it shows now goes to, once for each shot asked, and the turn
    /// to answer it with.
    pub fn wanted(&self) -> Option<(u64, PathBuf)> {
        let mut asked = self.lock();
        match std::mem::take(&mut *asked) {
            Asked::Wanted(path) => {
                let turn = self.turns.fetch_add(1, Ordering::Relaxed);
                *asked = Asked::Taking(turn);
                Some((turn, path))
            }
            other => {
                *asked = other;
                None
            }
        }
    }

    /// For the presenter: the shot it took at `turn` is written to `path`, or why not. A shot given up
    /// answers nobody, even when another is being taken by then.
    pub fn taken(&self, turn: u64, result: Result<PathBuf, String>) {
        let mut asked = self.lock();
        if matches!(*asked, Asked::Taking(taking) if taking == turn) {
            *asked = Asked::Taken(result);
            self.taken.notify_all();
        }
    }

    fn result(&self) -> Option<Result<PathBuf, String>> {
        let mut asked = self.lock();
        match std::mem::take(&mut *asked) {
            Asked::Taken(result) => Some(result),
            other => {
                *asked = other;
                None
            }
        }
    }
}

/// The run's shots, asked by the scene and taken by the presenter.
pub static SHOTS: Shots = Shots::new();

/// The title's own screenshots (its photo mode), asked by its capture call and taken by the presenter. Apart
/// from `SHOTS`, so a scene and the title never collect each other's picture.
pub static PHOTOS: Shots = Shots::new();

pub static MARKS: Marks = Marks { shots: Shots::new(), waits: AtomicU32::new(0), clear: OnceLock::new() };

pub struct Marks {
    shots: Shots,
    waits: AtomicU32,
    clear: OnceLock<fn() -> bool>,
}

impl Marks {
    pub fn when(&self, clear: fn() -> bool) {
        let _ = self.clear.set(clear);
    }

    pub fn ask_and_wait(&self, path: PathBuf, most: Duration) -> Result<PathBuf, String> {
        self.waits.fetch_add(1, Ordering::AcqRel);
        let taken = self.shots.ask_and_wait(path, most);
        self.waits.fetch_sub(1, Ordering::AcqRel);
        taken
    }

    pub fn taken(&self, turn: u64, result: Result<PathBuf, String>) {
        self.shots.taken(turn, result);
    }

    pub fn due(&'static self) -> Option<&'static Shots> {
        (self.waits.load(Ordering::Relaxed) != 0 && self.clear.get().is_none_or(|clear| clear())).then_some(&self.shots)
    }
}

enum Doing {
    /// The player ped is up; the world gets `AFTER_TICKS` more, as for a tour.
    World(u32),
    Next,
    Go(Box<Machine>),
    Wait { until_ms: u128 },
    Task(u32),
    Shot { name: String, since_ms: u128 },
    Take { name: String, since_ms: u128 },
    Done,
}

static NUDGE_UNTIL: AtomicU64 = AtomicU64::new(0);

pub(super) fn camera_nudge() -> bool {
    let until = NUDGE_UNTIL.load(Ordering::Relaxed);
    until != 0 && crate::script_hook::process_ms() < u128::from(until)
}

static DWELL: OnceLock<fn(bool)> = OnceLock::new();

pub fn on_dwell(listener: fn(bool)) {
    let _ = DWELL.set(listener);
}

pub struct Tick<'a> {
    pub task: u32,
    pub camera: Option<[[f32; 3]; 2]>,
    world: &'a dyn World,
}

static WALK_UNTIL: AtomicU64 = AtomicU64::new(0);

pub(super) fn walking() -> Option<pengvin_mod::input::Pad> {
    let until = WALK_UNTIL.load(Ordering::Relaxed);
    if until == 0 || super::over() || crate::script_hook::process_ms() >= u128::from(until) {
        return None;
    }
    Some(pengvin_mod::input::Pad { left_y: 1.0, ..Default::default() })
}

pub struct Walk {
    player: super::Ped,
    at: [f32; 3],
}

impl Walk {
    pub fn start(tick: &Tick<'_>) -> Option<Self> {
        let player = tick.world.player();
        if !tick.world.on_foot(player) {
            return None;
        }
        let at = tick.world.coords(player);
        let walk = Self { player, at };
        walk.keep();
        Some(walk)
    }

    pub fn keep(&self) {
        WALK_UNTIL.store(crate::script_hook::process_ms() as u64 + 1000, Ordering::Relaxed);
    }

    pub fn advance(&mut self, tick: &Tick<'_>) -> Option<f32> {
        if self.player[0] != tick.world.player()[0] || !tick.world.on_foot(self.player) {
            return None;
        }
        let [x, y, _] = self.at;
        self.at = tick.world.coords(self.player);
        Some((self.at[0] - x).hypot(self.at[1] - y)).filter(|metres| metres.is_finite())
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        WALK_UNTIL.store(0, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    Measuring,
    Between,
    Done,
}

static TASK: OnceLock<fn(Tick<'_>) -> Result<At, String>> = OnceLock::new();

pub fn on_task(run: fn(Tick<'_>) -> Result<At, String>) {
    let _ = TASK.set(run);
}

pub(crate) struct Scene {
    after: u32,
    steps: Vec<Step>,
    pub(crate) places_player: bool,
    next: usize,
    doing: Doing,
    ready: Ready,
    dwell_ms: u128,
    waited_ms: u128,
    shots: PathBuf,
    asks: &'static Shots,
    ms: fn() -> u128,
    over: fn() -> bool,
    hold: Hold,
}

impl Scene {
    pub(crate) fn new(steps: Vec<Step>, shots: &Path, asks: &'static Shots, ms: fn() -> u128, over: fn() -> bool) -> Self {
        let dwell_ms = steps.iter().map(|s| match s {
            Step::Wait(ms) => *ms,
            _ => 0,
        }).sum();
        Scene {
            after: if steps.first() == Some(&Step::Soon) { SOON_TICKS } else { AFTER_TICKS },
            places_player: steps.iter().any(|step| matches!(step, Step::Go(_))),
            steps, next: 0, doing: Doing::World(0), ready: Ready::default(), dwell_ms, waited_ms: 0,
            shots: shots.to_path_buf(), asks, ms, over, hold: Hold::default(),
        }
    }

    /// One script tick. Gives how the scene ended, once, on the tick it ends.
    pub(crate) fn tick(&mut self, frame: u32, ped_exists: bool, world: &dyn World) -> Option<End> {
        self.tick_with_nudge(frame, ped_exists, world, &NUDGE_UNTIL)
    }

    fn tick_with_nudge(&mut self, frame: u32, ped_exists: bool, world: &dyn World, nudge_until: &AtomicU64) -> Option<End> {
        if matches!(self.doing, Doing::Done) || !self.ready.tick("scene", frame, ped_exists) {
            return None;
        }
        if let Doing::World(ticks) = self.doing {
            let placing = self.places_player && ticks + 1 == self.after;
            match self.ready.opened(world, (self.ms)(), placing) {
                Ok(true) => (),
                Ok(false) => return None,
                Err(reason) => {
                    self.doing = Doing::Done;
                    return Some(End::Lost(reason));
                }
            }
        }
        self.hold.tick(world);
        let end = self.step(frame, world, nudge_until);
        if end.is_some() {
            self.hold.release(world);
            self.doing = Doing::Done;
        }
        end
    }

    fn step(&mut self, frame: u32, world: &dyn World, nudge_until: &AtomicU64) -> Option<End> {
        loop {
            match &mut self.doing {
                Doing::World(ticks) => {
                    *ticks += 1;
                    if *ticks < self.after {
                        return None;
                    }
                    world.max_wanted_level(0);
                    super::marker();
                    tracing::info!("script scene: the world is up, {} step(s), {}", self.steps.len(), stamp(frame));
                    self.doing = Doing::Next;
                }
                Doing::Next => {
                    let Some(step) = self.steps.get(self.next).cloned() else {
                        tracing::info!("script scene: done, {}", stamp(frame));
                        return Some(End::Done);
                    };
                    self.next += 1;
                    if self.dwell_ms == 0 && super::checking_view() {
                        super::advance((self.next * 1000 / self.steps.len()) as u32);
                    }
                    let now = (self.ms)();
                    match step {
                        Step::Soon => {}
                        Step::Go(stop) => self.doing = Doing::Go(Box::new(Machine::go(stop, self.ms))),
                        Step::Clock(h, m) => {
                            world.set_clock(h, m);
                            let (nh, nm) = world.clock();
                            tracing::info!("script scene: clock set to {h:02}:{m:02}, reads {nh:02}:{nm:02}, {}", stamp(frame));
                        }
                        Step::Weather(name) => {
                            world.set_weather(super::downtown::joaat(name.as_bytes()));
                            tracing::info!("script scene: weather {name}, {}", stamp(frame));
                        }
                        Step::Wait(ms) => {
                            if let Some(listener) = DWELL.get() {
                                listener(true);
                            }
                            self.waited_ms += ms;
                            self.doing = Doing::Wait { until_ms: now + ms };
                        }
                        Step::Task(task) => {
                            tracing::info!("script scene: task {task}, {}", stamp(frame));
                            self.doing = Doing::Task(task);
                        }
                        Step::Take(name, amount) => match pengvin_core::takes::start(&name, amount) {
                            Ok(()) => {
                                tracing::info!("script scene: take {name} {amount} asked, {}", stamp(frame));
                                self.doing = Doing::Take { name, since_ms: now };
                            }
                            Err(why) => tracing::error!("script scene: take {name} {amount} refused: {why}, {}", stamp(frame)),
                        },
                        Step::Freeze(on) => {
                            self.hold.set_frozen(on);
                            tracing::info!("script scene: freeze {on}, {}", stamp(frame));
                        }
                        Step::HidePlayer(on) => {
                            self.hold.set_hidden(on);
                            tracing::info!("script scene: player hidden {on}, {}", stamp(frame));
                        }
                        Step::Population(on) => {
                            self.hold.set_population(on);
                            tracing::info!("script scene: population {on}, {}", stamp(frame));
                        }
                        Step::Empty(on) => {
                            self.hold.set_empty(on);
                            tracing::info!("script scene: empty streets {on}, {}", stamp(frame));
                        }
                        Step::Shot(name) => {
                            if let Err(why) = world.observe(super::Scene::Capture) {
                                return Some(End::Lost(why));
                            }
                            let path = self.shots.join(format!("{name}.png"));
                            tracing::info!("script scene: shot {name} asked for {}, {}", path.display(), stamp(frame));
                            self.asks.ask(path);
                            self.doing = Doing::Shot { name, since_ms: now };
                        }
                    }
                }
                Doing::Go(machine) => {
                    machine.tick(frame, true, world);
                    if !machine.finished() {
                        return None;
                    }
                    if (self.over)() {
                        // The go lost the route and said why.
                        self.doing = Doing::Done;
                        return None;
                    }
                    self.doing = Doing::Next;
                }
                Doing::Wait { until_ms } => {
                    let now = (self.ms)();
                    // A scene that placed the player keeps the camera behind them. Frozen waits also
                    // need a fixed view so the title's idle camera cannot exhaust the streaming pool.
                    let checking = super::checking_view();
                    if checking || self.places_player || self.hold.frozen() {
                        hold_view(world, nudge_until, now, *until_ms);
                    }
                    if checking {
                        let elapsed = self.waited_ms.saturating_sub(until_ms.saturating_sub(now));
                        super::advance((elapsed * 1000 / self.dwell_ms.max(1)) as u32);
                    }
                    if now < *until_ms {
                        return None;
                    }
                    if let Some(listener) = DWELL.get() {
                        if let Err(why) = world.observe(super::Scene::Visit) {
                            return Some(End::Lost(why));
                        }
                        listener(false);
                    }
                    self.doing = Doing::Next;
                }
                Doing::Task(task) => {
                    if walking().is_none() {
                        world.cam_relative(0.0, -0.15, 1.0);
                    }
                    let Some(run) = TASK.get() else {
                        return Some(End::Lost(format!("task {task}: this run has no tasks")));
                    };
                    match run(Tick { task: *task, camera: world.camera(), world }) {
                        Ok(At::Done) => self.doing = Doing::Next,
                        Ok(At::Measuring) => return None,
                        Ok(At::Between) => {
                            let stop = (self.ms)() + super::CAMERA_NUDGE_MS;
                            let previous = nudge_until.load(Ordering::Relaxed);
                            if stop >= u128::from(previous) + super::CAMERA_INTERVAL_MS {
                                nudge_until.store(stop as u64, Ordering::Relaxed);
                            }
                            return None;
                        }
                        Err(why) => return Some(End::Lost(why)),
                    }
                }
                Doing::Shot { name, since_ms } => {
                    match self.asks.result() {
                        Some(Ok(path)) => {
                            tracing::info!("script scene: shot {name} written to {}, {}", path.display(), stamp(frame));
                            self.doing = Doing::Next;
                        }
                        Some(Err(why)) => return Some(End::Lost(format!("shot {name}: {why}"))),
                        None if (self.ms)().saturating_sub(*since_ms) >= SHOT_MOST_MS => {
                            return Some(End::Lost(format!("shot {name}: not written in {} s", SHOT_MOST_MS / 1000)));
                        }
                        None => return None,
                    }
                }
                Doing::Take { name, since_ms } => {
                    let now = (self.ms)();
                    let late = now.saturating_sub(*since_ms) >= TAKE_MOST_MS;
                    if pengvin_core::takes::busy(name) && !late {
                        if self.places_player || self.hold.frozen() {
                            hold_view(world, nudge_until, now, u128::MAX);
                        }
                        return None;
                    }
                    tracing::info!("script scene: take {name} {}, {}", if late { "given up" } else { "done" }, stamp(frame));
                    self.doing = Doing::Next;
                }
                Doing::Done => return None,
            }
        }
    }
}

fn hold_view(world: &dyn World, nudge_until: &AtomicU64, now: u128, until_ms: u128) {
    world.cam_relative(0.0, -0.15, 1.0);
    const SETTLE_MS: u128 = 500;
    let stop = now + super::CAMERA_NUDGE_MS;
    let previous = nudge_until.load(Ordering::Relaxed);
    if stop + SETTLE_MS < until_ms && stop >= u128::from(previous) + super::CAMERA_INTERVAL_MS {
        nudge_until.store(stop as u64, Ordering::Relaxed);
    }
}

static SCENE: Mutex<Option<Scene>> = Mutex::new(None);

fn read(text: &super::Text<super::Scenes>) -> Result<Vec<Step>, String> {
    if let super::Text::File(path) = text {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut content = String::new();
        file.take(1_048_577).read_to_string(&mut content).map_err(|e| e.to_string())?;
        if content.len() > 1_048_576 {
            return Err("scene exceeds 1 MiB".into());
        }
        parse(&content)
    } else {
        parse(&text.read()?)
    }
}

pub fn validate(text: &super::Text<super::Scenes>) -> Result<(), String> {
    read(text).map(|_| ()).map_err(|why| format!("{text}: {why}"))
}

/// The scene the settings ask for, read and parsed; one that cannot be loses the route.
pub(crate) fn asked() -> Option<Scene> {
    let script = crate::settings::settings().script.as_ref()?;
    let super::Route::Scene(text) = &script.route else {
        return None;
    };
    match read(text) {
        Ok(steps) => Some(Scene::new(steps, &script.shots, &SHOTS, crate::script_hook::process_ms, super::over)),
        Err(why) => {
            tracing::error!("script scene: not run: {text}: {why}");
            super::lost(format_args!("{text}: {why}"));
            None
        }
    }
}

pub(crate) fn start(scene: Scene) {
    crate::script_hook::process_ms();
    if let Err(why) = std::fs::create_dir_all(&scene.shots) {
        tracing::warn!("script scene: the shots folder {}: {why}", scene.shots.display());
    }
    tracing::info!("script scene: {} step(s), shots to {}", scene.steps.len(), scene.shots.display());
    *SCENE.lock().unwrap_or_else(|e| e.into_inner()) = Some(scene);
}

pub(crate) fn tick(frame: u32, ped_exists: bool, world: &dyn World) {
    let Ok(mut scene) = SCENE.try_lock() else {
        return;
    };
    let end = scene.as_mut().and_then(|scene| scene.tick(frame, ped_exists, world));
    drop(scene);
    if let Some(end) = end {
        super::ended(end);
    }
}

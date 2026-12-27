use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use pengvin_core::switch::{self, Applies, Host};
use pengvin_runtime::route::{Scenes, Text};

use super::hunt::{self, Fate, Hunt, Next, Off};
use super::missing::Picture;
use super::{Arm, Compute, CutShort, End, Handoff, Launch, Memory, Note, Round, Runaway, Stop, Stuck, Task, Verdict, report};
use crate::run::channel::Message;
use crate::run::child::{self, Stop as Halt};
use crate::run::failure::Failure;
use crate::run::session::Asked;
use crate::settings::{Flag, Precompile, SettingsLayer};

const QUIET: Duration = Duration::from_secs(45);
const DYING: Duration = Duration::from_secs(12);
const LOADING: Duration = Duration::from_secs(600);
const STILL_LOADING: Duration = Duration::from_secs(30 * 60);
const GATHER: Duration = Duration::from_secs(15);
const NEAR_LIMIT: u64 = 384 << 20;
const FULL: &str = "it reached the memory this experiment may use";
const SETTLE_S: u32 = 240;
const BROKEN: usize = 2;
const WHOLE_S: f64 = 780.0;
const SHORT_S: f64 = 210.0;
const PREPARED_S: f64 = 150.0;
const SAFE_SIDE: &str = "every stop at 1080p, on the safe side of every option";
const WITHOUT: &str = "every stop at 1080p, without what stops the card";
const LOOKING: &str = "looking for what stops the card";
const FOLLOWING: &str = "following every shader to where it stands when the card stops";
const FOLLOW: &str = "dev.gpu.trail=true";
const ADDRESSES: &str = "dev.gpu.trail_memory=true";
const NAMING: &str = "where the card stopped once more, naming the call it stands in";
pub(super) const ONE_OPTION: &str = "one option that only changes at launch";
pub(super) const AGAIN: &str = "the first stop again, with nothing changed";
const CUT_SHORT: &str = "it was cut short while the title ran";

const SETTINGS: [&str; 4] = ["dev.rt_cores", "dev.unified_nvidia", "dev.compute_lanes", "display.fast_shaders"];

const PIXELS_ON_NVK: [&str; 5] = [
    "dev.gpu.early_depth",
    "dev.gpu.rect_fill",
    "NVK_DEBUG=no_tiled_cache",
    "NVK_DEBUG=no_compression",
    "NVK_DEBUG=single_sector",
];
pub(super) const TURNS: &str = "NVK_DEBUG=compute_turns";
const WAVE_CLOCK: &str = "NVK_DEBUG=wave_clock";
const SMALL_PAGES: &str = "NVK_DEBUG=small_pages";
const WAVE_FRAMES: u32 = 40;
const WAVES_WHY: &str = "with a clock in every shader, not a performance result";
const SMALL_WHY: &str = "the same with 4 KiB pages: not a performance result";
pub(super) const ONE_QUEUE: &str = "one_queue";
pub(super) const TURNS_ON_GRAPHICS: &str = "turns_on_graphics";
const ALSO_ON_NVK: [&str; 5] =
    [ONE_QUEUE, "geometry_first", "short_stores", "copy_changed_rows", "rt_lane_masks"];

const NOT_IN_THE_SCENE: [&str; 2] = ["rr_", "frame_generation_"];
const BUILDS_EVERY_SHADER: &str = "lane";

const TARGET: [&str; 4] =
    ["graphics.preset=series_s", "display.output=2560x1440", "display.upscaler=dlss", "display.upscaler_quality=quality"];
const QUICK: [&str; 2] = ["display.output=1920x1080", "display.upscaler_quality=performance"];
const SMOOTH_MS: f64 = 1000.0 / 60.0;
const ANY_CARD: &str = "display.upscaler=fsr3";

pub(crate) struct Options<'a> {
    pub asked: &'a dyn Fn(Precompile) -> Result<Asked, Failure>,
    pub precompile: Precompile,
    pub folder: PathBuf,
    pub stops: Vec<Stop>,
    pub minutes: u32,
    pub losses: u32,
    pub known: bool,
    pub fps: bool,
    pub waves: bool,
    pub marks: bool,
    pub hold_s: u32,
    pub window_ms: u32,
    pub photos: bool,
    pub target: bool,
    pub dlss: bool,
    pub logs: PathBuf,
    pub first_apart: bool,
    pub tell: &'a (dyn Fn(&str) + Sync),
    pub shaders: &'a (dyn Fn(&crate::run::channel::Progress) + Sync),
    pub permille: &'a (dyn Fn(u32) + Sync),
    pub saved: &'a (dyn Fn(&Round) + Sync),
    pub done: &'a dyn Fn(&Round, &Launch),
}

pub(crate) struct Heard {
    pub notes: Vec<(f64, Note)>,
    pub lost: Option<(f64, String)>,
    pub up: Option<f64>,
    pub last: f64,
    pub opened: Option<f64>,
    pub weighed: f64,
    pub full: bool,
    pub memory: Memory,
    pub system: Option<Box<pengvin_core::measurement::System>>,
}

pub(crate) struct Watching<'a> {
    pub handoff: Handoff,
    pub began: Instant,
    pub heard: Mutex<Heard>,
    pub ended: Mutex<Option<Ended>>,
    pub whole: bool,
    pub tell: &'a (dyn Fn(&Note, [[u32; 2]; 2]) + Sync),
    pub shaders: &'a (dyn Fn(&crate::run::channel::Progress) + Sync),
}

#[derive(Default)]
pub(crate) struct Ended {
    pub done: bool,
    pub why: Option<String>,
    pub device_lost: bool,
    pub interrupted: bool,
    pub xids: Vec<u32>,
    pub configuration: BTreeMap<String, String>,
}

impl Heard {
    fn sizes(&self) -> [[u32; 2]; 2] {
        self.system.as_ref().map_or([[0; 2]; 2], |system| [system.render, system.output])
    }
}

impl Watching<'_> {
    pub(crate) fn hear(&self, message: &Message) {
        let at = self.began.elapsed().as_secs_f64();
        let mut heard = self.heard.lock().unwrap_or_else(|e| e.into_inner());
        match message {
            Message::RouteMarker { .. } => {
                heard.up.get_or_insert(at);
                heard.last = at;
            }
            Message::DeviceLost { why } => {
                heard.lost.get_or_insert((at, why.clone()));
            }
            Message::Performance { batch } => {
                if !batch.frames.is_empty() {
                    heard.last = at;
                }
                if let Some(system) = &batch.system {
                    heard.memory = Memory {
                        card_mib: system.vram_mib,
                        ours_mib: system.process_vram_mib,
                        ram_mib: system.rss_mib,
                        shared_mib: system.process_gtt_mib,
                    };
                    heard.system = Some(Box::new(system.clone()));
                }
            }
            Message::Round(note) => {
                let mut note = (**note).clone();
                if let Note::Cell(cell) = &mut note {
                    cell.memory = Some(heard.memory);
                }
                if !matches!(note, Note::Stuck(_) | Note::Runaway(_) | Note::Trail(_)) {
                    heard.last = at;
                }
                (self.tell)(&note, heard.sizes());
                heard.notes.push((at, note));
            }
            _ => {}
        }
    }

    pub(crate) fn stop(&self) -> Option<Halt> {
        if child::stopped() {
            return Some(Halt::Cancelled);
        }
        let now = self.began.elapsed().as_secs_f64();
        let mut heard = self.heard.lock().unwrap_or_else(|e| e.into_inner());
        let opened = *heard.opened.get_or_insert(now);
        if now - heard.weighed > 0.5 {
            heard.weighed = now;
            heard.full |= pengvin_linux::mem::before_limit().is_some_and(|left| left < NEAR_LIMIT);
        }
        let caught = heard.notes.iter().find(|(_, note)| matches!(note, Note::Runaway(_))).map(|(at, _)| *at);
        if heard.full || !self.whole && caught.is_some_and(|at| now - at > GATHER.as_secs_f64()) {
            return Some(Halt::Timeout);
        }
        let quiet = match (&heard.lost, heard.up) {
            (Some((at, _)), _) => now - at > DYING.as_secs_f64(),
            (None, Some(_)) => now - heard.last > QUIET.as_secs_f64(),
            (None, None) => {
                let loading = now - opened;
                loading > STILL_LOADING.as_secs_f64()
                    || loading > LOADING.as_secs_f64() && now - heard.last > QUIET.as_secs_f64()
            }
        };
        quiet.then_some(Halt::Timeout)
    }
}

fn arms(host: Host, asked: &BTreeMap<String, bool>, settings: bool) -> Vec<Arm> {
    let mut all: Vec<Arm> = switch::all()
        .into_iter()
        .filter(|switch| !switch.tells())
        .filter(|switch| !NOT_IN_THE_SCENE.iter().any(|kind| switch.name().starts_with(kind)))
        .filter(|switch| host == Host::Nvidia || !switch.name().starts_with(BUILDS_EVERY_SHADER))
        .filter(|switch| {
            host == Host::Nvidia
                || switch.starts().on(host)
                || asked.contains_key(switch.name())
                || host == Host::Nvk && ALSO_ON_NVK.contains(&switch.name())
        })
        .map(|switch| {
            let on = asked.get(switch.name()).copied().unwrap_or_else(|| switch.starts().on(host));
            let alone = host == Host::Nvk && on && switch.name() == ONE_QUEUE;
            Arm {
                key: switch.key().to_owned(),
                on,
                live: switch.applies() == Applies::Live,
                marked: switch.suspected(),
                fix: alone || switch.fixes() || switch.guards() || switch.probes(),
                guard: switch.guards(),
                probe: switch.probes(),
            }
        })
        .collect();
    if settings {
        all.extend(
            SETTINGS
                .iter()
                .filter(|key| host == Host::Nvidia || key.starts_with("display."))
                .filter(|key| Flag::set(&format!("{key}=false")).is_ok())
                .map(|key| Arm { key: (*key).to_owned(), on: true, live: false, marked: false, fix: false, guard: false, probe: false }),
        );
    }
    if host == Host::Nvk {
        let words = PIXELS_ON_NVK.iter().filter(|key| key.contains('=')).map(|key| (*key, false)).chain([(TURNS, true)]);
        all.extend(words.filter(|(key, _)| !asked.contains_key(*key)).map(|(key, turns)| Arm {
            key: key.to_owned(),
            on: false,
            live: false,
            marked: turns,
            fix: turns,
            guard: false,
            probe: false,
        }));
    }
    all.sort_by_key(|arm| (!arm.marked, !arm.live));
    all
}

fn turned(asked: &Asked, key: &str, on: bool) -> Result<Option<Flag>, Failure> {
    let Some((name, word)) = key.split_once('=') else {
        return Flag::set(&format!("{key}={on}")).map(Some);
    };
    if !on {
        return Ok(None);
    }
    let held = asked.resolve()?.settings.driver.env;
    let held = held.iter().find(|(held, _)| held.as_str() == name).map(|(_, words)| format!("{words},")).unwrap_or_default();
    Flag::set(&format!("driver.env.{name}={:?}", held + word)).map(Some)
}

pub(crate) fn safest(settings: bool) -> Vec<String> {
    arms(Host::Nvidia, &BTreeMap::new(), settings).iter().filter(|arm| !arm.probe).map(|arm| format!("{}={}", arm.key, arm.fix)).collect()
}

pub(super) struct Tour {
    pub(super) tasks: Vec<Task>,
    pub(super) scene: String,
}

impl Tour {
    fn new() -> Self {
        Self { tasks: Vec::new(), scene: String::new() }
    }

    fn task(&mut self, task: Task) {
        let _ = writeln!(self.scene, "task {}", self.tasks.len());
        self.tasks.push(task);
    }

    fn line(&mut self, line: &str) {
        self.scene.push_str(line);
        self.scene.push('\n');
    }

    fn go(&mut self, stop: &Stop) {
        let [x, y, z] = stop.at;
        let _ = writeln!(self.scene, "go {} {x} {y} {z} -", stop.name);
        self.line("clock 12:00");
        self.line("weather am_sunny");
    }

    fn still(&mut self, stop: u8, live: &[String], ms: u32) {
        self.task(if live.is_empty() {
            Task::Window { stop, frozen: true, ms }
        } else {
            Task::Flips { stop, switches: live.to_vec(), ms }
        });
    }

    pub(super) fn whole(stops: &[Stop], live: &[String], window_ms: u32) -> Self {
        let mut tour = Self::new();
        for (at, place) in stops.iter().enumerate() {
            let stop = at as u8;
            tour.go(place);
            tour.task(Task::Settle { stop, most_s: SETTLE_S });
            tour.task(Task::Window { stop, frozen: false, ms: 2 * window_ms });
            tour.task(Task::Passes { stop, frames: 60, programs: false });
            tour.line("freeze on");
            tour.task(Task::Settle { stop, most_s: 20 });
            tour.still(stop, live, window_ms);
            tour.task(Task::Passes { stop, frames: 10, programs: true });
            tour.line("freeze off");
            tour.line("wait 3");
        }
        tour
    }

    pub(super) fn fps(stops: &[Stop], live: &[String], window_ms: u32, clock: bool, walk: bool) -> Self {
        let mut tour = Self::new();
        for (at, place) in stops.iter().enumerate() {
            let stop = at as u8;
            tour.go(place);
            tour.task(Task::Settle { stop, most_s: SETTLE_S });
            tour.task(Task::Window { stop, frozen: false, ms: 2 * window_ms });
            tour.line("freeze on");
            tour.task(Task::Settle { stop, most_s: 20 });
            tour.still(stop, live, window_ms);
            tour.line("freeze off");
            tour.line("wait 1");
        }
        for (at, place) in stops.iter().enumerate().rev().filter(|_| clock) {
            let stop = at as u8;
            if at + 1 < stops.len() {
                tour.go(place);
            }
            tour.task(Task::Settle { stop, most_s: SETTLE_S });
            tour.task(Task::Passes { stop, frames: 60, programs: false });
            tour.line("freeze on");
            tour.task(Task::Settle { stop, most_s: 20 });
            tour.task(Task::Passes { stop, frames: 10, programs: true });
            tour.line("freeze off");
            tour.line("wait 1");
        }
        for (at, place) in stops.iter().enumerate().filter(|(_, place)| walk && place.name == "busydowntown") {
            let stop = at as u8;
            tour.go(place);
            tour.task(Task::Settle { stop, most_s: SETTLE_S });
            tour.task(Task::Walk { stop });
        }
        tour
    }

    pub(super) fn waves(stops: &[Stop]) -> Self {
        let mut tour = Self::new();
        for (at, place) in stops.iter().enumerate() {
            let stop = at as u8;
            tour.go(place);
            tour.task(Task::Settle { stop, most_s: SETTLE_S });
            tour.line("freeze on");
            tour.task(Task::Settle { stop, most_s: 60 });
            tour.task(Task::Waves { stop, frames: WAVE_FRAMES });
            tour.line("freeze off");
            tour.line("wait 1");
        }
        tour
    }

    fn measures_before_the_walk(&self) -> Option<usize> {
        let walk = self.tasks.iter().position(|task| matches!(task, Task::Walk { .. }))?;
        Some(self.tasks[..walk].iter().filter(|task| matches!(task, Task::Window { .. } | Task::Passes { .. })).count())
    }

    pub(super) fn hold(stop: &Stop, seconds: u32) -> Self {
        let mut tour = Self::new();
        tour.go(stop);
        tour.task(Task::Settle { stop: 0, most_s: SETTLE_S });
        tour.task(Task::Stay { seconds });
        tour.line("wait 1");
        tour
    }

    pub(super) fn first(stop: &Stop, window_ms: u32) -> Self {
        let mut tour = Self::new();
        tour.go(stop);
        tour.task(Task::Settle { stop: 0, most_s: SETTLE_S });
        tour.task(Task::Window { stop: 0, frozen: false, ms: 2 * window_ms });
        tour.line("freeze on");
        tour.task(Task::Settle { stop: 0, most_s: 20 });
        tour.task(Task::Window { stop: 0, frozen: true, ms: window_ms });
        tour.task(Task::Passes { stop: 0, frames: 10, programs: true });
        tour.line("freeze off");
        tour.line("wait 1");
        tour
    }
}

pub(crate) struct Finished {
    pub round: Round,
    pub lines: Vec<String>,
    pub whole: bool,
    pub lost: bool,
    pub complete: Option<bool>,
}

pub(crate) struct Driver<'a> {
    options: Options<'a>,
    order: Vec<usize>,
    round: Round,
    began: Instant,
    lines: Vec<String>,
    held: usize,
    complete: Option<bool>,
    target: bool,
    quick: bool,
    follow: bool,
    waves: bool,
    small_pages: bool,
    rebuilt: Vec<usize>,
    host: Host,
}

impl<'a> Driver<'a> {
    pub(crate) fn new(options: Options<'a>, host: Host, asked: &BTreeMap<String, bool>, settings: bool) -> Self {
        let arms = arms(host, asked, settings);
        let order = (0..arms.len())
            .filter(|&id| !arms[id].guard && !arms[id].probe && (options.known && arms[id].marked || arms[id].risky(arms[id].on)))
            .collect();
        let round = Round {
            version: super::VERSION,
            commit: crate::revision::COMMIT.to_owned(),
            machine: BTreeMap::new(),
            settings: BTreeMap::new(),
            stops: options.stops.clone(),
            arms,
            upscaler: if options.dlss { "DLSS" } else { "FSR 3.1" }.to_owned(),
            running: None,
            before: None,
            older: Vec::new(),
            launches: Vec::new(),
            verdict: Verdict::Unfinished { why: "it did not start".into() },
            minutes: 0.0,
        };
        Self { options, order, round, began: Instant::now(), lines: Vec::new(), held: 0, complete: None, target: false, quick: false, follow: false, waves: false, small_pages: false, rebuilt: Vec::new(), host }
    }

    pub(crate) fn after(&mut self, before: Option<CutShort>) {
        self.round.before = before;
    }

    pub(crate) fn machine(&mut self, facts: BTreeMap<String, String>) {
        self.round.machine.extend(facts);
    }

    fn time_for(&self, whole: bool) -> bool {
        let longest = |usual: f64, took: &mut dyn Iterator<Item = f64>| took.reduce(f64::max).unwrap_or(usual);
        let launches = &self.round.launches;
        let run = longest(
            if whole { WHOLE_S } else { SHORT_S },
            &mut launches.iter().filter(|launch| launch.whole == whole && launch.lived()).map(|launch| launch.total_s - launch.prepared_s),
        );
        let builds = |at: usize| at == 0 || self.rebuilt.contains(&at);
        let took = |built: bool| launches.iter().enumerate().filter(move |(at, _)| builds(*at) == built).map(|(_, launch)| launch.prepared_s);
        let prepared = longest(PREPARED_S, &mut took(false));
        let apart: f64 = if self.options.first_apart { took(true).sum() } else { 0.0 };
        self.began.elapsed().as_secs_f64() - apart + run + prepared < f64::from(self.options.minutes) * 60.0
    }

    fn set(&self, off: &Off) -> Vec<bool> {
        let mut set: Vec<bool> = self.round.arms.iter().map(|arm| arm.on).collect();
        for &id in &self.order {
            set[id] = self.round.arms[id].fix == off.contains(&id);
        }
        set
    }

    fn may_flip(&self, id: usize, set: &[bool], culprits: &Off) -> bool {
        let arm = &self.round.arms[id];
        !arm.guard && !arm.probe && !culprits.contains(&id) && !(arm.fix && set[id])
    }

    fn beside(&self) -> Option<bool> {
        let told = self.round.launches.iter().rev().filter_map(|launch| launch.queues);
        told.filter(|queues| queues.asked == Compute::Beside).find_map(|queues| queues.ran).map(|ran| ran == Compute::Beside)
    }

    fn live(&self, set: &[bool], culprits: &Off) -> Vec<String> {
        let arms = self.round.arms.iter().enumerate();
        arms.filter(|&(id, arm)| arm.live && self.may_flip(id, set, culprits))
            .map(|(_, arm)| arm.key[switch::PREFIX.len()..].to_owned())
            .collect()
    }

    fn launch(&mut self, why: &str, set: &[bool], marks: bool, whole: bool, tour: Tour) -> Result<Launch, Failure> {
        let number = self.round.launches.len() + 1;
        let changed: Vec<(String, bool)> = self
            .round
            .arms
            .iter()
            .zip(set)
            .filter(|(arm, on)| arm.on != **on)
            .map(|(arm, on)| (arm.key.clone(), *on))
            .collect();
        let running = format!(
            "Launch {number}: {why}{}{}{}",
            if changed.is_empty() { "" } else { ", with " },
            report::sides(changed.iter().map(|(key, on)| (key.as_str(), *on))),
            if marks { ", marks on" } else { "" },
        );
        (self.options.tell)(&running);
        let folder = &self.options.folder;
        let photos = folder.join(format!("photos-{number}"));
        if self.options.photos {
            std::fs::create_dir_all(&photos).map_err(|why| Failure::Tool(format!("the photos folder: {why}")))?;
        }
        let scene = folder.join(format!("round-{number}.txt"));
        std::fs::write(&scene, &tour.scene).map_err(|why| Failure::Tool(format!("the round's scene: {why}")))?;
        let scene: Text<Scenes> = crate::run::scene::parse(&scene.to_string_lossy()).map_err(Failure::Tool)?;
        let precompile = if self.waves { Precompile::Off } else { self.options.precompile };
        let mut asked = (self.options.asked)(precompile)?;
        if self.target {
            for set in TARGET.iter().chain((!self.options.dlss).then_some(&ANY_CARD)) {
                asked.flags.push(Flag::set(set)?);
            }
        }
        if self.quick {
            for set in QUICK {
                asked.flags.push(Flag::set(set)?);
            }
        }
        if self.follow {
            asked.flags.push(Flag::set(FOLLOW)?);
            asked.flags.push(Flag::set(ADDRESSES)?);
        }
        for (key, on) in &changed {
            let flag = turned(&asked, key, *on)?;
            asked.flags.extend(flag);
        }
        for (word, on) in [(WAVE_CLOCK, self.waves), (SMALL_PAGES, self.small_pages)] {
            let flag = turned(&asked, word, on)?;
            asked.flags.extend(flag);
        }
        let mut layer = SettingsLayer::default();
        layer.dev.marks = Some(marks);
        asked.flags.push(Flag::new("round", layer));
        asked.flags.insert(0, crate::run::scene::flag(&scene));
        self.round.running = Some(running);
        let launch = Launch {
            why: why.to_owned(),
            whole,
            target: self.target,
            quick: self.quick,
            waves: self.waves,
            small_pages: self.small_pages,
            render: [0; 2],
            output: [0; 2],
            set: set.to_vec(),
            marks,
            end: End::Stopped,
            reason: Some(CUT_SHORT.to_owned()),
            alive_s: 0.0,
            prepared_s: 0.0,
            total_s: 0.0,
            reached: None,
            xids: Vec::new(),
            kernel: Vec::new(),
            stuck: Vec::new(),
            runaways: Vec::new(),
            trail: Vec::new(),
            complete: None,
            on_foot: false,
            gaps: Vec::new(),
            replaced: Vec::new(),
            queues: None,
            settled: Vec::new(),
            cells: Vec::new(),
            passes: Vec::new(),
        };
        let measures = tour.measures_before_the_walk();
        let on_foot = |launch: &Launch| measures.is_some_and(|all| launch.cells.len() + launch.passes.len() >= all);
        let so_far = Mutex::new(cut_short(&self.round, &launch));
        let last = std::sync::atomic::AtomicU32::new(0);
        let minutes = u64::from(self.options.minutes) * 60;
        let since = self.began;
        let (told, tell, saved) = (self.options.permille, self.options.tell, self.options.saved);
        let speak = self.options.fps;
        let noted = |note: &Note, [render, output]: [[u32; 2]; 2]| {
            let permille = (since.elapsed().as_secs() * 1000 / minutes.max(1)).min(999) as u32;
            if last.swap(permille, std::sync::atomic::Ordering::Relaxed) < permille {
                told(permille);
            }
            let mut round = so_far.lock().unwrap_or_else(|e| e.into_inner());
            let mut note = note.clone();
            if let (Note::Cell(cell), Some(launch)) = (&mut note, round.launches.last()) {
                cell.missing += launch.runaways.len() as u32;
            }
            if let Note::Cell(cell) = &note
                && speak
                && !cell.frozen
            {
                tell(&report::measured(&round, cell));
            }
            let Some(launch) = round.launches.last_mut() else { return };
            (launch.render, launch.output) = (render, output);
            match &note {
                Note::Cell(cell) => launch.cells.push(cell.clone()),
                Note::Passes(passes) => launch.passes.push(passes.clone()),
                Note::Began { task, queues, .. } => {
                    launch.reached = Some(*task);
                    launch.queues = queues.or(launch.queues);
                    return;
                }
                Note::Settled { .. } => return launch.settled.push(note.clone()),
                Note::Stuck(stuck) => return keep(&mut launch.stuck, stuck.clone()),
                Note::Trail(text) => return launch.trail.push(text.clone()),
                Note::Runaway(ended) => {
                    if !launch.on_foot {
                        launch.complete = Some(false);
                    }
                    return gather(&mut launch.runaways, ended.clone());
                }
            }
            launch.on_foot = on_foot(launch);
            saved(&round);
        };
        let addresses = (self.host == Host::Nvk && marks).then(super::addresses::open).flatten();
        let watching = Watching {
            handoff: Handoff {
                passive: whole && !self.waves && !self.follow && matches!(self.host, Host::Nvidia | Host::Nvk),
                suspects: self.follow.then(|| {
                    let mut ids = Vec::new();
                    for stuck in self.round.launches.iter().rev().filter(|l| l.target == self.target && !l.stuck.is_empty())
                        .take(2).flat_map(|l| &l.stuck) {
                        ids.extend(stuck.programs);
                        ids.extend(stuck.before);
                        if let Some(draw) = &stuck.draw {
                            ids.extend(draw.programs);
                        }
                    }
                    ids
                }),
                tasks: tour.tasks,
                photos: self.options.photos.then(|| pengvin_core::paths::Place::new(&photos)),
                mark_loading: self.options.fps && whole && marks,
                address_notes: addresses.as_ref().map(super::addresses::share),
            },
            began: Instant::now(),
            heard: Mutex::new(Heard {
                notes: Vec::new(),
                lost: None,
                up: None,
                last: 0.0,
                opened: None,
                weighed: 0.0,
                full: false,
                memory: Memory::default(),
                system: None,
            }),
            ended: Mutex::new(None),
            whole,
            tell: &noted,
            shaders: self.options.shaders,
        };
        saved(&so_far.lock().unwrap_or_else(|e| e.into_inner()));
        let opened = std::time::SystemTime::now();
        let zero = opened.duration_since(std::time::UNIX_EPOCH).map_or(0.0, |at| at.as_secs_f64()) - watching.began.elapsed().as_secs_f64();
        let since = super::kernel::Since::now();
        crate::run::hold_output();
        let refused = crate::run::round(&asked, &scene, &watching);
        let lines = crate::run::held_output();
        let total = watching.began.elapsed();
        let heard = watching.heard.into_inner().unwrap_or_else(|e| e.into_inner());
        let ended = watching.ended.into_inner().unwrap_or_else(|e| e.into_inner());
        let [render, output] = heard.sizes();
        if let Some(system) = heard.system.as_ref().filter(|_| !self.target) {
            self.round.machine.insert("driver version".into(), system.driver_version.map(|v| v.to_string()).unwrap_or_default());
            self.round.machine.insert("render".into(), format!("{}x{}", system.render[0], system.render[1]));
            self.round.machine.insert("output".into(), format!("{}x{}", system.output[0], system.output[1]));
        }
        let ended = match (ended, refused) {
            (Some(ended), _) => ended,
            (None, Some(why)) => Ended { why: Some(why.message().to_owned()), ..Ended::default() },
            (None, None) => Ended { interrupted: child::stopped(), ..Ended::default() },
        };
        if !ended.configuration.is_empty() && self.round.settings.is_empty() {
            self.round.settings = report::shareable(&ended.configuration);
        }
        let caught = heard.notes.iter().any(|(_, note)| matches!(note, Note::Runaway(_)));
        let end = if child::stopped() {
            End::Stopped
        } else if heard.lost.is_some() || ended.device_lost || !ended.xids.is_empty() {
            End::Lost
        } else if heard.full {
            End::Broke
        } else if caught && (ended.done || !whole) {
            End::Caught
        } else if ended.done {
            End::Held
        } else if ended.interrupted {
            End::Stopped
        } else if heard.up.is_some() && total.as_secs_f64() - heard.last > QUIET.as_secs_f64() {
            End::Froze
        } else {
            End::Broke
        };
        let dead = heard.lost.as_ref().map_or(heard.last, |(at, _)| *at);
        let log = heard.opened.zip(super::older::logs(&self.options.logs, opened).next());
        let mut picture = log.map(|(title, text)| Picture::read(&text, zero, title)).unwrap_or_default();
        let ours: Vec<u32> = heard
            .notes
            .iter()
            .filter_map(|(_, note)| if let Note::Began { threads, .. } = note { Some(threads) } else { None })
            .flatten()
            .copied()
            .collect();
        let kernel = if matches!(end, End::Lost | End::Froze | End::Broke) { since.timed(&ours) } else { Vec::new() };
        let trail = addresses.as_ref().map(|file| super::addresses::describe(file, &kernel)).unwrap_or_default();
        let mut launch = Launch {
            trail,
            render,
            output,
            end,
            reason: heard.lost.map(|(_, why)| why).or(heard.full.then(|| FULL.to_owned())).or(ended.why).map(|why| report::clean(&why)),
            alive_s: heard.up.map_or(0.0, |up| (dead - up).max(0.0)),
            prepared_s: heard.opened.unwrap_or(total.as_secs_f64()),
            total_s: total.as_secs_f64(),
            xids: ended.xids,
            kernel: kernel.into_iter().map(|(_, line)| line).collect(),
            ..launch
        };
        let (mut before, mut short) = (0.0, false);
        for (at, note) in heard.notes {
            launch.on_foot = on_foot(&launch);
            match note {
                Note::Began { task, queues, .. } => {
                    launch.reached = Some(task);
                    launch.queues = queues.or(launch.queues);
                }
                Note::Settled { .. } => launch.settled.push(note),
                Note::Cell(mut cell) => {
                    cell.missing = picture.missing(before, at, cell.stop, launch.on_foot) + launch.runaways.len() as u32;
                    cell.loaded = self.round.stops.get(usize::from(cell.stop)).and_then(|stop| picture.loaded(&stop.name, at));
                    launch.cells.push(cell);
                }
                Note::Passes(passes) => {
                    picture.missing(before, at, passes.stop, launch.on_foot);
                    launch.passes.push(passes);
                }
                Note::Stuck(stuck) => {
                    keep(&mut launch.stuck, stuck);
                    continue;
                }
                Note::Trail(text) => {
                    launch.trail.push(text);
                    continue;
                }
                Note::Runaway(ended) => {
                    short |= !launch.on_foot;
                    gather(&mut launch.runaways, ended);
                    continue;
                }
            }
            before = at;
        }
        launch.on_foot = on_foot(&launch);
        short |= picture.gaps.iter().any(|gap| gap.stop.is_some() && !gap.on_foot);
        launch.complete = if short { Some(false) } else { picture.known.then_some(true) };
        (launch.gaps, launch.replaced) = (picture.gaps, picture.replaced);
        if self.options.photos {
            report::compare(&photos, &mut launch.cells);
            let _ = std::fs::remove_dir_all(&photos);
        }
        let stops = if launch.whole && launch.lived() { launch.settled.len() } else { 0 };
        if stops > self.held || self.held == 0 {
            (self.held, self.lines, self.complete) = (stops, lines, launch.complete);
        }
        (self.options.tell)(&format!("  {}", report::ended(&launch)));
        if self.options.fps && launch.cells.iter().any(|cell| !cell.frozen) {
            (self.options.tell)(&report::checked(&self.round, &launch));
        }
        let since = if self.round.launches.is_empty() { std::time::UNIX_EPOCH } else { opened };
        super::older::gather(&self.options.logs, since, &mut self.round.older);
        self.round.running = None;
        self.round.launches.push(launch.clone());
        self.round.minutes = self.began.elapsed().as_secs_f64() / 60.0;
        (self.options.done)(&self.round, &launch);
        Ok(launch)
    }

    fn outcome(&mut self, why: &str, set: &[bool], marks: bool, whole: bool, tour: impl Fn(&Self) -> Tour) -> Result<End, Failure> {
        let mut broken = 0;
        loop {
            let launch = self.launch(why, set, marks, whole, tour(self))?;
            broken += 1;
            let full = launch.reason.as_deref() == Some(FULL);
            if launch.end != End::Broke || full || launch.on_foot || broken >= BROKEN || !self.time_for(whole) {
                return Ok(launch.end);
            }
        }
    }

    fn tour(&mut self, why: &str, off: &Off, culprits: &Off, marks: bool) -> Result<End, Failure> {
        let set = self.set(off);
        let live = self.live(&set, culprits);
        self.outcome(why, &set, marks, true, |driver| Tour::whole(&driver.options.stops, &live, driver.options.window_ms))
    }

    fn fps(mut self) -> Result<Finished, Failure> {
        let mut set = self.set(&Off::new());
        let kind = if self.round.arms.iter().any(|arm| arm.key == TURNS) { ONE_QUEUE } else { TURNS_ON_GRAPHICS };
        let queue = self.round.arms.iter().position(|arm| arm.live && arm.key == format!("{}{kind}", switch::PREFIX));
        let queue = queue.filter(|&id| self.host == Host::Nvk && self.may_flip(id, &set, &Off::new()));
        let (mut clock, mut verdict, mut at_target) = (true, Verdict::Held, false);
        for target in [false, true] {
            if target && !self.time_for(true) {
                verdict = Verdict::Unfinished { why: format!("it ran out of its {} minutes", self.options.minutes) };
                break;
            }
            let live = if target { None } else { queue }.map(|_| kind.to_owned());
            let windows = (2 + 2 * live.iter().len()) * self.options.stops.len();
            if target && let Some(id) = queue.filter(|&id| report::faster(&self.round, &self.round.arms[id].key)) {
                set[id] = !set[id];
            }
            (self.target, at_target) = (target, target);
            let why = if target { self.target_named("every stop") } else { "every stop at 1080p".to_owned() };
            let end = self.outcome(&why, &set, false, true, |driver| {
                Tour::fps(&driver.options.stops, live.as_slice(), driver.options.window_ms, clock, !target)
            });
            self.target = false;
            let walking = self.round.launches.last().is_some_and(|launch| launch.on_foot);
            let why = match end? {
                End::Held | End::Caught => continue,
                End::Stopped => "it was closed".to_owned(),
                End::Lost | End::Froze if walking => "the card stopped on the walk, and --fps does not look for the cause".to_owned(),
                End::Broke if walking => format!("on the walk, {}", self.broke()),
                End::Lost | End::Froze if target => "the card stopped, and --fps does not look for the cause at this size".to_owned(),
                End::Lost | End::Froze => "the card stopped".to_owned(),
                End::Broke => self.broke(),
            };
            verdict = Verdict::Unfinished { why };
            let after_every_stop = self.round.launches.last().is_some_and(|launch| {
                let stood = launch.cells.iter().filter(|cell| cell.walked_m.is_none()).count();
                (launch.died() || launch.on_foot && launch.end == End::Broke) && stood >= windows
            });
            if !after_every_stop || !self.spare() {
                break;
            }
            clock = false;
        }
        self.round.verdict = verdict;
        self.quicker(&set)?;
        if let Some(at) = self.stood_at().filter(|_| self.round.launches.last().is_some_and(|launch| !launch.quick)) {
            self.name_the_call(at, &set, at_target)?;
            self.target = at_target;
            let followed = self.follow_it(at, &set);
            self.target = false;
            followed?;
            if !at_target {
                self.measure_without_it(at)?;
            }
        }
        self.time_the_waves()?;
        Ok(self.over())
    }

    fn time_the_waves(&mut self) -> Result<(), Failure> {
        if !self.options.waves || self.host != Host::Nvk {
            return Ok(());
        }
        let Some(launch) = self.round.launches.iter()
            .filter(|launch| launch.whole && !launch.quick && !launch.waves && launch.lived() && launch.complete != Some(false))
            .max_by_key(|launch| {
                let measured = launch.passes.iter().any(|p| p.programs && p.frames != 0 && !p.full && p.lost == 0);
                (measured, launch.target)
            }) else { return Ok(()) };
        let (set, target) = (launch.set.clone(), launch.target);
        let settings = if target { self.target_named("every stop") } else { "every stop at 1080p".to_owned() };
        let full = format!("{settings} {WAVES_WHY}");
        for small in [false, true] {
            if !self.spare() || !self.time_for(false) || child::stopped() {
                break;
            }
            let why = if small { SMALL_WHY } else { full.as_str() };
            let kept = (self.held, std::mem::take(&mut self.lines), self.complete);
            let was_target = std::mem::replace(&mut self.target, target);
            (self.waves, self.small_pages) = (true, small);
            let end = self.outcome(why, &set, false, false, |driver| Tour::waves(&driver.options.stops));
            (self.waves, self.small_pages, self.target) = (false, false, was_target);
            (self.held, self.lines, self.complete) = kept;
            match end? {
                End::Held | End::Caught => {}
                End::Lost | End::Froze if matches!(self.round.verdict, Verdict::Held) => {
                    self.round.verdict = Verdict::Unfinished { why: "the card stopped with the wave clock on, after every FPS measurement".to_owned() };
                    break;
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn quicker(&mut self, set: &[bool]) -> Result<(), Failure> {
        let measured = self.round.launches.last().filter(|launch| launch.target && launch.lived());
        let slow = measured.is_some_and(|launch| launch.cells.iter().any(|cell| !cell.frozen && cell.frame_ms > SMOOTH_MS));
        if !slow || !self.time_for(true) || child::stopped() {
            return Ok(());
        }
        (self.target, self.quick) = (true, true);
        let what = format!("at 1080p with {} Performance and Series S", self.round.upscaler);
        let end = self.outcome(&format!("every stop {what}"), set, false, true, |driver| {
            Tour::fps(&driver.options.stops, &[], driver.options.window_ms, false, false)
        });
        (self.target, self.quick) = (false, false);
        if matches!(end?, End::Lost | End::Froze) && matches!(self.round.verdict, Verdict::Held) {
            self.round.verdict = Verdict::Unfinished { why: format!("the card stopped {what}") };
        }
        Ok(())
    }

    fn stood_at(&self) -> Option<usize> {
        let launch = self.round.launches.last().filter(|launch| launch.died() && !launch.on_foot)?;
        let reached = launch.settled.iter().rev().find_map(|note| match note {
            Note::Settled { stop, .. } => Some(usize::from(*stop)),
            _ => None,
        });
        Some(reached.unwrap_or(0))
    }

    fn measure_without_it(&mut self, at: usize) -> Result<(), Failure> {
        let mut hunt = Hunt::after_a_stop(self.order.clone(), self.options.losses.saturating_sub(self.lost() + 1));
        let (mut bare, mut ran) = (true, None);
        if self.order.is_empty() || self.lost() + 1 >= self.options.losses || !self.time_for(true) || child::stopped() {
            return Ok(());
        }
        self.round.verdict = loop {
            let (off, whole) = match hunt.next() {
                Next::Whole(off) => (off, true),
                Next::Hold(off) => (off, bare),
                Next::Settled(verdict) => break self.told(verdict),
            };
            if !bare && !self.time_for(whole) {
                let why = format!("it ran out of its {} minutes", self.options.minutes);
                break hunt.so_far().map_or(Verdict::Unfinished { why }, |verdict| self.told(verdict));
            }
            let set = self.set(&off);
            let end = if whole {
                self.rebuilt.extend(bare.then_some(self.round.launches.len()));
                let why = if bare { SAFE_SIDE } else { WITHOUT };
                let mark_loading = bare && self.host == Host::Nvidia && self.options.marks
                    && self.round.launches.iter().any(|l| l.died() && l.reached.is_none() && l.xids.contains(&13));
                self.outcome(why, &set, mark_loading, true, |driver| {
                    Tour::fps(&driver.options.stops, &[], driver.options.window_ms, true, false)
                })?
            } else {
                let hold = self.hold();
                self.outcome(LOOKING, &set, false, false, |driver| Tour::hold(&driver.options.stops[at], hold))?
            };
            bare = false;
            if whole && matches!(end, End::Held | End::Caught) {
                ran = Some(set);
            }
            hunt.tried(match end {
                End::Held => Fate::Held,
                End::Caught => Fate::Caught,
                End::Lost | End::Froze => Fate::Lost,
                End::Stopped => break Verdict::Unfinished { why: "it was closed".into() },
                End::Broke => break Verdict::Unfinished { why: self.broke() },
            });
        };
        let Some(set) = ran.filter(|_| self.spare() && self.time_for(true) && !child::stopped()) else {
            return Ok(());
        };
        self.target = true;
        let why = self.target_named("every stop");
        let ran = self.outcome(&why, &set, false, true, |driver| {
            Tour::fps(&driver.options.stops, &[], driver.options.window_ms, true, false)
        });
        self.target = false;
        ran?;
        self.quicker(&set)
    }

    fn follow_it(&mut self, at: usize, set: &[bool]) -> Result<(), Failure> {
        if !self.spare() || !self.time_for(false) || child::stopped() {
            return Ok(());
        }
        let kept = (self.held, std::mem::take(&mut self.lines), self.complete);
        let tour = Tour::hold(&self.options.stops[at], self.hold());
        self.rebuilt.push(self.round.launches.len());
        self.follow = true;
        let followed = self.launch(FOLLOWING, set, true, false, tour);
        self.follow = false;
        (self.held, self.lines, self.complete) = kept;
        followed.map(drop)
    }

    fn told(&self, verdict: hunt::Verdict) -> Verdict {
        match verdict {
            hunt::Verdict::Held => Verdict::Held,
            hunt::Verdict::Elsewhere => Verdict::Elsewhere,
            hunt::Verdict::Among(off) => Verdict::Among { keys: self.keys(&off) },
            hunt::Verdict::Culprits { off, toured } => Verdict::Culprits { keys: self.keys(&off), toured },
        }
    }

    fn name_the_call(&mut self, at: usize, set: &[bool], target: bool) -> Result<(), Failure> {
        let named = self.round.launches.last().is_some_and(|launch| !launch.stuck.is_empty());
        if named || !self.spare() || !self.time_for(false) || child::stopped() {
            return Ok(());
        }
        let kept = (self.held, std::mem::take(&mut self.lines), self.complete);
        let tour = Tour::hold(&self.options.stops[at], self.hold());
        self.target = target;
        let named = self.launch(NAMING, set, true, false, tour);
        self.target = false;
        (self.held, self.lines, self.complete) = kept;
        named.map(drop)
    }

    fn target_named(&self, what: &str) -> String {
        format!("{what} at 1440p with {} Quality and Series S", self.round.upscaler)
    }

    fn broke(&self) -> String {
        let reason = self.round.launches.last().and_then(|launch| launch.reason.clone());
        reason.unwrap_or_else(|| "the title ended early".into())
    }

    fn over(mut self) -> Finished {
        self.round.minutes = self.began.elapsed().as_secs_f64() / 60.0;
        let lost = self.round.launches.iter().any(Launch::died);
        let whole = self.held >= 2 * self.options.stops.len();
        Finished { round: self.round, lines: self.lines, whole, lost, complete: self.complete }
    }

    pub(crate) fn run(mut self) -> Result<Finished, Failure> {
        if self.options.fps {
            return self.fps();
        }
        let mut hunt = Hunt::new(self.order.clone(), self.options.known, self.options.losses);
        let mut base = None;
        let mut survived = None;
        let mut marked = true;
        let verdict = loop {
            let (off, whole) = match hunt.next() {
                Next::Whole(off) => (off, true),
                Next::Hold(off) => (off, false),
                Next::Settled(verdict) => break self.told(verdict),
            };
            let first = self.round.launches.is_empty();
            if !first && !self.time_for(whole) {
                break Verdict::Unfinished { why: format!("it ran out of its {} minutes", self.options.minutes) };
            }
            let marks = marked && self.options.marks && !whole;
            let end = if whole {
                let why = if off.is_empty() { "the whole tour" } else { "the whole tour without what stops the card" };
                self.tour(why, &off, &off, marks)?
            } else {
                let (set, hold) = (self.set(&off), self.hold());
                self.outcome(LOOKING, &set, marks, false, |driver| Tour::hold(&driver.options.stops[0], hold))?
            };
            match end {
                End::Held | End::Caught => {
                    if whole {
                        base = Some((off.clone(), off));
                    } else {
                        survived.get_or_insert(off);
                    }
                    hunt.tried(if end == End::Held { Fate::Held } else { Fate::Caught });
                }
                End::Lost | End::Froze => {
                    marked &= first || !whole || !off.is_empty();
                    hunt.tried(Fate::Lost);
                }
                End::Stopped => break Verdict::Unfinished { why: "it was closed".into() },
                End::Broke => break Verdict::Unfinished { why: self.broke() },
            }
            if first
                && self.beside() == Some(false)
                && let Some(id) = self.round.arms.iter().position(|arm| arm.key == TURNS)
            {
                self.order.retain(|kept| *kept != id);
                hunt.forget(id);
            }
        };
        self.round.verdict = verdict;
        if self.options.known {
            self.unsaid(marked && self.options.marks)?;
        }
        let spare = self.spare();
        if let Some(off) = survived.filter(|_| base.is_none() && spare)
            && !child::stopped()
            && self.time_for(true)
            && matches!(self.tour("the whole tour on the safe side of every option", &off, &off, false)?, End::Held | End::Caught)
        {
            base = Some((off.clone(), off));
        }
        if let Some((off, culprits)) = base {
            let set = self.set(&off);
            let mut died = false;
            if self.options.target && !child::stopped() && self.time_for(true) {
                self.target = true;
                let window = self.options.window_ms;
                let why = self.target_named("the whole tour");
                let end = self.outcome(&why, &set, false, true, |driver| {
                    Tour::whole(&driver.options.stops, &[], window)
                });
                self.target = false;
                died = matches!(end?, End::Lost | End::Froze);
            }
            if !died {
                self.time_the_waves()?;
                died = self.round.launches.last().is_some_and(Launch::died);
            }
            let first = |driver: &Self| Tour::first(&driver.options.stops[0], driver.options.window_ms);
            let turns = |driver: &Self, id: usize| {
                let arm = &driver.round.arms[id];
                !arm.live && driver.may_flip(id, &set, &culprits) && (arm.key != TURNS || driver.beside() == Some(true))
            };
            if !died && (0..set.len()).any(|id| turns(&self, id)) && self.time_for(false) && !child::stopped() {
                died = matches!(self.outcome(AGAIN, &set, false, false, first)?, End::Lost | End::Froze);
            }
            let began = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_secs() as usize);
            let first_of_all: Vec<usize> = [TURNS]
                .iter()
                .chain(&PIXELS_ON_NVK)
                .filter(|_| self.host == Host::Nvk)
                .filter_map(|key| self.round.arms.iter().position(|arm| arm.key == *key))
                .collect();
            let rest = (0..set.len()).map(|at| (at + began) % set.len()).filter(|id| !first_of_all.contains(id));
            for id in first_of_all.iter().copied().chain(rest) {
                if !turns(&self, id) {
                    continue;
                }
                if died && !self.spare() || !self.time_for(false) || child::stopped() {
                    break;
                }
                let mut set = set.clone();
                set[id] = !set[id];
                let tour = first(&self);
                died |= self.launch(ONE_OPTION, &set, false, false, tour)?.died();
            }
        }
        Ok(self.over())
    }

    fn spare(&self) -> bool {
        self.lost() < self.options.losses
    }

    fn lost(&self) -> u32 {
        self.round.launches.iter().filter(|launch| launch.died()).count() as u32
    }

    fn unsaid(&mut self, marks: bool) -> Result<(), Failure> {
        if !self.spare() || !self.time_for(false) || child::stopped() {
            return Ok(());
        }
        let arms = &self.round.arms;
        let calm = self.round.launches.iter().all(|launch| launch.end == End::Held);
        let last = self.round.launches.last().is_some_and(Launch::died);
        let (keys, mut set, on): (Off, _, _) = match self.round.verdict {
            Verdict::Held if calm => ((0..arms.len()).filter(|&id| arms[id].guard && arms[id].on).collect(), self.set(&Off::new()), false),
            Verdict::Elsewhere if last => {
                let safe = self.order.iter().copied().collect();
                ((0..arms.len()).filter(|&id| arms[id].probe && !arms[id].on).collect(), self.set(&safe), true)
            }
            _ => return Ok(()),
        };
        if keys.is_empty() {
            return Ok(());
        }
        for &id in &keys {
            set[id] = on;
        }
        let hold = self.hold();
        let end = self.outcome(LOOKING, &set, marks, false, |driver| {
            Tour::hold(&driver.options.stops[0], hold)
        })?;
        let died = matches!(end, End::Lost | End::Froze);
        if died != on && (died || end == End::Held) {
            self.round.verdict = Verdict::Culprits { keys: self.keys(&keys), toured: !on };
        }
        Ok(())
    }

    fn hold(&self) -> u32 {
        let longest = self.round.launches.iter().filter(|launch| launch.died()).map(|launch| launch.alive_s).fold(0.0, f64::max);
        self.options.hold_s.max((3.0 * longest) as u32).min(300)
    }

    fn keys(&self, off: &Off) -> Vec<String> {
        off.iter().map(|&id| self.round.arms[id].key.clone()).collect()
    }
}

fn cut_short(round: &Round, launch: &Launch) -> Round {
    let mut round = round.clone();
    if matches!(round.verdict, Verdict::Unfinished { .. }) {
        round.verdict = Verdict::Unfinished { why: CUT_SHORT.to_owned() };
    }
    round.launches.push(launch.clone());
    round
}

fn gather(all: &mut Vec<Runaway>, ended: Runaway) {
    let same = |seen: &&mut Runaway| (seen.program, seen.at, seen.pace) == (ended.program, ended.at, ended.pace);
    if let Some(seen) = all.iter_mut().find(same) {
        seen.times += 1;
    } else if all.len() < 16 {
        all.push(ended);
    }
}

fn keep(all: &mut Vec<Stuck>, stuck: Stuck) {
    let same = |last: &Stuck| (last.programs, last.groups, &last.site) == (stuck.programs, stuck.groups, &stuck.site);
    if all.last().is_some_and(same) {
        all.pop();
    }
    if all.len() < 16 {
        all.push(stuck);
    }
}

pub(crate) fn stops() -> Vec<Stop> {
    [
        ("busydowntown", [-652.87, -182.82, 2.39]),
        ("golfisland", [723.04, 2385.31, 6.41]),
        ("busybeach", [2201.70, 1547.74, 2.58]),
    ]
    .into_iter()
    .map(|(name, at)| Stop { name: name.to_owned(), at })
    .collect()
}

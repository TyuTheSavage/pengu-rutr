use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use pengvin_core::measurement::PresentOutcome;
use pengvin_core::switch;
use pengvin_gpu::d3d12x::{building, compiled, pass_time, readback_probe, waves};
use pengvin_gpu::frame::{self, PresentSample};
use pengvin_gpu::vk::{stalls, tape};
use pengvin_runtime::route::scene::{At, SHOTS, Tick, Walk};

use super::{Cell, Compute, Drawn, Handoff, Note, Pass, Passes, Pixels, Queues, Runaway, Scratch, Stuck, Task, Wave, Waves};
use crate::run::channel::Message;

const CALM: Duration = Duration::from_secs(3);
const SOAK: Duration = Duration::from_millis(900);
const SHOT: Duration = Duration::from_secs(20);
const NEXT_FRAME: Duration = Duration::from_secs(2);
const JOBS: Duration = Duration::from_secs(5);
const DRAIN_FRAMES: u64 = 12;
const COUNTED_FRAMES: u64 = 3;
const WATCHED_FRAMES: u64 = 8;
const STAMPED_FRAMES: u64 = 10;
const WAVE_ROWS: usize = 160;
const STRETCH: Duration = Duration::from_millis(250);
const TICK_MOST: Duration = Duration::from_millis(100);
const STILL_M_S: f32 = 0.4;

#[derive(Debug, Clone)]
struct Window {
    stop: u8,
    frozen: bool,
    flipped: Option<String>,
    turn: u32,
    length: Duration,
    photo: bool,
    walk: bool,
    free: Option<Box<super::limits::Free>>,
}

#[derive(Debug, Clone)]
enum Op {
    Settle { stop: u8, most: Duration },
    Stay(Duration),
    Flip { name: String },
    Measure(Window),
    Passes { stop: u8, frames: u64, programs: bool },
    Waves { stop: u8, frames: u64 },
}

enum Doing {
    Next,
    Settling { stop: u8, since: Instant, most: Duration, calm: Instant, compiled: u64 },
    Staying { until: Instant },
    Soaking { until: Instant, window: Window },
    Free { until: Instant, window: Window, passive: Box<super::limits::Passive>, seen: Seen },
    Opening { until: Instant, window: Window },
    Measuring { until: Instant, window: Window, seen: Seen },
    Ending { until: Instant, last: Option<u64>, window: Window, seen: Seen },
    Closing { window: Window, seen: Seen },
    Checking { until: Instant, window: Window, compiled: u64, cell: Box<Cell> },
    Readback { until: Instant, frame: u64, cell: Box<Cell>, sample: readback_probe::Window },
    Photo { cell: Box<Cell>, taking: JoinHandle<Result<PathBuf, String>> },
    Watching { until: u64, stop: u8, frames: u64 },
    Stamping { until: u64, from: u64, stop: u8, programs: bool, card: Card, waves: Option<u64>, probe: Option<Box<super::limits::Opening>> },
    Waving { until: u64, from: u64, passes: Box<Passes> },
    Counting { until: u64, from: u64, passes: Box<Passes> },
    Reading { until: u64, passes: Box<Passes> },
}

#[derive(Clone, Copy)]
struct Card {
    sent: Option<u64>,
    scratch: Option<stalls::NvkScratch>,
}

impl Card {
    fn now() -> Self {
        Self { sent: pass_time::sent_to_compute(), scratch: stalls::nvk_scratch() }
    }

    fn queues(&self) -> Queues {
        let one = tape::one_queue() || !pengvin_gpu::settings::settings().compute_lanes;
        let turns = || std::env::var("NVK_DEBUG").is_ok_and(|words| words.split([',', ' ']).any(|word| word == "compute_turns"));
        let kind = |beside| if beside { Compute::Beside } else { Compute::Turns };
        Queues {
            asked: if one { Compute::Single } else { kind(!turns()) },
            ran: if one || self.sent.is_none() { Some(Compute::Single) } else { self.scratch.map(|scratch| kind(scratch.beside)) },
            compute_queue: self.sent.is_some(),
            sends: None,
        }
    }

    fn queues_since(&self, from: &Self, frames: f64) -> Queues {
        let sent = from.sent.zip(self.sent).map(|(from, to)| to.saturating_sub(from));
        let mut queues = self.queues();
        queues.sends = sent.map(|sent| sent as f64 / frames);
        if sent == Some(0) {
            queues.ran = Some(Compute::Single);
        }
        queues
    }
}

fn scratch(card: &Card) -> Option<Scratch> {
    let stalls::NvkScratch { pools, in_ram, retired, retired_in_ram, moves, .. } = card.scratch?;
    Some(Scratch { pools, in_ram, retired, retired_in_ram, moves })
}

struct Walker {
    walk: Option<Walk>,
    metres: [f32; 2],
    still: Duration,
    stretch: Duration,
}

impl Walker {
    fn start(tick: &Tick<'_>) -> Self {
        Self { walk: Walk::start(tick), metres: [0.0; 2], still: Duration::ZERO, stretch: Duration::ZERO }
    }

    fn look(&mut self, tick: &Tick<'_>, passed: Duration, left: Duration, length: Duration) {
        let Some(walk) = &mut self.walk else { return };
        walk.keep();
        self.stretch += passed.min(TICK_MOST);
        if self.stretch < STRETCH && !left.is_zero() {
            return;
        }
        let Some(metres) = walk.advance(tick) else {
            self.walk = None;
            return;
        };
        self.metres[usize::from(left < length / 2)] += metres;
        if metres < STILL_M_S * self.stretch.as_secs_f32() {
            self.still += self.stretch;
        }
        self.stretch = Duration::ZERO;
    }

    fn still_ms(&self) -> Option<f64> {
        self.walk.is_some().then(|| self.still.as_secs_f64() * 1e3)
    }
}

struct Seen {
    camera: Option<[[f32; 3]; 2]>,
    walker: Option<Walker>,
    opened: Instant,
    last_tick: Instant,
    tick_gap: Duration,
    window_ms: f64,
    built: u64,
    compiled: [u64; 2],
    working: bool,
    driver: Option<[u64; 3]>,
    card: Box<[Card; 2]>,
    moved_m: f32,
    turned: f32,
}

impl Seen {
    fn new(tick: &Tick<'_>, walk: bool) -> Self {
        Self {
            camera: tick.camera,
            walker: walk.then(|| Walker::start(tick)),
            opened: Instant::now(),
            last_tick: Instant::now(),
            tick_gap: Duration::ZERO,
            window_ms: 0.0,
            built: building().1,
            compiled: [compiled(); 2],
            working: false,
            driver: stalls::kept_ns(),
            card: Box::new([Card::now(); 2]),
            moved_m: 0.0,
            turned: 0.0,
        }
    }

    fn look(&mut self, camera: Option<[[f32; 3]; 2]>) {
        let away = |a: [f32; 3], b: [f32; 3]| (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2]);
        if let (Some([at, forward]), Some([now, facing])) = (self.camera, camera) {
            self.moved_m = self.moved_m.max(away(at, now));
            self.turned = self.turned.max(away(forward, facing));
        }
    }
}

struct Work {
    task: Option<u32>,
    ops: VecDeque<Op>,
    doing: Doing,
    history: Option<readback_probe::History>,
}

static HANDOFF: OnceLock<Handoff> = OnceLock::new();
static WORK: Mutex<Work> = Mutex::new(Work { task: None, ops: VecDeque::new(), doing: Doing::Next, history: None });

pub(crate) fn install(mut handoff: Handoff) {
    if let Some(ids) = handoff.suspects.take() {
        pengvin_gpu::vk::warps::watch(ids);
    }
    if let Some(pair) = handoff.address_notes {
        super::addresses::watch(pair);
    }
    let _ = HANDOFF.set(handoff);
    pengvin_runtime::route::scene::on_task(tick);
    pengvin_gpu::d3d12x::on_trail(|text| say(Note::Trail(text.to_owned())));
    pengvin_gpu::vk::context::on_fault(|text| say(Note::Trail(text.to_owned())));
    pengvin_gpu::vk::context::on_lost(name_faults);
    pengvin_gpu::d3d12x::marks::on_stuck(|stuck| {
        say(Note::Stuck(Stuck {
            seconds: stuck.seconds,
            kind: stuck.kind.to_owned(),
            site: stuck.site.map(str::to_owned),
            programs: stuck.programs,
            groups: stuck.groups,
            args_at: stuck.args_at,
            phase: stuck.phase.map(str::to_owned),
            phase_id: stuck.phase_id,
            started: stuck.started,
            ended: stuck.ended,
            standing: stuck.standing,
            before: stuck.before,
            draw: stuck.draw.map(|draw| Drawn {
                kind: draw.kind.to_owned(),
                programs: draw.programs,
                groups: draw.groups,
                phase: draw.phase.map(str::to_owned),
                phase_id: draw.phase_id,
                ended: draw.ended,
            }),
        }));
    });
    pengvin_gpu::d3d12x::loop_cap::on_ended(|ended| {
        say(Note::Runaway(Runaway {
            program: ended.program,
            at: ended.at,
            pace: ended.pace,
            group: ended.group,
            compared: ended.compared,
            times: 1,
        }));
    });
}

pub(crate) fn asked() -> bool {
    HANDOFF.get().is_some()
}

fn name_faults() {
    use pengvin_gpu::vk::context::describe_address;
    let arena = pengvin_gpu::um::nvidia_fault(None);
    if arena.is_none() && describe_address(0).is_none() {
        return;
    }
    for _ in 0..10 {
        let since = super::kernel::Since::at(std::time::SystemTime::now() - Duration::from_secs(20));
        let lines = since.told(&[]);
        let faults = if let Some(summary) = &arena {
            let faults = super::kernel::nvidia_fault_addresses(&lines);
            if faults.is_empty() {
                say(Note::Trail(summary.clone()));
                return;
            }
            faults
        } else {
            super::kernel::fault_addresses(&lines)
        };
        if faults.is_empty() {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        let matches = pengvin_gpu::vk::warps::matching(&faults);
        if !matches.is_empty() {
            say(Note::Trail(matches.join("\n")));
        }
        for at in faults {
            let said = describe_address(at).or_else(|| pengvin_gpu::um::nvidia_fault(Some(at))).unwrap_or_default();
            say(Note::Trail(format!("the card faulted at {at:#x}\n{said}")));
        }
        return;
    }
}

fn say(note: Note) {
    crate::tell(&Message::Round(Box::new(note)));
}

fn ops(task: &Task) -> VecDeque<Op> {
    match task.clone() {
        Task::Settle { stop, most_s } => [Op::Settle { stop, most: Duration::from_secs(most_s.into()) }].into(),
        Task::Stay { seconds } => [Op::Stay(Duration::from_secs(seconds.into()))].into(),
        Task::Window { stop, frozen, ms } => {
            let length = Duration::from_millis(ms.into());
            [Op::Measure(Window { stop, frozen, flipped: None, turn: 0, length, photo: frozen, walk: false, free: None })].into()
        }
        Task::Walk { stop } => [Op::Measure(Window {
            stop, frozen: false, flipped: None, turn: 0, length: Duration::from_secs(8), photo: false, walk: true, free: None,
        })].into(),
        Task::Flips { stop, switches, ms } => {
            let length = Duration::from_millis(ms.into());
            let window = |flipped, turn| Op::Measure(Window { stop, frozen: true, flipped, turn, length, photo: true, walk: false, free: None });
            let mut ops = VecDeque::from([window(None, 0)]);
            for (at, name) in switches.into_iter().enumerate() {
                let turn = 2 * at as u32;
                ops.push_back(Op::Flip { name: name.clone() });
                ops.push_back(window(Some(name.clone()), turn + 1));
                ops.push_back(Op::Flip { name });
                ops.push_back(window(None, turn + 2));
            }
            ops
        }
        Task::Passes { stop, frames, programs } => [Op::Passes { stop, frames: frames.into(), programs }].into(),
        Task::Waves { stop, frames } => [Op::Waves { stop, frames: frames.into() }].into(),
    }
}

fn threads() -> Vec<u32> {
    let running = std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten();
    running.filter_map(|thread| thread.file_name().to_str()?.parse().ok()).collect()
}

fn tick(tick: Tick<'_>) -> Result<At, String> {
    let handoff = HANDOFF.get().ok_or("no round")?;
    let mut work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    if work.task != Some(tick.task) {
        if work.task.is_none() && handoff.mark_loading {
            pengvin_gpu::d3d12x::marks::finish_loading();
        }
        let task = handoff.tasks.get(tick.task as usize).ok_or_else(|| format!("no task {}", tick.task))?;
        let threads = if work.task.is_none() { threads() } else { Vec::new() };
        say(Note::Began { task: tick.task, queues: Some(Card::now().queues()), threads });
        let history = (handoff.passive && matches!(task, Task::Flips { .. })).then(readback_probe::History::default);
        *work = Work { task: Some(tick.task), ops: ops(task), doing: Doing::Next, history };
    }
    loop {
        let doing = std::mem::replace(&mut work.doing, Doing::Next);
        if matches!(doing, Doing::Next) {
            let Some(op) = work.ops.pop_front() else { return Ok(At::Done) };
            work.doing = begin(op)?;
            continue;
        }
        let (next, at) = go_on(doing, handoff, &tick, work.history.as_mut())?;
        let over = matches!(next, Doing::Next);
        work.doing = next;
        if !over {
            return Ok(at);
        }
    }
}

fn begin(op: Op) -> Result<Doing, String> {
    let now = Instant::now();
    Ok(match op {
        Op::Settle { stop, most } => Doing::Settling { stop, since: now, most, calm: now, compiled: compiled() },
        Op::Stay(length) => Doing::Staying { until: now + length },
        Op::Flip { name } => {
            let switch = switch::find(&name).ok_or_else(|| format!("{name} is not in this build"))?;
            switch.flip(!switch.on());
            Doing::Next
        }
        Op::Measure(window) => Doing::Soaking { until: now + SOAK, window },
        Op::Passes { stop, frames, programs } => stamping(stop, frames, programs, None),
        Op::Waves { stop, frames } => {
            if !waves::watch() {
                say(Note::Passes(Passes { stop, programs: true, ..Passes::default() }));
                return Ok(Doing::Next);
            }
            pass_time::hold();
            Doing::Watching { until: frame::current() + WATCHED_FRAMES, stop, frames }
        }
    })
}

fn stamping(stop: u8, frames: u64, programs: bool, waves: Option<u64>) -> Doing {
    let detail = if programs { pass_time::Detail::Programs } else { pass_time::Detail::Passes };
    let card = Card::now();
    let probe = super::limits::Opening::now();
    if !pass_time::start(detail) || !sample() {
        pass_time::stop();
        super::limits::idle::stop();
        pengvin_gpu::vk::sent::take_sample();
        waves::stop();
        say(Note::Passes(Passes { stop, programs, ..Passes::default() }));
        return Doing::Next;
    }
    let from = frame::current();
    if probe.is_some() && programs && waves.is_none() {
        waves::watch_programs();
    }
    Doing::Stamping { until: from + frames, from, stop, programs, card, waves: waves.map(|frames| from + frames), probe }
}

fn open(window: Window, now: Instant) -> Result<(Doing, At), String> {
    if !sample() {
        return Err("something else is counting the frames".to_owned());
    }
    Ok((Doing::Opening { until: now + NEXT_FRAME, window }, At::Measuring))
}

fn show(cell: Box<Cell>, folder: Option<&pengvin_core::paths::Place>) -> (Doing, At) {
    let mut cell = cell;
    match folder.and_then(|folder| photo(folder, &mut cell)) {
        Some(taking) => (Doing::Photo { cell, taking }, At::Measuring),
        None => {
            say(Note::Cell(*cell));
            (Doing::Next, At::Measuring)
        }
    }
}

fn go_on(doing: Doing, handoff: &Handoff, tick: &Tick<'_>, history: Option<&mut readback_probe::History>) -> Result<(Doing, At), String> {
    let now = Instant::now();
    Ok(match doing {
        Doing::Next => (Doing::Next, At::Between),
        Doing::Settling { stop, since, most, calm, compiled: known } => {
            let ((left, built), compiled) = (building(), compiled());
            let calm = if compiled == known { calm } else { now };
            if left == 0 && now - calm >= CALM || now - since >= most {
                say(Note::Settled { stop, seconds: (now - since).as_secs_f64(), left, built });
                (Doing::Next, At::Between)
            } else {
                (Doing::Settling { stop, since, most, calm, compiled }, At::Between)
            }
        }
        Doing::Staying { until } if now < until => (Doing::Staying { until }, At::Between),
        Doing::Staying { .. } => (Doing::Next, At::Between),
        Doing::Soaking { until, window } if now < until => (Doing::Soaking { until, window }, At::Between),
        Doing::Soaking { window, .. } if handoff.passive && !window.frozen && !window.walk => {
            let passive = Box::new(super::limits::Passive::start());
            let seen = Seen::new(tick, false);
            let until = now + window.length.max(Duration::from_secs(8));
            (Doing::Free { until, window, passive, seen }, At::Measuring)
        }
        Doing::Free { until, mut window, mut seen, passive } => {
            seen.look(tick.camera);
            seen.tick_gap = seen.tick_gap.max(now - seen.last_tick);
            seen.last_tick = now;
            if now < until {
                (Doing::Free { until, window, passive, seen }, At::Measuring)
            } else {
                let (left, built) = building();
                let builds = compiled().saturating_sub(seen.compiled[0]).max(built.saturating_sub(seen.built)).max(left as u64);
                window.free = passive.finish(builds, seen.moved_m >= 0.1 || seen.turned >= 0.01, seen.tick_gap.as_nanos() as u64);
                open(window, now)?
            }
        }
        Doing::Soaking { window, .. } => open(window, now)?,
        Doing::Opening { until, window } if now < until && frame::current_present_attempt_id().is_none() => {
            (Doing::Opening { until, window }, At::Measuring)
        }
        Doing::Opening { window, .. } => {
            let seen = Seen::new(tick, window.walk);
            if window.walk {
                super::limits::idle::start();
            }
            (Doing::Measuring { until: now + window.length, window, seen }, At::Measuring)
        }
        Doing::Measuring { until, window, mut seen } => {
            seen.look(tick.camera);
            let passed = now - seen.last_tick;
            seen.tick_gap = seen.tick_gap.max(passed);
            seen.last_tick = now;
            if let Some(walker) = &mut seen.walker {
                walker.look(tick, passed, until.saturating_duration_since(now), window.length);
            }
            if now < until {
                (Doing::Measuring { until, window, seen }, At::Measuring)
            } else {
                seen.window_ms = (now - seen.opened).as_secs_f64() * 1e3;
                let last = frame::current_present_attempt_id();
                (Doing::Ending { until: now + NEXT_FRAME, last, window, seen }, At::Measuring)
            }
        }
        Doing::Ending { until, last, window, mut seen } => {
            seen.look(tick.camera);
            if now < until && frame::current_present_attempt_id() == last {
                (Doing::Ending { until, last, window, seen }, At::Measuring)
            } else {
                frame::begin_present_drain(RUN);
                super::limits::idle::stop();
                let (left, built) = building();
                seen.working = left > 0;
                seen.built = built.saturating_sub(seen.built);
                seen.compiled[1] = compiled();
                let kept = |(from, to): ([u64; 3], [u64; 3])| std::array::from_fn(|call| to[call].saturating_sub(from[call]));
                seen.driver = seen.driver.zip(stalls::kept_ns()).map(kept);
                seen.card[1] = Card::now();
                (Doing::Closing { window, seen }, At::Measuring)
            }
        }
        Doing::Closing { window, seen } => match frame::try_stop_present_sampling(RUN, false) {
            None => (Doing::Closing { window, seen }, At::Measuring),
            Some(taken) => {
                let cell = Box::new(cell(&window, &seen, &taken.samples, taken.newly_lost_events));
                let until = if seen.working { now + JOBS } else { now };
                (Doing::Checking { until, window, compiled: seen.compiled[0], cell }, At::Measuring)
            }
        },
        Doing::Checking { until, window, compiled, cell } if now < until && building().0 > 0 => {
            (Doing::Checking { until, window, compiled, cell }, At::Measuring)
        }
        Doing::Checking { window, compiled: from, mut cell, .. } => {
            if cell.compiling {
                cell.compiling = building().0 > 0;
                cell.compiled = Some(compiled().saturating_sub(from));
            }
            if history.is_some() {
                let sample = readback_probe::begin();
                (Doing::Readback { until: now + NEXT_FRAME, frame: frame::current() + 3, cell, sample }, At::Measuring)
            } else {
                show(cell, handoff.photos.as_ref().filter(|_| window.photo))
            }
        }
        Doing::Readback { until, frame, cell, sample } if now < until && frame::current() < frame => {
            (Doing::Readback { until, frame, cell, sample }, At::Measuring)
        }
        Doing::Readback { mut cell, sample, .. } => {
            cell.readback = history.and_then(|history| sample.finish(history, cell.flipped.as_deref())).map(Box::new);
            show(cell, handoff.photos.as_ref())
        }
        Doing::Photo { cell, taking } if !taking.is_finished() => (Doing::Photo { cell, taking }, At::Measuring),
        Doing::Photo { mut cell, taking } => {
            if !matches!(taking.join(), Ok(Ok(_))) {
                cell.photo = None;
            }
            say(Note::Cell(*cell));
            (Doing::Next, At::Between)
        }
        Doing::Watching { until, stop, frames } if frame::current() < until => {
            (Doing::Watching { until, stop, frames }, At::Measuring)
        }
        Doing::Watching { stop, frames, .. } => {
            waves::begin();
            (stamping(stop, STAMPED_FRAMES.min(frames), true, Some(frames)), At::Measuring)
        }
        Doing::Stamping { until, from, stop, programs, card, waves, probe } if frame::current() < until => {
            (Doing::Stamping { until, from, stop, programs, card, waves, probe }, At::Measuring)
        }
        Doing::Stamping { from, stop, programs, card, waves, probe, .. } => {
            if waves.is_some() { pass_time::hold() } else { pass_time::stop() }
            let frames = frame::current() - from;
            let taken = frame::stop_present_sampling(RUN).map(|taken| taken.samples).unwrap_or_default();
            let mut evidence = probe.map(|opening| opening.close(&taken));
            if programs && waves.is_none()
                && let Some(data) = evidence.as_mut()
                && let Some(rows) = waves::take_programs()
            {
                data.programs(rows);
            }
            let shown = figures(&taken);
            let passes = Passes {
                stop,
                programs,
                frames: frames as u32,
                evidence,
                frame_ms: shown.frame_ms,
                gpu_ms: shown.gpu_ms,
                queues: Some(Card::now().queues_since(&card, frames.max(1) as f64)),
                scratch: scratch(&card).map(|from| [from; 2]),
                ..Passes::default()
            };
            let passes = Box::new(passes);
            match waves {
                Some(until) => (Doing::Waving { until, from, passes }, At::Measuring),
                None => counting(passes),
            }
        }
        Doing::Waving { until, from, passes } if frame::current() < until => (Doing::Waving { until, from, passes }, At::Measuring),
        Doing::Waving { from, mut passes, .. } => {
            if let Some(taken) = waves::take() {
                let count = (frame::current() - from).max(1) as u32;
                passes.waves = Some(waved(&taken, count));
                if let Some(data) = &mut passes.evidence {
                    data.capture(taken, count);
                }
            }
            waves::stop();
            pass_time::stop();
            counting(passes)
        }
        Doing::Counting { until, from, passes } if frame::current() < until => (Doing::Counting { until, from, passes }, At::Measuring),
        Doing::Counting { from, mut passes, .. } => {
            pass_time::stop();
            let now = frame::current();
            passes.pixels = Some(Pixels { frames: (now - from) as u32, ..Pixels::default() });
            (Doing::Reading { until: now + DRAIN_FRAMES, passes }, At::Between)
        }
        Doing::Reading { until, passes } if frame::current() < until => (Doing::Reading { until, passes }, At::Between),
        Doing::Reading { mut passes, .. } => {
            passes.scratch = passes.scratch.zip(scratch(&Card::now())).map(|([from, _], to)| [from, to]);
            if let Some(taken) = pass_time::take() {
                let frames = f64::from(passes.frames.max(1));
                passes.lost = taken.lost;
                passes.full = taken.full;
                if let Some(data) = &mut passes.evidence {
                    data.measured(&taken, passes.frames, passes.waves.as_ref());
                }
                passes.rows = taken
                    .rows
                    .iter()
                    .take(if passes.programs { 160 } else { 64 })
                    .map(|row| Pass {
                        name: row.pass.to_owned(),
                        program: passes.programs.then_some(row.program),
                        ms: row.ns as f64 / 1e6 / frames,
                        times: f64::from(row.times) / frames,
                        beside_ms: row.beside_ns as f64 / 1e6 / frames,
                        shaded: None,
                        shown: None,
                    })
                    .collect();
            }
            if passes.pixels.is_some() {
                passes.pixels = pass_time::take_pixels().map(|drawn| pixels(&mut passes, &drawn));
            }
            passes.pages = pengvin_gpu::nvk_page_bytes();
            say(Note::Passes(*passes));
            (Doing::Next, At::Between)
        }
    })
}

fn counting(passes: Box<Passes>) -> (Doing, At) {
    let from = frame::current();
    if passes.programs && pass_time::count_pixels() {
        (Doing::Counting { until: from + COUNTED_FRAMES, from, passes }, At::Measuring)
    } else {
        (Doing::Reading { until: from + DRAIN_FRAMES, passes }, At::Between)
    }
}

fn waved(taken: &waves::Taken, count: u32) -> Waves {
    let frames = f64::from(count);
    let mut all: Vec<(&waves::Waves, [u64; 7])> = Vec::new();
    for row in taken.rows.iter().filter(|row| row.waves > 0) {
        let sums = [row.waves, row.lanes, row.helpers, row.ended, row.cycles, row.branch_samples, row.splits];
        match all.iter_mut().find(|(known, _)| (known.stage, &known.programs) == (row.stage, &row.programs)) {
            Some((known, all)) => {
                if row.waves > known.waves {
                    *known = row;
                }
                all.iter_mut().zip(sums).for_each(|(all, more)| *all += more);
            }
            None => all.push((row, sums)),
        }
    }
    all.sort_unstable_by_key(|(row, sums)| (std::cmp::Reverse(sums[4]), row.stage, row.programs.first().copied()));
    let rows = all.iter().take(WAVE_ROWS).map(|(row, [waves, lanes, helpers, ended, cycles, samples, split])| Wave {
        programs: row.programs.clone(),
        stage: stage_named(row.stage).to_owned(),
        waves: *waves as f64 / frames,
        lanes: *lanes as f64 / frames,
        helpers: *helpers as f64 / frames,
        lost: (*waves as f64 - *ended as f64) / frames,
        cycles: *cycles as f64 / (*ended).max(1) as f64,
        registers: row.registers,
        fits: row.fits,
        instructions: row.instructions,
        profile: row.profile,
        branch_samples: *samples,
        splits: *split,
    });
    Waves {
        frames: count,
        sms: taken.sms,
        busy_sms: taken.busy_sms,
        mhz: taken.mhz,
        missed: taken.missed,
        refused: taken.refused,
        rows: rows.collect(),
    }
}

pub(super) fn stage_named(stage: u32) -> &'static str {
    match stage {
        1 => "vertex",
        2 | 4 => "tessellation",
        8 => "geometry",
        16 => "pixel",
        32 => "compute",
        64 => "task",
        128 => "mesh",
        _ => "other",
    }
}

const UNTIMED: usize = 64;

fn pixels(passes: &mut Passes, drawn: &pass_time::Pixels) -> Pixels {
    let count = passes.pixels.map_or(1, |pixels| pixels.frames).max(1);
    let frames = f64::from(count);
    let mut sum = Pixels {
        frames: count,
        skipped: f64::from(drawn.skipped) / frames,
        lost: drawn.lost,
        full: drawn.full,
        ..Pixels::default()
    };
    let mut untimed = Vec::new();
    for row in &drawn.rows {
        let (shaded, shown) = (row.shaded as f64 / frames, row.shown as f64 / frames);
        sum.shaded += shaded;
        sum.shown += shown.min(shaded);
        let named = |pass: &Pass| pass.program == Some(row.program);
        let at = passes.rows.iter().position(|pass| named(pass) && pass.name == row.pass)
            .or_else(|| passes.rows.iter().position(named));
        if let Some(at) = at {
            let pass = &mut passes.rows[at];
            pass.shaded = Some(pass.shaded.unwrap_or(0.0) + shaded);
            pass.shown = Some(pass.shown.unwrap_or(0.0) + shown);
        } else if shaded >= 1.0 {
            untimed.push(Pass {
                name: row.pass.to_owned(),
                program: Some(row.program),
                ms: 0.0,
                times: 0.0,
                beside_ms: 0.0,
                shaded: Some(shaded),
                shown: Some(shown),
            });
        }
    }
    untimed.sort_unstable_by(|a, b| b.shaded.unwrap_or(0.0).total_cmp(&a.shaded.unwrap_or(0.0)));
    untimed.truncate(UNTIMED);
    passes.rows.extend(untimed);
    sum
}

const RUN: &str = "round";

fn sample() -> bool {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    static EPOCH: AtomicU64 = AtomicU64::new(1);
    let _ = frame::stop_present_sampling(RUN);
    frame::start_present_sampling(RUN, EPOCH.fetch_add(1, Relaxed), frame::monotonic_ns(), || SEQ.fetch_add(1, Relaxed))
}

fn photo(folder: &std::path::Path, cell: &mut Cell) -> Option<JoinHandle<Result<PathBuf, String>>> {
    static TAKEN: AtomicU64 = AtomicU64::new(0);
    let name = format!("{:04}.png", TAKEN.fetch_add(1, Relaxed));
    let path = folder.join(&name);
    let taking = std::thread::Builder::new().name("round-photo".into()).spawn(move || SHOTS.ask_and_wait(path, SHOT)).ok()?;
    cell.photo = Some(name);
    Some(taking)
}

fn middle(sorted: &[f64], share: f64) -> f64 {
    sorted.get(((sorted.len().saturating_sub(1)) as f64 * share).round() as usize).copied().unwrap_or(0.0)
}

fn figures(samples: &[PresentSample]) -> Cell {
    let mut shown: Vec<&PresentSample> = samples.iter().filter(|s| s.outcome == PresentOutcome::Accepted).collect();
    shown.sort_unstable_by_key(|s| s.at_ns);
    let mut times: Vec<f64> = shown.windows(2).filter(|pair| pair[0].present_id.checked_add(1) == Some(pair[1].present_id)
        && pair[1].at_ns > pair[0].at_ns).map(|pair| (pair[1].at_ns - pair[0].at_ns) as f64 / 1e6).collect();
    let mean = |pick: fn(&PresentSample) -> Option<u64>| {
        let values: Vec<f64> = shown.iter().filter_map(|s| pick(s)).map(|ns| ns as f64 / 1e6).collect();
        (values.len() * 2 >= shown.len().max(2)).then(|| values.iter().sum::<f64>() / values.len() as f64)
    };
    let count = shown.len().max(1) as f64;
    let sum: f64 = times.iter().sum();
    let frame_ms = if times.is_empty() { 0.0 } else { sum / times.len() as f64 };
    times.sort_unstable_by(f64::total_cmp);
    Cell {
        frames: times.len() as u32,
        frame_ms,
        median_ms: middle(&times, 0.5),
        p99_ms: middle(&times, 0.99),
        longest_ms: times.last().copied().unwrap_or(0.0),
        gpu_ms: mean(|s| s.timing.gpu_busy_ns),
        span_ms: mean(|s| s.timing.gpu_span_ns),
        gfx_ms: mean(|s| s.timing.gfx_busy_ns),
        cpu_ms: mean(|s| s.timing.cpu_busy_ns),
        draws: shown.iter().map(|s| s.draws as f64).sum::<f64>() / count,
        urgent: shown.iter().map(|s| s.urgent_compiles + s.urgent_links).sum(),
        ..Cell::default()
    }
}

fn cell(window: &Window, seen: &Seen, samples: &[PresentSample], dropped: u64) -> Cell {
    let figures = figures(samples);
    let frames = f64::from(figures.frames.max(1));
    let [from, to] = &*seen.card;
    Cell {
        free: window.free.clone(),
        idle: if window.walk { super::limits::idle::Idle::take(figures.frames).map(Box::new) } else { None },
        stop: window.stop,
        frozen: window.frozen,
        flipped: window.flipped.clone(),
        turn: window.turn,
        window_ms: Some(seen.window_ms),
        tick_gap_ms: Some(seen.tick_gap.as_secs_f64() * 1e3),
        builds: seen.built,
        compiled: Some(seen.compiled[1].saturating_sub(seen.compiled[0])),
        compiling: seen.working,
        dropped,
        moved_m: seen.moved_m,
        walked_m: seen.walker.as_ref().map(|walker| walker.metres),
        still_ms: seen.walker.as_ref().and_then(Walker::still_ms),
        turned: seen.turned,
        driver_ms: seen.driver.map(|calls| calls.map(|ns| ns as f64 / 1e6 / frames)),
        queues: Some(to.queues_since(from, frames)),
        scratch: scratch(from).zip(scratch(to)).map(|(from, to)| [from, to]),
        pages: pengvin_gpu::nvk_page_bytes(),
        ..figures
    }
}

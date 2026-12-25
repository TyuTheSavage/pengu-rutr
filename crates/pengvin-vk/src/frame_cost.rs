use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

use pengvin_probe::Mutex;
use pengvin_win32::time::{QPC_FREQUENCY, QueryPerformanceCounter};

use crate::frame::monotonic_ns;
use crate::vk::VkContext;

const LONGEST_FRAME_NS: u64 = 1_000_000_000;
const NS_PER_COUNT: u64 = 1_000_000_000 / QPC_FREQUENCY as u64;
const MOST_HOLDS: usize = 256;

static WATCHED: AtomicBool = AtomicBool::new(false);
static ROUND: AtomicU64 = AtomicU64::new(0);

static FRAMES: AtomicU64 = AtomicU64::new(0);
static ELAPSED: AtomicU64 = AtomicU64::new(0);
static HELD_AT_PRESENT: AtomicU64 = AtomicU64::new(0);
static HELD_AT_SIMULATION: AtomicU64 = AtomicU64::new(0);
static RECORDING: AtomicU64 = AtomicU64::new(0);
static CARD_FRAMES: AtomicU64 = AtomicU64::new(0);
static CARD: AtomicU64 = AtomicU64::new(0);

static RENDER_WAIT: OnceLock<[usize; 2]> = OnceLock::new();
static HOLDS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

#[derive(Clone, Copy)]
struct Since {
    round: u64,
    at: u64,
    waited: u64,
}

thread_local! {
    static WAITED: Cell<u64> = const { Cell::new(0) };
    static PRESENTED: Cell<Option<Since>> = const { Cell::new(None) };
    static RECORDED: Cell<Option<Since>> = const { Cell::new(None) };
    static SIMULATED: Cell<Option<Since>> = const { Cell::new(None) };
    static POLLED: Cell<Option<(u64, u64, u64)>> = const { Cell::new(None) };
}

pub(crate) fn watch(ctx: Option<&'static VkContext>) {
    if WATCHED.load(Relaxed) == ctx.is_some() {
        return;
    }
    crate::vk::card_clock::watch(ctx);
    ROUND.fetch_add(1, Relaxed);
    WATCHED.store(ctx.is_some(), Relaxed);
}

fn watched() -> bool {
    WATCHED.load(Relaxed)
}

pub struct Wait(Option<u64>);

impl Drop for Wait {
    fn drop(&mut self) {
        if let Some(began) = self.0 {
            held(began, monotonic_ns());
        }
    }
}

pub fn wait() -> Wait {
    Wait(watched().then(monotonic_ns))
}

fn held(began: u64, ended: u64) {
    WAITED.set(WAITED.get() + ended.saturating_sub(began));
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    if holds.len() == MOST_HOLDS {
        holds.remove(0);
    }
    holds.push((began, ended));
}

fn held_between(began: u64, ended: u64) -> u64 {
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    holds.sort_unstable();
    let mut counted = began;
    let mut held = 0;
    for &(from, to) in holds.iter() {
        let (from, to) = (from.max(counted), to.min(ended));
        if from < to {
            held += to - from;
            counted = to;
        }
    }
    holds.retain(|&(_, to)| to > ended);
    held
}

pub fn poll<T>(address: u64, target: u64, submitted: bool, look: impl FnOnce() -> T) -> T {
    if !submitted || !watched() {
        POLLED.set(None);
        return look();
    }
    let began = match POLLED.get() {
        Some((at, value, looked)) if (at, value) == (address, target) => looked,
        _ => monotonic_ns(),
    };
    let found = look();
    let now = monotonic_ns();
    held(began, now);
    POLLED.set(Some((address, target, now)));
    found
}

impl Since {
    fn now(at: u64) -> Self {
        Self { round: ROUND.load(Relaxed), at, waited: WAITED.get() }
    }

    fn until(self, now: Self) -> Option<(u64, u64)> {
        let took = now.at.saturating_sub(self.at);
        (self.round == now.round && took < LONGEST_FRAME_NS).then(|| (took, now.waited - self.waited))
    }
}

pub fn presented() {
    if !watched() {
        return;
    }
    let now = Since::now(monotonic_ns());
    if let Some((took, waited)) = PRESENTED.replace(Some(now)).and_then(|before| before.until(now)) {
        FRAMES.fetch_add(1, Relaxed);
        ELAPSED.fetch_add(took, Relaxed);
        HELD_AT_PRESENT.fetch_add(waited, Relaxed);
    }
}

pub fn watch_render_wait(counters: [usize; 2]) {
    let _ = RENDER_WAIT.set(counters);
}

fn render_wait() -> Option<(u64, u64)> {
    let counts = RENDER_WAIT.get()?.map(|at| unsafe { AtomicI64::from_ptr(at as *mut i64) }.load(Relaxed));
    let mut count = 0;
    unsafe { QueryPerformanceCounter(&mut count) };
    let now = monotonic_ns();
    let [began, ended] = counts.map(|then| now.saturating_sub((count - then).max(0) as u64 * NS_PER_COUNT));
    Some((began, ended))
}

pub(crate) fn simulation_ended() {
    if !watched() {
        return;
    }
    let held = render_wait().map_or(0, |(began, ended)| held_between(began, ended));
    let now = Since::now(monotonic_ns());
    if let Some((_, waited)) = SIMULATED.replace(Some(now)).and_then(|before| before.until(now)) {
        HELD_AT_SIMULATION.fetch_add(waited + held, Relaxed);
    }
}

pub(crate) fn recording_began() {
    RECORDED.set(watched().then(|| Since::now(monotonic_ns())));
}

pub(crate) fn recording_ended() {
    if let Some((took, waited)) = RECORDED.take().and_then(|began| began.until(Since::now(monotonic_ns()))) {
        RECORDING.fetch_add(took.saturating_sub(waited), Relaxed);
    }
}

pub(crate) fn card_worked(ns: u64) {
    CARD_FRAMES.fetch_add(1, Relaxed);
    CARD.fetch_add(ns, Relaxed);
}

fn ms_a_frame(ns: u64, frames: u64) -> f32 {
    (ns as f64 * 1e-6 / frames as f64) as f32
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Totals {
    frames: u64,
    elapsed: u64,
    held_at_present: u64,
    held_at_simulation: u64,
    recording: u64,
    card_frames: u64,
    card: u64,
}

pub(crate) fn totals() -> Totals {
    Totals {
        frames: FRAMES.load(Relaxed),
        elapsed: ELAPSED.load(Relaxed),
        held_at_present: HELD_AT_PRESENT.load(Relaxed),
        held_at_simulation: HELD_AT_SIMULATION.load(Relaxed),
        recording: RECORDING.load(Relaxed),
        card_frames: CARD_FRAMES.load(Relaxed),
        card: CARD.load(Relaxed),
    }
}

impl Totals {
    pub(crate) fn cpu_ms_since(self, before: Totals) -> Option<f32> {
        let frames = self.frames - before.frames;
        if frames == 0 {
            return None;
        }
        let elapsed = self.elapsed - before.elapsed;
        let held = (self.held_at_present - before.held_at_present)
            .max(self.held_at_simulation - before.held_at_simulation);
        let busy = elapsed.saturating_sub(held).max(self.recording - before.recording).min(elapsed);
        Some(ms_a_frame(busy, frames))
    }

    pub(crate) fn card_ms_since(self, before: Totals) -> Option<f32> {
        let frames = self.card_frames - before.card_frames;
        (frames != 0).then(|| ms_a_frame(self.card - before.card, frames))
    }
}

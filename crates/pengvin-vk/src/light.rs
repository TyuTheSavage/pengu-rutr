use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub use pengvin_core::measurement::{Batch, Frame, Gpu, Stage, System, Timing};

use crate::frame::{CompositionQuery, monotonic_ns};

mod system;

const OFF: u8 = 0;
const HISTORY: u8 = 1;
const CAPTURE: u8 = 2;
const SECOND: u64 = 1_000_000;
static ALLOCATIONS: AtomicBool = AtomicBool::new(false);

static STUDY_GPU: AtomicBool = AtomicBool::new(false);

pub fn enable_study_gpu() {
    STUDY_GPU.store(true, Relaxed);
}

pub fn allocations_enabled() -> bool {
    ALLOCATIONS.load(Relaxed)
}

pub fn enable_allocations() {
    ALLOCATIONS.store(true, Relaxed);
}

static MODE: AtomicU8 = AtomicU8::new(OFF);
static ORIGIN: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static MISSING_GPU: AtomicU64 = AtomicU64::new(0);
static EPOCH: AtomicU64 = AtomicU64::new(0);
pub const QUERY_EPOCH: u64 = u64::MAX;
static SEQUENCE: AtomicU64 = AtomicU64::new(0);
static SAMPLES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static EVENTS: OnceLock<SyncSender<Event>> = OnceLock::new();
static CONTROLS: OnceLock<SyncSender<Control>> = OnceLock::new();

enum Event {
    Frame(Frame, u64),
    Gpu(Gpu),
    Query(u64, Stage, Arc<CompositionQuery>),
}

enum Control {
    Toggle(u64),
    Flush(SyncSender<()>),
}

pub(crate) fn enabled() -> bool {
    MODE.load(Relaxed) != OFF
}
pub fn capturing() -> bool {
    MODE.load(Relaxed) == CAPTURE || (STUDY_GPU.load(Relaxed) && enabled())
}
pub fn available() -> bool {
    CONTROLS.get().is_some()
}

pub fn at_us() -> u64 {
    monotonic_ns().saturating_sub(ORIGIN.load(Relaxed)) / 1000
}
fn micros(ns: u64) -> u32 {
    (ns / 1000).min(u64::from(u32::MAX)) as u32
}

fn send(event: Event) {
    let counter = if matches!(event, Event::Frame(..)) {
        &DROPPED
    } else {
        &MISSING_GPU
    };
    if let Some(tx) = EVENTS.get()
        && tx.try_send(event).is_err()
    {
        counter.fetch_add(1, Relaxed);
    }
}

pub fn toggle() {
    if let Some(tx) = CONTROLS.get()
        && tx.try_send(Control::Toggle(at_us())).is_err()
    {
        tracing::warn!("performance capture unavailable");
    }
}

pub fn flush() {
    if let Some(tx) = CONTROLS.get() {
        let (ack, done) = mpsc::sync_channel(1);
        if tx.try_send(Control::Flush(ack)).is_ok() {
            let _ = done.recv_timeout(Duration::from_secs(2));
        }
    }
}

pub enum Counter {
    Simulation,
    Work,
    Queue,
    DisplayWait,
    FlipWait,
    Fence,
    Acquire,
    Present,
    Limiter,
    AntiLag,
    Compile,
    Link,
    FeedHost,
    DispatchX,
    Confirmed,
}
use Counter::*;
type Counters = [AtomicU64; Confirmed as usize + 1];
static COUNTERS: Counters = [const { AtomicU64::new(0) }; Confirmed as usize + 1];

impl Counter {
    pub fn add(self, value: u64) {
        if enabled() {
            self.add_to(&COUNTERS, value);
        }
    }
    fn add_to(self, counters: &Counters, value: u64) {
        counters[self as usize].fetch_add(value, Relaxed);
    }
    pub(crate) fn since(self, start: Option<u64>) {
        if let Some(start) = start {
            self.add(monotonic_ns().saturating_sub(start));
        }
    }
}

pub(crate) fn start() -> Option<u64> {
    enabled().then(monotonic_ns)
}

thread_local! {
    static LAST_CPU: std::cell::Cell<(u64,u64)> = const { std::cell::Cell::new((0,0)) };
}

pub(crate) fn simulation() {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0 {
        let ns = t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64;
        let epoch = EPOCH.load(Relaxed);
        let (old, last) = LAST_CPU.replace((epoch, ns));
        if last != 0 && old == epoch {
            Simulation.add(ns.saturating_sub(last));
        }
    }
}

static LAST_DRAWS: AtomicU64 = AtomicU64::new(0);
static OUTPUT: AtomicU64 = AtomicU64::new(0);
static HDR: AtomicBool = AtomicBool::new(false);

fn take_timing(counters: &Counters, draws: u32) -> Timing {
    let take = |counter: Counter| counters[counter as usize].swap(0, Relaxed);
    Timing {
        sim_cpu_us: micros(take(Simulation)),
        sim_to_present_us: micros(take(Work)),
        queue_us: micros(take(Queue)),
        display_wait_us: micros(take(DisplayWait)),
        flip_wait_us: micros(take(FlipWait)),
        fence_us: micros(take(Fence)),
        acquire_us: micros(take(Acquire)),
        present_us: micros(take(Present)),
        limiter_us: micros(take(Limiter)),
        anti_lag_us: micros(take(AntiLag)),
        urgent_compiles: take(Compile) as u32,
        urgent_links: take(Link) as u32,
        feed_host_us: Some(micros(take(FeedHost))),
        dispatch_x_calls: Some(take(DispatchX) as u32),
        draws,
    }
}

pub(crate) fn rendered(width: u32, height: u32, hdr: bool) {
    if !enabled() {
        return;
    }
    OUTPUT.store((u64::from(width) << 32) | u64::from(height), Relaxed);
    HDR.store(hdr, Relaxed);
    let first = SEQUENCE.fetch_add(1, Relaxed) == 0;
    if let Some(m) = pengvin_core::measurement::metric("cpu.frame_ms") {
        static PREVIOUS: AtomicU64 = AtomicU64::new(0);
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) } == 0 {
            let cpu = t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64;
            let previous = PREVIOUS.swap(cpu, Relaxed);
            if !first && previous > 0 && cpu >= previous {
                m.record((cpu - previous) as f64 / 1e6);
            }
        }
    }
    let draws = crate::frame::drawn();
    let delta = draws.saturating_sub(LAST_DRAWS.swap(draws, Relaxed));
    let timing = take_timing(&COUNTERS, delta as u32);
    let now = monotonic_ns().saturating_sub(ORIGIN.load(Relaxed));
    send(Event::Frame(Frame {
        interval_ns: None,
        output: [width, height],
        at_us: now / 1000,
        timing: (!first).then_some(timing),
        generated: crate::vk::framegen::generated() + crate::vk::dlssg::generated_frames(),
        confirmed: COUNTERS[Confirmed as usize].load(Relaxed),
    }, now));
}

pub(crate) fn history() {
    use pengvin_core::diagnostics::perf::shared::Gauge;
    use pengvin_core::diagnostics::perf::title;
    let generated = crate::vk::framegen::generated() + crate::vk::dlssg::generated_frames();
    let Some(frame) = title::frame(generated) else {
        return;
    };
    let budget = crate::d3d12x::accounts::cached_budget_sample();
    title::gauge(Gauge::VramUsed, budget.vram_used);
    title::gauge(Gauge::VramTotal, budget.vram_total);
    title::gauge(Gauge::GttUsed, budget.gtt_used);
    title::gauge(Gauge::GttTotal, budget.gtt_total);
    title::gauge(Gauge::Evicted, budget.evicted_vram);
    title::gauge(Gauge::Draws, crate::frame::drawn());
    title::gauge(Gauge::Frames, frame);
    title::gauges_done();
}

pub(crate) fn pacer(duration: u64, delay: u64) {
    if enabled() {
        send(Event::Gpu(Gpu {
            at_us: at_us(),
            stage: Stage::Pacer,
            duration_us: micros(duration),
            queue_delay_us: Some(micros(delay)),
        }));
    }
}

pub fn sample_gpu(stage: Stage) -> bool {
    capturing() && !crate::frame::samples_presents() && sample_stage(stage, &SEQUENCE, &SAMPLES)
}

fn sample_stage(stage: Stage, sequence: &AtomicU64, samples: &[AtomicU64; 3]) -> bool {
    let slot = match stage {
        Stage::GraphicsBatch => 0,
        Stage::ComputeBatch => 1,
        Stage::Composition => 2,
        Stage::Pacer => return false,
    };
    // Compute queues share a slot. Update the frame (32 bits), target (16)
    // and saturating batch count (16) together so only one queue can win.
    let mut sample = false;
    let updated = samples[slot].try_update(Relaxed, Relaxed, |state| {
        let frame = sequence.load(Relaxed);
        if frame == 0 || !frame.is_multiple_of(16) {
            return None;
        }
        let mut count = state as u16;
        let mut target = (state >> 16) as u16;
        if (state >> 32) as u32 != frame as u32 {
            // Bit reversal visits the start, middle, then quarters of the
            // previous sampled frame's batch range even in short captures.
            let fraction = ((frame / 16 - 1) as u16).reverse_bits();
            target = if stage == Stage::Composition {
                0
            } else {
                ((u32::from(fraction) * u32::from(count)) >> 16) as u16
            };
            count = 0;
        }
        sample = count == target;
        Some((frame << 32) | (u64::from(target) << 16) | u64::from(count.saturating_add(1)))
    });
    updated.is_ok() && sample
}

pub fn query(stage: Stage, query: Arc<CompositionQuery>) {
    send(Event::Query(at_us(), stage, query));
}

pub fn install(history: bool, deliver: fn(Batch) -> bool) -> std::io::Result<()> {
    let (events, rx) = mpsc::sync_channel(if history { 8192 } else { 1024 });
    let (controls, commands) = mpsc::sync_channel(8);
    if EVENTS.set(events).is_err() {
        return Ok(());
    }
    ORIGIN.store(monotonic_ns(), Relaxed);
    pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "pv-light",
        0,
        move || {
            crate::topology::pin_background_worker();
            let mut sampler = system::Sampler::default();
            let mut previous = None;
            let mut next = 0;
            let mut trigger: Option<u64> = None;
            let mut pending = Vec::new();
            let mut ack = None;
            let mut backlog = false;
            let baseline = if history { HISTORY } else { OFF };
            MODE.store(baseline, Relaxed);
            loop {
                let command = if backlog {
                    None
                } else if enabled() {
                    let wait = trigger.map_or(250_000, |at| {
                        (at + 30 * SECOND).saturating_sub(at_us()).min(250_000)
                    });
                    commands.recv_timeout(Duration::from_micros(wait)).ok()
                } else {
                    commands.recv().ok()
                };
                let now = at_us();
                let mut complete = trigger.is_some_and(|at| now >= at + 30 * SECOND);
                match command {
                    Some(Control::Toggle(at)) if trigger.is_none() => {
                        if !history {
                            EPOCH.fetch_add(1, Relaxed);
                            SEQUENCE.store(0, Relaxed);
                            for counter in COUNTERS.iter().chain(&SAMPLES) {
                                counter.store(0, Relaxed);
                            }
                        }
                        trigger = Some(at.max(1));
                        MODE.store(CAPTURE, Relaxed);
                        next = 0;
                        tracing::info!("performance capture started");
                    }
                    Some(Control::Toggle(_)) => complete = true,
                    Some(Control::Flush(done)) => {
                        ack = Some(done);
                        complete = trigger.is_some();
                    }
                    None => {}
                }
                if ack.is_some() {
                    MODE.store(OFF, Relaxed);
                    complete = trigger.is_some();
                } else if complete {
                    MODE.store(baseline, Relaxed);
                }
                let mut frames = Vec::new();
                let mut gpu = Vec::new();
                let mut drained = 0;
                while drained < 1024 {
                    match rx.try_recv() {
                        Ok(Event::Frame(mut frame, ns)) => {
                            let last = previous.replace(ns);
                            if frame.timing.is_some() {
                                frame.interval_ns = last.and_then(|start| ns.checked_sub(start));
                            }
                            frames.push(frame);
                        }
                        Ok(Event::Gpu(item)) => gpu.push(item),
                        Ok(Event::Query(at, stage, query)) => pending.push((at, stage, query)),
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                    drained += 1;
                }
                backlog = drained == 1024;
                if backlog && ack.is_some() { complete = false; }
                pending.retain(|(at, stage, query)| {
                    match query.duration_ns(now.saturating_sub(*at).saturating_add(250_000) * 1000)
                    {
                        Ok(Some(ns)) => gpu.push(Gpu {
                            at_us: *at,
                            stage: *stage,
                            duration_us: micros(ns),
                            queue_delay_us: None,
                        }),
                        Ok(None) if !complete && now < at + SECOND => return true,
                        _ => {
                            MISSING_GPU.fetch_add(1, Relaxed);
                        }
                    }
                    false
                });
                let system = (now >= next && (history || trigger.is_some())).then(|| {
                    next = now + SECOND;
                    sampler.read()
                });
                if (history || trigger.is_some())
                    && !deliver(Batch {
                        at_us: now,
                        trigger_us: trigger,
                        complete,
                        frames,
                        gpu,
                        system,
                        dropped: DROPPED.swap(0, Relaxed),
                        missing_gpu: MISSING_GPU.swap(0, Relaxed),
                    })
                {
                    MODE.store(OFF, Relaxed);
                    break;
                }
                if complete {
                    trigger = None;
                    if !history {
                        sampler = system::Sampler::default();
                    }
                    tracing::info!("performance capture finished");
                }
                if !backlog && let Some(done) = ack.take() {
                    MODE.store(OFF, Relaxed);
                    let _ = done.send(());
                    break;
                }
            }
        },
    )?;
    let _ = CONTROLS.set(controls);
    Ok(())
}

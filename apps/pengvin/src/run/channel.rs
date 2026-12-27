use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, Write};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use pengvin_core::bench_stats::{self, Present, SegmentBoundary, ShaderObjectCache};
use pengvin_gpu::frame::{
    PresentSample, PresentSamples, begin_present_drain, drain_present_samples, latest_present_id,
    start_present_sampling, stop_present_sampling, try_stop_present_sampling,
};
use pengvin_runtime::script_hook::{
    BenchmarkExportAck, BenchmarkFlightEvent, BenchmarkFlightHooks, BenchmarkOrigin, BenchmarkResults,
    BenchmarkRunOutcome, BenchmarkSessionEvent, BenchmarkSessionHooks, BenchmarkStart,
    install_benchmark_flight_hooks, install_benchmark_present_id_reader,
    install_benchmark_session_hooks, restore_after_benchmark, show_benchmark_results,
    update_benchmark_results_export,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::session::ResultsPresentation;
use crate::benchmark::{
    Event, EventKind, FocusLoss, HudSamplerSpan, MonotonicNs, RouteHash, RunOutcome, Segment,
    measured_hud_levels,
};

pub use pengvin_core::measurement::Progress;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "message", rename_all = "snake_case")]
pub enum Message {
    Diagnostic(crate::diagnostics::Runtime),
    StartupError { step: pengvin_core::diagnostics::StartupStep },
    OtherDriver,
    Coverage {
        first: bool,
        all: bool,
        poisoned: Option<String>,
    },
    Readings {
        data: pengvin_core::measurement::Readings,
    },
    Probed {
        hash: Option<String>,
        micros: u64,
        peak_ram: u64,
        cached: bool,
    },
    Performance {
        batch: Box<pengvin_gpu::light::Batch>,
    },
    Round(Box<crate::benchmark::round::Note>),
    Dispatches {
        rows: Vec<[u64; 6]>,
        paths: Vec<pengvin_core::measurement::ComputePath>,
    },
    BenchmarkPrepare {
        request: u64,
    },
    BenchmarkRun {
        run_id: String,
        payload: Box<Message>,
    },
    BenchmarkStarted {
        epoch: u64,
        hash: Option<RouteHash>,
        launch: bool,
        shader_object_cache: Option<ShaderObjectCache>,
    },
    BenchmarkCacheOpened { cache: ShaderObjectCache },
    BenchmarkStartupTimedOut,
    BenchmarkAbandoned,
    BenchmarkMenu { graphics: crate::benchmark::provenance::MenuGraphics },
    Started,
    Progress(Progress),
    Checkpoint,
    /// The title completed a close requested for a fresh launch.
    Restart,
    Finished,
    Failed { why: String },
    DeviceLost { why: String },
    CardStopped { at: String },
    OutOfMemory { available_mib: u64, ram_mib: u64 },
    FileFault { file: String, fault: pengvin_core::diagnostics::FileFault },
    Note { note: String },
    MapLimit { most: u64 },
    GpuFault { title: Box<pengvin_core::diagnostics::gpu::Title> },
    View(pengvin_core::measurement::view::View),
    RouteMarker { at_us: u64 },
    RouteProgress { permille: u32 },
    Dwell { entering: bool, at_us: u64 },
    RouteDone,
    RouteLost { why: String },
    BenchmarkRoute {
        hash: RouteHash,
    },
    BenchmarkTitle {
        build_id: String,
    },
    BenchmarkGpu {
        vendor: u32,
        device: u32,
        name: String,
    },
    BenchmarkDisplay {
        output: [u32; 2],
        render: [u32; 2],
        upscaler: String,
        frame_generation: bool,
    },
    BenchmarkFrameGeneration {
        active: bool,
    },
    BenchmarkEvent {
        event: Event,
    },
    BenchmarkFlush {
        seq: u64,
        at_ns: MonotonicNs,
        lost_events: u64,
        no_present_progress: bool,
    },
}

pub struct Channel(Mutex<File>);

impl Channel {
    pub fn adopt(fd: RawFd) -> Self {
        Self(Mutex::new(File::from(unsafe { OwnedFd::from_raw_fd(fd) })))
    }

    pub fn flush_instruments(&self) {
        use pengvin_core::measurement::{Readings, instruments};
        let data = instruments::drain();
        if data.rows.is_empty() {
            if data.dropped > 0 {
                self.send(&Message::Readings { data });
            }
            return;
        }
        for (i, rows) in data.rows.chunks(128).enumerate() {
            let dropped = if i == 0 { data.dropped } else { 0 };
            self.send(&Message::Readings {
                data: Readings {
                    rows: rows.to_vec(),
                    dropped,
                    ..Default::default()
                },
            });
        }
    }

    pub fn send(&self, message: &Message) {
        let _ = self.write(message);
    }

    pub fn write(&self, message: &Message) -> std::io::Result<()> {
        self.deliver(message).1
    }

    /// Writes one message line and says how much of it reached the channel.
    pub(crate) fn deliver(&self, message: &Message) -> (Delivery, std::io::Result<()>) {
        let mut line = match serde_json::to_string(message) {
            Ok(line) => line,
            Err(error) => return (Delivery::Nothing, Err(error.into())),
        };
        line.push('\n');
        let mut file = self.0.lock().unwrap_or_else(|p| p.into_inner());
        write_line(&mut *file, line.as_bytes())
    }
}

/// How much of one message line reached the channel: a partial line breaks the framing after it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Delivery {
    #[default]
    Nothing,
    Whole,
    Partial,
}

fn write_line(out: &mut impl Write, line: &[u8]) -> (Delivery, std::io::Result<()>) {
    let mut written = 0;
    let failed = |written: usize, error| (if written == 0 { Delivery::Nothing } else { Delivery::Partial }, Err(error));
    while written < line.len() {
        match out.write(&line[written..]) {
            Ok(0) => return failed(written, io::ErrorKind::WriteZero.into()),
            Ok(count) => written += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return failed(written, error),
        }
    }
    (Delivery::Whole, Ok(()))
}

pub fn listen(from: impl Read, mut heard: impl FnMut(Message, u64)) -> u64 {
    let mut lost = 0;
    for line in BufReader::new(from).lines() {
        let Ok(line) = line else {
            return lost + 1;
        };
        match serde_json::from_str(&line) {
            Ok(message) => heard(message, lost),
            Err(_) => lost += 1,
        }
    }
    lost
}

pub fn handoff<T: DeserializeOwned>(fd: RawFd) -> Result<T, String> {
    let mut text = String::new();
    let mut file = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    file.rewind()
        .and_then(|()| file.read_to_string(&mut text))
        .map_err(|error| format!("reading what the run handed over: {error}"))?;
    serde_json::from_str(&text).map_err(|error| format!("what the run handed over: {error}"))
}

const ACK_TIMEOUT: Duration = Duration::from_secs(30);
const DELIVERIES: u32 = 3;

static SINK: OnceLock<BenchmarkSink> = OnceLock::new();
static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);

struct BenchmarkSink {
    channel: &'static Channel,
    ack: Mutex<BufReader<UnixStream>>,
    origin_ns: u64,
    silent: bool,
    interactive: bool,
    preparations: AtomicU64,
    prepared: AtomicBool,
    pump_started: Once,
    /// Whether the threads that send every run message and finish every interactive run are running.
    pump_alive: AtomicBool,
    /// A run was lost before its flush and the host did not confirm its end, so it refuses new runs.
    stranded: AtomicBool,
    /// Run messages the pump could not write; the run's flush counts them, after the pump's last write.
    sent_lost: AtomicU64,
    wake: Condvar,
    finish_wake: Condvar,
    /// Taken under `state` and held while writing without it, so a flush never overtakes samples.
    /// Lock order: `writing` before `ack`, and a terminal message releases it before awaiting its reply.
    writing: Mutex<()>,
    state: Mutex<SinkState>,
}

#[derive(Default)]
struct SinkState {
    next_route: Option<RouteHash>,
    fidelityfx: Option<([u32; 2], [u32; 2], String)>,
    run: Option<Producer>,
    /// Ended interactive runs the finisher still has to flush, oldest first.
    finishing: VecDeque<FinishJob>,
}

struct Producer {
    id: String,
    origin: BenchmarkOrigin,
    lost: u64,
    presents: Vec<PresentSample>,
    shown_presents: Vec<pengvin_gpu::frame::ShownPresent>,
    hud_samples: Vec<pengvin_gpu::frame::HudSample>,
    hud_sampler_incomplete: bool,
    boundaries: Vec<SegmentBoundary>,
    focus_losses: Vec<FocusLoss>,
    measured: bool,
    upscaling: Option<(pengvin_gpu::upscaler::Dispatch, u64)>,
    rush_hour: bool,
    peak_vram: Option<u64>,
    next_memory: Instant,
    sampling: bool,
    /// The generated frames counted when the measured part began.
    generated_before: Option<u64>,
    /// Whether the measured part had generated frames, or for a run without a whole one, whether frame generation
    /// served the title when sampling stopped: it may resume after.
    generated: Option<bool>,
    no_present_progress: bool,
    /// The run's messages in order, not sent yet: only the pump and the run's flush send them.
    unsent: Vec<Message>,
}

pub(crate) fn install_benchmark(
    benchmark: &super::session::TitleBenchmark,
    channel: &'static Channel,
) -> anyhow::Result<()> {
    let super::session::TitleBenchmark { origin_ns, ack_fd, presentation, interactive, boot_limit } = *benchmark;
    let ack = UnixStream::from(unsafe { OwnedFd::from_raw_fd(ack_fd) });
    if unsafe { libc::fcntl(ack_fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let silent = presentation == ResultsPresentation::Silent;
    pengvin_runtime::script_hook::set_benchmark_results_silent(silent);
    SINK.set(BenchmarkSink {
        channel,
        ack: Mutex::new(BufReader::new(ack)),
        origin_ns,
        silent,
        interactive,
        preparations: AtomicU64::new(0),
        prepared: AtomicBool::new(!interactive),
        pump_started: Once::new(),
        pump_alive: AtomicBool::new(false),
        stranded: AtomicBool::new(false),
        sent_lost: AtomicU64::new(0),
        wake: Condvar::new(),
        finish_wake: Condvar::new(),
        writing: Mutex::new(()),
        state: Mutex::default(),
    })
    .ok()
    .ok_or_else(|| anyhow::anyhow!("benchmark child sink already installed"))?;
    install_benchmark_flight_hooks(BenchmarkFlightHooks {
        origin_ns,
        boot_limit,
        route_hash,
        event: |_, _| {},
        accepted_presents,
        flush: || {},
    })
    .ok()
    .ok_or_else(|| anyhow::anyhow!("benchmark flight hooks already installed"))?;
    if !interactive {
        pengvin_gpu::d3d12x::on_shader_object_cache_opened(report_shader_object_cache_opened);
    }
    install_benchmark_session_hooks(BenchmarkSessionHooks {
        session: super::session::flight_session,
        prepare: prepare_benchmark,
        observe_shader_object_cache: pengvin_gpu::d3d12x::shader_object_cache,
        start_present_sampling: start_run,
        stop_present_sampling: finish_run,
        event: session_event,
    })
    .ok()
    .ok_or_else(|| anyhow::anyhow!("benchmark session hooks already installed"))?;
    install_benchmark_present_id_reader(latest_present_id)
        .ok()
        .ok_or_else(|| anyhow::anyhow!("benchmark present reader already installed"))?;
    pengvin_gpu::vk::on_physical_device_selected(report_physical_device);
    Ok(())
}

fn report_physical_device(vendor: u32, device: u32, name: &str) {
    let Some(sink) = SINK.get() else {
        return;
    };
    sink.channel.send(&Message::BenchmarkGpu {
        vendor,
        device,
        name: name.to_owned(),
    });
}

pub(crate) fn benchmark_title_loaded(info: &pengvin_pe::ImageInfo) -> anyhow::Result<()> {
    let Some(sink) = SINK.get() else {
        return Ok(());
    };
    let build_id = pengvin_runtime::script_hook::benchmark_title_build_id(info);
    if let Err(error) = sink.channel.write(&Message::BenchmarkTitle { build_id }) {
        if !sink.interactive {
            return Err(error.into());
        }
        tracing::warn!(%error, "could not report the title build to the benchmark host");
    }
    Ok(())
}

fn report_shader_object_cache_opened(cache: ShaderObjectCache) {
    sink().channel.send(&Message::BenchmarkCacheOpened { cache });
}

/// Reports the display values the title ended up running with, after its own FSR and
/// aspect-ratio patches decided what the requested settings actually mean.
pub(crate) fn benchmark_display(
    output: [u32; 2],
    render: [u32; 2],
    upscaler: String,
    frame_generation: bool,
) {
    let Some(sink) = SINK.get() else {
        return;
    };
    let upscaler = if let Some((_, quality)) = upscaler.split_once(':') {
        sink.state().fidelityfx = Some((output, render, quality.to_owned()));
        String::new()
    } else {
        upscaler
    };
    sink.channel.send(&Message::BenchmarkDisplay {
        output,
        render,
        upscaler,
        frame_generation,
    });
}

/// Reports whether the title's frame generation is served at runtime: the swapchain can give it up
/// after boot decided the display report's estimate, so the last value before the flush covers the
/// run.
pub(crate) fn benchmark_frame_generation(active: bool) {
    let Some(sink) = SINK.get() else {
        return;
    };
    sink.channel.send(&Message::BenchmarkFrameGeneration { active });
}

pub(crate) fn play_frame_generation(active: bool) {
    if SINK.get().is_some_and(|sink| sink.interactive && !sink.pump_started.is_completed()) {
        benchmark_frame_generation(active);
    }
}

fn prepare_benchmark() -> Result<(), String> {
    prepare_on(sink())
}

fn prepare_on(sink: &'static BenchmarkSink) -> Result<(), String> {
    if sink.stranded.load(Ordering::Acquire) {
        return Err("an earlier benchmark run could not be ended with the host; restart the title to benchmark".into());
    }
    // Every shown run (a card) is finished by the pump; only a silent run flushes inline.
    if !sink.silent && !sink.pump_alive() {
        return Err("the benchmark evidence worker could not start; restart the title to benchmark".into());
    }
    if sink.prepared.load(Ordering::Acquire) {
        return Ok(());
    }
    let request = sink.preparations.fetch_add(1, Ordering::Relaxed);
    match sink.acknowledgement(&format!("prepare-{request}"), ACK_TIMEOUT, || {
        sink.channel.write(&Message::BenchmarkPrepare { request })
    }) {
        Ok(reply) if reply == "ready" => {
            sink.prepared.store(true, Ordering::Release);
            Ok(())
        }
        Ok(_) => Err("benchmark host could not prepare the session; see the run log".into()),
        Err(error) => Err(format!("benchmark preparation was not confirmed: {error}")),
    }
}

fn sink() -> &'static BenchmarkSink {
    SINK.get()
        .expect("benchmark flight hooks require an installed sink")
}

fn next_seq() -> u64 {
    NEXT_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// An outbox entry as the channel carries it: the session-wide frame generation sample goes unwrapped.
fn outbound(run_id: &str, message: Message) -> Message {
    match message {
        Message::BenchmarkFrameGeneration { .. } | Message::BenchmarkDisplay { .. } => message,
        payload => Message::BenchmarkRun { run_id: run_id.into(), payload: Box::new(payload) },
    }
}

/// Takes a batch into the run; its present events wait in the outbox.
fn absorb(run: &mut Producer, batch: Option<PresentSamples>) {
    let Some(batch) = batch else { return };
    run.lost += batch.newly_lost_events;
    run.hud_samples.extend(batch.hud_samples);
    run.hud_sampler_incomplete |= batch.hud_sampler_incomplete;
    run.shown_presents.extend(batch.shown_presents);
    for sample in batch.samples {
        run.presents.push(sample);
        run.unsent.push(Message::BenchmarkEvent { event: sample.into() });
    }
}

impl Producer {
    fn new(id: &str, origin: BenchmarkOrigin, sampling: bool) -> Self {
        Self {
            id: id.into(),
            origin,
            sampling,
            generated_before: None,
            generated: None,
            lost: u64::from(!sampling),
            presents: Vec::new(),
            shown_presents: Vec::new(),
            hud_samples: Vec::new(),
            hud_sampler_incomplete: !sampling,
            boundaries: Vec::new(),
            focus_losses: Vec::new(),
            measured: false,
            upscaling: None,
            rush_hour: false,
            peak_vram: None,
            next_memory: Instant::now(),
            no_present_progress: false,
            unsent: Vec::new(),
        }
    }
}

impl BenchmarkSink {
    fn state(&self) -> std::sync::MutexGuard<'_, SinkState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn elapsed(&self) -> MonotonicNs {
        MonotonicNs(crate::benchmark::cli::now_ns().saturating_sub(self.origin_ns))
    }

    fn write(&self, run: &mut Producer, payload: Message) -> std::io::Result<()> {
        self.channel
            .write(&Message::BenchmarkRun {
                run_id: run.id.clone(),
                payload: Box::new(payload),
            })
            .inspect_err(|_| run.lost += 1)
    }

    fn event(&self, run: &mut Producer, at_ns: MonotonicNs, kind: EventKind) {
        let _ = self.write(
            run,
            Message::BenchmarkEvent {
                event: Event {
                    seq: next_seq(),
                    at_ns,
                    kind,
                },
            },
        );
    }

    fn presents(&self, run: &mut Producer, batch: Option<PresentSamples>) {
        absorb(run, batch);
        for message in std::mem::take(&mut run.unsent) {
            if self.channel.write(&outbound(&run.id, message)).is_err() {
                run.lost += 1;
            }
        }
    }

    /// The write turn, waiting for it after `contended` when another writer holds it.
    fn write_turn(&self, contended: impl FnOnce()) -> std::sync::MutexGuard<'_, ()> {
        self.try_writing().unwrap_or_else(|| {
            contended();
            self.writing.lock().unwrap_or_else(|error| error.into_inner())
        })
    }

    /// The write turn, unless the finish worker is flushing an earlier run; then the pump waits a tick.
    fn try_writing(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.writing.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(error)) => Some(error.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// The write turn for a flush, after the pump's batch; `contended` runs before it waits for the pump.
    fn flush_writes(
        &self,
        run: &mut Producer,
        samples: Option<PresentSamples>,
        contended: impl FnOnce(),
    ) -> std::sync::MutexGuard<'_, ()> {
        let writing = self.write_turn(contended);
        run.lost += self.sent_lost.swap(0, Ordering::Relaxed);
        self.presents(run, samples);
        writing
    }

    /// Writes one run's messages without `state`, so the script thread never waits on the channel.
    fn send_unlocked(&self, writing: std::sync::MutexGuard<'_, ()>, run_id: &str, messages: Vec<Message>) {
        let sent = messages.into_iter().map(|message| self.channel.write(&outbound(run_id, message)));
        let lost = sent.filter(Result::is_err).count() as u64;
        self.sent_lost.fetch_add(lost, Ordering::Relaxed);
        drop(writing);
    }

    /// Starts the pump and the finisher once; false when either could not start, or one stopped.
    fn pump_alive(&'static self) -> bool {
        self.pump_started.call_once(|| {
            // Alive before either starts, so a worker that stops at once is not marked alive after.
            self.pump_alive.store(true, Ordering::Release);
            let spawn = |name: &'static str, work: fn(&'static Self)| {
                std::thread::Builder::new().name(name.into()).spawn(move || {
                    let _ = catch_unwind(AssertUnwindSafe(|| work(self)));
                    self.worker_stopped(name);
                })
            };
            if let Err(error) = spawn(EVIDENCE_WORKER, Self::pump).and_then(|_| spawn(FINISH_WORKER, Self::finisher)) {
                self.pump_alive.store(false, Ordering::Release);
                tracing::error!(%error, "could not start the benchmark evidence worker");
            }
        });
        self.pump_alive.load(Ordering::Acquire)
    }

    fn finisher(&'static self) {
        let mut state = self.state();
        loop {
            let Some(job) = state.finishing.pop_front() else {
                state = self.finish_wake.wait(state).unwrap_or_else(|error| error.into_inner());
                continue;
            };
            drop(state);
            flush_shown(job, CARD, flush_run);
            finished_one();
            state = self.state();
        }
    }

    fn pump(&'static self) {
        let mut state = self.state();
        loop {
            let Some(run) = state.run.as_mut() else {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
                continue;
            };
            if run.sampling {
                absorb(run, drain_present_samples(&run.id));
                let batch = stop_sampling(run, pengvin_gpu::frame_generation_running, |id| {
                    try_stop_present_sampling(id, false)
                });
                absorb(run, batch);
            }
            if !run.unsent.is_empty()
                && let Some(writing) = self.try_writing()
            {
                let messages = std::mem::take(&mut run.unsent);
                let id = run.id.clone();
                drop(state);
                self.send_unlocked(writing, &id, messages);
                state = self.state();
            }
            let Some(run) = state.run.as_mut() else { continue };
            if run.measured && Instant::now() >= run.next_memory {
                let id = run.id.clone();
                drop(state);
                let sample = Memory::read();
                state = self.state();
                if let Some(run) = state
                    .run
                    .as_mut()
                    .filter(|run| run.id == id && run.measured)
                    && let Some(writing) = self.try_writing()
                {
                    run.peak_vram = run.peak_vram.max(sample.process_vram);
                    run.next_memory = Instant::now() + Duration::from_secs(1);
                    let message = Message::BenchmarkEvent {
                        event: Event {
                            seq: next_seq(),
                            at_ns: self.elapsed(),
                            kind: EventKind::Resources {
                                ram_bytes: sample.ram,
                                vram_bytes: sample.process_vram,
                                vram_estimated: sample.vram_estimated,
                                card_vram_bytes: sample.card_vram,
                            },
                        },
                    };
                    drop(state);
                    self.send_unlocked(writing, &id, vec![message]);
                    state = self.state();
                }
            }
            (state, _) = self
                .wake
                .wait_timeout(state, Duration::from_millis(100))
                .unwrap_or_else(|error| error.into_inner());
        }
    }
}

fn route_hash(hash: String) {
    sink().state().next_route = Some(RouteHash(hash));
}

fn benchmark_hud_now() -> u64 {
    sink().elapsed().0
}

fn start_run(start: &BenchmarkStart<'_>) {
    let BenchmarkStart { run_id, epoch, origin, launch, shader_object_cache } = *start;
    let sink = sink();
    sink.pump_alive();
    let mut state = sink.state();
    if state.run.is_some() {
        return;
    }
    NEXT_SEQ.store(1, Ordering::Relaxed);
    let sampling = start_present_sampling(run_id, epoch, sink.origin_ns, next_seq);
    let mut run = Producer::new(run_id, origin, sampling);
    let hash = state.next_route.take();
    run.rush_hour = hash
        .as_ref()
        .is_some_and(|hash| hash.0 == pengvin_runtime::script_hook::builtin_benchmark_route_hash());
    use pengvin_core::hud::Level;
    let uncapped = run.rush_hour
        || hash
            .as_ref()
            .is_some_and(|h| h.0 == crate::benchmark::tuning::route_hash());
    pengvin_gpu::frame::set_benchmark_uncapped(uncapped);
    pengvin_runtime::hud::start_flight(
        benchmark_hud_now,
        if uncapped { Level::Mini } else { Level::Ultra },
    );
    run.unsent.push(Message::BenchmarkStarted {
        epoch,
        hash,
        launch,
        shader_object_cache: shader_object_cache.cloned(),
    });
    run.unsent.push(Message::BenchmarkMenu { graphics: crate::benchmark::provenance::MenuGraphics::current() });
    // Sent with the outbox, so the script thread does not write the channel at the run's start.
    run.unsent.push(Message::BenchmarkFrameGeneration { active: pengvin_gpu::frame_generation_running() });
    state.run = Some(run);
    sink.wake.notify_one();
}

fn session_event(run_id: &str, at_ns: u64, event: BenchmarkSessionEvent) {
    let sink = sink();
    let mut state = sink.state();
    let SinkState { run, fidelityfx, .. } = &mut *state;
    let Some(run) = run.as_mut().filter(|run| run.id == run_id) else {
        return;
    };
    if matches!(event, BenchmarkSessionEvent::MeasureOpened | BenchmarkSessionEvent::MeasureClosed)
        && let Some((output, render, quality)) = fidelityfx
    {
        use pengvin_gpu::upscaler::Provider;
        let active = pengvin_gpu::upscaler::dispatch();
        let dispatches = pengvin_gpu::external::upscaler_dispatches();
        if matches!(event, BenchmarkSessionEvent::MeasureOpened) {
            run.upscaling = Some((active, dispatches));
        }
        let confirmed = run.upscaling.is_some_and(|(provider, start)| provider == active && dispatches > start);
        let upscaler = match active.provider() {
            _ if !confirmed => String::new(),
            Provider::Fsr3 => format!("fsr3:{quality}"),
            Provider::Fsr4 => format!("fsr4:{quality}"),
            Provider::Dlss => format!("{}:{quality}", active.dlss().tag()),
            Provider::Xess => format!("xess:{quality}"),
            Provider::Unknown => String::new(),
        };
        run.unsent.push(Message::BenchmarkDisplay {
            output: *output,
            render: *render,
            upscaler,
            frame_generation: pengvin_gpu::frame_generation_running(),
        });
    }
    count_generated(run, &event, pengvin_gpu::generated_frames());
    if take_session_event(run, at_ns, event) {
        sink.wake.notify_one();
    }
}

/// Compares the count of generated frames at the ends of the measured part: generation can pause and resume within it.
fn count_generated(run: &mut Producer, event: &BenchmarkSessionEvent, frames: u64) {
    match event {
        BenchmarkSessionEvent::MeasureOpened => run.generated_before = Some(frames),
        BenchmarkSessionEvent::MeasureClosed => run.generated = run.generated_before.map(|before| frames > before),
        _ => {}
    }
}

/// Records a script-thread event on the run without writing the channel; true when the pump has work.
fn take_session_event(run: &mut Producer, at_ns: u64, event: BenchmarkSessionEvent) -> bool {
    match event {
        BenchmarkSessionEvent::RunStarted => false,
        BenchmarkSessionEvent::MeasureOpened => {
            run.measured = true;
            true
        }
        BenchmarkSessionEvent::MeasureClosed => {
            run.measured = false;
            if run.sampling {
                begin_present_drain(&run.id);
            }
            run.sampling
        }
        // finish_run stops sampling and the worker sends the last batch.
        BenchmarkSessionEvent::FlightFinished => false,
        BenchmarkSessionEvent::FocusLost { start_ns } => {
            run.focus_losses.push(FocusLoss { start_ns: MonotonicNs(start_ns), end_ns: MonotonicNs(at_ns) });
            false
        }
        BenchmarkSessionEvent::StartupTimedOut => {
            run.unsent.push(Message::BenchmarkStartupTimedOut);
            true
        }
        BenchmarkSessionEvent::Flight(event) => {
            if let Some((segment, started)) = match event {
                BenchmarkFlightEvent::SegmentStarted { segment } => Some((segment, true)),
                BenchmarkFlightEvent::SegmentEnded { segment } => Some((segment, false)),
                _ => None,
            } {
                if matches!(segment, Segment::Measured) {
                    pengvin_gpu::frame::set_benchmark_measured(started);
                    if crate::settings::get().display.ray_regeneration {
                        use pengvin_gpu::external::rr;
                        if started {
                            rr::begin_measurement();
                        } else if let Some(missed) = rr::end_measurement() {
                            tracing::warn!("{missed}");
                        }
                    }
                }
                run.boundaries.push(SegmentBoundary {
                    segment,
                    at_ns,
                    started,
                });
            }
            let kind = match event {
                BenchmarkFlightEvent::SegmentStarted { segment } => EventKind::SegmentStarted { segment },
                BenchmarkFlightEvent::SegmentEnded { segment } => EventKind::SegmentEnded { segment },
                BenchmarkFlightEvent::CameraRetaken => EventKind::CameraRetaken,
                BenchmarkFlightEvent::RouteAborted => EventKind::RouteAborted,
                BenchmarkFlightEvent::RunEnded { outcome } => {
                    run.no_present_progress =
                        matches!(outcome, BenchmarkRunOutcome::NoPresentProgress { .. });
                    let outcome = match outcome {
                        BenchmarkRunOutcome::Completed
                        | BenchmarkRunOutcome::NoPresentProgress { .. } => RunOutcome::Completed,
                        BenchmarkRunOutcome::Interrupted => RunOutcome::Interrupted,
                    };
                    EventKind::RunEnded { outcome }
                }
            };
            // The script thread never writes the channel: the pump or the run's flush sends it in order.
            run.unsent.push(Message::BenchmarkEvent { event: Event { seq: next_seq(), at_ns: MonotonicNs(at_ns), kind } });
            true
        }
    }
}

/// Stops the run's sampling through `stop`, reading frame generation first: it resumes once sampling stops.
fn stop_sampling(
    run: &mut Producer,
    generation: impl FnOnce() -> bool,
    stop: impl FnOnce(&str) -> Option<PresentSamples>,
) -> Option<PresentSamples> {
    if !run.sampling {
        return None;
    }
    let generated = generation();
    let batch = stop(&run.id)?;
    run.sampling = false;
    run.generated.get_or_insert(generated);
    Some(batch)
}

/// The run's last samples and whether frame generation served it.
fn finish_sampling(
    run: &mut Producer,
    generation: impl Fn() -> bool,
    stop: impl FnOnce(&str) -> Option<PresentSamples>,
) -> (Option<PresentSamples>, bool) {
    let samples = stop_sampling(run, &generation, stop);
    // Sampling that never started never held frame generation back.
    (samples, run.generated.unwrap_or_else(generation))
}

fn accepted_presents(start_ns: u64, end_ns: u64) -> u64 {
    let sink = sink();
    let mut state = sink.state();
    let Some(run) = &mut state.run else { return 0 };
    absorb(run, drain_present_samples(&run.id));
    run.presents
        .iter()
        .filter(|sample| {
            sample.outcome == pengvin_gpu::frame::PresentOutcome::Accepted
                && (start_ns..end_ns).contains(&sample.at_ns)
        })
        .count() as u64
}

fn frozen_results(
    run_id: &str,
    origin: BenchmarkOrigin,
    presents: &mut [PresentSample],
    boundaries: &[SegmentBoundary],
    hud_changes: Vec<(u64, pengvin_core::hud::Level)>,
) -> BenchmarkResults {
    presents.sort_unstable_by_key(|sample| sample.seq);
    let windows: Vec<_> = Segment::ALL.into_iter()
        .filter_map(|segment| bench_stats::segment_window(boundaries.iter().copied(), segment))
        .collect();
    let mut samples = Vec::new();
    for &window in &windows {
        let presents = presents.iter().map(|sample| {
            (
                Present {
                    id: sample.present_id,
                    at_ns: sample.at_ns,
                    accepted: sample.outcome == pengvin_gpu::frame::PresentOutcome::Accepted,
                },
                sample,
            )
        });
        samples.extend(bench_stats::frame_intervals(presents, window)
            .map(|(interval, sample)| interval.sample(sample.timing, Some(sample.work()))));
    }
    BenchmarkResults {
        rush_hour: None,
        run_id: run_id.into(),
        origin,
        samples,
        windows,
        hud_changes,
        frame_generation: None,
        shown_fps: None,
    }
}

fn read_ack(ack: &mut BufReader<UnixStream>, key: &str, timeout: Duration) -> io::Result<String> {
    let deadline = Instant::now() + timeout;
    let mut line = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        ack.get_ref().set_read_timeout(Some(remaining))?;
        let bytes = ack.fill_buf()?;
        if bytes.is_empty() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let newline = bytes.iter().position(|&byte| byte == b'\n');
        let count = newline.map_or(bytes.len(), |index| index + 1);
        if line.len() + count > 64 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        line.extend_from_slice(&bytes[..count]);
        ack.consume(count);
        if newline.is_some() {
            let text = std::str::from_utf8(&line[..line.len() - 1])
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            if let Some((id, status)) = text.split_once(' ')
                && id == key
            {
                return Ok(status.to_owned());
            }
            line.clear();
        }
    }
}

impl BenchmarkSink {
    fn acknowledgement(&self, key: &str, timeout: Duration, send: impl FnOnce() -> io::Result<()>) -> io::Result<String> {
        let mut ack = self.ack.lock().unwrap_or_else(|error| error.into_inner());
        send()?;
        read_ack(&mut ack, key, timeout)
    }

    fn conclude<'s>(
        &'s self,
        run_id: &str,
        message: Message,
        writing: std::sync::MutexGuard<'s, ()>,
        delivered: &Cell<Delivery>,
    ) -> io::Result<String> {
        let mut writing = Some(writing);
        let mut attempt = 0;
        loop {
            attempt += 1;
            let turn = writing.take().unwrap_or_else(|| self.write_turn(|| {}));
            let reply = self.acknowledgement(run_id, ACK_TIMEOUT / DELIVERIES, || {
                let (delivery, sent) = self.channel.deliver(&outbound(run_id, message.clone()));
                if attempt == 1 || delivery == Delivery::Partial {
                    delivered.set(delivery);
                }
                drop(turn);
                sent
            });
            let unanswered = reply
                .as_ref()
                .is_err_and(|error| matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut));
            if !unanswered || attempt == DELIVERIES || delivered.get() != Delivery::Whole {
                return reply;
            }
        }
    }
}

fn finish_run(run_id: &str) {
    let sink = sink();
    let silent = sink.silent;
    let mut state = sink.state();
    if !state.run.as_ref().is_some_and(|run| run.id == run_id) {
        return;
    }
    let mut run = state.run.take().expect("matching benchmark run");
    let (samples, generated) = finish_sampling(&mut run, pengvin_gpu::frame_generation_running, stop_present_sampling);
    let hud_changes = pengvin_runtime::hud::finish_flight();
    pengvin_gpu::frame::set_benchmark_uncapped(false);
    let job = FinishJob { run, silent, samples, hud_changes, generated };
    // A silent run ends the title right after, so it flushes before that; the card waits for nobody.
    if silent {
        drop(state);
        return flush_run(job, &FlushProgress::default());
    }
    if sink.pump_alive() {
        *FINISHING.lock().unwrap_or_else(|error| error.into_inner()) += 1;
        state.finishing.push_back(job);
        sink.finish_wake.notify_one();
        return;
    }
    // No worker: preparation refuses every later in-game run, and this one flushes here.
    drop(state);
    tracing::error!(run_id, "the benchmark evidence worker is not running; flushing the run here");
    flush_shown(job, CARD, flush_run);
}

const EVIDENCE_WORKER: &str = "benchmark-evidence";
const FINISH_WORKER: &str = "benchmark-finish";

impl BenchmarkSink {
    /// After a worker unwound, never during: later runs flush on their own, and the finisher's queue gets cards.
    fn worker_stopped(&self, worker: &str) {
        let queued = {
            let mut state = self.state();
            self.pump_alive.store(false, Ordering::Release);
            if worker == FINISH_WORKER { std::mem::take(&mut state.finishing) } else { VecDeque::new() }
        };
        tracing::error!(worker, "a benchmark worker stopped; later runs flush on their own");
        for job in queued {
            recover(CARD, &job.run.id, job.run.origin, &FlushProgress::default());
            finished_one();
        }
    }
}

/// Where a shown run's card goes, and how the host's attempt for it ends.
#[derive(Clone, Copy)]
struct Card {
    show: fn(BenchmarkResults),
    update: fn(&str, BenchmarkExportAck),
    leave: fn() -> Result<(), String>,
    end_lost: fn(&str, Delivery) -> BenchmarkExportAck,
}

const CARD: Card = Card {
    show: show_benchmark_results,
    update: update_benchmark_results_export,
    leave: restore_after_benchmark,
    end_lost: end_lost_run,
};

/// How far a run's flush got: whether its card is up and how much of its flush reached the host.
#[derive(Default)]
struct FlushProgress {
    shown: Cell<bool>,
    flush: Cell<Delivery>,
}

/// Flushes a shown run; a panic is recovered after unwinding, so the flight always gets a card or leaves.
fn flush_shown(job: FinishJob, card: Card, flush: impl FnOnce(FinishJob, &FlushProgress)) {
    let (run_id, origin) = (job.run.id.clone(), job.run.origin);
    let progress = FlushProgress::default();
    if catch_unwind(AssertUnwindSafe(|| flush(job, &progress))).is_ok() {
        return;
    }
    tracing::error!(%run_id, "the benchmark export panicked");
    recover(card, &run_id, origin, &progress);
}

fn recover(card: Card, run_id: &str, origin: BenchmarkOrigin, progress: &FlushProgress) {
    let delivery = progress.flush.get();
    let export = catch_unwind(AssertUnwindSafe(|| (card.end_lost)(run_id, delivery)))
        .unwrap_or(BenchmarkExportAck::Failed);
    let empty = || BenchmarkResults {
        rush_hour: None,
        run_id: run_id.into(),
        origin,
        samples: Vec::new(),
        windows: Vec::new(),
        hud_changes: Vec::new(),
        frame_generation: None,
        shown_fps: None,
    };
    if !progress.shown.get() && catch_unwind(AssertUnwindSafe(|| (card.show)(empty()))).is_err() {
        if let Err(why) = (card.leave)() {
            tracing::error!(%run_id, %why, "no benchmark card, and the flight could not be left");
        }
        return;
    }
    if catch_unwind(AssertUnwindSafe(|| (card.update)(run_id, export))).is_err() {
        tracing::error!(%run_id, "the benchmark export's end could not be shown");
    }
}

fn end_lost_run(run_id: &str, delivery: Delivery) -> BenchmarkExportAck {
    end_lost(sink(), run_id, delivery)
}

fn end_lost(sink: &BenchmarkSink, run_id: &str, delivery: Delivery) -> BenchmarkExportAck {
    match delivery {
        Delivery::Whole | Delivery::Nothing => abandon_on(sink, run_id, || {}),
        Delivery::Partial => {
            strand(sink, run_id, "a partial flush broke the channel");
            BenchmarkExportAck::Failed
        }
    }
}

fn abandon_on(sink: &BenchmarkSink, run_id: &str, contended: impl FnOnce()) -> BenchmarkExportAck {
    let writing = sink.write_turn(contended);
    match sink.conclude(run_id, Message::BenchmarkAbandoned, writing, &Cell::default()).as_deref() {
        Ok("saved") => BenchmarkExportAck::Saved,
        Ok("failed") => BenchmarkExportAck::Failed,
        reply => {
            strand(sink, run_id, &format!("the host did not end it: {reply:?}"));
            BenchmarkExportAck::Failed
        }
    }
}

fn strand(sink: &BenchmarkSink, run_id: &str, why: &str) {
    tracing::error!(run_id, why, "a lost benchmark run is still open on the host; later runs are refused");
    sink.stranded.store(true, Ordering::Release);
}

struct FinishJob {
    run: Producer,
    silent: bool,
    samples: Option<PresentSamples>,
    hud_changes: Vec<(u64, pengvin_core::hud::Level)>,
    generated: bool,
}

static FINISHING: Mutex<usize> = Mutex::new(0);
static FINISHED: Condvar = Condvar::new();

fn finished_one() {
    *FINISHING.lock().unwrap_or_else(|error| error.into_inner()) -= 1;
    FINISHED.notify_all();
}

/// Waits, at most as long as one acknowledgement, for runs still flushing before the title ends.
pub(crate) fn await_benchmark_exports() {
    let pending = FINISHING.lock().unwrap_or_else(|error| error.into_inner());
    let _ = FINISHED.wait_timeout_while(pending, ACK_TIMEOUT, |pending| *pending > 0);
}

fn flush_run(job: FinishJob, progress: &FlushProgress) {
    flush_run_on(sink(), job, progress);
}

fn flush_run_on(sink: &BenchmarkSink, job: FinishJob, progress: &FlushProgress) {
    let FinishJob { mut run, silent, samples, hud_changes, generated } = job;
    let run_id = run.id.clone();
    let writing = sink.flush_writes(&mut run, samples, || {});
    let mut shown_fps = None;
    if !run.focus_losses.is_empty() {
        let losses = std::mem::take(&mut run.focus_losses);
        sink.event(&mut run, sink.elapsed(), EventKind::FocusRun { losses });
    }
    if let Some(window) = bench_stats::segment_window(run.boundaries.iter().copied(), Segment::Measured) {
        let levels = measured_hud_levels(&hud_changes, window.start_ns, window.end_ns);
        let sampler = (!run.hud_sampler_incomplete).then(|| {
            run.hud_samples.iter().filter_map(|sample| {
                let start_ns = sample.start_ns.max(window.start_ns);
                let end_ns = sample.end_ns.min(window.end_ns);
                (start_ns < end_ns).then_some(HudSamplerSpan { start_ns, end_ns })
            }).collect()
        });
        sink.event(&mut run, sink.elapsed(), EventKind::HudRun { levels, sampler });
        if !run.shown_presents.is_empty() {
            let mut timestamps_ns: Vec<u64> = Vec::new();
            let mut generated_count = 0u64;
            let mut generated_known = true;
            for sp in &run.shown_presents {
                if sp.at_ns >= window.start_ns && sp.at_ns < window.end_ns {
                    timestamps_ns.push(sp.at_ns);
                    match sp.generated {
                        Some(true) => generated_count += 1,
                        Some(false) => {}
                        None => generated_known = false,
                    }
                }
            }
            if !timestamps_ns.is_empty() {
                timestamps_ns.sort_unstable();
                shown_fps = bench_stats::summarize_intervals(timestamps_ns.windows(2).map(|w| w[1] - w[0]))
                    .map(|summary| summary.mean_fps)
                    .filter(|_| generated);
                sink.event(&mut run, sink.elapsed(), EventKind::ShownRun {
                    timestamps_ns,
                    generated_count: generated_known.then_some(generated_count),
                });
            }
        }
    }
    let mut results = frozen_results(
        &run_id,
        run.origin,
        &mut run.presents,
        &run.boundaries,
        hud_changes,
    );
    results.frame_generation = Some(generated);
    results.shown_fps = shown_fps;
    if run.rush_hour
        && let Some(&measured) = results
            .windows
            .iter()
            .find(|w| w.segment == Segment::Measured)
    {
        results.rush_hour = Some(pengvin_core::measurement::rush_hour::breakdown(
            &results.samples,
            measured,
            run.peak_vram,
        ));
    }
    tracing::info!(
        event = "benchmark_stats_frozen",
        run_id = %run_id,
        samples = results.samples.len(),
        "benchmark stats frozen"
    );
    if !silent {
        show_benchmark_results(results);
    }
    progress.shown.set(!silent);
    benchmark_frame_generation(generated);
    let payload = Message::BenchmarkFlush {
        seq: next_seq(),
        at_ns: sink.elapsed(),
        lost_events: run.lost,
        no_present_progress: run.no_present_progress,
    };
    let reply = sink.conclude(&run_id, payload, writing, &progress.flush);
    let acknowledgement = match (progress.flush.get(), reply) {
        (Delivery::Whole, Ok(reply)) if reply == "saved" => BenchmarkExportAck::Saved,
        (Delivery::Whole, Ok(reply)) if reply == "failed" => BenchmarkExportAck::Failed,
        (Delivery::Whole, reply) => {
            tracing::warn!(run_id = %run_id, ?reply, "benchmark export not confirmed");
            BenchmarkExportAck::Unconfirmed
        }
        (delivery, _) => end_lost(sink, &run_id, delivery),
    };
    if !silent {
        update_benchmark_results_export(&run_id, acknowledgement);
    }
}

#[derive(Debug, Default, PartialEq)]
struct Memory {
    ram: Option<u64>,
    process_vram: Option<u64>,
    /// `process_vram` is Vulkan's estimate, not the kernel's count.
    vram_estimated: bool,
    /// What every program together uses on the card.
    card_vram: Option<u64>,
}

impl Memory {
    fn read() -> Self {
        let selected = pengvin_gpu::device_pci_pdev();
        Self {
            ram: std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|text| kib(field(&text, "VmRSS:")?)),
            ..Self::on_card(card_files(), selected.as_deref(), pengvin_gpu::device_budget)
        }
    }

    /// The card's memory from what the kernel says of the process's card `files`. NVIDIA's own driver says
    /// nothing there: then the used half of Vulkan's `budget`, which it defines as an estimate for this process.
    fn on_card(
        files: Vec<String>,
        selected: Option<&str>,
        budget: impl FnOnce() -> Option<(u64, u64)>,
    ) -> Self {
        let card = card_clients(&files, selected);
        let counted = card.as_ref().and_then(|card| {
            card.clients.values().try_fold(0u64, |total, bytes| total.checked_add((*bytes)?))
        });
        let estimated = if counted.is_none() { budget().map(|(used, _)| used) } else { None };
        Self {
            ram: None,
            process_vram: counted.or(estimated),
            vram_estimated: estimated.is_some(),
            card_vram: card.and_then(|card| card.used),
        }
    }
}

/// Whether the card the process holds a node to is the Vulkan device the title runs on. A hybrid
/// host can keep the display iGPU in fdinfo while the title runs on a discrete NVIDIA GPU whose
/// `/dev/nvidia*` nodes carry no `drm-pdev`; the iGPU's sysfs figures are then not this process's.
/// When the Vulkan slot is unknown (the backend is not up) the sysfs card stays the best guess.
fn same_card(card: &str, vulkan: Option<&str>) -> bool {
    vulkan.is_none_or(|vulkan| vulkan == card)
}

fn field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines()
        .find_map(|line| line.strip_prefix(name).map(str::trim))
}

fn kib(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let number: u64 = parts.next()?.parse().ok()?;
    match parts.next()? {
        "KiB" | "kB" => number.checked_mul(1024),
        _ => None,
    }
}

/// A character device on the card: a DRM node under `/dev/dri`, or one of the NVIDIA driver's
/// `/dev/nvidia*` nodes. Components are compared as whole path components, so `/dev/driBy` and
/// `/dev/nvidia0` outside `/dev` do not match.
fn is_gpu_node(path: &Path) -> bool {
    let nvidia = path.parent() == Some(Path::new("/dev"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("nvidia"));
    path.starts_with("/dev/dri") || nvidia
}

/// What the kernel says of each card node the process holds.
fn card_files() -> Vec<String> {
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else { return Vec::new() };
    fds.flatten()
        .filter(|fd| std::fs::read_link(fd.path()).is_ok_and(|device| is_gpu_node(&device)))
        .filter_map(|fd| std::fs::read_to_string(Path::new("/proc/self/fdinfo").join(fd.file_name())).ok())
        .collect()
}

struct CardClients {
    clients: BTreeMap<String, Option<u64>>,
    /// What every program together uses on the card, which only our Nouveau module prints here.
    used: Option<u64>,
}

fn card_clients(files: &[String], selected: Option<&str>) -> Option<CardClients> {
    struct Found<'a> {
        pdev: &'a str,
        client: Option<&'a str>,
        bytes: Option<u64>,
        used: Option<u64>,
    }
    let found: Vec<_> = files
        .iter()
        .filter_map(|text| {
            Some(Found {
                pdev: field(text, "drm-pdev:")?,
                client: field(text, "drm-client-id:"),
                bytes: field(text, "drm-resident-vram:").or_else(|| field(text, "drm-memory-vram:")).and_then(kib),
                used: field(text, "nouveau-vram-used:").and_then(kib),
            })
        })
        .collect();
    // A hybrid host can hold nodes for several cards; keep the one the title renders on before
    // deciding the card is ambiguous, so a second DRM card does not drop the probe.
    let card = chosen_card(found.iter().map(|entry| entry.pdev), selected)?;
    let mut clients = BTreeMap::new();
    let mut used = None;
    for entry in found {
        if entry.pdev != card {
            continue;
        }
        used = used.max(entry.used);
        if let Some(client) = entry.client {
            clients
                .entry(client.to_owned())
                .and_modify(|existing| {
                    *existing = entry.bytes.or(*existing);
                })
                .or_insert(entry.bytes);
        }
    }
    (!clients.is_empty()).then_some(CardClients { clients, used })
}

/// The one card the process holds nodes to, after dropping any other adapter the selected Vulkan
/// device has ruled out. `None` while more than one remains, or none does.
fn chosen_card<'a>(
    devices: impl Iterator<Item = &'a str>,
    selected: Option<&str>,
) -> Option<String> {
    let cards: BTreeSet<&str> = devices
        .filter(|pdev| same_card(pdev, selected))
        .collect();
    (cards.len() == 1).then(|| cards.into_iter().next().unwrap().to_owned())
}

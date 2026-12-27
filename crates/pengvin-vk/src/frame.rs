//! shortcut: event offsets are ignored (every event is at the tick or the
//! flip).

use pengvin_probe::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{E_INVALIDARG, E_POINTER, HRESULT, S_OK, This};
use crate::vk::{Timestamps, VkContext, ffi::*};

const ORIGIN: u32 = 0;
const FLIP: u32 = 2;
static SESSION: arc_swap::ArcSwapOption<Session> = arc_swap::ArcSwapOption::const_empty();
static DRAWS: AtomicU64 = AtomicU64::new(0);

pub fn drawn() -> u64 {
    DRAWS.load(Ordering::Relaxed)
}

pub fn set_benchmark_uncapped(active: bool) {
    crate::pacing::policy().set_benchmark_uncapped(active);
}

#[derive(Default)]
pub struct DisplayState {
    pub output: Option<(u32, u32)>,
    pub listed_wide: Option<(u32, u32)>,
    pub interval_ms: Option<f64>,
}

pub struct Capture {
    pub path: std::path::PathBuf,
    pub turn: u64,
    pub complete: fn(u64, Result<std::path::PathBuf, String>),
}

pub struct Readback {
    pub crop: Option<[u32; 4]>,
    pub complete: Arc<dyn Fn(u32, u32, Option<[u32; 4]>, &[u8]) + Send + Sync>,
}

/// The answer to [`Samples`]: 4 RGBA8 bytes per texel, in order; `None` when nothing was read.
pub type SamplesAnswer = Box<dyn FnOnce(Option<&[u8]>) + Send>;

/// Texels of the title's frame as presented (its planes composed at the first plane's size), each
/// read back as RGBA8. Answered exactly once: with nothing if dropped unanswered.
pub struct Samples {
    pub texels: Vec<[u32; 2]>,
    answer: Option<SamplesAnswer>,
}

impl Samples {
    pub fn new(texels: Vec<[u32; 2]>, answer: SamplesAnswer) -> Self {
        Self { texels, answer: Some(answer) }
    }

    pub fn answer(mut self, rgba: Option<&[u8]>) {
        if let Some(answer) = self.answer.take() {
            answer(rgba);
        }
    }
}

impl Drop for Samples {
    fn drop(&mut self) {
        if let Some(answer) = self.answer.take() {
            answer(None);
        }
    }
}

thread_local! {
    static FRAME_WORK: Cell<u32> = const { Cell::new(0) };
}

/// Marks this thread as handing the title's work and presents to the GPU while it lives.
#[must_use]
pub struct FrameWork(());

impl FrameWork {
    pub fn enter() -> Self {
        FRAME_WORK.with(|n| n.set(n.get() + 1));
        Self(())
    }
}

impl Drop for FrameWork {
    fn drop(&mut self) {
        FRAME_WORK.with(|n| n.set(n.get().saturating_sub(1)));
    }
}

/// Whether this thread is handing the title's work or a present to the GPU now: waiting here for a
/// present would wait for itself.
pub fn frame_work_here() -> bool {
    FRAME_WORK.with(Cell::get) != 0
}

pub use crate::{layers::Panels, menu_overlay::Notice};

#[derive(Default)]
pub struct FrameContext {
    pub panels: Option<fn() -> Panels>,
    pub overlays: Option<crate::layers::Layers>,
    pub readbacks: smallvec::SmallVec<[Readback; 1]>,
    pub samples: Vec<Samples>,
    pub hud: crate::hud::FrameInput,
    pub capture: Option<Capture>,
}

pub struct Session {
    pub display: DisplayState,
    pub world_mip_bias: Box<dyn Fn() -> f32 + Send + Sync>,
    pub hud: fn() -> crate::hud::Status,
    pub external_upscaler: Box<dyn Fn() -> bool + Send + Sync>,
    pub input: fn(Option<(u32, u32)>) -> FrameContext,
    pub hud_inset: fn(u32, u32) -> Option<i32>,
    pub camera: fn() -> Option<[f32; 3]>,
    pub phase_name: fn(u32) -> Option<&'static str>,
}

#[must_use]
pub struct Active(());

impl Session {
    pub fn begin(self) -> Option<Active> {
        let interval = self.display.interval_ms.map(to_ns);
        let previous = SESSION.compare_and_swap(std::ptr::null::<Session>(), Some(Arc::new(self)));
        if previous.is_some() {
            return None;
        }
        crate::pacing::policy().set_asked(interval);
        Some(Active(()))
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        SESSION.store(None);
    }
}

pub fn context(extent: Option<(u32, u32)>) -> FrameContext {
    SESSION.load().as_ref().map(|s| (s.input)(extent)).unwrap_or_default()
}

pub(crate) fn hud() -> crate::hud::Status {
    SESSION.load().as_ref().map(|s| (s.hud)()).unwrap_or_default()
}

pub fn hud_inset(width: u32, height: u32) -> Option<i32> {
    (SESSION.load().as_ref()?.hud_inset)(width, height)
}

pub fn camera() -> Option<[f32; 3]> {
    (SESSION.load().as_ref()?.camera)()
}

pub fn phase_name(id: u32) -> Option<&'static str> {
    (SESSION.load().as_ref()?.phase_name)(id)
}

/// Whether FSR, DLSS or XeSS runs in place of the title's own upscaler.
pub fn external_upscaler() -> bool {
    SESSION.load().as_ref().is_some_and(|s| (s.external_upscaler)())
}

pub fn world_mip_bias() -> f32 {
    SESSION.load().as_ref().map_or_else(|| crate::settings::settings().world_mip_bias, |s| (s.world_mip_bias)())
}

pub fn output() -> Option<(u32, u32)> {
    SESSION.load().as_ref()?.display.output
}

pub fn listed_wide() -> Option<(u32, u32)> {
    SESSION.load().as_ref()?.display.listed_wide
}

fn to_ns(ms: f64) -> u64 {
    (ms * 1e6).round() as u64
}

pub fn set_live_interval_ms(ms: Option<f64>) {
    let live = ms.map(|ms| ms.clamp(0.0, 1000.0));
    let interval = live.or_else(|| SESSION.load().as_ref()?.display.interval_ms);
    let policy = crate::pacing::policy();
    policy.set_asked(interval.map(to_ns));
    tracing::info!(interval_ns = policy.interval(), "frame interval updated live from PengVIn menu");
}

pub fn present_limit() -> Option<u64> {
    crate::settings::settings().present_limit.map(std::num::NonZeroU64::get)
}

pengvin_core::bounded!(
    pub struct DrawRange([u64; 2]),
    draws if draws[0] <= draws[1],
    "[low, high] draws a frame, low not above high"
);

pub fn first_presented(flag: &std::sync::atomic::AtomicBool, presented: bool) -> bool {
    presented && !flag.swap(true, Ordering::Relaxed)
}

static WORLD: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

pub fn scripted_world() -> Option<std::time::Duration> {
    WORLD.get().map(std::time::Instant::elapsed)
}

pub fn scripted_present() {
    static RANGE: std::sync::LazyLock<Option<(u64, u64)>> = std::sync::LazyLock::new(|| {
        let [low, high] = crate::settings::settings().world_draws?.get();
        Some((low, high))
    });
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static MATCHES: AtomicU64 = AtomicU64::new(0);
    let Some((min, max)) = *RANGE else { return };
    if WORLD.get().is_none() && FRAMES.fetch_add(1, Ordering::Relaxed).is_multiple_of(16) {
        let draws = drawn();
        let prior = LAST.swap(draws, Ordering::Relaxed);
        let mean = draws.saturating_sub(prior) / 16;
        if prior != 0 && (min..=max).contains(&mean) {
            if MATCHES.fetch_add(1, Ordering::Relaxed) == 1 {
                WORLD.get_or_init(|| {
                    tracing::info!(mean, "scripted world ready");
                    std::time::Instant::now()
                });
            }
        } else {
            MATCHES.store(0, Ordering::Relaxed);
        }
    }
}

pub use pengvin_core::measurement::{GpuTimingStatus, PresentOutcome, PresentTiming};

fn wsi_outcome(result: crate::vk::VkResult) -> PresentOutcome {
    use crate::vk::ffi::{VK_SUBOPTIMAL_KHR, VK_SUCCESS};
    match result {
        VK_SUCCESS | VK_SUBOPTIMAL_KHR => PresentOutcome::Accepted,
        _ => PresentOutcome::Rejected,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentSample {
    pub epoch: u64,
    pub seq: u64,
    pub at_ns: u64,
    pub present_id: u64,
    pub outcome: PresentOutcome,
    pub draws: u64,
    pub urgent_compiles: u64,
    pub urgent_links: u64,
    pub hold_ns: u64,
    pub timing: PresentTiming,
}

impl PresentSample {
    pub fn work(&self) -> pengvin_core::measurement::PresentWork {
        pengvin_core::measurement::PresentWork {
            draws: self.draws,
            urgent_compiles: self.urgent_compiles,
            urgent_links: self.urgent_links,
            hold_ns: self.hold_ns,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShownPresent {
    pub at_ns: u64,
    /// `Some(true)` for generated, `Some(false)` for real, `None` when the backend does not distinguish them.
    pub generated: Option<bool>,
}

pub struct PresentSamples {
    pub samples: Vec<PresentSample>,
    pub hud_samples: Vec<HudSample>,
    pub hud_sampler_incomplete: bool,
    pub shown_presents: Vec<ShownPresent>,
    pub newly_lost_events: u64,
}

#[derive(Clone, Copy)]
pub struct HudSample {
    pub start_ns: u64,
    pub end_ns: u64,
}

pub(crate) fn begin_hud_sample() -> Option<(u64, u64)> {
    let generation = PRESENT_GENERATION.load(Ordering::Acquire);
    if generation == 0 {
        return None;
    }
    let mut slot = present_sampler();
    let sampler = slot.as_mut().filter(|sampler| {
        sampler.run.generation == generation && sampler.closing.is_none()
    })?;
    sampler.hud_in_flight += 1;
    Some((generation, monotonic_ns()))
}

pub(crate) fn finish_hud_sample(stamp: Option<(u64, u64)>) {
    let Some((generation, start)) = stamp else { return };
    let end = monotonic_ns();
    let mut slot = present_sampler();
    let Some(sampler) = slot.as_mut().filter(|sampler| sampler.run.generation == generation) else {
        return;
    };
    sampler.hud_in_flight -= 1;
    if sampler.hud_samples.len() >= PRESENT_BUFFER_CAPACITY {
        sampler.lost += 1;
    } else {
        sampler.hud_samples.push(HudSample {
            start_ns: start.saturating_sub(sampler.origin_ns),
            end_ns: end.saturating_sub(sampler.origin_ns),
        });
    }
}

const PRESENT_BUFFER_CAPACITY: usize = 4096;
const SHOWN_BUFFER_CAPACITY: usize = 65_536;
const URGENT_WORK_BUFFER_CAPACITY: usize = 4096;
const QUERY_PRESENT_LIMIT: u64 = 8;
const TITLE_QUERY_LIMIT: usize = 256;
const CLOSE_LIMIT_NS: u64 = 500_000_000;
type ChildSampler = PresentSampler<fn() -> u64>;
static PRESENT_SAMPLER: Mutex<Option<ChildSampler>> = Mutex::new(None);
static PRESENT_GENERATION: AtomicU64 = AtomicU64::new(0);
static BENCHMARK_MEASURED_ACTIVE: AtomicBool = AtomicBool::new(false);
static CURRENT_PRESENT_ATTEMPT_ID: AtomicU64 = AtomicU64::new(0);
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
static STALE_PRESENT_RESULTS: AtomicU64 = AtomicU64::new(0);

/// Start a fresh run using the loader's epoch and the collector's clock origin and sequence allocator.
pub fn start_present_sampling(
    run_id: &str,
    epoch: u64,
    origin_ns: u64,
    next_seq: fn() -> u64,
) -> bool {
    if run_id.is_empty() || origin_ns > monotonic_ns() {
        return false;
    }
    let mut slot = present_sampler();
    if slot.is_some() {
        return false;
    }
    let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
    *slot = Some(PresentSampler::new(
        SamplingRun {
            id: run_id.into(),
            epoch,
            generation,
        },
        origin_ns,
        next_seq,
        PRESENT_BUFFER_CAPACITY,
        URGENT_WORK_BUFFER_CAPACITY,
    ));
    PRESENT_GENERATION.store(generation, Ordering::Release);
    if crate::settings::settings().benchmark_allow_fg {
        pengvin_win32::vk_thunk::set_dll_present_hook(Some(record_dll_shown_present));
    }
    true
}

/// Drain available presents and incremental losses for the matching run.
pub fn drain_present_samples(run_id: &str) -> Option<PresentSamples> {
    let mut slot = present_sampler();
    let sampler = sampler_for_run(&mut slot, run_id)?;
    Some(sampler.drain(monotonic_ns(), false))
}

/// Close the matching run's sampling window at MeasureClosed. Repeated calls keep the original deadline.
pub fn begin_present_drain(run_id: &str) -> bool {
    let mut slot = present_sampler();
    let Some(sampler) = sampler_for_run(&mut slot, run_id) else {
        return false;
    };
    sampler.closing.get_or_insert_with(|| Closing {
        at_ns: monotonic_ns(),
        later_presents: 0,
    });
    true
}

/// Poll for the terminal batch, or finish immediately when called with `flight_finished` at FlightFinished.
pub fn try_stop_present_sampling(run_id: &str, flight_finished: bool) -> Option<PresentSamples> {
    let mut slot = present_sampler();
    let sampler = sampler_for_run(&mut slot, run_id)?;
    if flight_finished {
        return Some(stop(&mut slot));
    }
    let closing = sampler.closing.as_ref()?;
    let now_ns = monotonic_ns();
    if closing.later_presents >= QUERY_PRESENT_LIMIT || now_ns - closing.at_ns >= CLOSE_LIMIT_NS {
        return Some(stop(&mut slot));
    }
    sampler.resolve_queries(now_ns, false);
    if sampler.pending.is_empty() && sampler.in_flight == 0 && sampler.queued == 0
        && sampler.hud_in_flight == 0
    {
        return Some(stop(&mut slot));
    }
    None
}

/// Stop the matching run immediately on an error path, keeping available CPU and GPU samples.
pub fn stop_present_sampling(run_id: &str) -> Option<PresentSamples> {
    let mut slot = present_sampler();
    sampler_for_run(&mut slot, run_id)?;
    Some(stop(&mut slot))
}

/// Latest assigned attempt ID in the active run, including pending and unsuccessful attempts.
pub fn current_present_attempt_id() -> Option<u64> {
    let id = CURRENT_PRESENT_ATTEMPT_ID.load(Ordering::Relaxed);
    (id != 0).then_some(id)
}

/// Latest assigned attempt ID in the active run.
pub fn latest_present_id() -> Option<u64> {
    current_present_attempt_id()
}

fn sampler_for_run<'a>(
    slot: &'a mut Option<ChildSampler>,
    run_id: &str,
) -> Option<&'a mut ChildSampler> {
    slot.as_mut()
        .filter(|sampler| sampler.run.id.as_ref() == run_id)
}

fn stop(slot: &mut Option<ChildSampler>) -> PresentSamples {
    pengvin_win32::vk_thunk::set_dll_present_hook(None);
    BENCHMARK_MEASURED_ACTIVE.store(false, Ordering::Release);
    let mut sampler = slot.take().expect("active present sampler");
    PRESENT_GENERATION.store(0, Ordering::Release);
    CURRENT_PRESENT_ATTEMPT_ID.store(0, Ordering::Relaxed);
    sampler.lost += sampler.in_flight + sampler.queued;
    sampler.drain(monotonic_ns(), true)
}

pub(crate) fn samples_presents() -> bool {
    PRESENT_GENERATION.load(Ordering::Acquire) != 0
}

/// Whether active benchmark present sampling should pause frame generation.
pub(crate) fn pauses_frame_generation() -> bool {
    samples_presents() && !crate::settings::settings().benchmark_allow_fg
}

/// Marks whether the benchmark route is currently inside its `Measured` segment.
pub fn set_benchmark_measured(active: bool) {
    BENCHMARK_MEASURED_ACTIVE.store(active, Ordering::Release);
}

pub fn benchmark_measured_active() -> bool {
    BENCHMARK_MEASURED_ACTIVE.load(Ordering::Acquire)
}

fn record_dll_shown_present() {
    // AMD FSR FG presents both real and interpolated frames through the DLL thunk without
    // distinguishing them, so leave `generated` unknown instead of miscounting real frames.
    record_shown_present(None);
}

/// Record a presented/paced frame timestamp (real or generated) during an `--allow-fg` benchmark.
pub(crate) fn record_shown_present(generated: Option<bool>) {
    let generation = PRESENT_GENERATION.load(Ordering::Acquire);
    if generation == 0 || !crate::settings::settings().benchmark_allow_fg {
        return;
    }
    let at = monotonic_ns();
    let mut slot = present_sampler();
    let Some(sampler) = slot.as_mut().filter(|s| s.run.generation == generation && s.closing.is_none()) else {
        return;
    };
    if sampler.shown_presents.len() < SHOWN_BUFFER_CAPACITY {
        sampler.shown_presents.push(ShownPresent {
            at_ns: at.saturating_sub(sampler.origin_ns),
            generated,
        });
    }
}

/// Count discarded callbacks from retired epochs independently of any run's loss count.
pub fn stale_present_results() -> u64 {
    STALE_PRESENT_RESULTS.load(Ordering::Relaxed)
}

/// Fan out the base presentation results without acquiring the benchmark's
/// exclusive sampler, enabling query pools or pausing frame generation.
pub static PRESENTS: pengvin_core::console::Feed<pengvin_core::bench_stats::Present> =
    pengvin_core::console::Feed::new();

// Early returns (e.g. swapchain recreation) break an interval just like a rejected WSI result.
pub(crate) struct Observation(pub Option<VkResult>);

impl Drop for Observation {
    fn drop(&mut self) { observe_present(self.0); }
}

fn observe_present(result: Option<VkResult>) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    PRESENTS.publish(|| pengvin_core::bench_stats::Present {
        id: NEXT.fetch_add(1, Ordering::Relaxed),
        at_ns: monotonic_ns(),
        accepted: result.map(wsi_outcome) == Some(PresentOutcome::Accepted),
    });
}

pub fn monotonic_ns() -> u64 {
    pengvin_linux::clock::monotonic().as_nanos() as u64
}

fn present_sampler() -> pengvin_probe::MutexGuard<'static, Option<ChildSampler>> {
    PRESENT_SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static LAST_PRESENT_RETURN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

pub struct PresentCall {
    epoch: u64,
    queued: Option<QueuedPresent>,
    busy_inside_ns: u64,
}

struct PresentBoundary {
    draws: u64,
    epoch: u64,
    id: u64,
    cpu_busy_ns: Option<u64>,
}

impl PresentCall {
    pub fn enter() -> Option<Self> {
        let epoch = PRESENT_GENERATION.load(Ordering::Acquire);
        if epoch == 0 {
            return None;
        }
        let now_ns = monotonic_ns();
        let cpu_busy_ns = LAST_PRESENT_RETURN.with(|last| {
            let (last_epoch, returned_ns) = last.get();
            (last_epoch == epoch).then(|| now_ns - returned_ns)
        });
        let mut slot = present_sampler();
        let sampler = slot.as_mut().filter(|sampler| sampler.run.generation == epoch)?;
        if let Some(closing) = sampler.closing.as_mut() {
            closing.later_presents += 1;
            return None;
        }
        let id = sampler.next_boundary;
        sampler.next_boundary += 1;
        sampler.prune_title_frames(id);
        sampler.queued += 1;
        let boundary = PresentBoundary {
            draws: std::mem::take(&mut sampler.enqueued_draws),
            epoch,
            id,
            cpu_busy_ns,
        };
        Some(Self {
            epoch,
            queued: Some(QueuedPresent {
                boundary: Some(boundary),
                queued_at_ns: 0,
            }),
            busy_inside_ns: 0,
        })
    }

    pub fn queued(&mut self) -> Option<QueuedPresent> {
        self.queued.take()
    }

    pub fn count_as_busy(&mut self, ns: u64) {
        self.busy_inside_ns = ns;
    }
}

impl Drop for PresentCall {
    fn drop(&mut self) {
        LAST_PRESENT_RETURN.with(|last| last.set((self.epoch, monotonic_ns() - self.busy_inside_ns)));
    }
}

pub struct QueuedPresent {
    boundary: Option<PresentBoundary>,
    pub queued_at_ns: u64,
}

impl QueuedPresent {
    #[cfg(feature = "frame-work")]
    pub fn mark(&self) -> Option<PresentMark> {
        self.boundary.as_ref().map(|b| PresentMark { epoch: b.epoch, boundary: b.id })
    }

    pub fn light() -> Option<Self> {
        crate::light::enabled().then_some(Self { boundary: None, queued_at_ns: 0 })
    }

    pub fn begin(mut self, hold_ns: u64) -> Option<PresentAttempt> {
        let boundary = self.boundary.take()?;
        let mut slot = present_sampler();
        let sampler = slot
            .as_mut()
            .filter(|sampler| sampler.run.generation == boundary.epoch)?;
        sampler.queued -= 1;
        let present_id = sampler.begin();
        CURRENT_PRESENT_ATTEMPT_ID.store(present_id, Ordering::Relaxed);
        Some(PresentAttempt { boundary, present_id, hold_ns })
    }
}

impl Drop for QueuedPresent {
    fn drop(&mut self) {
        if let Some(boundary) = &self.boundary
            && let Some(sampler) = present_sampler()
                .as_mut()
                .filter(|sampler| sampler.run.generation == boundary.epoch)
        {
            sampler.queued -= 1;
            sampler.title_frames.remove(&boundary.id);
        }
    }
}

pub struct PresentAttempt {
    boundary: PresentBoundary,
    present_id: u64,
    hold_ns: u64,
}

impl PresentAttempt {
    pub(crate) fn id(&self) -> u64 {
        self.present_id
    }

    pub(crate) fn key(&self) -> QueryKey {
        QueryKey { generation: self.boundary.epoch, present_id: self.present_id }
    }

    pub(crate) fn wsi(
        mut self,
        result: VkResult,
        composition: CompositionTiming,
        common_clock: bool,
        hud: PresentMetrics,
    ) {
        self.finish(
            Some(wsi_outcome(result)),
            composition,
            common_clock,
            hud,
        );
    }

    pub(crate) fn unobserved(mut self) {
        self.finish(
            None,
            CompositionTiming::Unavailable,
            false,
            PresentMetrics::default(),
        );
    }

    fn finish(
        &mut self,
        outcome: Option<PresentOutcome>,
        composition: CompositionTiming,
        common_clock: bool,
        hud: PresentMetrics,
    ) {
        let at_ns = monotonic_ns();
        let present_id = std::mem::take(&mut self.present_id);
        let boundary = self.boundary.id;
        let mut slot = present_sampler();
        if let Some(sampler) = slot
            .as_mut()
            .filter(|sampler| sampler.run.generation == self.boundary.epoch)
        {
            // A batch enqueued under this boundary may still be waiting on a fence. Letting it
            // arrive after the timing is captured would leave it orphaned and this present short
            // of the GPU time it caused, so the sample waits for it instead.
            let deferred = (sampler.title_outstanding.get(&boundary).copied().unwrap_or(0) != 0)
                .then_some(DeferredTitle {
                    boundary,
                    common_clock,
                });
            let mut title = if deferred.is_some() {
                TitleTiming::default()
            } else {
                sampler.title_frames.remove(&boundary).unwrap_or_default()
            };
            title.common_clock = common_clock;
            let complete_window = boundary > 1
                && sampler.next_boundary - boundary <= QUERY_PRESENT_LIMIT + 1;
            sampler.finish(
                present_id,
                outcome,
                at_ns,
                self.boundary.draws,
                self.hold_ns,
                self.boundary.cpu_busy_ns,
                composition,
                title,
                complete_window,
                hud,
                deferred,
            );
        } else {
            STALE_PRESENT_RESULTS.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn refresh_queries(&self) {
        let mut slot = present_sampler();
        if let Some(sampler) = slot
            .as_mut()
            .filter(|sampler| sampler.run.generation == self.boundary.epoch)
        {
            sampler.resolve_queries(monotonic_ns(), false);
        }
    }
}

impl Drop for PresentAttempt {
    fn drop(&mut self) {
        if self.present_id != 0 {
            self.finish(
                Some(PresentOutcome::NoSurface),
                CompositionTiming::Unavailable,
                false,
                PresentMetrics::default(),
            );
        }
    }
}

struct Closing {
    at_ns: u64,
    later_presents: u64,
}

pub(crate) enum CompositionTiming {
    Unavailable,
    Lost,
    Pending {
        query: Arc<CompositionQuery>,
        submitted_ns: u64,
        with_hud: bool,
    },
}

#[derive(Default)]
pub(crate) struct PresentMetrics {
    pub sim_to_present_ns: Option<u64>,
    pub cpu_ns: Option<u64>,
    pub no_plane: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueryKey {
    generation: u64,
    present_id: u64,
}

impl QueryKey {
    fn read<T>(self, requested: Self, read: impl FnOnce() -> Result<T, ()>) -> Result<T, ()> {
        if self != requested {
            return Err(());
        }
        read()
    }
}

pub struct CompositionClock {
    ctx: &'static VkContext,
    valid_bits: u32,
    reset: PFN_vkResetQueryPool,
}

impl CompositionClock {
    pub fn for_queue(ctx: &'static VkContext, queue_family: u32) -> Option<Self> {
        let period = ctx.properties.limits.timestamp_period;
        let valid_bits = ctx.timestamp_bits(queue_family);
        if !ctx.host_query_reset || !period.is_finite() || period <= 0.0 || !(1..=64).contains(&valid_bits) {
            return None;
        }
        Some(Self { ctx, valid_bits, reset: ctx.dev.reset_query_pool? })
    }

    pub fn allocate(&self) -> Option<Arc<CompositionQuery>> {
        self.allocate_queries(2)
    }

    pub(crate) fn allocate_present(&self) -> Option<Arc<CompositionQuery>> {
        self.allocate_queries(4)
    }

    fn allocate_queries(&self, count: u32) -> Option<Arc<CompositionQuery>> {
        Some(Arc::new(CompositionQuery {
            key: QueryKey { generation: 0, present_id: 0 },
            observed: AtomicBool::new(false),
            stamps: Timestamps::new(self.ctx, count).ok()?,
            valid_bits: self.valid_bits,
        }))
    }

    pub fn reset(&self, query: &mut CompositionQuery, epoch: u64) {
        self.reset_present(query, QueryKey { generation: epoch, present_id: 0 });
    }

    pub(crate) fn reset_present(&self, query: &mut CompositionQuery, key: QueryKey) {
        if query.key.generation != 0
            && query.key.generation != key.generation
            && !*query.observed.get_mut()
            && matches!(query.read_values(0), Ok(Some(_)))
        {
            STALE_PRESENT_RESULTS.fetch_add(1, Ordering::Relaxed);
        }
        query.key = key;
        *query.observed.get_mut() = false;
        query.stamps.reset(self.reset);
    }
}

pub struct CompositionQuery {
    key: QueryKey,
    observed: AtomicBool,
    stamps: Timestamps,
    valid_bits: u32,
}

impl CompositionQuery {
    pub fn pool(&self) -> VkQueryPool {
        self.stamps.raw
    }

    pub(crate) fn duration_ns(&self, elapsed_ns: u64) -> Result<Option<u64>, ()> {
        self.read(self.key, 0, elapsed_ns)
    }

    fn read(&self, key: QueryKey, first: u32, elapsed_ns: u64) -> Result<Option<u64>, ()> {
        self.key.read(key, || {
            let Some(stamps) = self.read_values(first)? else {
                return Ok(None);
            };
            timestamp_span(stamps, self.valid_bits, f64::from(self.stamps.ctx.properties.limits.timestamp_period), elapsed_ns)
                .map(Some)
                .ok_or(())
        })
    }

    fn read_values(&self, first: u32) -> Result<Option<[u64; 2]>, ()> {
        let mut stamps = [0u64; 2];
        let result = self.stamps.read(first, &mut stamps, 0);
        if result != VK_NOT_READY {
            self.observed.store(true, Ordering::Relaxed);
        }
        match result {
            VK_SUCCESS => Ok(Some(stamps)),
            VK_NOT_READY => Ok(None),
            _ => Err(()),
        }
    }
}

fn timestamp_span(
    [start, end]: [u64; 2],
    valid_bits: u32,
    period_ns: f64,
    elapsed_ns: u64,
) -> Option<u64> {
    let mask = u64::MAX >> (64 - valid_bits);
    let wrap_ns = (mask as f64 + 1.0) * period_ns;
    let elapsed_ns = elapsed_ns as f64 + period_ns;
    let span_ns = (end.wrapping_sub(start) & mask) as f64 * period_ns;
    (elapsed_ns < wrap_ns && span_ns <= elapsed_ns).then(|| span_ns.round() as u64)
}

/// The present boundary a title batch enqueued now will be attributed to, if sampling is active.
///
/// A batch may sit behind a fence and be sent after the title has already presented, so the
/// submission must carry the epoch and boundary it was enqueued under, not the ones current when
/// it is sent. `batches` is how many submissions of that enqueue will report a title timing, so a
/// present whose batches are still outstanding is finalized only once they have all arrived.
pub fn present_boundary(batches: u64, draws: u64) -> Option<PresentMark> {
    if draws != 0 {
        DRAWS.fetch_add(draws, Ordering::Relaxed);
    }
    let epoch = PRESENT_GENERATION.load(Ordering::Acquire);
    if epoch == 0 {
        return None;
    }
    let mut slot = present_sampler();
    let sampler = slot
        .as_mut()
        .filter(|sampler| sampler.run.generation == epoch && sampler.closing.is_none())?;
    let boundary = sampler.next_boundary;
    sampler.enqueued_draws += draws;
    if batches != 0 {
        *sampler.title_outstanding.entry(boundary).or_default() += batches;
    }
    Some(PresentMark { epoch, boundary })
}

/// A title batch's place in the sampled run, captured when its command lists are enqueued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PresentMark {
    pub epoch: u64,
    pub(crate) boundary: u64,
}

#[cfg(feature = "frame-work")]
impl PresentMark {
    pub fn boundary(self) -> u64 {
        self.boundary
    }
}

/// Releases `merged` outstanding title submissions that were coalesced into a single submit under `mark`.
pub fn coalesce_title_submissions(mark: PresentMark, merged: u64) {
    if merged == 0 {
        return;
    }
    let mut slot = present_sampler();
    let Some(sampler) = slot
        .as_mut()
        .filter(|sampler| sampler.run.generation == mark.epoch)
    else {
        return;
    };
    if let Some(outstanding) = sampler.title_outstanding.get_mut(&mark.boundary) {
        *outstanding = outstanding.saturating_sub(merged);
        if *outstanding == 0 {
            sampler.title_outstanding.remove(&mark.boundary);
        }
    }
}

pub fn split_title_submissions(mark: PresentMark, more: u64) {
    let mut slot = present_sampler();
    if let Some(sampler) = slot.as_mut().filter(|sampler| sampler.run.generation == mark.epoch)
        && let Some(outstanding) = sampler.title_outstanding.get_mut(&mark.boundary)
    {
        *outstanding += more;
    }
}

pub fn record_title_submission(
    mark: PresentMark,
    graphics: bool,
    query: Option<Arc<CompositionQuery>>,
) -> bool {
    let now_ns = monotonic_ns();
    let mut slot = present_sampler();
    let Some(sampler) = slot
        .as_mut()
        .filter(|sampler| sampler.run.generation == mark.epoch)
    else {
        STALE_PRESENT_RESULTS.fetch_add(1, Ordering::Relaxed);
        return false;
    };
    // This enqueue has now reported, whether it is timed or dropped below.
    if let Some(outstanding) = sampler.title_outstanding.get_mut(&mark.boundary) {
        *outstanding = outstanding.saturating_sub(1);
        if *outstanding == 0 {
            sampler.title_outstanding.remove(&mark.boundary);
        }
    }
    if sampler.closing.is_some() && mark.boundary >= sampler.next_boundary {
        // A present that did not enter before the close is not part of the measured window; one
        // that did still is, and the closing drain keeps resolving its queries.
        return false;
    }
    let frame = sampler.title_frames.entry(mark.boundary).or_default();
    if let Some(query) = query.filter(|_| frame.pending.len() < TITLE_QUERY_LIMIT) {
        frame.pending.push(TitleQuery {
            graphics,
            query: TitleQuerySource::Device(query),
            submitted_ns: now_ns,
        });
    } else {
        frame.lose(graphics);
    }
    true
}

#[derive(Clone)]
struct TitleQuery {
    graphics: bool,
    query: TitleQuerySource,
    submitted_ns: u64,
}

#[derive(Clone)]
enum TitleQuerySource {
    Device(Arc<CompositionQuery>),
}

impl TitleQuery {
    fn read(&self) -> Result<Option<TickSpan>, ()> {
        let TitleQuerySource::Device(query) = &self.query;
        Ok(query.read_values(0)?.map(|values| TickSpan {
            values,
            graphics: self.graphics,
            submitted_ns: self.submitted_ns,
            valid_bits: query.valid_bits,
            period_ns: f64::from(query.stamps.ctx.properties.limits.timestamp_period),
        }))
    }
}

#[derive(Default, Clone)]
struct TitleTiming {
    pending: Vec<TitleQuery>,
    spans: Vec<TickSpan>,
    queries_lost: u64,
    gfx_lost: bool,
    common_clock: bool,
}

impl TitleTiming {
    fn lose(&mut self, graphics: bool) {
        self.queries_lost += 1;
        self.gfx_lost |= graphics;
    }

    fn resolve(&mut self, expired: bool) -> bool {
        let mut lost = 0;
        let mut gfx_lost = false;
        self.pending.retain(|item| {
            match item.read() {
                Ok(Some(span)) => self.spans.push(span),
                Ok(None) if !expired => return true,
                _ => {
                    lost += 1;
                    gfx_lost |= item.graphics;
                }
            }
            false
        });
        self.queries_lost += lost;
        self.gfx_lost |= gfx_lost;
        self.pending.is_empty()
    }

    fn summarize(&self, now_ns: u64, complete_window: bool, timing: &mut PresentTiming) {
        timing.title_queries_lost = self.queries_lost;
        if !complete_window {
            return;
        }
        if !self.gfx_lost {
            let graphics: Vec<_> = self
                .spans
                .iter()
                .copied()
                .filter(|span| span.graphics)
                .collect();
            if self.common_clock || graphics.len() <= 1 {
                timing.gfx_busy_ns = union_timestamps(&graphics, now_ns).map(|(busy, _)| busy);
            }
        }
        if self.queries_lost != 0 {
            timing.gpu_status = GpuTimingStatus::MissingQuery;
        } else if self.common_clock {
            if let Some((busy, span)) = union_timestamps(&self.spans, now_ns) {
                timing.gpu_busy_ns = Some(busy);
                timing.gpu_span_ns = Some(span);
                timing.gpu_status = GpuTimingStatus::Measured;
            } else {
                timing.gpu_status = GpuTimingStatus::NoCommonDomain;
            }
        } else {
            timing.gpu_status = GpuTimingStatus::NoCommonDomain;
        }
    }
}

#[derive(Clone, Copy)]
struct TickSpan {
    values: [u64; 2],
    graphics: bool,
    submitted_ns: u64,
    valid_bits: u32,
    period_ns: f64,
}

fn union_timestamps(spans: &[TickSpan], now_ns: u64) -> Option<(u64, u64)> {
    let Some(first) = spans.first() else {
        return Some((0, 0));
    };
    let bits = spans.iter().map(|span| span.valid_bits).min()?;
    let earliest_submit = spans.iter().map(|span| span.submitted_ns).min()?;
    let elapsed_ns = now_ns.saturating_sub(earliest_submit) as f64 + first.period_ns;
    let modulus = 1i128 << bits;
    if elapsed_ns >= (modulus / 2) as f64 * first.period_ns {
        return None;
    }
    let mut ordered = Vec::with_capacity(spans.len());
    for span in spans {
        if span.period_ns != first.period_ns {
            return None;
        }
        let [start, end] = span.values.map(i128::from);
        let epoch = i128::from(first.values[0]);
        let relative = (start - epoch + modulus / 2).rem_euclid(modulus) - modulus / 2;
        ordered.push((relative, relative + (end - start).rem_euclid(modulus)));
    }
    ordered.sort_unstable();
    let (begin, mut end) = ordered[0];
    let mut busy = end - begin;
    for &(start, stop) in &ordered[1..] {
        busy += (stop - end.max(start)).max(0);
        end = end.max(stop);
    }
    let span_ns = (end - begin) as f64 * first.period_ns;
    (span_ns <= elapsed_ns).then(|| {
        (
            (busy as f64 * first.period_ns).round() as u64,
            span_ns.round() as u64,
        )
    })
}

struct BufferedSample {
    sample: PresentSample,
    composition: CompositionTiming,
    title: TitleTiming,
    complete_window: bool,
    /// Present whose title timing is still waiting for an enqueued batch to report.
    deferred: Option<DeferredTitle>,
}

/// A title timing whose batch was still enqueued when the present finished.
#[derive(Clone, Copy)]
struct DeferredTitle {
    boundary: u64,
    common_clock: bool,
}

#[derive(Clone, Copy)]
pub enum UrgentWork {
    Compile,
    Link,
}

pub fn benchmark_urgent_work(work: UrgentWork) {
    match work {
        UrgentWork::Compile => {
            pengvin_core::diagnostics::perf::title::compiled();
            crate::light::Counter::Compile
        }
        UrgentWork::Link => {
            pengvin_core::diagnostics::perf::title::linked();
            crate::light::Counter::Link
        }
    }
    .add(1);
    let epoch = PRESENT_GENERATION.load(Ordering::Acquire);
    if epoch != 0
        && let Some(sampler) = present_sampler()
            .as_mut()
            .filter(|sampler| sampler.run.generation == epoch && sampler.closing.is_none())
    {
        sampler.urgent_work(work, monotonic_ns());
    }
}

struct SamplingRun {
    id: Box<str>,
    epoch: u64,
    generation: u64,
}

struct PresentSampler<NextSequence> {
    hud_samples: Vec<HudSample>,
    hud_in_flight: usize,
    shown_presents: Vec<ShownPresent>,
    run: SamplingRun,
    closing: Option<Closing>,
    origin_ns: u64,
    next_seq: NextSequence,
    next_present_id: u64,
    next_boundary: u64,
    title_frames: BTreeMap<u64, TitleTiming>,
    /// Batches enqueued per boundary that have not reported a title timing yet.
    title_outstanding: BTreeMap<u64, u64>,
    in_flight: u64,
    queued: u64,
    enqueued_draws: u64,
    work: VecDeque<(u64, UrgentWork)>,
    samples: Vec<PresentSample>,
    pending: VecDeque<BufferedSample>,
    capacity: usize,
    lost: u64,
}

impl<NextSequence: FnMut() -> u64> PresentSampler<NextSequence> {
    fn new(
        run: SamplingRun,
        origin_ns: u64,
        next_seq: NextSequence,
        capacity: usize,
        work_capacity: usize,
    ) -> Self {
        Self {
            hud_samples: Vec::new(),
            hud_in_flight: 0,
            shown_presents: Vec::new(),
            run,
            closing: None,
            origin_ns,
            next_seq,
            next_present_id: 1,
            next_boundary: 1,
            title_frames: BTreeMap::new(),
            title_outstanding: BTreeMap::new(),
            in_flight: 0,
            queued: 0,
            enqueued_draws: 0,
            work: VecDeque::with_capacity(work_capacity),
            samples: Vec::with_capacity(capacity),
            pending: VecDeque::with_capacity(QUERY_PRESENT_LIMIT as usize + 1),
            capacity,
            lost: 0,
        }
    }

    fn begin(&mut self) -> u64 {
        self.in_flight += 1;
        let id = self.next_present_id;
        self.next_present_id += 1;
        id
    }

    /// Drops title timings the present window has passed, keeping any a pending present is still
    /// waiting for. `next_boundary` runs ahead of `next_present_id` while presents are queued, so
    /// pruning a deferred count on that clock would clear it before `resolve_queries` expires the
    /// present, finalizing a sample as if its batch never existed.
    fn prune_title_frames(&mut self, id: u64) {
        let pending = &self.pending;
        let passed = |key: &u64| {
            id.saturating_sub(*key) > QUERY_PRESENT_LIMIT
                && !pending
                    .iter()
                    .any(|pending| pending.deferred.is_some_and(|d| d.boundary == *key))
        };
        self.title_frames.retain(|key, _| !passed(key));
        self.title_outstanding.retain(|key, _| !passed(key));
    }

    fn urgent_work(&mut self, work: UrgentWork, now_ns: u64) {
        if self.work.len() == self.work.capacity() {
            self.lost += 1;
        } else {
            self.work.push_back((now_ns, work));
        }
    }

    #[expect(clippy::too_many_arguments, reason = "each is one measurement of the present that ends")]
    fn finish(
        &mut self,
        present_id: u64,
        outcome: Option<PresentOutcome>,
        now_ns: u64,
        draws: u64,
        hold_ns: u64,
        cpu_busy_ns: Option<u64>,
        composition: CompositionTiming,
        title: TitleTiming,
        complete_window: bool,
        hud: PresentMetrics,
        deferred: Option<DeferredTitle>,
    ) {
        self.in_flight -= 1;
        let (mut urgent_compiles, mut urgent_links) = (0, 0);
        while let Some((_, work)) = self.work.pop_front_if(|(at_ns, _)| *at_ns < now_ns) {
            match work {
                UrgentWork::Compile => urgent_compiles += 1,
                UrgentWork::Link => urgent_links += 1,
            }
        }
        let seq = (self.next_seq)();
        self.resolve_queries(now_ns, false);
        let Some(outcome) =
            outcome.filter(|_| self.samples.len() + self.pending.len() < self.capacity)
        else {
            self.lost += 1;
            return;
        };
        let sample = PresentSample {
            epoch: self.run.epoch,
            seq,
            at_ns: now_ns - self.origin_ns,
            present_id,
            outcome,
            draws,
            urgent_compiles,
            urgent_links,
            hold_ns,
            timing: PresentTiming {
                cpu_busy_ns,
                sim_to_present_ns: hud.sim_to_present_ns,
                hud_cpu_present_ns: hud.cpu_ns,
                hud_gpu_compose_ns: hud.no_plane.then_some(0),
                ..PresentTiming::default()
            },
        };
        self.pending.push_back(BufferedSample {
            sample,
            composition,
            title,
            complete_window,
            deferred,
        });
        if self.pending.len() == 1 {
            self.resolve_queries(now_ns, false);
        }
    }

    fn resolve_queries(&mut self, now_ns: u64, force: bool) {
        while let Some(pending) = self.pending.front_mut() {
            let expired =
                force || self.next_present_id - pending.sample.present_id > QUERY_PRESENT_LIMIT;
            if let Some(deferred) = pending.deferred {
                // A window closes once the batches enqueued under it have reported, or after the
                // same eight later presents an unfinished query gets.
                let outstanding = self
                    .title_outstanding
                    .get(&deferred.boundary)
                    .copied()
                    .unwrap_or(0);
                let adopted = if outstanding == 0 {
                    Some(self.title_frames.remove(&deferred.boundary).unwrap_or_default())
                } else if expired {
                    // Too late to wait: the outstanding batches are given up like a query that
                    // never completes, so this present cannot claim a measured GPU time it never
                    // saw. An entry a batch creates later is pruned by the present window.
                    let mut title = self
                        .title_frames
                        .get(&deferred.boundary)
                        .cloned()
                        .unwrap_or_default();
                    title.queries_lost = title.queries_lost.saturating_add(outstanding);
                    // The batches could have carried the graphics queue, so no partial graphics
                    // busy time may be reported either.
                    title.gfx_lost = true;
                    Some(title)
                } else {
                    None
                };
                let Some(mut title) = adopted else { break };
                title.common_clock = deferred.common_clock;
                pending.title = title;
                pending.deferred = None;
            }
            let timing = &mut pending.sample.timing;
            if !pending.title.resolve(expired) {
                break;
            }
            match &pending.composition {
                CompositionTiming::Unavailable => {}
                CompositionTiming::Lost => timing.composition_query_lost = true,
                CompositionTiming::Pending {
                    query,
                    submitted_ns,
                    with_hud,
                } => {
                    let key = QueryKey { generation: self.run.generation, present_id: pending.sample.present_id };
                    let elapsed = now_ns.saturating_sub(*submitted_ns);
                    match query.read(key, 0, elapsed) {
                        Ok(Some(span)) => timing.composition_gpu_span_ns = Some(span),
                        Ok(None) if !expired => break,
                        _ => timing.composition_query_lost = true,
                    }
                    if *with_hud {
                        match query.read(key, 2, elapsed) {
                            Ok(Some(span)) => timing.hud_gpu_compose_ns = Some(span),
                            Ok(None) if !expired => break,
                            _ => {}
                        }
                    }
                }
            }
            pending
                .title
                .summarize(now_ns, pending.complete_window, timing);
            if let Some(busy) = timing.gpu_busy_ns {
                crate::frame_cost::card_worked(busy + timing.composition_gpu_span_ns.unwrap_or(0));
            }
            pengvin_probe::emit!(Shown {
                ago: now_ns.saturating_sub(self.origin_ns + pending.sample.at_ns),
                cpu: pending.sample.timing.cpu_busy_ns.unwrap_or(0),
                card: pending.sample.timing.gpu_busy_ns.unwrap_or(0),
                draws: pending.sample.draws,
                urgent: pending.sample.urgent_compiles + pending.sample.urgent_links,
            });
            self.samples
                .push(self.pending.pop_front().expect("pending front").sample);
        }
    }

    fn drain(&mut self, now_ns: u64, force: bool) -> PresentSamples {
        self.resolve_queries(now_ns, force);
        PresentSamples {
            samples: self.samples.split_off(0),
            hud_samples: std::mem::take(&mut self.hud_samples),
            hud_sampler_incomplete: force && self.hud_in_flight != 0,
            shown_presents: std::mem::take(&mut self.shown_presents),
            newly_lost_events: std::mem::take(&mut self.lost),
        }
    }
}

static FRAME: AtomicU64 = AtomicU64::new(0);

/// Device method (slot 78): a frame every `length` microseconds, as the title asks; PengVIn's own interval, when its
/// settings ask one, in its place. The period is how many intervals a frame may take to reach the screen,
/// not part of the rate.
pub extern "win64" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    period: u32,
    _flags: u32,
) -> HRESULT {
    let policy = crate::pacing::policy();
    policy.set_frame_interval(length);
    tracing::info!(interval_ns = policy.interval(), title_us = length, period, "frame interval");
    S_OK
}

pub extern "win64" fn schedule(
    _: This,
    kind: u32,
    offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    crate::pacing::policy().schedule_frame_event(kind, offset)
}

pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Device method (slot 80): the title's frame waits, as the pacing policy says ([`crate::pacing`]). An origin wait
/// begins a frame and hands out its token; a flip wait waits for the present of the token it is given.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "win64" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    if token.is_null() {
        return E_POINTER;
    }
    let _called = pengvin_probe::span!("the title's frame wait");
    let policy = crate::pacing::policy();
    match kind {
        ORIGIN => {
            let frame = policy.origin(timeout_ms, flags, || {
                let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
                pengvin_probe::frame(frame);
                frame
            });
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
            S_OK
        }
        FLIP => {
            // SAFETY: as above.
            let flip = unsafe { token.read() };
            let _waiting = crate::frame_cost::wait();
            let _doing = crate::vk::sent::idle::doing(crate::vk::sent::idle::What::Flip);
            policy.flip(flip, timeout_ms, flags, |point, left| {
                crate::console_side::wait(&[crate::pacing::early::point(point)], left.unwrap_or(u64::MAX)).unwrap_or(true)
            })
        }
        _ => E_INVALIDARG,
    }
}

/// Device method (slot 81): when a frame's origin and present happened, on the title's QueryPerformanceCounter.
pub extern "win64" fn statistics(
    _: This,
    token: u64,
    kinds: u32,
    count: *mut u32,
    out: *mut u8,
) -> HRESULT {
    crate::pacing::statistics(token, kinds, count, out.cast())
}

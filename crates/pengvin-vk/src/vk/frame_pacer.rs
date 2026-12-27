//! Title-frame GPU pacer implementing AMD Anti-Lag 2's control law (`radv_anti_lag.c` + `vk_frame_pacer.c`)
//! on standard Vulkan 1.3 + `VK_KHR_calibrated_timestamps`, delimited by **title frames** rather than raw
//! `vkQueuePresentKHR` calls.
//!
//! Mesa 26.3's RADV `VK_AMD_anti_lag` ignores `VK_ANTI_LAG_STAGE_PRESENT_AMD` and delimits frames on every
//! `vkQueuePresentKHR`, instrumenting only queues that receive `vkQueuePresentKHR`. With frame generation active:
//! - AMD FSR FG presents 2× per title frame on compute queue 3, so `graphics_queue` is never instrumented.
//! - NVIDIA DLSS-G on AMD presents 2×–6× per title frame from its pacing thread with no submits between presents,
//!   creating empty frames that wipe `queuing_delay` and stall `vk_frame_pacer`'s 8-frame ringbuffer.
//!
//! While frame generation is active and `display.frame_start = "anti_lag"`, PengVIn turns RADV's pacer off and
//! runs this pacer on `graphics_queue`, closing each frame once per title frame after all title, composition, and
//! frame-generation graphics submissions for that title frame have been submitted.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::null;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use pengvin_probe::{Mutex, MutexGuard};
use super::{Submission, SubmitBatch, VkQueueHandle};
use pengvin_shader::HostGfx;
use smallvec::SmallVec;

use super::context::VkContext;
use super::ffi::*;

const MAX_FRAMES: usize = 8;
const MAX_SUBMISSIONS: usize = 256;
const MAX_QUERIES: usize = MAX_SUBMISSIONS * 2;
const ONE_MS_NS: u64 = 1_000_000;
const MAX_FRAME_TIME_NS: u64 = 100_000_000; // 10 FPS cap, matching Mesa vk_frame_pacer.c
/// Past the first `STALL_WARMUP_FRAMES` a frame counts for at most twice the average, a cap never below `STALL_FLOOR_NS`.
const STALL_WARMUP_FRAMES: u32 = 8;
const STALL_FLOOR_NS: u64 = 40_000_000;
const RECALIBRATE_INTERVAL_NS: u64 = 8_000_000_000;

const OFF: u8 = 0;
const PREDICT: u8 = 1;
const WAIT: u8 = 2;
static ACTIVE: AtomicU8 = AtomicU8::new(OFF);
static PACER: OnceLock<Option<GpuPacer>> = OnceLock::new();
static COMPLETION: OnceLock<Option<Completion>> = OnceLock::new();

struct Completion {
    ctx: &'static VkContext,
    semaphore: VkSemaphore,
    submitted: AtomicU64,
    released: AtomicU64,
}

#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed) != OFF
}

pub(crate) fn wait_for_gpu(ctx: &'static VkContext, interval_ns: u64) -> bool {
    let first = ACTIVE.load(Ordering::Acquire) != WAIT;
    if first {
        disable();
    }
    let Some(c) = COMPLETION
        .get_or_init(|| {
            Some(Completion {
                ctx,
                semaphore: ctx.create_timeline_semaphore(0).ok()?,
                submitted: AtomicU64::new(0),
                released: AtomicU64::new(0),
            })
        })
        .as_ref()
        .filter(|c| std::ptr::eq(c.ctx, ctx))
    else {
        return false;
    };
    if first {
        ACTIVE.store(WAIT, Ordering::Release);
        tracing::info!("GPU Wait: pacing title frames on graphics completion");
    } else {
        let submitted = c.submitted.load(Ordering::Acquire);
        if submitted != 0
            && !matches!(
                ctx.wait_timeline(c.semaphore, submitted, MAX_FRAME_TIME_NS),
                Ok(true)
            )
        {
            disable();
            return false;
        }
        if interval_ns != 0 {
            crate::pacing::sleep_until(
                c.released
                    .load(Ordering::Relaxed)
                    .saturating_add(interval_ns),
            );
        }
    }
    c.released
        .store(crate::frame::monotonic_ns(), Ordering::Relaxed);
    true
}

/// Whether `ctx` has the Vulkan 1.3 + calibrated timestamp capabilities required by the title-frame GPU pacer.
fn supported(ctx: &VkContext) -> bool {
    ctx.extensions.calibrated_timestamps
        && ctx.dev.get_calibrated_timestamps_khr.is_some()
        && super::shown::device_domains(ctx).contains(&VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
        && ctx.host_query_reset
        && ctx.dev.reset_query_pool.is_some()
        && (36..=64).contains(&ctx.timestamp_bits(ctx.graphics_queue().family()))
        && ctx.properties.limits.timestamp_period.is_finite()
        && ctx.properties.limits.timestamp_period > 0.0
}

fn pacer(ctx: &'static VkContext) -> Option<&'static GpuPacer> {
    PACER
        .get_or_init(|| GpuPacer::create(ctx))
        .as_ref()
        .filter(|p| std::ptr::eq(p.ctx, ctx))
}

/// Enable the title-frame GPU pacer if not already active. Returns `true` if active and ready.
fn enable(ctx: &'static VkContext) -> bool {
    match ACTIVE.load(Ordering::Acquire) {
        PREDICT => return true,
        WAIT => disable(),
        _ => (),
    }
    let Some(p) = pacer(ctx) else {
        return false;
    };
    p.enable()
}

pub(crate) fn disable() {
    if is_active()
        && ACTIVE.swap(OFF, Ordering::AcqRel) == PREDICT
        && let Some(Some(p)) = PACER.get()
    {
        p.disable();
    }
}

/// Mark the start of a new title frame (`INPUT` stage): evaluate completed frames, update the Anti-Lag 2
/// control law, and sleep until the calculated deadline (respecting `interval_ns`).
///
/// Returns `true` if handled by the title-frame GPU pacer, `false` if unavailable (caller may fall back).
pub(crate) fn input(ctx: &'static VkContext, interval_ns: u64) -> bool {
    if !enable(ctx) {
        return false;
    }
    let Some(p) = pacer(ctx) else {
        return false;
    };
    p.input_and_sleep(interval_ns)
}

/// Mark the end of the current title frame's `graphics_queue` work (called once per title frame after
/// composition and frame-generation dispatch submits).
pub(crate) fn end_frame(ctx: &'static VkContext) {
    if ACTIVE.load(Ordering::Relaxed) != PREDICT {
        return;
    }
    if let Some(p) = pacer(ctx) {
        p.end_frame();
    }
}

pub(super) fn submit_marked(
    ctx: &VkContext,
    queue: &MutexGuard<'_, VkQueue>,
    submits: &[Submission<'_>],
    fence: VkFence,
    composition: bool,
) -> VkResult {
    match ACTIVE.load(Ordering::Acquire) {
        PREDICT if !submits.is_empty() => {
            if let Some(Some(p)) = PACER.get()
                && std::ptr::eq(p.ctx, ctx)
            {
                return p.submit2(queue, submits, fence, composition);
            }
        }
        WAIT if submits.iter().any(|s| !s.cmds.is_empty()) => {
            if let Some(Some(c)) = COMPLETION.get()
                && std::ptr::eq(c.ctx, ctx)
            {
                let value = c.submitted.load(Ordering::Relaxed) + 1;
                let result = VkQueueHandle::issue(ctx, queue, submits, fence, Some((c.semaphore, value)));
                if result == VK_SUCCESS {
                    c.submitted.store(value, Ordering::Release);
                }
                return result;
            }
        }
        _ => (),
    }
    VkQueueHandle::issue(ctx, queue, submits, fence, None)
}

/// Instrument a Vulkan 1.0 `vkQueueSubmit` on `graphics_queue` (used by AMD's FSR FG swapchain callback)
/// by translating `VkSubmitInfo` (+ optional `VkTimelineSemaphoreSubmitInfo`) to `VkSubmitInfo2`.
/// Falls back to `raw_submit` if an unrecognized `pNext` structure is present.
///
/// # Safety
/// Caller must hold `ctx.graphics_queue().lock()` and provide valid `VkSubmitInfo` array and `fence`.
pub(crate) unsafe fn submit1(
    ctx: &VkContext,
    queue: &MutexGuard<'_, VkQueue>,
    count: u32,
    submits: *const VkSubmitInfo,
    fence: VkFence,
    raw_submit: unsafe extern "system" fn(VkQueue, u32, *const c_void, VkFence) -> VkResult,
) -> VkResult {
    if count == 0 || submits.is_null() {
        return unsafe { raw_submit(**queue, count, submits.cast(), fence) };
    }
    let slice = unsafe { std::slice::from_raw_parts(submits, count as usize) };
    let Some(translated) = (unsafe { translate_submit_info(slice) }) else {
        return unsafe { raw_submit(**queue, count, submits.cast(), fence) };
    };
    let batches: SmallVec<[_; 4]> = translated.iter().map(SubmitBatch::view).collect();
    ctx.graphics_queue().deliver(ctx, queue, &batches, fence, Some(false))
}

/// Calibrated GPU-to-host clock mapping (identical EMA drift model to Mesa `vk_frame_pacer_calibrate`).
#[derive(Clone, Copy, Debug)]
struct Calibration {
    base_device_ts: u64,
    base_host_ts: u64,
    timestamp_period_ns: f64,
}

impl Calibration {
    fn new(device_ts: u64, host_ts: u64, timestamp_period_ns: f64) -> Self {
        Self {
            base_device_ts: device_ts,
            base_host_ts: host_ts,
            timestamp_period_ns,
        }
    }

    fn predicted_ticks(&self, host_ns: u64) -> u64 {
        let elapsed = host_ns.saturating_sub(self.base_host_ts);
        let ticks = (elapsed as f64 / self.timestamp_period_ns).round() as u64;
        self.base_device_ts.wrapping_add(ticks)
    }

    fn ticks_near(&self, raw: u64, host_ns: u64, bits: u32) -> u64 {
        if bits == 64 {
            return raw;
        }
        let expected = self.predicted_ticks(host_ns);
        let shift = 64 - bits;
        let delta = (raw.wrapping_sub(expected) << shift) as i64 >> shift;
        expected.wrapping_add_signed(delta)
    }

    /// Update base timestamps using 25% EMA error correction against predicted GPU tick progression.
    fn update(&mut self, device_ts: u64, host_ts: u64) {
        let predicted = self.predicted_ticks(host_ts);
        let error = device_ts.wrapping_sub(predicted) as i64;
        let stopped = error.unsigned_abs() as f64 * self.timestamp_period_ns > MAX_FRAME_TIME_NS as f64;
        self.base_host_ts = host_ts;
        self.base_device_ts = if stopped { device_ts } else { predicted.wrapping_add_signed(error / 4) };
    }

    /// Convert a GPU device timestamp tick into calibrated host monotonic nanoseconds.
    fn device_to_host_ns(&self, device_ts: u64) -> i64 {
        let delta_ticks = device_ts.wrapping_sub(self.base_device_ts) as i64;
        let delta_ns = (delta_ticks as f64 * self.timestamp_period_ns) as i128;
        (self.base_host_ts as i128).saturating_add(delta_ns) as i64
    }
}

/// Pure Anti-Lag 2 control law matching Mesa 26.3's `radv_anti_lag.c`, isolated for deterministic testing.
#[derive(Clone, Copy, Debug, Default)]
struct Controller {
    avg_frame_time: u64,
    deviation: u64,
    prev_input_begin: u64,
    queuing_delay: i64,
    recalibrate_when: u64,
    span: u64,
    adjust: i64,
    prior_end_ns: u64,
    reserve_ns: u64,
    samples: u32,
}

impl Controller {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Update control state from a completed title frame's measured GPU time and minimum queuing delay.
    fn on_frame(&mut self, mut frame_time: u64, mut min_delay: u64) {
        // Half of a stall (a shader compile, a load) would go into the average, and the next input wait for it: a second
        // hitch. A scene that did get slower still raises the average each frame, and the cap with it.
        if self.samples >= STALL_WARMUP_FRAMES {
            let cap = self.avg_frame_time.saturating_mul(2).max(STALL_FLOOR_NS);
            frame_time = frame_time.min(cap);
            min_delay = min_delay.min(cap);
        }
        if frame_time > 0 {
            self.samples = self.samples.saturating_add(1);
            let expected_total = self.queuing_delay + self.avg_frame_time as i64;
            let current_total = min_delay as i64 + frame_time as i64;
            let deviation = (expected_total - current_total).unsigned_abs();
            let diff = deviation as i64 - self.deviation as i64;
            self.deviation = (self.deviation as i64 + diff / 8).max(0) as u64;
            self.avg_frame_time = (self.avg_frame_time + frame_time) / 2;
        }
        self.queuing_delay = -self.queuing_delay / 4 + (min_delay as i64) / 2;
    }

    fn on_span(&mut self, span: u64, delay: u64, late: u64, smooth: bool) {
        let previous = self.span.saturating_add_signed(self.adjust);
        self.span = if self.span == 0 {
            span
        } else {
            let observed = span.min(self.span + self.span / 8);
            (self.span * 2 + observed) / 3
        };
        let target = (self.span / 3).clamp(3 * ONE_MS_NS, 7 * ONE_MS_NS);
        let slack = (self.span / 5).min(5 * ONE_MS_NS);
        let need = late.max(slack.saturating_sub(delay)).min(slack);
        self.reserve_ns = need.max(self.reserve_ns * 3 / 4);
        let credit = self.reserve_ns.saturating_sub(delay / 2);
        let error = delay as i64 - target as i64;
        let min = -(self.span as i64 / 3);
        self.adjust = (error / 6 - credit as i64).clamp(min, 1_200_000);
        if smooth && previous != 0 {
            let margin = (self.span / 64 + error.unsigned_abs() / 16).clamp(125_000, 700_000);
            let shorten = if late != 0 || delay < ONE_MS_NS { (self.span / 6).max(margin) } else { margin };
            let extend = if delay > target + 2 * ONE_MS_NS { 1_200_000 } else { margin };
            let demand = self.span.saturating_add_signed(self.adjust);
            let next = demand.clamp(previous.saturating_sub(shorten), previous.saturating_add(extend));
            self.adjust = (next as i64 - self.span as i64).clamp(min, 1_200_000);
        }
    }

    /// Keep the last frame duration and input clock when falling back to individual
    /// submissions. A pause must not count as GPU starvation when XeFG resumes.
    fn leave_span(&mut self) {
        if self.span != 0 {
            *self = Self {
                avg_frame_time: self.span,
                prev_input_begin: self.prev_input_begin,
                recalibrate_when: self.recalibrate_when,
                ..Self::default()
            };
        }
    }

    /// Compute the target inter-input delay in nanoseconds, honoring `interval_ns` (exact cap, 0 = uncapped).
    fn wait_time(&self, interval_ns: u64) -> u64 {
        if self.span != 0 {
            return self.span.saturating_add_signed(self.adjust).max(interval_ns);
        }
        let slack = self.deviation.min(ONE_MS_NS) as i64;
        let delay = (self.avg_frame_time as i64 + self.queuing_delay - slack).max(0) as u64;
        delay.max(interval_ns)
    }

    /// Advance input pacing to the next title frame at `now` (monotonic ns).
    /// Returns `(next_deadline, should_recalibrate)`.
    fn next_deadline(&mut self, now: u64, interval_ns: u64) -> (u64, bool) {
        let delay = self.wait_time(interval_ns);
        let next_deadline = self.prev_input_begin.saturating_add(delay);
        let should_recalibrate = next_deadline > self.recalibrate_when;
        if should_recalibrate {
            self.recalibrate_when = next_deadline.saturating_add(RECALIBRATE_INTERVAL_NS);
        }
        self.prev_input_begin = now.max(next_deadline);
        (next_deadline, should_recalibrate)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameRecord {
    bookends: bool,
    composition: Option<usize>,
    signal_value: u64,
    pairs: usize,
    incomplete: bool,
}

#[derive(Clone, Copy, Debug)]
struct QuerySlot {
    query_idx: u32,
    submit_ts: u64,
    /// The title's command buffers in the submit it times.
    cmds: u32,
}

enum Timing {
    Submissions,
    Bookends,
    XefgBookends,
    RetryXefg,
}

struct PacerState {
    timing: Timing,
    enabled: bool,
    frames: VecDeque<FrameRecord>,
    active_frame: Option<FrameRecord>,
    queries: VecDeque<QuerySlot>,
    next_query: u32,
    semaphore_value: u64,
    calibration: Calibration,
}

struct GpuPacer {
    ctx: &'static VkContext,
    _cmd_pool: super::commands::CommandPool<'static>,
    query_pool: super::Timestamps,
    cmd_buffers: [VkCommandBuffer; MAX_QUERIES],
    semaphore: VkSemaphore,
    state: Mutex<PacerState>,
    controller: Mutex<Controller>,
    stats: Mutex<TelemetryWindow>,
}

#[derive(Default)]
struct TelemetryWindow {
    started_ns: u64,
    inputs: u64,
    evaluated: u64,
    sleep_ns_sum: u64,
    max_queuing_ns: u64,
}

impl GpuPacer {
    fn create(ctx: &'static VkContext) -> Option<Self> {
        if !supported(ctx) {
            tracing::warn!(
                calibrated = ctx.extensions.calibrated_timestamps,
                host_query_reset = ctx.host_query_reset,
                gfx_ts_bits = ctx.timestamp_bits(ctx.graphics_queue().family()),
                period = ctx.properties.limits.timestamp_period,
                "GPU-Timed: unavailable on this Vulkan device"
            );
            return None;
        }
        let reset_query_pool = ctx.dev.reset_query_pool?;
        Self::record(ctx, reset_query_pool).map_err(|e| {
            tracing::warn!(?e, "title-frame GPU pacer: timestamp setup failed");
        }).ok()
    }

    fn record(ctx: &'static VkContext, reset: PFN_vkResetQueryPool) -> Result<Self, super::VkError> {
        let (cmd_pool, cmd_buffers) = ctx.commands::<MAX_QUERIES>(ctx.graphics_queue(), 0)?;
        let mut query_pool = super::Timestamps::new(ctx, MAX_QUERIES as u32)?;
        query_pool.reset(reset);
        for (idx, &cmd) in cmd_buffers.iter().enumerate() {
            let stage = if idx % 2 == 0 {
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
            } else {
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
            };
            ctx.begin_commands(cmd, 0)?;
            unsafe { (ctx.dev.cmd_write_timestamp2)(cmd, stage, query_pool.raw, idx as u32) };
            super::VkError::check("vkEndCommandBuffer", unsafe { (ctx.dev.end_command_buffer)(cmd) })?;
        }
        let semaphore = ctx.create_timeline_semaphore(0)?;
        let calibration = Calibration::new(0, 0, f64::from(ctx.properties.limits.timestamp_period));
        Ok(Self {
            ctx,
            _cmd_pool: cmd_pool,
            query_pool,
            cmd_buffers,
            semaphore,
            state: Mutex::new(PacerState {
                timing: Timing::Submissions,
                enabled: false,
                frames: VecDeque::with_capacity(MAX_FRAMES),
                active_frame: None,
                queries: VecDeque::with_capacity(MAX_SUBMISSIONS),
                next_query: 0,
                semaphore_value: 0,
                calibration,
            }),
            controller: Mutex::new(Controller::default()),
            stats: Mutex::new(TelemetryWindow::default()),
        })
    }

    fn enable(&self) -> bool {
        let _controller = self.controller.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.enabled {
            return true;
        }
        if !st.queries.is_empty() {
            if !matches!(
                self.ctx
                    .wait_timeline(self.semaphore, st.semaphore_value, 0),
                Ok(true)
            ) {
                return false;
            }
            let Some(reset) = self.ctx.dev.reset_query_pool else {
                return false;
            };
            unsafe { reset(self.ctx.device, self.query_pool.raw, 0, MAX_QUERIES as u32) };
            st.queries.clear();
            st.next_query = 0;
        }
        let Some((dev_ts, host_ts)) = read_calibrated_pair(self.ctx) else {
            return false;
        };
        st.calibration = Calibration::new(dev_ts, host_ts, f64::from(self.ctx.properties.limits.timestamp_period));
        st.active_frame = Some(FrameRecord::default());
        st.timing = if self.ctx.host().gfx11_0() || self.ctx.gfx11_5() {
            Timing::Bookends
        } else if self.ctx.host().generation() == Some(HostGfx::Gfx12) {
            Timing::XefgBookends
        } else {
            Timing::Submissions
        };
        st.enabled = true;
        ACTIVE.store(PREDICT, Ordering::Release);
        tracing::info!("GPU-Timed: pacing title frames from graphics timestamps");
        true
    }

    fn disable(&self) {
        let mut ctrl = self.controller.lock().unwrap_or_else(|e| e.into_inner());
        self.stop(&mut ctrl);
    }

    fn stop(&self, ctrl: &mut Controller) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ACTIVE.store(OFF, Ordering::Release);
        st.enabled = false;
        st.active_frame = None;
        st.frames.clear();
        ctrl.reset();
        *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = TelemetryWindow::default();
    }

    fn end_frame(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.enabled {
            return;
        }
        if let Some(finished) = st.active_frame.take()
            && finished.pairs > 0
        {
            st.frames.push_back(finished);
        }
        if st.frames.len() < MAX_FRAMES {
            st.active_frame = Some(FrameRecord::default());
        }
    }

    fn submit2(
        &self,
        queue: &MutexGuard<'_, VkQueue>,
        submits: &[Submission<'_>],
        fence: VkFence,
        composition: bool,
    ) -> VkResult {
        let raw = || VkQueueHandle::issue(self.ctx, queue, submits, fence, None);
        let work = || submits.iter().filter(|s| !s.cmds.is_empty());
        let pairs = work().count();
        if pairs == 0 {
            return raw();
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut frame) = st.active_frame else {
            drop(st);
            return raw();
        };
        if frame.pairs == 0 {
            // Choose once per title frame. XeFG can pause or switch while work is in flight.
            frame.bookends = match st.timing {
                Timing::Submissions => false,
                Timing::Bookends => true,
                Timing::XefgBookends => matches!(super::dlssg::current(), Some((super::dlssg::Mode::Xefg, _))),
                Timing::RetryXefg => false,
            };
        }
        if frame.bookends && frame.pairs != 0 && !composition && frame.composition.is_none() {
            drop(st);
            return raw();
        }
        if frame.incomplete
            || frame.pairs + pairs > MAX_SUBMISSIONS / 2
            || st.queries.len() + pairs > MAX_SUBMISSIONS
        {
            frame.incomplete = true;
            st.active_frame = Some(frame);
            drop(st);
            return raw();
        }

        if frame.bookends && composition {
            frame.composition = Some(frame.pairs + pairs - 1);
        }
        let signal_value = st.semaphore_value + 1;
        let total = work().map(|s| s.cmds.len()).sum::<usize>();
        let mut cmds = SmallVec::<[_; 16]>::with_capacity(total + 2 * pairs);
        let timestamp = |idx| VkCommandBufferSubmitInfo::command(self.cmd_buffers[idx]);
        for (i, batch) in work().enumerate() {
            let next = (st.next_query as usize + 2 * i) % MAX_QUERIES;
            cmds.push(timestamp(next));
            cmds.extend_from_slice(batch.cmds);
            cmds.push(timestamp(next + 1));
        }
        let mut remaining = cmds.as_slice();
        let mut wrapped = SmallVec::<[_; 4]>::from_slice(submits);
        for batch in wrapped.iter_mut().filter(|s| !s.cmds.is_empty()) {
            (batch.cmds, remaining) = remaining.split_at(batch.cmds.len() + 2);
        }
        let submit_ts = crate::frame::monotonic_ns();
        let result = VkQueueHandle::issue(self.ctx, queue, &wrapped, fence, Some((self.semaphore, signal_value)));
        if result == VK_SUCCESS {
            if frame.pairs == 0 && matches!(st.timing, Timing::RetryXefg) {
                st.timing = Timing::XefgBookends;
            }
            for batch in work() {
                let query_idx = st.next_query;
                st.queries.push_back(QuerySlot {
                    query_idx,
                    submit_ts,
                    cmds: batch.cmds.len() as u32,
                });
                st.next_query = (query_idx + 2) % MAX_QUERIES as u32;
            }
            st.semaphore_value = signal_value;
            frame.signal_value = signal_value;
            frame.pairs += pairs;
            st.active_frame = Some(frame);
        }
        result
    }

    fn evaluate(&self, ctrl: &mut Controller) -> bool {
        let Some(reset) = self.ctx.dev.reset_query_pool else {
            return false;
        };
        let mut first = true;
        loop {
            let (frame, timeout, calibration, slots) = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.enabled {
                    return false;
                }
                let Some(&frame) = st.frames.front() else {
                    return true;
                };
                let timeout = if first && st.frames.len() >= 2 {
                    MAX_FRAME_TIME_NS
                } else {
                    0
                };
                let slots: SmallVec<[QuerySlot; 32]> =
                    st.queries.iter().take(frame.pairs).copied().collect();
                (frame, timeout, st.calibration, slots)
            };
            match self
                .ctx
                .wait_timeline(self.semaphore, frame.signal_value, timeout)
            {
                Ok(true) => (),
                Ok(false) => return timeout == 0,
                Err(_) => return false,
            }
            first = false;
            let mut gpu_ts = [0u64; MAX_SUBMISSIONS];
            let mut valid = !frame.incomplete;
            let mut start = slots[0].query_idx;
            let mut remaining = &mut gpu_ts[..frame.pairs * 2];
            while !remaining.is_empty() {
                let count = remaining.len().min(MAX_QUERIES - start as usize);
                let (run, rest) = remaining.split_at_mut(count);
                if valid {
                    valid = self.query_pool.read(start, run, 0) == VK_SUCCESS;
                }
                unsafe { reset(self.ctx.device, self.query_pool.raw, start, count as u32) };
                remaining = rest;
                start = 0;
            }
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.frames.pop_front();
                st.queries.drain(..frame.pairs);
            }
            if !valid {
                ctrl.prior_end_ns = 0;
                continue;
            }
            let stamps = &mut gpu_ts[..frame.pairs * 2];
            let bits = self.ctx.timestamp_bits(self.ctx.graphics_queue().family());
            if bits < 64 {
                let now = crate::frame::monotonic_ns();
                let half_wrap = (1u64 << (bits - 1)) as f64 * calibration.timestamp_period_ns;
                if now.saturating_sub(slots[0].submit_ts) as f64 >= half_wrap {
                    ctrl.prior_end_ns = 0;
                    continue;
                }
                for stamp in stamps.iter_mut() {
                    *stamp = calibration.ticks_near(*stamp, now, bits);
                }
            }
            if frame.bookends {
                let Some(last) = frame.composition.filter(|&i| i > 0 && i + 1 == frame.pairs) else {
                    // A switch can interrupt an XeFG batch. Take a full sample before retrying.
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.timing = match st.timing {
                        Timing::XefgBookends | Timing::RetryXefg => Timing::RetryXefg,
                        _ => Timing::Submissions,
                    };
                    ctrl.leave_span();
                    continue;
                };
                let ticks = stamps[2 * last + 1].saturating_sub(stamps[0]);
                let span = (ticks as f64 * calibration.timestamp_period_ns) as u64;
                if span == 0 || span > MAX_FRAME_TIME_NS {
                    ctrl.prior_end_ns = 0;
                    continue;
                }
                let lag = |i: usize| {
                    calibration.device_to_host_ns(stamps[2 * i])
                        .saturating_sub(slots[i].submit_ts as i64)
                        .max(0) as u64
                };
                let head = lag(0).min(MAX_FRAME_TIME_NS);
                let tail = lag(last).min(MAX_FRAME_TIME_NS);
                let delay = head.min(tail);
                let late = if ctrl.prior_end_ns == 0 {
                    0
                } else {
                    slots[0].submit_ts.saturating_sub(ctrl.prior_end_ns).min(span)
                };
                ctrl.prior_end_ns = calibration.device_to_host_ns(stamps[2 * last + 1]).max(0) as u64;
                let smooth = self.ctx.host().gfx11_0() || self.ctx.host().generation() == Some(HostGfx::Gfx12);
                ctrl.on_span(span, delay, late, smooth);
                crate::light::pacer(span, delay);
                let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.evaluated += 1;
                stats.max_queuing_ns = stats.max_queuing_ns.max(delay);
                continue;
            }
            ctrl.leave_span();
            submit_stats(&slots, stamps, calibration.timestamp_period_ns);
            if let Some((duration, delay)) = compute_frame_metrics(&slots, stamps, &calibration) {
                crate::light::pacer(duration, delay);
                ctrl.on_frame(duration, delay);
                let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.evaluated += 1;
                stats.max_queuing_ns = stats.max_queuing_ns.max(delay);
            }
        }
    }

    fn input_and_sleep(&self, interval_ns: u64) -> bool {
        let (next_deadline, snap) = {
            let mut ctrl = self.controller.lock().unwrap_or_else(|e| e.into_inner());
            if !self.evaluate(&mut ctrl) {
                self.stop(&mut ctrl);
                return false;
            }
            let now = crate::frame::monotonic_ns();
            let (deadline, recal) = ctrl.next_deadline(now, interval_ns);
            if recal && let Some((dev_ts, host_ts)) = read_calibrated_pair(self.ctx) {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let ticks = st.calibration.ticks_near(
                    dev_ts,
                    host_ts,
                    self.ctx.timestamp_bits(self.ctx.graphics_queue().family()),
                );
                st.calibration.update(ticks, host_ts);
            }
            (deadline, *ctrl)
        };

        let before_sleep = crate::frame::monotonic_ns();
        crate::pacing::sleep_until(next_deadline);
        let after_sleep = crate::frame::monotonic_ns();
        let slept_ns = after_sleep.saturating_sub(before_sleep);

        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        if stats.started_ns == 0 {
            stats.started_ns = after_sleep;
        }
        stats.inputs += 1;
        stats.sleep_ns_sum = stats.sleep_ns_sum.saturating_add(slept_ns);
        let elapsed_ns = after_sleep.saturating_sub(stats.started_ns);
        if elapsed_ns >= 5_000_000_000 && stats.evaluated > 0 {
            let avg_sleep_ms = (stats.sleep_ns_sum as f64 / stats.inputs as f64) / 1e6;
            tracing::debug!(
                evaluated = stats.evaluated,
                avg_gpu_ms = format!("{:.2}", snap.avg_frame_time as f64 / 1e6),
                queuing_delay_ms = format!("{:.2}", snap.queuing_delay as f64 / 1e6),
                max_min_delay_ms = format!("{:.2}", stats.max_queuing_ns as f64 / 1e6),
                deviation_ms = format!("{:.2}", snap.deviation as f64 / 1e6),
                avg_sleep_ms = format!("{:.2}", avg_sleep_ms),
                "GPU-Timed: 5s summary"
            );
            stats.started_ns = after_sleep;
            stats.inputs = 0;
            stats.evaluated = 0;
            stats.sleep_ns_sum = 0;
            stats.max_queuing_ns = 0;
        }
        true
    }
}

pub(super) fn read_calibrated_pair(ctx: &VkContext) -> Option<(u64, u64)> {
    let get = ctx.dev.get_calibrated_timestamps_khr?;
    let infos = [
        VkCalibratedTimestampInfoKHR {
            sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
            pNext: null(),
            timeDomain: VK_TIME_DOMAIN_DEVICE_KHR,
        },
        VkCalibratedTimestampInfoKHR {
            sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
            pNext: null(),
            timeDomain: VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR,
        },
    ];
    let mut ts = [0u64; 2];
    let mut deviation = 0u64;
    let res = unsafe {
        get(
            ctx.device,
            2,
            infos.as_ptr(),
            ts.as_mut_ptr(),
            &mut deviation,
        )
    };
    (res == VK_SUCCESS && deviation <= super::shown::CALIBRATED_MOST).then_some((ts[0], ts[1]))
}

/// What the title's graphics submits did on the GPU, told every 5 s: how many a title frame had, how long the longest
/// ran, and how long a frame kept the GPU busy. Another process's GPU work (the compositor's) queued behind a submit waits
/// for it to end.
fn submit_stats(slots: &[QuerySlot], gpu_ts: &[u64], period_ns: f64) {
    struct Acc {
        since: Option<std::time::Instant>,
        frames: u64,
        submits: u64,
        longest: f64,
        over_4ms: u64,
        busy: f64,
        span: f64,
        /// Where in its frame each long submit was, counted from the last (0 = the frame's last submit): how often.
        long_at_from_end: [u64; 8],
        long_ms: [f64; 8],
        /// Command buffers in the long submits: fewest, most, and in all.
        long_cmds: (u32, u32, u64),
    }
    static ACC: Mutex<Acc> = Mutex::new(Acc { since: None, frames: 0, submits: 0, longest: 0.0, over_4ms: 0, busy: 0.0, span: 0.0,
        long_at_from_end: [0; 8], long_ms: [0.0; 8], long_cmds: (u32::MAX, 0, 0) });
    let pairs = gpu_ts.as_chunks::<2>().0;
    let lengths: Vec<f64> = pairs.iter().map(|p| if p[1] > p[0] { (p[1] - p[0]) as f64 * period_ns / 1e6 } else { 0.0 }).collect();
    let mut acc = ACC.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let since = *acc.since.get_or_insert(now);
    acc.frames += 1;
    for (i, &ms) in lengths.iter().enumerate() {
        let from_end = (lengths.len() - 1 - i).min(7);
        if ms > 4.0 {
            let cmds = slots.get(i).map_or(0, |s| s.cmds);
            acc.long_cmds = (acc.long_cmds.0.min(cmds), acc.long_cmds.1.max(cmds), acc.long_cmds.2 + u64::from(cmds));
            acc.long_at_from_end[from_end] += 1;
            acc.long_ms[from_end] += ms;
        }
        if ms == 0.0 {
            continue;
        }
        acc.submits += 1;
        acc.longest = acc.longest.max(ms);
        acc.over_4ms += u64::from(ms > 4.0);
        acc.busy += ms;
    }
    let first = pairs.iter().map(|p| p[0]).filter(|&t| t != 0).min();
    let last = pairs.iter().map(|p| p[1]).max();
    if let (Some(first), Some(last)) = (first, last) && last > first {
        acc.span += (last - first) as f64 * period_ns / 1e6;
    }
    if now.duration_since(since) >= std::time::Duration::from_secs(5) && acc.frames > 0 {
        let frames = acc.frames as f64;
        tracing::info!(
            frames = acc.frames,
            submits_per_frame = format_args!("{:.1}", acc.submits as f64 / frames),
            longest_submit_ms = format_args!("{:.2}", acc.longest),
            submits_over_4ms = acc.over_4ms,
            gpu_busy_per_frame_ms = format_args!("{:.2}", acc.busy / frames),
            first_to_last_per_frame_ms = format_args!("{:.2}", acc.span / frames),
            long_submit_cmds_fewest_most = ?(acc.long_cmds.0, acc.long_cmds.1),
            long_submit_cmds_mean = format_args!("{:.1}", acc.long_cmds.2 as f64 / acc.over_4ms.max(1) as f64),
            long_submits_by_place_from_end = ?acc.long_at_from_end.iter().zip(acc.long_ms).map(|(&n, ms)| (n, if n == 0 { 0.0 } else { (ms / n as f64 * 100.0).round() / 100.0 })).collect::<Vec<_>>(),
            "title frame GPU work: the graphics submits of the last 5 s"
        );
        *acc = Acc { since: Some(now), frames: 0, submits: 0, longest: 0.0, over_4ms: 0, busy: 0.0, span: 0.0,
            long_at_from_end: [0; 8], long_ms: [0.0; 8], long_cmds: (u32::MAX, 0, 0) };
    }
}

fn compute_frame_metrics(
    slots: &[QuerySlot],
    gpu_ts: &[u64],
    calibration: &Calibration,
) -> Option<(u64, u64)> {
    let mut intervals = SmallVec::<[(u64, u64); 32]>::with_capacity(slots.len());
    let mut min_delay = i64::MAX;

    for (slot, ts_pair) in slots.iter().zip(gpu_ts.as_chunks::<2>().0.iter()) {
        let begin_gpu = ts_pair[0];
        let end_gpu = ts_pair[1];
        if end_gpu > begin_gpu {
            intervals.push((begin_gpu, end_gpu));
        }

        let begin_host_ns = calibration.device_to_host_ns(begin_gpu);
        let submission_delay = begin_host_ns.saturating_sub(slot.submit_ts as i64);
        min_delay = min_delay.min(submission_delay);
    }

    if intervals.is_empty() {
        return None;
    }

    intervals.sort_unstable_by_key(|&(start, _)| start);
    let mut busy_ticks = 0u64;
    let (mut cur_start, mut cur_end) = intervals[0];
    for &(start, end) in &intervals[1..] {
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            busy_ticks = busy_ticks.saturating_add(cur_end - cur_start);
            cur_start = start;
            cur_end = end;
        }
    }
    busy_ticks = busy_ticks.saturating_add(cur_end - cur_start);

    let frame_time = ((busy_ticks as f64) * calibration.timestamp_period_ns) as u64;
    Some((
        frame_time.min(MAX_FRAME_TIME_NS),
        (min_delay.max(0) as u64).min(MAX_FRAME_TIME_NS),
    ))
}

#[repr(C)]
struct BaseInStructure {
    s_type: VkStructureType,
    p_next: *const c_void,
}

/// Translate Vulkan 1.0 `VkSubmitInfo` batches into `VkSubmitInfo2`.
/// Supports optional `VkTimelineSemaphoreSubmitInfo` in `pNext`; returns `None` if an unknown `pNext`
/// struct is present so the caller can fall back safely to raw `vkQueueSubmit`.
unsafe fn translate_submit_info(submits: &[VkSubmitInfo]) -> Option<Vec<SubmitBatch>> {
    unsafe fn list<'a, T>(_: &'a VkSubmitInfo, ptr: *const T, n: u32) -> Option<&'a [T]> {
        if n == 0 { return Some(&[]); }
        if ptr.is_null() { return None; }
        Some(unsafe { std::slice::from_raw_parts(ptr, n as usize) })
    }

    let mut batches = Vec::with_capacity(submits.len());
    for s in submits {
        let mut timeline: Option<&VkTimelineSemaphoreSubmitInfo> = None;
        let mut next = s.pNext;
        while !next.is_null() {
            // SAFETY: caller provides a valid Vulkan pNext chain.
            let base = unsafe { &*next.cast::<BaseInStructure>() };
            if base.s_type == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO {
                // SAFETY: sType matched VkTimelineSemaphoreSubmitInfo.
                timeline = Some(unsafe { &*next.cast::<VkTimelineSemaphoreSubmitInfo>() });
                next = base.p_next;
            } else {
                return None;
            }
        }

        let (waits, stages, cmds, signals) = unsafe {
            (
                list(s, s.pWaitSemaphores, s.waitSemaphoreCount)?,
                list(s, s.pWaitDstStageMask, s.waitSemaphoreCount)?,
                list(s, s.pCommandBuffers, s.commandBufferCount)?,
                list(s, s.pSignalSemaphores, s.signalSemaphoreCount)?,
            )
        };
        let (before, after) = match timeline {
            Some(t) => unsafe {
                (
                    list(s, t.pWaitSemaphoreValues, t.waitSemaphoreValueCount).unwrap_or_default(),
                    list(s, t.pSignalSemaphoreValues, t.signalSemaphoreValueCount).unwrap_or_default(),
                )
            },
            None => (&[][..], &[][..]),
        };
        let point = |i: usize, semaphore, values: &[u64]| {
            VkSemaphoreSubmitInfo::point(semaphore, values.get(i).copied().unwrap_or(0))
        };
        batches.push(SubmitBatch {
            waits: waits.iter().zip(stages).enumerate().map(|(i, (&semaphore, &stage))| {
                VkSemaphoreSubmitInfo { stageMask: stage.into(), ..point(i, semaphore, before) }
            }).collect(),
            cmds: cmds.iter().copied().map(VkCommandBufferSubmitInfo::command).collect(),
            signals: signals.iter().enumerate().map(|(i, &sem)| point(i, sem, after)).collect(),
        });
    }
    Some(batches)
}

#[cfg(test)]
mod tests;

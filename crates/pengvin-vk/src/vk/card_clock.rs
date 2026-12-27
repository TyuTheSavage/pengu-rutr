use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_probe::Mutex;
use smallvec::SmallVec;

use super::commands::CommandPool;
use super::context::{VkContext, VkQueueHandle};
use super::ffi::*;
use super::sent::idle;
use super::{Submission, Timestamps, VkError};

const MOST_IN_FLIGHT: usize = 256;
const WINDOW_NS: i64 = 500_000_000;
const SETTLING_NS: i64 = 100_000_000;
const GATHERED: usize = 64;

static ON: AtomicBool = AtomicBool::new(false);
static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed) && !crate::frame::samples_presents() || idle::on()
}

pub(super) fn open(ctx: &'static VkContext) -> bool {
    CLOCK.get_or_init(|| Clock::new(ctx)).is_some()
}

pub(super) fn bits() -> Option<u32> {
    Some(CLOCK.get()?.as_ref()?.bits)
}

pub(super) fn gather() {
    if let Some(clock) = CLOCK.get().and_then(Option::as_ref) {
        clock.collect(|ticks, sent| {
            if let Some(sent) = sent {
                idle::ran(sent, ticks);
            }
        });
    }
}

pub(crate) fn watch(ctx: Option<&'static VkContext>) {
    let clock = ctx.and_then(|ctx| CLOCK.get_or_init(|| Clock::new(ctx)).as_ref());
    ON.store(clock.is_some(), Ordering::Release);
}

struct Clock {
    ctx: &'static VkContext,
    reset: PFN_vkResetQueryPool,
    bits: u32,
    lanes: Mutex<Vec<Lane>>,
}

struct Lane {
    family: u32,
    index: u32,
    semaphore: VkSemaphore,
    value: u64,
    made: usize,
    idle: Vec<Stamp>,
    sent: VecDeque<(u64, Stamp, Option<idle::Sent>)>,
}

struct Stamp {
    _pool: CommandPool<'static>,
    cmds: [VkCommandBuffer; 2],
    times: Timestamps,
}

struct Taken {
    stamp: Stamp,
    semaphore: VkSemaphore,
    value: u64,
}

impl Lane {
    fn is(&self, queue: &VkQueueHandle) -> bool {
        (self.family, self.index) == (queue.family(), queue.index())
    }
}

impl Clock {
    fn new(ctx: &'static VkContext) -> Option<Self> {
        let period = ctx.properties.limits.timestamp_period;
        let graphics = ctx.timestamp_bits(ctx.graphics_queue().family());
        let compute = ctx.timestamp_bits(ctx.compute_queue().family());
        let bits = if compute == 0 { graphics } else { graphics.min(compute) };
        if !ctx.host_query_reset || !period.is_finite() || period <= 0.0 || !(1..=64).contains(&bits) {
            tracing::info!("the performance HUD has no GPU time: no timestamps on this device");
            return None;
        }
        Some(Self { ctx, reset: ctx.dev.reset_query_pool?, bits, lanes: Mutex::default() })
    }

    fn lanes(&self) -> pengvin_probe::MutexGuard<'_, Vec<Lane>> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn times(&self, queue: &VkQueueHandle) -> bool {
        let (family, index) = (queue.family(), queue.index());
        self.ctx.is_graphics_queue(family, index)
            || self.ctx.extensions.calibrated_timestamps
                && self.ctx.timestamp_bits(family) != 0
                && [self.ctx.graphics_queue().family(), self.ctx.compute_queue().family()].contains(&family)
    }

    fn stamp(&self, queue: &VkQueueHandle) -> Result<Stamp, VkError> {
        let (pool, cmds) = self.ctx.commands::<2>(queue, 0)?;
        let mut times = Timestamps::new(self.ctx, 2)?;
        times.reset(self.reset);
        for (index, (cmd, stage)) in cmds
            .into_iter()
            .zip([VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT])
            .enumerate()
        {
            self.ctx.begin_commands(cmd, 0)?;
            unsafe { (self.ctx.dev.cmd_write_timestamp2)(cmd, stage, times.raw, index as u32) };
            VkError::check("vkEndCommandBuffer(card clock)", unsafe { (self.ctx.dev.end_command_buffer)(cmd) })?;
        }
        Ok(Stamp { _pool: pool, cmds, times })
    }

    fn take(&self, queue: &VkQueueHandle) -> Option<Taken> {
        let (stamp, semaphore, value) = {
            let mut lanes = self.lanes();
            let at = match lanes.iter().position(|lane| lane.is(queue)) {
                Some(at) => at,
                None => {
                    lanes.push(Lane {
                        family: queue.family(),
                        index: queue.index(),
                        semaphore: self.ctx.create_timeline_semaphore(0).ok()?,
                        value: 0,
                        made: 0,
                        idle: Vec::new(),
                        sent: VecDeque::new(),
                    });
                    lanes.len() - 1
                }
            };
            let lane = &mut lanes[at];
            let stamp = lane.idle.pop();
            if stamp.is_none() {
                if lane.made == MOST_IN_FLIGHT {
                    return None;
                }
                lane.made += 1;
            }
            lane.value += 1;
            (stamp, lane.semaphore, lane.value)
        };
        let stamp = match stamp {
            Some(stamp) => stamp,
            None => self
                .stamp(queue)
                .inspect_err(|error| tracing::warn!(%error, "the performance HUD misses a submission's GPU time"))
                .ok()?,
        };
        Some(Taken { stamp, semaphore, value })
    }

    fn full(&self, queue: &VkQueueHandle) -> bool {
        self.lanes().iter().any(|lane| lane.is(queue) && lane.sent.len() >= GATHERED)
    }

    fn collect(&self, mut each: impl FnMut([u64; 2], Option<idle::Sent>)) {
        let mut done = Vec::new();
        for (at, lane) in self.lanes().iter_mut().enumerate().filter(|(_, lane)| !lane.sent.is_empty()) {
            let reached = self.ctx.get_timeline_value(lane.semaphore).unwrap_or(0);
            while let Some((_, stamp, sent)) = lane.sent.pop_front_if(|(value, ..)| *value <= reached) {
                done.push((at, stamp, sent));
            }
        }
        if done.is_empty() {
            return;
        }
        for (_, stamp, sent) in &mut done {
            let mut ticks = [0u64; 2];
            let read = stamp.times.read(0, &mut ticks, 0) == VK_SUCCESS;
            stamp.times.reset(self.reset);
            if read {
                each(ticks, sent.take());
            }
        }
        let mut lanes = self.lanes();
        for (at, stamp, _) in done {
            lanes[at].idle.push(stamp);
        }
    }

    fn give(&self, queue: &VkQueueHandle, taken: Taken, sent: bool, note: Option<idle::Sent>) {
        let mut lanes = self.lanes();
        let Some(lane) = lanes.iter_mut().find(|lane| lane.is(queue)) else { return };
        if sent {
            lane.sent.push_back((taken.value, taken.stamp, note));
        } else {
            lane.idle.push(taken.stamp);
        }
    }
}

pub(super) fn timed(
    ctx: &VkContext,
    queue: &VkQueueHandle,
    batches: &[Submission<'_>],
    send: impl FnOnce(&[Submission<'_>]) -> VkResult,
) -> VkResult {
    let ends = batches
        .iter()
        .position(|batch| !batch.cmds.is_empty())
        .zip(batches.iter().rposition(|batch| !batch.cmds.is_empty()));
    let clock = CLOCK.get().and_then(Option::as_ref).filter(|clock| std::ptr::eq(clock.ctx, ctx) && clock.times(queue));
    let Some((first, last)) = ends else { return send(batches) };
    let Some(clock) = clock else {
        idle::missed();
        return send(batches);
    };
    if idle::on() && clock.full(queue) {
        gather();
    }
    let Some(taken) = clock.take(queue) else {
        idle::missed();
        return send(batches);
    };
    let [begin, end] = taken.stamp.cmds.map(VkCommandBufferSubmitInfo::command);
    let mut opening = SmallVec::<[_; 8]>::with_capacity(batches[first].cmds.len() + 2);
    opening.push(begin);
    opening.extend_from_slice(batches[first].cmds);
    let mut closing = SmallVec::<[_; 8]>::new();
    if first == last {
        opening.push(end);
    } else {
        closing.extend_from_slice(batches[last].cmds);
        closing.push(end);
    }
    let mut signals = SmallVec::<[_; 4]>::from_slice(batches[last].signals);
    signals.push(VkSemaphoreSubmitInfo::point(taken.semaphore, taken.value));
    let mut marked = SmallVec::<[_; 6]>::from_slice(batches);
    if first != last {
        marked[last].cmds = &closing;
    }
    marked[first].cmds = &opening;
    marked[last].signals = &signals;
    let note = idle::sending(queue, batches);
    let result = send(&marked);
    clock.give(queue, taken, result == VK_SUCCESS, note.map(idle::Sent::returned));
    result
}

#[derive(Default)]
pub(crate) struct Busy {
    seen: Option<(u64, i64)>,
    since: i64,
    spans: VecDeque<(i64, i64)>,
}

impl Busy {
    pub(crate) fn collect(&mut self) {
        let Some(clock) = CLOCK.get().and_then(Option::as_ref) else { return };
        let period = f64::from(clock.ctx.properties.limits.timestamp_period);
        clock.collect(|ticks, sent| {
            if let Some(sent) = sent {
                idle::ran(sent, ticks);
                return;
            }
            let [begin, end] = ticks.map(|tick| self.unwrap(tick, clock.bits));
            self.add(begin as f64 * period, end as f64 * period);
        });
    }

    fn unwrap(&mut self, tick: u64, bits: u32) -> i64 {
        let shift = 64 - bits;
        let (last, at) = self.seen.unwrap_or((tick, 0));
        let at = at + ((tick.wrapping_sub(last) << shift) as i64 >> shift);
        self.seen = Some((tick, at));
        at
    }

    fn add(&mut self, begin: f64, end: f64) {
        let (begin, end) = (begin as i64, end as i64);
        if end < begin {
            return;
        }
        if self.spans.back().is_none_or(|&(_, over)| begin > over + WINDOW_NS) {
            self.since = begin;
        }
        self.spans.push_back((begin, end));
        while self.spans.front().is_some_and(|&(_, over)| over + 2 * WINDOW_NS < end) {
            self.spans.pop_front();
        }
    }

    pub(crate) fn share(&self) -> Option<f32> {
        let until = self.spans.iter().map(|&(_, end)| end).max()? - SETTLING_NS;
        let from = until - WINDOW_NS;
        if self.since > from {
            return None;
        }
        let mut within: Vec<_> = self
            .spans
            .iter()
            .map(|&(begin, end)| (begin.max(from), end.min(until)))
            .filter(|(begin, end)| begin < end)
            .collect();
        within.sort_unstable();
        let (mut busy, mut reached) = (0, from);
        for (begin, end) in within {
            busy += (end - begin.max(reached)).max(0);
            reached = reached.max(end);
        }
        Some((busy as f64 / WINDOW_NS as f64) as f32)
    }
}

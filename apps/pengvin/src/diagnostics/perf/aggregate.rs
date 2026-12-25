use std::collections::VecDeque;

use pengvin_core::diagnostics::perf::bins::{Histogram, frames_from_sorted};
use pengvin_core::diagnostics::perf::shared::Record;
use pengvin_core::diagnostics::perf::{
    CHANGES_KEPT, Change, EPOCHS_KEPT, Epoch, Frames, Gameplay, Hitches, Incident, Latency, Losses,
    MINUTE_SECS, MINUTES_HEAD, MINUTES_KEPT, Memory, Minute, Performance, Phase, PhaseTotal,
    STALLS_KEPT, Settings, Stall, WINDOW_SECS, WINDOWS_KEPT, Window, round, round32,
};

use super::incidents::{Incidents, Signals};
use super::trend;

const SECOND: u64 = 1_000_000_000;
const LOOKAHEAD_NS: u64 = SECOND / 10;
const HISTORY: usize = 32768;
const HISTORY_NS: u64 = 60 * SECOND;
const SAMPLES: usize = 300;
const HITCH_TIMES: usize = 512;
const HITCH_NS: f64 = 8_000_000.0;
const SEVERE_NS: u64 = 50_000_000;
const SEVERE_TIMES: u64 = 3;
const STABLE_NS: u64 = 2 * SECOND;
const SETTLE_NS: u64 = 5 * SECOND;
const COMPARE_NS: u64 = 60 * SECOND;
const WINDOW_FRAMES: usize = 65536;
const MINUTE_FRAMES: usize = 131_072;
const REFERENCE_FRAMES: usize = 30;

#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub at_ns: u64,
    pub interval_ns: u64,
    pub latency_us: u32,
    pub held_us: u32,
    pub phase: Phase,
    pub generated: u8,
    pub confirmed: u8,
    pub compiles: u8,
    pub links: u8,
    pub settings: u8,
}

#[derive(Clone, Copy, Default)]
struct Sums {
    ns: u64,
    frames: u64,
    generated: u64,
    confirmed: u64,
    latency_us: u64,
    latency_frames: u64,
    latency_max_us: u32,
    held_us: u64,
    compiles: u32,
    links: u32,
}

impl Sums {
    fn add(&mut self, item: &Item) {
        self.ns += item.interval_ns;
        self.frames += 1;
        self.generated += u64::from(item.generated);
        self.confirmed += u64::from(item.confirmed);
        if item.latency_us != 0 {
            self.latency_us += u64::from(item.latency_us);
            self.latency_frames += 1;
            self.latency_max_us = self.latency_max_us.max(item.latency_us);
        }
        self.held_us += u64::from(item.held_us);
        self.compiles += u32::from(item.compiles);
        self.links += u32::from(item.links);
    }

    fn seconds(&self) -> f64 {
        self.ns as f64 * 1e-9
    }

    fn latency_ms(&self) -> Option<f64> {
        (self.latency_frames != 0)
            .then(|| self.latency_us as f64 / self.latency_frames as f64 * 1e-3)
    }

    fn held_ms(&self) -> f64 {
        if self.frames == 0 {
            0.0
        } else {
            self.held_us as f64 / self.frames as f64 * 1e-3
        }
    }

    fn rate(&self, count: u64) -> Option<f64> {
        (count != 0 && self.ns != 0).then(|| count as f64 / self.seconds())
    }
}

#[derive(Default)]
struct Bucket {
    sums: Sums,
    intervals: Vec<u64>,
    ats: Vec<u32>,
    hitches: Hitches,
    draws: Option<(u64, u64)>,
}

impl Bucket {
    fn push(&mut self, item: &Item, at_ms: u32, limit: usize) {
        self.sums.add(item);
        if self.intervals.len() < limit {
            self.intervals.push(item.interval_ns);
            self.ats.push(at_ms);
        }
    }

    fn take(&mut self) -> Self {
        let next = Self {
            intervals: Vec::with_capacity(self.intervals.len().min(8192)),
            ats: Vec::with_capacity(self.ats.len().min(8192)),
            ..Self::default()
        };
        std::mem::replace(self, next)
    }
}

struct EpochTotals {
    id: u16,
    at_ms: u32,
    settings: Option<Settings>,
    histogram: Histogram,
    hitches: Hitches,
}

struct Changing {
    index: Option<usize>,
    at_ns: u64,
    intervals: Vec<u64>,
    ns: u64,
}

#[derive(Default)]
struct MinuteMemory {
    last: Option<Memory>,
    stall: Option<f32>,
    io: Option<f32>,
    faults: Option<u32>,
}

pub struct Aggregate {
    origin_ns: u64,
    latest_ns: u64,
    last: Option<Record>,
    pending: VecDeque<Item>,
    accounted: Option<Phase>,
    gameplay_since_ns: Option<u64>,
    phase_changed_ns: Option<u64>,
    history: VecDeque<Item>,
    window_index: u64,
    window: Bucket,
    minute_index: u64,
    minute: Bucket,
    minute_memory: MinuteMemory,
    phases: [(u64, u64); 8],
    totals: Sums,
    histogram: Histogram,
    hitches: Hitches,
    reference_ns: Option<f64>,
    windows: VecDeque<Window>,
    minutes_head: Vec<Minute>,
    minutes_tail: VecDeque<Minute>,
    minutes_dropped: u32,
    generation: Option<u8>,
    published: Option<Settings>,
    first_settings: Option<Settings>,
    epochs: Vec<EpochTotals>,
    epochs_dropped: u32,
    next_epoch: u16,
    changes: Vec<Change>,
    changes_dropped: u32,
    changing: Option<Changing>,
    changed_ns: Option<u64>,
    samples: VecDeque<Memory>,
    hitch_times: VecDeque<u32>,
    incidents: Incidents,
    stalls: Vec<Stall>,
    losses: Losses,
    draws: Option<(u64, u64)>,
    confirmation: bool,
    first_frame_ms: Option<u32>,
    first_gameplay_ms: Option<u32>,
    last_flags: u8,
}

fn median(sorted: &[u64]) -> f64 {
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle] as f64
    } else {
        (sorted[middle - 1] as f64 + sorted[middle] as f64) / 2.0
    }
}

fn severe(interval_ns: u64, median_ns: f64) -> bool {
    interval_ns >= SEVERE_NS && interval_ns as f64 >= median_ns * SEVERE_TIMES as f64
}

fn saturate16(value: u32) -> u16 {
    value.min(u32::from(u16::MAX)) as u16
}

impl Aggregate {
    pub fn new(origin_ns: u64) -> Self {
        Self {
            origin_ns,
            latest_ns: origin_ns,
            last: None,
            pending: VecDeque::new(),
            accounted: None,
            gameplay_since_ns: None,
            phase_changed_ns: None,
            history: VecDeque::new(),
            window_index: 0,
            window: Bucket::default(),
            minute_index: 0,
            minute: Bucket::default(),
            minute_memory: MinuteMemory::default(),
            phases: [(0, 0); 8],
            totals: Sums::default(),
            histogram: Histogram::default(),
            hitches: Hitches::default(),
            reference_ns: None,
            windows: VecDeque::new(),
            minutes_head: Vec::new(),
            minutes_tail: VecDeque::new(),
            minutes_dropped: 0,
            generation: None,
            published: None,
            first_settings: None,
            epochs: Vec::new(),
            epochs_dropped: 0,
            next_epoch: 0,
            changes: Vec::new(),
            changes_dropped: 0,
            changing: None,
            changed_ns: None,
            samples: VecDeque::new(),
            hitch_times: VecDeque::new(),
            incidents: Incidents::default(),
            stalls: Vec::new(),
            losses: Losses::default(),
            draws: None,
            confirmation: false,
            first_frame_ms: None,
            first_gameplay_ms: None,
            last_flags: 0,
        }
    }

    fn ms(&self, at_ns: u64) -> u32 {
        (at_ns.saturating_sub(self.origin_ns) / 1_000_000).min(u64::from(u32::MAX)) as u32
    }

    fn secs(&self, at_ns: u64) -> u32 {
        self.ms(at_ns) / 1000
    }

    pub fn first_frame_ms(&self) -> Option<u32> {
        self.first_frame_ms
    }

    pub fn first_gameplay_ms(&self) -> Option<u32> {
        self.first_gameplay_ms
    }

    pub fn last_frame(&self) -> Option<(u64, u8)> {
        self.last.map(|record| (record.at_ns, self.last_flags))
    }

    pub fn publish(&mut self, settings: Settings) {
        self.published = Some(settings);
    }

    pub fn gauges(&mut self, draws: u64, frames: u64) {
        self.draws = Some((draws, frames));
    }

    pub fn lost(&mut self, frames: u64) {
        self.losses.frames += frames;
        self.losses.gaps += 1;
        self.last = None;
    }

    pub fn stalled(&mut self, stall: Stall) {
        if self.stalls.len() < STALLS_KEPT {
            self.stalls.push(stall);
        } else if let Some(shortest) = self.stalls.iter_mut().min_by_key(|kept| kept.ms)
            && shortest.ms < stall.ms
        {
            *shortest = stall;
        }
    }

    pub fn frame(&mut self, record: Record) {
        let interval_ns = self
            .last
            .map_or(0, |last| record.at_ns.saturating_sub(last.at_ns));
        self.last = Some(record);
        self.last_flags = record.flags;
        self.latest_ns = self.latest_ns.max(record.at_ns);
        let phase = record.phase();
        if phase != Phase::Gameplay {
            for item in self.pending.iter_mut().rev() {
                if record.at_ns.saturating_sub(item.at_ns) > LOOKAHEAD_NS {
                    break;
                }
                if item.phase == Phase::Gameplay {
                    item.phase = phase;
                }
            }
        }
        self.pending.push_back(Item {
            at_ns: record.at_ns,
            interval_ns,
            latency_us: record.latency_us,
            held_us: record.held_us,
            phase,
            generated: record.generated,
            confirmed: record.confirmed,
            compiles: record.compiles,
            links: record.links,
            settings: record.settings,
        });
        self.release(record.at_ns);
    }

    fn release(&mut self, now_ns: u64) {
        while self
            .pending
            .front()
            .is_some_and(|item| now_ns.saturating_sub(item.at_ns) >= LOOKAHEAD_NS)
        {
            if let Some(item) = self.pending.pop_front() {
                self.account(item);
            }
        }
    }

    pub fn tick(&mut self, now_ns: u64) {
        self.latest_ns = self.latest_ns.max(now_ns);
        self.release(now_ns);
        let settled = now_ns.saturating_sub(LOOKAHEAD_NS);
        self.advance(settled);
        self.incidents.tick(settled);
    }

    fn signals(&self) -> Signals {
        let evicting = match (self.samples.back(), self.samples.iter().rev().nth(5)) {
            (Some(now), Some(before)) => now
                .evicted_mib
                .zip(before.evicted_mib)
                .is_some_and(|(now, before)| now > before),
            _ => false,
        };
        Signals {
            origin_ns: self.origin_ns,
            epoch: self.epochs.last().map_or(0, |epoch| epoch.id),
            phase: self.accounted.unwrap_or_default(),
            memory: self.samples.back().copied(),
            evicting,
            settings_changed_ns: self.changed_ns,
            phase_changed_ns: self.phase_changed_ns,
        }
    }

    fn advance(&mut self, at_ns: u64) {
        let elapsed = at_ns.saturating_sub(self.origin_ns);
        let window = elapsed / (u64::from(WINDOW_SECS) * SECOND);
        while self.window_index < window {
            self.close_window();
            self.window_index += 1;
            if self
                .window_index
                .is_multiple_of(u64::from(MINUTE_SECS / WINDOW_SECS))
            {
                self.close_minute();
                self.minute_index += 1;
            }
        }
    }

    fn account(&mut self, mut item: Item) {
        self.advance(item.at_ns);
        let at_ms = self.ms(item.at_ns);
        if self.first_frame_ms.is_none() {
            self.first_frame_ms = Some(at_ms);
        }
        if item.confirmed != 0 {
            self.confirmation = true;
        }
        self.settings(&item);
        let phase = item.phase;
        if self.accounted != Some(phase) {
            self.phase_changed_ns = Some(item.at_ns);
            self.gameplay_since_ns = (phase == Phase::Gameplay).then_some(item.at_ns);
            if phase == Phase::Gameplay && self.first_gameplay_ms.is_none() {
                self.first_gameplay_ms = Some(at_ms);
            }
        }
        if phase == Phase::Gameplay
            && let Some(before) = self.accounted
            && before != Phase::Gameplay
        {
            item.phase = before;
        }
        self.accounted = Some(phase);
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        while self
            .history
            .front()
            .is_some_and(|old| item.at_ns.saturating_sub(old.at_ns) > HISTORY_NS)
        {
            self.history.pop_front();
        }
        self.history.push_back(item);
        let signals = self.signals();
        if item.interval_ns != 0 {
            let slot = &mut self.phases[item.phase as usize];
            slot.0 += item.interval_ns;
            slot.1 += 1;
            if item.phase == Phase::Gameplay {
                self.gameplay(&item, at_ms, &signals);
            }
        }
        self.incidents.frame(&item, &signals);
    }

    fn gameplay(&mut self, item: &Item, at_ms: u32, signals: &Signals) {
        self.window.push(item, at_ms, WINDOW_FRAMES);
        self.minute.push(item, at_ms, MINUTE_FRAMES);
        self.totals.add(item);
        self.histogram.record(item.interval_ns);
        if let Some(epoch) = self.epochs.last_mut() {
            epoch.histogram.record(item.interval_ns);
        }
        if let Some(changing) = &mut self.changing
            && item.at_ns >= changing.at_ns + SETTLE_NS
        {
            changing.intervals.push(item.interval_ns);
            changing.ns += item.interval_ns;
            if changing.ns >= COMPARE_NS {
                self.compared();
            }
        }
        if item.interval_ns < SEVERE_NS
            || self
                .gameplay_since_ns
                .is_none_or(|since| item.at_ns.saturating_sub(since) < STABLE_NS + item.interval_ns)
        {
            return;
        }
        let reference = self.reference_ns.or_else(|| {
            (self.window.intervals.len() >= REFERENCE_FRAMES).then(|| {
                let mut sorted = self.window.intervals.clone();
                sorted.sort_unstable();
                median(&sorted)
            })
        });
        if reference.is_some_and(|median_ns| severe(item.interval_ns, median_ns)) {
            self.incidents
                .hitch(item, &self.history, &self.samples, signals);
        }
    }

    fn settings(&mut self, item: &Item) {
        if self.generation == Some(item.settings) {
            return;
        }
        let first = self.generation.is_none();
        self.generation = Some(item.settings);
        let settings = if item.settings == 0 {
            None
        } else {
            self.published
        };
        if self.first_settings.is_none() {
            self.first_settings = settings;
        }
        if first {
            self.epoch(item.at_ns, settings);
            return;
        }
        let before = self.epochs.last().and_then(|epoch| epoch.settings);
        let Some(after) = settings else {
            return;
        };
        let Some(before) = before else {
            if let Some(epoch) = self.epochs.last_mut() {
                epoch.settings = Some(after);
            }
            return;
        };
        if before == after {
            return;
        }
        self.change(item.at_ns, before, after);
        self.epoch(item.at_ns, Some(after));
        self.incidents.epoch_changed();
    }

    fn epoch(&mut self, at_ns: u64, settings: Option<Settings>) {
        if self.epochs.len() == EPOCHS_KEPT {
            let least = (1..self.epochs.len())
                .min_by_key(|&index| self.epochs[index].histogram.total_ns())
                .unwrap_or(1);
            self.epochs.remove(least);
            self.epochs_dropped += 1;
        }
        self.epochs.push(EpochTotals {
            id: self.next_epoch,
            at_ms: self.ms(at_ns),
            settings,
            histogram: Histogram::default(),
            hitches: Hitches::default(),
        });
        self.next_epoch = self.next_epoch.saturating_add(1);
    }

    fn recent(&self, from_ns: u64) -> Option<Frames> {
        let mut sorted: Vec<u64> = self
            .history
            .iter()
            .filter(|item| {
                item.at_ns >= from_ns && item.phase == Phase::Gameplay && item.interval_ns != 0
            })
            .map(|item| item.interval_ns)
            .collect();
        sorted.sort_unstable();
        frames_from_sorted(&sorted)
    }

    fn change(&mut self, at_ns: u64, before: Settings, after: Settings) {
        let merges = self
            .changed_ns
            .is_some_and(|last| at_ns.saturating_sub(last) < SETTLE_NS);
        self.changed_ns = Some(at_ns);
        if merges && let Some(changing) = &mut self.changing {
            changing.at_ns = at_ns;
            changing.intervals.clear();
            changing.ns = 0;
            if let Some(change) = changing.index.and_then(|index| self.changes.get_mut(index)) {
                change.after = after;
                change.steps = change.steps.saturating_add(1);
            }
            return;
        }
        self.compared();
        let index = if self.changes.len() < CHANGES_KEPT {
            self.changes.push(Change {
                at_ms: self.ms(at_ns),
                phase: self.accounted.unwrap_or_default(),
                steps: 1,
                before,
                after,
                was: self.recent(at_ns.saturating_sub(COMPARE_NS)),
                now: None,
                memory_was: self.samples.back().copied(),
                memory_now: None,
            });
            Some(self.changes.len() - 1)
        } else {
            self.changes_dropped += 1;
            None
        };
        self.changing = Some(Changing {
            index,
            at_ns,
            intervals: Vec::new(),
            ns: 0,
        });
    }

    fn compared(&mut self) {
        let Some(mut changing) = self.changing.take() else {
            return;
        };
        let Some(change) = changing.index.and_then(|index| self.changes.get_mut(index)) else {
            return;
        };
        changing.intervals.sort_unstable();
        change.now = frames_from_sorted(&changing.intervals);
        change.memory_now = self.samples.back().copied();
    }

    fn close_window(&mut self) {
        let draws = self.draws;
        let mut bucket = self.window.take();
        self.window.draws = draws;
        if bucket.intervals.is_empty() {
            return;
        }
        let mut sorted = bucket.intervals.clone();
        sorted.sort_unstable();
        let Some(frames) = frames_from_sorted(&sorted) else {
            return;
        };
        let median_ns = median(&sorted);
        let threshold = (median_ns * 2.0).max(median_ns + HITCH_NS);
        let mut hitches = Hitches::default();
        for (&interval, &at_ms) in bucket.intervals.iter().zip(&bucket.ats) {
            if interval as f64 <= threshold {
                continue;
            }
            hitches.count += 1;
            hitches.total_ms += interval / 1_000_000;
            hitches.worst_ms = hitches.worst_ms.max(round(interval as f64 * 1e-6, 3));
            hitches.severe += u32::from(severe(interval, median_ns));
            hitches.over_100_ms += u32::from(interval >= 100_000_000);
            hitches.over_250_ms += u32::from(interval >= 250_000_000);
            hitches.over_1_s += u32::from(interval >= SECOND);
            if self.hitch_times.len() == HITCH_TIMES {
                self.hitch_times.pop_front();
            }
            self.hitch_times.push_back(at_ms);
        }
        self.reference_ns = Some(median_ns);
        self.hitches.add(&hitches);
        self.minute.hitches.add(&hitches);
        if let Some(epoch) = self.epochs.last_mut() {
            epoch.hitches.add(&hitches);
        }
        let sums = bucket.sums;
        let per_frame = match (bucket.draws.take(), draws) {
            (Some((draws_before, frames_before)), Some((draws_now, frames_now)))
                if frames_now > frames_before =>
            {
                Some(
                    (draws_now.saturating_sub(draws_before) / (frames_now - frames_before))
                        .min(u64::from(u32::MAX)) as u32,
                )
            }
            _ => None,
        };
        let window = Window {
            at: (self.window_index * u64::from(WINDOW_SECS)).min(u64::from(u32::MAX)) as u32,
            gameplay_ms: (sums.ns / 1_000_000) as u32,
            frames: sums.frames as u32,
            fps: frames.fps as f32,
            low_1: frames.low_1.map(|fps| fps as f32),
            p50_ms: frames.p50_ms as f32,
            p95_ms: frames.p95_ms.map(|ms| ms as f32),
            p99_ms: frames.p99_ms.map(|ms| ms as f32),
            max_ms: frames.max_ms as f32,
            generated: sums.generated as u32,
            displayed: sums.confirmed as u32,
            latency_ms: sums.latency_ms().map(|ms| round32(ms, 2)),
            held_ms: round32(sums.held_ms(), 2),
            draws: per_frame,
            hitches: saturate16(hitches.count),
            severe: saturate16(hitches.severe),
            hitch_ms: hitches.total_ms as u32,
            compiles: saturate16(sums.compiles),
            links: saturate16(sums.links),
        };
        if self.windows.len() == WINDOWS_KEPT {
            self.windows.pop_front();
        }
        self.windows.push_back(window);
        let signals = self.signals();
        self.incidents.window(&window, &self.samples, &signals);
    }

    fn close_minute(&mut self) {
        let draws = self.draws;
        let mut bucket = self.minute.take();
        self.minute.draws = draws;
        let memory = std::mem::take(&mut self.minute_memory);
        bucket.intervals.sort_unstable();
        let sums = bucket.sums;
        let per_frame = match (bucket.draws.take(), draws) {
            (Some((draws_before, frames_before)), Some((draws_now, frames_now)))
                if frames_now > frames_before =>
            {
                Some(
                    (draws_now.saturating_sub(draws_before) / (frames_now - frames_before))
                        .min(u64::from(u32::MAX)) as u32,
                )
            }
            _ => None,
        };
        let minute = Minute {
            at: (self.minute_index * u64::from(MINUTE_SECS)).min(u64::from(u32::MAX)) as u32,
            epoch: self.epochs.last().map_or(0, |epoch| epoch.id),
            gameplay_ms: (sums.ns / 1_000_000) as u32,
            frames: frames_from_sorted(&bucket.intervals),
            generated_fps: sums.rate(sums.generated).map(|fps| round32(fps, 2)),
            displayed_fps: sums
                .rate(sums.confirmed)
                .filter(|_| self.confirmation)
                .map(|fps| round32(fps, 2)),
            latency_ms: sums.latency_ms().map(|ms| round32(ms, 2)),
            held_ms: round32(sums.held_ms(), 2),
            draws: per_frame,
            hitches: saturate16(bucket.hitches.count),
            severe: saturate16(bucket.hitches.severe),
            hitch_ms: bucket.hitches.total_ms as u32,
            compiles: saturate16(sums.compiles),
            links: saturate16(sums.links),
            memory: memory.last.map(|last| Memory {
                stall_percent: memory.stall,
                io_stall_percent: memory.io,
                major_faults: memory.faults,
                ..last
            }),
        };
        if minute.frames.is_none() && minute.memory.is_none() {
            return;
        }
        if self.minutes_head.len() < MINUTES_HEAD {
            self.minutes_head.push(minute);
            return;
        }
        if self.minutes_tail.len() == MINUTES_KEPT - MINUTES_HEAD {
            self.minutes_tail.pop_front();
            self.minutes_dropped += 1;
        }
        self.minutes_tail.push_back(minute);
    }

    pub fn sample(&mut self, memory: Memory) {
        let fold = |kept: Option<f32>, new: Option<f32>| match (kept, new) {
            (Some(kept), Some(new)) => Some(kept.max(new)),
            (kept, new) => kept.or(new),
        };
        let minute = &mut self.minute_memory;
        minute.stall = fold(minute.stall, memory.stall_percent);
        minute.io = fold(minute.io, memory.io_stall_percent);
        minute.faults = match (minute.faults, memory.major_faults) {
            (Some(kept), Some(new)) => Some(kept.saturating_add(new)),
            (kept, new) => kept.or(new),
        };
        minute.last = Some(memory);
        if self.samples.len() == SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(memory);
        let signals = self.signals();
        self.incidents.sample(&memory, &self.samples, &signals);
    }

    pub fn missed_sample(&mut self) {
        self.losses.samples += 1;
    }

    pub fn mark(&mut self, at_ns: u64) {
        let signals = self.signals();
        self.incidents
            .mark(at_ns, &self.history, &self.samples, &signals);
    }

    pub fn marks(&self) -> u32 {
        self.incidents.marks()
    }

    pub fn marked(&self) -> Option<Incident> {
        self.incidents.marked()
    }

    pub fn finish(&mut self, now_ns: u64, abnormal: bool) {
        self.latest_ns = self.latest_ns.max(now_ns);
        while let Some(item) = self.pending.pop_front() {
            self.account(item);
        }
        let signals = self.signals();
        if abnormal {
            self.incidents.end(
                self.last.map_or(now_ns, |record| record.at_ns),
                &self.history,
                &self.samples,
                &signals,
            );
        }
        self.incidents.finish();
        self.compared();
        self.close_window();
        self.close_minute();
    }

    pub fn summary(&self) -> Performance {
        let minutes: Vec<Minute> = self
            .minutes_head
            .iter()
            .chain(&self.minutes_tail)
            .copied()
            .collect();
        let (incidents, incidents_dropped) = self.incidents.snapshot();
        let totals = &self.totals;
        Performance {
            secs: self.secs(self.latest_ns),
            lows: Default::default(),
            gameplay: Gameplay {
                secs: (totals.ns / SECOND) as u32,
                frames: self.histogram.frames().unwrap_or_default(),
                generated_fps: totals.rate(totals.generated).map(|fps| round(fps, 2)),
                displayed_fps: totals
                    .rate(totals.confirmed)
                    .filter(|_| self.confirmation)
                    .map(|fps| round(fps, 2)),
                latency: totals.latency_ms().map(|mean_ms| Latency {
                    frames: totals.latency_frames,
                    mean_ms: round(mean_ms, 3),
                    max_ms: round(f64::from(totals.latency_max_us) * 1e-3, 3),
                }),
                held_ms: round(totals.held_ms(), 3),
                draws: trend::mean_draws(&minutes),
                hitches: self.hitches,
                compiles: totals.compiles,
                links: totals.links,
                settings_changed: self.epochs.len() > 1
                    || self.epochs_dropped != 0
                    || !self.changes.is_empty(),
                distribution: self.histogram.bins(),
            },
            phases: Phase::ALL
                .into_iter()
                .filter_map(|phase| {
                    let (ns, frames) = self.phases[phase as usize];
                    (frames != 0).then_some(PhaseTotal {
                        phase,
                        ms: ns / 1_000_000,
                        frames,
                    })
                })
                .collect(),
            settings: self.first_settings,
            changes: self.changes.clone(),
            changes_dropped: self.changes_dropped,
            epochs: self
                .epochs
                .iter()
                .map(|epoch| Epoch {
                    id: epoch.id,
                    at_ms: epoch.at_ms,
                    settings: epoch.settings,
                    gameplay_ms: epoch.histogram.total_ns() / 1_000_000,
                    frames: epoch.histogram.frames(),
                    hitches: epoch.hitches,
                })
                .collect(),
            epochs_dropped: self.epochs_dropped,
            windows: self.windows.iter().copied().collect(),
            trend: trend::trend(
                &minutes,
                self.epochs
                    .iter()
                    .map(|epoch| (epoch.id, epoch.histogram.total_ns())),
            ),
            periodic: trend::periodic(&self.hitch_times),
            minutes,
            minutes_dropped: self.minutes_dropped,
            incidents,
            incidents_dropped,
            stalls: self.stalls.clone(),
            losses: self.losses,
        }
    }
}

//! Frame statistics over the measured flight, as the contract defines them.

use pengvin_core::bench_stats::{self, FrameSample, Summary};
use serde::Serialize;

use super::{
    EventKind, Evidence, GpuTimingStatus, MonotonicNs, PresentId, PresentOutcome, PresentTiming,
    PresentWork, Segment, ShownStatistics, Statistics,
};

/// The longest intervals a report names beside the summary.
const WORST_FRAMES: usize = 10;

pub(crate) use bench_stats::SegmentWindow as Window;

fn boundaries(evidence: &Evidence) -> impl Iterator<Item = bench_stats::SegmentBoundary> {
    evidence.events.iter().filter_map(|event| {
        let (segment, started) = match event.kind {
            EventKind::SegmentStarted { segment } => (segment, true),
            EventKind::SegmentEnded { segment } => (segment, false),
            _ => return None,
        };
        Some(bench_stats::SegmentBoundary { segment, started, at_ns: event.at_ns.0 })
    })
}

pub(crate) fn measured_window(evidence: &Evidence) -> Option<Window> {
    segment_window(evidence, Segment::Measured)
}

fn segment_window(evidence: &Evidence, wanted: Segment) -> Option<Window> {
    bench_stats::segment_window(boundaries(evidence), wanted)
}

/// Intervals between adjacent accepted presents with adjacent IDs, both timestamps in `window`.
pub(crate) fn intervals(evidence: &Evidence, window: Window) -> Vec<u64> {
    frames(evidence, window)
        .map(|(frame, _)| frame.interval_ns)
        .collect()
}

fn frames(
    evidence: &Evidence,
    window: Window,
) -> impl Iterator<Item = (Frame, FrameSample)> {
    let presents = evidence.events.iter().filter_map(|event| {
        let EventKind::Present {
            present_id,
            outcome,
            work,
            timing,
        } = event.kind
        else {
            return None;
        };
        Some((
            bench_stats::Present {
                id: present_id.0,
                at_ns: event.at_ns.0,
                accepted: outcome == PresentOutcome::Accepted,
            },
            (work, timing),
        ))
    });
    bench_stats::frame_intervals(presents, window).map(|(interval, (work, timing))| {
        let frame = Frame {
            present_id: PresentId(interval.present_id),
            at_ns: MonotonicNs(interval.at_ns),
            interval_ns: interval.frame_ns,
            work,
        };
        (frame, interval.sample(timing, work))
    })
}

pub(crate) fn measured(evidence: &Evidence) -> Option<Statistics> {
    let window = measured_window(evidence)?;
    segment_summary(evidence, window).statistics
}

/// One segment's frame times, for reports and diagnosis beyond the published summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct SegmentSummary {
    pub segment: Segment,
    pub statistics: Option<Statistics>,
    pub stutter_count: Option<u64>,
    pub present_attempts: u64,
    pub work_samples: u64,
    pub observed_work: Option<PresentWork>,
    pub worst_frames: Vec<Frame>,
    pub timing: Timing,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct Timing {
    sim_to_present_ns: Durations,
    cpu_busy_ns: Durations,
    gpu_busy_ns: Durations,
    gpu_span_ns: Durations,
    gfx_busy_ns: Durations,
    composition_gpu_span_ns: Durations,
    gpu_incomplete_windows: u64,
    gpu_missing_queries: u64,
    gpu_no_common_domain: u64,
    title_queries_lost: u64,
    composition_queries_lost: u64,
}

impl Timing {
    fn record(&mut self, timing: PresentTiming) {
        self.sim_to_present_ns.record(timing.sim_to_present_ns);
        self.cpu_busy_ns.record(timing.cpu_busy_ns);
        self.gpu_busy_ns.record(timing.gpu_busy_ns);
        self.gpu_span_ns.record(timing.gpu_span_ns);
        self.gfx_busy_ns.record(timing.gfx_busy_ns);
        self.composition_gpu_span_ns.record(timing.composition_gpu_span_ns);
        self.title_queries_lost = self.title_queries_lost.saturating_add(timing.title_queries_lost);
        match timing.gpu_status {
            GpuTimingStatus::Measured => {}
            GpuTimingStatus::IncompleteWindow => self.gpu_incomplete_windows += 1,
            GpuTimingStatus::MissingQuery => self.gpu_missing_queries += 1,
            GpuTimingStatus::NoCommonDomain => self.gpu_no_common_domain += 1,
        }
        self.composition_queries_lost += u64::from(timing.composition_query_lost);
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Durations {
    count: u64,
    min: u64,
    sum: u128,
    max: u64,
}

impl Durations {
    fn record(&mut self, value: Option<u64>) {
        if let Some(value) = value {
            self.min = if self.count == 0 { value } else { self.min.min(value) };
            self.max = self.max.max(value);
            self.count += 1;
            self.sum += u128::from(value);
        }
    }
}

impl Serialize for Durations {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Shown {
            count: u64,
            min: u64,
            avg: f64,
            max: u64,
        }
        (self.count > 0)
            .then(|| Shown {
                count: self.count,
                min: self.min,
                avg: self.sum as f64 / self.count as f64,
                max: self.max,
            })
            .serialize(serializer)
    }
}

pub(super) fn nearest_rank(sorted: &[u64], percent: usize) -> u64 {
    sorted[(sorted.len() * percent).div_ceil(100).saturating_sub(1)]
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct Frame {
    pub present_id: PresentId,
    pub at_ns: MonotonicNs,
    pub interval_ns: u64,
    pub work: Option<PresentWork>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Diagnosis {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rush_hour: Option<pengvin_core::measurement::rush_hour::Breakdown>,
    pub segments: Vec<SegmentSummary>,
    pub reported_lost_events: Option<u64>,
}

pub(crate) fn diagnose(evidence: &Evidence) -> Diagnosis {
    Diagnosis {
        rush_hour: rush_hour(evidence),
        segments: per_segment(evidence),
        reported_lost_events: evidence
            .events
            .iter()
            .rev()
            .find_map(|event| match event.kind {
                EventKind::Flush { lost_events, .. } => Some(lost_events),
                _ => None,
            }),
    }
}

fn rush_hour(evidence: &Evidence) -> Option<pengvin_core::measurement::rush_hour::Breakdown> {
    if evidence.route_hash.as_ref()?.0
        != pengvin_runtime::script_hook::builtin_benchmark_route_hash()
    {
        return None;
    }
    let window = measured_window(evidence)?;
    let samples = frames(evidence, window).map(|(_, sample)| sample).collect::<Vec<_>>();
    Some(pengvin_core::measurement::rush_hour::breakdown(&samples, window, peaks(evidence, window).vram))
}

fn per_segment(evidence: &Evidence) -> Vec<SegmentSummary> {
    Segment::ALL.into_iter()
        .filter_map(|segment| segment_window(evidence, segment))
        .map(|window| segment_summary(evidence, window))
        .collect()
}

fn segment_summary(evidence: &Evidence, window: Window) -> SegmentSummary {
    let segment = window.segment;
    let (mut frames, samples): (Vec<_>, Vec<_>) = frames(evidence, window).unzip();
    frames.sort_unstable_by_key(|frame| {
        (frame.interval_ns, std::cmp::Reverse(frame.present_id.0))
    });
    let peaks = peaks(evidence, window);
    let stats = bench_stats::segment_stats(&samples, segment);
    let stutter_count = stats.as_ref().map(|stats| stats.hitches.len() as u64);
    let statistics = stats.map(|stats| statistics(stats.summary, peaks));
    let mut present_attempts = 0;
    let mut work_samples = 0;
    let mut observed_work = PresentWork {
        draws: 0,
        urgent_compiles: 0,
        urgent_links: 0,
        hold_ns: 0,
    };
    let mut timing = Timing::default();
    for event in &evidence.events {
        if let EventKind::Present {
            outcome,
            work,
            timing: sample,
            ..
        } = event.kind
            && window.contains(event.at_ns.0)
        {
            present_attempts += 1;
            if outcome == PresentOutcome::Accepted {
                timing.record(sample);
            }
            if let Some(work) = work {
                work_samples += 1;
                observed_work.draws = observed_work.draws.saturating_add(work.draws);
                observed_work.urgent_compiles = observed_work
                    .urgent_compiles
                    .saturating_add(work.urgent_compiles);
                observed_work.urgent_links =
                    observed_work.urgent_links.saturating_add(work.urgent_links);
                observed_work.hold_ns = observed_work.hold_ns.saturating_add(work.hold_ns);
            }
        }
    }
    SegmentSummary {
        segment,
        statistics,
        stutter_count,
        present_attempts,
        work_samples,
        observed_work: (work_samples > 0).then_some(observed_work),
        worst_frames: frames
            .into_iter()
            .rev()
            .take(WORST_FRAMES)
            .collect(),
        timing,
    }
}

#[derive(Default)]
struct Peaks {
    ram: Option<u64>,
    vram: Option<u64>,
    vram_estimated: bool,
}

fn peaks(evidence: &Evidence, window: Window) -> Peaks {
    let mut peaks = Peaks::default();
    for event in &evidence.events {
        if let EventKind::Resources {
            ram_bytes,
            vram_bytes,
            vram_estimated,
            ..
        } = event.kind
            && window.contains(event.at_ns.0)
        {
            peaks.ram = peaks.ram.max(ram_bytes);
            peaks.vram = peaks.vram.max(vram_bytes);
            peaks.vram_estimated |= vram_estimated;
        }
    }
    peaks
}

fn statistics(summary: Summary, peaks: Peaks) -> Statistics {
    Statistics {
        interval_count: summary.interval_count,
        mean_fps: summary.mean_fps,
        low_1_percent_fps: summary.low_1_percent_fps,
        low_0_1_percent_fps: summary.low_0_1_percent_fps,
        median_frame_ms: summary.median_frame_ms,
        p99_frame_ms: summary.p99_frame_ms,
        p999_frame_ms: summary.p999_frame_ms,
        max_frame_ms: summary.max_frame_ms,
        sampled_peak_ram_bytes: peaks.ram,
        sampled_peak_vram_bytes: peaks.vram,
        sampled_peak_vram_estimated: peaks.vram_estimated,
    }
}

/// Summarizes presented/paced frame timestamps (real + generated) captured during `--allow-fg`.
pub(crate) fn summarize_shown(evidence: &Evidence) -> Option<ShownStatistics> {
    let mut timestamps: Vec<u64> = Vec::new();
    let mut generated_frames: Option<u64> = Some(0);
    for event in &evidence.events {
        if let EventKind::ShownRun {
            timestamps_ns,
            generated_count,
        } = &event.kind
        {
            timestamps.extend_from_slice(timestamps_ns);
            generated_frames = match (generated_frames, generated_count) {
                (Some(total), Some(count)) => Some(total.saturating_add(*count)),
                _ => None,
            };
        }
    }
    if timestamps.len() < 2 {
        return None;
    }
    timestamps.sort_unstable();
    let intervals: Vec<u64> = timestamps
        .windows(2)
        .filter_map(|w| w[1].checked_sub(w[0]).filter(|&dt| dt > 0))
        .collect();
    if intervals.is_empty() {
        return None;
    }
    let (pacing_jitter_ms, pacing_p95_delta_ms) = if intervals.len() >= 2 {
        let mut deltas: Vec<u64> = intervals
            .windows(2)
            .map(|w| w[1].abs_diff(w[0]))
            .collect();
        let sum: u128 = deltas.iter().map(|&d| u128::from(d)).sum();
        let mean_ms = (sum as f64 / deltas.len() as f64) / 1_000_000.0;
        deltas.sort_unstable();
        (mean_ms, nearest_rank(&deltas, 95) as f64 / 1_000_000.0)
    } else {
        (0.0, 0.0)
    };
    let summary = bench_stats::summarize_intervals(intervals)?;
    Some(ShownStatistics {
        interval_count: summary.interval_count,
        mean_fps: summary.mean_fps,
        low_1_percent_fps: summary.low_1_percent_fps,
        low_0_1_percent_fps: summary.low_0_1_percent_fps,
        median_frame_ms: summary.median_frame_ms,
        p99_frame_ms: summary.p99_frame_ms,
        p999_frame_ms: summary.p999_frame_ms,
        max_frame_ms: summary.max_frame_ms,
        generated_frames,
        pacing_jitter_ms,
        pacing_p95_delta_ms,
    })
}

//! Statistics shared by the benchmark export and its in-game report.

const HITCH_NS: f64 = 8_000_000.0;

/// Averages the slowest frame times before converting to FPS over the measured segment or F3's last six seconds. MangoHud `fps_metrics` at `cfbaff3bb7cf2370f40cb7a6fdd6243fa92328c1` converts a single frame time at index `floor(p * N - 1)` from up to 10,000 live samples sorted slowest first.
pub const LOWS_DEFINITION: &str = "worst_frame_time_mean_v1";

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ShaderObjectCache {
    pub key: String,
    pub listed: usize,
}

pub use crate::measurement::benchmark::Segment;
use crate::measurement::{PresentTiming, PresentWork};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentBoundary {
    pub segment: Segment,
    pub at_ns: u64,
    pub started: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentWindow {
    pub segment: Segment,
    pub start_ns: u64,
    pub end_ns: u64,
}

impl SegmentWindow {
    pub fn duration_ns(self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }

    pub fn contains(self, at_ns: u64) -> bool {
        (self.start_ns..self.end_ns).contains(&at_ns)
    }
}

/// A segment exists when it has exactly one start and one later end.
pub fn segment_window(
    boundaries: impl IntoIterator<Item = SegmentBoundary>,
    segment: Segment,
) -> Option<SegmentWindow> {
    let mut matching = boundaries
        .into_iter()
        .filter(|boundary| boundary.segment == segment);
    let start = matching.next()?;
    let end = matching.next()?;
    (start.started && !end.started && start.at_ns < end.at_ns && matching.next().is_none())
        .then_some(SegmentWindow {
            segment,
            start_ns: start.at_ns,
            end_ns: end.at_ns,
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Present {
    pub id: u64,
    pub at_ns: u64,
    pub accepted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInterval {
    pub segment: Segment,
    pub present_id: u64,
    pub at_ns: u64,
    pub frame_ns: u64,
}

impl FrameInterval {
    pub fn sample(self, timing: PresentTiming, work: Option<PresentWork>) -> FrameSample {
        FrameSample {
            at_ns: self.at_ns,
            frame_ns: self.frame_ns,
            sim_to_present_ns: timing.sim_to_present_ns,
            cpu_busy_ns: timing.cpu_busy_ns,
            gpu_busy_ns: timing.gpu_busy_ns,
            segment: self.segment,
            compiles: work.map(|work| work.urgent_compiles),
            links: work.map(|work| work.urgent_links),
            hold_ns: work.map(|work| work.hold_ns),
        }
    }
}

/// Both accepted presents must be inside the window, with adjacent IDs and increasing timestamps.
pub fn frame_intervals<T>(
    presents: impl IntoIterator<Item = (Present, T)>,
    window: SegmentWindow,
) -> impl Iterator<Item = (FrameInterval, T)> {
    let mut previous: Option<Present> = None;
    presents.into_iter().filter_map(move |(present, payload)| {
        let accepted = present.accepted && window.contains(present.at_ns);
        let last = std::mem::replace(&mut previous, accepted.then_some(present))?;
        (accepted && last.id.checked_add(1) == Some(present.id) && last.at_ns < present.at_ns).then(
            || {
                (
                    FrameInterval {
                        segment: window.segment,
                        present_id: present.id,
                        at_ns: present.at_ns,
                        frame_ns: present.at_ns - last.at_ns,
                    },
                    payload,
                )
            },
        )
    })
}

/// An interval ending at `at_ns`, between two consecutive accepted presents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSample {
    pub at_ns: u64,
    pub frame_ns: u64,
    pub sim_to_present_ns: Option<u64>,
    pub cpu_busy_ns: Option<u64>,
    pub gpu_busy_ns: Option<u64>,
    pub segment: Segment,
    pub compiles: Option<u64>,
    pub links: Option<u64>,
    pub hold_ns: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Summary {
    pub interval_count: u64,
    pub mean_fps: f64,
    pub low_1_percent_fps: Option<f64>,
    pub low_0_1_percent_fps: Option<f64>,
    /// The fastest 1%: `1000 / mean` of the shortest `ceil(N / 100)` intervals (see [`fastest_fps`]).
    pub fastest_1_percent_fps: f64,
    pub median_frame_ms: f64,
    pub p99_frame_ms: Option<f64>,
    pub p999_frame_ms: Option<f64>,
    /// The raw shortest interval, kept for diagnosis rather than reported as a frame rate.
    pub min_frame_ms: f64,
    pub max_frame_ms: f64,
}

impl Summary {
    pub fn min_fps(&self) -> f64 {
        1000.0 / self.max_frame_ms
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hitch {
    pub at_ns: u64,
    pub frame_ns: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SegmentStats {
    pub segment: Segment,
    pub summary: Summary,
    pub hitches: Vec<Hitch>,
}

pub fn segment_stats(frames: &[FrameSample], segment: Segment) -> Option<SegmentStats> {
    let frames = frames.iter().filter(|frame| frame.segment == segment);
    let sorted = sorted_intervals(frames.clone().map(|frame| frame.frame_ns));
    let summary = summarize_sorted(&sorted)?;
    let threshold = hitch_threshold(&sorted);
    let hitches = frames
        .filter(|frame| frame.frame_ns as f64 > threshold)
        .map(|frame| Hitch {
            at_ns: frame.at_ns,
            frame_ns: frame.frame_ns,
        })
        .collect();
    Some(SegmentStats {
        segment,
        summary,
        hitches,
    })
}

pub fn summarize_intervals(intervals: impl IntoIterator<Item = u64>) -> Option<Summary> {
    summarize_sorted(&sorted_intervals(intervals))
}

fn sorted_intervals(intervals: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut sorted: Vec<_> = intervals.into_iter().filter(|&ns| ns > 0).collect();
    sorted.sort_unstable();
    sorted
}

fn summarize_sorted(sorted: &[u64]) -> Option<Summary> {
    let min = *sorted.first()?;
    let max = *sorted.last()?;
    let total: u128 = sorted.iter().copied().map(u128::from).sum();
    let (low_1_percent_fps, low_0_1_percent_fps) = lows_from_sorted_intervals(sorted);
    Some(Summary {
        interval_count: sorted.len() as u64,
        mean_fps: sorted.len() as f64 * 1e9 / total as f64,
        low_1_percent_fps,
        low_0_1_percent_fps,
        fastest_1_percent_fps: fastest_fps(sorted),
        median_frame_ms: median_ns(sorted) * 1e-6,
        p99_frame_ms: quantile_ms(sorted, 0.99, 100),
        p999_frame_ms: quantile_ms(sorted, 0.999, 1_000),
        min_frame_ms: min as f64 * 1e-6,
        max_frame_ms: max as f64 * 1e-6,
    })
}

fn hitch_threshold(sorted: &[u64]) -> f64 {
    let median = median_ns(sorted);
    (median * 2.0).max(median + HITCH_NS)
}

/// The 1% and 0.1% lows use the slowest `ceil(N / 100)` or `ceil(N / 1000)` positive intervals in ascending nanosecond order, with at least 100 or 1,000 samples respectively.
pub fn lows_from_sorted_intervals(sorted: &[u64]) -> (Option<f64>, Option<f64>) {
    (low_fps(sorted, 100), low_fps(sorted, 1_000))
}

fn low_fps(sorted: &[u64], divisor: usize) -> Option<f64> {
    if sorted.len() < divisor {
        return None;
    }
    let slowest = sorted.len().div_ceil(divisor);
    let mean_ns = sorted[sorted.len() - slowest..]
        .iter()
        .copied()
        .map(u128::from)
        .sum::<u128>() as f64
        / slowest as f64;
    Some(1e9 / mean_ns)
}

/// The mirror of the 1% low: the shortest `ceil(N / 100)` intervals, averaged before inverting. With
/// fewer than 100 intervals `ceil(N / 100)` is one, so the single fastest interval is the window.
fn fastest_fps(sorted: &[u64]) -> f64 {
    let fastest = sorted.len().div_ceil(100);
    let mean_ns = sorted[..fastest]
        .iter()
        .copied()
        .map(u128::from)
        .sum::<u128>() as f64
        / fastest as f64;
    1e9 / mean_ns
}

/// Nearest-rank quantile of the ascending intervals, from `minimum` intervals.
fn quantile_ms(sorted: &[u64], share: f64, minimum: usize) -> Option<f64> {
    if sorted.len() < minimum {
        return None;
    }
    let rank = ((sorted.len() as f64 * share).ceil() as usize).max(1);
    Some(sorted[rank - 1] as f64 * 1e-6)
}

fn median_ns(sorted: &[u64]) -> f64 {
    let middle = sorted.len() / 2;
    match sorted.len() % 2 {
        1 => sorted[middle] as f64,
        _ => (sorted[middle - 1] as f64 + sorted[middle] as f64) / 2.0,
    }
}

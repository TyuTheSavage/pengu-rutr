use std::collections::VecDeque;

use pengvin_core::bench_stats::{
    FrameSample, Hitch, Segment, SegmentStats, SegmentWindow, Summary, segment_stats,
};
use pengvin_core::measurement::benchmark::BenchmarkOrigin;
pub use pengvin_core::measurement::benchmark::{BenchmarkResultsAction as ResultsAction, ResultsExport};

use super::font::{Font, atlas_for_rows};
use super::paint::{Align, Canvas, Colour};
use super::theme::{
    ACCENT, DISABLED, LINE, MUTED, ON_ACCENT, PAGE, RAISED, TEXT, WARN, WELL,
};

fn action_label(action: ResultsAction) -> &'static str {
    match action {
        ResultsAction::BackToGame => "Back to game",
        ResultsAction::RunAgain => "Run again",
        ResultsAction::ExitTitle => "Exit title",
    }
}

#[derive(Debug, Default)]
pub struct SystemInfo {
    pub cpu: Option<String>,
    pub gpu: Option<String>,
    pub driver: Option<String>,
    pub kernel: Option<String>,
}

#[derive(Debug, Default)]
pub struct ResultsSettings {
    pub render_extent: Option<[u32; 2]>,
    pub output_extent: Option<[u32; 2]>,
    pub upscaler: Option<String>,
    pub frame_generation: Option<bool>,
    /// The average with the generated frames counted, when frame generation ran.
    pub shown_fps: Option<f64>,
    pub cache: Option<String>,
    pub shader_object_cache: Option<String>,
}

/// Frozen report data with sanitized session and run metadata.
#[derive(Debug)]
pub struct Results {
    pub run_id: String,
    pub rush_hour: Option<pengvin_core::measurement::rush_hour::Breakdown>,
    pub origin: BenchmarkOrigin,
    pub samples: Vec<FrameSample>,
    pub windows: Vec<SegmentWindow>,
    /// A previous run with comparable settings.
    pub previous: Option<Summary>,
    pub system: SystemInfo,
    pub settings: ResultsSettings,
    pub timestamp: Option<String>,
}

pub struct Report {
    pub data: Results,
    measured: Option<SegmentStats>,
    detail: Option<Detail>,
}

impl Report {
    pub fn summary(&self) -> Option<&Summary> {
        Some(&self.measured.as_ref()?.summary)
    }

    pub fn new(data: Results) -> Self {
        let measured = segment_stats(&data.samples, Segment::Measured);
        let detail = measured
            .as_ref()
            .map(|stats| Detail::new(&data.samples, stats));
        Self {
            data,
            measured,
            detail,
        }
    }
}

/// Figures derived from the same measured intervals as the summary, with no new measurement.
#[derive(Debug)]
struct Detail {
    p95_frame_ms: Option<f64>,
    cpu_avg_ms: Option<f64>,
    cpu_p95_ms: Option<f64>,
    gpu_avg_ms: Option<f64>,
    gpu_p95_ms: Option<f64>,
    worst_hitch_ms: Option<f64>,
    segment_fps: [Option<f64>; 3],
    histogram: Histogram,
}

#[derive(Debug)]
struct Histogram {
    floor_ms: f64,
    cutoff_ms: f64,
    split_ms: Option<f64>,
    counts: [u64; Self::BINS],
    underflow: u64,
    overflow: u64,
}

impl Histogram {
    const BINS: usize = 15;
    const MAIN_BINS: usize = 12;

    fn new(frame_ns: &[u64]) -> Self {
        let cutoff_rank = frame_ns.len() - frame_ns.len() / 1000;
        let cutoff = frame_ns[cutoff_rank - 1];
        // The axis opens at the same lower band bound the graphs use, so a repeat present below it
        // lands in the underflow rather than stretching every bin.
        let floor = band_ns(frame_ns, 0.05).unwrap_or(cutoff);
        let floor = (floor / 1_000_000 * 1_000_000).min(cutoff.saturating_sub(1_000_000));
        let span = cutoff - floor;
        let p99 = frame_ns[frame_ns.len() - frame_ns.len() / 100 - 1];
        let split = (p99 > floor && u128::from(p99 - floor) * 4 < u128::from(span) * 3).then_some(p99);
        let mut counts = [0; Self::BINS];
        let (below, rest) = frame_ns.split_at(frame_ns.partition_point(|&ns| ns < floor));
        let (regular, overflow) = rest.split_at(rest.partition_point(|&ns| ns <= cutoff));
        for &ns in regular {
            let bin = match split {
                Some(split) if ns < split => Self::bin(ns - floor, split - floor, Self::MAIN_BINS),
                Some(split) => {
                    Self::MAIN_BINS
                        + Self::bin(ns - split, cutoff - split, Self::BINS - Self::MAIN_BINS)
                }
                None => Self::bin(ns - floor, span, Self::BINS),
            };
            counts[bin.min(Self::BINS - 1)] += 1;
        }
        Self {
            floor_ms: floor as f64 * 1e-6,
            cutoff_ms: cutoff as f64 * 1e-6,
            split_ms: split.map(|ns| ns as f64 * 1e-6),
            counts,
            underflow: below.len() as u64,
            overflow: overflow.len() as u64,
        }
    }

    fn bin(offset: u64, span: u64, count: usize) -> usize {
        (u128::from(offset) * count as u128 / u128::from(span)) as usize
    }

    fn position(&self, ms: f64) -> f64 {
        let share = Self::MAIN_BINS as f64 / Self::BINS as f64;
        match self.split_ms {
            Some(split) if ms < split => share * (ms - self.floor_ms) / (split - self.floor_ms),
            Some(split) => share + (1.0 - share) * (ms - split) / (self.cutoff_ms - split),
            None => (ms - self.floor_ms) / (self.cutoff_ms - self.floor_ms),
        }
    }

    fn total(&self) -> u64 {
        self.counts.iter().sum::<u64>() + self.underflow + self.overflow
    }
}

impl Detail {
    fn new(samples: &[FrameSample], measured: &SegmentStats) -> Self {
        let measured_frames = || {
            samples
                .iter()
                .filter(|frame| frame.segment == Segment::Measured)
        };
        let frame_ns = sorted_ns(measured_frames().map(|frame| frame.frame_ns));
        let cpu_ns = sorted_ns(measured_frames().filter_map(|frame| frame.cpu_busy_ns));
        let gpu_ns = sorted_ns(measured_frames().filter_map(|frame| frame.gpu_busy_ns));
        Self {
            p95_frame_ms: percentile_ms(&frame_ns, 0.95),
            cpu_avg_ms: mean_ms(&cpu_ns),
            cpu_p95_ms: percentile_ms(&cpu_ns, 0.95),
            gpu_avg_ms: mean_ms(&gpu_ns),
            gpu_p95_ms: percentile_ms(&gpu_ns, 0.95),
            worst_hitch_ms: measured
                .hitches
                .iter()
                .map(|hitch| hitch.frame_ns as f64 * 1e-6)
                .reduce(f64::max),
            segment_fps: [
                segment_fps(samples, Segment::Warmup),
                segment_fps(samples, Segment::Measured),
                segment_fps(samples, Segment::Cooldown),
            ],
            histogram: Histogram::new(&frame_ns),
        }
    }
}

fn sorted_ns(values: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut values: Vec<_> = values.into_iter().filter(|&ns| ns > 0).collect();
    values.sort_unstable();
    values
}

/// Percentile rank that keeps the extreme ends out of a band: `floor(share * (len - 1))` of the
/// ascending values. Only a window of one or two values has no interior to fall back on.
fn band_rank(len: usize, share: f64) -> usize {
    (share * len.saturating_sub(1) as f64).floor() as usize
}

fn band_ns(sorted: &[u64], share: f64) -> Option<u64> {
    sorted.get(band_rank(sorted.len(), share)).copied()
}

/// Nearest-rank percentile, the definition the core summary uses for p99 and p99.9.
fn percentile_ms(sorted: &[u64], share: f64) -> Option<f64> {
    if sorted.len() < 20 {
        return None;
    }
    let rank = ((sorted.len() as f64 * share).ceil() as usize).max(1);
    sorted.get(rank - 1).map(|&ns| ns as f64 * 1e-6)
}

fn mean_ms(values: &[u64]) -> Option<f64> {
    (!values.is_empty())
        .then(|| values.iter().map(|&ns| ns as f64).sum::<f64>() / values.len() as f64 * 1e-6)
}

/// Arithmetic mean frame interval of one segment, inverted like the summary's mean FPS.
fn segment_fps(samples: &[FrameSample], segment: Segment) -> Option<f64> {
    let (count, total) = samples
        .iter()
        .filter(|frame| frame.segment == segment && frame.frame_ns > 0)
        .fold((0_u64, 0_u128), |(count, total), frame| {
            (count + 1, total + u128::from(frame.frame_ns))
        });
    (count > 0).then(|| count as f64 * 1e9 / total as f64)
}

pub(super) fn curtain(output: (u32, u32)) -> Canvas {
    let (width, height) = (output.0 as usize, output.1 as usize);
    let mut canvas = Canvas::new(width, height, PAGE, atlas_for_rows(output.1));
    canvas.heading(
        width as i32 / 2,
        height as i32 / 2,
        "Loading benchmark...",
        TEXT,
        Align::Center,
    );
    canvas
}

pub(super) fn paint(
    report: &Report,
    export: &ResultsExport,
    focus: usize,
    labels: super::Labels,
    output: (u32, u32),
) -> Canvas {
    let atlas = atlas_for_rows(output.1);
    let scale = f64::from(atlas.scale_milli) / 1000.0;
    let px = |value: i32| (f64::from(value) * scale).round() as i32;
    let (width, height) = (output.0 as usize, output.1 as usize);
    let (w, h) = (width as i32, height as i32);
    let mut c = Canvas::new(width, height, PAGE, atlas);
    let left = px(32);
    let right = w - px(32);
    let footer = h - px(64);
    let body_bottom = footer - px(16);
    let data = &report.data;
    c.rect(0, 0, w, px(3), ACCENT);
    let title = if data.rush_hour.is_some() {
        "Rush hour"
    } else {
        "Benchmark results"
    };
    let title_width = c.heading(left, px(48), title, TEXT, Align::Left);
    let status = match export {
        ResultsExport::Saving => "Saving...".to_owned(),
        ResultsExport::Saved => format!("Saved   {}", pengvin_core::measurement::benchmark::export_name(&data.run_id)),
        ResultsExport::Failed => "Save failed".to_owned(),
        ResultsExport::Unconfirmed => "Save not confirmed".to_owned(),
    };
    let status_width = right - left - title_width - px(32);
    if let Some(timestamp) = &data.timestamp {
        let timestamp = c.fit_text(Font::Label, timestamp, status_width);
        c.text(
            right,
            px(32),
            Font::Label,
            &timestamp,
            TEXT,
            Align::Right,
            0,
        );
    }
    let status = c.fit_text(Font::Label, &status, status_width);
    c.text(right, px(52), Font::Label, &status, MUTED, Align::Right, 0);
    c.rect(left, px(64), right - left, 1, LINE);

    let stats_y = px(64);
    let body_top = stats_y + px(96);
    let graph_right = left + (right - left - px(32)) * 57 / 100;
    let detail_x = graph_right + px(32);
    let route_y = body_bottom - px(72);
    let info_y = body_bottom - px(112);
    let facts_y = info_y - px(120);

    if let (Some(stats), Some(detail)) = (&report.measured, &report.detail) {
        let summary = &stats.summary;
        let values = if let Some(rush) = &data.rush_hour {
            [
                ("MEDIAN FPS", rush.total.median_fps),
                ("AVERAGE FPS", Some(summary.mean_fps)),
                ("1% LOW FPS", summary.low_1_percent_fps),
                ("FRAMES OVER 50 MS", Some(rush.total.over_50_ms as f64)),
                ("FRAMES OVER 100 MS", Some(rush.total.over_100_ms as f64)),
            ]
        } else { [
            ("AVERAGE FPS", Some(summary.mean_fps)),
            ("1% LOW FPS", summary.low_1_percent_fps),
            ("0.1% LOW FPS", summary.low_0_1_percent_fps),
            ("MIN FPS", Some(summary.min_fps())),
            ("FASTEST 1% FPS", Some(summary.fastest_1_percent_fps)),
        ] };
        for (index, (label, value)) in values.into_iter().enumerate() {
            let x = left + (right - left) * index as i32 / 5;
            let number = value.map_or_else(
                || "–".into(),
                |value| {
                    if data.rush_hour.is_some() && index >= 3 {
                        format!("{value:.0}")
                    } else {
                        format!("{value:.1}")
                    }
                },
            );
            let font = if index == 0 {
                Font::Display
            } else {
                Font::Value
            };
            let ink = if index == 0 { ACCENT } else { TEXT };
            c.text(
                x,
                stats_y + px(24),
                Font::Caps,
                label,
                MUTED,
                Align::Left,
                0,
            );
            let number_width = c.text(x, stats_y + px(64), font, &number, ink, Align::Left, 0);
            if let Some(previous) = data.previous.as_ref() {
                let delta = match index {
                    0 if data.rush_hour.is_some() => {
                        Some(1000. / summary.median_frame_ms - 1000. / previous.median_frame_ms)
                    }
                    _ if data.rush_hour.is_some() => None,
                    0 => Some(summary.mean_fps - previous.mean_fps),
                    3 => Some(summary.min_fps() - previous.min_fps()),
                    4 => Some(summary.fastest_1_percent_fps - previous.fastest_1_percent_fps),
                    _ => None,
                };
                if let Some(delta) = delta {
                    c.text(
                        x + number_width + px(8),
                        stats_y + px(64),
                        Font::Label,
                        &format!("{delta:+.1} vs previous"),
                        MUTED,
                        Align::Left,
                        0,
                    );
                }
            }
        }
        let cards = if let Some(rush) = &data.rush_hour {
            [
                ("P99 FRAME TIME", summary.p99_frame_ms),
                ("MAX FRAME TIME", Some(summary.max_frame_ms)),
                ("SIM TO PRESENT", rush.total.sim_to_present_p50_ms),
                (
                    "PEAK VRAM",
                    rush.peak_vram_bytes.map(|n| n as f64 / 1073741824.),
                ),
            ]
        } else { [
            ("P50 FRAME TIME", Some(summary.median_frame_ms)),
            ("P95 FRAME TIME", detail.p95_frame_ms),
            ("P99 FRAME TIME", summary.p99_frame_ms),
            ("MAX FRAME TIME", Some(summary.max_frame_ms)),
        ] };
        let card_width = (right - detail_x - px(24)) / 4;
        for (index, (label, value)) in cards.into_iter().enumerate() {
            let x = detail_x + index as i32 * (card_width + px(8));
            let unit = if data.rush_hour.is_some() && index == 3 {
                "GiB"
            } else {
                "ms"
            };
            let number = value.map_or_else(|| "–".into(), |value| format!("{value:.1} {unit}"));
            c.rect(x, body_top, card_width, px(56), RAISED);
            c.text(
                x + px(8),
                body_top + px(20),
                Font::Label,
                label,
                MUTED,
                Align::Left,
                0,
            );
            c.text(
                x + px(8),
                body_top + px(42),
                Font::Value,
                &number,
                TEXT,
                Align::Left,
                0,
            );
        }

        draw_histogram(
            &mut c,
            &detail.histogram,
            summary,
            [detail_x, body_top + px(72), right, facts_y - px(16)],
        );
        if let Some(rush) = &data.rush_hour {
            c.text(
                detail_x,
                facts_y + px(12),
                Font::Value,
                "Driving vs. combat",
                TEXT,
                Align::Left,
                0,
            );
            let [_, driving, _, combat, _] = &rush.scenes;
            for (i, slice) in [(0, driving), (1, combat)] {
                let y = facts_y + px(58 + i * 24);
                c.text(detail_x, y, Font::Label, &slice.name, MUTED, Align::Left, 0);
                for (column, title, value) in [
                    (1, "MEDIAN FPS", slice.median_fps),
                    (2, "1% LOW FPS", slice.low_1_percent_fps),
                    (3, "WORST MS", slice.worst_frame_ms),
                ] {
                    let x = detail_x + (right - detail_x) * column / 3;
                    if i == 0 {
                        c.text(
                            x,
                            facts_y + px(32),
                            Font::Label,
                            title,
                            MUTED,
                            Align::Right,
                            0,
                        );
                    }
                    let text = value.map_or_else(|| "–".to_owned(), |v| format!("{v:.1}"));
                    c.text(x, y, Font::Value, &text, TEXT, Align::Right, 0);
                }
            }
        } else {
            c.text(
                detail_x,
                facts_y + px(12),
                Font::Value,
                "Hitches and run",
                TEXT,
                Align::Left,
                0,
            );
            c.text(
                detail_x,
                facts_y + px(32),
                Font::Label,
                "Hitch: frame time > max(2× median, median + 8 ms)",
                MUTED,
                Align::Left,
                0,
            );
            let facts_middle = detail_x + (right - detail_x) / 2;
            let worst = detail
                .worst_hitch_ms
                .map_or_else(|| "–".into(), |ms| format!("{ms:.1} ms"));
            let run = run_time_s(&data.windows).map_or_else(|| "–".into(), |s| format!("{s:.1} s"));
            rows(
                &mut c,
                [detail_x, detail_x + px(112), facts_middle - px(8)],
                facts_y + px(56),
                px(24),
                [
                    ("Hitches", stats.hitches.len().to_string()),
                    ("Worst hitch", worst),
                ],
            );
            rows(
                &mut c,
                [facts_middle, facts_middle + px(112), right],
                facts_y + px(56),
                px(24),
                [
                    ("Frame intervals", summary.interval_count.to_string()),
                    ("Run time", run),
                ],
            );
        }

        draw_timelines(
            &mut c,
            data,
            detail,
            &stats.hitches,
            [left, body_top, graph_right, route_y - px(16)],
        );
    } else {
        c.text(
            left,
            stats_y + px(40),
            Font::Value,
            "No measured frame intervals",
            MUTED,
            Align::Left,
            0,
        );
    }

    let segment_fps = report
        .detail
        .as_ref()
        .map_or([None; 3], |detail| detail.segment_fps);
    if let Some(rush) = &data.rush_hour {
        let x = left + px(48);
        for (i, scene) in rush.scenes.iter().enumerate() {
            let start = x + (graph_right - x) * scene.start_s as i32 / rush.total.end_s as i32;
            let end = x + (graph_right - x) * scene.end_s as i32 / rush.total.end_s as i32;
            let ink = if i % 2 == 0 { ACCENT } else { TEXT };
            c.rect(start, route_y + px(4), end - start - px(2), px(3), ink);
            let text = c.fit_text(Font::Label, &scene.name, end - start - px(4));
            c.text(
                start,
                route_y + px(26),
                Font::Label,
                &text,
                ink,
                Align::Left,
                0,
            );
            let fps = scene
                .median_fps
                .map_or_else(|| "–".into(), |v| format!("{v:.1} fps"));
            c.text(
                start,
                route_y + px(46),
                Font::Label,
                &fps,
                MUTED,
                Align::Left,
                0,
            );
        }
    } else {
        draw_segments(
            &mut c,
            &data.windows,
            &segment_fps,
            [left, route_y, graph_right, px(72)],
        );
    }

    let extent_label = |extent: [u32; 2]| format!("{} × {}", extent[0], extent[1]);
    let system = [
        ("CPU", data.system.cpu.clone()),
        ("GPU", data.system.gpu.clone()),
        ("Driver", data.system.driver.clone()),
        ("Kernel", data.system.kernel.clone()),
    ];
    let settings = [
        ("Render", data.settings.render_extent.map(extent_label)),
        ("Output", data.settings.output_extent.map(extent_label)),
        ("Upscaler", data.settings.upscaler.clone()),
        (
            "Frame gen.",
            match data.settings.shown_fps {
                Some(fps) => Some(format!("On, {fps:.1} FPS")),
                None => data.settings.frame_generation.map(|enabled| if enabled { "On" } else { "Off" }.into()),
            },
        ),
        if let Some(cache) = &data.settings.shader_object_cache {
            ("Shader objects", Some(cache.clone()))
        } else {
            ("Cache", data.settings.cache.clone())
        },
    ];
    let middle = detail_x + (right - detail_x) / 2;
    for (name, x, end, facts) in [
        ("System info", detail_x, middle - px(8), system.as_slice()),
        ("Settings", middle + px(8), right, settings.as_slice()),
    ] {
        if facts.iter().any(|(_, value)| value.is_some()) {
            c.text(x, info_y + px(12), Font::Value, name, TEXT, Align::Left, 0);
            let column = facts.iter()
                .filter(|(label, value)| label.len() > 10 && value.is_some())
                .map(|(label, _)| c.text_width(Font::Label, label, 0) + px(12))
                .fold(px(80), i32::max);
            rows(
                &mut c,
                [x, x + column, end],
                info_y + px(32),
                px(20),
                facts
                    .iter()
                    .filter_map(|(name, value)| Some((*name, value.clone()?))),
            );
        }
    }

    c.rect(left, footer, right - left, 1, LINE);
    for (index, &action) in data.origin.actions().iter().enumerate() {
        let x = left + index as i32 * px(136);
        let (surface, ink) = if index == focus {
            (ACCENT, ON_ACCENT)
        } else {
            (LINE, TEXT)
        };
        c.rect(x, footer + px(16), px(128), px(32), surface);
        c.text(
            x + px(64),
            footer + px(38),
            Font::Value,
            action_label(action),
            ink,
            Align::Center,
            0,
        );
    }
    c.text(
        right,
        footer + px(38),
        Font::Label,
        labels.choose(),
        MUTED,
        Align::Right,
        0,
    );
    c
}

fn rows<'a>(
    c: &mut Canvas,
    [x, value_x, right]: [i32; 3],
    mut y: i32,
    row: i32,
    facts: impl IntoIterator<Item = (&'a str, String)>,
) {
    for (label, value) in facts {
        c.text(x, y, Font::Label, label, MUTED, Align::Left, 0);
        let value = c.fit_text(Font::Value, &value, right - value_x);
        c.text(value_x, y, Font::Value, &value, TEXT, Align::Left, 0);
        y += row;
    }
}

#[derive(Clone, Copy)]
enum Metric {
    Fps,
    FrameTime,
    Cpu,
    Gpu,
}

impl Metric {
    fn value(self, frame: &FrameSample) -> Option<f64> {
        match self {
            Self::FrameTime => Some(frame.frame_ns as f64 * 1e-6),
            Self::Fps => (frame.frame_ns != 0).then(|| 1e9 / frame.frame_ns as f64),
            Self::Cpu => frame.cpu_busy_ns.map(|ns| ns as f64 * 1e-6),
            Self::Gpu => frame.gpu_busy_ns.map(|ns| ns as f64 * 1e-6),
        }
    }
}

const SMOOTHING_MS: u64 = 500;

#[derive(Debug)]
struct PlotColumn {
    x: i32,
    /// Every value the column covers, for its p5–p95 band.
    values: Vec<f64>,
    mean: f64,
    connected: bool,
}

impl PlotColumn {
    /// The p5–p95 band of the column, falling back to min–max when it holds fewer than three values.
    fn band(&self) -> (f64, f64) {
        let values = &self.values;
        let last = values.len().saturating_sub(1);
        match values.len() {
            0 => (0.0, 0.0),
            1 => (values[0], values[0]),
            _ if values.len() < 3 => (values[0], values[last]),
            _ => (values[band_rank(values.len(), 0.05)], values[band_rank(values.len(), 0.95)]),
        }
    }
}

fn plot_columns(
    frames: &[&FrameSample],
    metric: Metric,
    at_x: impl Fn(u64) -> i32,
) -> Vec<PlotColumn> {
    let mut columns: Vec<PlotColumn> = Vec::new();
    let mut window = VecDeque::new();
    let mut sum = 0.0;
    let mut previous: Option<&FrameSample> = None;
    for &frame in frames {
        let connected = previous.is_some_and(|last| {
            last.segment == frame.segment
                && last.at_ns == frame.at_ns.saturating_sub(frame.frame_ns)
        });
        let value = metric.value(frame);
        if !connected || value.is_none() {
            window.clear();
            sum = 0.0;
        }
        let Some(value) = value else {
            previous = None;
            continue;
        };
        let cutoff = frame.at_ns.saturating_sub(SMOOTHING_MS * 1_000_000);
        while let Some(&(at, oldest)) = window.front() {
            if at >= cutoff {
                break;
            }
            window.pop_front();
            sum -= oldest;
        }
        window.push_back((frame.at_ns, value));
        sum += value;
        let x = at_x(frame.at_ns);
        let mean = sum / window.len() as f64;
        if connected && let Some(column) = columns.last_mut().filter(|column| column.x == x) {
            column.values.push(value);
            column.mean = mean;
        } else {
            columns.push(PlotColumn {
                x,
                values: vec![value],
                mean,
                connected,
            });
        }
        previous = Some(frame);
    }
    for column in &mut columns {
        column.values.sort_by(f64::total_cmp);
    }
    columns
}

#[derive(Clone, Copy)]
struct Timeline {
    start_ns: u64,
    end_ns: u64,
    left: i32,
    right: i32,
}

impl Timeline {
    fn new(windows: &[SegmentWindow], left: i32, right: i32) -> Option<Self> {
        let start_ns = windows.iter().map(|window| window.start_ns).min()?;
        let end_ns = windows.iter().map(|window| window.end_ns).max()?;
        (end_ns > start_ns && right > left + 1).then_some(Self {
            start_ns,
            end_ns,
            left,
            right,
        })
    }

    fn duration_ns(self) -> u64 {
        self.end_ns - self.start_ns
    }

    fn at_x(self, at_ns: u64) -> i32 {
        let elapsed = at_ns.saturating_sub(self.start_ns).min(self.duration_ns());
        self.left
            + (elapsed as f64 / self.duration_ns() as f64 * f64::from(self.right - self.left - 1))
                .round() as i32
    }

    fn time_ticks(self) -> impl Iterator<Item = (i32, String)> {
        let duration = self.duration_ns() as f64 * 1e-9;
        let step = nice_ceiling(duration / 6.0);
        std::iter::once((self.left, "0 s".into())).chain(
            (1..=5)
                .map(move |i| f64::from(i) * step)
                .take_while(move |seconds| *seconds <= duration)
                .map(move |seconds| {
                    (
                        self.at_x(self.start_ns + (seconds * 1e9).round() as u64),
                        format!("{} s", tick_label(seconds)),
                    )
                }),
        )
    }
}

fn nice_ceiling(value: f64) -> f64 {
    let magnitude = 10_f64.powf(value.log10().floor());
    let fraction = value / magnitude;
    [1.0, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .find(|&factor| factor >= fraction)
        .unwrap_or(10.0)
        * magnitude
}

fn plot_ticks(series: &[(&[PlotColumn], Colour)]) -> (f64, [f64; 4]) {
    let mut values: Vec<f64> = series
        .iter()
        .flat_map(|(columns, _)| columns.iter().flat_map(|column| column.values.iter().copied()))
        .collect();
    if values.is_empty() {
        return (0.0, [0.0, 1.0, 2.0, 3.0]);
    }
    values.sort_by(f64::total_cmp);
    let min = values[band_rank(values.len(), 0.05)];
    let max = values[band_rank(values.len(), 0.95)];
    let spread = (max - min).max(max * 0.05).max(0.1);
    let step = nice_ceiling(spread / 3.0);
    let mut start = (min / step).floor() * step;
    let mut lower = start;
    if start + step * 3.0 < max {
        start += step;
        lower = (min - step * 0.1).max(0.0);
    }
    (lower, std::array::from_fn(|i| start + step * i as f64))
}

fn tick_label(value: f64) -> String {
    if value >= 100_000.0 || (value > 0.0 && value < 0.01) {
        format!("{value:.1e}")
    } else {
        format!("{}", (value * 100.0).round() / 100.0)
    }
}

fn segment_colour(segment: Segment) -> Colour {
    match segment {
        Segment::Warmup => MUTED,
        Segment::Measured => ACCENT,
        Segment::Cooldown => DISABLED,
    }
}

fn draw_timelines(
    c: &mut Canvas,
    data: &Results,
    detail: &Detail,
    hitches: &[Hitch],
    [x, y, right, bottom]: [i32; 4],
) {
    let scale = f64::from(c.atlas.scale_milli) / 1000.0;
    let px = |value: i32| (f64::from(value) * scale).round() as i32;
    let measured = data
        .windows
        .iter()
        .find(|window| window.segment == Segment::Measured);
    let windows = match (&data.rush_hour, measured) {
        (Some(_), Some(window)) => std::slice::from_ref(window),
        _ => data.windows.as_slice(),
    };
    let Some(timeline) = Timeline::new(windows, x + px(48), right) else {
        return;
    };
    let plot_height = (bottom - y - px(120)) / 2;
    if plot_height < px(24) || timeline.right - timeline.left < px(120) {
        return;
    }
    let frames: Vec<_> = data
        .samples
        .iter()
        .filter(|frame| {
            windows
                .iter()
                .any(|window| window.segment == frame.segment && window.contains(frame.at_ns))
        })
        .collect();
    let (title, metric) = if data.rush_hour.is_some() {
        ("Frame time (ms)", Metric::FrameTime)
    } else {
        ("Frame rate (FPS)", Metric::Fps)
    };
    let primary = plot_columns(&frames, metric, |at| timeline.at_x(at));
    let cpu = plot_columns(&frames, Metric::Cpu, |at| timeline.at_x(at));
    let gpu = plot_columns(&frames, Metric::Gpu, |at| timeline.at_x(at));
    let busy_y = y + px(48) + plot_height;
    let fps_top = y + px(32);
    let busy_top = busy_y + px(48);
    let note = format!("p5–p95 band · {SMOOTHING_MS} ms trailing mean");
    for (title, baseline) in [
        (title, y + px(12)),
        ("CPU and GPU busy (ms)", busy_y + px(12)),
    ] {
        c.text(x, baseline, Font::Value, title, TEXT, Align::Left, 0);
        c.text(right, baseline, Font::Label, &note, MUTED, Align::Right, 0);
    }
    let mut legend_x = x;
    for (name, ink, avg, p95) in [
        ("CPU", TEXT, detail.cpu_avg_ms, detail.cpu_p95_ms),
        ("GPU", ACCENT, detail.gpu_avg_ms, detail.gpu_p95_ms),
    ] {
        let metric = |value: Option<f64>| value.map_or_else(|| "–".into(), |ms| format!("{ms:.1}"));
        let legend = format!("{name}  avg {} · p95 {}", metric(avg), metric(p95));
        legend_x += c.text(
            legend_x,
            busy_y + px(32),
            Font::Label,
            &legend,
            ink,
            Align::Left,
            0,
        ) + px(24);
    }
    c.text(
        right,
        busy_y + px(32),
        Font::Label,
        "Measured segment",
        MUTED,
        Align::Right,
        0,
    );

    for (top, series) in [
        (fps_top, &[(primary.as_slice(), ACCENT)][..]),
        (
            busy_top,
            &[(cpu.as_slice(), TEXT), (gpu.as_slice(), ACCENT)][..],
        ),
    ] {
        draw_plot(
            c,
            timeline,
            windows,
            hitches,
            series,
            [top, top + plot_height],
        );
        if let Some(rush) = &data.rush_hour {
            for scene in &rush.scenes[1..] {
                let x = timeline.at_x(timeline.start_ns + scene.start_s as u64 * 1_000_000_000);
                c.rect(x, top, px(1).max(1), plot_height, TEXT.alpha(92));
            }
        }
    }
    let last_y = busy_top + plot_height + px(16);
    for (at_x, label) in timeline.time_ticks() {
        let width = c.text_width(Font::Label, &label, 0);
        let x = at_x.clamp(timeline.left + width / 2, timeline.right - (width + 1) / 2);
        c.text(x, last_y, Font::Label, &label, MUTED, Align::Center, 0);
    }
}

fn draw_plot(
    c: &mut Canvas,
    timeline: Timeline,
    windows: &[SegmentWindow],
    hitches: &[Hitch],
    series: &[(&[PlotColumn], Colour)],
    [top, bottom]: [i32; 2],
) {
    let scale = f64::from(c.atlas.scale_milli) / 1000.0;
    let px = |value: i32| (f64::from(value) * scale).round() as i32;
    let width = timeline.right - timeline.left;
    let height = bottom - top;
    let thickness = px(2);
    let (lower, ticks) = plot_ticks(series);
    let at_y = |value: f64| {
        bottom - ((value - lower) / (ticks[3] - lower) * f64::from(height)).round() as i32
    };

    c.rect(timeline.left, top, width, height + 1, WELL);
    for window in windows {
        let start = timeline.at_x(window.start_ns);
        let end = timeline.at_x(window.end_ns);
        let alpha = if window.segment == Segment::Measured {
            6
        } else {
            23
        };
        c.rect(
            start,
            top,
            end - start,
            height + 1,
            segment_colour(window.segment).alpha(alpha),
        );
    }
    for tick in ticks {
        let y = at_y(tick).clamp(top, bottom);
        c.rect(timeline.left, y, width, 1, LINE);
        c.text(
            timeline.left - px(8),
            y + px(4),
            Font::Label,
            &tick_label(tick),
            MUTED,
            Align::Right,
            0,
        );
    }
    for (x, _) in timeline.time_ticks() {
        c.rect(x, top, 1, height, LINE);
    }
    for &(columns, colour) in series {
        for column in columns {
            let (low, high) = column.band();
            let band_top = at_y(high).clamp(top, bottom);
            let band_bottom = at_y(low).clamp(top, bottom);
            let cap = px(2).min(height + 1);
            c.rect(
                column.x,
                band_top,
                1,
                (band_bottom - band_top + 1).max(cap),
                colour.alpha(144),
            );
        }
    }
    for &(columns, colour) in series {
        let mut previous = None;
        for column in columns {
            let point = (column.x, at_y(column.mean).clamp(top, bottom - thickness + 1));
            if let Some(last) = previous.filter(|_| column.connected) {
                c.line(last, point, thickness, colour);
            } else {
                c.rect(point.0, point.1, 1, thickness, colour);
            }
            previous = Some(point);
        }
    }
    for hitch in hitches {
        c.rect(timeline.at_x(hitch.at_ns), top, px(1), px(8), WARN);
    }
}

fn draw_segments(
    c: &mut Canvas,
    windows: &[SegmentWindow],
    fps: &[Option<f64>; 3],
    [x, y, right, height]: [i32; 4],
) {
    let scale = f64::from(c.atlas.scale_milli) / 1000.0;
    let px = |value: i32| (f64::from(value) * scale).round() as i32;
    let Some(timeline) = Timeline::new(windows, x + px(48), right) else {
        return;
    };
    c.text(
        x,
        y + px(12),
        Font::Value,
        "Route segments",
        TEXT,
        Align::Left,
        0,
    );
    let bar_y = y + (height * 28 / 100).max(px(16));
    let bar_height = px(10);
    let duration_y = y + height * 70 / 100;
    let fps_y = y + height * 88 / 100;
    let mut legend = timeline.left;
    for window in windows.iter().filter(|window| window.duration_ns() > 0) {
        let (index, label) = match window.segment {
            Segment::Warmup => (0, "Warmup"),
            Segment::Measured => (1, "Measured"),
            Segment::Cooldown => (2, "Cooldown"),
        };
        let colour = segment_colour(window.segment);
        let start = timeline.at_x(window.start_ns);
        let end = timeline.at_x(window.end_ns);
        c.rect(
            start,
            bar_y,
            (end - start - px(2)).max(0),
            bar_height,
            colour,
        );
        let duration = format!("{label} {:.1} s", window.duration_ns() as f64 * 1e-9);
        let average = fps[index]
            .map(|fps| format!("{fps:.1} avg FPS"))
            .unwrap_or_else(|| "no intervals".into());
        let width = c
            .text(
                legend,
                duration_y,
                Font::Label,
                &duration,
                colour,
                Align::Left,
                0,
            )
            .max(c.text(legend, fps_y, Font::Label, &average, MUTED, Align::Left, 0));
        legend += width + px(24);
    }
}

fn draw_histogram(
    c: &mut Canvas,
    histogram: &Histogram,
    summary: &Summary,
    [x, y, right, end]: [i32; 4],
) {
    let scale = f64::from(c.atlas.scale_milli) / 1000.0;
    let px = |value: i32| (f64::from(value) * scale).round() as i32;
    c.text(
        x,
        y + px(12),
        Font::Value,
        "Frame time distribution (ms)",
        TEXT,
        Align::Left,
        0,
    );
    let total = format!("{} intervals", histogram.total());
    c.text(
        right,
        y + px(12),
        Font::Label,
        &total,
        MUTED,
        Align::Right,
        0,
    );

    let axis_left = x + px(48);
    let underflow_width = px(72);
    let left = axis_left + underflow_width + px(16);
    let top = y + px(48);
    let bottom = end - px(16);
    let overflow_width = px(72);
    let chart_right = right - overflow_width - px(16);
    if bottom <= top || chart_right <= left {
        return;
    }
    let peak = histogram
        .counts
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .max(histogram.overflow)
        .max(histogram.underflow);
    let count_step = nice_ceiling((peak as f64 / 3.0).max(1.0));
    let bar_height = |count: u64| {
        let height = (f64::from(bottom - top) * count as f64 / (3.0 * count_step)).round() as i32;
        height.max(i32::from(count > 0) * px(2))
    };
    let at_x =
        |ms: f64| left + (histogram.position(ms) * f64::from(chart_right - left)).round() as i32;
    c.rect(axis_left, top, underflow_width, bottom - top + 1, WELL);
    c.rect(left, top, chart_right - left, bottom - top + 1, WELL);
    c.rect(
        right - overflow_width,
        top,
        overflow_width,
        bottom - top + 1,
        WELL,
    );
    for index in 0..=3 {
        let count = (f64::from(index) * count_step).round() as u64;
        let y = bottom - bar_height(count);
        let label = if count >= 100_000 {
            format!("{count:.1e}")
        } else {
            count.to_string()
        };
        c.text(
            axis_left - px(8),
            y + px(4),
            Font::Label,
            &label,
            MUTED,
            Align::Right,
            0,
        );
        c.rect(axis_left, y, underflow_width, 1, LINE);
        c.rect(left, y, chart_right - left, 1, LINE);
        c.rect(right - overflow_width, y, overflow_width, 1, LINE);
    }
    let bin_x = |index: usize| left + (chart_right - left) * index as i32 / Histogram::BINS as i32;
    for (index, &count) in histogram.counts.iter().enumerate() {
        let bar_x = bin_x(index);
        let filled = bar_height(count);
        c.rect(
            bar_x + px(1),
            bottom - filled,
            bin_x(index + 1) - bar_x - px(2),
            filled,
            ACCENT.alpha(192),
        );
    }
    let filled = bar_height(histogram.underflow);
    c.rect(
        axis_left + px(12),
        bottom - filled,
        underflow_width - px(24),
        filled,
        WARN,
    );
    let below = format!("Below p5 ({})", histogram.underflow);
    let below_half = c.text_width(Font::Label, &below, 0) / 2;
    let below_center = axis_left + underflow_width / 2;
    c.text(
        below_center,
        end,
        Font::Label,
        &below,
        WARN,
        Align::Center,
        0,
    );
    let filled = bar_height(histogram.overflow);
    c.rect(
        right - overflow_width + px(12),
        bottom - filled,
        overflow_width - px(24),
        filled,
        WARN,
    );
    let overflow = format!("Above p99.9 ({})", histogram.overflow);
    c.text(
        right,
        y + px(32),
        Font::Label,
        &overflow,
        WARN,
        Align::Right,
        0,
    );
    c.text(
        right - overflow_width / 2,
        end,
        Font::Label,
        &format!("> {:.2}", histogram.cutoff_ms),
        WARN,
        Align::Center,
        0,
    );

    let regular_end = histogram.split_ms.unwrap_or(histogram.cutoff_ms);
    let step = nice_ceiling((regular_end - histogram.floor_ms) / 4.0);
    let first = (histogram.floor_ms / step).ceil() * step;
    let mut ticks: Vec<_> = (0..=4)
        .map(|i| first + f64::from(i) * step)
        .take_while(|&tick| tick <= regular_end)
        .collect();
    if let Some(split) = histogram.split_ms {
        let step = nice_ceiling((histogram.cutoff_ms - split) * 0.6);
        let tick = ((split + histogram.cutoff_ms) / (2.0 * step)).round() * step;
        if tick > split && tick <= histogram.cutoff_ms {
            ticks.push(tick);
        }
    }
    for tick in ticks {
        let x = at_x(tick);
        let label = tick_label(tick);
        let width = c.text_width(Font::Label, &label, 0);
        // Keep the underflow's caption readable at narrow panels.
        if x + width / 2 >= below_center - below_half - px(4)
            && x - width / 2 <= below_center + below_half + px(4)
        {
            continue;
        }
        c.rect(x, bottom, 1, px(4), LINE);
        c.text(x, end, Font::Label, &label, MUTED, Align::Center, 0);
    }
    let mut legend_x = x;
    for (name, value, colour) in [
        ("p50", Some(summary.median_frame_ms), ACCENT),
        ("p99", summary.p99_frame_ms, WARN),
    ] {
        if let Some(value) = value {
            let marker_x =
                at_x(value.clamp(histogram.floor_ms, histogram.cutoff_ms)).min(chart_right - 1);
            c.rect(marker_x, top, px(1), bottom - top, colour.alpha(215));
            let legend = format!("{name} {value:.1}");
            legend_x += c.text(
                legend_x,
                y + px(32),
                Font::Label,
                &legend,
                colour,
                Align::Left,
                0,
            ) + px(16);
        }
    }
    if histogram.split_ms.is_some() {
        c.text(
            legend_x,
            y + px(32),
            Font::Label,
            "Wider bins after p99",
            MUTED,
            Align::Left,
            0,
        );
    }
}

fn run_time_s(windows: &[SegmentWindow]) -> Option<f64> {
    let (start, end) = windows.first().zip(windows.last())?;
    Some(end.end_ns.saturating_sub(start.start_ns) as f64 * 1e-9)
}

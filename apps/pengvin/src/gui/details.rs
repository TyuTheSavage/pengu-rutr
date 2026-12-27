//! One benchmark export for the run details page: its figures, graph, system and settings. Values the
//! export has no summary field for come from its measured intervals through pengvin_core::bench_stats.

use pengvin_core::bench_stats::{self, Segment};
use pengvin_gui::locale::en;
use serde_json::Value;
use std::path::Path;

use super::said;

pub const NOT_RECORDED: &str = en("not recorded");

const GRAPH_COLUMNS: usize = 160;
/// The in-game page needs twenty intervals before it reports a percentile.
const PERCENTILE_MINIMUM: usize = 20;

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Measurements {
    pub intervals: Option<u64>,
    pub mean_fps: Option<f64>,
    pub low_1_percent_fps: Option<f64>,
    pub low_0_1_percent_fps: Option<f64>,
    pub fastest_1_percent_fps: Option<f64>,
    pub min_fps: Option<f64>,
    pub p5_frame_ms: Option<f64>,
    pub p50_frame_ms: Option<f64>,
    pub p95_frame_ms: Option<f64>,
    pub p99_frame_ms: Option<f64>,
    pub max_frame_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fact {
    pub label: &'static str,
    pub value: String,
}

/// One graph column's place along the window and its frame-time band, normalised to the axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub x: f64,
    pub mean: f64,
    pub low: f64,
    pub high: f64,
    pub peak: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    pub bands: Vec<Band>,
    pub max_ms: f64,
    pub duration_s: Option<f64>,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            bands: Vec::new(),
            max_ms: 0.0,
            duration_s: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunDetails {
    pub rush_hour: Option<pengvin_core::measurement::rush_hour::Breakdown>,
    pub measurements: Measurements,
    pub shown_fps: Option<f64>,
    pub graph: Graph,
    pub work: Vec<Fact>,
    pub system: Vec<Fact>,
    pub settings: Vec<Fact>,
}

/// A read or parse failure that the page shows instead of a report.
pub fn read(path: &Path) -> Result<RunDetails, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("{}: not a benchmark export: {error}", path.display()))?;
    Ok(parse(&value))
}

/// Reads anything shaped like a benchmark export; missing or malformed parts show as not recorded.
pub fn parse(export: &Value) -> RunDetails {
    let (measurements, graph) = measurements_and_graph(export);
    RunDetails {
        rush_hour: export.pointer("/diagnosis/rush_hour").and_then(|v| serde_json::from_value(v.clone()).ok()),
        measurements,
        shown_fps: shown_fps(&export["shown"]).filter(|_| export["evidence"]["provenance"]["frame_generation"] == true),
        graph,
        work: measured_work(export),
        system: system(export),
        settings: settings(export),
    }
}

fn measured_work(export: &Value) -> Vec<Fact> {
    let Some(segment) = export.pointer("/diagnosis/segments").and_then(Value::as_array)
        .and_then(|segments| segments.iter().find(|segment| segment["segment"] == "measured")) else {
        return Vec::new();
    };
    let Some(samples) = segment["work_samples"].as_u64().filter(|&n| n > 0) else { return Vec::new() };
    let mut facts = vec![Fact { label: en("Frames sampled"), value: super::replay::number(samples) }];
    for (label, key) in [(en("Draw calls"), "draws"), (en("On-demand shader compiles"), "urgent_compiles"), (en("On-demand shader links"), "urgent_links")] {
        if let Some(count) = segment["observed_work"][key].as_u64() {
            facts.push(Fact { label, value: super::replay::number(count) });
        }
    }
    facts
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    at_ns: u64,
    frame_ns: u64,
}

/// The measured window and its valid intervals, from the evidence events.
fn measured(evidence: &Value) -> Option<(u64, u64, Vec<Frame>)> {
    let events = evidence["events"].as_array()?;
    let boundaries = events.iter().filter_map(|event| {
        let segment = <Segment as serde::Deserialize>::deserialize(&event["segment"]).ok()?;
        let started = match event["event"].as_str()? {
            "segment_started" => true,
            "segment_ended" => false,
            _ => return None,
        };
        Some(bench_stats::SegmentBoundary {
            segment,
            at_ns: event["at_ns"].as_u64()?,
            started,
        })
    });
    let window = bench_stats::segment_window(boundaries, Segment::Measured)?;
    let presents = events.iter().filter_map(|event| {
        if event["event"].as_str()? != "present" {
            return None;
        }
        Some((
            bench_stats::Present {
                id: event["present_id"].as_u64()?,
                at_ns: event["at_ns"].as_u64()?,
                accepted: event["outcome"].as_str() == Some("accepted"),
            },
            (),
        ))
    });
    let frames: Vec<Frame> = bench_stats::frame_intervals(presents, window)
        .map(|(interval, ())| Frame {
            at_ns: interval.at_ns,
            frame_ns: interval.frame_ns,
        })
        .collect();
    (!frames.is_empty()).then_some((window.start_ns, window.end_ns, frames))
}

fn measurements_and_graph(export: &Value) -> (Measurements, Graph) {
    if let Some((start_ns, end_ns, frames)) = measured(&export["evidence"]) {
        let sorted = sorted_frame_ns(&frames);
        let Some(summary) = bench_stats::summarize_intervals(sorted.iter().copied()) else {
            return (Measurements::default(), Graph::default());
        };
        let measurements = Measurements {
            intervals: Some(summary.interval_count),
            mean_fps: Some(summary.mean_fps),
            low_1_percent_fps: summary.low_1_percent_fps,
            low_0_1_percent_fps: summary.low_0_1_percent_fps,
            fastest_1_percent_fps: Some(summary.fastest_1_percent_fps),
            min_fps: Some(summary.min_fps()),
            p5_frame_ms: percentile_ms(&sorted, 0.05),
            p50_frame_ms: Some(summary.median_frame_ms),
            p95_frame_ms: percentile_ms(&sorted, 0.95),
            p99_frame_ms: summary.p99_frame_ms,
            max_frame_ms: Some(summary.max_frame_ms),
        };
        let graph = graph(
            &frames,
            start_ns,
            end_ns,
            summary.max_frame_ms,
            measurements.p99_frame_ms,
            measurements.p95_frame_ms,
        );
        return (measurements, graph);
    }
    (
        measurements_from_summary(&export["statistics"]),
        Graph::default(),
    )
}

/// The average with the generated frames counted, from an export's `shown` figures.
pub(super) fn shown_fps(shown: &Value) -> Option<f64> {
    shown["mean_fps"].as_f64().filter(|fps| *fps > 0.0)
}

/// The summary fields an export publishes, for reports whose evidence carries no usable events.
pub(super) fn measurements_from_summary(statistics: &Value) -> Measurements {
    let statistics = statistics.as_object();
    let number = |key: &str| statistics.and_then(|stats| stats.get(key)?.as_f64());
    let max = number("max_frame_ms");
    Measurements {
        intervals: statistics.and_then(|stats| stats.get("interval_count")?.as_u64()),
        mean_fps: number("mean_fps"),
        low_1_percent_fps: number("low_1_percent_fps"),
        low_0_1_percent_fps: number("low_0_1_percent_fps"),
        p50_frame_ms: number("median_frame_ms"),
        p99_frame_ms: number("p99_frame_ms"),
        max_frame_ms: max,
        min_fps: max.filter(|max| *max > 0.0).map(|max| 1_000.0 / max),
        ..Measurements::default()
    }
}

fn sorted_frame_ns(frames: &[Frame]) -> Vec<u64> {
    let mut sorted: Vec<u64> = frames
        .iter()
        .map(|frame| frame.frame_ns)
        .filter(|&ns| ns > 0)
        .collect();
    sorted.sort_unstable();
    sorted
}

/// Nearest-rank percentile of the ascending intervals, with at least twenty values.
fn percentile_ms(sorted: &[u64], share: f64) -> Option<f64> {
    if sorted.len() < PERCENTILE_MINIMUM {
        return None;
    }
    let rank = ((sorted.len() as f64 * share).ceil() as usize).max(1);
    sorted.get(rank - 1).map(|&ns| ns as f64 * 1e-6)
}

/// A column's percentile rank, with the plain minimum and maximum below three values.
fn band_rank(len: usize, share: f64) -> usize {
    (share * len.saturating_sub(1) as f64).floor() as usize
}

pub(super) fn capture_graph(intervals: impl Iterator<Item=(u64,u64)>, max: f64, p99: Option<f64>) -> Graph {
    let frames: Vec<_> = intervals.map(|(at,us)| Frame { at_ns: at.saturating_mul(1000), frame_ns: us.saturating_mul(1000) }).collect();
    let Some((first, last)) = frames.first().zip(frames.last()) else { return Graph::default(); };
    graph(&frames, first.at_ns.saturating_sub(first.frame_ns), last.at_ns, max, p99, None)
}

fn graph(
    frames: &[Frame],
    start_ns: u64,
    end_ns: u64,
    max_frame_ms: f64,
    p99_frame_ms: Option<f64>,
    p95_frame_ms: Option<f64>,
) -> Graph {
    let duration_ns = end_ns.saturating_sub(start_ns);
    let duration_s = (duration_ns > 0).then_some(duration_ns as f64 * 1e-9);
    let max_ms = p99_frame_ms
        .or(p95_frame_ms)
        .filter(|max| max.is_finite() && *max > 0.0)
        .unwrap_or(max_frame_ms)
        * 1.08;
    if duration_ns == 0 || !max_ms.is_finite() || max_ms <= 0.0 {
        return Graph {
            bands: Vec::new(),
            max_ms,
            duration_s,
        };
    }
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); GRAPH_COLUMNS];
    for frame in frames {
        let offset = frame.at_ns.saturating_sub(start_ns).min(duration_ns - 1);
        let column = (offset as u128 * GRAPH_COLUMNS as u128 / duration_ns as u128) as usize;
        buckets[column.min(GRAPH_COLUMNS - 1)].push(frame.frame_ns as f64 * 1e-6);
    }
    let bands = buckets
        .iter()
        .enumerate()
        .filter(|(_, values)| !values.is_empty())
        .map(|(column, values)| {
            let mut values = values.clone();
            values.sort_by(f64::total_cmp);
            let (low, high) = match values.len() {
                1 => (values[0], values[0]),
                2 => (values[0], values[1]),
                len => (values[band_rank(len, 0.05)], values[band_rank(len, 0.95)]),
            };
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let scale = |ms: f64| (ms / max_ms).clamp(0.0, 1.0);
            Band {
                x: (column as f64 + 0.5) / GRAPH_COLUMNS as f64,
                mean: scale(mean),
                low: scale(low),
                high: scale(high),
                peak: (values.last().copied().unwrap_or_default() / max_frame_ms).clamp(0.0, 1.0),
            }
        })
        .collect();
    Graph {
        bands,
        max_ms,
        duration_s,
    }
}

fn system(export: &Value) -> Vec<Fact> {
    let provenance = &export["evidence"]["provenance"];
    let mut facts = vec![
        fact("CPU", provenance["cpu"].as_str()),
        fact("GPU", provenance["gpu"].as_str()),
        fact(en("Driver"), provenance["driver"].as_str()),
    ];
    if provenance["radv_current"] == Value::Bool(false) {
        facts.push(Fact {
            label: en("Driver build"),
            value: en("Not this version's build").into(),
        });
    }
    facts.push(fact(en("Kernel"), provenance["kernel_release"].as_str()));
    facts
}

pub(super) fn upscaler(value: &str) -> String {
    let (family, quality) = value.split_once(':').unwrap_or((value, ""));
    let family = match family {
        "fsr4" => "FSR 4",
        "dlss" => "DLSS Preset M",
        tag if tag.starts_with("dlss_") => pengvin_gpu::external::dlss::Active::ALL.into_iter().find(|p| p.tag() == tag).map_or(tag, |p|p.name()),
        "xess" => "XeSS",
        "fsr3" => "FSR 3.1",
        "title" => en("Built-in TAAU"),
        "off" => en("Native"),
        _ => return value.to_owned(),
    };
    let quality = match quality {
        "native" => en("Native AA"),
        "ultra_quality" => en("Ultra Quality"),
        "quality" => en("Quality"),
        "balanced" => en("Balanced"),
        "performance" => en("Performance"),
        "ultra_performance" => en("Ultra Performance"),
        "" => return said(family, &[]),
        other => other,
    };
    format!("{} {}", said(family, &[]), said(quality, &[]))
}

fn settings(export: &Value) -> Vec<Fact> {
    let provenance = &export["evidence"]["provenance"];
    let extent = |key: &str| {
        provenance[key]
            .as_array()
            .and_then(|extent| Some((extent.first()?.as_u64()?, extent.get(1)?.as_u64()?)))
            .map(|(width, height)| format!("{width} × {height}"))
    };
    let frame_generation = provenance["frame_generation"]
        .as_bool()
        .map(|enabled| if enabled { en("On") } else { en("Off") });
    let shader_object_cache = serde_json::from_value::<pengvin_core::bench_stats::ShaderObjectCache>(
        provenance["shader_object_cache"].clone(),
    ).ok();
    let mut facts = vec![
        Fact {
            label: en("Render"),
            value: extent("render_extent_px").unwrap_or_else(not_recorded),
        },
        Fact {
            label: en("Output"),
            value: extent("output_extent_px").unwrap_or_else(not_recorded),
        },
        fact(en("Upscaler"), provenance["upscaler"].as_str().map(upscaler).as_deref()),
        Fact {
            label: en("Frame generation"),
            value: frame_generation
                .map(String::from)
                .unwrap_or_else(not_recorded),
        },
    ];
    let menu = &export["evidence"]["launch_snapshot"]["menu"]["enabled"];
    if let Some(fov) = menu["fov_scale"].as_f64() {
        facts.push(Fact { label: en("Field of view"), value: format!("{:.0}%", fov * 100.0) });
    }
    if let Some(rows) = menu["fov_degrees"].as_array() {
        let shown: Vec<String> = [en("3rd foot"), en("3rd vehicle"), en("1st foot"), en("1st vehicle")]
            .iter()
            .zip(rows)
            .map(|(name, deg)| match deg.as_u64() {
                Some(0) | None => said(en("{view} default"), &[("view", &said(name, &[]))]),
                Some(d) => format!("{} {d}\u{b0}", said(name, &[])),
            })
            .collect();
        facts.push(Fact { label: en("Field of view"), value: shown.join(", ") });
    }
    if let Some(taa) = menu["taa"].as_i64() {
        facts.push(fact(en("Anti-aliasing"), Some(crate::pengvin_menu::config::taa_mode_name(taa as i32))));
    }
    if let Some(blur) = menu["motion_blur"].as_bool() {
        facts.push(fact(en("Motion blur"), Some(if blur { en("On") } else { en("Off") })));
    }
    if let Some(cache) = shader_object_cache {
        facts.push(Fact {
            label: en("Shader objects"),
            value: said(
                if cache.listed == 0 { en("Cold ({count} listed)") } else { en("Warm ({count} listed)") },
                &[("count", &cache.listed.to_string())],
            ),
        });
        facts.push(fact(en("Shader-object key"), Some(&cache.key)));
    } else if let Some(cache) = provenance["cache"].as_str() {
        let state = match cache {
            "cold" => en("Cold"),
            "warm" => en("Warm"),
            other => other,
        };
        facts.push(fact(en("Driver cache"), Some(state)));
    } else {
        facts.push(fact(en("Shader objects"), None));
    }
    facts
}

fn fact(label: &'static str, value: Option<&str>) -> Fact {
    Fact {
        label,
        value: value
            .filter(|value| !value.is_empty())
            .map(String::from)
            .unwrap_or_else(not_recorded),
    }
}

fn not_recorded() -> String {
    NOT_RECORDED.into()
}

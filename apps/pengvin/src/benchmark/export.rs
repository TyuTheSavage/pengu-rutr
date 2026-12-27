use std::io::Write;
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};

use super::{EventKind, Evidence, HudLevel, PresentOutcome, Report, SCHEMA_VERSION, ShownStatistics, stats};

const REPORT_KEYS: [&str; 8] = [
    "schema_version",
    "evidence",
    "statistics",
    "shown",
    "diagnosis",
    "lows_definition",
    "hud",
    "timing",
];
const SHOWN_STATISTICS_KEYS: [&str; 11] = [
    "interval_count",
    "mean_fps",
    "low_1_percent_fps",
    "low_0_1_percent_fps",
    "median_frame_ms",
    "p99_frame_ms",
    "p999_frame_ms",
    "max_frame_ms",
    "generated_frames",
    "pacing_jitter_ms",
    "pacing_p95_delta_ms",
];
const EVIDENCE_KEYS: [&str; 6] = [
    "run_id",
    "route_hash",
    "clock",
    "provenance",
    "launch_snapshot",
    "events",
];
const PROVENANCE_KEYS: [&str; 15] = [
    "pengvin_revision",
    "pengvin_dirty",
    "title_build_id",
    "cpu",
    "gpu",
    "driver",
    "radv_pin",
    "radv_current",
    "kernel_release",
    "cache",
    "shader_object_cache",
    "render_extent_px",
    "output_extent_px",
    "upscaler",
    "frame_generation",
];
const BEFORE_SCHEMA_5_REPORT_KEYS: [&str; 1] = ["verdict"];
const BEFORE_SCHEMA_5_EVIDENCE_KEYS: [&str; 2] = ["checks", "requirements"];
const BEFORE_SCHEMA_5_STATISTICS_KEYS: [&str; 1] = ["diagnostic"];
const BEFORE_SCHEMA_5_REQUIREMENTS_KEYS: [&str; 2] = ["route_hash", "qualification"];
const BEFORE_SCHEMA_5_QUALIFICATION_KEYS: [&str; 3] = ["status", "geometry_hash", "offline_report_digest"];
const BEFORE_SCHEMA_5_VERDICT_KEYS: [&str; 2] = ["status", "reasons"];
const EVENT_KEYS: [&str; 18] = [
    "seq",
    "at_ns",
    "event",
    "segment",
    "present_id",
    "outcome",
    "ram_bytes",
    "vram_bytes",
    "vram_estimated",
    "card_vram_bytes",
    "lost_events",
    "work",
    "timing",
    "levels",
    "sampler",
    "losses",
    "timestamps_ns",
    "generated_count",
];
const TIMING_KEYS: [&str; 11] = [
    "sim_to_present_ns",
    "cpu_busy_ns", "gpu_busy_ns", "gpu_span_ns", "gfx_busy_ns", "composition_gpu_span_ns",
    "gpu_status", "title_queries_lost", "composition_query_lost",
    "hud_cpu_present_ns", "hud_gpu_compose_ns",
];
const HUD_TIMING_KEYS: [&str; 3] = ["cpu_present_ns", "cpu_sampler_ns", "gpu_compose_ns"];
const HUD_DURATION_KEYS: [&str; 3] = ["total", "p50", "p99"];
const TIMING_SUMMARY_KEYS: [&str; 11] = [
    "sim_to_present_ns",
    "cpu_busy_ns", "gpu_busy_ns", "gpu_span_ns", "gfx_busy_ns", "composition_gpu_span_ns",
    "gpu_incomplete_windows", "gpu_missing_queries", "gpu_no_common_domain",
    "title_queries_lost", "composition_queries_lost",
];
const DURATION_KEYS: [&str; 4] = ["count", "min", "avg", "max"];
const WORK_KEYS: [&str; 4] = ["draws", "urgent_compiles", "urgent_links", "hold_ns"];
const BEFORE_SCHEMA_5_CHECK_KEYS: [&str; 6] = [
    "instruments_off",
    "card_faults",
    "peak_psi_some_avg10",
    "peak_vram_percent",
    "peak_gtt",
    "display_changed",
];
const DIAGNOSIS_KEYS: [&str; 3] = ["segments", "reported_lost_events", "rush_hour"];
const SLICE_KEYS: [&str; 16] = [
    "name",
    "start_s",
    "end_s",
    "intervals",
    "median_fps",
    "mean_fps",
    "low_1_percent_fps",
    "over_50_ms",
    "over_100_ms",
    "worst_frame_ms",
    "worst_at_s",
    "sim_to_present_p50_ms",
    "cpu_busy_mean_ms",
    "gpu_busy_mean_ms",
    "urgent_compiles",
    "urgent_links",
];
const SEGMENT_KEYS: [&str; 8] = [
    "segment",
    "statistics",
    "stutter_count",
    "present_attempts",
    "work_samples",
    "observed_work",
    "worst_frames",
    "timing",
];
const FRAME_KEYS: [&str; 4] = ["present_id", "at_ns", "interval_ns", "work"];
const STATISTICS_KEYS: [&str; 11] = [
    "interval_count",
    "mean_fps",
    "low_1_percent_fps",
    "low_0_1_percent_fps",
    "median_frame_ms",
    "p99_frame_ms",
    "p999_frame_ms",
    "max_frame_ms",
    "sampled_peak_ram_bytes",
    "sampled_peak_vram_bytes",
    "sampled_peak_vram_estimated",
];
const MAX_TEXT: usize = 160;
const NOT_AN_EXPORT: &str = "not a shareable benchmark export";

pub(crate) fn write(report: &Report, destination: &Path) -> Result<(), String> {
    let value = shareable(report)?;
    let mut bytes = serde_json::to_vec_pretty(&value).map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    persist(&bytes, destination)
}

pub(crate) fn copy_saved(source: &Path, run_id: &str, destination: &Path) -> Result<(), String> {
    let bytes = std::fs::read(source).map_err(|error| format!("{}: {error}", source.display()))?;
    validated_export(&bytes, run_id)?;
    if same_file(source, destination) {
        return Err("that is the run's own export file; choose another name".into());
    }
    persist(&bytes, destination).map_err(|error| format!("{}: {error}", destination.display()))
}

fn same_file(source: &Path, destination: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;

    if let (Ok(source), Ok(destination)) = (
        std::fs::canonicalize(source),
        std::fs::canonicalize(destination),
    ) && source == destination
    {
        return true;
    }
    let (Ok(source), Ok(destination)) = (std::fs::metadata(source), std::fs::metadata(destination))
    else {
        return false;
    };
    source.dev() == destination.dev() && source.ino() == destination.ino()
}

fn persist(bytes: &[u8], destination: &Path) -> Result<(), String> {
    crate::policy::ensure_outside_repo(destination).map_err(|error| error.to_string())?;
    let directory = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let written = || -> std::io::Result<()> {
        let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
        temporary.write_all(bytes)?;
        temporary.as_file().sync_all()?;
        // The export is meant to be shared: readable like the old direct write, not owner-only.
        use std::os::unix::fs::PermissionsExt;
        temporary
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o644))?;
        temporary.persist(destination).map_err(|error| error.error)?;
        Ok(())
    };
    written().map_err(|error| error.to_string())
}

/// Confirms `bytes` is the shareable export of `run_id`, not a session or settings snapshot that
/// happens to sit in the benchmark folder. The version and the run the evidence belongs to must
/// match, and the document must carry only what the shareable export may publish.
fn validated_export(bytes: &[u8], run_id: &str) -> Result<(), String> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("{NOT_AN_EXPORT}: {error}"))?;
    let report = value.as_object().ok_or_else(|| NOT_AN_EXPORT.to_owned())?;
    let version = report.get("schema_version").and_then(Value::as_u64);
    let evidence_run = report
        .get("evidence")
        .and_then(Value::as_object)
        .and_then(|evidence| evidence.get("run_id"))
        .and_then(Value::as_str);
    let Some(version) = version.filter(|_| evidence_run == Some(run_id)) else {
        return Err(NOT_AN_EXPORT.to_owned());
    };
    check_allowlist(&value, version < u64::from(SCHEMA_VERSION)).map_err(|error| format!("{NOT_AN_EXPORT}: {error}"))?;
    check_text(&value).map_err(|error| format!("{NOT_AN_EXPORT}: {error}"))?;
    Ok(())
}

/// The versioned object, checked against the shareable allowlist before it leaves the process.
fn shareable(report: &Report) -> Result<Value, String> {
    if report.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "schema version {} is not {SCHEMA_VERSION}",
            report.schema_version
        ));
    }
    if report
        .evidence
        .launch_snapshot
        .as_ref()
        .is_some_and(|snapshot| {
            !snapshot.belongs_to(&report.evidence.run_id) || !snapshot.is_shareable()
        })
    {
        return Err("invalid benchmark launch snapshot".into());
    }
    let value = serde_json::to_value(Shareable {
        report,
        lows_definition: pengvin_core::bench_stats::LOWS_DEFINITION,
        hud: Hud {
            levels: report.evidence.hud_run().map_or(&[][..], |(levels, _)| levels),
            overhead_included: true,
        },
        timing: ReportTiming {
            hud: hud_timing(&report.evidence),
        },
        shown: stats::summarize_shown(&report.evidence),
        diagnosis: stats::diagnose(&report.evidence),
    })
    .map_err(|error| error.to_string())?;
    check_allowlist(&value, false)?;
    check_text(&value)?;
    Ok(value)
}

#[derive(Serialize)]
struct Shareable<'a> {
    #[serde(flatten)]
    report: &'a Report,
    lows_definition: &'static str,
    hud: Hud<'a>,
    timing: ReportTiming,
    #[serde(skip_serializing_if = "Option::is_none")]
    shown: Option<ShownStatistics>,
    diagnosis: stats::Diagnosis,
}

#[derive(Serialize)]
struct Hud<'a> {
    levels: &'a [HudLevel],
    overhead_included: bool,
}

#[derive(Serialize)]
struct ReportTiming {
    hud: HudTiming,
}

#[derive(Serialize, Default)]
struct HudTiming {
    cpu_present_ns: Option<HudDuration>,
    cpu_sampler_ns: Option<HudDuration>,
    gpu_compose_ns: Option<HudDuration>,
}

#[derive(Serialize)]
struct HudDuration {
    total: u64,
    p50: u64,
    p99: u64,
}

impl HudDuration {
    fn summarize(mut values: Vec<u64>) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        values.sort_unstable();
        Some(Self {
            total: values.iter().try_fold(0u64, |sum, &value| sum.checked_add(value))?,
            p50: stats::nearest_rank(&values, 50),
            p99: stats::nearest_rank(&values, 99),
        })
    }
}

fn hud_timing(evidence: &Evidence) -> HudTiming {
    let Some(window) = stats::measured_window(evidence) else {
        return HudTiming::default();
    };
    let Some((levels, sampler)) = evidence.hud_run() else {
        return HudTiming::default();
    };
    if !levels.first().is_some_and(|level| level.at_ns == window.start_ns)
        || levels.windows(2).any(|pair| pair[0].at_ns > pair[1].at_ns || pair[1].at_ns >= window.end_ns)
    {
        return HudTiming::default();
    }
    let mut frames: Vec<_> = evidence.events.iter().filter_map(|event| match event.kind {
        EventKind::Present { outcome: PresentOutcome::Accepted, timing, .. }
            if window.contains(event.at_ns.0) => Some((event.at_ns.0, timing)),
        _ => None,
    }).collect();
    frames.sort_unstable_by_key(|(at, _)| *at);
    let present = frames.iter().map(|(_, timing)| timing.hud_cpu_present_ns)
        .collect::<Option<Vec<_>>>().and_then(HudDuration::summarize);
    let gpu = frames.iter().map(|(_, timing)| timing.hud_gpu_compose_ns)
        .collect::<Option<Vec<_>>>().and_then(HudDuration::summarize);
    let sampler = sampler
        .filter(|samples| !frames.is_empty() && (!samples.is_empty() || gpu.as_ref().is_some_and(|gpu| gpu.total == 0)))
        .and_then(|samples| {
            let mut buckets = vec![0u64; frames.len()];
            for sample in samples {
                if sample.start_ns < window.start_ns || sample.end_ns > window.end_ns || sample.start_ns >= sample.end_ns {
                    return None;
                }
                let index = frames.partition_point(|(at, _)| *at < sample.end_ns).min(buckets.len() - 1);
                buckets[index] = buckets[index].checked_add(sample.end_ns - sample.start_ns)?;
            }
            HudDuration::summarize(buckets)
        });
    HudTiming { cpu_present_ns: present, cpu_sampler_ns: sampler, gpu_compose_ns: gpu }
}

fn check_allowlist(value: &Value, before_schema_5: bool) -> Result<(), String> {
    let report = object(value, "the report")?;
    let or_older = |keys: &[&'static str], older: &[&'static str]| {
        let mut keys = keys.to_vec();
        if before_schema_5 {
            keys.extend_from_slice(older);
        }
        keys
    };
    allowed(report, &or_older(&REPORT_KEYS, &BEFORE_SCHEMA_5_REPORT_KEYS), "the report")?;
    let statistics_keys = or_older(&STATISTICS_KEYS, &BEFORE_SCHEMA_5_STATISTICS_KEYS);
    let hud = object(member(report, "hud")?, "hud")?;
    allowed(hud, &["levels", "overhead_included"], "hud")?;
    allow_array_entries(hud, "levels", &["at_ns", "level"])?;
    let timing = object(member(report, "timing")?, "timing")?;
    allowed(timing, &["hud"], "timing")?;
    let hud_timing = object(member(timing, "hud")?, "HUD timing")?;
    allowed(hud_timing, &HUD_TIMING_KEYS, "HUD timing")?;
    for metric in HUD_TIMING_KEYS {
        allow_optional(hud_timing, metric, &HUD_DURATION_KEYS)?;
    }
    let evidence = object(member(report, "evidence")?, "evidence")?;
    allowed(evidence, &or_older(&EVIDENCE_KEYS, &BEFORE_SCHEMA_5_EVIDENCE_KEYS), "evidence")?;
    let provenance = object(member(evidence, "provenance")?, "provenance")?;
    allowed(provenance, &PROVENANCE_KEYS, "provenance")?;
    allow_optional(provenance, "shader_object_cache", &["key", "listed"])?;
    if let Some(cache) = provenance.get("shader_object_cache").and_then(Value::as_object) {
        let key = cache.get("key").and_then(Value::as_str);
        // The store names its own directory (`v2-<hash>` today); a later version bump renames it.
        if !key.is_some_and(|key| {
            (1..=64).contains(&key.len())
                && key.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'z' | b'-'))
        }) || cache.get("listed").and_then(Value::as_u64).is_none()
        {
            return Err("invalid shader-object cache observation".into());
        }
    }
    allow_optional(evidence, "checks", &BEFORE_SCHEMA_5_CHECK_KEYS)?;
    if let Some(checks) = evidence.get("checks").and_then(Value::as_object) {
        allow_optional(checks, "peak_gtt", &["status", "percent"])?;
    }
    allow_optional(evidence, "requirements", &BEFORE_SCHEMA_5_REQUIREMENTS_KEYS)?;
    if let Some(requirements) = evidence.get("requirements").and_then(Value::as_object) {
        allow_optional(requirements, "qualification", &BEFORE_SCHEMA_5_QUALIFICATION_KEYS)?;
    }
    allow_optional(report, "verdict", &BEFORE_SCHEMA_5_VERDICT_KEYS)?;
    let events = member(evidence, "events")?
        .as_array()
        .ok_or_else(|| "evidence events are not a list".to_owned())?;
    for event in events {
        let event = object(event, "an event")?;
        allowed(event, &EVENT_KEYS, "an event")?;
        allow_optional(event, "work", &WORK_KEYS)?;
        allow_optional(event, "timing", &TIMING_KEYS)?;
        allow_array_entries(event, "levels", &["at_ns", "level"])?;
        allow_array_entries(event, "sampler", &["start_ns", "end_ns"])?;
        allow_array_entries(event, "losses", &["start_ns", "end_ns"])?;
    }
    let diagnosis = object(member(report, "diagnosis")?, "diagnosis")?;
    allowed(diagnosis, &DIAGNOSIS_KEYS, "diagnosis")?;
    if let Some(rush) = diagnosis.get("rush_hour") {
        let rush = object(rush, "rush hour")?;
        allowed(
            rush,
            &["peak_vram_bytes", "total", "scenes", "first_pass"],
            "rush hour",
        )?;
        let scenes = member(rush, "scenes")?
            .as_array()
            .ok_or_else(|| "missing scenes".to_owned())?;
        for slice in scenes
            .iter()
            .chain([member(rush, "total")?])
            .chain(rush.get("first_pass"))
        {
            allowed(object(slice, "scene")?, &SLICE_KEYS, "scene")?;
        }
    }
    let segments = member(diagnosis, "segments")?
        .as_array()
        .ok_or_else(|| "diagnosis segments are not a list".to_owned())?;
    for segment in segments {
        let segment = object(segment, "a segment diagnosis")?;
        allowed(segment, &SEGMENT_KEYS, "a segment diagnosis")?;
        check_statistics(segment, &statistics_keys)?;
        allow_optional(segment, "timing", &TIMING_SUMMARY_KEYS)?;
        if let Some(timing) = segment.get("timing").and_then(Value::as_object) {
            for metric in &TIMING_SUMMARY_KEYS[..6] {
                allow_optional(timing, metric, &DURATION_KEYS)?;
            }
        }
        allow_optional(segment, "observed_work", &WORK_KEYS)?;
        let frames = member(segment, "worst_frames")?
            .as_array()
            .ok_or_else(|| "worst frames are not a list".to_owned())?;
        for frame in frames {
            let frame = object(frame, "a worst frame")?;
            allowed(frame, &FRAME_KEYS, "a worst frame")?;
            allow_optional(frame, "work", &WORK_KEYS)?;
        }
    }
    allow_optional(report, "shown", &SHOWN_STATISTICS_KEYS)?;
    check_statistics(report, &statistics_keys)
}

fn allow_array_entries(parent: &Map<String, Value>, key: &str, keys: &[&str]) -> Result<(), String> {
    if let Some(value) = parent.get(key).filter(|value| !value.is_null()) {
        let entries = value.as_array().ok_or_else(|| format!("{key} is not a list"))?;
        for entry in entries {
            allowed(object(entry, key)?, keys, key)?;
        }
    }
    Ok(())
}

fn allow_optional(parent: &Map<String, Value>, key: &str, keys: &[&str]) -> Result<(), String> {
    if let Some(value) = parent.get(key).filter(|value| !value.is_null()) {
        allowed(object(value, key)?, keys, key)?;
    }
    Ok(())
}

fn check_statistics(parent: &Map<String, Value>, keys: &[&str]) -> Result<(), String> {
    if let Some(statistics) = parent.get("statistics").filter(|value| !value.is_null()) {
        let statistics = object(statistics, "statistics")?;
        allowed(statistics, keys, "statistics")?;
        for key in ["mean_fps", "median_frame_ms", "max_frame_ms"] {
            number(statistics, key)?;
        }
        for key in [
            "low_1_percent_fps",
            "low_0_1_percent_fps",
            "p99_frame_ms",
            "p999_frame_ms",
        ] {
            if statistics.get(key).is_some_and(|value| !value.is_null()) {
                number(statistics, key)?;
            }
        }
    }
    Ok(())
}

fn object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{what} is not an object"))
}

fn member<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value, String> {
    object
        .get(key)
        .ok_or_else(|| format!("{key} is missing"))
}

fn allowed(object: &Map<String, Value>, allowlist: &[&str], what: &str) -> Result<(), String> {
    match object.keys().find(|key| !allowlist.contains(&key.as_str())) {
        Some(key) => Err(format!(
            "{what} carries {key}, which is not in the shareable allowlist"
        )),
        None => Ok(()),
    }
}

fn number(object: &Map<String, Value>, key: &str) -> Result<(), String> {
    member(object, key)?
        .is_number()
        .then_some(())
        .ok_or_else(|| format!("statistics {key} is not a finite number"))
}

fn check_text(value: &Value) -> Result<(), String> {
    match value {
        Value::String(text) if !shareable_text(text, MAX_TEXT) => {
            Err("a string in the report would carry a path or nonprintable text".to_owned())
        }
        Value::Array(items) => items.iter().try_for_each(check_text),
        Value::Object(map) => map.values().try_for_each(check_text),
        _ => Ok(()),
    }
}

pub(super) fn shareable_text(text: &str, limit: usize) -> bool {
    !text.is_empty()
        && text.len() <= limit
        && text.chars().all(|c| c.is_ascii_graphic() || c == ' ')
        && !text.contains(['/', '\\', '~', '@'])
}

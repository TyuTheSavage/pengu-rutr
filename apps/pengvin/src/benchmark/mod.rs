pub(crate) mod cli;
pub(crate) mod export;
pub(crate) mod matrix;
pub(crate) mod provenance;
pub(crate) mod round;

use pengvin_core::bench_stats::ShaderObjectCache;
pub use pengvin_core::measurement::benchmark::Segment;
pub(crate) mod stats;
pub(crate) mod tuning;

use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 5;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RunId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RouteHash(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PresentId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MonotonicNs(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Clock {
    Monotonic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlushOutcome {
    Complete,
    Incomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcome {
    Completed,
    Interrupted,
    TitleFailed,
    DeviceLost,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub seq: u64,
    pub at_ns: MonotonicNs,
    #[serde(flatten)]
    pub kind: EventKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum EventKind {
    SegmentStarted {
        segment: Segment,
    },
    SegmentEnded {
        segment: Segment,
    },
    Present {
        present_id: PresentId,
        outcome: PresentOutcome,
        work: Option<PresentWork>,
        #[serde(default)]
        timing: PresentTiming,
    },
    Resources {
        ram_bytes: Option<u64>,
        vram_bytes: Option<u64>,
        /// `vram_bytes` is Vulkan's estimate: the card's kernel driver does not say.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        vram_estimated: bool,
        /// What every program together uses on the card, where the title's own card file says so (NVK).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        card_vram_bytes: Option<u64>,
    },
    HudRun {
        levels: Vec<HudLevel>,
        sampler: Option<Vec<HudSamplerSpan>>,
    },
    FocusRun {
        losses: Vec<FocusLoss>,
    },
    ShownRun {
        timestamps_ns: Vec<u64>,
        generated_count: Option<u64>,
    },
    CameraRetaken,
    RouteAborted,
    RunEnded {
        outcome: RunOutcome,
    },
    Flush {
        outcome: FlushOutcome,
        lost_events: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusLoss {
    pub start_ns: MonotonicNs,
    pub end_ns: MonotonicNs,
}

impl FocusLoss {
    pub(crate) fn clip(self, window: stats::Window) -> Option<Self> {
        let start_ns = self.start_ns.max(MonotonicNs(window.start_ns));
        let end_ns = self.end_ns.min(MonotonicNs(window.end_ns));
        (start_ns < end_ns).then_some(Self { start_ns, end_ns })
    }
}

pub use pengvin_core::measurement::{GpuTimingStatus, PresentOutcome, PresentTiming, PresentWork};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudLevel {
    pub at_ns: u64,
    pub level: pengvin_core::hud::Level,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudSamplerSpan {
    pub start_ns: u64,
    pub end_ns: u64,
}

pub(crate) fn measured_hud_levels(
    changes: &[(u64, pengvin_core::hud::Level)],
    start: u64,
    end: u64,
) -> Vec<HudLevel> {
    let Some((_, level)) = changes.iter().rev().find(|(at, _)| *at <= start) else {
        return Vec::new();
    };
    let mut levels = vec![HudLevel { at_ns: start, level: *level }];
    levels.extend(changes.iter().filter(|(at, _)| (start < *at) && (*at < end))
        .map(|&(at_ns, level)| HudLevel { at_ns, level }));
    levels
}

impl Evidence {
    fn hud_run(&self) -> Option<(&[HudLevel], Option<&[HudSamplerSpan]>)> {
        let mut runs = self.events.iter().filter_map(|event| match &event.kind {
            EventKind::HudRun { levels, sampler } => Some((levels.as_slice(), sampler.as_deref())),
            _ => None,
        });
        let run = runs.next()?;
        runs.next().is_none().then_some(run)
    }
}

impl From<pengvin_gpu::frame::PresentSample> for Event {
    fn from(sample: pengvin_gpu::frame::PresentSample) -> Self {
        Self {
            seq: sample.seq,
            at_ns: MonotonicNs(sample.at_ns),
            kind: EventKind::Present {
                present_id: PresentId(sample.present_id),
                outcome: sample.outcome,
                work: Some(sample.work()),
                timing: sample.timing,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheState {
    Cold,
    Warm,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub pengvin_revision: Option<String>,
    pub pengvin_dirty: Option<bool>,
    pub title_build_id: Option<String>,
    pub cpu: Option<String>,
    pub gpu: Option<String>,
    pub driver: Option<String>,
    /// The Mesa commit and patch setup built the title's RADV from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radv_pin: Option<String>,
    /// Whether that build is the one this PengVIn's setup makes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radv_current: Option<bool>,
    pub kernel_release: Option<String>,
    pub cache: Option<CacheState>,
    pub shader_object_cache: Option<ShaderObjectCache>,
    pub render_extent_px: Option<[u32; 2]>,
    pub output_extent_px: Option<[u32; 2]>,
    pub upscaler: Option<String>,
    pub frame_generation: Option<bool>,
}

impl Provenance {
    pub(crate) fn record_shader_object_cache(&mut self, cache: Option<ShaderObjectCache>) {
        self.cache = cache.as_ref().map(shader_object_cache_state);
        self.shader_object_cache = cache;
    }

    /// Replaces the requested display values with the ones the title reported
    /// applying. An empty upscaler report means the title reported none: the
    /// requested fallback stays, per `contract/benchmark.md`.
    pub(crate) fn record_display(
        &mut self,
        output: [u32; 2],
        render: [u32; 2],
        upscaler: String,
        frame_generation: bool,
    ) {
        self.output_extent_px = Some(output);
        self.render_extent_px = Some(render);
        if !upscaler.is_empty() {
            self.upscaler = Some(upscaler);
        }
        self.frame_generation = Some(frame_generation);
    }
}

fn shader_object_cache_state(cache: &ShaderObjectCache) -> CacheState {
    if cache.listed == 0 { CacheState::Cold } else { CacheState::Warm }
}

pub(crate) fn shader_object_cache_label(cache: &ShaderObjectCache) -> String {
    let state = match shader_object_cache_state(cache) {
        CacheState::Cold => "Cold",
        CacheState::Warm => "Warm",
    };
    format!("{state} ({} listed)", cache.listed)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub run_id: RunId,
    pub route_hash: Option<RouteHash>,
    pub clock: Clock,
    pub provenance: Provenance,
    pub launch_snapshot: Option<provenance::LaunchSnapshot>,
    pub events: Vec<Event>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Statistics {
    pub interval_count: u64,
    pub mean_fps: f64,
    pub low_1_percent_fps: Option<f64>,
    pub low_0_1_percent_fps: Option<f64>,
    pub median_frame_ms: f64,
    pub p99_frame_ms: Option<f64>,
    pub p999_frame_ms: Option<f64>,
    pub max_frame_ms: f64,
    pub sampled_peak_ram_bytes: Option<u64>,
    pub sampled_peak_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sampled_peak_vram_estimated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShownStatistics {
    pub interval_count: u64,
    pub mean_fps: f64,
    pub low_1_percent_fps: Option<f64>,
    pub low_0_1_percent_fps: Option<f64>,
    pub median_frame_ms: f64,
    pub p99_frame_ms: Option<f64>,
    pub p999_frame_ms: Option<f64>,
    pub max_frame_ms: f64,
    pub generated_frames: Option<u64>,
    pub pacing_jitter_ms: f64,
    pub pacing_p95_delta_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub schema_version: u32,
    pub evidence: Evidence,
    pub statistics: Option<Statistics>,
}

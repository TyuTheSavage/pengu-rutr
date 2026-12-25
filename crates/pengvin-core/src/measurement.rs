use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;

pub mod benchmark;
pub mod instruments;
pub mod rush_hour;
pub mod scene;
pub mod view;
pub use instruments::{Instruments, Readings, metric, parameter};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: u32,
    pub first: bool,
    pub task: Task,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruments: Option<Instruments>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Task {
    Identify,
    Probe {
        compute: Option<u32>,
    },
    Prepare,
    Measure {
        diagnostics: bool,
    },
    Gameplay {
        route: Route,
        diagnostics: bool,
        gpu: bool,
        shaders: Vec<u32>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    RushHour,
    Downtown,
    Stability,
    Spin,
    Aim,
    Flight,
    Visual,
    Tour,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    pub revision: String,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event<B = Box<Batch>> {
    Readings {
        data: Readings,
    },
    Probe {
        hash: Option<String>,
        micros: u64,
        peak_ram: u64,
        cached: bool,
    },
    ShaderKey {
        digest: String,
    },
    Prepared {
        ready: bool,
        reused: bool,
        peak_ram: u64,
    },
    Shaders(Progress),
    Refused {
        kind: String,
        code: u8,
        message: String,
    },
    Phase {
        phase: String,
        state: String,
    },
    RouteProgress {
        permille: u32,
    },
    View(view::View),
    RouteMarker {
        at_us: u64,
    },
    Dwell {
        entering: bool,
        at_us: u64,
    },
    SegmentStarted {
        at_ns: u64,
        segment: benchmark::Segment,
    },
    SegmentEnded {
        at_ns: u64,
        segment: benchmark::Segment,
    },
    Present {
        at_ns: u64,
        present_id: u64,
        outcome: PresentOutcome,
        work: Option<PresentWork>,
        timing: PresentTiming,
    },
    Resources {
        at_ns: u64,
        ram_bytes: Option<u64>,
        vram_bytes: Option<u64>,
    },
    Dispatches {
        rows: Vec<[u64; 6]>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        paths: Vec<ComputePath>,
    },
    Samples {
        batch: B,
    },
    Picture {
        source: [u32; 2],
    },
    Pixels {
        rgb_320x180: String,
    },
    #[serde(alias = "scene")]
    Bench {
        result: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        why: Option<String>,
    },
    #[serde(alias = "run_ended")]
    Ended {
        code: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cause: Option<String>,
        #[serde(alias = "status")]
        outcome: String,
    },
    Flush {
        lost_events: u64,
    },
    #[serde(other)]
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputePath {
    Native,
    Translated,
    Merged,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct System {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owners: Option<[[Option<u64>; 2]; 8]>,
    #[serde(default)]
    pub swap_bytes: Option<u64>,
    #[serde(default)]
    pub device_budget: Option<(u64, u64)>,
    pub console: String,
    pub affinity: String,
    pub gpu: String,
    pub driver_id: Option<u32>,
    pub driver_version: Option<u32>,
    pub gpu_percent: Option<u64>,
    pub gpu_mhz: Option<u64>,
    pub gpu_celsius: Option<u64>,
    pub gpu_watts: Option<u64>,
    pub vram_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub gtt_mib: Option<u64>,
    pub process_vram_mib: Option<u64>,
    pub process_gtt_mib: Option<u64>,
    pub evicted_mib: Option<u64>,
    pub vram_budget_percent: Option<f64>,
    pub rss_mib: Option<u64>,
    pub memory_stall_percent: Option<f64>,
    pub disk_read_bytes: Option<u64>,
    pub cpu_percent: Option<f32>,
    pub busiest_threads: Vec<(String, f32)>,
    pub stream_buffers_mib: Option<u64>,
    pub texture_used_mib: Option<u64>,
    pub texture_fragmented_mib: Option<u64>,
    pub texture_empty_mib: Option<u64>,
    pub pager_mib: u64,
    pub pager_upload_bytes: u64,
    pub pager_cpu_bytes: u64,
    pub pager_budget_skips: u64,
    pub output: [u32; 2],
    pub render: [u32; 2],
    pub hdr: bool,
    pub vsync: bool,
    pub interval_us: u64,
    pub frame_start: String,
    pub upscaler: Option<String>,
    pub frame_generation: Option<String>,
    pub overlay: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Batch {
    pub at_us: u64,
    pub trigger_us: Option<u64>,
    pub complete: bool,
    pub frames: Vec<Frame>,
    pub gpu: Vec<Gpu>,
    pub system: Option<System>,
    pub dropped: u64,
    pub missing_gpu: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_ns: Option<u64>,
    #[serde(default)]
    pub output: [u32; 2],
    pub at_us: u64,
    pub generated: u64,
    pub confirmed: u64,
    pub timing: Option<Timing>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    pub sim_cpu_us: u32,
    pub sim_to_present_us: u32,
    pub queue_us: u32,
    pub display_wait_us: u32,
    pub flip_wait_us: u32,
    pub fence_us: u32,
    pub acquire_us: u32,
    pub present_us: u32,
    pub limiter_us: u32,
    pub anti_lag_us: u32,
    pub urgent_compiles: u32,
    pub urgent_links: u32,
    pub draws: u32,
    pub feed_host_us: Option<u32>,
    pub dispatch_x_calls: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    GraphicsBatch,
    ComputeBatch,
    Composition,
    Pacer,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub at_us: u64,
    pub stage: Stage,
    pub duration_us: u32,
    pub queue_delay_us: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresentOutcome {
    Accepted,
    Rejected,
    NoSurface,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresentWork {
    pub draws: u64,
    pub urgent_compiles: u64,
    pub urgent_links: u64,
    pub hold_ns: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresentTiming {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sim_to_present_ns: Option<u64>,
    pub cpu_busy_ns: Option<u64>,
    pub gpu_busy_ns: Option<u64>,
    pub gpu_span_ns: Option<u64>,
    pub gfx_busy_ns: Option<u64>,
    pub gpu_status: GpuTimingStatus,
    pub title_queries_lost: u64,
    pub composition_gpu_span_ns: Option<u64>,
    pub composition_query_lost: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hud_cpu_present_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hud_gpu_compose_ns: Option<u64>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTimingStatus {
    Measured,
    #[default]
    IncompleteWindow,
    MissingQuery,
    NoCommonDomain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub compiled: u64,
    pub cached: u64,
    pub failed: u64,
    pub seconds: u64,
    #[serde(default)]
    pub work_done: u64,
    #[serde(default)]
    pub work_total: u64,
    #[serde(default)]
    pub recovered: u64,
    #[serde(default)]
    pub skipped: u64,
}

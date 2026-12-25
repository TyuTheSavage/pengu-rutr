pub mod bins;
#[cfg(target_os = "linux")]
pub mod shared;
#[cfg(target_os = "linux")]
pub mod title;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const WINDOW_SECS: u32 = 10;
pub const MINUTE_SECS: u32 = 60;
pub const WINDOWS_KEPT: usize = 360;
pub const MINUTES_KEPT: usize = 720;
pub const MINUTES_HEAD: usize = 60;
pub const CHANGES_KEPT: usize = 32;
pub const EPOCHS_KEPT: usize = 16;
pub const INCIDENTS_KEPT: usize = 12;
pub const STALLS_KEPT: usize = 4;
pub const CLIP_FRAMES: usize = 6000;
pub const CLIP_BEFORE_MS: u32 = 15_000;
pub const CLIP_AFTER_MS: u32 = 5_000;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Performance {
    pub secs: u32,
    pub lows: Lows,
    pub gameplay: Gameplay,
    pub phases: Vec<PhaseTotal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<Settings>,
    pub changes: Vec<Change>,
    pub changes_dropped: u32,
    pub epochs: Vec<Epoch>,
    pub epochs_dropped: u32,
    pub windows: Vec<Window>,
    pub minutes: Vec<Minute>,
    pub minutes_dropped: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trend: Option<Trend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub periodic: Option<Periodic>,
    pub incidents: Vec<Incident>,
    pub incidents_dropped: u32,
    pub stalls: Vec<Stall>,
    pub losses: Losses,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Lows {
    #[default]
    WorstFrameTimeMeanV1,
}

#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Startup,
    Menu,
    Loading,
    Cutscene,
    Gameplay,
    Unfocused,
    Benchmark,
    #[default]
    Unknown,
}

impl Phase {
    pub const ALL: [Self; 8] = [
        Self::Startup,
        Self::Menu,
        Self::Loading,
        Self::Cutscene,
        Self::Gameplay,
        Self::Unfocused,
        Self::Benchmark,
        Self::Unknown,
    ];
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gameplay {
    pub secs: u32,
    pub frames: Frames,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_fps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displayed_fps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency: Option<Latency>,
    pub held_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<u32>,
    pub hitches: Hitches,
    pub compiles: u32,
    pub links: u32,
    pub settings_changed: bool,
    pub distribution: Vec<Bin>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Frames {
    pub count: u64,
    pub fps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_01: Option<f64>,
    pub p50_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p999_ms: Option<f64>,
    pub max_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Latency {
    pub frames: u64,
    pub mean_ms: f64,
    pub max_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Hitches {
    pub count: u32,
    pub severe: u32,
    pub over_100_ms: u32,
    pub over_250_ms: u32,
    pub over_1_s: u32,
    pub total_ms: u64,
    pub worst_ms: f64,
}

impl Hitches {
    pub fn add(&mut self, other: &Self) {
        self.count += other.count;
        self.severe += other.severe;
        self.over_100_ms += other.over_100_ms;
        self.over_250_ms += other.over_250_ms;
        self.over_1_s += other.over_1_s;
        self.total_ms += other.total_ms;
        self.worst_ms = self.worst_ms.max(other.worst_ms);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Bin {
    pub bin: u16,
    pub frames: u32,
    pub us: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PhaseTotal {
    pub phase: Phase,
    pub ms: u64,
    pub frames: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Upscaler {
    #[default]
    Native,
    Dlss,
    Fsr3,
    Fsr4,
    Xess,
    BuiltIn,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FrameGeneration {
    #[default]
    Off,
    Fsr,
    DlssLite,
    DlssFull,
    Xefg,
    ApexNr,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FrameStart {
    Off,
    #[default]
    PresentTimed,
    GpuTimed,
    GpuWait,
    AntiLag,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RayTracing {
    #[default]
    On,
    Off,
    Custom,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HdrMode {
    #[default]
    Auto,
    Off,
    On,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub output: [u32; 2],
    pub fullscreen: bool,
    pub vsync: bool,
    pub hdr: HdrMode,
    pub frame_limit_mhz: u32,
    pub upscaler: Upscaler,
    pub upscaler_quality: u8,
    pub frame_generation: FrameGeneration,
    pub multiplier: u8,
    pub frame_start: FrameStart,
    pub ray_tracing: RayTracing,
    pub ray_traced_parts: u8,
    pub anti_aliasing: u8,
    pub texture_detail: u8,
    pub small_objects: u8,
    pub lod_scale: f32,
    pub grass_lod: f32,
    pub motion_blur: bool,
    pub depth_of_field: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub at_ms: u32,
    pub phase: Phase,
    pub steps: u16,
    pub before: Settings,
    pub after: Settings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub was: Option<Frames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<Frames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_was: Option<Memory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_now: Option<Memory>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Epoch {
    pub id: u16,
    pub at_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<Settings>,
    pub gameplay_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<Frames>,
    pub hitches: Hitches,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub at: u32,
    pub gameplay_ms: u32,
    pub frames: u32,
    pub fps: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_1: Option<f32>,
    pub p50_ms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_ms: Option<f32>,
    pub max_ms: f32,
    pub generated: u32,
    pub displayed: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f32>,
    pub held_ms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<u32>,
    pub hitches: u16,
    pub severe: u16,
    pub hitch_ms: u32,
    pub compiles: u16,
    pub links: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Minute {
    pub at: u32,
    pub epoch: u16,
    pub gameplay_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<Frames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_fps: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displayed_fps: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f32>,
    pub held_ms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<u32>,
    pub hitches: u16,
    pub severe: u16,
    pub hitch_ms: u32,
    pub compiles: u16,
    pub links: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<Memory>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub at: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rss_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_percent: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_stall_percent: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub major_faults: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_percent: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_total_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gtt_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gtt_total_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evicted_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pager_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pager_skips: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Trend {
    pub epoch: u16,
    pub minutes: u16,
    pub hours: f32,
    pub early_fps: f32,
    pub late_fps: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_low_1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub late_low_1: Option<f32>,
    pub early_hitches_per_hour: f32,
    pub late_hitches_per_hour: f32,
    pub fps_per_hour: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_1_per_hour: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rss_mib_per_hour: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_mib_per_hour: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib_per_hour: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gtt_mib_per_hour: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evicted_mib_per_hour: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Periodic {
    pub period_ms: u32,
    pub events: u32,
    pub matched: u32,
    pub confidence: Confidence,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    #[default]
    Low,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IncidentKind {
    #[default]
    Hitch,
    Drop,
    MemoryPressure,
    VideoMemoryPressure,
    Marked,
    End,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Incident {
    pub kind: IncidentKind,
    pub at_ms: u32,
    pub phase: Phase,
    pub epoch: u16,
    pub events: u32,
    pub worst_ms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fps: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_fps: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_secs: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<Clip>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<Window>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memory: Vec<Memory>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clues: Vec<Clue>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub start_ms: u32,
    pub trigger: u32,
    pub frame_us: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latency_us: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub work: Vec<ClipWork>,
    pub phases: Vec<ClipPhase>,
    pub lost: u32,
    pub truncated: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClipWork {
    pub frame: u32,
    pub compiles: u8,
    pub links: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClipPhase {
    pub frame: u32,
    pub phase: Phase,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ClueKind {
    #[default]
    ShaderCompile,
    PipelineLink,
    MemoryStall,
    IoStall,
    MajorFaults,
    VideoMemoryEviction,
    SettingsChange,
    PhaseChange,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Clue {
    pub kind: ClueKind,
    pub matched: u32,
    pub of: u32,
    pub confidence: Confidence,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Subsystem {
    #[default]
    Present,
    Fence,
    Acquire,
    Simulation,
    Queue,
    Input,
    Script,
}

impl Subsystem {
    pub const ALL: [Self; 7] = [
        Self::Present,
        Self::Fence,
        Self::Acquire,
        Self::Simulation,
        Self::Queue,
        Self::Input,
        Self::Script,
    ];

    pub fn waits_on_gpu(self) -> bool {
        matches!(self, Self::Present | Self::Fence | Self::Acquire)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    pub subsystem: Subsystem,
    pub count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_ms: Option<u32>,
    pub waiting: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stall {
    pub at_ms: u32,
    pub ms: u32,
    pub phase: Phase,
    pub gpu: bool,
    pub recovered: bool,
    pub progress: Vec<Progress>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Losses {
    pub frames: u64,
    pub gaps: u32,
    pub samples: u32,
}

pub fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

pub fn round32(value: f64, digits: i32) -> f32 {
    round(value, digits) as f32
}

pub fn confidence(matched: u32, of: u32) -> Confidence {
    if of >= 5 && matched * 5 >= of * 4 {
        Confidence::High
    } else if of >= 2 && matched * 2 >= of {
        Confidence::Medium
    } else {
        Confidence::Low
    }
}

pub mod crash;
pub mod gpu;
pub mod perf;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SCHEMA: u16 = 1;
pub const MAX_FILES: usize = 16;
pub const FILE_BYTES: usize = 32 << 20;
pub const TOTAL_BYTES: usize = 64 << 20;
pub const TEXT_LIMIT: usize = 4000;
pub const REPORT_DAYS: u16 = 30;
pub const ATTACHMENT_DAYS: u16 = 14;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub schema: u16,
    pub environment: Option<Environment>,
    pub payload: Payload,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(
    deny_unknown_fields,
    tag = "kind",
    content = "data",
    rename_all = "snake_case"
)]
pub enum Payload {
    Performance(PerformanceReport),
    Stability(Stability),
    Bug(Bug),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Environment {
    pub revision: String,
    pub version: String,
    pub channel: String,
    pub build: String,
    pub dirty: Option<bool>,
    pub cpu: Option<String>,
    pub architecture: String,
    pub cores: u16,
    pub threads: u16,
    pub ram_gib: u32,
    pub gpu: Option<String>,
    pub gpu_arch: Option<String>,
    pub vendor: Option<u32>,
    pub device: Option<u32>,
    pub vram_mib: Option<u32>,
    pub integrated: Option<bool>,
    pub driver: Option<String>,
    pub kernel: Option<String>,
    pub rebar: Option<bool>,
    pub pcie_lanes: Option<u32>,
    pub window_system: Option<String>,
    pub output: Option<[u32; 2]>,
    pub render: Option<[u32; 2]>,
    pub refresh_hz: Option<u32>,
    pub hdr: Option<bool>,
    pub vsync: bool,
    pub upscaler: Option<String>,
    pub frame_generation: Option<String>,
    pub ray_tracing: Option<String>,
    pub preset: Option<String>,
    pub memory_limit_mib: Option<u64>,
    pub shader_cache: Option<bool>,
    pub mods: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nouveau: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_in_l2: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test_settings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerformanceReport {
    pub complete: bool,
    pub current: perf::Performance,
    pub previous: Option<Baseline>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    pub revision: String,
    pub gameplay_secs: u32,
    pub fps: f64,
    pub low_1: Option<f64>,
    pub low_01: Option<f64>,
    pub hitches: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stability {
    pub duration_secs: u32,
    pub shaders_ms: Option<u32>,
    pub startup_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup_step: Option<StartupStep>,
    pub first_frame_ms: Option<u32>,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub outcome: Outcome,
    pub crash: Option<crash::Crash>,
    pub gpu: Option<gpu::GpuFault>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mods: Vec<Mod>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mod {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileFault {
    Missing,
    Damaged,
    Unreadable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StartupStep {
    Settings,
    Requirements,
    RunLock,
    SettingsMigration,
    Setup,
    Mesa,
    Fsr4,
    FsrMfg,
    RayRegeneration,
    Dlss,
    Dlssg,
    Xess,
    Xefg,
    ApexNr,
    Directories,
    Executable,
    Cpu,
    ThreadWait,
    Network,
    Display,
    Adapter,
    TitleSettings,
    Storage,
    Instance,
    Upscaler,
    TitleLoad,
    Renderer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Exited,
    Failed,
    Killed,
    Interrupted,
    DeviceLost,
    StartupFailed,
    Incomplete,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    Graphics,
    Performance,
    Controls,
    Mission,
    Audio,
    Mods,
    Installation,
    Crash,
    #[default]
    Other,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Bug {
    pub category: Category,
    pub actual: String,
    pub expected: String,
    pub files: Vec<Attachment>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub kind: FileKind,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Png,
    Jpeg,
    Pvlight,
    Pvprof,
    Json,
    Dmp,
    Log,
    Txt,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Note {
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeamReply {
    pub sequence: i64,
    pub created: u64,
    pub text: String,
}

pub const REPLY_PAGE: usize = 2;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tracking {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replies: Vec<TeamReply>,
    pub status: Status,
    pub reply: String,
    pub fix_pr: Option<u32>,
    pub fixed_in: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Received,
    Investigating,
    NeedsInfo,
    FixInProgress,
    Fixed,
    Closed,
}

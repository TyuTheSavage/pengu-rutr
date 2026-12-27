mod addresses;
pub(crate) mod command;
pub(crate) mod hunt;
mod kernel;
mod limits;
pub(crate) mod launcher;
mod missing;
mod older;
pub(crate) mod report;
pub(crate) mod title;
mod valid;

use serde::{Deserialize, Serialize};

pub(crate) const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Task {
    Settle { stop: u8, most_s: u32 },
    Stay { seconds: u32 },
    Window { stop: u8, frozen: bool, ms: u32 },
    Walk { stop: u8 },
    Flips { stop: u8, switches: Vec<String>, ms: u32 },
    Passes { stop: u8, frames: u32, programs: bool },
    Waves { stop: u8, frames: u32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Handoff {
    #[serde(default)]
    pub suspects: Option<Vec<u32>>,
    #[serde(default)]
    pub passive: bool,
    pub tasks: Vec<Task>,
    pub photos: Option<pengvin_core::paths::Place>,
    #[serde(default)]
    pub mark_loading: bool,
    #[serde(default)]
    pub address_notes: Option<(u32, i32)>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Cell {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub free: Option<Box<limits::Free>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub idle: Option<Box<limits::idle::Idle>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub readback: Option<Box<pengvin_gpu::d3d12x::readback_probe::Comparison>>,
    pub stop: u8,
    pub frozen: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub flipped: Option<String>,
    pub turn: u32,
    pub frames: u32,
    pub frame_ms: f64,
    pub median_ms: f64,
    pub p99_ms: f64,
    #[serde(default)]
    pub longest_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub window_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub tick_gap_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub span_ms: Option<f64>,
    pub gfx_ms: Option<f64>,
    pub cpu_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub driver_ms: Option<[f64; 3]>,
    pub draws: f64,
    pub builds: u64,
    pub urgent: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub compiled: Option<u64>,
    #[serde(default)]
    pub compiling: bool,
    pub dropped: u64,
    pub moved_m: f32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub walked_m: Option<[f32; 2]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub still_ms: Option<f64>,
    pub turned: f32,
    #[serde(default)]
    pub missing: u32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub loaded: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub photo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub picture: Option<report::Picture>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub memory: Option<Memory>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub queues: Option<Queues>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scratch: Option<[Scratch; 2]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pages: Option<[u64; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Compute {
    Beside,
    Turns,
    Single,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct Queues {
    pub asked: Compute,
    pub ran: Option<Compute>,
    pub compute_queue: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub sends: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Scratch {
    pub pools: [u64; 2],
    pub in_ram: [u64; 2],
    pub retired: [u64; 2],
    pub retired_in_ram: [u64; 2],
    pub moves: [u64; 2],
}

impl Scratch {
    pub(crate) fn outside(&self) -> u64 {
        self.in_ram.iter().sum()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Memory {
    pub card_mib: Option<u64>,
    pub ours_mib: Option<u64>,
    pub ram_mib: Option<u64>,
    pub shared_mib: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pass {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub program: Option<u32>,
    pub ms: f64,
    pub times: f64,
    #[serde(default)]
    pub beside_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub shaded: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub shown: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pixels {
    pub frames: u32,
    pub shaded: f64,
    pub shown: f64,
    pub skipped: f64,
    pub lost: u32,
    pub full: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Wave {
    pub programs: Vec<u32>,
    pub stage: String,
    pub waves: f64,
    pub lanes: f64,
    pub helpers: f64,
    pub lost: f64,
    pub cycles: f64,
    pub registers: u32,
    pub fits: u32,
    pub instructions: u32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub profile: Option<pengvin_gpu::d3d12x::waves::Profile>,
    #[serde(default)]
    pub branch_samples: u64,
    #[serde(default)]
    pub splits: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Waves {
    pub frames: u32,
    pub sms: u32,
    pub busy_sms: u32,
    pub mhz: Option<f64>,
    pub missed: u32,
    pub refused: u32,
    pub rows: Vec<Wave>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Passes {
    pub stop: u8,
    pub programs: bool,
    pub frames: u32,
    pub frame_ms: f64,
    pub gpu_ms: Option<f64>,
    pub lost: u32,
    pub full: bool,
    pub rows: Vec<Pass>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub(super) evidence: Option<limits::Evidence>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pixels: Option<Pixels>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub waves: Option<Waves>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub queues: Option<Queues>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scratch: Option<[Scratch; 2]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pages: Option<[u64; 3]>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stuck {
    pub seconds: u32,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub site: Option<String>,
    pub programs: [u32; 4],
    pub groups: [u32; 3],
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub args_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub phase_id: Option<u32>,
    pub started: u32,
    pub ended: u32,
    #[serde(default)]
    pub standing: u32,
    #[serde(default)]
    pub before: [u32; 4],
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub draw: Option<Drawn>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Drawn {
    pub kind: String,
    pub programs: [u32; 4],
    pub groups: [u32; 3],
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub phase_id: Option<u32>,
    pub ended: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Runaway {
    pub program: u32,
    pub at: u32,
    pub pace: u32,
    pub group: [u32; 3],
    pub compared: [u32; 2],
    pub times: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Note {
    Began {
        task: u32,
        #[serde(default)]
        queues: Option<Queues>,
        #[serde(skip_serializing_if = "Vec::is_empty", default)]
        threads: Vec<u32>,
    },
    Settled { stop: u8, seconds: f64, left: usize, built: u64 },
    Cell(Cell),
    Passes(Passes),
    Stuck(Stuck),
    Runaway(Runaway),
    Trail(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum End {
    Held,
    Caught,
    Lost,
    Froze,
    Broke,
    Stopped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Arm {
    pub key: String,
    pub on: bool,
    pub live: bool,
    pub marked: bool,
    #[serde(default)]
    pub fix: bool,
    #[serde(default)]
    pub guard: bool,
    #[serde(default)]
    pub probe: bool,
}

impl Arm {
    pub(crate) fn risky(&self, on: bool) -> bool {
        on != self.fix
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Launch {
    pub why: String,
    pub whole: bool,
    pub target: bool,
    #[serde(default)]
    pub quick: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub waves: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub small_pages: bool,
    #[serde(default)]
    pub render: [u32; 2],
    #[serde(default)]
    pub output: [u32; 2],
    pub set: Vec<bool>,
    pub marks: bool,
    pub end: End,
    pub reason: Option<String>,
    pub alive_s: f64,
    pub prepared_s: f64,
    pub total_s: f64,
    pub reached: Option<u32>,
    pub xids: Vec<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub kernel: Vec<String>,
    pub stuck: Vec<Stuck>,
    #[serde(default)]
    pub runaways: Vec<Runaway>,
    #[serde(default)]
    pub trail: Vec<String>,
    #[serde(default)]
    pub complete: Option<bool>,
    #[serde(default)]
    pub on_foot: bool,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub gaps: Vec<missing::Gap>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub replaced: Vec<older::Older>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub queues: Option<Queues>,
    pub settled: Vec<Note>,
    pub cells: Vec<Cell>,
    pub passes: Vec<Passes>,
}

impl Launch {
    pub(crate) fn lived(&self) -> bool {
        matches!(self.end, End::Held | End::Caught)
    }

    pub(crate) fn used(&self) -> Option<Queues> {
        self.cells.iter().filter(|cell| cell.flipped.is_none()).find_map(|cell| cell.queues).or(self.queues)
    }

    pub(crate) fn pages(&self) -> Option<[u64; 3]> {
        let cells = self.cells.iter().map(|cell| cell.pages);
        cells.chain(self.passes.iter().map(|passes| passes.pages)).flatten().max_by_key(|pages| pages.iter().sum::<u64>())
    }

    pub(crate) fn missing(&self) -> usize {
        self.gaps.len() + self.runaways.len()
    }

    pub(crate) fn died(&self) -> bool {
        matches!(self.end, End::Lost | End::Froze)
    }

    pub(crate) fn changed<'a>(&self, arms: &'a [Arm]) -> Vec<(&'a str, bool)> {
        arms.iter().zip(&self.set).filter(|(arm, on)| arm.on != **on).map(|(arm, on)| (arm.key.as_str(), *on)).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Verdict {
    Held,
    Culprits { keys: Vec<String>, toured: bool },
    Among { keys: Vec<String> },
    Elsewhere,
    Unfinished { why: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stop {
    pub name: String,
    pub at: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Round {
    pub version: u32,
    pub commit: String,
    pub machine: std::collections::BTreeMap<String, String>,
    pub settings: std::collections::BTreeMap<String, String>,
    pub stops: Vec<Stop>,
    pub arms: Vec<Arm>,
    #[serde(default)]
    pub upscaler: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub running: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub before: Option<CutShort>,
    #[serde(default)]
    pub older: Vec<older::Older>,
    pub launches: Vec<Launch>,
    pub verdict: Verdict,
    pub minutes: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct CutShort {
    pub file: String,
    pub during: String,
    pub kernel: Vec<String>,
}

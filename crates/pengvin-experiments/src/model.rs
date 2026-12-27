use crate::study::{DispatchPlan, Metric, Phase, Precompile, Scalar};
use anyhow::{Result, ensure};
use pengvin_core::measurement::Readings;
use pengvin_core::mesa::Driver;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const VERIFIED: u16 = 3;
pub const DIAGNOSIS: u16 = 4;
pub const BUILD_DETAILS: u16 = 5;
pub const SHADER_DETAILS: u16 = 6;
pub const RUSH_HOUR: u16 = 7;
pub const FULL_RUSH_HOUR: u16 = 8;
pub const UDEV_SOURCES: u16 = 9;
pub const NVK_BUILDS: u16 = 10;
pub const PROTOCOL: u16 = NVK_BUILDS;
pub const PROTOCOLS: std::ops::RangeInclusive<u16> = 1..=PROTOCOL;
pub const DELTA_LIMIT: usize = 1 << 20;
pub const FAILURE_LIMIT: u32 = 2;
pub const SESSION_FAILURE_LIMIT: u32 = 3;
pub const EXPANDED_LIMIT: usize = 16 << 20;
pub const DAY_US: u64 = 86_400_000_000;

pub fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}
pub fn hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub fn printable(s: &str, limit: usize) -> bool {
    s.len() <= limit && !s.chars().any(char::is_control)
}
pub fn wait_ms(shots: &[pengvin_core::measurement::scene::Shot]) -> u64 {
    shots.iter().map(|shot| u64::from(shot.wait_ms)).sum()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Vendor {
    Amd,
    Nvidia,
    Intel,
    Other,
}

impl Vendor {
    /// Whose cards a Mesa driver runs.
    pub fn of(driver: Driver) -> Self {
        match driver {
            Driver::Radv => Self::Amd,
            Driver::Nvk => Self::Nvidia,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[derive(PartialOrd, Ord)]
pub enum Architecture {
    Rdna2,
    Rdna3,
    Rdna4,
    Turing,
    Ampere,
    Ada,
    Blackwell,
}

impl Architecture {
    pub fn vendor(self) -> Vendor {
        match self {
            Self::Rdna2 | Self::Rdna3 | Self::Rdna4 => Vendor::Amd,
            Self::Turing | Self::Ampere | Self::Ada | Self::Blackwell => Vendor::Nvidia,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Target {
    pub vendor: Option<Vendor>,
    pub architectures: Vec<Architecture>,
    pub devices: Vec<u32>,
    pub min_vram_gb: u64,
    pub min_ram_gb: u64,
    pub min_threads: u32,
    pub min_cores: u32,
    pub min_pcie_lanes: u32,
    pub min_pcie_gt: u32,
    pub sockets: Option<u32>,
    pub rebar: Option<bool>,
    pub gpu_model: String,
    pub driver: String,
    pub cpu: String,
    pub machines: Vec<String>,
    pub distribution: std::collections::BTreeMap<Architecture, u32>,
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hardware {
    pub vendor: Vendor,
    pub architecture: Option<Architecture>,
    pub device: u32,
    pub gpu: String,
    pub cpu: String,
    pub driver: String,
    pub vram: u64,
    pub ram: u64,
    pub threads: u32,
    #[serde(default)]
    pub cores: u32,
    #[serde(default)]
    pub sockets: u32,
    #[serde(default)]
    pub pcie_lanes: u32,
    #[serde(default)]
    pub pcie_gt: u32,
    #[serde(default)]
    pub rebar: Option<bool>,
    #[serde(default)]
    pub extensions: Vec<String>,
    pub output: [u32; 2],
}

impl Target {
    pub fn allows(&self, peer: &str) -> bool {
        self.machines.is_empty() || self.machines.iter().any(|m| m == peer)
    }
    /// The vendor this is limited to, by name or by its architectures.
    pub fn only(&self) -> Option<Vendor> {
        let mut vendors = self.architectures.iter().map(|architecture| architecture.vendor());
        self.vendor.or_else(|| vendors.next().filter(|first| vendors.all(|vendor| vendor == *first)))
    }
    pub fn matches(&self, hw: &Hardware) -> bool {
        self.vendor.is_none_or(|v| v == hw.vendor)
            && (self.architectures.is_empty()
                || hw
                    .architecture
                    .is_some_and(|a| self.architectures.contains(&a)))
            && (self.devices.is_empty() || self.devices.contains(&hw.device))
            && hw.vram >= self.min_vram_gb.saturating_mul(1_000_000_000)
            && hw.ram >= self.min_ram_gb.saturating_mul(1_000_000_000)
            && hw.threads >= self.min_threads
            && hw.cores >= self.min_cores
            && hw.pcie_lanes >= self.min_pcie_lanes
            && hw.pcie_gt >= self.min_pcie_gt
            && self.sockets.is_none_or(|n| n == hw.sockets)
            && self.rebar.is_none_or(|r| hw.rebar == Some(r))
            && self.extensions.iter().all(|e| hw.extensions.contains(e))
            && (self.distribution.is_empty()
                || hw
                    .architecture
                    .is_some_and(|a| self.distribution.contains_key(&a)))
            && [
                (&hw.gpu, &self.gpu_model),
                (&hw.driver, &self.driver),
                (&hw.cpu, &self.cpu),
            ]
            .iter()
            .all(|(actual, wanted)| {
                actual
                    .to_ascii_lowercase()
                    .contains(&wanted.to_ascii_lowercase())
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Delta {
    pub base: String,
    pub payload: String,
    pub bytes: usize,
}

impl Delta {
    pub fn matches(&self, packed: &[u8]) -> bool {
        packed.len() == self.bytes && digest(packed) == self.payload
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub content: String,
    pub deltas: Vec<Delta>,
}

impl Snapshot {
    pub fn best(&self, bases: &[String]) -> Option<&Delta> {
        self.deltas
            .iter()
            .filter(|d| bases.contains(&d.base))
            .min_by_key(|d| d.bytes)
    }
    fn validate(&self) -> bool {
        hex(&self.content, 40)
            && !self.deltas.is_empty()
            && self.deltas.len() <= 8
            && self.deltas.iter().all(|d| {
                hex(&d.base, 40) && hex(&d.payload, 64) && (1..=DELTA_LIMIT).contains(&d.bytes)
            })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub variants: Vec<Variant>,
    pub order: Vec<usize>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub build: Snapshot,
    pub config: Config,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub set: BTreeMap<String, Scalar>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precompile: Option<Precompile>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub defaults: bool,
    pub preset: Option<Preset>,
    pub resolution: Option<[u32; 2]>,
    pub upscaler: Option<String>,
    pub quality: Option<String>,
    pub rt: Option<bool>,
    pub fg: Option<String>,
}
impl Config {
    fn validate(&self) -> bool {
        self.resolution
            .is_none_or(|r| r.into_iter().all(|d| (320..=8192).contains(&d)))
            && self
                .upscaler
                .as_deref()
                .is_none_or(|v| matches!(v, "title" | "off" | "fsr3" | "fsr4" | "dlss" | "xess"))
            && self.quality.as_deref().is_none_or(|v| {
                matches!(
                    v,
                    "native"
                        | "quality"
                        | "ultra_quality"
                        | "balanced"
                        | "performance"
                        | "ultra_performance"
                )
            })
            && self
                .fg
                .as_deref()
                .is_none_or(|v| matches!(v, "off" | "fsr" | "lite" | "full" | "xefg" | "apex_nr"))
    }
}
impl Plan {
    pub fn validate_order(setups: usize, order: &[usize]) -> Result<()> {
        ensure!((1..=8).contains(&setups), "expected one to eight setups");
        ensure!((1..=32).contains(&order.len()), "expected one to 32 passes");
        for (pass, &setup) in order.iter().enumerate() {
            ensure!(
                setup < setups,
                "pass {} selects setup {setup}; available indices: 0 to {}",
                pass + 1,
                setups - 1
            );
        }
        for setup in 0..setups {
            ensure!(
                order.contains(&setup),
                "setup {setup} is missing from the run order"
            );
        }
        Ok(())
    }
    pub fn names(&self) -> Vec<Option<String>> {
        self.variants.iter().map(|v| v.name.clone()).collect()
    }
    pub fn build_indices(&self) -> Vec<usize> {
        let mut seen = Vec::new();
        self.variants
            .iter()
            .map(|v| {
                let content = v.build.content.as_str();
                seen.iter().position(|s| *s == content).unwrap_or_else(|| {
                    seen.push(content);
                    seen.len() - 1
                })
            })
            .collect()
    }
    pub fn builds(&self) -> Vec<&Snapshot> {
        self.variants.iter().map(|v| &v.build).collect()
    }
    pub fn frame_limit(&self) -> usize {
        360_000 / self.order.len()
    }
    pub fn pixel_budget(&self) -> usize {
        pengvin_core::measurement::scene::PIXELS / self.order.len().max(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Console,
    SeriesS,
    SeriesX,
    Ps5,
    Ps5Pro,
}
impl Preset {
    pub fn name(self) -> &'static str {
        match self {
            Self::Console => "console",
            Self::SeriesS => "series_s",
            Self::SeriesX => "series_x",
            Self::Ps5 => "ps5",
            Self::Ps5Pro => "ps5_pro",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Performance,
    Compilation,
    FirstUse,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Scenario {
    #[default]
    RushHour,
    Citysweep,
    Downtown,
    Spin,
    Aiming,
    Streaming,
    Startup,
    Compilation,
    ShaderReplay,
    Visual,
    Tour,
    Stability,
    Device,
}
impl Scenario {
    pub fn route(self) -> Option<pengvin_core::measurement::Route> {
        use pengvin_core::measurement::Route;
        Some(match self {
            Self::RushHour => Route::RushHour,
            Self::Downtown | Self::ShaderReplay => Route::Downtown,
            Self::Stability => Route::Stability,
            Self::Spin => Route::Spin,
            Self::Aiming => Route::Aim,
            Self::Streaming => Route::Flight,
            Self::Visual => Route::Visual,
            Self::Tour => Route::Tour,
            _ => return None,
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Collector {
    Frames,
    Cpu,
    Gpu,
    Memory,
    Allocations,
    Shaders,
    Presentation,
    Visual,
    Stability,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    #[default]
    Warm,
    Cold,
    FirstUse,
    Incremental,
    Selected,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// The driver built from each setup's Mesa patch. Its name in the files is from when that was always RADV.
    #[serde(rename = "radv", skip_serializing_if = "Option::is_none")]
    pub mesa: Option<crate::mesa::Plan>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub configuration: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shots: Vec<pengvin_core::measurement::scene::Shot>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<pengvin_core::measurement::scene::Shot>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<Metric>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchPlan>,
    pub preset: Option<Preset>,
    pub resolution: Option<[u32; 2]>,
    pub scenario: Scenario,
    pub version: u32,
    pub collect: Vec<Collector>,
    pub cache: Policy,
    pub shaders: Vec<u32>,
    pub timeout: u64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            preset: None,
            resolution: None,
            mesa: None,
            configuration: false,
            shots: vec![],
            points: vec![],
            metrics: Vec::new(),
            dispatch: None,
            scenario: Scenario::Citysweep,
            version: 1,
            collect: vec![Collector::Frames, Collector::Memory],
            cache: Policy::Warm,
            shaders: vec![],
            timeout: 2400,
        }
    }
}
impl Settings {
    pub fn mode(&self) -> Mode {
        match self.scenario {
            Scenario::Compilation => Mode::Compilation,
            Scenario::ShaderReplay if !self.timed() => Mode::Compilation,
            Scenario::Startup => Mode::FirstUse,
            _ => Mode::Performance,
        }
    }
    pub fn defaults(&mut self, cache: Option<Policy>, collect: Vec<Collector>) {
        self.cache = cache.unwrap_or(match self.scenario {
            Scenario::Startup => Policy::FirstUse,
            Scenario::Compilation => Policy::Cold,
            Scenario::ShaderReplay if !collect.contains(&Collector::Gpu) => Policy::Selected,
            _ => Policy::Warm,
        });
        self.collect = match self.scenario {
            Scenario::ShaderReplay if collect == [Collector::Gpu] => {
                vec![Collector::Gpu, Collector::Shaders]
            }
            _ if !collect.is_empty() => collect,
            Scenario::Device => vec![Collector::Stability],
            Scenario::Compilation | Scenario::ShaderReplay => vec![Collector::Shaders],
            Scenario::Visual => vec![Collector::Frames, Collector::Memory, Collector::Visual],
            _ => vec![Collector::Frames, Collector::Memory],
        };
    }
    pub fn warm(&self) -> bool {
        self.mode() == Mode::Performance && self.cache == Policy::Warm
    }
    pub fn diagnostic(&self) -> bool {
        self.collect.contains(&Collector::Allocations)
    }
    pub fn traces_per_pass(&self) -> usize {
        1 + usize::from(self.diagnostic())
    }
    pub fn timed(&self) -> bool {
        !self.shaders.is_empty() && self.collect.contains(&Collector::Gpu)
    }
    pub fn probe(&self) -> bool {
        matches!(self.scenario, Scenario::Device | Scenario::ShaderReplay) && !self.timed()
    }
    pub fn launches_title(&self) -> bool {
        self.mode() != Mode::Compilation && !self.probe()
    }
    pub fn native(&self) -> bool {
        self.scenario.route().is_some() && (self.scenario != Scenario::ShaderReplay || self.timed())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sample {
    pub machines: u32,
    pub max_per_gpu: Option<u32>,
}
impl Default for Sample {
    fn default() -> Self {
        Self {
            machines: 1,
            max_per_gpu: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seal: Option<crate::signing::Seal>,
    pub min_protocol: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save: Option<String>,
    pub title: String,
    pub target: Target,
    pub plan: Plan,
    pub settings: Settings,
    pub sample: Sample,
}

impl Experiment {
    pub fn revision(&self) -> String {
        let variants = self.plan.variants.iter().map(|v| (&v.build.content, &v.config)).collect::<Vec<_>>();
        digest(&serde_json::to_vec(&(&self.settings, &self.save, &self.plan.order, variants)).expect("experiment revision"))
    }

    pub fn config(&self, index: usize) -> Config {
        let mut c = self.plan.variants[index].config.clone();
        c.preset = c.preset.or(self.settings.preset);
        c.resolution = match c.set.get("display.output") {
            Some(value) => crate::resolution(&value.to_string()).ok(),
            None => c.resolution.or(self.settings.resolution),
        };
        c
    }

    pub fn configs(&self) -> Vec<Config> {
        (0..self.plan.variants.len()).map(|i| self.config(i)).collect()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            PROTOCOLS.contains(&self.min_protocol),
            "unsupported experiment protocol: {}",
            self.min_protocol
        );
        ensure!(
            !self.title.trim().is_empty() && printable(&self.title, 160),
            "invalid title"
        );
        ensure!(
            (1..=500).contains(&self.sample.machines)
                && self
                    .sample
                    .max_per_gpu
                    .is_none_or(|n| (1..=self.sample.machines).contains(&n)),
            "invalid sample goal"
        );
        let s = &self.settings;
        s.validate_study()?;
        ensure!(
            s.scenario != Scenario::RushHour || self.min_protocol >= RUSH_HOUR,
            "Rush hour requires protocol {RUSH_HOUR}"
        );
        let seeded = s.launches_title() && self.min_protocol >= crate::save::PROTOCOL;
        ensure!(
            self.save.as_deref() == seeded.then_some(crate::save::ID),
            "unsupported benchmark save or protocol"
        );
        if let Some(plan) = &s.mesa {
            ensure!(
                self.target.vendor == Some(Vendor::of(plan.driver)) && plan.valid(self.plan.variants.len()),
                "invalid {} study",
                plan.driver.name()
            );
            ensure!(
                self.min_protocol >= plan.protocol(),
                "a comparison of {} builds requires protocol {}",
                plan.driver.name(),
                plan.protocol()
            );
        }
        ensure!(
            (s.scenario == Scenario::Tour) == !s.points.is_empty(),
            "the tour scenario requires settings.points"
        );
        if !s.points.is_empty() {
            ensure!(
                s.configuration
                    && s.points.len() <= 64
                    && s.points
                        .iter()
                        .all(|p| p.valid() && p.crop.is_none() && p.wait_ms > 0),
                "a tour takes up to 64 points with a positive wait_ms and no captures"
            );
            ensure!(
                wait_ms(&s.points) < s.timeout.saturating_mul(1000),
                "tour waits exceed the route timeout"
            );
        }
        if !s.shots.is_empty() {
            ensure!(
                s.scenario == Scenario::Visual
                    && s.configuration
                    && s.shots.len() <= 16
                    && s.shots.iter().all(|shot| shot.valid()),
                "expected up to 16 valid visual captures"
            );
            ensure!(
                wait_ms(&s.shots) < s.timeout.saturating_mul(1000),
                "scene waits exceed the route timeout"
            );
            let minimum = s
                .shots
                .iter()
                .map(|shot| shot.crop.map_or(1, |[_, _, w, h]| w as usize * h as usize))
                .sum::<usize>();
            ensure!(
                minimum.saturating_mul(self.plan.order.len())
                    <= pengvin_core::measurement::scene::PIXELS,
                "captures exceed 17 megapixels across all passes"
            );
        }
        ensure!(
            s.dispatch.is_none()
                || s.dispatch_limit().saturating_mul(self.plan.order.len()) <= 32768,
            "at most 32768 dispatch samples per experiment"
        );
        for (i, v) in self.plan.variants.iter().enumerate() {
            v.config.validate_controls()?;
            ensure!(
                !v.config.precompile_off() || s.launches_title(),
                "precompile=off requires a title run"
            );
            if let Some(name) = &v.name {
                ensure!(
                    !name.trim().is_empty()
                        && printable(name, 48)
                        && !self.plan.variants[..i]
                            .iter()
                            .any(|other| other.name.as_ref() == Some(name)),
                    "invalid or duplicate setup name"
                );
            }
        }
        let t = &self.target;
        let order = &self.plan.order;
        let builds = self.plan.builds();
        Plan::validate_order(builds.len(), order)?;
        for (i, build) in builds.iter().enumerate() {
            ensure!(build.validate(), "invalid source snapshot for setup {i}");
            let config = self.config(i);
            ensure!(config.validate(), "invalid display settings for setup {i}");
            ensure!(
                s.native() || config.fg.as_deref().is_none_or(|v| v == "off"),
                "setup {i}: frame generation requires a gameplay route"
            );
        }
        ensure!(
            match s.scenario {
                Scenario::Compilation =>
                    matches!(s.cache, Policy::Cold | Policy::Incremental)
                        && s.collect == [Collector::Shaders],
                Scenario::ShaderReplay if !s.timed() => s.collect == [Collector::Shaders],
                Scenario::Startup => s.cache == Policy::FirstUse,
                Scenario::Device => s.collect == [Collector::Stability] && s.cache == Policy::Warm,
                _ => true,
            } && s.version == 1
                && (10..=14400).contains(&s.timeout)
                && (1..=9).contains(&s.collect.len())
                && s.collect
                    .iter()
                    .enumerate()
                    .all(|(i, c)| !s.collect[..i].contains(c)),
            "invalid study"
        );
        ensure!(
            s.collect.contains(&Collector::Visual) == (s.scenario == Scenario::Visual)
                && (s.scenario != Scenario::Visual || order.len() <= 8),
            "visual collection requires the visual scenario and at most eight passes"
        );
        ensure!(
            (s.cache == Policy::Selected) == (s.scenario == Scenario::ShaderReplay && !s.timed())
                && (s.scenario != Scenario::ShaderReplay || !s.shaders.is_empty())
                && (s.shaders.is_empty()
                    || s.scenario == Scenario::ShaderReplay
                    || (s.native() && s.timed()))
                && s.shaders
                    .iter()
                    .enumerate()
                    .all(|(i, n)| !s.shaders[..i].contains(n))
                && (!s.timed() || (s.native() && s.collect.contains(&Collector::Gpu)))
                && s.shaders.len() <= 128,
            "specify 1 to 128 compute pipeline indices for shader replay"
        );
        ensure!(
            (s.cache != Policy::Incremental
                || (builds.len() > 1 && s.scenario == Scenario::Compilation))
                && (s.cache != Policy::FirstUse || s.mode() == Mode::FirstUse),
            "invalid cache policy"
        );
        ensure!(
            t.architectures.len() <= 6
                && t.devices.len() <= 128
                && t.machines.len() <= 128
                && t.machines.iter().all(|id| hex(id, 64))
                && t.extensions.len() <= 64
                && t.extensions
                    .iter()
                    .chain([&t.gpu_model, &t.cpu, &t.driver])
                    .all(|s| printable(s, 128)),
            "invalid hardware filter"
        );
        ensure!(
            t.distribution.is_empty()
                || (t.distribution.values().all(|v| *v > 0 && *v <= 500)
                    && t.distribution.values().sum::<u32>() == self.sample.machines),
            "architecture counts must add up to the machine count"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    /// The recipe of the driver this PC can build, which also says which driver that is.
    #[serde(rename = "radv", default, skip_serializing_if = "Option::is_none")]
    pub mesa: Option<String>,
    pub protocol: u16,
    pub hardware: Hardware,
    pub bases: Vec<String>,
    #[serde(skip)]
    pub cached: Vec<String>,
    #[serde(skip)]
    pub save_cached: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schedule: Vec<Estimate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<u64>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub id: i64,
    pub seconds: u64,
    pub cold: usize,
    pub builds: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Listing {
    pub id: i64,
    pub experiment: Experiment,
    pub full_gpus: Vec<String>,
}

impl Capabilities {
    pub const BASE_LIMIT: usize = 1024;

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hardware.extensions.len() <= 512
                && self.hardware.extensions.iter().all(|x| x.len() <= 128
                    && x.starts_with("VK_")
                    && x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')),
            "invalid extensions"
        );
        ensure!(
            PROTOCOLS.contains(&self.protocol)
                && self.mesa.as_ref().is_none_or(|r| hex(r, 64))
                && self.bases.len() <= Self::BASE_LIMIT
                && self.bases.iter().chain(&self.cached).all(|b| hex(b, 40))
                && self.cached.len() <= 32
                && self.schedule.len() <= 1024
                && self
                    .schedule
                    .iter()
                    .all(|e| e.builds <= 8 && e.cold <= 8 && (1..=345600).contains(&e.seconds)),
            "invalid capabilities"
        );
        for s in [
            &self.hardware.gpu,
            &self.hardware.cpu,
            &self.hardware.driver,
        ] {
            ensure!(printable(s, 160), "invalid hardware label");
        }
        Ok(())
    }

    pub fn gpu_key(&self) -> String {
        format!("{:?}:{:04x}", self.hardware.vendor, self.hardware.device)
    }

    pub fn supports(&self, exp: &Experiment) -> bool {
        self.protocol >= exp.min_protocol
            && exp
                .settings
                .mesa
                .as_ref()
                .is_none_or(|r| self.mesa.as_ref() == Some(&r.recipe))
            && exp.target.matches(&self.hardware)
    }
    pub fn matches(&self, listing: &Listing) -> bool {
        self.supports(&listing.experiment) && !listing.full_gpus.contains(&self.gpu_key())
    }

    pub fn offer(&self, listing: Listing) -> Option<Offer> {
        if !self.matches(&listing) || listing.experiment.validate().is_err() {
            return None;
        }
        let Listing { id, experiment, .. } = listing;
        let mut seen = std::collections::HashSet::new();
        let mut bytes = if experiment.save.is_some() && !self.save_cached {
            crate::save::BYTES
        } else {
            0
        };
        let mut deltas = Vec::new();
        for build in experiment.plan.builds() {
            let delta = build.best(&self.bases)?;
            if !self.cached.contains(&build.content) && seen.insert(&delta.payload) {
                bytes += delta.bytes;
            }
            deltas.push(delta.clone());
        }
        Some(Offer {
            id,
            experiment,
            deltas,
            bytes,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub id: i64,
    pub experiment: Experiment,
    pub deltas: Vec<Delta>,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lease {
    pub id: String,
    pub offer: Offer,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Reserving,
    Downloading,
    Building,
    BuildingDriver,
    PreparingShaders,
    Benchmarking,
    Uploading,
}
impl Stage {
    pub fn is_build(self) -> bool {
        matches!(self, Self::Building | Self::BuildingDriver)
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Reserving => "Reserving a spot",
            Self::Downloading => "Downloading changes",
            Self::Building => "Building PengVIn",
            Self::BuildingDriver => "Building the graphics driver",
            Self::PreparingShaders => "Preparing shaders",
            Self::Benchmarking => "Running benchmark",
            Self::Uploading => "Sending results",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    #[serde(default)]
    pub mode: Mode,
    pub stage: Stage,
    pub pass: usize,
    pub total: usize,
    pub elapsed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_started: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shaders: Option<ShaderProgress>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<FrameProgress>,
}

impl Progress {
    pub(crate) fn at(mode: Mode, stage: Stage, elapsed: u64) -> Self {
        Self {
            mode,
            stage,
            pass: 0,
            total: 0,
            elapsed,
            stage_started: None,
            shaders: None,
            frames: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameProgress {
    pub done: u64,
    pub advanced: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace: Option<Pace>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pace {
    pub expected: u64,
    pub route: Option<RouteProgress>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteProgress {
    pub permille: u32,
    pub advanced: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderProgress {
    pub done: u64,
    pub total: u64,
    pub advanced: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counts: Option<ShaderCounts>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderCounts {
    pub compiled: u64,
    pub cached: u64,
    pub failed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Effective {
    #[serde(default)]
    pub fg: String,
    pub cpu: String,
    pub gpu: String,
    pub driver: String,
    pub output: [u32; 2],
    pub render: [u32; 2],
    pub upscaler: String,
    pub title: String,
    pub route: String,
    pub preset: Option<String>,
    pub profile_hash: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    #[serde(rename = "radv_binary", default, skip_serializing_if = "Option::is_none")]
    pub driver_binary: Option<String>,
    #[serde(default, skip_serializing_if = "Readings::is_empty")]
    pub readings: Readings,
    #[serde(default)]
    pub driver_base_bytes: Option<u64>,
    #[serde(default)]
    pub driver_result_bytes: Option<u64>,
    #[serde(default)]
    pub overlay: bool,
    #[serde(default)]
    pub probes: Vec<crate::evidence::Probe>,
    pub variant: usize,
    pub snapshot: String,
    pub millis: u64,
    pub reused: bool,
    pub compiled: u64,
    pub cached: u64,
    pub failed: u64,
    pub peak_ram: u64,
    pub ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    #[serde(default)]
    pub startup_ms: u64,
    #[serde(default)]
    pub measured_ms: u64,
    pub variant: usize,
    pub snapshot: String,
    pub settings: Effective,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<(crate::bench_stats::Summary, FrameGraph)>,
    pub intervals_ns: Vec<u64>,
    pub peak_vram: u64,
    pub peak_ram: u64,
    pub seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameBand {
    pub x: f64,
    pub mean: f64,
    pub low: f64,
    pub high: f64,
    pub peak: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameGraph {
    pub max_ms: f64,
    pub peak_ms: f64,
    pub bands: Vec<FrameBand>,
}

impl Measurement {
    pub fn compact(&mut self, limit: usize) {
        if self.intervals_ns.len() > limit {
            self.full = self.stats().map(|summary| (summary, self.graph()));
            let peak = (0..self.intervals_ns.len())
                .max_by_key(|&i| self.intervals_ns[i])
                .unwrap();
            self.intervals_ns = crate::evidence::positions(self.intervals_ns.len(), limit, &[peak])
                .into_iter()
                .map(|i| self.intervals_ns[i])
                .collect();
        }
    }
    fn stats(&self) -> Option<crate::bench_stats::Summary> {
        self.full
            .as_ref()
            .map(|(summary, _)| summary.clone())
            .or_else(|| crate::bench_stats::summarize_intervals(self.intervals_ns.iter().copied()))
    }
    fn samples(&self) -> usize {
        self.full
            .as_ref()
            .map_or(self.intervals_ns.len(), |(s, _)| s.interval_count as usize)
    }
    pub fn graph(&self) -> FrameGraph {
        if let Some((_, graph)) = &self.full {
            return graph.clone();
        }
        let cap = self.intervals_ns.iter().copied().max().unwrap_or(1) as f64;
        let width = self.intervals_ns.len().div_ceil(120).max(1);
        let chunks = self.intervals_ns.len().div_ceil(width).max(1);
        let bands = self
            .intervals_ns
            .chunks(width)
            .enumerate()
            .map(|(i, chunk)| {
                let mut values = chunk.to_vec();
                values.sort_unstable();
                let n = values.len();
                let mean = values.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                FrameBand {
                    x: (i as f64 + 0.5) / chunks as f64,
                    mean: mean / cap,
                    low: values[(n - 1) * 5 / 100] as f64 / cap,
                    high: values[(n - 1) * 95 / 100] as f64 / cap,
                    peak: values[n - 1] as f64 / cap,
                }
            })
            .collect();
        FrameGraph {
            max_ms: cap / 1e6,
            peak_ms: cap / 1e6,
            bands,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Failed,
    Cancelled,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    Source,
    Build,
    Driver,
    Benchmark,
    Shaders,
    #[serde(alias = "ineligible")]
    Incomplete,
    DifferentSettings,
    Interrupted,
}
impl Failure {
    pub fn label(self) -> &'static str {
        match self {
            Self::Source => "Source unavailable",
            Self::Build => "Build failed",
            Self::Driver => "Graphics driver build failed",
            Self::Shaders => "Shader preparation failed",
            Self::Benchmark => "Benchmark failed",
            Self::Incomplete => "Route or capture incomplete",
            Self::DifferentSettings => "Settings differed between passes",
            Self::Interrupted => "Interrupted",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stopped {
    pub stage: Stage,
    pub step: usize,
    pub variant: usize,
    pub end: Option<crate::evidence::End>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnosis: Option<crate::evidence::Diagnosis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub exit_code: Option<i32>,
    pub diagnostic: bool,
}

impl Stopped {
    pub fn at(exp: &Experiment, stage: Stage, step: usize) -> Self {
        let ordered = stage == Stage::Benchmarking
            || (stage == Stage::PreparingShaders && (!exp.settings.warm() || exp.settings.probe()));
        Self {
            stage,
            step,
            variant: if ordered { exp.plan.order[step - 1] } else { step - 1 },
            end: None,
            diagnosis: None,
            reason: None,
            exit_code: None,
            diagnostic: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Execution {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped: Option<Stopped>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_log: Option<crate::compiler::BuildLog>,
    #[serde(default)]
    pub traces: Vec<crate::evidence::Trace>,
    #[serde(default)]
    pub preparations: Vec<Preparation>,
    pub outcome: Outcome,
    pub failure: Option<Failure>,
    pub measurements: Vec<Measurement>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Metrics {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra: Vec<Option<f64>>,
    pub variant: usize,
    pub n: usize,
    pub samples: usize,
    pub fps_mad: Option<f64>,
    pub fps_values: Vec<f64>,
    pub median_ms: Option<f64>,
    pub p999: Option<f64>,
    pub max_ms: Option<f64>,
    pub urgent: u64,
    pub preparation: f64,
    pub startup: f64,
    pub shader_ram: u64,
    pub cached: u64,
    pub compiled: u64,
    pub failed: u64,
    pub reused: usize,
    pub fps: Option<f64>,
    pub device_ms: Option<f64>,
    pub dispatch_us: Option<f64>,
    pub programs: Vec<Dispatch>,
    pub preparation_values: Vec<f64>,
    pub startup_values: Vec<f64>,
    pub preparation_mad: Option<f64>,
    pub startup_mad: Option<f64>,
    pub low1: Option<f64>,
    pub low01: Option<f64>,
    pub p99: Option<f64>,
    pub vram: u64,
    pub ram: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Dispatch {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub paths: BTreeMap<String, usize>,
    pub index: u32,
    pub samples: usize,
    pub median_us: Option<f64>,
    pub p95_us: Option<f64>,
}
impl Effective {
    pub fn labels_ok(&self) -> bool {
        [
            &self.cpu,
            &self.gpu,
            &self.driver,
            &self.upscaler,
            &self.fg,
            &self.route,
            &self.title,
            &self.profile_hash,
        ]
        .into_iter()
        .chain(self.preset.as_ref())
        .all(|s| printable(s, 160))
    }
}
pub(crate) fn median(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut v = values.into_iter().collect::<Vec<_>>();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (n > 0).then(|| (v[(n - 1) / 2] + v[n / 2]) * 0.5)
}
fn deviation(values: &[f64], center: f64) -> Option<f64> {
    median(values.iter().map(|x| (x - center).abs()))
}
#[derive(Serialize)]
pub struct Observation {
    variant: usize,
    repetition: usize,
    metric: &'static str,
    unit: &'static str,
    value: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    shader: Option<u32>,
}
pub enum Passes {
    All,
    Study,
}

impl Execution {
    pub fn failed(failure: Failure, stopped: Option<Stopped>) -> Self {
        Self {
            stopped,
            build_log: None,
            traces: Vec::new(),
            preparations: Vec::new(),
            outcome: Outcome::Failed,
            failure: Some(failure),
            measurements: Vec::new(),
        }
    }

    pub fn pass_traces(
        &self,
        settings: &Settings,
        pass: usize,
    ) -> impl Iterator<Item = &crate::evidence::Trace> {
        let per = settings.traces_per_pass();
        self.traces.iter().skip(pass * per).take(per)
    }

    pub fn measured_ms(&self) -> u64 {
        self.measurements.iter().map(|m| m.measured_ms).sum()
    }

    /// True when the failure was a transient network drop or timeout while downloading
    /// experiment payloads, rather than a local disk/setup error.
    pub fn transient_download(&self) -> bool {
        matches!(self.failure, Some(Failure::Source))
            && !self.gpu_failed()
            && self.stopped.as_ref().is_some_and(|s| {
                s.stage == Stage::Downloading
                    && s.reason.as_deref().is_some_and(|r| {
                        r.starts_with("Download interrupted after ")
                            || r == "The download reached its 90-second limit"
                            || r == "The connection dropped during download"
                            || r.starts_with("The host closed the connection during download")
                    })
            })
    }

    pub fn pass_mismatch(&self, exp: &Experiment, pass: usize) -> Option<([u32; 2], [u32; 2])> {
        let m = self.measurements.get(pass)?;
        let requested = exp.config(m.variant).resolution?;
        let recorded = self.pass_traces(&exp.settings, pass).flat_map(|t| {
            t.observed
                .iter()
                .map(|o| o.output)
                .chain(t.output_changes.iter().map(|(_, p)| *p))
        });
        std::iter::once(m.settings.output)
            .chain(recorded)
            .find(|p| !p.contains(&0) && *p != requested)
            .map(|actual| (requested, actual))
    }

    pub fn output_mismatch(&self, exp: &Experiment) -> Option<([u32; 2], [u32; 2])> {
        (0..self.measurements.len()).find_map(|i| self.pass_mismatch(exp, i))
    }

    pub fn gpu_failed(&self) -> bool {
        use crate::evidence::{Diagnosis, End};
        let fault = |diagnosis: &Diagnosis| {
            diagnosis.reasons.iter().any(|reason| matches!(reason.as_str(), "device_lost" | "card_fault"))
        };
        self.stopped.as_ref().is_some_and(|stop| {
            stop.end == Some(End::DeviceLost) || stop.diagnosis.as_ref().is_some_and(fault)
        }) || self.traces.iter().any(|trace| {
            trace.end == End::DeviceLost || fault(&trace.diagnosis)
        })
    }

    pub fn failure_message(&self) -> Option<&str> {
        use crate::evidence::End;
        let failure = self.failure?;
        let Some(stop) = &self.stopped else {
            return Some(failure.label());
        };
        if self.outcome == Outcome::Cancelled {
            return Some(failure.label());
        }
        if stop.stage == Stage::Downloading {
            return Some(
                stop.reason
                    .as_deref()
                    .unwrap_or("Could not prepare the source for the build"),
            );
        }
        Some(match stop.end.unwrap_or_default() {
            End::Killed => "The benchmark process was killed",
            End::Interrupted => "The benchmark was interrupted",
            End::NoGameplay => "The title never reached gameplay",
            End::NoPresentProgress => "The title stopped presenting frames",
            End::MissingReport => "The benchmark ended without a report",
            end => stop.reason.as_deref().unwrap_or(match end {
                End::DeviceLost => "The graphics device was lost",
                End::Timeout => "The benchmark reached its time limit",
                End::RouteLost => "The route was interrupted",
                End::IncompleteEvidence => "The benchmark data was incomplete",
                End::Failed => "The benchmark process failed",
                _ => failure.label(),
            }),
        })
    }

    pub fn observations(&self) -> Vec<Observation> {
        let mut rows = Vec::new();
        let mut add = |variant, repetition, metric, unit, value, shader| {
            rows.push(Observation {
                variant,
                repetition,
                metric,
                unit,
                value,
                shader,
            })
        };
        let mut counts = std::collections::HashMap::new();
        for m in &self.measurements {
            let n = counts.entry(m.variant).or_insert(0);
            *n += 1;
            let mut emit = |metric, unit, value| add(m.variant, *n, metric, unit, value, None);
            if let Some(s) = m.stats() {
                emit("average", "fps", s.mean_fps);
                emit("median_frame", "ms", s.median_frame_ms);
                emit("longest_frame", "ms", s.max_frame_ms);
                for (metric, unit, value) in [
                    ("low_1_percent", "fps", s.low_1_percent_fps),
                    ("low_0_1_percent", "fps", s.low_0_1_percent_fps),
                    ("p99_frame", "ms", s.p99_frame_ms),
                    ("p999_frame", "ms", s.p999_frame_ms),
                ] {
                    if let Some(value) = value {
                        emit(metric, unit, value);
                    }
                }
            }
            for (metric, unit, value) in [
                ("startup", "ms", m.startup_ms),
                ("measured", "ms", m.measured_ms),
                ("peak_ram", "bytes", m.peak_ram),
                ("peak_vram", "bytes", m.peak_vram),
            ] {
                if value > 0 {
                    emit(metric, unit, value as f64);
                }
            }
        }
        counts.clear();
        for p in &self.preparations {
            let n = counts.entry(p.variant).or_insert(0);
            *n += 1;
            add(p.variant, *n, "preparation", "ms", p.millis as f64, None);
            if p.peak_ram > 0 {
                add(
                    p.variant,
                    *n,
                    "preparation_peak_ram",
                    "bytes",
                    p.peak_ram as f64,
                    None,
                );
            }
            for probe in &p.probes {
                if let Some(us) = probe.micros {
                    add(
                        p.variant,
                        *n,
                        if probe.index.is_some() {
                            "compilation"
                        } else {
                            "device"
                        },
                        "us",
                        us as f64,
                        probe.index,
                    );
                }
            }
        }
        counts.clear();
        for trace in self.traces.iter().filter(|t| !t.diagnostic) {
            let n = counts.entry(trace.variant).or_insert(0);
            *n += 1;
            for row in &trace.dispatches {
                add(
                    trace.variant,
                    *n,
                    "dispatch",
                    "ns",
                    row[2] as f64,
                    Some(row[0] as u32),
                );
            }
        }
        rows
    }

    pub fn validate(&self, exp: &Experiment) -> Result<()> {
        let order = &exp.plan.order;
        let builds = exp.plan.builds();
        let s = &exp.settings;
        let probe = s.probe();
        let warm = s.warm() && !probe;
        let count = if warm { builds.len() } else { order.len() };
        let measurements = if s.launches_title() { order.len() } else { 0 };
        if let Some(log) = &self.build_log {
            ensure!(
                self.stopped
                    .as_ref()
                    .is_some_and(|stop| stop.stage.is_build())
                    && log.valid(),
                "invalid build output"
            );
        }
        if let Some(stop) = &self.stopped {
            ensure!(
                self.outcome != Outcome::Completed
                    && (1..=order.len()).contains(&stop.step)
                    && stop.variant < builds.len()
                    && stop
                        .diagnosis
                        .as_ref()
                        .is_none_or(|_| stop.stage == Stage::Benchmarking)
                    && stop.reason.as_deref().is_none_or(|reason| {
                        (stop.stage.is_build()
                            || matches!(stop.stage, Stage::Benchmarking | Stage::Downloading | Stage::PreparingShaders))
                            && reason.len() <= crate::evidence::REASON_BYTES
                            && crate::evidence::route_reason(reason).as_deref() == Some(reason)
                    }),
                "invalid interruption details"
            );
        }
        let per = s.traces_per_pass();
        ensure!(
            self.preparations.len() <= count
                && self.measurements.len() <= measurements
                && self.traces.len() <= measurements * per,
            "excess evidence"
        );
        for (i, p) in self.preparations.iter().enumerate() {
            let variant = if warm { i } else { order[i] };
            ensure!(
                p.variant == variant
                    && match (&s.mesa, &p.driver_binary) {
                        (Some(_), Some(h)) => hex(h, 64),
                        (None, None) => true,
                        _ => false,
                    }
                    && s.readings_valid(exp, Phase::Prepare, &p.readings)
                    && p.probes.iter().all(|sample| s.readings_valid(
                        exp,
                        Phase::Probe,
                        &sample.readings
                    ))
                    && p.snapshot == builds[variant].content
                    && (1..=86400000).contains(&p.millis)
                    && (warm || s.cache == Policy::Incremental || !p.reused)
                    && [p.compiled, p.cached, p.failed]
                        .into_iter()
                        .all(|n| n <= 100_000_000),
                "invalid preparation"
            );
            ensure!(
                p.probes.len() <= if probe { s.shaders.len().max(1) } else { 0 }
                    && p.probes
                        .iter()
                        .enumerate()
                        .all(|(j, v)| v.index == s.shaders.get(j).copied()
                            && v.hash.as_ref().is_none_or(|h| hex(h, 64))),
                "invalid probe"
            );
        }
        for (i, t) in self.traces.iter().enumerate() {
            ensure!(
                t.variant == order[i / per]
                    && t.diagnostic == (i % per != 0)
                    && t.validate(s)
                    && t.pictures_valid(s, exp.plan.pixel_budget(), self.outcome == Outcome::Completed)
                    && s.readings_valid(
                        exp,
                        if t.diagnostic {
                            Phase::Diagnostic
                        } else {
                            Phase::Run
                        },
                        &t.readings
                    ),
                "invalid timeline"
            );
        }
        for (i, m) in self.measurements.iter().enumerate() {
            ensure!(
                m.variant == order[i]
                    && m.snapshot == builds[m.variant].content
                    && m.startup_ms <= 86400000
                    && m.measured_ms <= 86400000
                    && m.intervals_ns.len() <= exp.plan.frame_limit()
                    && m.full.as_ref().is_none_or(|(summary, graph)| {
                        m.intervals_ns.len() == exp.plan.frame_limit()
                            && summary.interval_count > m.intervals_ns.len() as u64
                            && summary.interval_count <= crate::evidence::MAX_FRAMES as u64
                            && graph.bands.len() <= 120
                            && !graph.bands.is_empty()
                            && summary.mean_fps > 0.
                            && summary.max_frame_ms >= summary.median_frame_ms
                            && summary.min_frame_ms > 0.
                    })
                    && m.intervals_ns
                        .iter()
                        .all(crate::evidence::frame_interval)
                    && m.settings.labels_ok(),
                "invalid measurement"
            );
        }
        if self.outcome == Outcome::Completed {
            ensure!(
                self.failure.is_none()
                    && self.measurements.len() == measurements
                    && self.measurements.iter().all(|m| m.valid)
                    && self.preparations.len() == count
                    && self.traces.len() == measurements * per
                    && self.preparations.iter().all(|p| if probe {
                        p.probes.len() == s.shaders.len().max(1)
                            && p.probes.iter().all(|r| r.finished)
                    } else {
                        p.ready || s.mode() == Mode::Compilation
                    }),
                "incomplete execution"
            );
        } else {
            ensure!(self.failure.is_some(), "missing failure reason");
        }
        Ok(())
    }
    pub fn metrics(&self, experiment: &Experiment, passes: Passes) -> Vec<Metrics> {
        let skip_seed = match passes {
            Passes::Study if experiment.settings.cache == Policy::Incremental => 1,
            _ => 0,
        };
        let mode = experiment.settings.mode();
        let mut out = Vec::new();
        for v in 0..experiment.plan.variants.len() {
            if !experiment.plan.order[skip_seed..].contains(&v) {
                continue;
            }
            let rows = self
                .measurements
                .iter()
                .filter(|m| m.variant == v)
                .collect::<Vec<_>>();
            let prep = self
                .preparations
                .iter()
                .skip(skip_seed)
                .filter(|p| p.variant == v)
                .collect::<Vec<_>>();

            let stats = rows.iter().filter_map(|m| m.stats()).collect::<Vec<_>>();
            let fps_values = stats.iter().map(|s| s.mean_fps).collect::<Vec<_>>();
            let fps = median(fps_values.iter().copied());
            let preparation_values = prep
                .iter()
                .map(|p| p.millis as f64 / 1000.)
                .collect::<Vec<_>>();
            let startup_values = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.startup_ms > 0)
                .map(|(i, r)| {
                    r.startup_ms as f64 / 1000.
                        + if mode == Mode::FirstUse {
                            preparation_values.get(i).copied().unwrap_or_default()
                        } else {
                            0.
                        }
                })
                .collect::<Vec<_>>();
            let preparation = median(preparation_values.iter().copied()).unwrap_or_default();
            let startup = median(startup_values.iter().copied()).unwrap_or_default();
            let device_ms = median(
                prep.iter()
                    .flat_map(|p| &p.probes)
                    .filter(|p| p.index.is_none())
                    .filter_map(|p| p.micros.map(|n| n as f64 / 1000.)),
            );
            let runs = || self.traces.iter().filter(move |t| t.variant == v && !t.diagnostic);
            let mut programs = vec![];
            if let Some(first) = self.traces.iter().find(|t| t.variant == v) {
                for &index in &first.selected {
                    let mut ns = runs()
                        .flat_map(|t| &t.dispatches)
                        .filter(|r| r[0] == u64::from(index))
                        .map(|r| r[2])
                        .collect::<Vec<_>>();
                    ns.sort_unstable();
                    let mut paths = BTreeMap::new();
                    for t in runs() {
                        for (row, path) in t.dispatches.iter().zip(&t.dispatch_paths) {
                            if row[0] != u64::from(index) {
                                continue;
                            }
                            use pengvin_core::measurement::ComputePath;
                            let key = match path {
                                ComputePath::Native => "native",
                                ComputePath::Translated => "translated",
                                ComputePath::Merged => "merged",
                            };
                            *paths.entry(key.to_owned()).or_default() += 1;
                        }
                    }
                    programs.push(Dispatch {
                        paths,
                        index,
                        samples: ns.len(),
                        median_us: median(ns.iter().map(|&t| t as f64 / 1000.)),
                        p95_us: ns
                            .get((ns.len() * 95).div_ceil(100).saturating_sub(1))
                            .map(|&t| t as f64 / 1000.),
                    });
                }
            }
            out.push(Metrics {
                extra: self.additional(&experiment.settings, v, skip_seed),
                dispatch_us: median(
                    runs()
                        .flat_map(|t| &t.dispatches)
                        .map(|r| r[2] as f64 / 1000.),
                ),
                programs,
                variant: v,
                n: if rows.is_empty() {
                    prep.len()
                } else {
                    rows.len()
                },
                samples: rows.iter().map(|r| r.samples()).sum(),
                fps_mad: fps.and_then(|f| deviation(&fps_values, f)),
                fps_values,
                fps,
                device_ms,
                preparation_mad: deviation(&preparation_values, preparation),
                startup_mad: deviation(&startup_values, startup),
                preparation_values,
                startup_values,
                preparation,
                startup,
                shader_ram: prep.iter().map(|p| p.peak_ram).max().unwrap_or(0),
                cached: prep.iter().map(|p| p.cached).sum(),
                compiled: prep.iter().map(|p| p.compiled).sum(),
                failed: prep.iter().map(|p| p.failed).sum(),
                reused: prep.iter().filter(|p| p.reused).count(),
                low1: median(stats.iter().filter_map(|s| s.low_1_percent_fps)),
                low01: median(stats.iter().filter_map(|s| s.low_0_1_percent_fps)),
                p99: median(stats.iter().filter_map(|s| s.p99_frame_ms)),
                median_ms: median(stats.iter().map(|s| s.median_frame_ms)),
                p999: median(stats.iter().filter_map(|s| s.p999_frame_ms)),
                max_ms: stats.iter().map(|s| s.max_frame_ms).reduce(f64::max),
                ram: rows.iter().map(|m| m.peak_ram).max().unwrap_or_default(),
                vram: rows.iter().map(|m| m.peak_vram).max().unwrap_or_default(),
                urgent: runs().fold(0u64, |n, t| n.saturating_add(t.urgent)),
            });
        }
        out
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub lease: Lease,
    pub hardware: Hardware,
    pub at: u64,
    pub execution: Execution,
}

impl Record {
    pub fn view(&self, passes: Passes) -> serde_json::Value {
        self.describe(self.execution.metrics(&self.lease.offer.experiment, passes))
    }
    pub fn study_detail(&self) -> Result<serde_json::Value> {
        let mut row = self.view(Passes::Study);
        if let Some(log) = &self.execution.build_log {
            row["build_log"] = serde_json::to_value(log)?;
        }
        for (pass, trace) in row["passes"]
            .as_array_mut()
            .into_iter()
            .flatten()
            .zip(self.execution.traces.iter().filter(|t| !t.diagnostic))
        {
            pass["frames"] = serde_json::to_value(trace.inspector())?;
            pass["pixels"] = serde_json::to_value(&trace.rgb_320x180)?;
            if !trace.pictures.is_empty() {
                pass["pictures"] = serde_json::to_value(&trace.pictures)?;
            }
        }
        let owners = self
            .execution
            .traces
            .iter()
            .filter(|t| t.diagnostic && !t.owners.is_empty())
            .map(|t| {
                let peak = (0..8)
                    .map(|i| [0, 1].map(|j| t.owners.iter().filter_map(|(_, o)| o[i][j]).max()))
                    .collect::<Vec<_>>();
                serde_json::json!({"variant":t.variant,"peak":peak})
            })
            .collect::<Vec<_>>();
        row["owners"] = owners.into();
        Ok(row)
    }
    fn describe(&self, metrics: Vec<Metrics>) -> serde_json::Value {
        let mode = self.lease.offer.experiment.settings.mode();
        let exp = &self.lease.offer.experiment;
        let issue = self.execution.quality_issue(exp);
        let reference = self
            .execution
            .traces
            .iter()
            .find(|t| t.variant == 0 && !t.diagnostic)
            .and_then(|t| t.pixels());
        let draw_metric = exp.settings.draw_metric();
        let traces = self.execution.traces.iter().map(|t| {
            let changed = reference.as_ref().zip(t.pixels()).map(|(a, b)| {
                a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0).filter(|(x, y)| x != y).count()
            });
            let draw = draw_metric.filter(|_| !t.diagnostic);
            let draw_p95_ms = draw.and_then(|(index, metric)| {
                if t.readings.dropped != 0 {
                    return None;
                }
                let bounds = metric.bounds(t.measured())?;
                let mut times = t.readings.rows.iter()
                    .filter(|r| r.metric as usize == index
                        && bounds.contains(&r.at_us))
                    .map(|r| r.value)
                    .collect::<Vec<_>>();
                if times.is_empty() || t.readings.full.get(index).is_some_and(|all| all.samples != times.len()) {
                    return None;
                }
                let rank = (times.len() * 95).div_ceil(100) - 1;
                Some(*times.select_nth_unstable_by(rank, f64::total_cmp).1)
            });
            let visits = t.visits.iter().zip(&exp.settings.points).enumerate().map(|(i, (v, p))| {
                serde_json::json!({"point": i, "name": p.name, "start_us": v.start_us, "end_us": v.end_us})
            }).collect::<Vec<_>>();
            serde_json::json!({
                "variant": t.variant, "dispatch_deciles": t.coverage(), "stalls": t.stalls(&exp.settings),
                "camera_checks": t.views.len(), "configuration": t.readings.configuration,
                "draw_p95_ms": draw_p95_ms,
                "draw_ms": draw.and_then(|(index, metric)| metric.value(&t.readings, index, t.measured())),
                "dropped": t.readings.dropped, "metric_retained": t.readings.rows.len(),
                "metric_samples": t.readings.full.iter().map(|f| f.samples).sum::<usize>(),
                "end": t.end, "diagnostic": t.diagnostic, "code": t.exit_code, "completed": t.route_completed,
                "omitted": t.omitted, "lost": t.lost, "missing_gpu": t.missing_gpu, "urgent": t.urgent,
                "rejected": t.rejected, "changed_pixels": changed, "driver_writes_bytes": t.driver_writes_bytes,
                "markers_us": t.markers_us, "visits": visits, "output_changes": t.output_changes
            })
        }).collect::<Vec<_>>();
        serde_json::json!({
            "id":self.lease.offer.id, "title":self.lease.offer.experiment.title, "lease":self.lease.id, "revision":exp.revision(),
            "hardware":self.hardware,"outcome":self.execution.outcome,"stopped":self.execution.stopped,"failure":self.execution.failure_message(),
            "configs": exp.configs(),
            "builds": exp.plan.build_indices(), "names": exp.plan.names(),
            "settings":exp.settings,"traces":traces,"order":exp.plan.order,"mode":mode,"preparations":self.execution.preparations,"metrics":metrics,"at":self.at,
            "output_mismatch":self.execution.output_mismatch(exp),
            "quality_issue":issue,
            "passes":self.execution.measurements.iter().enumerate().map(|(i,m)| {
                let stats = (exp.plan.order.len() > 1).then(|| m.stats()).flatten();
                serde_json::json!({
                    "variant":m.variant, "requested":exp.config(m.variant),
                    "resolution_applied":exp.config(m.variant).resolution.filter(|_| !m.settings.output.contains(&0)).map(|_|self.execution.pass_mismatch(exp,i).is_none()),
                    "driver_changed":self.execution.measurements.first().map(|a|a.settings.driver!=m.settings.driver),
                    "complete":m.valid, "seconds":m.seconds, "measured_ms":m.measured_ms, "settings":m.settings,
                    "samples":m.samples(), "retained":m.intervals_ns.len(), "graph":m.graph(),
                    "median_ms":stats.as_ref().map(|s|s.median_frame_ms), "p99_ms":stats.as_ref().and_then(|s|s.p99_frame_ms),
                    "fps":stats.as_ref().map(|s|s.mean_fps), "low1":stats.and_then(|s|s.low_1_percent_fps),
                    "startup_ms":m.startup_ms,
                })
            }).collect::<Vec<_>>(),
        })
    }
}

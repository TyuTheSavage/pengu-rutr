use std::num::NonZeroU64;

use pengvin_core::config::Installed;
use pengvin_core::paths::Place;

use crate::frame::DrawRange;
use crate::topology::Affinity;
use crate::vk::hdr_settings::{PeakNits, WhiteNits};
use crate::vk::host::Portable;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsrPresenter {
    Amd,
    PreferPaced,
    PacedOnly,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FsrMotion {
    #[default]
    Off,
    Standard,
    Adaptive,
}

pengvin_core::choices!(FsrMotion {
    FsrMotion::Off => "Off",
    FsrMotion::Standard => "Standard",
    FsrMotion::Adaptive => "Adaptive",
});

impl FsrPresenter {
    pub fn paced(self, shown: u32) -> bool {
        shown >= 3 || self != Self::Amd
    }

    /// AMD's own presents need a compute queue to themselves. Without one PengVIn's presenter shows the frames.
    /// `None` before the device is made.
    pub(crate) fn paced_on(self, amd_queue: Option<bool>, shown: u32) -> bool {
        amd_queue == Some(false) || self.paced(shown)
    }
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub cache: Place,
    pub shader_cache_bytes: u64,
    pub splash: bool,
    pub vsync: bool,
    /// `display.refresh_slots` at launch: frame generation presents one frame per refresh, mid-slot, VRR or not (the
    /// menu switches it live, [`crate::vk::dlssg::set_refresh_slots`]).
    pub refresh_slots: bool,
    /// `display.xefg_async` at launch: XeFG runs on the compute queue where it can (the menu switches it live,
    /// [`crate::vk::dlssg::set_xefg_async`]).
    pub xefg_async: bool,
    /// `display.frame_catch_up` at launch: generated frames are spaced evenly when batches run late (the menu
    /// switches it live, [`crate::vk::dlssg::set_frame_catch_up`]).
    pub frame_catch_up: bool,
    pub fsr_frames: Option<crate::vk::dlssg::Shown>,
    pub fsr_presenter: FsrPresenter,
    pub fsr_graphics_present: bool,
    pub fsr_motion: FsrMotion,
    pub world_mip_bias: f32,
    pub frame_generation_guard: bool,
    pub frame_warp: bool,
    pub hdr: Hdr,
    pub present_limit: Option<NonZeroU64>,
    pub kept_mb: Option<KeptMb>,
    pub linear_readback: bool,
    /// `dev.unified_nvidia`: on NVIDIA's driver the card reads the title's memory from RAM, with no copy of its own.
    pub unified_nvidia: bool,
    /// `run.keep_free`, in bytes.
    pub keep_free: u64,
    /// `dev.rt_cores`: with `unified_nvidia`, rays go through NVIDIA's own structures instead of the title's.
    pub rt_cores: bool,
    pub portable: Portable,
    pub compute_lanes: bool,
    pub affinity: Affinity,
    pub world_draws: Option<DrawRange>,
    pub card_detail: CardDetail,
    pub deep: Deep,
    /// `display.ray_tracing` at launch: off, the host's TLAS holds no instances, so every ray misses (the menu switches it live).
    pub ray_tracing: bool,
    /// The `host_rt::parts` switched off at launch (`display.ray_tracing` Custom), as bits of `Part::bit`.
    pub ray_tracing_parts_off: u32,
    pub radiance_cache: bool,
    pub fast_lighting: bool,
    pub coarse_shading: bool,
    /// `display.load_ray_tracing`: off, the title's prebuilt structures are never loaded and rays stay off for the whole run.
    pub load_ray_tracing: bool,
    pub dlss: Dlss,
    pub ngx: Option<crate::vk::ngx::Libraries>,
    pub apex_nr: Option<crate::vk::dlssg::Asked>,
    pub xefg: Option<crate::vk::dlssg::xefg::Asked>,
    pub dlssg: Option<crate::vk::dlssg::Asked>,
    pub frame_start: FrameStart,
    /// `display.frame_latency`: how many frames may be on the card at once (see [`FrameLatency`]).
    pub frame_latency: FrameLatency,
    pub discard: Discard,
    /// `dev.marks`: per-call GPU breadcrumbs (`VK_AMD_buffer_marker`) and hung-call sampler.
    pub marks: bool,
    pub fast_shaders: Option<bool>,
    pub recoded_shaders: bool,
    pub rdna1_spread_slots: bool,
    pub rdna1_parallel_regions: bool,
    pub rdna1_box_unroll: bool,
    pub rdna1_box_keys: bool,
    pub rdna1_reuse_batches: bool,
    pub rdna1_stream_pushes: bool,
    pub rdna1_compact_streams: bool,
    /// `dev.fg_capture`: capture real frame generation inputs (color, depth, motion, camera) for offline replay.
    pub fg_capture: Option<FgCapture>,
    pub fg_capture_sample: u32,
    /// `dev.upscaler_capture`: capture pre-upscale inputs and reference output into a `.pvup` file.
    pub upscaler_capture: Option<UpscalerCapture>,
    /// `dev.benchmark_allow_fg`: keep frame generation running during benchmark present sampling.
    pub benchmark_allow_fg: bool,
    pub card: Option<Card>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(into = "String", try_from = "String")]
pub struct Card {
    pub vendor: u32,
    pub device: u32,
}

impl Card {
    pub fn for_defaults(wanted: Option<Card>) -> Option<&'static pengvin_core::gpu::Gpu> {
        use pengvin_core::gpu::{Gpu, gpus};
        static CARDS: std::sync::OnceLock<Vec<Gpu>> = std::sync::OnceLock::new();
        let cards = CARDS.get_or_init(gpus);
        if let Some(card) = wanted {
            return cards.iter()
                .filter(|gpu| gpu.vendor == card.vendor && gpu.device_id() == Some(card.device))
                .min_by_key(|gpu| gpu.memory);
        }
        if cards.iter().any(|gpu| gpu.vendor != pengvin_core::gpu::AMD) {
            return None;
        }
        let gpu = cards.iter().max_by_key(|gpu| (gpu.memory, gpu.boot))?;
        use crate::vk::host::{MenuFacts, Rdna};
        let id = gpu.device_id()?;
        (cards.len() == 1 || MenuFacts::discrete_rdna3(gpu.vendor, id)
            || MenuFacts::resolve(gpu.vendor, id, "").rdna == Rdna::Rdna4).then_some(gpu)
    }
}

impl From<Card> for String {
    fn from(card: Card) -> Self {
        format!("{:04x}:{:04x}", card.vendor, card.device)
    }
}

impl TryFrom<String> for Card {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        let (vendor, device) = crate::vk::context::parse_gpu(&text)
            .ok_or_else(|| format!("`{text}` is not vendor:device in hex, as 1002:744c"))?;
        Ok(Self { vendor, device })
    }
}

pengvin_core::text!(Card);

#[derive(Debug, Clone)]
pub struct Capture {
    pub path: Place,
    pub frames: u32,
    pub skip: u32,
    pub on_measured: bool,
}

pub type UpscalerCapture = Capture;
pub type FgCapture = Capture;

/// `display.frame_start`: what holds the beginning of the title's frames, at its pace wait, so that a frame begins as
/// late as it can and still make its present ([`crate::pacing`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameStart {
    /// A frame begins when the title begins it.
    Off,
    /// Present-timed: held to its present's deadline less the work learned from the frames before, so that it is ready
    /// right at its present (the design is Hufflez's runtime's).
    #[default]
    PresentTimed,
    GpuTimed,
    GpuWait,
    /// AMD Anti-Lag 2 (`VK_AMD_anti_lag`): RADV decides how long the frame waits, by how long the card takes.
    /// Where the device does not offer it, present-timed.
    AntiLag,
    Reflex,
}

/// `dev.discard_zero`, `dev.discard_poison`, `dev.discard_tally`: how the title's discarding texture barriers are zeroed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Discard {
    pub zero: DiscardZero,
    pub poison: DiscardPoison,
    pub tally: bool,
}

/// How a texture barrier with `D3D12_TEXTURE_BARRIER_FLAG_DISCARD` zeroes the colour ranges it names (the console's discard zeroes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscardZero {
    /// The call's full barrier, then each range's clear behind a barrier of its own.
    Each,
    /// A range that is a whole image bound at a title address in an identity window (GFX12 hosts) is zeroed by a
    /// fill of its bytes; the others are cleared with `vkCmdClearColorImage`, in runs of ranges that share no byte,
    /// behind one barrier a run.
    Fill,
    /// As `fill`, but a class of texture that `discard_classes.txt` lists with need 0 is not zeroed; a class it does
    /// not list, and every class before the title's render and output sizes are known, is.
    #[default]
    Need,
}

/// Which discards `fill` and `need` write with a loud value instead of zero, so a texel the title reads before it writes it shows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DiscardPoison {
    #[default]
    None,
    /// The classes the table marks need 1.
    Need,
    /// What `need` leaves unzeroed.
    Skipped,
    All,
    /// Ids and id ranges of the table: `3,7,20-40`.
    Ids(Vec<(u32, u32)>),
}

impl DiscardPoison {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim() {
            "none" => Some(Self::None),
            "need" => Some(Self::Need),
            "skipped" => Some(Self::Skipped),
            "all" => Some(Self::All),
            ids => ids
                .split(',')
                .map(|part| {
                    let (lo, hi) = part.split_once('-').unwrap_or((part, part));
                    let (lo, hi) = (lo.trim().parse().ok()?, hi.trim().parse().ok()?);
                    (lo <= hi).then_some((lo, hi))
                })
                .collect::<Option<Vec<(u32, u32)>>>()
                .map(Self::Ids),
        }
    }
}

impl std::fmt::Display for DiscardPoison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Need => f.write_str("need"),
            Self::Skipped => f.write_str("skipped"),
            Self::All => f.write_str("all"),
            Self::Ids(ranges) => {
                let parts: Vec<String> = ranges.iter().map(|&(lo, hi)| if lo == hi { lo.to_string() } else { format!("{lo}-{hi}") }).collect();
                f.write_str(&parts.join(","))
            }
        }
    }
}

impl serde::Serialize for DiscardPoison {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for DiscardPoison {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        Self::parse(&text).ok_or_else(|| {
            serde::de::Error::custom(format!("`{text}` is not none, need, skipped, all or ids of discard_classes.txt like 3,7,20-40"))
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Deep {
    pub bare_every: u32,
    pub every: u32,
    pub slow_ms: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardDetail {
    #[default]
    Passes,
    Draws,
}

pengvin_core::choices!(CardDetail {
    CardDetail::Passes => "Passes",
    CardDetail::Draws => "Draws",
});

pengvin_core::choices!(rows FrameStart {
    FrameStart::Off => "Off",
    FrameStart::PresentTimed => "Present-Timed",
    FrameStart::GpuTimed => "GPU-Timed",
    FrameStart::GpuWait => "GPU Wait",
    FrameStart::AntiLag => "AMD Anti-Lag 2",
    FrameStart::Reflex => "NVIDIA Reflex",
});

pengvin_core::choices!(DiscardZero {
    DiscardZero::Each => "Each Range",
    DiscardZero::Fill => "Fill",
    DiscardZero::Need => "Where Needed",
});

pengvin_core::choices!(open DiscardPoison {
    DiscardPoison::None => "None",
    DiscardPoison::Need => "Needed",
    DiscardPoison::Skipped => "Skipped",
    DiscardPoison::All => "All",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dlss {
    #[default]
    Off,
    M,
}

pengvin_core::choices!(Dlss {
    Dlss::Off => "Off",
    Dlss::M => "Preset M",
});

#[derive(Debug, Clone, Default)]
pub struct Hdr {
    pub on: bool,
    /// Overrides the peak the display reports.
    pub peak: Option<PeakNits>,
    /// Overrides the compositor's reference white for PengVIn's own menus and HUD.
    pub ui_white: Option<WhiteNits>,
}

pengvin_core::bounded!(
    pub struct KeptMb(u64),
    megabytes if megabytes <= 1 << 20,
    "megabytes up to 1048576 (a terabyte)"
);

pengvin_core::bounded!(
    /// `display.frame_latency`: how many frames may be on the card at once. At 1 the flip wait of a frame waits for
    /// that frame itself, so a frame's time is its recording plus the card's work; at 2 it waits for the present
    /// before, and the CPU records the next frame while the card draws the one before (one frame more latency). Two is
    /// the most a swapchain of three images holds without the image being presented waiting for its own fence
    /// (`vk::swapchain::FRAMES_IN_FLIGHT`).
    pub struct FrameLatency(u32) = 1,
    frames if (1..=2).contains(&frames),
    "frames from 1 to 2"
);

impl Settings {
    pub fn for_tools() -> Self {
        let cache = pengvin_core::paths::configured("paths.cache").unwrap_or_else(pengvin_core::paths::cache_home);
        Self {
            cache: Place::new(cache),
            shader_cache_bytes: 16 << 30,
            splash: false,
            vsync: false,
            refresh_slots: false,
            xefg_async: true,
            frame_catch_up: true,
            fsr_frames: None,
            fsr_presenter: FsrPresenter::Amd,
            fsr_graphics_present: false,
            fsr_motion: FsrMotion::Off,
            world_mip_bias: 0.0,
            frame_generation_guard: false,
            frame_warp: false,
            hdr: Hdr::default(),
            present_limit: None,
            kept_mb: None,
            linear_readback: false,
            unified_nvidia: true,
            keep_free: 8 << 30,
            rt_cores: true,
            portable: Portable::default(),
            compute_lanes: true,
            affinity: Affinity::default(),
            world_draws: None,
            card_detail: CardDetail::default(),
            deep: Deep::default(),
            ray_tracing: true,
            ray_tracing_parts_off: 0,
            radiance_cache: false,
            fast_lighting: false,
            coarse_shading: false,
            load_ray_tracing: true,
            dlss: Dlss::Off,
            ngx: None,
            apex_nr: None,
            xefg: None,
            dlssg: None,
            frame_start: FrameStart::default(),
            frame_latency: FrameLatency::default(),
            discard: Discard::default(),
            marks: false,
            fast_shaders: Some(true),
            recoded_shaders: true,
            rdna1_spread_slots: true,
            rdna1_parallel_regions: true,
            rdna1_box_unroll: true,
            rdna1_box_keys: true,
            rdna1_reuse_batches: true,
            rdna1_stream_pushes: true,
            rdna1_compact_streams: true,
            fg_capture: None,
            fg_capture_sample: 0,
            upscaler_capture: None,
            benchmark_allow_fg: false,
            card: None,
        }
    }
}

static SETTINGS: Installed<Settings> = Installed::new();

pub fn install(settings: Settings) {
    if settings.frame_warp {
        pengvin_win32::look::enable();
    }
    SETTINGS.install(settings);
}

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_install(Settings::for_tools)
}

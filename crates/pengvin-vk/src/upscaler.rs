//! The upscaler the title's upscaling runs on, as the performance HUD names it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub mod presets;

// Snapshot the three independent Vulkan presentation paths at scene boundaries.
// A title present can go through a replacement swapchain, so count its output
// only at the actual Vulkan call. A paced batch may span a sample boundary.
static RENDERED: AtomicU64 = AtomicU64::new(0);
static DIRECT: AtomicU64 = AtomicU64::new(0);
static PACED: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static FP8_WANTED: AtomicBool = AtomicBool::new(false);
static XESS_WANTED: AtomicBool = AtomicBool::new(false);
static XESS_OPTIONAL: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub image: u64,
    pub description: [u32; 8],
}

pub fn upscaler_dispatched(recorded: bool) {
    if recorded {
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn upscaler_dispatches() -> u64 {
    DISPATCHES.load(Ordering::Relaxed)
}

pub fn want_fp8() {
    FP8_WANTED.store(true, Ordering::Relaxed);
}

pub(crate) fn fp8_wanted() -> bool {
    FP8_WANTED.load(Ordering::Relaxed)
}

pub fn offer_xess() {
    XESS_OPTIONAL.store(true, Ordering::Release);
}

pub(crate) fn xess_offered() -> bool {
    xess_requested() || XESS_OPTIONAL.load(Ordering::Acquire)
}

pub fn request_xess() {
    XESS_WANTED.store(true, Ordering::Release);
}

pub(crate) fn xess_requested() -> bool {
    XESS_WANTED.load(Ordering::Acquire)
}

pub(crate) fn rendered(direct: bool) {
    if direct {
        DIRECT.fetch_add(1, Ordering::Relaxed);
    }
    RENDERED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn paced() {
    PACED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn generation_state() -> (crate::vk::framegen::FrameGen, u64) {
    crate::vk::dlssg::state().unwrap_or_else(crate::vk::framegen::state)
}

pub fn scene_stamp() -> String {
    let rendered = RENDERED.load(Ordering::Relaxed);
    let direct = DIRECT.load(Ordering::Relaxed);
    let paced = PACED.load(Ordering::Relaxed);
    let amd = pengvin_win32::vk_thunk::dll_presents();
    let generated = generation_state().1;
    let dispatches = upscaler_dispatches();
    let provider = runs().map_or_else(|| "none".into(), |r| r.name.replace(' ', "_"));
    format!(" rendered={rendered} direct={direct} paced={paced} amd={amd} generated={generated} dispatches={dispatches} provider={provider}")
}



/// What an upscaler context was made on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Runs {
    /// "FSR 4.1.2": the provider AMD's DLL names, behind the family.
    pub name: String,
    /// "Quality · FP8": the preset asked for and the model the provider runs, where known.
    pub note: String,
}

static RUNS: Mutex<Option<Runs>> = Mutex::new(None);

pub fn fsr(provider: &str, model: &str, preset: Option<&str>) -> Provider {
    let runs = describe(provider, model, preset);
    *RUNS.lock().unwrap_or_else(|e| e.into_inner()) = Some(runs);
    match provider.split('.').next() {
        Some("3") => Provider::Fsr3,
        Some("4") => Provider::Fsr4,
        _ => Provider::Unknown,
    }
}

pub fn xess(version: &str, quality: &str) {
    let mut runs = describe("", "none", Some(quality));
    runs.name = format!("XeSS {version}");
    *RUNS.lock().unwrap_or_else(|e| e.into_inner()) = Some(runs);
    dispatched(Provider::Xess);
}

pub fn destroyed() {
    dispatched(Provider::Unknown);
    *RUNS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Provider {
    Unknown,
    Fsr3,
    Fsr4,
    Dlss,
    Xess,
}

static ACTIVE: AtomicU64 = AtomicU64::new(0);

pub fn dispatched(provider: Provider) {
    mark(provider as u64);
}

pub fn dlss(model: presets::Active) {
    mark(Provider::Dlss as u64 | ((model as u64) << 8));
}

fn mark(tag: u64) {
    let _ = ACTIVE.try_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
        (old & 0xffff != tag).then(|| (old & !0xffff).wrapping_add(65536) | tag)
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Dispatch(u64);

pub fn dispatch() -> Dispatch {
    Dispatch(ACTIVE.load(Ordering::Relaxed))
}

impl Dispatch {
    pub fn dlss(self) -> presets::Active {
        use presets::Active;
        Active::ALL.into_iter().find(|&p| p as u8 == (self.0 >> 8) as u8).unwrap_or(Active::M)
    }

    pub fn provider(self) -> Provider {
        match self.0 as u8 {
            n if n == Provider::Fsr3 as u8 => Provider::Fsr3,
            n if n == Provider::Fsr4 as u8 => Provider::Fsr4,
            n if n == Provider::Dlss as u8 => Provider::Dlss,
            n if n == Provider::Xess as u8 => Provider::Xess,
            _ => Provider::Unknown,
        }
    }
}

pub(crate) fn runs() -> Option<Runs> {
    let active = dispatch();
    match active.provider() {
        Provider::Dlss => {
            let model = active.dlss();
            let (name, note) = model.name().split_once(" Preset ").unwrap();
            Some(Runs { name: name.into(), note: format!("Preset {note}") })
        }
        _ => RUNS.lock().unwrap_or_else(|e| e.into_inner()).clone(),
    }
}

/// The frame generation AMD's DLL runs, as the HUD names it: "FSR 4.0.1" and "ML" for the
/// machine-learned generation FSR 4 brings, "FSR 3.1.5" and "Optical flow" before it.
pub(crate) fn frame_generation() -> Option<Runs> {
    if let Some((mode, shown)) = crate::vk::dlssg::current() {
        let name = match mode {
            crate::vk::dlssg::Mode::Xefg => "XeFG".into(),
            crate::vk::dlssg::Mode::Apex => "Apex NR".into(),
            crate::vk::dlssg::Mode::Fsr => "FSR MFG".into(),
            _ => format!("DLSS {mode:?}"),
        };
        return Some(Runs { name, note: format!("{shown}×") });
    }
    crate::vk::framegen::provider().map(|provider| describe_frame_generation(&provider))
}

fn describe_frame_generation(provider: &str) -> Runs {
    let version = provider.split_whitespace().next().unwrap_or_default();
    let major = version.split('.').next().and_then(|major| major.parse::<u32>().ok());
    let Some(major) = major else {
        let name = if provider.is_empty() { "FSR" } else { provider };
        return Runs { name: name.to_owned(), note: String::new() };
    };
    let note = if major >= 4 { "ML" } else { "Optical flow" };
    Runs { name: format!("FSR {version}"), note: note.to_owned() }
}

fn describe(provider: &str, model: &str, preset: Option<&str>) -> Runs {
    let provider = provider.split_whitespace().next().unwrap_or_default();
    let name = if provider.is_empty() {
        "FSR".to_owned()
    } else {
        format!("FSR {provider}")
    };
    let model = match model {
        "fp8" => Some("FP8"),
        "int8" => Some("INT8"),
        "int8_rdna2" => Some("INT8 RDNA 2"),
        "lite" => Some("Lite"),
        _ => None,
    }
    .map(str::to_owned);
    let note = [preset.map(str::to_owned), model]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" \u{b7} ");
    Runs { name, note }
}

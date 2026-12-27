#![allow(unsafe_code)]

use pengvin_hle::modules::fidelityfx::models::Fsr4Model;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use pengvin_game::frame_rate::Interval;
use pengvin_game::graphics_settings::Graphics;
use pengvin_game::resolution::{Output, Upscaler};
use pengvin_gpu::vk::dlssnr;
use pengvin_gpu::settings::FrameStart;
use pengvin_gpu::external::rr;
use pengvin_gpu::external::dlss::{Active, Preset, Reconstruction};
use pengvin_probe::Mutex;
use crate::settings::{AntiAliasing, AspectRatio, FogSmoothing, FrameGeneration, MenuFrameRate, NeuralHistory, NeuralLayers, NeuralModel, NeuralStrength, NeuralStyle, RayTracing, SmallObjects, TextureDetail};
use pengvin_game::{haptics, pad_effects};
use crate::tree_lod;
pub use crate::tree_lod::scale as tree_lod_distance;

use super::gameplay_fov::{self, Cam};
use super::shared::{self, Rows};

pub(super) mod console;
pub(super) mod draft;

#[derive(Clone, Copy, PartialEq)]
enum Write {
    Pick,
    Inherit,
}

impl Write {
    fn adjust<T>(self, value: T, slider: impl FnOnce(T) -> T) -> T {
        match self {
            Self::Pick => slider(value),
            Self::Inherit => value,
        }
    }

    fn save<T: serde::Serialize>(self, key: &'static str, value: Option<T>) {
        queue(key, value.filter(|_| self == Self::Pick));
    }
}

fn on(value: f32, [min, max, step]: [f32; 3]) -> f32 {
    let ticks = step.recip();
    ((value * ticks).round() / ticks).clamp(min, max)
}

pub const LOD_STEPS: [f32; 3] = [0.25, 3.0, 0.05];
pub const GRASS_STEPS: [f32; 3] = [0.25, 2.0, 0.05];
pub const BLUR_SCALE_STEPS: [f32; 3] = [0.0, 2.0, 0.25];
pub const SENSITIVITY_STEPS: [f32; 3] = [0.05, 3.0, 0.01];

// The shared settings, seeded from the resolved config by `seed`.
static WINDOW_MODE: AtomicI32 = AtomicI32::new(0);
static ASPECT_RATIO: AtomicI32 = AtomicI32::new(0);
enum OutputEdit {
    Unchanged,
    Pick(Option<Output>),
}

struct OutputChoice {
    confirmed: Option<Output>,
    edit: OutputEdit,
    prior_aspect: Option<i32>,
    reset_aspect: bool,
}

impl OutputChoice {
    fn selected(&self) -> Option<Output> {
        match self.edit {
            OutputEdit::Unchanged => self.confirmed,
            OutputEdit::Pick(value) => value.or(inherited_settings().display.output),
        }
    }

    fn needs_confirm(&self, live: (u32, u32)) -> bool {
        let selected = self.selected();
        selected != self.confirmed && live != (0, 0) && output_pixels(selected, live) != live
    }
}

static OUTPUT: Mutex<OutputChoice> = Mutex::new(OutputChoice { confirmed: None, edit: OutputEdit::Unchanged, prior_aspect: None, reset_aspect: false });
/// The frame rate cap the page holds: the slider's, or config.toml's until the slider is moved.
static FRAME_RATE: Mutex<Interval> = Mutex::new(Interval::Ms(10.0));
static VSYNC_ENABLED: AtomicBool = AtomicBool::new(false);
pub const GAMMA: u32 = 1;
pub const TAA: u32 = 2;
pub const BLUR: u32 = 4;
pub const BLUR_SCALE: u32 = 8;
/// The title's lodScale: the Level of Detail row, `graphics.lod_scale`.
pub const LOD: u32 = 16;
/// The title's small-object size: the Small Objects row.
pub const SMALL_OBJECTS: u32 = 32;
/// The title's global illumination, which follows ray-traced lighting.
pub const GI: u32 = 64;
/// The title's grassLod: the Grass Detail Distance row, `graphics.grass_lod`.
pub const GRASS: u32 = 128;
/// The fields the engine writes over what the title holds: what config.toml sets at launch, and each row changed.
static OVERRIDES: AtomicU32 = AtomicU32::new(0);
/// The fields changed on the page this run.
static PICKED: AtomicU32 = AtomicU32::new(0);

pub fn overrides() -> u32 {
    OVERRIDES.load(Ordering::Acquire)
}

fn change(field: u32) {
    PICKED.fetch_or(field, Ordering::Release);
    OVERRIDES.fetch_or(field, Ordering::Release);
    super::engine::mark_engine_dirty(field);
}

/// The title's gamma, 0 to 30: `display.gamma`'s, or the title's own once the engine has read it.
static GAMMA_BITS: AtomicU32 = AtomicU32::new(0x4170_0000);

/// The FOV rows (`gameplay_fov::Cam` order): horizontal degrees at 16:9, 0 = the title's own FOV.
static FOV_DEGREES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static HUD_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
static MINIMAP_ZOOM: AtomicI32 = AtomicI32::new(0);
/// `input.mouse_sensitivity` and `input.mouse_aim_sensitivity`, in that order; 1.0 each by default.
static SENSITIVITY_BITS: [AtomicU32; 2] = [const { AtomicU32::new(0x3f80_0000) }; 2];
const SENSITIVITY_KEYS: [&str; 2] = [shared::MOUSE_SENSITIVITY, shared::AIM_SENSITIVITY];

static UPSCALER_BACKEND: AtomicI32 = AtomicI32::new(0);
static UPSCALER_QUALITY: AtomicI32 = AtomicI32::new(2);
static FSR4_MODEL: AtomicI32 = AtomicI32::new(0);
static DLSS_MODEL: OnceLock<Mutex<(Preset, Reconstruction)>> = OnceLock::new();
static FG_MODE: AtomicI32 = AtomicI32::new(0);
static FG_BACKEND: AtomicI32 = AtomicI32::new(0);
static FRAME_START: AtomicI32 = AtomicI32::new(1);
static DEPTH_OF_FIELD: AtomicBool = AtomicBool::new(true);
static ADVANCED_GRAPHICS: AtomicBool = AtomicBool::new(false);

/// The title's anti-aliasing, 0 Off, 1 TAA, 2 TAA 2: `display.anti_aliasing`'s, or the title's own once read.
static TAA_MODE: AtomicI32 = AtomicI32::new(2);
static MOTION_BLUR: AtomicBool = AtomicBool::new(true);
static MOTION_BLUR_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
static LOD_SCALE_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
static GRASS_LOD_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
/// `display.ray_tracing` as `RayTracing::ALL`'s index, and the Custom parts in `Part::ALL`'s order.
static RAY_TRACING: AtomicI32 = AtomicI32::new(0);
static RAY_TRACED: [AtomicBool; 3] = [AtomicBool::new(true), AtomicBool::new(true), AtomicBool::new(true)];
/// The Small Objects row: an index into `SmallObjects::ALL`.
static SMALL_OBJECTS_ROW: AtomicI32 = AtomicI32::new(0);
static NEURAL_MODEL: AtomicI32 = AtomicI32::new(0);
static NEURAL_LAYERS: AtomicI32 = AtomicI32::new(0);
static HDR_MODE: AtomicI32 = AtomicI32::new(0);

static VERBOSE_LOGGING: AtomicBool = AtomicBool::new(false);

/// The pause menu's own file from before every row was a config.toml key: a run moves what it holds into
/// config.toml (`ini_move`).
pub const INI: &str = "pengvin-menu.ini";

pub(super) fn entries(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.lines().filter_map(|raw| {
        let line = raw
            .split('#').next().unwrap_or("")
            .split("//").next().unwrap_or("")
            .split(';').next().unwrap_or("")
            .trim();
        let (k, v) = line.split_once('=')?;
        Some((k.trim(), v.trim()))
    })
}

// Frame rate and VSync picked in the menu this run. Until one is, the title runs at the config's, as it booted.
static PICKED_FRAME_RATE: AtomicBool = AtomicBool::new(false);
static PICKED_VSYNC: AtomicBool = AtomicBool::new(false);

pub fn picked_frame_rate() -> bool { PICKED_FRAME_RATE.load(Ordering::Acquire) }
pub fn picked_vsync() -> bool { PICKED_VSYNC.load(Ordering::Acquire) }

#[derive(Debug, Clone, Copy, PartialEq)]
struct Applied {
    window: i32,
    interval: Interval,
    vsync: bool,
}

static BOOT_APPLIED: OnceLock<Applied> = OnceLock::new();

/// What runs once the page's picks are applied: a picked "title timing", an unpicked key or the boot cap's own row
/// (a written 16.667 is 1000/60) keeps the boot pacing.
fn applied(boot: Applied, window: i32, interval: Option<Interval>, vsync: Option<bool>) -> Applied {
    Applied {
        window,
        interval: match interval {
            Some(Interval::Ms(ms)) if !shared::same_interval(Interval::Ms(ms), boot.interval) => Interval::Ms(ms),
            _ => boot.interval,
        },
        vsync: vsync.unwrap_or(boot.vsync),
    }
}

fn different_upscaler(backend: i32, quality: i32, model: i32, preset: i32) -> bool {
    let boot = draft::Of(crate::settings::get());
    let initial = boot.0.display.upscaler as i32;
    let changed = |(b, q)| b != initial || (b != Upscaler::Off as i32 && q != boot.upscaler_quality());
    let other_network = backend == Upscaler::Fsr4 as i32 && model != boot.fsr4_model();
    let other_preset = backend == Upscaler::Dlss as i32 && preset != boot.dlss_preset();
    changed((backend, quality)) || other_network || other_preset || super::ultrawide::running_upscaler().is_some_and(changed)
}

fn different_pacing(window: i32, interval: Interval, vsync: bool, start: i32) -> bool {
    BOOT_APPLIED.get().is_some_and(|&boot| {
        start != draft::Of(crate::settings::get()).frame_start() || applied(boot, window, Some(interval), Some(vsync)) != boot
    })
}

fn graphics_changed(detail: i32, mode: i32, parts: [bool; 3], small: i32) -> bool {
    let boot = draft::Of(crate::settings::get());
    let display = &boot.0.display;
    let mode = crate::settings::RayTracing::ALL[mode as usize];
    live_output() != super::engine::boot_output_size()
        || output_unconfirmed()
        || detail != boot.texture_detail()
        || small != boot.small_objects()
        || mode != display.ray_tracing
        || crate::settings::parts_off(mode, parts) != display.ray_tracing_parts_off()
}

/// Changes to the shared settings not yet written to config.toml: a value, or None to remove the key.
#[derive(Default)]
struct Pending {
    changes: BTreeMap<&'static str, Option<toml::Value>>,
    hud_press: bool,
}

static PENDING: Mutex<Pending> = Mutex::new(Pending { changes: BTreeMap::new(), hud_press: false });

struct Labelled<T> {
    rows: Rows<T>,
    /// Each row's label as the stepper shows it, NUL-ended.
    labels: Vec<&'static [u8]>,
}

impl<T> Labelled<T> {
    fn new(rows: Rows<T>) -> Self {
        let labels = rows
            .labels
            .iter()
            .map(|label| &*Box::leak(format!("{label}\0").into_bytes().into_boxed_slice()))
            .collect();
        Self { rows, labels }
    }
}

/// The output rows of each Aspect Ratio row, made the first time that aspect is picked.
static OUTPUT_ROWS: [OnceLock<Labelled<Option<Output>>>; AspectRatio::ALL.len()] = [const { OnceLock::new() }; AspectRatio::ALL.len()];

/// The width over height the output rows are at: the Aspect Ratio row's, and the monitor's on Auto.
fn output_aspect(aspect_row: i32) -> f32 {
    aspect_ratio_value(aspect_row).unwrap_or_else(|| {
        let (w, h) = pengvin_win32::window::screen_size().unwrap_or((1920, 1080));
        w as f32 / h.max(1) as f32
    })
}

fn output_rows_at(aspect_row: i32) -> &'static Labelled<Option<Output>> {
    let configs = [crate::settings::get().display.output, inherited_settings().display.output];
    OUTPUT_ROWS[aspect_row.clamp(0, LAST_ASPECT) as usize].get_or_init(|| Labelled::new(shared::output_rows(output_aspect(aspect_row), &configs)))
}

fn output_rows() -> &'static Labelled<Option<Output>> {
    output_rows_at(aspect_ratio())
}

static RAY_REGENERATION: AtomicBool = AtomicBool::new(false);
static FULL_REFLECTIONS: AtomicBool = AtomicBool::new(false);

static SEEDED: std::sync::Once = std::sync::Once::new();

/// The shared settings as the run resolved them, once.
pub(super) fn seed() {
    SEEDED.call_once(|| {
        let settings = crate::settings::get();
        let display = &settings.display;
        let of = draft::Of(settings);
        seed_picture(settings);
        WINDOW_MODE.store(of.window_mode(), Ordering::SeqCst);
        OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).confirmed = display.output;
        store_frame_rate(of.frame_rate_interval());
        VSYNC_ENABLED.store(of.vsync_enabled(), Ordering::SeqCst);
        UPSCALER_BACKEND.store(display.upscaler as i32, Ordering::SeqCst);
        UPSCALER_QUALITY.store(of.upscaler_quality(), Ordering::SeqCst);
        FG_BACKEND.store(display.frame_generation as i32, Ordering::SeqCst);
        FG_MODE.store(of.frame_gen_mode(), Ordering::SeqCst);
        NEURAL_MODEL.store(of.neural_model(), Ordering::SeqCst);
        NEURAL_LAYERS.store(of.neural_layers(), Ordering::SeqCst);
        HDR_MODE.store(of.hdr_mode(), Ordering::SeqCst);
        FRAME_START.store(shared::frame_start_row(display.frame_start), Ordering::SeqCst);
        crate::vignette::set(of.vignette());
        pengvin_gpu::vk::compose::grade::set(of.colour_filter());
        pengvin_gpu::external::water::set(of.water_filter());
        FogSmoothing::at(of.fog_smoothing()).apply();
        MenuFrameRate::at(of.menu_frame_rate()).apply();
        RAY_REGENERATION.store(of.ray_regeneration(), Ordering::SeqCst);
        FULL_REFLECTIONS.store(display.full_reflections, Ordering::SeqCst);
        DEPTH_OF_FIELD.store(of.depth_of_field(), Ordering::SeqCst);
        ADVANCED_GRAPHICS.store(of.advanced_graphics(), Ordering::SeqCst);
        let boot = Applied {
            window: window_mode(),
            interval: display.frame_interval,
            vsync: display.vsync,
        };
        let _ = BOOT_APPLIED.set(boot);
        FSR4_MODEL.store(of.fsr4_model(), Ordering::SeqCst);
        RAY_TRACING.store(of.ray_tracing(), Ordering::SeqCst);
        for (part, on) in RAY_TRACED.iter().zip(ray_traced_of(display)) {
            part.store(on, Ordering::SeqCst);
        }
        SMALL_OBJECTS_ROW.store(of.small_objects(), Ordering::SeqCst);
    });
    publish_performance_settings();
}

struct Picture {
    lod: f32,
    grass: f32,
    blur: bool,
    blur_scale: f32,
}

/// The [graphics] values a run starts with: what config.toml sets, else what its preset gives.
fn picture_of(settings: &crate::settings::Settings) -> Picture {
    let preset = Graphics::preset_values(settings.graphics.preset);
    let own = &settings.graphics;
    Picture {
        lod: own.lod_scale.or(preset.lod_scale).unwrap_or(1.0),
        grass: own.grass_lod.or(preset.grass_lod).unwrap_or(1.0),
        blur: own.motion_blur.or(preset.motion_blur).unwrap_or(true),
        blur_scale: own.motion_blur_scale.or(preset.motion_blur_scale).unwrap_or(1.0),
    }
}

/// The rows past the shared ones, as config.toml gives them; a key it leaves unset keeps the title's own.
fn seed_picture(settings: &crate::settings::Settings) {
    let display = &settings.display;
    let mut fields = 0;
    if let Some(gamma) = display.gamma {
        GAMMA_BITS.store((gamma.title() as f32).to_bits(), Ordering::SeqCst);
        fields |= GAMMA;
    }
    if let Some(aa) = display.anti_aliasing {
        TAA_MODE.store(aa as i32, Ordering::SeqCst);
        fields |= TAA;
    }
    let of = draft::Of(settings);
    LOD_SCALE_BITS.store(of.lod_scale().to_bits(), Ordering::SeqCst);
    GRASS_LOD_BITS.store(of.grass_lod().to_bits(), Ordering::SeqCst);
    MOTION_BLUR.store(of.motion_blur(), Ordering::SeqCst);
    MOTION_BLUR_SCALE_BITS.store(of.motion_blur_scale().to_bits(), Ordering::SeqCst);
    // The title's parser keeps lodScale and grassLod at 1.0 at most: the engine writes what config.toml asks.
    if settings.graphics.lod_scale.is_some() {
        fields |= LOD;
    }
    if settings.graphics.grass_lod.is_some() {
        fields |= GRASS;
    }
    let fov = [of.fov_third_foot(), of.fov_third_vehicle(), of.fov_first_foot(), of.fov_first_vehicle()];
    for (degrees, value) in FOV_DEGREES.iter().zip(fov) {
        degrees.store(value as u32, Ordering::SeqCst);
    }
    HUD_SCALE_BITS.store(of.hud_scale().to_bits(), Ordering::SeqCst);
    for (bits, value) in SENSITIVITY_BITS.iter().zip([of.mouse_sensitivity(), of.aim_sensitivity()]) {
        bits.store(value.to_bits(), Ordering::SeqCst);
    }
    MINIMAP_ZOOM.store(of.minimap_zoom(), Ordering::SeqCst);
    tree_lod::set(of.tree_lod_distance());
    ASPECT_RATIO.store(display.aspect_ratio.row(), Ordering::SeqCst);
    VERBOSE_LOGGING.store(of.verbose_logging(), Ordering::SeqCst);
    OVERRIDES.fetch_or(fields, Ordering::Release);
}

/// What the engine read the title holding at boot, for the rows config.toml leaves to the title.
pub(super) fn title_picture(gamma: u32, taa: u32) {
    if overrides() & GAMMA == 0 {
        GAMMA_BITS.store((gamma.min(30) as f32).to_bits(), Ordering::SeqCst);
    }
    if overrides() & TAA == 0 {
        TAA_MODE.store(taa.min(2) as i32, Ordering::SeqCst);
    }
}

/// Whether a `--set` gave `key` for this run: it wins over config.toml on the next launch too.
pub fn pinned(key: &str) -> bool {
    crate::settings::written().is_some_and(|written| written.pinned.iter().any(|pinned| pinned == key))
}

/// Writes `value` (None removes the key) to config.toml when the menu next saves.
pub(super) fn queue<T: serde::Serialize>(key: &'static str, value: Option<T>) {
    queue_change(key, value, false);
}

fn queue_change<T: serde::Serialize>(key: &'static str, value: Option<T>, hud_press: bool) {
    let value = value.and_then(|value| pengvin_core::config::shown(&value));
    if pinned(key) {
        super::log(&format!("config: {key} is saved to config.toml, but this run's --set gives it and wins on the next launch too"));
    }
    if let Ok(mut pending) = PENDING.lock() {
        crate::run::console::changed(key, &value);
        pending.changes.insert(key, value);
        if key == shared::PERF_HUD {
            pending.hud_press = hud_press;
        }
    }
    publish_performance_settings();
}

fn performance_settings() -> pengvin_core::diagnostics::perf::Settings {
    use pengvin_core::diagnostics::perf::{FrameGeneration as Generation, FrameStart as Start, HdrMode, RayTracing, Settings, Upscaler as Shown};
    let (width, height) = live_output();
    let generation = frame_gen_backend();
    Settings {
        output: [width, height],
        fullscreen: window_mode() == 0,
        vsync: vsync_enabled(),
        hdr: match hdr_mode() {
            1 => HdrMode::Off,
            2 => HdrMode::On,
            _ => HdrMode::Auto,
        },
        frame_limit_mhz: match frame_rate_interval() {
            Interval::Ms(ms) if ms > 0.0 => (1_000_000.0 / ms).round() as u32,
            _ => 0,
        },
        upscaler: match super::gpu_caps::upscaler(upscaler_backend()) {
            Upscaler::Off => Shown::Native,
            Upscaler::Dlss => Shown::Dlss,
            Upscaler::Fsr3 => Shown::Fsr3,
            Upscaler::Fsr4 => Shown::Fsr4,
            Upscaler::Xess => Shown::Xess,
            Upscaler::Title => Shown::BuiltIn,
        },
        upscaler_quality: upscaler_quality() as u8,
        frame_generation: match generation {
            1 => Generation::Fsr,
            2 => Generation::DlssLite,
            3 => Generation::DlssFull,
            4 => Generation::Xefg,
            5 => Generation::ApexNr,
            _ => Generation::Off,
        },
        multiplier: if generation == 0 { 1 } else { frame_gen_mode() as u8 + 2 },
        frame_start: match shared::frame_start_of(frame_start()) {
            FrameStart::Off => Start::Off,
            FrameStart::PresentTimed => Start::PresentTimed,
            FrameStart::GpuTimed => Start::GpuTimed,
            FrameStart::GpuWait => Start::GpuWait,
            FrameStart::AntiLag | FrameStart::Reflex => Start::AntiLag,
        },
        ray_tracing: match ray_tracing_mode() {
            crate::settings::RayTracing::On => RayTracing::On,
            crate::settings::RayTracing::Minimal => RayTracing::Off,
            crate::settings::RayTracing::Custom => RayTracing::Custom,
        },
        ray_traced_parts: (0..3).fold(0, |parts, part| parts | u8::from(ray_traced(part)) << part),
        anti_aliasing: taa_mode() as u8,
        texture_detail: texture_detail() as u8,
        small_objects: small_objects() as u8,
        lod_scale: lod_scale(),
        grass_lod: grass_lod(),
        motion_blur: motion_blur(),
        depth_of_field: depth_of_field(),
    }
}

fn publish_performance_settings() {
    if pengvin_core::diagnostics::perf::title::on() && SEEDED.is_completed() {
        pengvin_core::diagnostics::perf::title::settings(&performance_settings());
    }
}

/// The shared settings the next launch gets once the menu removes a key: the file's top part when the run reads a
/// profile (only the profile's part loses the key), the config's defaults otherwise.
/// Read once, when the rows are built: the rows and every reset then agree on it, even if the file changes
/// during the run.
pub(super) fn inherited_settings() -> &'static crate::settings::Settings {
    static INHERITED: OnceLock<crate::settings::Settings> = OnceLock::new();
    INHERITED.get_or_init(|| inherited_from(crate::settings::written()))
}

fn inherited_from(written: Option<&crate::settings::Written>) -> crate::settings::Settings {
    let top = written
        .filter(|written| written.profile.is_some())
        .and_then(|written| crate::settings::resolve(Some(&written.file), None, &[]).ok());
    let (mut settings, origins) = top.map(|r| (r.settings, r.origins)).unwrap_or_default();
    settings.apply_gpu_defaults(&origins, crate::settings::selected_gpu());
    settings
}

pub fn window_mode() -> i32 {
    pengvin_win32::window::fullscreen().map_or_else(|| WINDOW_MODE.load(Ordering::Relaxed).clamp(0, 1), |on| i32::from(!on))
}
fn set_window_mode(v: i32, write: Write) {
    let c = v.clamp(0, 1);
    WINDOW_MODE.store(c, Ordering::SeqCst);
    write.save(shared::FULLSCREEN, Some(c != super::display::MODE_WINDOWED));
    super::display::apply_live(c);
}

pub const LAST_ASPECT: i32 = AspectRatio::ALL.len() as i32 - 1;

pub fn aspect_ratio() -> i32 { ASPECT_RATIO.load(Ordering::Relaxed) }
pub fn set_aspect_ratio(v: i32) {
    edit_aspect_ratio(v, false);
}

fn edit_aspect_ratio(v: i32, reset: bool) {
    let aspect = v.clamp(0, LAST_ASPECT);
    let mut output = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    let old = ASPECT_RATIO.swap(aspect, Ordering::SeqCst);
    output.reset_aspect = reset;
    if old == aspect {
        return;
    }
    output.prior_aspect.get_or_insert(old);
    let target = output_aspect(aspect);
    if let Some(Output::Size(w, h)) = output.selected()
        && w as f32 / h as f32 != target
        && let Some(moved) = shared::nearest_size(h, target)
        && moved != Output::Size(w, h)
    {
        output.edit = OutputEdit::Pick(Some(moved));
    }
}
pub fn aspect_ratio_name(v: i32) -> &'static str {
    AspectRatio::ALL.get(v as usize).unwrap_or(&AspectRatio::Auto).label()
}
pub fn aspect_ratio_value(v: i32) -> Option<f32> {
    Some(match AspectRatio::ALL.get(v as usize)? {
        AspectRatio::Auto => return None,
        AspectRatio::Wide => 16.0 / 9.0,
        AspectRatio::Sixteen => 16.0 / 10.0,
        AspectRatio::Ultrawide => 21.0 / 9.0,
        AspectRatio::SuperUltrawide => 32.0 / 9.0,
        AspectRatio::Square => 4.0 / 3.0,
        AspectRatio::Laptop => 3.0 / 2.0,
    })
}

pub fn output_res_preset() -> i32 {
    let selected = OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).selected();
    shared::output_index(&output_rows().rows, selected) as i32
}
pub fn output_res_last() -> i32 { output_rows().rows.last() }
pub fn output_res_name(v: i32) -> &'static str { output_rows().rows.labels.get(v as usize).map_or("", String::as_str) }
pub fn output_res_label(v: i32) -> Option<&'static [u8]> { output_rows().labels.get(usize::try_from(v).ok()?).copied() }
/// The output size of row `v`: None is the title's own choice.
pub fn output_res_value(v: i32) -> Option<Output> { output_rows().rows.value(v) }
pub fn set_output_res_preset(v: i32) {
    pick_output(output_res_value(v.clamp(0, output_res_last())));
}

fn pick_output(value: Option<Output>) {
    OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).edit = OutputEdit::Pick(value);
}

static LIVE_OUTPUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn output_applied(w: u32, h: u32) {
    LIVE_OUTPUT.store(u64::from(w) << 32 | u64::from(h), Ordering::Release);
    pengvin_win32::window::set_picture(w, h);
    publish_performance_settings();
}

pub(super) fn live_output() -> (u32, u32) {
    match LIVE_OUTPUT.load(Ordering::Acquire) {
        0 => super::engine::boot_output_size(),
        packed => ((packed >> 32) as u32, packed as u32),
    }
}

fn output_pixels(value: Option<Output>, live: (u32, u32)) -> (u32, u32) {
    super::menu_output(value, aspect_ratio_value(aspect_ratio())).unwrap_or(live)
}

pub fn output_unconfirmed() -> bool {
    OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).needs_confirm(live_output())
}

pub fn picked_output_changes_live() -> bool {
    let value = OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).selected();
    let live = live_output();
    let (w, h) = output_pixels(value, live);
    (w, h) == live || super::output_changes_live(w, h)
}

pub fn finish_output(confirmed: bool) {
    let live = live_output();
    let mut output = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
    let needs_confirm = output.needs_confirm(live);
    let selected = output.selected();
    let edit = std::mem::replace(&mut output.edit, OutputEdit::Unchanged);
    let reset = std::mem::take(&mut output.reset_aspect);
    let prior = output.prior_aspect.take();
    if needs_confirm && !confirmed {
        if let Some(old) = prior {
            ASPECT_RATIO.store(old, Ordering::SeqCst);
        }
        return;
    }
    if reset || prior.is_some_and(|old| old != aspect_ratio()) {
        queue(shared::ASPECT_RATIO, (!reset).then(|| AspectRatio::at(aspect_ratio())));
    }
    let OutputEdit::Pick(value) = edit else { return };
    output.confirmed = selected;
    drop(output);
    queue(shared::OUTPUT, value);
    let (w, h) = output_pixels(selected, live);
    if needs_confirm && super::output_changes_live(w, h) {
        super::engine::request_output(w, h);
        super::display::apply_live(window_mode());
    }
}

fn store_frame_rate(interval: Interval) {
    if let Ok(mut held) = FRAME_RATE.lock() {
        *held = interval;
    }
}

pub fn frame_rate_interval() -> Interval { FRAME_RATE.lock().map_or(Interval::Ms(0.0), |held| *held) }
pub fn frame_rate_name() -> String { shared::rate_name(frame_rate_interval()) }
fn set_frame_rate_interval(picked: Interval, write: Write) {
    store_frame_rate(picked);
    PICKED_FRAME_RATE.store(true, Ordering::Release);
    let written = match picked {
        Interval::Ms(ms) => Interval::Ms(shared::written_ms(ms)),
        title => title,
    };
    write.save(shared::FRAME_INTERVAL, Some(written));
}

pub fn vsync_enabled() -> bool { VSYNC_ENABLED.load(Ordering::Relaxed) }
fn set_vsync_enabled(v: bool, write: Write) {
    VSYNC_ENABLED.store(v, Ordering::SeqCst);
    PICKED_VSYNC.store(true, Ordering::Release);
    write.save(shared::VSYNC, Some(v));
}

pub fn frame_generation() -> bool { pengvin_gpu::frame_generation_running() }

pub fn gamma() -> f32 { f32::from_bits(GAMMA_BITS.load(Ordering::Relaxed)) }
fn set_gamma(v: f32, write: Write) {
    let v = write.adjust(v, |v| on(v, crate::settings::Gamma::STEPS));
    GAMMA_BITS.store(v.to_bits(), Ordering::SeqCst);
    change(GAMMA);
    write.save(shared::GAMMA, crate::settings::Gamma::new(v as u32).ok());
}
/// The FOV row of `cam`: horizontal degrees at 16:9, 0 = "Title Default" (nothing written).
pub fn fov_degrees(cam: Cam) -> u32 { FOV_DEGREES[cam as usize].load(Ordering::Relaxed) }
fn set_fov_degrees(cam: Cam, deg: u32, write: Write) {
    let deg = write.adjust(deg, gameplay_fov::snap_degrees);
    FOV_DEGREES[cam as usize].store(deg, Ordering::SeqCst);
    gameplay_fov::note_changed(cam, deg);
    write.save(shared::FOV[cam as usize], crate::settings::Fov::new(deg).ok());
}
pub fn fov_third_foot() -> i32 { fov_degrees(Cam::ThirdFoot) as i32 }
fn set_fov_third_foot(v: i32, write: Write) { set_fov_degrees(Cam::ThirdFoot, v.max(0) as u32, write) }
pub fn fov_third_vehicle() -> i32 { fov_degrees(Cam::ThirdVehicle) as i32 }
fn set_fov_third_vehicle(v: i32, write: Write) { set_fov_degrees(Cam::ThirdVehicle, v.max(0) as u32, write) }
pub fn fov_first_foot() -> i32 { fov_degrees(Cam::FirstFoot) as i32 }
fn set_fov_first_foot(v: i32, write: Write) { set_fov_degrees(Cam::FirstFoot, v.max(0) as u32, write) }
pub fn fov_first_vehicle() -> i32 { fov_degrees(Cam::FirstVehicle) as i32 }
fn set_fov_first_vehicle(v: i32, write: Write) { set_fov_degrees(Cam::FirstVehicle, v.max(0) as u32, write) }

pub fn hud_scale() -> f32 { f32::from_bits(HUD_SCALE_BITS.load(Ordering::Relaxed)) }
fn set_hud_scale(v: f32, write: Write) {
    let snapped = write.adjust(v, |v| on(v, crate::settings::HudScale::STEPS));
    HUD_SCALE_BITS.store(snapped.to_bits(), Ordering::SeqCst);
    if !super::boot_state().is_some_and(|st| st.use_vi_ultrawide) {
        super::ultrawide::apply_hud_scale(snapped);
    }
    write.save(shared::HUD_SCALE, crate::settings::HudScale::new(snapped).ok());
}

pub fn minimap_zoom() -> i32 { MINIMAP_ZOOM.load(Ordering::Relaxed) }
fn set_minimap_zoom(level: i32, write: Write) {
    let level = on(level as f32, crate::settings::MinimapZoom::STEPS) as i32;
    MINIMAP_ZOOM.store(level, Ordering::Relaxed);
    write.save(shared::MINIMAP_ZOOM, crate::settings::MinimapZoom::new(level).ok());
}

pub fn upscaler_backend() -> i32 { UPSCALER_BACKEND.load(Ordering::Relaxed) }
fn set_upscaler_backend(v: i32, write: Write) {
    let b = super::gpu_caps::upscaler(v);
    if write == Write::Pick && !super::gpu_caps::backend_verdict(b).supported {
        super::log(&format!(
            "config: ignoring unsupported upscaler backend {} ({})",
            super::gpu_caps::name(b),
            super::gpu_caps::backend_verdict(b).reason
        ));
        return;
    }
    UPSCALER_BACKEND.store(b as i32, Ordering::SeqCst);
    write.save(shared::UPSCALER, Some(b));
    if write == Write::Inherit { reconcile_with_gpu_caps(); }
    if !supports_generation(upscaler_backend()) {
        set_frame_gen_backend(0, Write::Pick);
    }
}

fn quality_limit(backend: i32) -> i32 {
    if backend == Upscaler::Title as i32 { 4 } else { 5 }
}

pub fn upscaler_quality() -> i32 { UPSCALER_QUALITY.load(Ordering::Relaxed).clamp(0, quality_limit(upscaler_backend())) }
fn set_upscaler_quality(v: i32, write: Write) {
    let c = write.adjust(v, |v| v.clamp(0, quality_limit(upscaler_backend())));
    UPSCALER_QUALITY.store(c, Ordering::SeqCst);
    write.save(shared::UPSCALER_QUALITY, Some(shared::quality_of(c)));
}
pub fn upscaler_quality_name(v: i32) -> &'static str {
    quality_name(upscaler_backend(), v)
}

pub fn quality_name(backend: i32, v: i32) -> &'static str {
    let upscaler = super::gpu_caps::upscaler(backend);
    shared::quality_of(v).label(upscaler)
}

fn dlss_rows() -> &'static Labelled<Active> {
    static ROWS: OnceLock<Labelled<Active>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let settings = crate::settings::get();
        let mut values = super::gpu_caps::models().to_vec();
        values.sort_by_key(|model| model.ray());
        if values.is_empty() {
            values.push(settings.display.dlss_preset.active());
        }
        let labels = values.iter().map(|p| p.name().trim_start_matches("DLSS ").to_owned()).collect();
        Labelled::new(Rows { values, labels })
    })
}

fn dlss_model() -> &'static Mutex<(Preset, Reconstruction)> {
    DLSS_MODEL.get_or_init(|| {
        let display = &crate::settings::get().display;
        Mutex::new((display.dlss_preset, display.ray_reconstruction))
    })
}

pub fn dlss_selection() -> (Preset, Reconstruction) {
    *dlss_model().lock().unwrap_or_else(|e| e.into_inner())
}

fn model_index(sr: Preset, rr: Reconstruction) -> i32 {
    let active = rr.active().unwrap_or_else(|| sr.active());
    dlss_rows().rows.index(active, |a, b| a == b) as i32
}

pub fn dlss_preset() -> i32 {
    let (sr, rr) = dlss_selection();
    model_index(sr, rr)
}

/// Whether the row `v` picks Ray Reconstruction.
pub fn dlss_reconstructs(v: i32) -> bool { dlss_rows().rows.value(v).ray() }

pub fn dlss_last() -> i32 { dlss_rows().rows.last() }
pub fn dlss_label(v: i32) -> Option<&'static [u8]> { dlss_rows().labels.get(v as usize).copied() }
pub fn dlss_preset_name(v: i32) -> &'static str { dlss_rows().rows.value(v).name() }

fn set_dlss_preset(v: i32, write: Write) {
    if write == Write::Inherit { return reset_dlss_preset(&inherited_settings().display); }
    let selected = dlss_rows().rows.value(v);
    let (sr, rr) = selected.selection(dlss_selection().0);
    set_dlss_parts((!selected.ray()).then_some(sr), Some(rr));
}

fn set_dlss_parts(sr: Option<Preset>, rr: Option<Reconstruction>) {
    let mut model = dlss_model().lock().unwrap_or_else(|e| e.into_inner());
    *model = (sr.unwrap_or(model.0), rr.unwrap_or(model.1));
    drop(model);
    if sr.is_some() {
        queue(shared::DLSS_PRESET, sr);
    }
    if rr.is_some() {
        queue(shared::RECONSTRUCTION, rr);
    }
}

fn reset_dlss_preset(display: &crate::settings::Display) {
    let sr = display.dlss_preset;
    let rr = display.ray_reconstruction;
    if dlss_rows().rows.values.contains(&sr.active()) && rr.active().is_none_or(|p| dlss_rows().rows.values.contains(&p)) {
        *dlss_model().lock().unwrap_or_else(|e| e.into_inner()) = (sr, rr);
    }
    queue::<bool>(shared::DLSS_PRESET, None);
    queue::<bool>(shared::RECONSTRUCTION, None);
}

pub fn fsr_sharpness() -> f32 { pengvin_hle::modules::fidelityfx::sharpness().get() }
fn set_fsr_sharpness(v: f32, write: Write) {
    let strength = pengvin_hle::settings::FsrSharpness::new(write.adjust(v, |v| on(v, pengvin_hle::settings::FsrSharpness::STEPS))).unwrap_or_default();
    pengvin_hle::modules::fidelityfx::set_sharpness(strength);
    write.save(shared::FSR_SHARPNESS, Some(to_step(strength.get())));
}

fn generation_backend(mode: pengvin_gpu::vk::dlssg::Mode, amd: bool) -> i32 {
    use pengvin_gpu::vk::dlssg::Mode;
    (match mode {
        Mode::Off if amd => FrameGeneration::Fsr,
        Mode::Off => FrameGeneration::Off,
        Mode::Lite => FrameGeneration::Lite,
        Mode::Full => FrameGeneration::Full,
        Mode::Xefg => FrameGeneration::Xefg,
        Mode::Apex => FrameGeneration::ApexNr,
        Mode::Fsr => FrameGeneration::Fsr,
    }) as i32
}

pub(super) fn running_generation() -> (i32, usize) {
    match pengvin_gpu::vk::dlssg::current() {
        Some((mode, shown)) => (generation_backend(mode, false), shown),
        None if frame_generation() => (1, 2),
        None => (0, 0),
    }
}

pub fn generation_note(selected: i32, multiplier: i32) -> Option<String> {
    use pengvin_gpu::vk::dlssg;
    let paused = if pengvin_gpu::pacing::policy().menu_open() {
        dlssg::paused_provider().map(|mode| generation_backend(mode, false))
    } else {
        None
    };
    generation_note_for(selected, multiplier, paused, running_generation())
}

fn generation_note_for(selected: i32, multiplier: i32, paused: Option<i32>, (backend, shown): (i32, usize)) -> Option<String> {
    if paused == Some(selected) {
        return Some("Frame generation is paused here.".to_owned());
    }
    if backend == selected && (backend < 2 || shown == multiplier as usize + 2) {
        return None;
    }
    let name = frame_gen_backend_name(backend);
    let current = if backend == 0 { name.to_owned() } else { format!("{name} {shown}x") };
    Some(format!("Current: {current}."))
}

fn apply_generation() {
    use pengvin_gpu::vk::dlssg::{self, Mode, Shown};
    let backend = FrameGeneration::at(frame_gen_backend());
    let mode = match backend {
        FrameGeneration::Lite => Mode::Lite,
        FrameGeneration::Full => Mode::Full,
        FrameGeneration::Xefg => Mode::Xefg,
        FrameGeneration::ApexNr => Mode::Apex,
        FrameGeneration::Off | FrameGeneration::Fsr => Mode::Off,
    };
    if let Ok(shown) = Shown::new(frame_gen_mode() as u32 + 2) {
        dlssg::switch(mode, shown, backend == FrameGeneration::Fsr);
    }
}

fn selected_multiplier() -> i32 { FG_MODE.load(Ordering::Relaxed).clamp(0, 4) }
pub fn frame_gen_mode() -> i32 {
    if !variable_multiplier(frame_gen_backend()) { 0 } else { selected_multiplier() }
}
fn set_frame_gen_mode(v: i32, write: Write) {
    if write == Write::Pick && !variable_multiplier(frame_gen_backend()) { return; }
    let index = v.clamp(0, 4);
    FG_MODE.store(index, Ordering::SeqCst);
    write.save(shared::MULTIPLIER, Some(index + 2));
}
pub fn frame_gen_mode_name(v: i32) -> &'static str {
    match v { 1 => "3x", 2 => "4x", 3 => "5x", 4 => "6x", _ => "2x" }
}

/// The backend takes a multiplier: DLSS-G, XeFG, Apex, and AMD's with the FSR multi-frame generation shim.
pub fn variable_multiplier(backend: i32) -> bool { draft::multiplier_top(backend) != 0 }
pub fn frame_gen_backend() -> i32 { FG_BACKEND.load(Ordering::Relaxed).clamp(0, 5) }
pub(super) fn supports_generation(backend: i32) -> bool {
    !matches!(super::gpu_caps::upscaler(backend), Upscaler::Off | Upscaler::Title)
}

fn set_frame_gen_backend(v: i32, write: Write) {
    let v = if supports_generation(upscaler_backend()) { v.clamp(0, 5) } else { 0 };
    FG_BACKEND.store(v, Ordering::SeqCst);
    write.save(shared::FRAME_GENERATION, Some(FrameGeneration::at(v)));
    if write == Write::Inherit {
        reconcile_with_gpu_caps();
    }
}
pub fn frame_gen_backend_name(v: i32) -> &'static str {
    FrameGeneration::at(v).label()
}

fn available_frame_start(row: i32) -> i32 {
    if row > frame_start_last() { FrameStart::PresentTimed as i32 } else { row.max(0) }
}
pub fn frame_start() -> i32 { available_frame_start(FRAME_START.load(Ordering::Relaxed)) }
/// The row's last choice: AMD Anti-Lag 2 or NVIDIA Reflex only on a card that offers it.
pub fn frame_start_last() -> i32 { shared::frame_start_last(pengvin_gpu::anti_lag_offered() || pengvin_gpu::reflex_offered()) }
pub fn frame_start_label(row: usize) -> Option<&'static [u8]> {
    FrameStart::MENU.get(shared::frame_start_of(row as i32) as usize).copied()
}
/// Saved to config.toml and applied from the title's next frame on.
fn set_frame_start(v: i32, write: Write) {
    let c = available_frame_start(v);
    FRAME_START.store(c, Ordering::SeqCst);
    let start = shared::frame_start_of(c);
    write.save(shared::FRAME_START, Some(start));
    pengvin_gpu::pacing::set_live_frame_start(start);
}
pub fn frame_start_name(v: i32) -> &'static str {
    shared::frame_start_of(v).label()
}

pub fn perf_hud() -> i32 { pengvin_runtime::hud::level() as i32 }
fn set_perf_hud(v: i32, write: Write) {
    let level = pengvin_core::hud::Level::at(v);
    // A benchmark flight holds the HUD at Ultra and puts the player's level back after; a pick then isn't saved.
    if pengvin_runtime::hud::set(level) {
        write.save(shared::PERF_HUD, Some(level));
    }
}
/// F3 stepped the HUD to `level`: saved to config.toml about a second after the last press, off the input thread.
pub fn perf_hud_pressed(level: pengvin_core::hud::Level) {
    queue_change(shared::PERF_HUD, Some(level), true);
    save_soon();
}

pub(crate) fn flush_hud_press() -> bool {
    flush(true, crate::settings::write_all)
}

fn save_soon() {
    static ASK: OnceLock<Option<std::sync::mpsc::Sender<()>>> = OnceLock::new();
    let ask = ASK.get_or_init(|| {
        let (ask, asked) = std::sync::mpsc::channel::<()>();
        std::thread::Builder::new()
            .name("pengvin-hud-save".into())
            .spawn(move || {
                while asked.recv().is_ok() {
                    while asked.recv_timeout(std::time::Duration::from_secs(1)).is_ok() {}
                    flush_hud_press();
                }
            })
            .inspect_err(|error| super::log(&format!("config: no thread to save the HUD level: {error}")))
            .ok()
            .map(|_| ask)
    });
    if let Some(ask) = ask {
        let _ = ask.send(());
    }
}

fn set_look(change: impl FnOnce(&mut pengvin_gpu::hud::Look)) -> pengvin_gpu::hud::Look {
    let mut look = pengvin_gpu::hud::look();
    change(&mut look);
    pengvin_gpu::hud::set_look(look);
    pengvin_gpu::hud::look()
}

pub fn perf_hud_corner() -> i32 { pengvin_gpu::hud::look().corner as i32 }
fn set_perf_hud_corner(v: i32, write: Write) {
    let corner = pengvin_core::hud::Corner::at(v);
    set_look(|look| look.corner = corner);
    write.save(shared::PERF_HUD_CORNER, Some(corner));
}

pub fn perf_hud_scale() -> f32 { pengvin_gpu::hud::look().scale }
fn set_perf_hud_scale(v: f32, write: Write) {
    let look = set_look(|look| look.scale = v);
    write.save(shared::PERF_HUD_SCALE, Some(to_step(look.scale)));
}

/// What the overlay is drawn at: config.toml's opacity, or the level's own without one.
pub fn perf_hud_alpha() -> f32 {
    pengvin_gpu::hud::drawn_alpha(pengvin_gpu::hud::look().alpha, pengvin_runtime::hud::level())
}
fn set_perf_hud_alpha(v: f32, write: Write) {
    let alpha = match write {
        Write::Pick => Some(v),
        Write::Inherit => inherited_settings().display.perf_hud_alpha,
    };
    let look = set_look(|look| look.alpha = alpha);
    write.save(shared::PERF_HUD_ALPHA, look.alpha.map(to_step));
}

pub fn perf_hud_background() -> f32 { pengvin_gpu::hud::look().background }
fn set_perf_hud_background(v: f32, write: Write) {
    let look = set_look(|look| look.background = v);
    write.save(shared::PERF_HUD_BACKGROUND, Some(to_step(look.background)));
}

/// A slider value as config.toml shows it: 0.6, not the f32's 0.6000000238418579. Every slider steps by 0.05 or 0.1.
fn to_step(v: f32) -> f64 { (f64::from(v) * 100.0).round() / 100.0 }

macro_rules! live {
    ($($key:ident: $field:ident, $set:ident, $ty:ty $(as $domain:ty)?, $read:expr, $decode:expr, $apply:expr;)+) => {$(
        pub fn $field() -> $ty { $read }

        fn $set(value: $ty, write: Write) {
            let value = ($decode)(write.adjust(value, |value| { $(let value = on(value, <$domain>::STEPS);)? value }));
            if let Some(effect) = value {
                ($apply)(effect);
            }
            if value.is_some() || write == Write::Inherit {
                write.save(shared::$key, value);
            }
        }
    )+};
}

live! {
    VIGNETTE: vignette, set_vignette,
        bool, crate::vignette::enabled(), Some, crate::vignette::set;
    NEURAL_RENDERING: neural_rendering, set_neural_rendering,
        bool, pengvin_gpu::vk::dlssnr::requested(), Some, pengvin_gpu::vk::dlssnr::set_enabled;
    NEURAL_MODEL: neural_model, set_neural_model,
        i32, NEURAL_MODEL.load(Ordering::Relaxed), |v| NeuralModel::ALL.get(v as usize).copied(),
        |v| NEURAL_MODEL.store(v as i32, Ordering::SeqCst);
    NEURAL_LAYERS: neural_layers, set_neural_layers,
        i32, NEURAL_LAYERS.load(Ordering::Relaxed), |v| NeuralLayers::ALL.get(v as usize).copied(),
        |v| NEURAL_LAYERS.store(v as i32, Ordering::SeqCst);
    NEURAL_STYLE: neural_style, set_neural_style,
        i32, dlssnr::controls().style as i32, |v| NeuralStyle::ALL.get(v as usize).copied(),
        |v| dlssnr::edit_controls(|c| c.style = v as u32);
    NEURAL_INTENSITY: neural_intensity, set_neural_intensity,
        f32 as NeuralStrength, dlssnr::controls().intensity, |v| NeuralStrength::new(v).ok(),
        |v: NeuralStrength| dlssnr::edit_controls(|c| c.intensity = v.get());
    NEURAL_LOCAL_TONE: neural_local_tone, set_neural_local_tone,
        f32 as NeuralStrength, dlssnr::controls().local_tone, |v| NeuralStrength::new(v).ok(),
        |v: NeuralStrength| dlssnr::edit_controls(|c| c.local_tone = v.get());
    NEURAL_LOCAL_STRUCTURE: neural_local_structure, set_neural_local_structure,
        f32 as NeuralStrength, dlssnr::controls().local_structure, |v| NeuralStrength::new(v).ok(),
        |v: NeuralStrength| dlssnr::edit_controls(|c| c.local_structure = v.get());
    NEURAL_AUTOMATIC_MASK: neural_automatic_mask, set_neural_automatic_mask,
        bool, dlssnr::controls().automatic_mask, Some,
        |v| dlssnr::edit_controls(|c| c.automatic_mask = v);
    NEURAL_SKIN_LINKED: neural_skin_linked, set_neural_skin_linked,
        bool, dlssnr::controls().skin_linked, Some,
        |v| dlssnr::edit_controls(|c| c.skin_linked = v);
    NEURAL_SKIN_STRUCTURE: neural_skin_structure, set_neural_skin_structure,
        f32 as NeuralStrength, dlssnr::controls().skin_structure, |v| NeuralStrength::new(v).ok(),
        |v: NeuralStrength| dlssnr::edit_controls(|c| c.skin_structure = v.get());
    NEURAL_SEED_FIXED: neural_seed_fixed, set_neural_seed_fixed,
        bool, dlssnr::controls().seed_fixed, Some,
        |v| dlssnr::edit_controls(|c| c.seed_fixed = v);
    NEURAL_PRE_HISTORY: neural_pre_history, set_neural_pre_history,
        bool, dlssnr::controls().pre_history, Some,
        |v| dlssnr::edit_controls(|c| c.pre_history = v);
    NEURAL_HISTORY_STRENGTH: neural_history_strength, set_neural_history_strength,
        f32 as NeuralHistory, dlssnr::controls().history_strength, |v| NeuralHistory::new(v).ok(),
        |v: NeuralHistory| dlssnr::edit_controls(|c| c.history_strength = v.get());
    NEURAL_STYLE_GRADE: neural_style_grade, set_neural_style_grade,
        bool, dlssnr::controls().style_grade, Some,
        |v| dlssnr::edit_controls(|c| c.style_grade = v);
    NEURAL_GRADE_ACCELERATION: neural_grade_acceleration, set_neural_grade_acceleration,
        bool, dlssnr::controls().grade_acceleration, Some,
        |v| dlssnr::edit_controls(|c| c.grade_acceleration = v);
    NEURAL_HISTORY_F16: neural_history_f16, set_neural_history_f16,
        bool, dlssnr::controls().history_f16, Some,
        |v| dlssnr::edit_controls(|c| c.history_f16 = v);
    COLOUR_FILTER: colour_filter, set_colour_filter,
        bool, pengvin_gpu::vk::compose::grade::enabled(), Some, pengvin_gpu::vk::compose::grade::set;
    RAY_REGENERATION: ray_regeneration, set_ray_regeneration,
        bool, RAY_REGENERATION.load(Ordering::Relaxed), Some, |v| {
            RAY_REGENERATION.store(v, Ordering::SeqCst);
            apply_regeneration();
        };
    REGENERATION_QUALITY: regeneration_quality, set_regeneration_quality,
        i32, shared::running_quality(rr::filters_at), |v| Some(shared::quality_of(v)), |v: pengvin_game::resolution::Fsr4Preset| rr::filter_scale(v.scale());
    FULL_REFLECTIONS: full_reflections, set_full_reflections,
        bool, FULL_REFLECTIONS.load(Ordering::Relaxed), Some, |v| {
            // The title makes the pictures of its reflections anew, as for another upscaler.
            if FULL_REFLECTIONS.swap(v, Ordering::SeqCst) != v { super::ultrawide::ask_upscaler(); }
        };
    WINDOW_GLASS: window_glass, set_window_glass,
        bool, rr::glass().on, Some, |v| rr::edit_glass(|glass| glass.on = v);
    WINDOW_GLASS_STRENGTH: window_glass_strength, set_window_glass_strength,
        f32 as crate::settings::GlassStrength, rr::glass().strength, |v| crate::settings::GlassStrength::new(v).ok(),
        |v: crate::settings::GlassStrength| rr::edit_glass(|glass| glass.strength = v.get());
    WINDOW_GLASS_DISTANCE: window_glass_distance, set_window_glass_distance,
        f32 as crate::settings::GlassDistance, rr::glass().meters, |v| crate::settings::GlassDistance::new(v).ok(),
        |v: crate::settings::GlassDistance| rr::edit_glass(|glass| glass.meters = v.get());
    WATER_FILTER: water_filter, set_water_filter,
        bool, pengvin_gpu::external::water::enabled(), Some, pengvin_gpu::external::water::set;
    CAR_PAINT: car_paint, set_car_paint,
        bool, rr::paint().on, Some, |v| rr::edit_paint(|paint| paint.on = v);
    CAR_PAINT_STRENGTH: car_paint_strength, set_car_paint_strength,
        f32 as crate::settings::PaintStrength, rr::paint().strength, |v| crate::settings::PaintStrength::new(v).ok(),
        |v: crate::settings::PaintStrength| rr::edit_paint(|paint| paint.strength = v.get());
    FOG_SMOOTHING: fog_smoothing, set_fog_smoothing,
        i32, FogSmoothing::running() as i32, |v| Some(FogSmoothing::at(v)), FogSmoothing::apply;
    MENU_FRAME_RATE: menu_frame_rate, set_menu_frame_rate,
        i32, MenuFrameRate::running() as i32, |v| Some(MenuFrameRate::at(v)), MenuFrameRate::apply;
    REFRESH_SLOTS: refresh_slots, set_refresh_slots,
        bool, pengvin_gpu::vk::dlssg::refresh_slots(), Some, pengvin_gpu::vk::dlssg::set_refresh_slots;
    XEFG_ASYNC: xefg_async, set_xefg_async,
        bool, pengvin_gpu::vk::dlssg::xefg_async(), Some, pengvin_gpu::vk::dlssg::set_xefg_async;
    FRAME_CATCH_UP: frame_catch_up, set_frame_catch_up,
        bool, pengvin_gpu::vk::dlssg::frame_catch_up(), Some, pengvin_gpu::vk::dlssg::set_frame_catch_up;
    DEPTH_OF_FIELD: depth_of_field, set_depth_of_field,
        bool, DEPTH_OF_FIELD.load(Ordering::Relaxed), Some, |v| DEPTH_OF_FIELD.store(v, Ordering::SeqCst);
    ADVANCED_GRAPHICS: advanced_graphics, set_advanced_graphics,
        bool, ADVANCED_GRAPHICS.load(Ordering::Relaxed), Some, |v| ADVANCED_GRAPHICS.store(v, Ordering::SeqCst);
    PHONE_WALK: phone_walk, set_phone_walk,
        bool, pengvin_runtime::phone::walks_in_apps(), Some, pengvin_runtime::phone::set_walks_in_apps;
    ADAPTIVE_TRIGGERS: adaptive_triggers, set_adaptive_triggers,
        bool, pad_effects::adaptive_triggers(), Some, pad_effects::set_adaptive_triggers;
    TRIGGER_STRENGTH: trigger_strength, set_trigger_strength,
        f32 as pad_effects::TriggerStrength, pad_effects::trigger_strength().get(), |v| pad_effects::TriggerStrength::new(v).ok(),
        pad_effects::set_trigger_strength;
    RUMBLE_STRENGTH: rumble_strength, set_rumble_strength,
        f32 as pengvin_hle::settings::RumbleStrength, pengvin_hle::modules::rumble_strength().get(), |v| pengvin_hle::settings::RumbleStrength::new(v).ok(),
        pengvin_hle::modules::set_rumble_strength;
    STEAM_HAPTICS: steam_haptics, set_steam_haptics,
        bool, pengvin_linux::input::steam::grips::enabled(), Some, pengvin_linux::input::steam::grips::set_enabled;
    HAPTICS_STRENGTH: haptics_strength, set_haptics_strength,
        f32 as haptics::HapticsStrength, haptics::haptics_strength().get(), |v| haptics::HapticsStrength::new(v).ok(),
        haptics::set_haptics_strength;
    LIGHT_BAR_COLOR: light_bar_color, set_light_bar_color,
        i32, pad_effects::light_bar_color() as i32, |v| pad_effects::LightBarColor::ALL.get(v as usize).copied(),
        pad_effects::set_light_bar_color;
    LIGHT_BAR_LEVEL: light_bar_level, set_light_bar_level,
        i32, pad_effects::light_bar_level() as i32, |v| pad_effects::LightBarLevel::ALL.get(v as usize).copied(),
        pad_effects::set_light_bar_level;
    LIGHT_BAR_BRIGHTNESS: light_bar_brightness, set_light_bar_brightness,
        f32 as pad_effects::LightBarBrightness, pad_effects::light_bar_brightness().get(), |v| pad_effects::LightBarBrightness::new(v).ok(), pad_effects::set_light_bar_brightness;
    CONTROLLER_SPEAKER: controller_speaker, set_controller_speaker,
        bool, haptics::controller_speaker(), Some, haptics::set_controller_speaker;
    TEXTURE_DETAIL: texture_detail, set_texture_detail,
        i32, i32::from(crate::mips::texture_detail()), |v| Some(TextureDetail::at(v)), |detail: TextureDetail| crate::mips::set_texture_detail(detail.drop());
    RAY_TRACING: ray_tracing, set_ray_tracing,
        i32, RAY_TRACING.load(Ordering::Relaxed), |v| Some(RayTracing::at(v)),
        |mode| RAY_TRACING.store(mode as i32, Ordering::SeqCst);
    SMALL_OBJECTS: small_objects, set_small_objects,
        i32, SMALL_OBJECTS_ROW.load(Ordering::Relaxed), |v| Some(SmallObjects::at(v)), |value| {
            SMALL_OBJECTS_ROW.store(value as i32, Ordering::SeqCst);
            super::engine::mark_engine_dirty(SMALL_OBJECTS);
        };
}

pub fn heat_haze() -> bool { crate::heat_haze::enabled() }
fn set_heat_haze(v: bool, write: Write) {
    if write == Write::Inherit && !crate::heat_haze::available() { return; }
    crate::heat_haze::set(v);
    write.save(shared::HEAT_HAZE, Some(v));
}

pub fn taa_mode() -> i32 { TAA_MODE.load(Ordering::Relaxed).clamp(0, 2) }

/// The mode the title is given. An upscaler replaces the title's TAA, but with TAA off the title freezes the noise
/// its cutouts (fences, leaves) are drawn with, and no upscaler can average still noise into an edge.
pub fn title_taa_mode() -> i32 {
    let running = super::ultrawide::running_upscaler().map_or_else(upscaler_backend, |(backend, _)| backend);
    title_taa(taa_mode(), running)
}

pub(super) fn title_taa(mode: i32, backend: i32) -> i32 {
    if mode == 0 && backend != Upscaler::Off as i32 { 1 } else { mode }
}
fn set_taa_mode(v: i32, write: Write) {
    let v = write.adjust(v, |v| v.clamp(0, 2));
    TAA_MODE.store(v, Ordering::SeqCst);
    change(TAA);
    write.save(shared::ANTI_ALIASING, Some(AntiAliasing::at(v)));
}
pub fn taa_mode_name(v: i32) -> &'static str {
    AntiAliasing::ALL.get(v as usize).unwrap_or(&AntiAliasing::Taa2).label()
}

// Motion blur, its strength, Level of Detail and Grass Detail Distance: `graphics.*` keys the page changes live.
pub fn motion_blur() -> bool { MOTION_BLUR.load(Ordering::Relaxed) }
fn set_motion_blur(v: bool, write: Write) {
    MOTION_BLUR.store(v, Ordering::SeqCst);
    change(BLUR);
    write.save(shared::MOTION_BLUR, Some(v));
}
/// `v` on a row's steps, inside its ends.
pub fn snap(v: f32, [low, high, step]: [f32; 3]) -> f32 {
    ((v.clamp(low, high) / step).round() * step * 1000.0).round() / 1000.0
}

/// The value `key` is written as: the f32 the row holds, as its shortest decimal.
fn written(v: f32) -> f64 {
    v.to_string().parse().unwrap_or(f64::from(v))
}

/// The title's `lodScale`: how far out objects keep their detailed models. The title's parser allows 1.0 at most;
/// PengVIn writes the launch value into its settings from the streaming tick (`mips::lod_scale`), and a change
/// through `SettingsManager::set`.
fn set_tree_lod_distance(value: f32, write: Write) {
    tree_lod::set(value);
    write.save(shared::TREE_LOD, Some(tree_lod::scale() as i32));
}

pub fn lod_scale() -> f32 { f32::from_bits(LOD_SCALE_BITS.load(Ordering::Relaxed)) }
fn set_lod_scale(v: f32, write: Write) {
    if !v.is_finite() { return; }
    let v = write.adjust(v, |v| snap(v, LOD_STEPS));
    LOD_SCALE_BITS.store(v.to_bits(), Ordering::SeqCst);
    change(LOD);
    write.save(shared::LOD_SCALE, Some(written(v)));
}
/// Whether Level of Detail was changed in the menu this run: from then on `SettingsManager::set` carries it, and
/// the streaming tick no longer writes the launch value.
pub fn picked_lod_scale() -> bool { PICKED.load(Ordering::Relaxed) & LOD != 0 }

/// The title's `grassLod`: how far grass keeps its detail.
pub fn grass_lod() -> f32 { f32::from_bits(GRASS_LOD_BITS.load(Ordering::Relaxed)) }
fn set_grass_lod(v: f32, write: Write) {
    if !v.is_finite() { return; }
    let v = write.adjust(v, |v| snap(v, GRASS_STEPS));
    GRASS_LOD_BITS.store(v.to_bits(), Ordering::SeqCst);
    change(GRASS);
    write.save(shared::GRASS_LOD, Some(written(v)));
}
pub fn motion_blur_scale() -> f32 { f32::from_bits(MOTION_BLUR_SCALE_BITS.load(Ordering::Relaxed)) }
fn set_motion_blur_scale(v: f32, write: Write) {
    if !v.is_finite() { return; }
    let v = write.adjust(v, |v| snap(v, BLUR_SCALE_STEPS));
    MOTION_BLUR_SCALE_BITS.store(v.to_bits(), Ordering::SeqCst);
    change(BLUR_SCALE);
    write.save(shared::MOTION_BLUR_SCALE, Some(written(v)));
}
/// Sensitivity `which` (0 the camera's, 1 aiming's) as its slider holds it.
pub fn sensitivity(which: usize) -> f32 {
    f32::from_bits(SENSITIVITY_BITS[which].load(Ordering::Relaxed))
}
/// On the slider's 1% grid.
fn set_sensitivity(which: usize, v: f32, write: Write) {
    let snapped = write.adjust(v, |v| on(v, SENSITIVITY_STEPS));
    SENSITIVITY_BITS[which].store(snapped.to_bits(), Ordering::SeqCst);
    let value = pengvin_hle::settings::Sensitivity::new(snapped).ok();
    if let Some(value) = value {
        [pengvin_hle::modules::set_mouse_sensitivity, pengvin_hle::modules::set_aim_sensitivity][which](value);
    }
    write.save(SENSITIVITY_KEYS[which], value);
}
pub fn mouse_sensitivity() -> f32 { sensitivity(0) }
fn set_mouse_sensitivity(v: f32, write: Write) { set_sensitivity(0, v, write) }
pub fn aim_sensitivity() -> f32 { sensitivity(1) }
fn set_aim_sensitivity(v: f32, write: Write) { set_sensitivity(1, v, write) }
fn reset_aspect_ratio() {
    edit_aspect_ratio(inherited_settings().display.aspect_ratio.row(), true);
}

/// The FSR 4 Model row (`Fsr4Model::ALL`).
pub fn fsr4_model() -> i32 { FSR4_MODEL.load(Ordering::Relaxed).clamp(0, Fsr4Model::ALL.len() as i32 - 1) }
/// Applies live: FSR 4 is made again with the chosen network at its next upscaling.
fn set_fsr4_model(v: i32, write: Write) {
    let model = Fsr4Model::at(v);
    FSR4_MODEL.store(model.row(), Ordering::SeqCst);
    pengvin_hle::modules::fidelityfx::models::choose(model);
    write.save(shared::FSR4_MODEL, Some(model));
}

pub fn ray_tracing_mode() -> RayTracing { RayTracing::at(ray_tracing()) }

/// A Custom part's row, in `Part::ALL`'s order.
pub fn ray_traced(part: usize) -> bool { RAY_TRACED[part].load(Ordering::Relaxed) }
fn set_ray_traced(part: usize, on: bool, write: Write) {
    RAY_TRACED[part].store(on, Ordering::SeqCst);
    write.save(shared::RAY_TRACED[part], Some(on));
}

fn ray_traced_of(display: &crate::settings::Display) -> [bool; 3] {
    [display.ray_traced_reflections, display.ray_traced_lighting, display.ray_traced_shadows]
}

pub fn small_objects_scale() -> f32 { SmallObjects::at(small_objects()).scale() }

fn apply_ray_tracing() {
    let mode = ray_tracing_mode();
    let mut on = [0, 1, 2].map(ray_traced);
    let mut off = crate::settings::parts_off(mode, on);
    let launched = shadows_at_launch();
    if let Some(traced) = launched {
        let shadows = pengvin_gpu::host_rt::parts::Part::Shadows.bit();
        off = if traced { off & !shadows } else { off | shadows };
        on[2] = traced;
    }
    // Minimal's rays only see what is near the camera, too little for the title's shadows.
    pengvin_gpu::host_rt::set_ray_tracing(mode.with_parts(on) != crate::settings::RayTracing::Minimal || launched == Some(true));
    pengvin_gpu::hud::set_ray_tracing(mode.shown(on));
    pengvin_gpu::host_rt::parts::set_parts_off(off);
    super::engine::mark_engine_dirty(GI);
    apply_regeneration();
    super::ultrawide::ask_reflections();
}

/// Runs Ray Regeneration while it is picked, something is ray traced and Ray Reconstruction does not do its work.
pub(super) fn apply_regeneration() {
    if !rr::attached() {
        return;
    }
    use pengvin_gpu::host_rt::parts::Part;
    const ALL: u32 = Part::Reflections.bit() | Part::Lighting.bit() | Part::Shadows.bit();
    let mode = ray_tracing_mode();
    let traced = pengvin_gpu::host_rt::ray_tracing_loaded() && mode != RayTracing::Minimal
        && crate::settings::parts_off(mode, [0, 1, 2].map(ray_traced)) != ALL;
    let running = super::ultrawide::running_upscaler().map_or_else(upscaler_backend, |(backend, _)| backend);
    // A pick that waits for the next launch changes nothing yet.
    let reconstruction = if pengvin_hle::modules::fidelityfx::switching() { dlss_selection().1 } else { crate::settings::get().display.ray_reconstruction };
    let reconstructed = super::gpu_caps::upscaler(running) == Upscaler::Dlss && reconstruction.active().is_some();
    rr::switch(ray_regeneration() && traced && !reconstructed);
}

/// Whether shadows are traced for the whole run, where the title's own shadows are: it picks between them and its shadow
/// maps at launch, and rays that miss would leave nothing in shade. None where a switch applies at once.
pub fn shadows_at_launch() -> Option<bool> {
    let boot = crate::settings::get();
    let own = boot.rt_shadow_passes();
    (own.sun || own.local || own.distant).then(|| boot.display.traces_shadows())
}

/// Whether the title's own global illumination goes off: with ray tracing on Minimal, or Custom with Lighting off. Its
/// rays missing alone is not enough: a miss reads the sky, which lights the scene all the same.
pub fn title_gi_off() -> bool {
    ray_tracing_mode().disables_gi(ray_traced(1))
}

pub fn hdr_mode() -> i32 { HDR_MODE.load(Ordering::Relaxed).clamp(0, 2) }
fn set_hdr_mode(v: i32, write: Write) {
    let v = v.clamp(0, 2);
    HDR_MODE.store(v, Ordering::SeqCst);
    write.save(shared::HDR, shared::hdr_of(v));
}

pub fn verbose_logging() -> bool { VERBOSE_LOGGING.load(Ordering::Relaxed) }
fn set_verbose_logging(v: bool, write: Write) {
    VERBOSE_LOGGING.store(v, Ordering::SeqCst);
    write.save(shared::MENU_VERBOSE, Some(v));
}
pub(super) fn parse_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// The upscaler `backend` runs as on this GPU: itself when the GPU can run it, FSR 3.1 for FSR 4 where only
/// that runs (FidelityFX falls back the same way), and Off otherwise.
pub fn on_this_gpu(backend: i32) -> i32 {
    fallback(backend, &super::gpu_caps::supported_upscalers())
}

fn fallback(backend: i32, supported: &[Upscaler]) -> i32 {
    let wanted = super::gpu_caps::upscaler(backend);
    if supported.contains(&wanted) {
        wanted as i32
    } else if wanted == Upscaler::Fsr4 && supported.contains(&Upscaler::Fsr3) {
        Upscaler::Fsr3 as i32
    } else {
        Upscaler::Off as i32
    }
}

pub fn reconcile_with_gpu_caps() {
    UPSCALER_BACKEND.store(on_this_gpu(upscaler_backend()), Ordering::SeqCst);
    if !super::gpu_caps::supported_fg_backends().contains(&frame_gen_backend()) {
        FG_BACKEND.store(0, Ordering::SeqCst);
    }
}

/// The page's values as the run's config.toml gives them.
pub fn load() {
    seed();
    super::log(&format!("config: read config.toml -> {}", summary()));
}

/// What [`apply_ini_move`] does to a pause-menu ini from before, worked out without writing anything.
pub struct IniMove {
    pub ini: PathBuf,
    text: String,
    /// The profile whose part the keys go to; None for the file's top.
    pub profile: Option<String>,
    /// The keys config.toml gets, with their values.
    pub moved: Vec<(&'static str, toml::Value)>,
    /// The ini's keys left out because config.toml already sets them, with the ini's values.
    pub kept: Vec<(&'static str, toml::Value)>,
}

impl IniMove {
    /// The move in one line, as `pengvin run --dry-run` and the run note it.
    pub fn note(&self) -> String {
        let part = self.profile.as_deref().map_or_else(String::new, |profile| format!(" [profile.{profile}]"));
        let listed = |keys: &[(&str, toml::Value)]| keys.iter().map(|(key, value)| format!("{key} = {value}")).collect::<Vec<_>>().join(", ");
        let mut note = format!("{}: ", self.ini.display());
        if !self.moved.is_empty() {
            note.push_str(&format!("moves {} into config.toml{part}", listed(&self.moved)));
        }
        if !self.kept.is_empty() {
            if !self.moved.is_empty() {
                note.push_str("; ");
            }
            let kept: Vec<&str> = self.kept.iter().map(|(key, _)| *key).collect();
            note.push_str(&format!(
                "leaves out its {} (config.toml{part} already sets {}; the old ini is kept as {})",
                listed(&self.kept),
                kept.join(", "),
                INI_BEFORE
            ));
        }
        if self.moved.is_empty() && self.kept.is_empty() {
            note.push_str("takes out its old display settings");
        }
        note
    }
}

/// The name of the old ini's copy beside it.
const INI_BEFORE: &str = "pengvin-menu.ini.before-config";

/// Moves the shared settings a pause-menu ini from before kept into config.toml, once. The ini belongs to the
/// saves folder it sits in: one a profile's paths.saves names was that profile's, and its keys go to that
/// profile's part; any other was every profile's, and its keys go to the file's top. A key that part already sets
/// stays as the file has it. The ini keeps its other keys, and its old text is kept beside it. A run does this in
/// two steps, [`ini_move`] then [`apply_ini_move`], to tell an ini it cannot read from a file it cannot write.
#[cfg(test)]
fn move_shared_from_ini(resolved: &crate::settings::Resolved) -> Result<Option<IniMove>, crate::run::failure::Failure> {
    match ini_move(resolved)? {
        Some(planned) => apply_ini_move(&resolved.file, planned).map(Some),
        None => Ok(None),
    }
}

/// Makes the move [`ini_move`] worked out, and gives it back as made. Whether a key is set is asked again under
/// config.toml's lock, so a launcher save since then stays.
pub fn apply_ini_move(file: &std::path::Path, planned: IniMove) -> Result<IniMove, crate::run::failure::Failure> {
    use crate::run::failure::At;
    let IniMove { ini, text, profile, moved, mut kept } = planned;
    let wrote = if moved.is_empty() {
        Vec::new()
    } else {
        let changes: Vec<(&str, &toml::Value)> = moved.iter().map(|(key, value)| (*key, value)).collect();
        crate::settings::write_missing(file, profile.as_deref(), &changes)?
    };
    let (moved, set_since): (Vec<_>, Vec<_>) = moved.into_iter().partition(|(key, _)| wrote.iter().any(|wrote| wrote == key));
    kept.extend(set_since);
    // The first move's copy is the ini as it was before any: a later move keeps it.
    let before = ini.with_file_name(INI_BEFORE);
    if !before.exists() {
        replace(&before, &text).at(before.display())?;
    }
    let rest: String = text.lines().filter(|line| !shared::is_old_ini_line(line)).flat_map(|line| [line, "\n"]).collect();
    replace(&ini, &rest).at(ini.display())?;
    Ok(IniMove { ini, text, profile, moved, kept })
}

/// The move [`apply_ini_move`] would make, or None when there is no ini from before to move.
pub fn ini_move(resolved: &crate::settings::Resolved) -> Result<Option<IniMove>, crate::run::failure::Failure> {
    use crate::run::failure::At;
    use pengvin_core::config::Source;
    if !resolved.settings.title.menu {
        return Ok(None);
    }
    let ini = resolved.settings.paths.saves.join(INI);
    let text = match std::fs::read_to_string(&ini) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).at(ini.display()),
    };
    if !text.lines().any(shared::is_old_ini_line) {
        return Ok(None);
    }
    let profile = match resolved.origins.of("paths.saves") {
        Source::Profile(name) => Some(name.clone()),
        _ => None,
    };
    let part = if resolved.found {
        Some(crate::settings::resolve(Some(&resolved.file), profile.as_deref(), &[])?)
    } else {
        None
    };
    // Unset in the part the keys go to: a profile's part does not hold a key that only the file's top sets.
    let unset = |key: &str| {
        part.as_ref()
            .is_none_or(|part| matches!((part.origins.of(key), &profile), (Source::Default, _) | (Source::File, Some(_))))
    };
    let old = shared::from_old_ini(&text);
    // The ini's quality was its upscaler's. When the part keeps another upscaler, the quality would set that
    // one's scale, so it stays out too; with the same upscaler on both sides, it moves.
    let part_upscaler = part.as_ref().map(|part| pengvin_core::config::name(&part.settings.display.upscaler));
    let other_upscaler = old.iter().any(|(key, value)| {
        *key == shared::UPSCALER && !unset(key) && part_upscaler.as_deref() != value.as_str()
    });
    let (moved, kept) = old
        .into_iter()
        .partition(|(key, _)| unset(key) && !(*key == shared::UPSCALER_QUALITY && other_upscaler));
    Ok(Some(IniMove { ini, text, profile, moved, kept }))
}

/// Writes `text` to `file` through a file beside it, so that a write cut short leaves the old file whole.
fn replace(file: &std::path::Path, text: &str) -> std::io::Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(file.parent().unwrap_or(std::path::Path::new(".")))?;
    std::io::Write::write_all(&mut temporary, text.as_bytes())?;
    temporary.persist(file).map_err(|error| error.error)?;
    Ok(())
}

/// Writes the shared settings changed in the menu to the config.toml and profile the run read. What fails to
/// write stays queued for the next save.
pub(super) fn write_back() -> bool {
    flush(false, crate::settings::write_all)
}

/// The settings poll must not wait on a config lock held by the launcher.
pub(super) fn try_save() -> bool {
    flush(false, crate::settings::try_write_all)
}

type WriteChanges = fn(&std::path::Path, Option<&str>, &[(&str, Option<&toml::Value>)]) -> Result<(), crate::run::failure::Failure>;

fn flush(hud_only: bool, write: WriteChanges) -> bool {
    static WRITER: Mutex<()> = Mutex::new(());
    let _writer = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let key = shared::PERF_HUD;
    let mut batch = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if hud_only {
            if !pending.hud_press {
                return false;
            }
            let Some(level) = pending.changes.remove(key) else { return false };
            pending.hud_press = false;
            Pending { changes: BTreeMap::from([(key, level)]), hud_press: true }
        } else {
            std::mem::take(&mut *pending)
        }
    };
    let run = crate::settings::written();
    let saved = if batch.hud_press && batch.changes.len() == 1 {
        run.is_some_and(|run| {
            crate::settings::try_write(&run.file, run.profile.as_deref(), key, batch.changes[key].as_ref())
                .inspect_err(|error| super::log(&format!("config: could not save {key}: {error}")))
                .is_ok()
        })
    } else {
        write_pending_with(run, &mut batch.changes, write)
    };
    if !saved {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.changes.contains_key(key) {
            pending.hud_press = batch.hud_press;
        }
        for (key, value) in batch.changes {
            pending.changes.entry(key).or_insert(value);
        }
    }
    saved
}

/// Writes `pending` to `written`'s file and profile, and empties it once written.
#[cfg(test)]
pub(super) fn write_pending(
    written: Option<&crate::settings::Written>,
    pending: &mut BTreeMap<&'static str, Option<toml::Value>>,
) -> bool {
    write_pending_with(written, pending, crate::settings::write_all)
}

fn write_pending_with(
    written: Option<&crate::settings::Written>,
    pending: &mut BTreeMap<&'static str, Option<toml::Value>>,
    write: WriteChanges,
) -> bool {
    if pending.is_empty() {
        return true;
    }
    let keys: Vec<&str> = pending.keys().copied().collect();
    let Some(written) = written else {
        super::log(&format!("config: no run's config.toml to write {} to", keys.join(", ")));
        return false;
    };
    let changes: Vec<(&str, Option<&toml::Value>)> = pending.iter().map(|(key, value)| (*key, value.as_ref())).collect();
    match write(&written.file, written.profile.as_deref(), &changes) {
        Ok(()) => {
            let at = written.profile.as_deref().map_or_else(String::new, |profile| format!(" [profile.{profile}]"));
            super::log(&format!("config: wrote {} to {}{at}", keys.join(", "), written.file.display()));
            pending.clear();
            true
        }
        Err(failure) => {
            super::log(&format!("config: FAILED to write {} to {}: {failure}", keys.join(", "), written.file.display()));
            false
        }
    }
}

fn reset_output_res() {
    OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).edit = OutputEdit::Pick(None);
}

pub fn summary() -> String {
    format!(
        "win={} res={} fps={} vsync={} fov={}/{}/{}/{} hud={:.2} ups={} q={} dlss_p={} fg={} fg_backend={} hdr={} frame_start={} lod={} grass={} trees={} blur={}/{}",
        super::display::mode_name(window_mode()),
        output_res_name(output_res_preset()),
        frame_rate_name(),
        u8::from(vsync_enabled()),
        fov_degrees(Cam::ThirdFoot),
        fov_degrees(Cam::ThirdVehicle),
        fov_degrees(Cam::FirstFoot),
        fov_degrees(Cam::FirstVehicle),
        hud_scale(),
        super::gpu_caps::name(super::gpu_caps::upscaler(upscaler_backend())),
        upscaler_quality_name(upscaler_quality()),
        dlss_preset_name(dlss_preset()),
        frame_gen_mode_name(frame_gen_mode()),
        frame_gen_backend_name(frame_gen_backend()),
        hdr_mode(),
        frame_start_name(frame_start()),
        lod_scale(),
        grass_lod(),
        tree_lod_distance(),
        u8::from(motion_blur()),
        motion_blur_scale(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tree {
        _dir: tempfile::TempDir,
        file: PathBuf,
        ini: PathBuf,
    }

    fn tree(display: &str, menu: bool, ini: &str) -> Tree {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let saves = dir.path().join("saves");
        std::fs::create_dir_all(&saves).expect("saves");
        let ini_path = saves.join(INI);
        std::fs::write(&ini_path, ini).expect("ini");
        let file = dir.path().join("config.toml");
        let text = format!(
            "[paths]\nsaves = {:?}\n\n[title]\nmenu = {menu}\n\n[display]\n{display}",
            saves.display().to_string()
        );
        std::fs::write(&file, text).expect("config.toml");
        Tree { _dir: dir, file, ini: ini_path }
    }

    fn moved(tree: &Tree) -> bool {
        let resolved = crate::settings::resolve(Some(&tree.file), None, &[]).expect("resolves");
        move_shared_from_ini(&resolved).expect("moves").is_some_and(|made| !made.moved.is_empty())
    }

    #[test]
    fn an_old_ini_gives_config_toml_the_keys_it_lacks_and_keeps_the_rest_itself() {
        let tree = tree(
            "fullscreen = true\n",
            true,
            "window_mode = 1\noutput_res_preset = 4\nframe_rate_preset = 6\ngamma = 12\n",
        );
        assert!(moved(&tree), "config.toml changed");
        let display = crate::settings::resolve(Some(&tree.file), None, &[]).expect("resolves").settings.display;
        assert!(display.fullscreen, "a key config.toml sets stays as it has it");
        assert_eq!(display.output, Some(Output::Size(2560, 1440)));
        assert_eq!(display.frame_interval, Interval::Ms(16.667));
        assert_eq!(display.gamma.map(|g| g.get()), Some(12), "the ini's 0-30 gamma is config.toml's, as the title has it");
        let ini = std::fs::read_to_string(&tree.ini).expect("ini");
        assert_eq!(ini, "", "every key the ini held moved");
        let before = std::fs::read_to_string(tree.ini.with_extension("ini.before-config")).expect("the old ini is kept beside it");
        assert_eq!(before, "window_mode = 1\noutput_res_preset = 4\nframe_rate_preset = 6\ngamma = 12\n");
        assert!(!moved(&tree), "a second run moves nothing");
    }

    #[test]
    fn ray_tracing_reads_the_modes_and_the_earlier_switch() {
        use crate::settings::RayTracing;
        let cases = [
            ("ray_tracing = \"on\"", RayTracing::On),
            ("ray_tracing = \"off\"", RayTracing::Minimal),
            ("ray_tracing = \"minimal\"", RayTracing::Minimal),
            ("ray_tracing = \"custom\"", RayTracing::Custom),
            ("ray_tracing = true", RayTracing::On),
            ("ray_tracing = false", RayTracing::Minimal),
        ];
        for (line, want) in cases {
            let dir = tempfile::tempdir().expect("a temporary folder");
            let file = dir.path().join("config.toml");
            std::fs::write(&file, format!("[display]\n{line}\n")).expect("config");
            let got = crate::settings::resolve(Some(&file), None, &[]).expect("resolves").settings.display.ray_tracing;
            assert_eq!(got, want, "{line}");
        }
    }

    #[test]
    fn the_menus_changes_go_to_the_file_and_profile_the_run_read_and_wait_when_they_cannot() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let file = dir.path().join("own.toml");
        std::fs::write(&file, "[display]\nvsync = true\n\n[profile.p.display]\nvsync = true\n").expect("config");
        let written = crate::settings::Written { file: file.clone(), profile: Some("p".into()), pinned: Vec::new() };
        let mut pending = BTreeMap::from([
            (shared::VSYNC, None),
            (shared::OUTPUT, Some(toml::Value::String("1920x1080".into()))),
        ]);
        assert!(!write_pending(None, &mut pending), "no run's file: nothing written");
        assert_eq!(pending.len(), 2, "and the changes wait");
        assert!(write_pending(Some(&written), &mut pending));
        assert!(pending.is_empty(), "written changes leave the queue");
        let p = crate::settings::resolve(Some(&file), Some("p"), &[]).expect("resolves").settings.display;
        assert_eq!(p.output, Some(Output::Size(1920, 1080)));
        let top = crate::settings::resolve(Some(&file), None, &[]).expect("resolves").settings.display;
        assert_eq!(top.output, None, "the top part is left alone");
        assert!(top.vsync, "the removal was the profile's key only");
        assert!(!std::fs::read_to_string(&file).expect("config").contains("[profile.p.display]\nvsync"), "the profile's vsync went");
    }
}

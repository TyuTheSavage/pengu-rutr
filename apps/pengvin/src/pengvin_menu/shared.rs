//! The settings the pause menu shares with config.toml: window mode, output size, frame rate, VSync, upscaler
//! and its quality, frame generation, HDR, what holds the title's frame beginnings and graphics effects.
//! The menu starts from the resolved config and writes a change back to it, so the launcher and
//! the menu show the same values. A list row is a list of config values; a config value the list does not have is
//! added to it as its own row, so the menu never shows a value the config does not hold. The frame rate is a slider
//! in whole FPS, which keeps a config value off its steps until it is moved.

use pengvin_game::frame_rate::Interval;
use pengvin_gpu::settings::FrameStart;
use pengvin_game::resolution::{Fsr4Preset, Output, Upscaler, common_sizes};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum NeuralIssue {
    Gpu,
    Model,
}

pub(crate) fn neural_issue(supported: bool, installed: bool) -> Option<NeuralIssue> {
    match (supported, installed) {
        (false, _) => Some(NeuralIssue::Gpu),
        (true, false) => Some(NeuralIssue::Model),
        (true, true) => None,
    }
}

macro_rules! keys {
    ($($key:ident = $value:expr;)+) => {
        $(pub const $key: &str = $value;)+
    };
}

keys! {
    FULLSCREEN = "display.fullscreen";
    OUTPUT = "display.output";
    PERF_HUD = "display.perf_hud";
    PERF_HUD_CORNER = "display.perf_hud_corner";
    PERF_HUD_SCALE = "display.perf_hud_scale";
    PERF_HUD_ALPHA = "display.perf_hud_alpha";
    PERF_HUD_BACKGROUND = "display.perf_hud_background";
    FRAME_INTERVAL = "display.frame_interval";
    MENU_FRAME_RATE = crate::settings::MenuFrameRate::KEY;
    VSYNC = "display.vsync";
    UPSCALER = "display.upscaler";
    UPSCALER_QUALITY = "display.upscaler_quality";
    NEURAL_RENDERING = "display.neural_rendering";
    NEURAL_MODEL = "display.neural_model";
    NEURAL_LAYERS = "display.neural_layers";
    NEURAL_STYLE = "display.neural_style";
    NEURAL_INTENSITY = "display.neural_intensity";
    NEURAL_LOCAL_TONE = "display.neural_local_tone";
    NEURAL_LOCAL_STRUCTURE = "display.neural_local_structure";
    NEURAL_AUTOMATIC_MASK = "display.neural_automatic_mask";
    NEURAL_SKIN_LINKED = "display.neural_skin_linked";
    NEURAL_SKIN_STRUCTURE = "display.neural_skin_structure";
    NEURAL_SEED_FIXED = "display.neural_seed_fixed";
    NEURAL_PRE_HISTORY = "display.neural_pre_history";
    NEURAL_HISTORY_STRENGTH = "display.neural_history_strength";
    NEURAL_STYLE_GRADE = "display.neural_style_grade";
    NEURAL_GRADE_ACCELERATION = "display.neural_grade_acceleration";
    NEURAL_HISTORY_F16 = "display.neural_history_f16";
    FSR4_MODEL = "display.fsr4_model";
    FSR_SHARPNESS = "display.fsr_sharpness";
    FRAME_GENERATION = crate::settings::FrameGeneration::KEY;
    DLSS_PRESET = "display.dlss_preset";
    RECONSTRUCTION = "display.ray_reconstruction";
    MULTIPLIER = "display.frame_generation_frames";
    HDR = "display.hdr";
    PHONE_WALK = "input.phone_walk";
    ADAPTIVE_TRIGGERS = "input.adaptive_triggers";
    TRIGGER_STRENGTH = "input.trigger_strength";
    RUMBLE_STRENGTH = "input.rumble_strength";
    STEAM_HAPTICS = "input.steam_haptics";
    HAPTICS_STRENGTH = "input.haptics_strength";
    LIGHT_BAR_COLOR = "input.light_bar_color";
    LIGHT_BAR_LEVEL = "input.light_bar_level";
    LIGHT_BAR_BRIGHTNESS = "input.light_bar_brightness";
    CONTROLLER_SPEAKER = "audio.controller_speaker";
    FRAME_START = "display.frame_start";
    VIGNETTE = "display.vignette";
    COLOUR_FILTER = "display.colour_filter";
    WATER_FILTER = "display.water_filter";
    WINDOW_GLASS = "display.window_glass";
    WINDOW_GLASS_STRENGTH = "display.window_glass_strength";
    WINDOW_GLASS_DISTANCE = "display.window_glass_distance";
    FOG_SMOOTHING = crate::settings::FogSmoothing::KEY;
    RAY_REGENERATION = "display.ray_regeneration";
    REGENERATION_QUALITY = "display.regeneration_quality";
    FULL_REFLECTIONS = "display.full_reflections";
    CAR_PAINT = "display.car_paint";
    CAR_PAINT_STRENGTH = "display.car_paint_strength";
    ADVANCED_GRAPHICS = "display.advanced_graphics";
    DEPTH_OF_FIELD = "display.depth_of_field";
    TEXTURE_DETAIL = crate::settings::TextureDetail::KEY;
    RAY_TRACING = crate::settings::RayTracing::KEY;
    SMALL_OBJECTS = crate::settings::SmallObjects::KEY;
    HEAT_HAZE = "display.heat_haze";
    LOD_SCALE = "graphics.lod_scale";
    GRASS_LOD = "graphics.grass_lod";
    MOTION_BLUR = "graphics.motion_blur";
    MOTION_BLUR_SCALE = "graphics.motion_blur_scale";
    ASPECT_RATIO = crate::settings::AspectRatio::KEY;
    GAMMA = "display.gamma";
    ANTI_ALIASING = crate::settings::AntiAliasing::KEY;
    HUD_SCALE = "display.hud_scale";
    MINIMAP_ZOOM = "display.minimap_zoom";
    MENU_VERBOSE = "dev.menu_verbose";
    REFRESH_SLOTS = "display.refresh_slots";
    XEFG_ASYNC = "display.xefg_async";
    FRAME_CATCH_UP = "display.frame_catch_up";
    TREE_LOD = "display.tree_lod_distance";
    MOUSE_SENSITIVITY = "input.mouse_sensitivity";
    AIM_SENSITIVITY = "input.mouse_aim_sensitivity";
    FOV_THIRD_FOOT = "display.fov_third_person_foot";
    FOV_THIRD_VEHICLE = "display.fov_third_person_vehicle";
    FOV_FIRST_FOOT = "display.fov_first_person_foot";
    FOV_FIRST_VEHICLE = "display.fov_first_person_vehicle";
}

pub const RAY_TRACED: [&str; 3] = ["display.ray_traced_reflections", "display.ray_traced_lighting", "display.ray_traced_shadows"];
pub const FOV: [&str; 4] = [FOV_THIRD_FOOT, FOV_THIRD_VEHICLE, FOV_FIRST_FOOT, FOV_FIRST_VEHICLE];

/// The menu's HDR rows: 0 Auto, 1 Off, 2 On.
pub const HDR_ROWS: [(Option<bool>, &[u8]); 3] = [(None, b"Auto\0"), (Some(false), b"Off\0"), (Some(true), b"On\0")];

pub fn hdr_mode_of(hdr: bool) -> i32 {
    HDR_ROWS.iter().position(|row| row.0 == Some(hdr)).map_or(0, |at| at as i32)
}

/// `display.hdr` for an HDR row. Auto is None: the key is taken out, and the next launch gets the default.
pub fn hdr_of(mode: i32) -> Option<bool> {
    usize::try_from(mode).ok().and_then(|at| HDR_ROWS.get(at)).and_then(|row| row.0)
}

pub fn frame_start_of(index: i32) -> FrameStart {
    match FrameStart::ALL.get(index as usize).copied().unwrap_or_default() {
        FrameStart::AntiLag if pengvin_gpu::reflex_offered() => FrameStart::Reflex,
        start => start,
    }
}

/// Anti-Lag 2 and Reflex share the last row: no card offers both.
pub fn frame_start_row(start: FrameStart) -> i32 {
    match start {
        FrameStart::Reflex => FrameStart::AntiLag as i32,
        start => start as i32,
    }
}

/// The last Low Latency row: AMD Anti-Lag 2 or NVIDIA Reflex only on a card that offers it.
pub fn frame_start_last(offered: bool) -> i32 {
    (if offered { FrameStart::AntiLag } else { FrameStart::GpuWait }) as i32
}

/// The size at `aspect` whose height is nearest `height`: a picked size kept across an aspect change.
pub fn nearest_size(height: u32, aspect: f32) -> Option<Output> {
    common_sizes(aspect).iter().min_by_key(|&&(_, h)| h.abs_diff(height)).map(|&(w, h)| Output::Size(w, h))
}

/// The rows of pengvin-menu.ini's old `output_res_preset`, which the move to config.toml reads.
const OLD_OUTPUTS: [(Output, &str); 9] = [
    (Output::Monitor, "Native"),
    (Output::Size(3840, 2160), "3840x2160"),
    (Output::Size(3840, 1600), "3840x1600"),
    (Output::Size(3440, 1440), "3440x1440"),
    (Output::Size(2560, 1440), "2560x1440"),
    (Output::Size(2560, 1080), "2560x1080"),
    (Output::Size(1920, 1080), "1920x1080"),
    (Output::Size(1664, 936), "1664x936"),
    (Output::Size(1280, 720), "1280x720"),
];

/// The frame rate caps the launcher offers: a label and the least milliseconds between frames.
pub const RATES: [(&str, f64); 10] = [
    (Interval::UNCAPPED, 0.0),
    ("240 FPS", 1000.0 / 240.0),
    ("144 FPS", 1000.0 / 144.0),
    ("120 FPS", 1000.0 / 120.0),
    ("100 FPS", 10.0),
    ("90 FPS", 1000.0 / 90.0),
    ("75 FPS", 1000.0 / 75.0),
    ("60 FPS", 1000.0 / 60.0),
    ("45 FPS", 1000.0 / 45.0),
    ("30 FPS", 1000.0 / 30.0),
];

/// The refresh in Hz of the screen `monitor` names, or with none named the fastest one connected; `None` where DRM
/// does not say.
pub fn screen_hz(screens: &[pengvin_linux::drm::ConnectorInfo], monitor: Option<&str>) -> Option<u32> {
    match monitor {
        Some(name) => screens.iter().find(|c| c.name.eq_ignore_ascii_case(name))?.refresh_hz,
        None => screens.iter().filter_map(|c| c.refresh_hz).max(),
    }
}

/// The caps whose frames each last 2, 3 or 4 of `hz`'s refreshes, so frame generation fills every refresh and a fixed
/// refresh shows each frame as long: rounded down where they are no whole FPS, so frames never come early. None under
/// the slider's 30.
pub fn refresh_caps(hz: u32) -> impl Iterator<Item = u16> {
    (2..=4).map(move |n| (hz / n) as u16).filter(|&fps| fps >= 30)
}

pub fn slider_caps() -> &'static [u16] {
    static CAPS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    CAPS.get_or_init(|| {
        let launcher = RATES.iter().filter(|r| r.1 > 0.0).map(|r| (1000.0 / r.1).round() as u16);
        let screen = if cfg!(test) {
            None
        } else {
            let monitor = crate::settings::get().display.monitor.as_ref().map(|m| m.as_str());
            screen_hz(&pengvin_linux::drm::connected_connectors(), monitor)
        };
        let mut caps: Vec<u16> = (30..=240).step_by(5).chain(launcher).chain(screen.into_iter().flat_map(refresh_caps)).collect();
        caps.sort_unstable();
        caps.dedup();
        caps
    })
}

/// The slider's last step: no cap of ours.
pub fn slider_top() -> f32 {
    slider_caps().len() as f32
}

/// Where the slider stands for `interval`: the cap nearest its FPS, or the step past the top for none of our caps.
pub fn slider_position(interval: Interval) -> f32 {
    match interval {
        Interval::Ms(ms) if ms > 0.0 => {
            let fps = 1000.0 / ms;
            let caps = slider_caps();
            (0..caps.len()).min_by(|&a, &b| (f64::from(caps[a]) - fps).abs().total_cmp(&(f64::from(caps[b]) - fps).abs())).unwrap_or(0) as f32
        }
        _ => slider_top(),
    }
}

/// The cap a slider position sets: 1000 / FPS ms of the cap there, or 0 (Uncapped) past the top.
pub fn slider_interval(position: f32) -> Interval {
    let caps = slider_caps();
    match position.is_finite().then(|| position.round().max(0.0) as usize).and_then(|i| caps.get(i)) {
        Some(&fps) => Interval::Ms(1000.0 / f64::from(fps)),
        None => Interval::Ms(0.0),
    }
}

/// What the slider's value column shows at `position`: the cap's FPS, or Off past the top.
pub fn slider_label(position: f32) -> &'static [u8] {
    static LABELS: std::sync::OnceLock<Vec<Vec<u8>>> = std::sync::OnceLock::new();
    let labels = LABELS.get_or_init(|| {
        slider_caps().iter().map(|fps| format!("{fps}\0").into_bytes()).chain([b"Off\0".to_vec()]).collect()
    });
    &labels[(position.round().max(0.0) as usize).min(labels.len() - 1)]
}

/// Whether the slider shows `interval` as it is: config.toml can give a cap off its steps (144 FPS), one past its
/// ends (50 ms) or the title's own timing, which the slider stands near but would change once moved.
pub fn slider_holds(interval: Interval) -> bool {
    same_interval(slider_interval(slider_position(interval)), interval)
}

/// The name of a frame rate cap: "Uncapped", "60 FPS", or the config's own value when it is no whole FPS.
pub fn rate_name(interval: Interval) -> String {
    match interval {
        Interval::Title => pengvin_core::config::TITLE_DEFAULT.to_owned(),
        Interval::Ms(ms) if ms <= 0.0 => Interval::UNCAPPED.to_owned(),
        Interval::Ms(ms) => {
            let fps = (1000.0 / ms).round();
            if same_interval(Interval::Ms(1000.0 / fps), interval) { format!("{fps} FPS") } else { format!("{ms} ms") }
        }
    }
}

/// Milliseconds as the menu writes them to config.toml: 16.667, not 16.666666666666668.
pub fn written_ms(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

/// Two intervals the menu treats as the same row: a written 16.667 is the 60 FPS row.
pub fn same_interval(a: Interval, b: Interval) -> bool {
    match (a, b) {
        (Interval::Title, Interval::Title) => true,
        (Interval::Ms(a), Interval::Ms(b)) => (a - b).abs() < 0.001,
        _ => false,
    }
}

/// A menu row's values, with a label for each.
#[derive(Debug, Clone, PartialEq)]
pub struct Rows<T> {
    pub values: Vec<T>,
    pub labels: Vec<String>,
}

impl<T: Copy> Rows<T> {
    /// The row of `value`.
    pub fn index(&self, value: T, same: impl Fn(T, T) -> bool) -> usize {
        self.values.iter().position(|&row| same(row, value)).unwrap_or(0)
    }

    /// The value of row `index`, or the first row's.
    pub fn value(&self, index: i32) -> T {
        let at = usize::try_from(index).unwrap_or(0);
        self.values.get(at).or(self.values.first()).copied().expect("a menu row list is never empty")
    }

    pub fn last(&self) -> i32 {
        i32::try_from(self.values.len().saturating_sub(1)).unwrap_or(0)
    }
}

/// The name of the output size that follows the screen, as the aspect ratio's.
pub fn match_monitor() -> &'static str {
    crate::settings::AspectRatio::Auto.label()
}

/// The output rows: None (the monitor's size), the common sizes of `aspect`, then each of `configs` (the run's value,
/// and what a reset goes back to) as a row of its own when it is none of those.
pub fn output_rows(aspect: f32, configs: &[Option<Output>]) -> Rows<Option<Output>> {
    let mut values: Vec<Option<Output>> = vec![None];
    values.extend(common_sizes(aspect).iter().map(|&(w, h)| Some(Output::Size(w, h))));
    let mut labels: Vec<String> = vec![match_monitor().to_owned()];
    labels.extend(values[1..].iter().flatten().map(Output::to_string));
    for &config in configs {
        if let Some(output @ Output::Size(..)) = config
            && !values.contains(&config)
        {
            values.push(config);
            labels.push(output.to_string());
        }
    }
    Rows { values, labels }
}

pub fn fps(ms: f64) -> String {
    let ms = RATES
        .into_iter()
        .map(|(_, preset)| preset)
        .find(|&preset| same_interval(Interval::Ms(preset), Interval::Ms(ms)))
        .unwrap_or(ms);
    let rate = if ms == 0.0 { 0.0 } else { 1000.0 / ms };
    if rate.round() > 0.0 && same_interval(Interval::Ms(ms), Interval::Ms(1000.0 / rate.round())) {
        return format!("{rate:.0}");
    }
    format!("{rate:.3}").trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// Whether `picked` waits for the next launch in a run that booted with `booted`. The title's own timing cannot
/// come back mid-run once the boot patched the title's rate to our cap, so this run keeps the cap; every cap of
/// ours applies live.
pub fn rate_waits_for_restart(picked: Interval, booted: Interval) -> bool {
    matches!((picked, booted), (Interval::Title, Interval::Ms(_)))
}

/// The row of `output`; an older "monitor" value stands on Match Monitor.
pub fn output_index(rows: &Rows<Option<Output>>, output: Option<Output>) -> usize {
    rows.index(output.filter(|output| *output != Output::Monitor), |a, b| a == b)
}

/// The rate the title's own setting is told for `interval`: 60, 45 or 30 when the cap is one of those, else 0
/// (none). None leaves the title's setting as it booted.
pub fn title_rate(interval: Interval) -> Option<u32> {
    match interval {
        Interval::Title => None,
        Interval::Ms(ms) if ms <= 0.0 => Some(0),
        Interval::Ms(ms) => Some(match (1000.0 / ms).round() as u32 {
            rate @ (30 | 45 | 60) => rate,
            _ => 0,
        }),
    }
}

pub fn quality_index(quality: Fsr4Preset) -> i32 {
    Fsr4Preset::ALL.iter().position(|&row| row == quality).map_or(2, |at| at as i32)
}

/// The row of the quality whose scale is in use.
pub fn running_quality(runs_at: fn(f32) -> bool) -> i32 {
    quality_index(Fsr4Preset::ALL.into_iter().find(|quality| runs_at(quality.scale())).unwrap_or(Fsr4Preset::Performance))
}

pub fn quality_of(index: i32) -> Fsr4Preset {
    Fsr4Preset::ALL[usize::try_from(index).unwrap_or(0).min(Fsr4Preset::ALL.len() - 1)]
}

/// What a pause-menu ini from before the menu shared these settings held for them, as config keys and values.
/// Only the keys it sets: its `frame_rate_preset` and `output_res_preset` count the rows the menu had then.
pub fn from_old_ini(text: &str) -> Vec<(&'static str, toml::Value)> {
    const OLD_RATES: [f64; 9] =
        [0.0, 1000.0 / 240.0, 1000.0 / 144.0, 1000.0 / 120.0, 1000.0 / 90.0, 1000.0 / 75.0, 1000.0 / 60.0, 1000.0 / 45.0, 1000.0 / 30.0];
    let mut found = Vec::new();
    let mut quality = None;
    let mut upscaler = None;
    // The first pause menus saved every row, gamma, anti-aliasing and motion blur at their defaults too: those mean
    // the title's own.
    let every_row = text.starts_with("// PengVIn native pause-menu options.") && text.contains("log_forwarders = ");
    let mut old_fov_scale = None;
    let mut fov_rows = false;
    for (key, value) in super::config::entries(text) {
        let number = value.parse::<i32>().ok();
        let float = value.parse::<f64>().ok().filter(|f| f.is_finite());
        let round = |f: f64| (f * 1000.0).round() / 1000.0;
        match key {
            "aspect_ratio" => {
                if let Some(aspect) = number.and_then(|at| crate::settings::AspectRatio::ALL.get(usize::try_from(at).ok()?))
                    && *aspect != crate::settings::AspectRatio::Auto
                {
                    found.push((ASPECT_RATIO, toml::Value::String(pengvin_core::config::name(aspect))));
                }
            }
            "minimap_zoom" => {
                if let Some(level) = number.filter(|level| (1..=10).contains(level) && *level != 5) {
                    found.push((MINIMAP_ZOOM, toml::Value::Integer(level.into())));
                }
            }
            "hud_scale" => {
                if let Some(scale) = float.filter(|scale| *scale != 1.0) {
                    found.push((HUD_SCALE, toml::Value::Float(round(scale.clamp(0.8, 1.5)))));
                }
            }
            "gamma" => {
                if let Some(gamma) = float.filter(|gamma| !(every_row && *gamma == 15.0)) {
                    found.push((GAMMA, toml::Value::Integer(gamma.round().clamp(0.0, 30.0) as i64)));
                }
            }
            "taa_mode" => {
                if let Some(mode) = number.filter(|mode| (0..=2).contains(mode) && !(every_row && *mode == 2)) {
                    let mode = crate::settings::AntiAliasing::ALL[mode as usize];
                    found.push((ANTI_ALIASING, toml::Value::String(pengvin_core::config::name(&mode))));
                }
            }
            "motion_blur" => {
                if let Some(on) = super::config::parse_bool(value).filter(|on| !(every_row && *on)) {
                    found.push((MOTION_BLUR, toml::Value::Boolean(on)));
                }
            }
            "motion_blur_scale" => {
                if let Some(scale) = float.filter(|scale| !(every_row && *scale == 1.0)) {
                    found.push((MOTION_BLUR_SCALE, toml::Value::Float(round(scale.clamp(0.0, 2.0)))));
                }
            }
            // View Distance multiplied the title's own lodScale, 1.0 in every preset.
            "tree_lod_distance" => {
                if let Some(scale) = float {
                    let distance = scale.clamp(crate::tree_lod::MIN as f64, crate::tree_lod::MAX as f64).round();
                    found.push((TREE_LOD, toml::Value::Integer(distance as i64)));
                }
            }
            "view_distance" => {
                if let Some(scale) = float.filter(|scale| *scale != 1.0) {
                    found.push((LOD_SCALE, toml::Value::Float(round(scale.clamp(0.25, 3.0)))));
                }
            }
            "verbose_logging" => {
                if super::config::parse_bool(value) == Some(true) {
                    found.push((MENU_VERBOSE, toml::Value::Boolean(true)));
                }
            }
            "fov_scale" => old_fov_scale = float,
            key if let Some(cam) = super::gameplay_fov::Cam::ALL.into_iter().find(|cam| cam.key() == key) => {
                fov_rows = true;
                if let Ok(degrees) = value.parse::<u32>()
                    && degrees != 0
                {
                    found.push((FOV[cam as usize], toml::Value::Integer(super::gameplay_fov::snap_degrees(degrees).into())));
                }
            }
            "window_mode" => {
                if let Some(mode) = number {
                    found.push((FULLSCREEN, toml::Value::Boolean(mode != 1)));
                }
            }
            "output_res_preset" => {
                // Native was the monitor's size: config.toml's default.
                if let Some((output @ Output::Size(..), _)) = number.and_then(|at| OLD_OUTPUTS.get(usize::try_from(at).ok()?)) {
                    found.push((OUTPUT, toml::Value::String(output.to_string())));
                }
            }
            "frame_rate_preset" => {
                if let Some(&ms) = number.and_then(|at| OLD_RATES.get(usize::try_from(at).ok()?)) {
                    found.push((FRAME_INTERVAL, toml::Value::Float(written_ms(ms))));
                }
            }
            "vsync_enabled" => {
                if let Some(on) = super::config::parse_bool(value) {
                    found.push((VSYNC, toml::Value::Boolean(on)));
                }
            }
            // Row 5 was SGSR 2, which never had a config value.
            "upscaler_backend" => {
                upscaler = number.filter(|row| *row != 5).map(|row| match row {
                    1 => Upscaler::Dlss,
                    2 => Upscaler::Fsr3,
                    3 => Upscaler::Fsr4,
                    4 => Upscaler::Xess,
                    6 => Upscaler::Title,
                    _ => Upscaler::Off,
                })
            }
            "upscaler_quality" => quality = number.filter(|at| (0..6).contains(at)).map(quality_of),
            _ => {}
        }
    }
    if let Some(upscaler) = upscaler {
        found.push((UPSCALER, toml::Value::String(pengvin_core::config::name(&upscaler))));
        if upscaler != Upscaler::Off
            && let Some(quality) = quality
        {
            found.push((UPSCALER_QUALITY, toml::Value::String(quality.name().to_owned())));
        }
    }
    // An ini from before the per-camera rows: its Player FOV Scale gives the on-foot rows the degrees it gave each.
    if !fov_rows && let Some(scale) = old_fov_scale {
        let (third, first) = super::gameplay_fov::migrate_old_scale(scale as f32);
        for (cam, degrees) in [(super::gameplay_fov::Cam::ThirdFoot, third), (super::gameplay_fov::Cam::FirstFoot, first)] {
            if degrees != 0 {
                found.push((FOV[cam as usize], toml::Value::Integer(degrees.into())));
            }
        }
    }
    found
}

/// Whether a line of the pause-menu ini is one a run moves out: every key the ini held is a config.toml key now
/// or no longer applies. The ini's frame generation, HDR, Anti-Lag 2 and icon keys are among them, but
/// `from_old_ini` gives none of their values: the config's keys were what ran, and no row changed the icon.
pub fn is_old_ini_line(line: &str) -> bool {
    const OLD: &[&str] = &[
        "window_mode",
        "output_res_preset",
        "frame_rate_preset",
        "vsync_enabled",
        "upscaler_backend",
        "upscaler_quality",
        "frame_gen_backend",
        "hdr_mode",
        "amd_antilag",
        "aspect_ratio",
        "minimap_zoom",
        "hud_scale",
        "gamma",
        "taa_mode",
        "motion_blur",
        "motion_blur_scale",
        "view_distance",
        "tree_lod_distance",
        "verbose_logging",
        "fov_scale",
        "fov_third_person_foot",
        "fov_third_person_vehicle",
        "fov_first_person_foot",
        "fov_first_person_vehicle",
        "solid_unfocused_icon",
        "icon_stroke_width",
        "icon_color",
        "icon_size_preset",
        "icon_opacity",
        "log_forwarders",
    ];
    super::config::entries(line).any(|(key, _)| OLD.contains(&key))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VsyncAdvice {
    WaylandMailbox,
    FixedRefresh(Option<u32>),
}

impl VsyncAdvice {
    pub fn from_context(ctx: pengvin_gpu::vk::swapchain::VsyncAdviceContext) -> Option<Self> {
        use pengvin_gpu::vk::swapchain::RefreshSupport;
        match (ctx.wayland_mailbox, ctx.refresh) {
            (true, _) => Some(Self::WaylandMailbox),
            (false, RefreshSupport::Fixed(hz)) => Some(Self::FixedRefresh(hz)),
            (false, RefreshSupport::Unknown | RefreshSupport::Variable) => None,
        }
    }

    pub fn description(self) -> String {
        match self {
            Self::WaylandMailbox => {
                "Not recommended: Wayland mailbox already prevents tearing without VSync's overhead."
                    .to_owned()
            }
            Self::FixedRefresh(Some(hz)) => format!(
                "Not recommended: no VRR detected ({hz} Hz fixed), so VSync locks lower frame rates to a fraction of {hz} Hz."
            ),
            Self::FixedRefresh(None) => {
                "Not recommended: no VRR detected, so VSync locks lower frame rates to a fraction of the refresh rate."
                    .to_owned()
            }
        }
    }
}

/// Resolves pre-launch VSync advice context for the launcher GUI from the Wayland mailbox probe,
/// DRM connector capabilities, the configured `display.monitor` (if any), and the launcher's
/// current monitor.
pub fn launcher_vsync_context(
    wayland_mailbox: bool,
    selected_monitor: Option<&str>,
    current_monitor: Option<&str>,
    connectors: &[pengvin_linux::drm::ConnectorInfo],
    monitor_refresh_hz: impl Fn(&str) -> Option<u32>,
) -> pengvin_gpu::vk::swapchain::VsyncAdviceContext {
    use pengvin_gpu::vk::swapchain::{RefreshSupport, VsyncAdviceContext};

    let target = selected_monitor
        .or(current_monitor)
        .and_then(|name| connectors.iter().find(|c| c.name.eq_ignore_ascii_case(name)))
        .or_else(|| (selected_monitor.is_none() && connectors.len() == 1).then(|| &connectors[0]));

    let refresh = match target {
        Some(conn) => match conn.vrr_capable {
            Some(false) => RefreshSupport::Fixed(conn.refresh_hz.or_else(|| monitor_refresh_hz(&conn.name))),
            Some(true) => RefreshSupport::Variable,
            None => RefreshSupport::Unknown,
        },
        None if selected_monitor.is_none() && !connectors.is_empty() => {
            let mut saw_fixed = false;
            let mut saw_variable = false;
            for conn in connectors {
                match conn.vrr_capable {
                    Some(false) => saw_fixed = true,
                    Some(true) => saw_variable = true,
                    None => {}
                }
            }
            if saw_fixed && !saw_variable && connectors.iter().all(|c| c.vrr_capable == Some(false)) {
                RefreshSupport::Fixed(None)
            } else {
                RefreshSupport::Unknown
            }
        }
        None => RefreshSupport::Unknown,
    };

    VsyncAdviceContext { wayland_mailbox, refresh }
}

use std::collections::BTreeMap;
use std::ffi::OsString;

use pengvin_core::config::{Entry, Source};
use pengvin_core::gpu::{AMD, INTEL, NVIDIA, pci_table};
use pengvin_game::resolution::{Fsr4Preset, Output, Upscaler};
use pengvin_runtime::script_hook::{
    BENCHMARK_CLOCK, BENCHMARK_INVINCIBLE, BENCHMARK_MAX_WANTED_LEVEL, BENCHMARK_WEATHER,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Provenance, RunId};
use crate::run::driver::{self, Driver, Gpu};
use crate::settings::{Decided, Family, FrameGeneration, Resolved, Settings};

const MAX_FACT: usize = 120;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum MenuGraphics {
    Disabled,
    Enabled {
        aspect: i32,
        /// The old Player FOV Scale; recorded by runs before the per-camera FOV rows.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fov_scale: Option<f32>,
        /// The FOV rows (third person on foot, in a vehicle, first person on foot, in a vehicle): horizontal degrees
        /// at 16:9, 0 = the title's own. None while every row is at Game default.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fov_degrees: Option<[u32; 4]>,
        hud_scale: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        minimap_zoom: Option<i32>,
        gamma: Option<f32>,
        taa: Option<i32>,
        motion_blur: Option<bool>,
        blur_scale: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        view_distance: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tree_lod_distance: Option<f32>,
        vignette: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        heat_haze: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        colour_filter: Option<bool>,
        depth_of_field: bool,
        /// The live graphics rows (Texture Detail, Ray Tracing with its parts off, the geometry rows); exports from
        /// before them have none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        texture_detail: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ray_tracing: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ray_tracing_parts_off: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        geometry: Option<[i32; 3]>,
    },
}

impl MenuGraphics {
    pub fn current() -> Self {
        use crate::pengvin_menu::{self, config};
        if !pengvin_menu::enabled() { return Self::Disabled; }
        let boot = pengvin_menu::boot_state();
        let fields = config::overrides();
        Self::Enabled {
            aspect: boot.map_or_else(config::aspect_ratio, |b| b.aspect),
            fov_scale: None,
            fov_degrees: {
                use crate::pengvin_menu::gameplay_fov::Cam;
                let rows = Cam::ALL.map(config::fov_degrees);
                rows.iter().any(|&d| d != 0).then_some(rows)
            },
            hud_scale: boot.filter(|b| b.use_vi_ultrawide).map_or_else(config::hud_scale, |b| b.hud_scale),
            minimap_zoom: (pengvin_menu::hook::minimap_zoom_available() && config::minimap_zoom() != crate::settings::MinimapZoom::default().get())
                .then(config::minimap_zoom),
            gamma: (fields & config::GAMMA != 0).then(config::gamma),
            taa: (fields & config::TAA != 0).then(config::title_taa_mode),
            motion_blur: (fields & config::BLUR != 0).then(config::motion_blur),
            // Changed on the page this run: config.toml's graphics keys give what the run launched with.
            view_distance: (fields & config::LOD != 0).then(config::lod_scale),
            blur_scale: (fields & config::BLUR_SCALE != 0).then(config::motion_blur_scale),
            tree_lod_distance: (crate::tree_lod::available() && config::tree_lod_distance() != crate::tree_lod::DEFAULT)
                .then(config::tree_lod_distance),
            vignette: config::vignette(),
            heat_haze: crate::heat_haze::available().then(crate::heat_haze::enabled),
            colour_filter: Some(config::colour_filter()),
            depth_of_field: crate::title::depth_of_field_active(),
            texture_detail: Some(config::texture_detail()),
            ray_tracing: Some(config::ray_tracing()),
            ray_tracing_parts_off: Some(crate::settings::parts_off(config::ray_tracing_mode(), [0, 1, 2].map(config::ray_traced))),
            // Detail and grass distance are graphics keys now: their rows stay at 0, Full.
            geometry: Some([0, 0, config::small_objects()]),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) menu: Option<MenuGraphics>,
    run_id: RunId,
    env: BTreeMap<String, Value>,
    dropped_env: usize,
    settings: BTreeMap<String, Setting>,
    dropped_settings: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    conditions: Option<LaunchConditions>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchConditions {
    clock: String,
    weather: String,
    max_wanted_level: i32,
    invincible: bool,
}

impl LaunchConditions {
    fn fixed() -> Self {
        let (hour, minute) = BENCHMARK_CLOCK;
        Self {
            clock: format!("{hour:02}:{minute:02}:00"),
            weather: BENCHMARK_WEATHER.into(),
            max_wanted_level: BENCHMARK_MAX_WANTED_LEVEL,
            invincible: BENCHMARK_INVINCIBLE,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Setting {
    origin: Origin,
    value: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Origin {
    Default,
    File,
    Menu,
    Profile,
    Flag,
}

impl From<Source> for Origin {
    fn from(source: Source) -> Self {
        match source {
            Source::Default => Self::Default,
            Source::File => Self::File,
            Source::Profile(_) => Self::Profile,
            Source::Flag(_) => Self::Flag,
        }
    }
}

impl LaunchSnapshot {
    // The requested multiplier stays fixed even when a particular batch
    // presents fewer frames to fit the monitor's refresh interval.
    #[cfg(feature = "launcher")]
    pub(crate) fn requested_generation(&self, backend: FrameGeneration, frames: u32) -> bool {
        self.settings
            .get(FrameGeneration::KEY)
            .is_some_and(|s| s.value == serde_json::json!(backend))
            && self
                .settings
                .get("display.frame_generation_frames")
                .is_some_and(|s| s.value == frames)
    }

    pub(crate) fn for_run(&self, run_id: RunId) -> Self {
        Self { run_id, ..self.clone() }
    }

    pub(crate) fn belongs_to(&self, run_id: &RunId) -> bool {
        self.run_id == *run_id
    }

    pub(crate) fn is_shareable(&self) -> bool {
        self.conditions
            .as_ref()
            .is_none_or(|conditions| *conditions == LaunchConditions::fixed())
            && self
                .env
                .iter()
                .all(|(key, value)| env_rule(key).is_some_and(|rule| rule.accepts(value)))
            && self.settings.iter().all(|(key, setting)| rules(key).any(|rule| rule.accepts(&setting.value)))
    }
}

/// Pass the same inherited-variable filter used to remove driver overrides at child spawn.
pub(crate) fn snapshot(
    run_id: RunId,
    resolved: &Resolved,
    decided: &Decided,
    title_overrides: &BTreeMap<String, String>,
    driver_variable: impl Fn(&str) -> bool,
) -> LaunchSnapshot {
    let env = launch_env(std::env::vars_os(), title_overrides, driver_variable);
    sanitize_snapshot(run_id, env, decided.ran(resolved.entries()))
}

fn launch_env(
    inherited: impl IntoIterator<Item = (OsString, OsString)>,
    title_overrides: &BTreeMap<String, String>,
    driver_variable: impl Fn(&str) -> bool,
) -> BTreeMap<OsString, OsString> {
    let mut env: BTreeMap<_, _> = inherited
        .into_iter()
        .filter(|(key, _)| !key.to_str().is_some_and(&driver_variable))
        .collect();
    env.extend(
        title_overrides
            .iter()
            .map(|(key, value)| (key.into(), value.into())),
    );
    env
}

pub(crate) fn sanitize_snapshot(
    run_id: RunId,
    env: impl IntoIterator<Item = (OsString, OsString)>,
    settings: impl IntoIterator<Item = Entry>,
) -> LaunchSnapshot {
    let mut result = LaunchSnapshot {
        menu: None,
        run_id,
        env: BTreeMap::new(),
        dropped_env: 0,
        settings: BTreeMap::new(),
        dropped_settings: 0,
        conditions: Some(LaunchConditions::fixed()),
    };
    for (key, value) in env {
        if let Some((key, value)) = key.to_str().and_then(|key| {
            let value = env_rule(key)?.parse_env(value.to_str()?)?;
            Some((key, value))
        }) {
            result.env.insert(key.to_owned(), value);
        } else {
            result.dropped_env += 1;
        }
    }
    for entry in settings {
        if entry.value.is_none() && entry.key.starts_with("graphics.") {
            continue;
        }
        let value = rules(&entry.key).find_map(|rule| rule.setting(entry.value.clone()));
        if let Some(value) = value {
            result.settings.insert(
                entry.key,
                Setting {
                    origin: entry.source.into(),
                    value,
                },
            );
        } else {
            result.dropped_settings += 1;
        }
    }
    result
}

#[derive(Clone, Copy)]
enum Rule {
    Present,
    Bool,
    Unsigned,
    KeptMb,
    Size,
    Number,
    OptionalNumber,
    NumberPair,
    Choice(&'static [&'static str]),
    ChoiceOrSwitch(&'static [&'static str]),
    Graphic(fn(&Value) -> bool),
    Flags(&'static [&'static str]),
    Interval,
    Output,
    Vulkan,
    Path,
    Experiment,
}

impl Rule {
    fn parse_env(self, text: &str) -> Option<Value> {
        let value = match self {
            Self::Present => Value::Bool(!text.is_empty()),
            Self::Bool => Value::Bool(match text {
                "0" => false,
                "1" => true,
                _ => return None,
            }),
            Self::Unsigned if text.bytes().all(|byte| byte.is_ascii_digit()) => {
                Value::from(text.parse::<u64>().ok()?)
            }
            Self::Size => {
                let (count, unit) = text.split_at_checked(text.len().checked_sub(1)?)?;
                let (digits, scale) = match unit {
                    "K" | "k" => (count, 1 << 10),
                    "M" | "m" => (count, 1 << 20),
                    "G" | "g" => (count, 1 << 30),
                    _ if text.bytes().all(|byte| byte.is_ascii_digit()) => (text, 1 << 30),
                    _ => return None,
                };
                if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                let bytes = digits.parse::<u64>().ok()?.checked_mul(scale)?;
                Value::from(if bytes == 0 { 1 << 30 } else { bytes })
            }
            Self::Choice(_) | Self::ChoiceOrSwitch(_) => Value::from(text),
            Self::Flags(_) => Value::Array(text.split(',').map(Value::from).collect()),
            _ => return None,
        };
        self.accepts(&value).then_some(value)
    }

    fn setting(self, value: Option<toml::Value>) -> Option<Value> {
        let value = match (self, value) {
            (Self::Path, value) => path_state(value.is_some()),
            (Self::Present, value) => Value::Bool(value.is_some()),
            (Self::Vulkan, Some(toml::Value::Table(mut table))) => {
                serde_json::json!({
                    "family": table.remove("family")?.as_str()?,
                    "icd": path_state(table.contains_key("icd")),
                })
            }
            (_, Some(value)) => serde_json::to_value(value).ok()?,
            (_, None) => Value::Null,
        };
        self.accepts(&value).then_some(value)
    }

    fn accepts(self, value: &Value) -> bool {
        let choice = |allowed: &[&str]| value.as_str().is_some_and(|text| allowed.contains(&text));
        match self {
            Self::Bool | Self::Present => value.is_boolean(),
            Self::Unsigned | Self::Size => value.as_u64().is_some(),
            Self::KeptMb => value.is_null()
                || value
                    .as_u64()
                    .is_some_and(|mb| pengvin_gpu::settings::KeptMb::new(mb).is_ok()),
            Self::Number => value.is_number(),
            Self::OptionalNumber => value.is_null() || value.is_number(),
            Self::NumberPair => value.as_array().is_some_and(|arr| arr.len() == 2 && arr.iter().all(Value::is_number)),
            Self::Choice(allowed) => choice(allowed),
            Self::ChoiceOrSwitch(allowed) => value.is_boolean() || choice(allowed),
            Self::Graphic(check) => (value.is_string() || value.is_boolean() || value.is_number()) && check(value),
            Self::Flags(allowed) => value.as_array().is_some_and(|flags| {
                !flags.is_empty()
                    && flags.len() <= allowed.len()
                    && flags.iter().enumerate().all(|(index, flag)| {
                        flag.as_str().is_some_and(|text| allowed.contains(&text))
                            && !flags[..index].contains(flag)
                    })
            }),
            Self::Interval => value.is_number() || choice(&["title"]),
            Self::Output => {
                value.is_null()
                    || value.as_str().is_some_and(|text| {
                        if text == "monitor" {
                            return true;
                        }
                        text.split_once('x').is_some_and(|(width, height)| {
                            width
                                .parse()
                                .ok()
                                .zip(height.parse().ok())
                                .is_some_and(|(w, h)| {
                                    Output::size(w, h)
                                        .is_ok_and(|output| output.to_string() == text)
                                })
                        })
                    })
            }
            Self::Vulkan => {
                choice(&["auto", "radv", "host"])
                    || value.as_object().is_some_and(|map| {
                        map.len() == 2
                            && map.get("family").is_some_and(|value| {
                                Self::Choice(&["radv", "nvidia", "mesa"]).accepts(value)
                            })
                            && map
                                .get("icd")
                                .is_some_and(|value| Self::Path.accepts(value))
                    })
            }
            Self::Path => choice(&["set", "unset"]),
            Self::Experiment => {
                value.is_null()
                    || value.is_boolean()
                    || value.is_number()
                    || serde_json::from_value::<crate::settings::Switch>(value.clone()).is_ok()
            }
        }
    }
}

fn path_state(set: bool) -> Value {
    Value::from(if set { "set" } else { "unset" })
}

fn env_rule(key: &str) -> Option<Rule> {
    Some(match key {
        "SteamGameId" => Rule::Present,
        "DISABLE_LSFGVK"
        | "DISABLE_MANGOHUD"
        | "DISABLE_VK_LAYER_VALVE_steam_overlay_1"
        | "ENABLE_VK_LAYER_VALVE_steam_overlay_1"
        | "MANGOHUD"
        | "MESA_SHADER_CACHE_DISABLE"
        | "RADV_UM_STATS"
        | "SDL_JOYSTICK_DISABLE_UDEV"
        | "__GL_SHADER_DISK_CACHE"
        | "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP" => Rule::Bool,
        "__GL_SHADER_DISK_CACHE_MAX_SIZE" | "__GL_SHADER_DISK_CACHE_SIZE" => Rule::Unsigned,
        "MESA_SHADER_CACHE_MAX_SIZE" => Rule::Size,
        "__GL_YIELD" => Rule::Choice(&["USLEEP", "NOTHING"]),
        "RADV_DEBUG" => Rule::Flags(&["nocache", "noibchaining", "nodcc"]),
        "RADV_EXPERIMENTAL" => Rule::Flags(&["transfer_queue"]),
        "RADV_PERFTEST" => Rule::Flags(&["localbos", "nosam", "sam"]),
        _ => return None,
    })
}

const QUALITIES: [&str; 6] = ["native", "ultra_quality", "quality", "balanced", "performance", "ultra_performance"];

fn rules(key: &str) -> impl Iterator<Item = Rule> {
    [setting_rule(key), retired_rule(key)].into_iter().flatten()
}

fn retired_rule(key: &str) -> Option<Rule> {
    use crate::settings::retired::{self, Kind, Lit, Now};
    // Exports from when these were folders carry "set" or "unset"; they stay readable.
    if matches!(key, "title.mod_menu" | "title.villain_wear") {
        return Some(Rule::Path);
    }
    if key == "graphics.directional_shadow_quality" {
        return setting_rule("graphics.sun_shadow_quality");
    }
    match &retired::find(key)?.now {
        Now::Moved(dest) => setting_rule(dest),
        Now::Switch(_) => Some(Rule::Bool),
        Now::Always(Lit::Bool(_)) => Some(Rule::Bool),
        Now::Always(Lit::Float(_)) => Some(Rule::Number),
        Now::Always(Lit::Str(_)) => None,
        Now::Gone(Kind::Bool | Kind::BoolOrStr, _) => Some(Rule::Bool),
        Now::Gone(Kind::Str, _) => Some(Rule::Path),
        Now::Gone(Kind::Number, _) => Some(Rule::Number),
        Now::Gone(Kind::NumberPair, _) => Some(Rule::NumberPair),
        Now::Computed(_) => None,
    }
}

fn setting_rule(key: &str) -> Option<Rule> {
    Some(match key {
        "dev.draw_probe" | "game" | "paths.saves" | "paths.cache" | "paths.logs" | "paths.deps" | "title.dialog"
        | "display.hud_config" | "input.mouse_tune" | "dev.threads_log" | "title.mods" | "title.mod_menu_dir" | "title.villain_wear_dir"
        | "dev.script.route" | "dev.audio_capture" | "dev.title_set" | "dev.fg_capture" | "dev.upscaler_capture" | "dev.frame_work" => Rule::Path,
        "dev.frame_work_at" => Rule::Present,
        "graphics.rt_local_shadow_fix" => Rule::Bool,
        "dev.parity_off" => Rule::Choice(&["none", "lights", "lod", "gi", "denoise", "hair", "sun", "all"]),
        "title.splash"
        | "title.menu"
        | "title.mod_menu"
        | "title.villain_wear"
        | "display.fullscreen"
        | "display.vsync"
        | "display.refresh_slots"
        | "display.xefg_async"
        | "display.frame_catch_up"
        | "display.frame_generation_guard"
        | "display.frame_warp"
        | "display.ray_regeneration"
        | "display.full_reflections"
        | "display.sharp_sun_shadows"
        | "display.smooth_reflection_shadows"
        | "display.sharp_reflection_shadows"
        // Exports from before display.regeneration_quality carry this key; they stay readable.
        | "display.full_regeneration"
        | "display.window_glass"
        | "display.vignette"
        | "display.heat_haze"
        | "display.colour_filter"
        | "display.water_filter"
        | "display.car_paint"
        | "display.depth_of_field"
        | "display.neural_automatic_mask"
        | "display.neural_skin_linked"
        | "display.neural_seed_fixed"
        | "display.neural_pre_history"
        | "display.neural_style_grade"
        | "display.neural_grade_acceleration"
        | "display.neural_history_f16"
        | "display.neural_rendering"
        | "display.hud"
        | "display.hdr"
        | "display.load_ray_tracing"
        | "display.ray_traced_reflections"
        | "display.ray_traced_lighting"
        | "display.ray_traced_shadows"
        | "display.radiance_cache"
        | "audio.mute"
        | "title.docked_power"
        | "title.fast_simulation"
        | "title.fast_lighting"
        | "run.warm_objects"
        | "run.rdna1_spread_slots"
        | "run.rdna1_adaptive_stock"
        | "run.adaptive_stock"
        | "run.rdna1_parallel_regions"
        | "run.rdna1_box_unroll"
        | "run.rdna1_box_keys"
        | "run.rdna1_reuse_batches"
        | "run.rdna1_stream_pushes"
        | "run.rdna1_compact_streams"
        | "profiling.ops"
        | "dev.arena"
        | "dev.shared_tables"
        | "dev.linear_readback"
        | "dev.frame_work_images"
        | "dev.marks"
        | "dev.compute_lanes"
        | "dev.unified_nvidia"
        | "dev.rt_cores"
        | "dev.recoded_shaders"
        | "dev.lighting_first"
        | "dev.shadow_batch"
        | "dev.pager_vram"
        | "dev.slot2_demand"
        | "dev.recording_async_compute"
        | "dev.small_light_occlusion"
        | "dev.hold_watchdog"
        | "dev.dump_shared" => Rule::Bool,
        "profiling.sample_hz"
        | "profiling.deep_every"
        | "profiling.deep_slow_ms"
        | "profiling.bare_every" => Rule::Unsigned,
        "dev.lod_scale" | "dev.fsr_sharpness" => Rule::OptionalNumber,
        "display.neural_intensity"
        | "display.neural_local_tone"
        | "display.neural_local_structure"
        | "display.neural_skin_structure"
        | "display.neural_history_strength" => Rule::Number,
        "dev.mip_bias" | "display.perf_hud_scale" | "display.perf_hud_background" | "display.fsr_sharpness" | "display.window_glass_strength" | "display.window_glass_distance" | "display.car_paint_strength" => Rule::Number,
        // Exports from before HDR10 passed through carry this key; they stay readable.
        "display.hdr_paper_white" => Rule::Number,
        "display.render_scale" | "display.hdr_peak" | "display.hdr_ui_white" | "display.perf_hud_alpha" | "dev.present_limit" | "dev.recording_threads" => {
            Rule::OptionalNumber
        }
        "display.fast_shaders" => Rule::ChoiceOrSwitch(&["auto"]),
        "display.dlss_preset" => Rule::Choice(&["e", "f", "j", "k", "l", "m"]),
        "display.ray_reconstruction" => Rule::Choice(&["off", "a", "b", "c", "d", "e", "f"]),
        crate::settings::FrameGeneration::KEY => Rule::ChoiceOrSwitch(crate::settings::FrameGeneration::NAMES),
        "display.fsr_motion" => Rule::Choice(&["off", "standard", "adaptive"]),
        "display.frame_generation_frames" => Rule::Unsigned,
        "display.dlss" => Rule::Choice(&["off", "m"]),
        "display.xefg" | "display.apex_nr" | "display.fsr_paced" | "display.fsr_graphics_present" | "run.rest" => Rule::Bool,
        "display.dlss_frame_generation" => Rule::Choice(&["off", "lite", "full"]),
        "display.dlss_frame_generation_frames" | "display.mfg_lean" | "display.mfg_decisive" => Rule::Unsigned,
        "dev.mod_menu" | "dev.asi" => Rule::Path,
        "dev.dlss_frame_generation_camera"
        | "dev.benchmark_allow_fg"
        | "dev.fg_capture_on_measured"
        | "dev.upscaler_capture_on_measured" => Rule::Bool,
        "dev.fg_capture_frames"
        | "dev.fg_capture_sample"
        | "dev.fg_capture_skip"
        | "dev.upscaler_capture_frames"
        | "dev.upscaler_capture_skip" => Rule::Unsigned,
        "display.frame_interval" => Rule::Interval,
        "display.output" => Rule::Output,
        "display.upscaler" => Rule::Choice(&["title", "fsr4", "fsr3", "dlss", "xess", "off"]),
        "display.frame_start" => Rule::Choice(&["off", "present_timed", "gpu_timed", "gpu_wait", "anti_lag", "reflex"]),
        "display.frame_latency" => Rule::Unsigned,
        // Exports from before display.frame_start carry this key; they stay readable.
        "dev.anti_lag" => Rule::Bool,
        "display.upscaler_quality" | "display.regeneration_quality" => Rule::Choice(&QUALITIES),
        "display.fsr4_model" => Rule::Choice(&["auto", "fp8", "int8", "int8_rdna2", "lite"]),
        crate::settings::RayTracing::KEY => Rule::Choice(crate::settings::RayTracing::NAMES),
        crate::settings::TextureDetail::KEY => Rule::Choice(crate::settings::TextureDetail::NAMES),
        // Exports from before graphics.lod_scale and graphics.grass_lod carry these keys; they stay readable.
        "display.detail_distance" | "display.grass_distance" => Rule::Choice(&["full", "three_quarters", "half", "quarter"]),
        crate::settings::SmallObjects::KEY => Rule::Choice(crate::settings::SmallObjects::NAMES),
        crate::settings::MenuFrameRate::KEY => Rule::Choice(crate::settings::MenuFrameRate::NAMES),
        crate::settings::FogSmoothing::KEY => Rule::Choice(crate::settings::FogSmoothing::NAMES),
        "display.tree_lod_distance" | "display.minimap_zoom" => Rule::Unsigned,
        "display.hud_scale" => Rule::Number,
        "display.hud_placement" => Rule::Choice(&["edges", "centered"]),
        "display.cutscenes" => Rule::Choice(&["full_width", "original", "fill"]),
        "display.gamma" | "display.fov_third_person_foot" | "display.fov_third_person_vehicle"
        | "display.fov_first_person_foot" | "display.fov_first_person_vehicle" => Rule::OptionalNumber,
        crate::settings::NeuralModel::KEY => Rule::Choice(crate::settings::NeuralModel::NAMES),
        crate::settings::NeuralLayers::KEY => Rule::Choice(crate::settings::NeuralLayers::NAMES),
        crate::settings::NeuralStyle::KEY => Rule::Choice(crate::settings::NeuralStyle::NAMES),
        crate::settings::AspectRatio::KEY => Rule::Choice(crate::settings::AspectRatio::NAMES),
        crate::settings::AntiAliasing::KEY => Rule::Choice(crate::settings::AntiAliasing::NAMES),
        // Exports from before display.upscaler name the upscaler by this key; they stay readable.
        "display.fsr4" => Rule::Choice(&[
            "off",
            "native",
            "ultra_quality",
            "quality",
            "balanced",
            "performance",
            "ultra_performance",
        ]),
        "display.perf_hud" => Rule::Choice(&["off", "mini", "fps", "frame", "full", "ultra"]),
        "display.perf_hud_corner" => Rule::Choice(&["top_left", "top_right", "bottom_left", "bottom_right"]),
        "driver.vulkan" => Rule::Vulkan,
        crate::settings::Precompile::KEY => Rule::Choice(crate::settings::Precompile::NAMES),
        "title.console" => Rule::Choice(&["series-x", "series-s"]),
        "title.affinity" => Rule::Choice(&["split", "all", "ccd", "title"]),
        "dev.portable" => Rule::Choice(&["off", "descriptors", "structures"]),
        "dev.targets_on_card" => Rule::Choice(&["auto", "off", "all"]),
        "audio.speakers" => Rule::Choice(&["auto", "stereo", "5.1", "7.1"]),
        "experiments.kept_mb" => Rule::KeptMb,
        _ if key.starts_with(pengvin_core::switch::PREFIX) => Rule::Bool,
        _ if key.starts_with("experiments.") => Rule::Experiment,
        "graphics.preset" => Rule::Graphic(|value| {
            <pengvin_game::graphics_settings::Preset as serde::Deserialize>::deserialize(value).is_ok()
        }),
        _ => Rule::Graphic(pengvin_game::graphics_settings::Graphics::member_check(key.strip_prefix("graphics.")?)?),
    })
}

pub(crate) fn collect(settings: &Resolved) -> Provenance {
    let settings = &settings.settings;
    let cards = driver::gpus();
    let driver = Driver::choose(settings, &cards);
    let output = output_extent(settings);
    let secrets = identity_secrets();
    let fact = |text| fact(text, &secrets);
    let nvrm = driver.uses_nvrm().then(driver::nvidia_version_text).flatten();
    let radv = (!settings.driver.overrides_icd())
        .then_some(driver.icd.as_deref())
        .flatten()
        .and_then(|icd| crate::setup::mesa::identity(settings, icd));
    Provenance {
        pengvin_revision: fact(Some(crate::revision::COMMIT.to_owned())),
        pengvin_dirty: dirty(),
        title_build_id: None,
        cpu: fact(cpu_name(
            &std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default(),
        )),
        gpu: fact(gpu_name(driver.selected_gpu(settings, &cards))),
        driver: driver_fact(&driver, settings, &cards, nvrm.as_deref(), &secrets),
        radv_current: radv.as_ref().map(|radv| radv.current),
        radv_pin: radv.map(|radv| radv.pin),
        kernel_release: fact(kernel_release()),
        cache: None,
        shader_object_cache: None,
        render_extent_px: render_extent(settings, output),
        output_extent_px: output,
        upscaler: Some(upscaler_name(&settings.display, settings.display.fidelityfx().preset())),
        frame_generation: Some(frame_generation(settings)),
    }
}

/// The shareable form of one host fact: printable, bounded, free of paths, its identity words removed.
fn fact(text: Option<String>, secrets: &[String]) -> Option<String> {
    let text = text.filter(|text| super::export::shareable_text(text, MAX_FACT))?;
    let redacted = without_identity(&text, secrets);
    let redacted = merge_withheld(&redacted.split_whitespace().collect::<Vec<_>>().join(" "));
    let redacted = redacted.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '-' | '_' | '.' | ',' | ';' | ':')
    });
    redacted
        .chars()
        .any(|c| c.is_ascii_alphanumeric())
        .then(|| redacted.replace(WITHHELD, "[withheld]"))
}

const WITHHELD: char = '\0';

fn merge_withheld(text: &str) -> String {
    let mut merged = String::with_capacity(text.len());
    let mut gap = String::new();
    let mut after_withheld = false;
    for c in text.chars() {
        if c == WITHHELD {
            if !after_withheld {
                merged.push(c);
            }
            gap.clear();
            after_withheld = true;
        } else if after_withheld && !c.is_ascii_alphanumeric() {
            gap.push(c);
        } else {
            merged.push_str(&gap);
            gap.clear();
            merged.push(c);
            after_withheld = false;
        }
    }
    merged + &gap
}

/// Marks each whole-word, case-insensitive occurrence of a secret as withheld; `zen` in `zen1` stays.
fn without_identity(text: &str, secrets: &[String]) -> String {
    let mut text = text.to_owned();
    let mut secrets: Vec<&str> = secrets.iter().map(String::as_str).collect();
    // Longest first, so `arch.local` goes whole rather than leaving `.local` after `arch`.
    secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
    for secret in secrets {
        if secret.is_empty() {
            continue;
        }
        loop {
            let lower = text.to_ascii_lowercase();
            let bytes = lower.as_bytes();
            let hit = lower.match_indices(secret).find(|&(start, _)| {
                (start == 0 || !bytes[start - 1].is_ascii_alphanumeric())
                    && bytes
                        .get(start + secret.len())
                        .is_none_or(|next| !next.is_ascii_alphanumeric())
            });
            match hit {
                Some((start, _)) => text.replace_range(start..start + secret.len(), &WITHHELD.to_string()),
                None => break,
            }
        }
    }
    text
}

pub(crate) fn identity_secrets() -> Vec<String> {
    let mut secrets: Vec<String> = ["USER", "LOGNAME", "HOSTNAME"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok())
        .collect();
    if let Ok(hostname) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
        secrets.push(hostname);
    }
    let secrets: Vec<String> = secrets.into_iter().map(|text| text.trim().to_ascii_lowercase()).collect();
    let labels: Vec<String> = secrets
        .iter()
        .filter(|name| name.contains('.'))
        .flat_map(|name| name.split('.').map(str::to_owned))
        .collect();
    secrets
        .into_iter()
        .chain(labels)
        .filter(|text| !text.is_empty())
        .collect()
}

/// The build's dirty state, baked in beside the revision. Reading the tree here would describe an
/// install's source folder now, not the binary that ran, and a copied install has no tree at all.
fn dirty() -> Option<bool> {
    crate::revision::DIRTY
}

pub(crate) fn adapter(name: &str) -> Option<String> {
    fact(Some(name.to_owned()), &identity_secrets())
}

pub(crate) fn processor(cpuinfo: &str) -> Option<String> {
    fact(cpu_name(cpuinfo), &identity_secrets())
}

fn cpu_name(cpuinfo: &str) -> Option<String> {
    cpuinfo.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == "model name").then(|| {
            let value = value.trim();
            // Intel names carry a clock tail ("... CPU @ 3.70GHz"); the shareable fact filter
            // refuses `@`, and the clock is not part of the model.
            value.split(" @ ").next().unwrap_or(value).trim().replace(" w/ ", " with ")
        })
    })
}

fn kernel_release() -> Option<String> {
    Some(
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .ok()?
            .trim()
            .to_owned(),
    )
}

fn gpu_name(gpu: Option<&Gpu>) -> Option<String> {
    gpu_label(gpu, pci_table().as_deref())
}

fn gpu_label(gpu: Option<&Gpu>, table: Option<&str>) -> Option<String> {
    let gpu = gpu?;
    // An unreadable device line cannot be named.
    gpu_device(gpu)?;
    Some(gpu_model(gpu, table).unwrap_or_else(|| vendor_name(gpu.vendor).to_owned()))
}

/// The vendor and model as the PCI table names them, or `None` when the table lacks the device.
fn gpu_model(gpu: &Gpu, table: Option<&str>) -> Option<String> {
    let device = gpu_device(gpu)?;
    let model = table.and_then(|table| {
        pci_device_name(
            table,
            u16::try_from(gpu.vendor).ok()?,
            u16::try_from(device).ok()?,
        )
    });
    model.map(|model| format!("{} {model}", vendor_name(gpu.vendor)))
}

fn gpu_device(gpu: &Gpu) -> Option<u32> {
    u32::from_str_radix(gpu.device.trim().trim_start_matches("0x"), 16).ok()
}

fn vendor_name(vendor: u32) -> &'static str {
    match vendor {
        AMD => "AMD",
        NVIDIA => "NVIDIA",
        INTEL => "Intel",
        _ => "PCI",
    }
}

fn pci_device_name(table: &str, vendor: u16, device: u16) -> Option<String> {
    let mut current = None;
    for line in table.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !line.starts_with('\t') {
            current = line
                .get(..4)
                .and_then(|id| u16::from_str_radix(id, 16).ok());
            continue;
        }
        if line.starts_with("\t\t") || current != Some(vendor) {
            continue;
        }
        if line
            .get(1..5)
            .and_then(|id| u16::from_str_radix(id, 16).ok())
            == Some(device)
        {
            return Some(model(line.get(5..)?.trim()));
        }
    }
    None
}

/// Hardware tables name several cards on one line, separated by slashes.
fn model(text: &str) -> String {
    text.chars()
        .map(|c| if c == '/' || c == '\\' { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// The physical device the child opened, as Vulkan named it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeviceReport {
    pub vendor: u32,
    pub device: u32,
    pub name: String,
}

fn reported_card<'a>(report: &DeviceReport, cards: &'a [Gpu]) -> Option<&'a Gpu> {
    cards
        .iter()
        .find(|gpu| gpu.vendor == report.vendor && gpu_device(gpu) == Some(report.device))
}

/// The device the title ran on, named like the pre-run scan names it, or as Vulkan named it when no card matches.
pub(crate) fn reported_gpu(report: &DeviceReport) -> Option<String> {
    let label = reported_name(report, &driver::gpus(), pci_table().as_deref());
    fact(Some(label), &identity_secrets())
}

/// The card the title opened, named as the pre-run scan names it, or as Vulkan named it when no
/// card matches or the PCI table does not know the model.
fn reported_name(report: &DeviceReport, cards: &[Gpu], table: Option<&str>) -> String {
    reported_card(report, cards)
        .and_then(|gpu| gpu_model(gpu, table))
        .unwrap_or_else(|| report.name.clone())
}

fn driver_fact(
    driver: &Driver,
    settings: &Settings,
    cards: &[Gpu],
    nvrm: Option<&str>,
    secrets: &[String],
) -> Option<String> {
    if driver.uses_nvrm()
        && let Some(nvrm) = nvrm
    {
        return fact(nvidia_driver_identity(nvrm, cards), secrets);
    }
    let identity = driver.icd_identity().ok()?;
    if identity.contains(['/', '\\']) {
        return None;
    }
    let identity = if identity.starts_with("library ") {
        format!("{} {identity}", driver.label(settings))
    } else {
        identity
    };
    fact(Some(identity), secrets)
}

/// Projects NVIDIA's `/proc/driver/nvidia/version` banner onto a short, allowlisted driver
/// identity (family, numeric version, and validated PCI device/revision pairs) so build tags
/// and length never drop benchmark provenance.
fn nvidia_driver_identity(nvrm: &str, cards: &[Gpu]) -> Option<String> {
    let version = parse_nvidia_version(nvrm)?;
    let mut identity = format!("{} {version}", pengvin_core::config::name(&Family::Nvidia));
    let mut has_device = false;
    for gpu in cards.iter().filter(|gpu| gpu.vendor == NVIDIA) {
        let Some(device) = nvidia_device_pair(gpu) else {
            continue;
        };
        let sep = if has_device { ',' } else { ' ' };
        if identity.len() + 1 + device.len() > MAX_FACT {
            break;
        }
        identity.push(sep);
        identity.push_str(&device);
        has_device = true;
    }
    Some(identity)
}

fn parse_nvidia_version(nvrm: &str) -> Option<&str> {
    let line = nvrm
        .lines()
        .find_map(|line| line.strip_prefix("NVRM version:"))?
        .trim();
    let (prefix, suffix) = line.split_once("Kernel Module")?;
    if !prefix.starts_with("NVIDIA UNIX ")
        || !prefix.ends_with(char::is_whitespace)
        || !suffix.starts_with(char::is_whitespace)
        || !prefix.split_whitespace().all(is_nvrm_word)
    {
        return None;
    }
    let mut words = suffix.split_whitespace();
    let version = match words.next()? {
        "for" => {
            let arch = words.next()?;
            if !is_nvrm_word(arch) {
                return None;
            }
            words.next()?
        }
        token => token,
    };
    is_nvidia_version(version).then_some(version)
}

fn is_nvrm_word(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= 16
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_nvidia_version(token: &str) -> bool {
    let mut parts = 0usize;
    for part in token.split('.') {
        if part.is_empty() || part.len() > 5 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        parts += 1;
    }
    (2..=4).contains(&parts)
}

fn nvidia_device_pair(gpu: &Gpu) -> Option<String> {
    let device = parse_hex_u16(&gpu.device)?;
    if gpu.revision.trim().is_empty() {
        return Some(format!("0x{device:04x}"));
    }
    let revision = parse_hex_u8(&gpu.revision)?;
    Some(format!("0x{device:04x}:0x{revision:02x}"))
}

fn parse_hex_u16(text: &str) -> Option<u16> {
    u16::from_str_radix(hex_digits(text)?, 16).ok()
}

fn parse_hex_u8(text: &str) -> Option<u8> {
    u8::from_str_radix(hex_digits(text)?, 16).ok()
}

fn hex_digits(text: &str) -> Option<&str> {
    let text = text.trim();
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_hexdigit())).then_some(digits)
}

fn output_extent(settings: &Settings) -> Option<[u32; 2]> {
    let (width, height) = match settings.display.output {
        Some(Output::Size(width, height)) => (width, height),
        Some(Output::Monitor) | None => pengvin_game::resolution::automatic_output().unwrap_or_else(pengvin_game::resolution::default_output),
    };
    Some([width, height])
}

fn render_extent(settings: &Settings, output: Option<[u32; 2]>) -> Option<[u32; 2]> {
    let [width, height] = output?;
    let scaling = settings.display.scaling(settings.title.menu);
    Some(scaling.extent((width, height)).into())
}

/// `fsr4:<quality>` or `fsr3:<quality>` when FidelityFX runs, `off` with no upscaler, `title` for the title's own.
pub(crate) fn upscaler_name(display: &crate::settings::Display, fidelityfx: Option<Fsr4Preset>) -> String {
    match (fidelityfx, display.upscaler) {
        (Some(preset), Upscaler::Dlss) => format!("{}:{}", display.ray_reconstruction.active().unwrap_or_else(|| display.dlss_preset.active()).tag(), preset.name()),
        (Some(preset), Upscaler::Xess) => format!("xess:{}", preset.name()),
        (Some(preset), Upscaler::Fsr3) => format!("fsr3:{}", preset.name()),
        (Some(preset), _) => format!("fsr4:{}", preset.name()),
        (None, Upscaler::Off) => "off".to_owned(),
        (None, _) => "title".to_owned(),
    }
}

pub(crate) fn frame_generation(settings: &Settings) -> bool {
    if settings.display.fidelityfx().preset().is_none() {
        return false;
    }
    match settings.display.frame_generation {
        FrameGeneration::Off => false,
        FrameGeneration::ApexNr => crate::setup::Step::ApexNr.installed(settings),
        FrameGeneration::Xefg => crate::setup::Step::Xefg.installed(settings),
        FrameGeneration::Lite | FrameGeneration::Full => pengvin_gpu::vk::dlssg::library_in(&settings.paths.dlssg()).is_some(),
        FrameGeneration::Fsr => settings.paths.fsr4().join(pengvin_hle::modules::fidelityfx::FRAMEGEN_DLL).is_file(),
    }
}

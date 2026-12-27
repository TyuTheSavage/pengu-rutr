use super::{Interval, Write, shared};
use crate::pengvin_menu::{engine, gpu_caps, ultrawide};
use crate::settings::{FrameGeneration, Settings};
use pengvin_core::hud::Level;
use pengvin_game::resolution::Upscaler;
use pengvin_probe::Mutex;

#[derive(Clone, Copy, Default)]
enum Edit<T> {
    #[default]
    Keep,
    Set(T),
    Reset,
}

static DRAFT: Mutex<Option<Draft>> = Mutex::new(None);

fn read<T: Copy>(field: impl FnOnce(&Draft) -> Edit<T>) -> Edit<T> {
    DRAFT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(Edit::Keep, field)
}

fn edit(sid: u32, change: impl FnOnce(&mut Draft)) {
    {
        let mut draft = DRAFT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(draft) = draft.as_mut() else { return };
        change(draft);
    }
    // The preview reads all three rows, so release the draft lock first.
    if matches!(sid, ids::SID_LIGHT_BAR_COLOR | ids::SID_LIGHT_BAR_LEVEL | ids::SID_LIGHT_BAR_BRIGHTNESS) {
        preview_light_bar();
    }
}

pub fn active() -> bool {
    DRAFT.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

pub fn begin() {
    DRAFT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default();
}

fn inherited() -> Of<'static> {
    Of(super::inherited_settings())
}

pub struct Of<'a>(pub &'a Settings);

pub struct Control<T> {
    pub id: u32,
    pub read: fn() -> T,
    pub write: fn(T),
    pub keys: &'static [&'static str],
}

impl<T> Control<T> {
    pub const fn showing(mut self, read: fn() -> T) -> Self {
        self.read = read;
        self
    }
}

macro_rules! rows {
    (
        [$($own:ident = $own_number:literal;)+]
        $($id:ident = $number:literal: $field:ident, $set:ident, $ty:ident, [$($key:ident),+] $settings:ident => $of:expr;)+
    ) => {
        pub mod ids {
            $(pub const $own: u32 = $own_number;)+
            $(pub const $id: u32 = $number;)+
        }

        impl Of<'_> {
            $(
                pub fn $field(&self) -> $ty {
                    let $settings = self.0;
                    $of
                }
            )+
        }

        #[derive(Default)]
        struct Draft {
            ray_traced: [Edit<bool>; 3],
            // The console can edit either of the two keys behind the single DLSS stepper.
            sr: Option<super::Preset>,
            rr: Option<super::Reconstruction>,
            $($field: Edit<$ty>,)+
        }

        $(
            pub fn $field() -> $ty {
                match read(|draft| draft.$field) {
                    Edit::Keep => super::$field(),
                    Edit::Set(value) => value,
                    Edit::Reset => inherited().$field(),
                }
            }

            pub fn $set(value: $ty) {
                edit(ids::$id, |draft| draft.$field = Edit::Set(value));
            }
        )+

        pub mod controls {
            use super::*;

            $(pub const $id: Control<$ty> = Control { id: ids::$id, read: $field, write: $set, keys: &[$(shared::$key),+] };)+
        }

        pub fn reset_single(sid: u32) {
            edit(sid, |draft| draft.reset(sid));
            // A graphics row applies from the next launch: its reset goes to config.toml now, not through the draft.
            crate::pengvin_menu::graphics::sync_slider(sid, true);
            crate::pengvin_menu::graphics::reset(sid);
        }

        impl Draft {
            #[deny(unreachable_patterns)]
            fn reset(&mut self, sid: u32) {
                match sid {
                    ids::SID_ASPECT_RATIO => super::reset_aspect_ratio(),
                    ids::SID_OUT_RES => super::reset_output_res(),
                    ids::SID_RT_REFLECTIONS..=ids::SID_RT_SHADOWS => self.ray_traced[(sid - ids::SID_RT_REFLECTIONS) as usize] = Edit::Reset,
                    $(ids::$id => self.$field = Edit::Reset,)+
                    _ => (),
                }
                if sid == ids::SID_FG_BACKEND {
                    self.frame_gen_mode = Edit::Reset;
                }
            }

            fn apply(self) {
                if self.sr.is_some() || self.rr.is_some() {
                    super::set_dlss_parts(self.sr, self.rr);
                }
                for (i, part) in self.ray_traced.into_iter().enumerate() {
                    match part {
                        Edit::Keep => continue,
                        Edit::Set(value) => super::set_ray_traced(i, value, Write::Pick),
                        Edit::Reset => super::set_ray_traced(i, inherited_ray_traced(i), Write::Inherit),
                    }
                }
                $(match self.$field {
                    Edit::Keep => (),
                    // Explicit opacity can equal the current level's default but must survive a level change.
                    Edit::Set(value) if value == super::$field()
                        && (ids::$id != ids::SID_PERF_ALPHA || pengvin_gpu::hud::look().alpha.is_some()) => (),
                    Edit::Set(value) => {
                        super::$set(value, Write::Pick);
                    }
                    Edit::Reset => {
                        super::$set(inherited().$field(), Write::Inherit);
                    }
                })+
            }
        }
    };
}

rows! {
    [
        SID_OUT_RES = 2;
        SID_ASPECT_RATIO = 8;
        SID_RT_REFLECTIONS = 52;
        SID_RT_SHADOWS = 54;
    ]
    SID_WIN_MODE = 1: window_mode, set_window_mode, i32, [FULLSCREEN] s => i32::from(!s.display.fullscreen);
    SID_FPS_CAP = 3: frame_rate_interval, set_frame_rate_interval, Interval, [FRAME_INTERVAL] s => s.display.frame_interval;
    SID_MENU_RATE = 22: menu_frame_rate, set_menu_frame_rate, i32, [MENU_FRAME_RATE] s => s.display.menu_frame_rate as i32;
    SID_VSYNC = 4: vsync_enabled, set_vsync_enabled, bool, [VSYNC] s => s.display.vsync;
    SID_GAMMA = 5: gamma, set_gamma, f32, [GAMMA] s => s.display.gamma.map_or_else(engine::boot_gamma, |gamma| gamma.title() as f32);
    SID_FOV_THIRD_FOOT = 68: fov_third_foot, set_fov_third_foot, i32, [FOV_THIRD_FOOT] s => fov(s.display.fov_third_person_foot);
    SID_FOV_THIRD_VEHICLE = 69: fov_third_vehicle, set_fov_third_vehicle, i32, [FOV_THIRD_VEHICLE] s => fov(s.display.fov_third_person_vehicle);
    SID_FOV_FIRST_FOOT = 70: fov_first_foot, set_fov_first_foot, i32, [FOV_FIRST_FOOT] s => fov(s.display.fov_first_person_foot);
    SID_FOV_FIRST_VEHICLE = 71: fov_first_vehicle, set_fov_first_vehicle, i32, [FOV_FIRST_VEHICLE] s => fov(s.display.fov_first_person_vehicle);
    SID_HUD = 7: hud_scale, set_hud_scale, f32, [HUD_SCALE] s => s.display.hud_scale.get();
    SID_MINIMAP_ZOOM = 9: minimap_zoom, set_minimap_zoom, i32, [MINIMAP_ZOOM] s => s.display.minimap_zoom.get();
    SID_PERF_HUD = 59: perf_hud, set_perf_hud, i32, [PERF_HUD] s => s.display.perf_hud as i32;
    SID_PERF_CORNER = 60: perf_hud_corner, set_perf_hud_corner, i32, [PERF_HUD_CORNER] s => s.display.perf_hud_corner as i32;
    SID_PERF_SCALE = 61: perf_hud_scale, set_perf_hud_scale, f32, [PERF_HUD_SCALE] s => s.display.perf_hud_scale;
    SID_PERF_ALPHA = 62: perf_hud_alpha, set_perf_hud_alpha, f32, [PERF_HUD_ALPHA] s => alpha(s.display.perf_hud_alpha);
    SID_PERF_BACKGROUND = 63: perf_hud_background, set_perf_hud_background, f32, [PERF_HUD_BACKGROUND] s => s.display.perf_hud_background;
    SID_UPS_ACTIVE = 10: upscaler_backend, set_upscaler_backend, i32, [UPSCALER] s => super::on_this_gpu(s.display.upscaler as i32);
    SID_UPS_QUAL = 11: upscaler_quality, set_upscaler_quality, i32, [UPSCALER_QUALITY] s => shared::quality_index(s.display.upscaler_quality);
    SID_NEURAL_RENDERING = 86: neural_rendering, set_neural_rendering, bool, [NEURAL_RENDERING] s => s.display.neural_rendering;
    SID_NEURAL_MODEL = 87: neural_model, set_neural_model, i32, [NEURAL_MODEL] s => s.display.neural_model as i32;
    SID_NEURAL_LAYERS = 55: neural_layers, set_neural_layers, i32, [NEURAL_LAYERS] s => s.display.neural_layers as i32;
    SID_NEURAL_STYLE = 88: neural_style, set_neural_style, i32, [NEURAL_STYLE] s => s.display.neural_style as i32;
    SID_NEURAL_INTENSITY = 89: neural_intensity, set_neural_intensity, f32, [NEURAL_INTENSITY] s => s.display.neural_intensity.get();
    SID_NEURAL_LOCAL_TONE = 91: neural_local_tone, set_neural_local_tone, f32, [NEURAL_LOCAL_TONE] s => s.display.neural_local_tone.get();
    SID_NEURAL_LOCAL_STRUCTURE = 92: neural_local_structure, set_neural_local_structure, f32, [NEURAL_LOCAL_STRUCTURE] s => s.display.neural_local_structure.get();
    SID_NEURAL_AUTOMATIC_MASK = 93: neural_automatic_mask, set_neural_automatic_mask, bool, [NEURAL_AUTOMATIC_MASK] s => s.display.neural_automatic_mask;
    SID_NEURAL_SKIN_LINKED = 94: neural_skin_linked, set_neural_skin_linked, bool, [NEURAL_SKIN_LINKED] s => s.display.neural_skin_linked;
    SID_NEURAL_SKIN_STRUCTURE = 95: neural_skin_structure, set_neural_skin_structure, f32, [NEURAL_SKIN_STRUCTURE] s => s.display.neural_skin_structure.get();
    SID_NEURAL_SEED_FIXED = 96: neural_seed_fixed, set_neural_seed_fixed, bool, [NEURAL_SEED_FIXED] s => s.display.neural_seed_fixed;
    SID_NEURAL_PRE_HISTORY = 97: neural_pre_history, set_neural_pre_history, bool, [NEURAL_PRE_HISTORY] s => s.display.neural_pre_history;
    SID_NEURAL_HISTORY_STRENGTH = 98: neural_history_strength, set_neural_history_strength, f32, [NEURAL_HISTORY_STRENGTH] s => s.display.neural_history_strength.get();
    SID_NEURAL_STYLE_GRADE = 83: neural_style_grade, set_neural_style_grade, bool, [NEURAL_STYLE_GRADE] s => s.display.neural_style_grade;
    SID_NEURAL_GRADE_ACCELERATION = 84: neural_grade_acceleration, set_neural_grade_acceleration, bool, [NEURAL_GRADE_ACCELERATION] s => s.display.neural_grade_acceleration;
    SID_NEURAL_HISTORY_F16 = 85: neural_history_f16, set_neural_history_f16, bool, [NEURAL_HISTORY_F16] s => s.display.neural_history_f16;
    SID_FSR4_MODEL = 65: fsr4_model, set_fsr4_model, i32, [FSR4_MODEL] s => s.display.fsr4_model.row();
    SID_DLSS_PRESET = 12: dlss_preset, set_dlss_preset, i32, [DLSS_PRESET, RECONSTRUCTION] s => super::model_index(s.display.dlss_preset, s.display.ray_reconstruction);
    SID_SHARPNESS = 13: fsr_sharpness, set_fsr_sharpness, f32, [FSR_SHARPNESS] s => s.display.fsr_sharpness.get();
    SID_FG_BACKEND = 20: frame_gen_backend, set_frame_gen_backend, i32, [FRAME_GENERATION] s => supported_generation(s.display.frame_generation as i32);
    SID_FG_MODE = 19: frame_gen_mode, set_frame_gen_mode, i32, [MULTIPLIER] s => s.display.frame_generation_frames.get() as i32 - 2;
    SID_REFRESH_SLOTS = 73: refresh_slots, set_refresh_slots, bool, [REFRESH_SLOTS] s => s.display.refresh_slots;
    SID_XEFG_ASYNC = 99: xefg_async, set_xefg_async, bool, [XEFG_ASYNC] s => s.display.xefg_async;
    SID_FRAME_CATCH_UP = 21: frame_catch_up, set_frame_catch_up, bool, [FRAME_CATCH_UP] s => s.display.frame_catch_up;
    SID_FRAME_START = 23: frame_start, set_frame_start, i32, [FRAME_START] s => super::available_frame_start(super::shared::frame_start_row(s.display.frame_start));
    SID_TAA = 30: taa_mode, set_taa_mode, i32, [ANTI_ALIASING] s => s.display.anti_aliasing.map_or_else(engine::boot_taa, |aa| aa as i32);
    SID_MBLUR = 31: motion_blur, set_motion_blur, bool, [MOTION_BLUR] s => super::picture_of(s).blur;
    SID_MBLUR_SCALE = 32: motion_blur_scale, set_motion_blur_scale, f32, [MOTION_BLUR_SCALE] s => super::picture_of(s).blur_scale;
    SID_LOD = 50: lod_scale, set_lod_scale, f32, [LOD_SCALE] s => super::picture_of(s).lod;
    SID_GRASS = 56: grass_lod, set_grass_lod, f32, [GRASS_LOD] s => super::picture_of(s).grass;
    SID_SMALL_OBJECTS = 57: small_objects, set_small_objects, i32, [SMALL_OBJECTS] s => s.display.small_objects as i32;
    SID_TEX_DETAIL = 33: texture_detail, set_texture_detail, i32, [TEXTURE_DETAIL] s => i32::from(s.display.texture_detail.drop());
    SID_RAY_TRACING = 64: ray_tracing, set_ray_tracing, i32, [RAY_TRACING] s => s.display.ray_tracing as i32;
    SID_HDR_MODE = 34: hdr_mode, set_hdr_mode, i32, [HDR] s => shared::hdr_mode_of(s.display.hdr);
    SID_PHONE_WALK = 47: phone_walk, set_phone_walk, bool, [PHONE_WALK] s => s.input.phone_walk;
    SID_ADAPTIVE_TRIGGERS = 58: adaptive_triggers, set_adaptive_triggers, bool, [ADAPTIVE_TRIGGERS] s => s.input.adaptive_triggers;
    SID_TRIGGER_STRENGTH = 74: trigger_strength, set_trigger_strength, f32, [TRIGGER_STRENGTH] s => s.input.trigger_strength.get();
    SID_RUMBLE_STRENGTH = 75: rumble_strength, set_rumble_strength, f32, [RUMBLE_STRENGTH] s => s.input.rumble_strength.get();
    SID_STEAM_HAPTICS = 6: steam_haptics, set_steam_haptics, bool, [STEAM_HAPTICS] s => s.input.steam_haptics;
    SID_HAPTICS_STRENGTH = 76: haptics_strength, set_haptics_strength, f32, [HAPTICS_STRENGTH] s => s.input.haptics_strength.get();
    SID_MOUSE_SENSITIVITY = 78: mouse_sensitivity, set_mouse_sensitivity, f32, [MOUSE_SENSITIVITY] s => s.input.mouse_sensitivity.get();
    SID_AIM_SENSITIVITY = 79: aim_sensitivity, set_aim_sensitivity, f32, [AIM_SENSITIVITY] s => s.input.mouse_aim_sensitivity.get();
    SID_LIGHT_BAR_COLOR = 80: light_bar_color, set_light_bar_color, i32, [LIGHT_BAR_COLOR] s => s.input.light_bar_color as i32;
    SID_LIGHT_BAR_LEVEL = 81: light_bar_level, set_light_bar_level, i32, [LIGHT_BAR_LEVEL] s => s.input.light_bar_level as i32;
    SID_LIGHT_BAR_BRIGHTNESS = 67: light_bar_brightness, set_light_bar_brightness, f32, [LIGHT_BAR_BRIGHTNESS] s => s.input.light_bar_brightness.get();
    SID_CONTROLLER_SPEAKER = 66: controller_speaker, set_controller_speaker, bool, [CONTROLLER_SPEAKER] s => s.audio.controller_speaker;
    SID_VERBOSE = 46: verbose_logging, set_verbose_logging, bool, [MENU_VERBOSE] s => s.dev.menu_verbose;
    SID_VIGNETTE = 48: vignette, set_vignette, bool, [VIGNETTE] s => s.display.vignette;
    SID_COLOUR_FILTER = 82: colour_filter, set_colour_filter, bool, [COLOUR_FILTER] s => s.display.colour_filter;
    SID_WATER_FILTER = 45: water_filter, set_water_filter, bool, [WATER_FILTER] s => s.display.water_filter;
    SID_WINDOW_GLASS = 27: window_glass, set_window_glass, bool, [WINDOW_GLASS] s => s.display.window_glass;
    SID_WINDOW_GLASS_STRENGTH = 28: window_glass_strength, set_window_glass_strength, f32, [WINDOW_GLASS_STRENGTH] s => s.display.window_glass_strength.get();
    SID_WINDOW_GLASS_DISTANCE = 43: window_glass_distance, set_window_glass_distance, f32, [WINDOW_GLASS_DISTANCE] s => s.display.window_glass_distance.get();
    SID_FOG_SMOOTHING = 44: fog_smoothing, set_fog_smoothing, i32, [FOG_SMOOTHING] s => s.display.fog_smoothing as i32;
    SID_RAY_REGENERATION = 24: ray_regeneration, set_ray_regeneration, bool, [RAY_REGENERATION] s => s.display.ray_regeneration;
    SID_REGENERATION_QUALITY = 25: regeneration_quality, set_regeneration_quality, i32, [REGENERATION_QUALITY] s => shared::quality_index(s.display.regeneration_quality);
    SID_FULL_REFLECTIONS = 26: full_reflections, set_full_reflections, bool, [FULL_REFLECTIONS] s => s.display.full_reflections;
    SID_CAR_PAINT = 29: car_paint, set_car_paint, bool, [CAR_PAINT] s => s.display.car_paint;
    SID_CAR_PAINT_STRENGTH = 35: car_paint_strength, set_car_paint_strength, f32, [CAR_PAINT_STRENGTH] s => s.display.car_paint_strength.get();
    SID_DOF = 49: depth_of_field, set_depth_of_field, bool, [DEPTH_OF_FIELD] s => s.display.depth_of_field;
    SID_HEAT_HAZE = 51: heat_haze, set_heat_haze, bool, [HEAT_HAZE] s => s.display.heat_haze;
    SID_TREE_LOD = 72: tree_lod_distance, set_tree_lod_distance, f32, [TREE_LOD] s => s.display.tree_lod_distance.get() as f32;
    SID_SHOW_ADVANCED = 77: advanced_graphics, set_advanced_graphics, bool, [ADVANCED_GRAPHICS] s => s.display.advanced_graphics;
}

fn fov(degrees: Option<crate::settings::Fov>) -> i32 {
    degrees.map_or(0, crate::settings::Fov::get) as i32
}

fn inherited_ray_traced(part: usize) -> bool {
    super::ray_traced_of(&super::inherited_settings().display)[part]
}

pub(super) fn set_dlss_sr(value: super::Preset) {
    edit(ids::SID_DLSS_PRESET, |d| d.sr = Some(value));
}

pub(super) fn set_dlss_rr(value: super::Reconstruction) {
    edit(ids::SID_DLSS_PRESET, |d| d.rr = Some(value));
}

pub fn ray_traced(part: usize) -> bool {
    match read(|d| d.ray_traced[part]) {
        Edit::Keep => super::ray_traced(part),
        Edit::Set(value) => value,
        Edit::Reset => inherited_ray_traced(part),
    }
}

pub fn traces_shadows() -> bool {
    crate::settings::traces_shadows(crate::settings::RayTracing::at(ray_tracing()), [0, 1, 2].map(ray_traced))
}

pub fn set_ray_traced(part: usize, value: bool) {
    edit(ids::SID_RT_REFLECTIONS + part as u32, |d| d.ray_traced[part] = Edit::Set(value));
}

fn supported_generation(backend: i32) -> i32 {
    if gpu_caps::supported_fg_backends().contains(&backend) {
        backend
    } else {
        0
    }
}

pub fn generation() -> i32 {
    if super::supports_generation(upscaler_backend()) {
        frame_gen_backend()
    } else {
        0
    }
}

/// The highest multiplier index (frames shown a title frame, less 2) backend `fg` takes; 0: none but 2x.
pub fn multiplier_top(fg: i32) -> i32 {
    match FrameGeneration::at(fg) {
        FrameGeneration::Lite | FrameGeneration::Full | FrameGeneration::Xefg | FrameGeneration::ApexNr => 4,
        // AMD's with the FSR multi-frame generation shim: up to its frames a dispatch, plus the real one.
        FrameGeneration::Fsr => pengvin_gpu::vk::framegen::mfg::max().map_or(0, |max| max as i32 - 1),
        FrameGeneration::Off => 0,
    }
}

pub fn multiplier() -> i32 {
    let top = multiplier_top(generation());
    if top == 0 {
        return 0;
    }
    let value = match read(|d| d.frame_gen_mode) {
        Edit::Keep => super::selected_multiplier(),
        _ => frame_gen_mode(),
    };
    value.clamp(0, top)
}

pub fn quality_last() -> i32 {
    super::quality_limit(upscaler_backend())
}

pub fn quality() -> i32 {
    upscaler_quality().min(quality_last())
}

impl Control<Interval> {
    pub fn position(&self) -> f32 {
        shared::slider_position((self.read)())
    }

    pub fn pick(&self, position: f32) {
        let picked = shared::slider_interval(position);
        let current = self.position();
        if position != current && shared::slider_position(picked) != current {
            (self.write)(picked);
        }
    }
}

fn level() -> Level {
    Level::at(perf_hud())
}

fn alpha(value: Option<f32>) -> f32 {
    pengvin_gpu::hud::drawn_alpha(value, level())
}

pub fn opacity() -> f32 {
    if matches!(read(|d| d.perf_hud_alpha), Edit::Keep) {
        alpha(pengvin_gpu::hud::look().alpha)
    } else {
        perf_hud_alpha()
    }
}

pub fn perf_hud_shown() -> bool {
    level() != Level::Off
}

pub fn perf_hud_has_background() -> bool {
    !matches!(level(), Level::Off | Level::Mini)
}

pub fn picked_lod_scale() -> bool {
    super::picked_lod_scale() || lod_scale() != super::lod_scale()
}

pub fn upscaling_changed() -> bool {
    super::different_upscaler(upscaler_backend(), quality(), fsr4_model(), dlss_preset())
}

pub fn graphics_changed() -> bool {
    super::graphics_changed(texture_detail(), ray_tracing(), [0, 1, 2].map(ray_traced), small_objects())
}

pub fn display_changed() -> bool {
    graphics_changed()
        || upscaling_changed()
        || super::different_pacing(
            window_mode(),
            frame_rate_interval(),
            vsync_enabled(),
            frame_start(),
        )
}

fn preview_light_bar() {
    use pengvin_game::pad_effects::{self, LightBarBrightness, LightBarColor, LightBarLevel, LightBarPreview};

    let brightness = match read(|d| d.light_bar_brightness) {
        Edit::Set(value) => LightBarBrightness::new(super::on(value, LightBarBrightness::STEPS)),
        _ => LightBarBrightness::new(light_bar_brightness()),
    };
    if let (Some(&color), Some(&level), Ok(brightness)) = (
        LightBarColor::ALL.get(light_bar_color() as usize),
        LightBarLevel::ALL.get(light_bar_level() as usize),
        brightness,
    ) {
        pad_effects::preview_light_bar(Some(LightBarPreview { color, level, brightness }));
    }
}

/// The model that runs for the picked one with what is installed.
pub fn neural_model_running() -> i32 {
    let picked = crate::settings::NeuralModel::at(neural_model());
    pengvin_gpu::vk::dlssnr::models().map_or(picked, |models| picked.running(models)) as i32
}

pub fn neural_layers_running() -> i32 {
    let model = crate::settings::NeuralModel::at(neural_model_running());
    let picked = crate::settings::NeuralLayers::at(neural_layers());
    pengvin_gpu::vk::dlssnr::models().map_or(picked, |models| picked.running(models, model)) as i32
}

pub fn neural_optimized() -> bool {
    crate::settings::NeuralModel::at(neural_model_running()).optimized()
}

/// Only rows already deferred by the menu. A saved pick from an earlier visit is not a new edit,
/// and putting it back to the running value does not require a restart.
pub fn needs_restart() -> bool {
    let boot = crate::settings::get();
    let model = neural_model();
    if model != super::neural_model() && model != boot.display.neural_model as i32
        && neural_rendering() && !super::pinned(shared::NEURAL_MODEL)
    {
        return true;
    }
    let layers = neural_layers();
    if layers != super::neural_layers() && layers != boot.display.neural_layers as i32
        && neural_rendering() && neural_optimized() && !super::pinned(shared::NEURAL_LAYERS)
    {
        return true;
    }
    let regeneration = ray_regeneration();
    if regeneration != super::ray_regeneration() && regeneration != boot.display.ray_regeneration
        && !pengvin_gpu::external::rr::attached() && !super::pinned(shared::RAY_REGENERATION)
    {
        return true;
    }
    let picked = hdr_mode();
    let saved = super::hdr_mode();
    if picked != saved && !super::pinned(shared::HDR) {
        let hdr = |mode| shared::hdr_of(mode).unwrap_or_else(|| super::inherited_settings().display.hdr);
        if hdr(picked) != boot.display.hdr && hdr(picked) != hdr(saved) {
            return true;
        }
    }
    let backend = upscaler_backend();
    let quality = quality();
    if let Some((running, level)) = ultrawide::running_upscaler()
        && ((backend != super::upscaler_backend() && backend != running && !super::pinned(shared::UPSCALER))
            || (quality != super::upscaler_quality() && quality != level && !super::pinned(shared::UPSCALER_QUALITY)
                && backend != Upscaler::Off as i32
                && !(backend == Upscaler::Title as i32 && boot.display.render_scale.is_some())))
        && !ultrawide::picked_upscaler_swaps_live(backend, quality)
    {
        return true;
    }
    let shadows = traces_shadows();
    if super::shadows_at_launch().is_some_and(|running| running != shadows)
        && shadows != crate::settings::traces_shadows(super::ray_tracing_mode(), [0, 1, 2].map(super::ray_traced))
        && !super::pinned(shared::RAY_TRACED[2])
    {
        return true;
    }
    let dof = depth_of_field();
    let rate = frame_rate_interval();
    let hud = hud_scale();
    (dof != super::depth_of_field() && !super::pinned(shared::DEPTH_OF_FIELD)
        && dof != crate::title::depth_of_field_active())
        || (rate != super::frame_rate_interval() && !super::pinned(shared::FRAME_INTERVAL)
            && shared::rate_waits_for_restart(rate, boot.display.frame_interval))
        || (hud != super::hud_scale() && !super::pinned(shared::HUD_SCALE)
            && crate::pengvin_menu::boot_state().is_some_and(|st| st.use_vi_ultrawide && hud != st.hud_scale))
}

pub fn finish() {
    let Some(draft) = DRAFT.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let upscaler = (super::upscaler_backend(), super::upscaler_quality(), super::dlss_selection());
    let generation = (super::frame_gen_backend(), super::frame_gen_mode());
    let pacing = (super::frame_rate_interval(), super::vsync_enabled());
    let rays = (super::ray_tracing(), [0, 1, 2].map(super::ray_traced));
    draft.apply();
    pengvin_game::pad_effects::preview_light_bar(None);
    if rays != (super::ray_tracing(), [0, 1, 2].map(super::ray_traced)) {
        super::apply_ray_tracing();
    }
    if upscaler != (super::upscaler_backend(), super::upscaler_quality(), super::dlss_selection()) {
        ultrawide::ask_upscaler();
    }
    if generation != (super::frame_gen_backend(), super::frame_gen_mode()) {
        super::apply_generation();
    }
    if pacing != (super::frame_rate_interval(), super::vsync_enabled()) {
        engine::sync_gpu_pacing();
    }
}

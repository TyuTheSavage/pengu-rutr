use super::draft::ids::*;
use super::{Cam, Fsr4Model, SENSITIVITY_KEYS, draft, shared};
use crate::pengvin_menu::gpu_caps;
use crate::settings::{
    AntiAliasing, AspectRatio, Display, FogSmoothing, FrameGeneration, HudScale, MenuFrameRate, RayTracing, Settings, SmallObjects, TextureDetail,
};
use pengvin_core::config::shown;
use pengvin_core::hud::{Corner, Level};
use pengvin_game::haptics::HapticsStrength;
use pengvin_game::pad_effects::{self, LightBarBrightness, TriggerStrength};
use pengvin_game::resolution::Upscaler;
use pengvin_hle::settings::{FsrSharpness, RumbleStrength};
use toml::Value;

type Setter = Box<dyn FnOnce()>;

struct Row {
    sid: u32,
    key: &'static str,
    get: fn() -> Option<Value>,
    prepare: fn(&Settings) -> Result<Setter, String>,
}

// Read the applied value, never the open menu's draft. Convert the candidate now so a failed
// batch cannot leave a partial draft, a display edit, or a controller preview behind.
macro_rules! bindings {
    ($s:ident; $($sid:expr, $key:expr, $live:expr => $set:expr, $value:expr;)+) => {
        const ROWS: &[Row] = &[$(Row {
            sid: $sid,
            key: $key,
            get: || shown(&($live)),
            prepare: |$s| {
                let value = $value;
                Ok(Box::new(move || ($set)(value)))
            },
        },)+];
    };
}

bindings! { s;
    SID_WIN_MODE, shared::FULLSCREEN, super::window_mode() == 0 =>
        draft::set_window_mode, i32::from(!s.display.fullscreen);
    SID_ASPECT_RATIO, shared::ASPECT_RATIO, AspectRatio::ALL[super::aspect_ratio() as usize] =>
        super::set_aspect_ratio, s.display.aspect_ratio.row();
    SID_OUT_RES, shared::OUTPUT, super::OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).confirmed =>
        super::pick_output, Some(required(s.display.output)?);
    SID_FPS_CAP, shared::FRAME_INTERVAL, super::frame_rate_interval() =>
        draft::set_frame_rate_interval, s.display.frame_interval;
    SID_MENU_RATE, shared::MENU_FRAME_RATE, MenuFrameRate::running() =>
        draft::set_menu_frame_rate, s.display.menu_frame_rate as i32;
    SID_VSYNC, shared::VSYNC, super::vsync_enabled() =>
        draft::set_vsync_enabled, s.display.vsync;
    SID_COLOUR_FILTER, shared::COLOUR_FILTER, super::colour_filter() =>
        draft::set_colour_filter, s.display.colour_filter;
    SID_WATER_FILTER, shared::WATER_FILTER, super::water_filter() =>
        draft::set_water_filter, s.display.water_filter;
    SID_WINDOW_GLASS, shared::WINDOW_GLASS, super::window_glass() =>
        draft::set_window_glass, s.display.window_glass;
    SID_WINDOW_GLASS_STRENGTH, shared::WINDOW_GLASS_STRENGTH, super::window_glass_strength() =>
        draft::set_window_glass_strength, step(s.display.window_glass_strength.get(), crate::settings::GlassStrength::STEPS[2])?;
    SID_WINDOW_GLASS_DISTANCE, shared::WINDOW_GLASS_DISTANCE, super::window_glass_distance() =>
        draft::set_window_glass_distance, step(s.display.window_glass_distance.get(), crate::settings::GlassDistance::STEPS[2])?;
    SID_FOG_SMOOTHING, shared::FOG_SMOOTHING, FogSmoothing::running() =>
        draft::set_fog_smoothing, s.display.fog_smoothing as i32;
    SID_RAY_REGENERATION, shared::RAY_REGENERATION, super::ray_regeneration() =>
        draft::set_ray_regeneration, s.display.ray_regeneration;
    SID_REGENERATION_QUALITY, shared::REGENERATION_QUALITY, shared::quality_of(super::regeneration_quality()) =>
        draft::set_regeneration_quality, shared::quality_index(s.display.regeneration_quality);
    SID_FULL_REFLECTIONS, shared::FULL_REFLECTIONS, super::full_reflections() =>
        draft::set_full_reflections, s.display.full_reflections;
    SID_CAR_PAINT, shared::CAR_PAINT, super::car_paint() =>
        draft::set_car_paint, s.display.car_paint;
    SID_CAR_PAINT_STRENGTH, shared::CAR_PAINT_STRENGTH, super::car_paint_strength() =>
        draft::set_car_paint_strength, step(s.display.car_paint_strength.get(), crate::settings::PaintStrength::STEPS[2])?;
    SID_GAMMA, shared::GAMMA, super::gamma() as u32 =>
        draft::set_gamma, required(s.display.gamma)?.title() as f32;
    SID_FOV_THIRD_FOOT, shared::FOV[0], live_fov(Cam::ThirdFoot) =>
        draft::set_fov_third_foot, fov(&s.display, Cam::ThirdFoot)?;
    SID_FOV_THIRD_VEHICLE, shared::FOV[1], live_fov(Cam::ThirdVehicle) =>
        draft::set_fov_third_vehicle, fov(&s.display, Cam::ThirdVehicle)?;
    SID_FOV_FIRST_FOOT, shared::FOV[2], live_fov(Cam::FirstFoot) =>
        draft::set_fov_first_foot, fov(&s.display, Cam::FirstFoot)?;
    SID_FOV_FIRST_VEHICLE, shared::FOV[3], live_fov(Cam::FirstVehicle) =>
        draft::set_fov_first_vehicle, fov(&s.display, Cam::FirstVehicle)?;
    SID_HUD, shared::HUD_SCALE, super::hud_scale() =>
        draft::set_hud_scale, step(s.display.hud_scale.get(), HudScale::STEPS[2])?;
    SID_MINIMAP_ZOOM, shared::MINIMAP_ZOOM, super::minimap_zoom() =>
        draft::set_minimap_zoom, s.display.minimap_zoom.get();
    SID_PERF_HUD, shared::PERF_HUD, Level::at(super::perf_hud()) =>
        draft::set_perf_hud, s.display.perf_hud as i32;
    SID_PERF_CORNER, shared::PERF_HUD_CORNER, Corner::at(super::perf_hud_corner()) =>
        draft::set_perf_hud_corner, s.display.perf_hud_corner as i32;
    SID_PERF_SCALE, shared::PERF_HUD_SCALE, super::perf_hud_scale() =>
        draft::set_perf_hud_scale, slider(s.display.perf_hud_scale, [0.5, 2.0, 0.1])?;
    SID_PERF_ALPHA, shared::PERF_HUD_ALPHA, pengvin_gpu::hud::look().alpha =>
        draft::set_perf_hud_alpha, slider(required(s.display.perf_hud_alpha)?, [0.1, 1.0, 0.05])?;
    SID_PERF_BACKGROUND, shared::PERF_HUD_BACKGROUND, super::perf_hud_background() =>
        draft::set_perf_hud_background, slider(s.display.perf_hud_background, [0.0, 1.0, 0.05])?;
    SID_UPS_ACTIVE, shared::UPSCALER, gpu_caps::upscaler(super::upscaler_backend()) =>
        draft::set_upscaler_backend, s.display.upscaler as i32;
    SID_UPS_QUAL, shared::UPSCALER_QUALITY, shared::quality_of(super::upscaler_quality()) =>
        draft::set_upscaler_quality, shared::quality_index(s.display.upscaler_quality);
    SID_NEURAL_RENDERING, shared::NEURAL_RENDERING, super::neural_rendering() =>
        draft::set_neural_rendering, s.display.neural_rendering;
    SID_NEURAL_MODEL, shared::NEURAL_MODEL, crate::settings::NeuralModel::at(super::neural_model()) =>
        draft::set_neural_model, s.display.neural_model as i32;
    SID_NEURAL_LAYERS, shared::NEURAL_LAYERS, crate::settings::NeuralLayers::at(super::neural_layers()) =>
        draft::set_neural_layers, s.display.neural_layers as i32;
    SID_NEURAL_STYLE, shared::NEURAL_STYLE, crate::settings::NeuralStyle::at(super::neural_style()) =>
        draft::set_neural_style, s.display.neural_style as i32;
    SID_NEURAL_INTENSITY, shared::NEURAL_INTENSITY, super::neural_intensity() =>
        draft::set_neural_intensity, step(s.display.neural_intensity.get(), crate::settings::NeuralStrength::STEPS[2])?;
    SID_NEURAL_LOCAL_TONE, shared::NEURAL_LOCAL_TONE, super::neural_local_tone() =>
        draft::set_neural_local_tone, step(s.display.neural_local_tone.get(), crate::settings::NeuralStrength::STEPS[2])?;
    SID_NEURAL_LOCAL_STRUCTURE, shared::NEURAL_LOCAL_STRUCTURE, super::neural_local_structure() =>
        draft::set_neural_local_structure, step(s.display.neural_local_structure.get(), crate::settings::NeuralStrength::STEPS[2])?;
    SID_NEURAL_AUTOMATIC_MASK, shared::NEURAL_AUTOMATIC_MASK, super::neural_automatic_mask() =>
        draft::set_neural_automatic_mask, s.display.neural_automatic_mask;
    SID_NEURAL_SKIN_LINKED, shared::NEURAL_SKIN_LINKED, super::neural_skin_linked() =>
        draft::set_neural_skin_linked, s.display.neural_skin_linked;
    SID_NEURAL_SKIN_STRUCTURE, shared::NEURAL_SKIN_STRUCTURE, super::neural_skin_structure() =>
        draft::set_neural_skin_structure, step(s.display.neural_skin_structure.get(), crate::settings::NeuralStrength::STEPS[2])?;
    SID_NEURAL_SEED_FIXED, shared::NEURAL_SEED_FIXED, super::neural_seed_fixed() =>
        draft::set_neural_seed_fixed, s.display.neural_seed_fixed;
    SID_NEURAL_PRE_HISTORY, shared::NEURAL_PRE_HISTORY, super::neural_pre_history() =>
        draft::set_neural_pre_history, s.display.neural_pre_history;
    SID_NEURAL_HISTORY_STRENGTH, shared::NEURAL_HISTORY_STRENGTH, super::neural_history_strength() =>
        draft::set_neural_history_strength, step(s.display.neural_history_strength.get(), crate::settings::NeuralHistory::STEPS[2])?;
    SID_NEURAL_STYLE_GRADE, shared::NEURAL_STYLE_GRADE, super::neural_style_grade() =>
        draft::set_neural_style_grade, s.display.neural_style_grade;
    SID_NEURAL_GRADE_ACCELERATION, shared::NEURAL_GRADE_ACCELERATION, super::neural_grade_acceleration() =>
        draft::set_neural_grade_acceleration, s.display.neural_grade_acceleration;
    SID_NEURAL_HISTORY_F16, shared::NEURAL_HISTORY_F16, super::neural_history_f16() =>
        draft::set_neural_history_f16, s.display.neural_history_f16;
    SID_FSR4_MODEL, shared::FSR4_MODEL, Fsr4Model::ALL[super::fsr4_model() as usize] =>
        draft::set_fsr4_model, s.display.fsr4_model.row();
    SID_DLSS_PRESET, shared::DLSS_PRESET, super::dlss_selection().0 =>
        draft::set_dlss_sr, s.display.dlss_preset;
    SID_DLSS_PRESET, shared::RECONSTRUCTION, super::dlss_selection().1 =>
        draft::set_dlss_rr, s.display.ray_reconstruction;
    SID_SHARPNESS, shared::FSR_SHARPNESS, super::fsr_sharpness() =>
        draft::set_fsr_sharpness, step(s.display.fsr_sharpness.get(), FsrSharpness::STEPS[2])?;
    SID_FG_BACKEND, shared::FRAME_GENERATION, FrameGeneration::at(super::frame_gen_backend()) =>
        draft::set_frame_gen_backend, s.display.frame_generation as i32;
    SID_FG_MODE, shared::MULTIPLIER, super::frame_gen_mode() + 2 =>
        draft::set_frame_gen_mode, s.display.frame_generation_frames.get() as i32 - 2;
    SID_REFRESH_SLOTS, shared::REFRESH_SLOTS, super::refresh_slots() =>
        draft::set_refresh_slots, s.display.refresh_slots;
    SID_XEFG_ASYNC, shared::XEFG_ASYNC, super::xefg_async() =>
        draft::set_xefg_async, s.display.xefg_async;
    SID_FRAME_CATCH_UP, shared::FRAME_CATCH_UP, super::frame_catch_up() =>
        draft::set_frame_catch_up, s.display.frame_catch_up;
    SID_FRAME_START, shared::FRAME_START, shared::frame_start_of(super::frame_start()) =>
        draft::set_frame_start, shared::frame_start_row(s.display.frame_start);
    SID_TAA, shared::ANTI_ALIASING, AntiAliasing::ALL[super::taa_mode() as usize] =>
        draft::set_taa_mode, required(s.display.anti_aliasing)? as i32;
    SID_MBLUR, shared::MOTION_BLUR, super::motion_blur() =>
        draft::set_motion_blur, required(s.graphics.motion_blur)?;
    SID_MBLUR_SCALE, shared::MOTION_BLUR_SCALE, super::motion_blur_scale() =>
        draft::set_motion_blur_scale, slider(required(s.graphics.motion_blur_scale)?, super::BLUR_SCALE_STEPS)?;
    SID_LOD, shared::LOD_SCALE, super::lod_scale() =>
        draft::set_lod_scale, slider(required(s.graphics.lod_scale)?, super::LOD_STEPS)?;
    SID_GRASS, shared::GRASS_LOD, super::grass_lod() =>
        draft::set_grass_lod, slider(required(s.graphics.grass_lod)?, super::GRASS_STEPS)?;
    SID_SMALL_OBJECTS, shared::SMALL_OBJECTS, SmallObjects::ALL[super::small_objects() as usize] =>
        draft::set_small_objects, s.display.small_objects as i32;
    SID_TEX_DETAIL, shared::TEXTURE_DETAIL, TextureDetail::ALL[super::texture_detail() as usize] =>
        draft::set_texture_detail, i32::from(s.display.texture_detail.drop());
    SID_RAY_TRACING, shared::RAY_TRACING, super::ray_tracing_mode() =>
        draft::set_ray_tracing, s.display.ray_tracing as i32;
    SID_RT_REFLECTIONS, shared::RAY_TRACED[0], super::ray_traced(0) =>
        |v| draft::set_ray_traced(0, v), s.display.ray_traced_reflections;
    SID_RT_REFLECTIONS + 1, shared::RAY_TRACED[1], super::ray_traced(1) =>
        |v| draft::set_ray_traced(1, v), s.display.ray_traced_lighting;
    SID_RT_SHADOWS, shared::RAY_TRACED[2], super::ray_traced(2) =>
        |v| draft::set_ray_traced(2, v), s.display.ray_traced_shadows;
    SID_HDR_MODE, shared::HDR, shared::hdr_of(super::hdr_mode()) =>
        draft::set_hdr_mode, shared::hdr_mode_of(s.display.hdr);
    SID_PHONE_WALK, shared::PHONE_WALK, super::phone_walk() =>
        draft::set_phone_walk, s.input.phone_walk;
    SID_ADAPTIVE_TRIGGERS, shared::ADAPTIVE_TRIGGERS, super::adaptive_triggers() =>
        draft::set_adaptive_triggers, s.input.adaptive_triggers;
    SID_TRIGGER_STRENGTH, shared::TRIGGER_STRENGTH, super::trigger_strength() =>
        draft::set_trigger_strength, step(s.input.trigger_strength.get(), TriggerStrength::STEPS[2])?;
    SID_RUMBLE_STRENGTH, shared::RUMBLE_STRENGTH, super::rumble_strength() =>
        draft::set_rumble_strength, step(s.input.rumble_strength.get(), RumbleStrength::STEPS[2])?;
    SID_STEAM_HAPTICS, shared::STEAM_HAPTICS, super::steam_haptics() =>
        draft::set_steam_haptics, s.input.steam_haptics;
    SID_HAPTICS_STRENGTH, shared::HAPTICS_STRENGTH, super::haptics_strength() =>
        draft::set_haptics_strength, step(s.input.haptics_strength.get(), HapticsStrength::STEPS[2])?;
    SID_MOUSE_SENSITIVITY, SENSITIVITY_KEYS[0], super::mouse_sensitivity() =>
        draft::set_mouse_sensitivity, slider(s.input.mouse_sensitivity.get(), super::SENSITIVITY_STEPS)?;
    SID_AIM_SENSITIVITY, SENSITIVITY_KEYS[1], super::aim_sensitivity() =>
        draft::set_aim_sensitivity, slider(s.input.mouse_aim_sensitivity.get(), super::SENSITIVITY_STEPS)?;
    SID_LIGHT_BAR_COLOR, shared::LIGHT_BAR_COLOR, pad_effects::light_bar_color() =>
        draft::set_light_bar_color, s.input.light_bar_color as i32;
    SID_LIGHT_BAR_LEVEL, shared::LIGHT_BAR_LEVEL, pad_effects::light_bar_level() =>
        draft::set_light_bar_level, s.input.light_bar_level as i32;
    SID_LIGHT_BAR_BRIGHTNESS, shared::LIGHT_BAR_BRIGHTNESS, super::light_bar_brightness() =>
        draft::set_light_bar_brightness, step(s.input.light_bar_brightness.get(), LightBarBrightness::STEPS[2])?;
    SID_CONTROLLER_SPEAKER, shared::CONTROLLER_SPEAKER, super::controller_speaker() =>
        draft::set_controller_speaker, s.audio.controller_speaker;
    SID_VERBOSE, shared::MENU_VERBOSE, super::verbose_logging() =>
        draft::set_verbose_logging, s.dev.menu_verbose;
    SID_VIGNETTE, shared::VIGNETTE, super::vignette() =>
        draft::set_vignette, s.display.vignette;
    SID_DOF, shared::DEPTH_OF_FIELD, super::depth_of_field() =>
        draft::set_depth_of_field, s.display.depth_of_field;
    SID_HEAT_HAZE, shared::HEAT_HAZE, super::heat_haze() =>
        draft::set_heat_haze, s.display.heat_haze;
    SID_TREE_LOD, shared::TREE_LOD, super::tree_lod_distance() as i32 =>
        draft::set_tree_lod_distance, s.display.tree_lod_distance.get() as f32;
    SID_SHOW_ADVANCED, shared::ADVANCED_GRAPHICS, super::advanced_graphics() =>
        draft::set_advanced_graphics, s.display.advanced_graphics;
}

pub fn keys() -> impl Iterator<Item = (u32, &'static str)> {
    ROWS.iter().map(|row| (row.sid, row.key))
}

pub fn get(key: &str) -> Option<Value> {
    let row = ROWS.iter().find(|row| row.key == key)?;
    (row.get)()
}

pub fn prepare(key: &str, settings: &Settings) -> Result<Setter, String> {
    let row = ROWS
        .iter()
        .find(|row| row.key == key)
        .ok_or_else(|| format!("Unknown menu setting {key}"))?;
    validate(row.sid, settings)?;
    (row.prepare)(settings)
}

fn required<T>(value: Option<T>) -> Result<T, String> {
    value.ok_or_else(|| "A value is required.".into())
}

fn live_fov(cam: Cam) -> Option<u32> {
    let degrees = super::fov_degrees(cam);
    (degrees != 0).then_some(degrees)
}

fn fov(display: &Display, cam: Cam) -> Result<i32, String> {
    let asked = match cam {
        Cam::ThirdFoot => display.fov_third_person_foot,
        Cam::ThirdVehicle => display.fov_third_person_vehicle,
        Cam::FirstFoot => display.fov_first_person_foot,
        Cam::FirstVehicle => display.fov_first_person_vehicle,
    };
    let degrees = required(asked)?.get();
    if super::gameplay_fov::snap_degrees(degrees) != degrees {
        return Err("Use an even number of degrees.".into());
    }
    Ok(degrees as i32)
}

fn step(value: f32, increment: f32) -> Result<f32, String> {
    let steps = increment.recip();
    if !value.is_finite() || (value * steps).round() / steps != value {
        return Err(format!("Use increments of {increment}."));
    }
    Ok(value)
}

fn slider(value: f32, [min, max, increment]: [f32; 3]) -> Result<f32, String> {
    if !(min..=max).contains(&value) {
        return Err(format!("Choose a value from {min} to {max}."));
    }
    step(value, increment)
}

fn validate(sid: u32, settings: &Settings) -> Result<(), String> {
    use Upscaler::{Dlss, Fsr3, Fsr4, Off};

    let display = &settings.display;
    let backend = display.upscaler;
    match sid {
        SID_UPS_ACTIVE => {
            let verdict = gpu_caps::backend_verdict(backend);
            if !verdict.supported {
                return Err(verdict.reason.into());
            }
        }
        SID_UPS_QUAL
            if backend == Off
                || shared::quality_index(display.upscaler_quality)
                    > super::quality_limit(backend as i32) =>
        {
            return Err("The selected upscaler cannot use this quality.".into());
        }
        SID_NEURAL_RENDERING if display.neural_rendering => {
            use shared::NeuralIssue;
            if let Some(issue) = gpu_caps::neural_issue() {
                let reason = match issue {
                    NeuralIssue::Gpu => "Requires an AMD Radeon RX 9000 card on RADV.",
                    NeuralIssue::Model => "Install the DLSSNR-AMD model and restart.",
                };
                return Err(reason.into());
            }
        }
        SID_FSR4_MODEL if backend != Fsr4 => return Err("Choose FSR 4 to change its model.".into()),
        SID_SHARPNESS if !matches!(backend, Fsr3 | Fsr4) => {
            return Err("Choose FSR to change sharpness.".into());
        }
        SID_DLSS_PRESET if backend != Dlss => return Err("Choose DLSS to change its model.".into()),
        SID_FG_BACKEND | SID_FG_MODE => {
            let fg = display.frame_generation as i32;
            if fg != 0 && !super::supports_generation(backend as i32) {
                return Err("Frame generation needs FSR, DLSS or XeSS.".into());
            }
            if fg != 0 && !gpu_caps::supported_fg_backends().contains(&fg) {
                return Err("The selected frame generator is unavailable.".into());
            }
            if sid == SID_FG_MODE {
                let top = draft::multiplier_top(fg);
                if top == 0 || display.frame_generation_frames.get() as i32 > top + 2 {
                    return Err("The selected frame generator cannot use this multiplier.".into());
                }
            }
        }
        SID_FRAME_START
            if shared::frame_start_row(display.frame_start) > super::frame_start_last() =>
        {
            return Err(format!("{} is unavailable.", display.frame_start.label()));
        }
        SID_TAA if backend != Off => {
            return Err("Turn off upscaling to change anti-aliasing.".into());
        }
        SID_RAY_TRACING | SID_RT_REFLECTIONS..=SID_RT_SHADOWS => {
            if sid != SID_RAY_TRACING && display.ray_tracing != RayTracing::Custom {
                return Err("Choose Custom ray tracing to change individual effects.".into());
            }
        }
        _ => {}
    }
    if matches!(sid, SID_DLSS_PRESET | SID_UPS_ACTIVE)
        && backend == Dlss
        && !crate::setup::Step::Dlss.installed(settings)
    {
        return Err("Install the selected DLSS models in Setup.".into());
    }
    Ok(())
}

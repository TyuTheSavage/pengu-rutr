use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use pengvin_core::config::{Entry, Installed, Origins, Section, Source};
use pengvin_core::hud::{Corner, Level};
use pengvin_core::mesa::Driver as MesaDriver;
use pengvin_core::paths::{self, Place};
use pengvin_gpu::console::Console;
use pengvin_gpu::d3d12x::pro_shadows::{Passes, Skip as SkipLighting};
use pengvin_gpu::external::dlss::{self, Dlss};
use pengvin_gpu::vk::dlssg;
use pengvin_gpu::frame::DrawRange;
use pengvin_gpu::settings::{Card, CardDetail, DiscardPoison, DiscardZero, FrameLatency, FrameStart, FsrMotion};
use pengvin_gpu::topology::Affinity;
use pengvin_gpu::vk::hdr_settings::{PeakNits, WhiteNits};
use pengvin_gpu::vk::host::Portable;
use pengvin_hle::modules::title_set::TitleSet;
use pengvin_hle::settings::{Fly, FsrSharpness, KeyScript, Sensitivity, SkipBink};
use pengvin_game::frame_rate::Interval;
use pengvin_game::graphics_settings::Graphics;
use pengvin_game::resolution::{Fsr4, Fsr4Preset, Output, RenderScale, Scaling, Upscaler};
use pengvin_runtime::route::{Aim, Clock, Route, SPIN_TURN_MS, SpinStick, Wheel};
use pengvin_win32::settings::{Monitor, WindowSystem};
use rico::pad::layout::Button;
use rico::settings::{KeyBinds, Rico, Style};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::run::failure::Failure;

pub(crate) mod aside;
pub(crate) mod experiments;
pub(crate) mod layout;
pub(crate) mod retired;
pub(crate) mod transfer;

pub use experiments::{Decided, Experiments, Launch, Switch, slot2_demand};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastShaders {
    #[default]
    Auto,
    #[serde(untagged)]
    Set(bool),
}

pengvin_core::choices!(FastShaders {
    FastShaders::Auto => "Auto",
    FastShaders::Set(true) => "On",
    FastShaders::Set(false) => "Off",
});

pengvin_core::section! {
    pub struct Settings / SettingsLayer as "General" {
        #[title = "Title Folder"]
        #[help = "Requires game_scarlett_master.exe and shaders.rpf."]
        pub game: Option<Place> = None,
    }
    sections {
        pub paths: Paths,
        pub title: Title,
        pub graphics: Graphics,
        pub display: Display,
        pub audio: Audio,
        pub input: Input,
        pub discord: Discord,
        pub driver: Driver,
        pub run: Run,
        pub profiling: Profiling,
        pub experiments: Experiments,
        pub dev: Dev,
    }
    profiles profile
}

pengvin_core::section! {
    pub struct Paths / PathsLayer {
        #[title = "Saves"]
        #[help = "Includes in-game menu settings."]
        pub saves: Place = Place::new(paths::data_home().join("saves")),
        #[title = "Shader Cache"]
        #[help = "Compiled shaders. Rebuilt if deleted."]
        pub cache: Place = Place::new(paths::cache_home()),
        #[title = "Run Logs"]
        #[help = "One log per launch."]
        pub logs: Place = Place::new(paths::state_home().join("runs")),
        #[title = "Components"]
        #[help = "Patched RADV and AMD FSR files."]
        pub deps: Place = Place::new(paths::data_home().join("deps")),
    }
}

impl Paths {
    pub fn mesa_cache(&self) -> PathBuf {
        self.cache.join("mesa")
    }

    pub fn nvidia_cache(&self) -> PathBuf {
        self.cache.join("nvidia")
    }

    pub fn radv(&self) -> PathBuf {
        self.deps.join(MesaDriver::Radv.install_dir())
    }

    pub fn radv_icd(&self) -> PathBuf {
        self.deps.join(MesaDriver::Radv.icd())
    }

    pub fn nvk(&self) -> PathBuf {
        self.deps.join(MesaDriver::Nvk.install_dir())
    }

    pub fn nvk_icd(&self) -> PathBuf {
        self.deps.join(MesaDriver::Nvk.icd())
    }

    pub fn xess(&self) -> PathBuf {
        self.deps.join("xess")
    }

    pub fn apex_package(&self) -> PathBuf {
        self.deps.join("apex-nr/V.B20")
    }

    pub fn apex_nr(&self) -> PathBuf {
        self.apex_package().join(dlssg::apex::PROVIDER)
    }

    pub fn xefg(&self) -> PathBuf {
        self.deps.join("xefg")
    }

    pub fn dlss(&self) -> PathBuf {
        self.deps.join("dlss")
    }

    pub fn dlssnr(&self) -> PathBuf {
        self.deps.join(format!("dlssnr-{}", pengvin_gpu::vk::dlssnr::RELEASE))
    }

    pub fn dlssg(&self) -> PathBuf {
        self.deps.join("dlssg")
    }

    pub fn ray_regeneration(&self) -> PathBuf {
        self.deps.join("rr")
    }

    pub fn fsr4(&self) -> PathBuf {
        self.deps.join("fsr4")
    }
}

pengvin_core::section! {
    pub struct Title / TitleLayer {
        #[help = "The Xbox the title runs as: its memory, and its graphics when no preset is chosen. Series S suits GPUs short on VRAM."]
        pub console: Console = Console::SeriesX,
        #[title = "Skip Videos"]
        #[help = "Skipping more than the intro can leave TVs blank."]
        pub skip_bink: SkipBink = SkipBink::Intro,
        #[title = "Skip Press Play"]
        #[help = "Starts the title automatically when the window has focus."]
        pub skip_press_play: bool = false,
        #[title = "All Add-Ons"]
        #[help = "Every add-on reads as owned. Off, none does."]
        pub add_ons: bool = true,
        #[title = "Splash Screen"]
        #[help = "PengVIn's startup screen."]
        pub splash: bool = true,
        #[title = "PengVIn Page in Pause Menu"]
        #[help = "Adds a PengVIn page to the pause menu, to change display settings while you play."]
        pub menu: bool = true,
        #[title = "CPU Affinity"]
        #[help = "Split keeps title threads on separate cores. All cores lets Linux decide."]
        pub affinity: Affinity = Affinity::Split,
        #[title = "Docked Power"]
        #[help = "Lets the Xbox Ally X use 45 W while it is plugged in. Needs CPU priority."]
        pub docked_power: bool = false,
        #[help = "First person as the fourth step of the View button's camera, and an entry of the camera menu."]
        pub first_person: bool = true,
        #[help = "Higher frame rate in crowded streets. Distant and hidden people, traffic and sound update less often."]
        pub fast_simulation: bool = false,
        #[help = "Higher frame rate. Indirect light, distant shadows and transparent effects are less precise."]
        pub fast_lighting: bool = false,
        #[title = "Achievement Pop-Ups"]
        #[help = "A pop-up and chime on each unlock, which is saved either way."]
        pub achievement_popups: bool = true,
        #[title = "Mods Folder"]
        #[help = "Loads native Linux mods from this folder."]
        pub mods: Option<Place> = Some(Place::new(paths::mods())),
    }
}

pengvin_core::choices!(DiscordIcon {
    DiscordIcon::Pengvin => "PengVIn",
    DiscordIcon::Discord => "Discord Default",
    DiscordIcon::Custom => "Custom",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscordIcon {
    Pengvin,
    Discord,
    Custom,
}

pengvin_core::section! {
    pub struct Discord / DiscordLayer {
        #[title = "Show in Discord"]
        #[help = "Shows the title on your Discord profile while you play. Needs only the Discord app running."]
        pub status: bool = false,
        #[title = "Show Missions"]
        #[help = "The story mission you are in, by name."]
        pub mission: bool = true,
        #[title = "Show Location"]
        #[help = "Where you are and how you move, e.g. Driving in Key Lento."]
        pub location: bool = true,
        #[title = "Show Time Played"]
        #[help = "How long this session has run."]
        pub elapsed: bool = true,
        #[title = "Icon"]
        #[help = "Image shown on your Discord profile."]
        pub icon: DiscordIcon = DiscordIcon::Pengvin,
        #[title = "Custom Icon Link"]
        #[help = "Direct link to the main image (https://...)."]
        pub custom_icon: Option<String> = None,
        #[title = "Custom Small Icon Link"]
        #[help = "Optional direct link to the small corner badge (https://...)."]
        pub custom_small_icon: Option<String> = None,
    }
}

pengvin_core::section! {
    pub struct Display / DisplayLayer {
        #[title = "Output Resolution"]
        #[help = "Default matches the monitor."]
        pub output: Option<Output> = None,
        #[help = "Off shows the title in a window."]
        pub fullscreen: bool = false,
        #[help = "Display name, e.g. DP-1."]
        pub monitor: Option<Monitor> = None,
        #[title = "Window System"]
        #[help = "Auto uses Wayland, but X11 under gamescope, where only X11 windows get HDR. Restart required."]
        pub window_system: WindowSystem = WindowSystem::Auto,
        #[title = "VSync"]
        #[help = "Stops tearing. Adds some input lag."]
        pub vsync: bool = false,
        #[title = "Refresh-Slot Pacing"]
        #[help = "Spaces generated frames across display refreshes."]
        pub refresh_slots: bool = false,
        #[title = "Frame Rate Limit"]
        #[help = "Caps gameplay FPS while pause, map and settings menus use the display refresh rate."]
        pub frame_interval: Interval = Interval::Ms(10.0),
        #[title = "Menu Frame Rate Limit"]
        #[help = "Uses less power while the pause menu, map or settings are open."]
        pub menu_frame_rate: MenuFrameRate = MenuFrameRate::Off,
        #[title = "Low Latency"]
        #[help = "GPU Wait can reduce input lag at the cost of frame rate."]
        pub frame_start: FrameStart = FrameStart::default(),
        #[title = "Frame Warp"]
        #[help = "Makes mouse turns feel more immediate, with some distortion at the edges."]
        pub frame_warp: bool = false,
        #[title = "Frame Latency"]
        #[help = "2 can raise the frame rate at one frame more input latency."]
        pub frame_latency: FrameLatency = FrameLatency::default(),
        #[title = "Render Scale"]
        #[help = "Overrides quality for built-in TAAU (0.5 to 1.0)."]
        pub render_scale: Option<RenderScale> = None,
        #[title = "Upscaler"]
        #[help = "FSR 4 needs RDNA 2+. Install DLSS or XeSS in Graphics Components."]
        pub upscaler: Upscaler = Upscaler::Title,
        #[title = "Upscaler Quality"]
        #[help = "Lower is faster but blurrier."]
        pub upscaler_quality: Fsr4Preset = Fsr4Preset::Quality,
        #[title = "DLSSNR-AMD"]
        #[help = "Refines fine detail at the cost of GPU time."]
        pub neural_rendering: bool = false,
        #[title = "Model"]
        #[help = "Changes the neural rendering model on the next launch."]
        pub neural_model: NeuralModel = NeuralModel::Small,
        #[title = "Model Quality"]
        #[help = "Lower is faster and stays close to the full model."]
        pub neural_layers: NeuralLayers = NeuralLayers::Quality,
        #[title = "Style"]
        #[help = "Changes the color and contrast of the picture."]
        pub neural_style: NeuralStyle = NeuralStyle::Standard,
        #[title = "Style Grading"]
        #[help = "Applies the selected style's color grade."]
        pub neural_style_grade: bool = true,
        #[title = "Accelerated Grading"]
        #[help = "Reduces the cost of color grading."]
        pub neural_grade_acceleration: bool = true,
        #[title = "Intensity"]
        #[help = "Higher values make the effect stronger."]
        pub neural_intensity: NeuralStrength = NeuralStrength::default(),
        #[title = "Local Tone"]
        #[help = "Adjusts the contrast between nearby light and dark areas."]
        pub neural_local_tone: NeuralStrength = NeuralStrength::default(),
        #[title = "Local Detail"]
        #[help = "Adjusts the definition of fine textures."]
        pub neural_local_structure: NeuralStrength = NeuralStrength::default(),
        #[title = "Detect Skin"]
        #[help = "Lets you adjust skin detail separately."]
        pub neural_automatic_mask: bool = true,
        #[title = "Match Local Detail"]
        #[help = "Keeps skin detail at the same strength as other textures."]
        pub neural_skin_linked: bool = true,
        #[title = "Skin Detail"]
        #[help = "Lower values soften skin textures."]
        pub neural_skin_structure: NeuralStrength = NeuralStrength::default(),
        #[title = "Fixed Noise Pattern"]
        #[help = "Keeps the grain pattern steady across frames."]
        pub neural_seed_fixed: bool = false,
        #[title = "Input History"]
        #[help = "Uses previous frames to stabilise detail."]
        pub neural_pre_history: bool = true,
        #[title = "16-bit History"]
        #[help = "Uses less video memory for previous frames."]
        pub neural_history_f16: bool = true,
        #[title = "Frame Blending"]
        #[help = "Higher values reduce flicker but can leave trails in motion."]
        pub neural_history_strength: NeuralHistory = NeuralHistory::default(),
        #[title = "FSR 4 Model"]
        #[help = "Auto runs AMD's choice for the card. INT8 and Lite cost less on cards without FP8."]
        pub fsr4_model: pengvin_hle::modules::fidelityfx::models::Fsr4Model = pengvin_hle::modules::fidelityfx::models::Fsr4Model::Auto,
        #[title = "FSR Sharpness"]
        #[help = "Higher is crisper. Too high adds halos."]
        pub fsr_sharpness: FsrSharpness = FsrSharpness::default(),
        #[title = "Frame Generation"]
        #[help = "Smoother motion, slightly more latency. Lite is cheaper than Full. Needs an upscaler."]
        pub frame_generation: FrameGeneration = FrameGeneration::Off,
        #[title = "Pause Below 30 Base FPS"]
        #[help = "Resumes above 40 base FPS, or close to your FPS limit when it is lower."]
        pub frame_generation_guard: bool = false,
        #[title = "XeFG Async Compute"]
        #[help = "Can raise the frame rate when the graphics card is the limit."]
        pub xefg_async: bool = true,
        #[title = "Even Frame Pacing"]
        #[help = "Spaces generated frames more evenly."]
        pub frame_catch_up: bool = true,
        #[title = "Paced FSR 2×"]
        #[help = "Smoother frame timing at 2×."]
        pub fsr_paced: bool = false,
        #[title = "Paced FSR Compatibility Mode"]
        #[help = "Avoids stalls and timeouts, though motion may feel less smooth."]
        pub fsr_graphics_present: bool = false,
        #[title = "FSR Motion Artifact Reduction"]
        #[help = "Reduces trails around lights and fast-moving edges in SDR FSR 2×."]
        pub fsr_motion: FsrMotion = FsrMotion::Off,
        #[title = "Generated Frame Lean"]
        #[help = "FSR 3x and up: higher shows less ghosting but looks a little less smooth."]
        pub mfg_lean: MfgLean = MfgLean(2),
        #[title = "Generated Frame Decisiveness"]
        #[help = "FSR 3x and up: higher shows fewer doubled edges on moving objects."]
        pub mfg_decisive: MfgDecisive = MfgDecisive(1),
        #[title = "DLSS Model Preset"]
        #[help = "M/L: sharpest, slowest. K: balanced. J: less ghosting, more flicker. E/F: fastest, softest."]
        pub dlss_preset: dlss::Preset = dlss::Preset::M,
        #[title = "AMD Ray Regeneration"]
        #[help = "Less noise in reflections, lighting and shadows. Needs a Radeon RX 6000 or newer."]
        pub ray_regeneration: bool = false,
        #[title = "Ray Regeneration Quality"]
        #[help = "For full-resolution reflections. Higher shows finer detail, at a lower frame rate."]
        pub regeneration_quality: Fsr4Preset = Fsr4Preset::Performance,
        #[title = "Realistic Window Glass"]
        #[help = "Reflections in windows get the waves, haze and smears of real glass."]
        pub window_glass: bool = false,
        #[title = "Glass Strength"]
        #[help = "Higher values make the glass softer, wavier and more smeared."]
        pub window_glass_strength: GlassStrength = GlassStrength::default(),
        #[title = "Glass Distance"]
        #[help = "How many meters away reflected things are when they get the full effect."]
        pub window_glass_distance: GlassDistance = GlassDistance::default(),
        #[title = "Ray Reconstruction"]
        pub ray_reconstruction: dlss::Reconstruction = dlss::Reconstruction::Off,
        #[title = "Multiplier"]
        #[help = "Shown frames per rendered frame. FSR: 2x only."]
        pub frame_generation_frames: dlssg::Shown = dlssg::Shown::default(),
        #[help = "Also controls the screen color gradient."]
        pub vignette: bool = true,
        #[title = "Show Advanced"]
        #[help = "Shows all graphics settings, grouped by category."]
        pub advanced_graphics: bool = false,
        #[title = "Depth of Field"]
        #[help = "Blurs objects outside the camera's focus."]
        pub depth_of_field: bool = true,
        #[title = "Heat Haze"]
        #[help = "Controls the atmospheric distortion caused by hot air."]
        pub heat_haze: bool = true,
        #[title = "Water Filter"]
        #[help = "Less grain in water reflections."]
        pub water_filter: bool = true,
        #[title = "Fog Smoothing"]
        #[help = "Less blocky fog and smoke. Full looks best, uses more GPU time and needs an AMD card."]
        pub fog_smoothing: FogSmoothing = FogSmoothing::Filter,
        #[title = "Color Filter"]
        #[help = "Removes the warm yellow-green tint."]
        pub colour_filter: bool = false,
        #[title = "Fast Shaders"]
        #[help = "Auto replaces selected shaders; On uses all compatible replacements."]
        pub fast_shaders: FastShaders = FastShaders::Auto,
        #[title = "MangoHud"]
        #[help = "Linux's own performance overlay. Needs MangoHud installed."]
        pub hud: bool = false,
        #[title = "MangoHud Config"]
        #[help = "Optional MangoHud config file."]
        pub hud_config: Option<Place> = None,
        #[title = "Performance Overlay"]
        #[help = "More detail at each step. F3 cycles."]
        pub perf_hud: Level = Level::Off,
        #[title = "Overlay Corner"]
        #[help = "Where the overlay sits."]
        pub perf_hud_corner: Corner = Corner::TopLeft,
        #[title = "Overlay Opacity"]
        #[help = "Not applied with frame generation."]
        pub perf_hud_alpha: Option<f32> = None,
        #[title = "Overlay Background Opacity"]
        #[help = "The panel behind the figures. Not applied with frame generation."]
        pub perf_hud_background: f32 = 1.0,
        #[title = "Overlay Size"]
        #[help = "Not applied with frame generation."]
        pub perf_hud_scale: f32 = 1.0,
        #[help = "Lower settings use less video memory."]
        pub texture_detail: TextureDetail = TextureDetail::Full,
        #[title = "Ray Tracing"]
        #[help = "Minimal turns off most ray-traced effects and can make rooms very dark."]
        pub ray_tracing: RayTracing = RayTracing::On,
        #[title = "Ray-Traced Reflections"]
        #[help = "With Ray Tracing on Custom: reflections in glass, water and shiny surfaces."]
        pub ray_traced_reflections: bool = true,
        #[title = "Ray-Traced Lighting"]
        #[help = "With Ray Tracing on Custom: global illumination, light bouncing off nearby surfaces."]
        pub ray_traced_lighting: bool = true,
        #[title = "Full-Resolution Reflections"]
        #[help = "Sharper reflections, at a lower frame rate."]
        pub full_reflections: bool = false,
        #[title = "Smooth Reflection Shadows"]
        #[help = "Smoother shadow edges in reflections, at a slightly lower frame rate."]
        pub smooth_reflection_shadows: bool = false,
        #[title = "High-Resolution Reflection Shadows"]
        #[help = "Sharper shadows in reflections, at a slightly lower frame rate."]
        pub sharp_reflection_shadows: bool = false,
        #[title = "Radiance Cache"]
        #[help = "Reuses ray-traced light from earlier frames, in lighting and rough reflections."]
        pub radiance_cache: bool = false,
        #[title = "Realistic Car Paint"]
        #[help = "Reflections in car paint get the soft, slightly rippled look of real clear coat."]
        pub car_paint: bool = false,
        #[title = "Paint Strength"]
        #[help = "Higher values make reflections in car paint softer and more rippled."]
        pub car_paint_strength: PaintStrength = PaintStrength::default(),
        #[title = "Ray-Traced Shadows"]
        #[help = "With Ray Tracing on Custom: the sun's and lights' ray-traced shadows, where the title casts them."]
        pub ray_traced_shadows: bool = true,
        #[title = "Sharp Sun Shadows"]
        #[help = "Shows fine detail such as single leaves in sun shadows, at a lower frame rate."]
        pub sharp_sun_shadows: bool = false,
        #[title = "Small Objects"]
        #[help = "Fewer and Fewest leave out more small objects."]
        pub small_objects: SmallObjects = SmallObjects::Default,
        #[title = "Tree Detail Distance"]
        #[help = "Higher values keep distant trees detailed for longer."]
        pub tree_lod_distance: TreeDistance = TreeDistance::default(),
        #[title = "HDR Output"]
        #[help = "Needs an HDR display."]
        pub hdr: bool = false,
        #[title = "Peak Brightness"]
        #[help = "100 to 10,000 nits. Unset, the display's own (1,000 when the desktop does not say)."]
        pub hdr_peak: Option<PeakNits> = None,
        #[title = "Menu and HUD Brightness"]
        #[help = "In nits, over HDR. Defaults to the desktop's SDR white, else 203."]
        pub hdr_ui_white: Option<WhiteNits> = None,
        #[title = "Aspect Ratio"]
        #[help = "Which output resolutions are listed."]
        pub aspect_ratio: AspectRatio = AspectRatio::Auto,
        #[title = "Gamma"]
        #[help = "Midtone brightness. 15 is the middle."]
        pub gamma: Option<Gamma> = None,
        #[title = "Third-Person FOV on Foot"]
        #[help = "Horizontal degrees at 16:9."]
        pub fov_third_person_foot: Option<Fov> = None,
        #[title = "Third-Person FOV in Vehicles"]
        #[help = "Horizontal degrees at 16:9."]
        pub fov_third_person_vehicle: Option<Fov> = None,
        #[title = "First-Person FOV on Foot"]
        #[help = "Horizontal degrees at 16:9."]
        pub fov_first_person_foot: Option<Fov> = None,
        #[title = "First-Person FOV in Vehicles"]
        #[help = "Horizontal degrees at 16:9."]
        pub fov_first_person_vehicle: Option<Fov> = None,
        #[title = "HUD and Minimap Size"]
        #[help = "Resizes the HUD and minimap."]
        pub hud_scale: HudScale = HudScale::default(),
        #[title = "HUD Placement"]
        #[help = "Centered keeps the HUD in a 16:9 area on ultrawide screens."]
        pub hud_placement: HudPlacement = HudPlacement::Edges,
        #[title = "Cutscenes"]
        #[help = "On ultrawide screens, Full Width shows more at the sides, Original adds side bars, and Fill Screen crops the top and bottom."]
        pub cutscenes: Cutscenes = Cutscenes::default(),
        #[title = "Minimap Zoom"]
        #[help = "Lower values show more of the map. The default is 5."]
        pub minimap_zoom: MinimapZoom = MinimapZoom::default(),
        #[title = "Anti-Aliasing"]
        #[help = "Reduces shimmering along edges."]
        pub anti_aliasing: Option<AntiAliasing> = None,
    }
}

/// A number setting that takes only the values listed, each with its label.
macro_rules! picked {
    ($(#[$meta:meta])* $name:ident [$($value:literal => $label:literal),+ $(,)?]) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
        #[serde(transparent)]
        pub struct $name(pub u32);

        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = <u32 as serde::Deserialize>::deserialize(deserializer)?;
                if [$($value),+].contains(&value) {
                    Ok(Self(value))
                } else {
                    Err(serde::de::Error::custom(format!("{value} is not one of {:?}", [$($value),+])))
                }
            }
        }

        pengvin_core::choices!($name { $($name($value) => $label),+ });
    };
}

picked!(RecordingThreads [5 => "5", 6 => "6", 7 => "7", 8 => "8"]);

// The values the shim has shader variants for.
picked!(
    /// The shim's lean: 1 blends by time alone; higher leans each frame harder to its nearer rendered frame.
    MfgLean [1 => "1 (by time)", 2 => "2", 3 => "3", 4 => "4", 6 => "6", 12 => "12 (nearest)"]
);
picked!(
    /// The shim's decisiveness: 1 as AMD's model weighs; higher sharpens its choice between the two frames.
    MfgDecisive [1 => "1 (as AMD's)", 2 => "2", 3 => "3"]
);

macro_rules! menu_choice {
    ($(#[$meta:meta])* $name:ident ($key:literal $(, $rows:ident)?) {
        $($(#[$attr:meta])* $variant:ident: $value:literal => $label:literal),+ $(,)?
    }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
        pub enum $name {
            $($(#[$attr])* #[serde(rename = $value)] $variant),+
        }

        impl $name {
            pub const KEY: &'static str = $key;
            pub const NAMES: &'static [&'static str] = &[$($value),+];
        }

        pengvin_core::choices!($($rows)? $name { $($name::$variant => $label),+ });
    };
}

menu_choice! {
    #[derive(Deserialize)]
    NeuralModel("display.neural_model", rows) {
        Small: "small_fp8" => "Small FP8",
        SmallOptimized: "small_fp8_optimized" => "Small FP8 Optimized",
        Silver: "silver_aardwold" => "Silver Aardwold",
        SilverOptimized: "silver_aardwold_optimized" => "Silver Aardwold Optimized",
    }
}

impl NeuralModel {
    pub fn optimized(self) -> bool {
        pengvin_gpu::vk::dlssnr::Model::from(self).optimized()
    }

    pub fn installed(self, models: pengvin_gpu::vk::dlssnr::Models) -> bool {
        models.has(self.into())
    }

    /// What runs for this choice with `models` installed.
    pub fn running(self, models: pengvin_gpu::vk::dlssnr::Models) -> Self {
        let running = models.closest(self.into());
        Self::ALL.iter().copied().find(|&model| Some(model.into()) == running).unwrap_or(self)
    }
}

impl From<NeuralModel> for pengvin_gpu::vk::dlssnr::Model {
    fn from(model: NeuralModel) -> Self {
        match model {
            NeuralModel::Small => Self::Small,
            NeuralModel::SmallOptimized => Self::SmallOptimized,
            NeuralModel::Silver => Self::Silver,
            NeuralModel::SilverOptimized => Self::SilverOptimized,
        }
    }
}

menu_choice! {
    /// In the order of `nr::RuntimeConfig::layers`.
    #[derive(Deserialize)]
    NeuralLayers("display.neural_layers", rows) {
        Quality: "quality" => "Quality",
        Balanced: "balanced" => "Balanced",
        Performance: "performance" => "Performance",
        UltraPerformance: "ultra_performance" => "Ultra Performance",
    }
}

impl NeuralLayers {
    pub fn offered(self, models: pengvin_gpu::vk::dlssnr::Models, model: NeuralModel) -> bool {
        models.offers(model.into(), self as i32)
    }

    /// What runs for this choice on `model`.
    pub fn running(self, models: pengvin_gpu::vk::dlssnr::Models, model: NeuralModel) -> Self {
        Self::at(models.closest_level(model.into(), self as i32))
    }
}

menu_choice! {
    #[derive(Deserialize)]
    NeuralStyle("display.neural_style", rows) {
        Standard: "standard" => "Standard",
        Natural: "natural" => "Natural",
        Cinematic: "cinematic" => "Cinematic",
    }
}

pengvin_core::bounded!(
    /// How much windows look like real glass: soft, wavy, hazy and smeared.
    pub struct GlassStrength(f32) = 0.5,
    strength if (0.0..=1.0).contains(&strength),
    "a strength from 0.0 to 1.0",
    slider 0.05 ..= 1.0 by 0.05
);

pengvin_core::bounded!(
    /// From how many meters on what a window shows gets all of that: 0 for everything.
    pub struct GlassDistance(f32) = 6.0,
    meters if (0.0..=50.0).contains(&meters),
    "a distance from 0 to 50 meters",
    slider 0.0 ..= 50.0 by 1.0
);

pengvin_core::bounded!(
    /// How much car paint looks like real clear coat.
    pub struct PaintStrength(f32) = 0.5,
    strength if (0.0..=1.0).contains(&strength),
    "a strength from 0.0 to 1.0",
    slider 0.05 ..= 1.0 by 0.05
);

pengvin_core::bounded!(
    pub struct NeuralStrength(f32) = 1.0,
    value if (0.0..=2.0).contains(&value),
    "a strength from 0 to 2",
    slider 0.0 ..= 2.0 by 0.05
);

pengvin_core::bounded!(
    pub struct NeuralHistory(f32) = 1.0,
    value if (0.0..=1.0).contains(&value),
    "a history weight from 0 to 1",
    slider 0.0 ..= 1.0 by 0.05
);

menu_choice! {
    /// `display.aspect_ratio`: the shape of the output resolutions the pause menu lists, in its rows' order.
    #[derive(Deserialize)]
    AspectRatio("display.aspect_ratio", rows) {
        Auto: "auto" => "Match Monitor",
        Wide: "16:9" => "16:9",
        Sixteen: "16:10" => "16:10",
        Ultrawide: "21:9" => "21:9",
        SuperUltrawide: "32:9" => "32:9",
        Square: "4:3" => "4:3",
        Laptop: "3:2" => "3:2",
    }
}

impl AspectRatio {
    /// The pause menu's row.
    pub fn row(self) -> i32 {
        self as i32
    }
}

pengvin_core::bounded!(
    /// The title's gamma, on its own 0 to 30 scale (15 the middle).
    pub struct Gamma(u32) = 15,
    step if step <= 30,
    "a step from 0 to 30",
    slider 0.0 ..= 30.0 by 1.0
);

pengvin_core::bounded!(
    pub struct TreeDistance(i32) = 1,
    level if (1..=10).contains(&level),
    "a distance multiplier from 1 to 10",
    slider 1.0 ..= 10.0 by 1.0
);

impl Gamma {
    /// The title's own value: 0 to 30.
    pub fn title(self) -> u32 {
        self.0
    }
}

pengvin_core::bounded!(
    /// A camera's horizontal field of view at 16:9, in degrees.
    pub struct Fov(u32),
    degrees if (60..=130).contains(&degrees),
    "degrees from 60 to 130",
    slider 60.0 ..= 130.0 by 2.0
);

pengvin_core::bounded!(
    /// The HUD's size, 1.0 its own.
    pub struct HudScale(f32) = 1.0,
    scale if (0.8..=1.5).contains(&scale),
    "a scale from 0.8 to 1.5",
    slider 0.8 ..= 1.5 by 0.05
);

pengvin_core::bounded!(
    /// How far the minimap shows: 1 the nearest, 10 the farthest.
    pub struct MinimapZoom(i32) = 5,
    level if (1..=10).contains(&level),
    "a level from 1 to 10",
    slider 1.0 ..= 10.0 by 1.0
);

menu_choice! {
    /// `display.anti_aliasing`: the title's own anti-aliasing, in its order.
    #[derive(Deserialize)]
    AntiAliasing("display.anti_aliasing", rows) {
        Off: "off" => "Off",
        Taa: "taa" => "TAA",
        Taa2: "taa2" => "TAA 2",
    }
}

impl Display {
    fn neural_controls(&self) -> pengvin_gpu::vk::dlssnr::Controls {
        pengvin_gpu::vk::dlssnr::Controls {
            style: self.neural_style as u32,
            style_grade: self.neural_style_grade,
            grade_acceleration: self.neural_grade_acceleration,
            intensity: self.neural_intensity.get(),
            local_tone: self.neural_local_tone.get(),
            local_structure: self.neural_local_structure.get(),
            automatic_mask: self.neural_automatic_mask,
            skin_linked: self.neural_skin_linked,
            skin_structure: self.neural_skin_structure.get(),
            seed_fixed: self.neural_seed_fixed,
            pre_history: self.neural_pre_history,
            history_f16: self.neural_history_f16,
            history_strength: self.neural_history_strength.get(),
        }
    }

    pub fn can_regenerate(&self) -> bool {
        self.ray_tracing_mode() != RayTracing::Minimal && (self.upscaler != Upscaler::Dlss || self.ray_reconstruction.active().is_none())
    }

    pub fn traces_reflections(&self) -> bool {
        self.ray_tracing_parts_off() & pengvin_gpu::host_rt::parts::Part::Reflections.bit() == 0
    }

    pub fn traces_shadows(&self) -> bool {
        traces_shadows(self.ray_tracing, self.ray_traced())
    }

    pub fn traces_full_reflections(&self) -> bool {
        self.full_reflections && self.traces_reflections()
    }

    pub(crate) fn fsr_presenter(&self) -> pengvin_gpu::settings::FsrPresenter {
        fsr_options(self).0
    }

    pub fn fsr_motion_available(&self) -> bool {
        self.frame_generation == FrameGeneration::Fsr && self.frame_generation_frames.get() == 2 && !self.hdr
    }

    pub fn supports_frame_warp(&self) -> bool {
        let internal = self.frame_generation != FrameGeneration::Fsr
            || self.fsr_presenter().paced(self.frame_generation_frames.get());
        internal && self.fidelityfx().preset().is_some() && !self.neural_rendering
    }

    pub fn conflicts(&self) -> Vec<&'static str> {
        let mut found = Vec::new();
        if self.frame_generation != FrameGeneration::Off
            && self.frame_generation != FrameGeneration::Fsr
            && self.fidelityfx().preset().is_none()
        {
            found.push("Choose FSR, DLSS or XeSS to supply depth and motion vectors.");
        }
        found
    }

    /// FidelityFX's preset when the upscaler is FSR 4 or FSR 3.1.
    pub fn fidelityfx(&self) -> Fsr4 {
        self.upscaler.fidelityfx(self.upscaler_quality)
    }

    /// Ray tracing as the performance HUD names it.
    pub fn ray_tracing_shown(&self) -> (&'static str, &'static str) {
        self.ray_tracing.shown(self.ray_traced())
    }

    pub fn title_gi_off(&self) -> bool {
        self.ray_tracing.disables_gi(self.ray_traced_lighting)
    }

    /// How the performance HUD looks: its opacity, background opacity, size and corner.
    pub fn perf_hud_look(&self) -> pengvin_gpu::hud::Look {
        pengvin_gpu::hud::Look {
            alpha: self.perf_hud_alpha,
            background: self.perf_hud_background,
            scale: self.perf_hud_scale,
            corner: self.perf_hud_corner,
        }
    }

    /// The title's own upscaler's scale: 1.0 when the upscaler is off, whatever display.render_scale says,
    /// so that off renders at the output size with or without PengVIn's page in the pause menu.
    pub fn scaling(&self, menu: bool) -> Scaling {
        let own = match self.upscaler {
            Upscaler::Off => Some(1.0),
            _ => self.render_scale.map(RenderScale::get).or_else(|| menu.then(|| self.upscaler.menu_scale(self.upscaler_quality))),
        };
        Scaling { external: self.fidelityfx().preset(), own }
    }

    pub fn ray_tracing_parts_off(&self) -> u32 {
        parts_off(self.ray_tracing, self.ray_traced())
    }

    /// Custom's parts, in `Part::ALL`'s order.
    fn ray_traced(&self) -> [bool; 3] {
        [self.ray_traced_reflections, self.ray_traced_lighting, self.ray_traced_shadows]
    }

    /// The mode that runs: see `RayTracing::with_parts`.
    pub fn ray_tracing_mode(&self) -> RayTracing {
        self.ray_tracing.with_parts(self.ray_traced())
    }
}

pub fn traces_shadows(mode: RayTracing, on: [bool; 3]) -> bool {
    parts_off(mode, on) & pengvin_gpu::host_rt::parts::Part::Shadows.bit() == 0
}

/// The `host_rt::parts` switched off: Custom leaves out the ones not picked, Minimal leaves out shadows; `on` is in `Part::ALL`'s order.
pub fn parts_off(mode: RayTracing, on: [bool; 3]) -> u32 {
    use pengvin_gpu::host_rt::parts::Part;
    match mode.with_parts(on) {
        RayTracing::Custom => Part::ALL.iter().zip(on).filter(|(_, on)| !on).map(|(part, _)| part.bit()).sum(),
        RayTracing::Minimal => Part::Shadows.bit(),
        RayTracing::On => 0,
    }
}

pengvin_core::section! {
    pub struct Audio / AudioLayer {
        #[help = "Turns off all of the title's sound."]
        pub mute: bool = false,
        #[title = "DualSense Speaker"]
        #[help = "Wired controllers only. When off, sounds play through the main audio output."]
        pub controller_speaker: bool = true,
        #[title = "Speakers"]
        #[help = "Auto uses the default output’s speaker layout and falls back to stereo."]
        pub speakers: pengvin_hle::settings::Speakers = pengvin_hle::settings::Speakers::Auto,
    }
}

pengvin_core::choices!(ControllerIcons {
    ControllerIcons::Auto => "Auto",
    ControllerIcons::Xbox => "Xbox",
    ControllerIcons::PlayStation => "PlayStation",
    ControllerIcons::Nintendo => "Nintendo Switch",
    ControllerIcons::Steam => "Steam Controller",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControllerIcons {
    Auto,
    Xbox,
    #[serde(rename = "playstation")]
    PlayStation,
    Nintendo,
    Steam,
}

impl ControllerIcons {
    pub fn icons(self) -> pengvin_linux::input::icons::Icons {
        use pengvin_linux::input::icons::Icons;
        match self {
            Self::Auto => Icons::Auto,
            Self::Xbox => Icons::Xbox,
            Self::PlayStation => Icons::PlayStation,
            Self::Nintendo => Icons::Nintendo,
            Self::Steam => Icons::Steam,
        }
    }
}

pengvin_core::section! {
    pub struct Input / InputLayer {
        #[title = "Keyboard and Mouse"]
        #[help = "Off leaves controllers only."]
        pub keyboard_mouse: bool = true,
        #[title = "Keyboard Input for Mods"]
        #[help = "Pass keys to the title when keyboard and mouse controls are off."]
        pub keyboard_to_title: bool = false,
        #[title = "Control Layout"]
        pub style: Style = Style::Rdr2,
        #[title = "Key Bindings"]
        pub key_binds: KeyBinds = KeyBinds::BuiltIn,
        #[title = "Walk and Drive in Phone Apps"]
        #[help = "Off uses WASD and the left stick in mods' apps."]
        pub phone_walk: bool = true,
        #[title = "Mark Moment Key"]
        #[help = "A key like Shift+F4 marks a moment for a problem report while you play; off for no key."]
        pub mark_key: pengvin_runtime::hud::Hotkey = pengvin_runtime::hud::Hotkey::default(),
        #[title = "Rotate Phone Key"]
        #[help = "Turns the phone on its side on the home screen and in apps that allow it; off for no key."]
        pub rotate_phone_key: pengvin_runtime::hud::Hotkey = pengvin_runtime::phone::ROTATE_KEY,
        #[title = "Mouse Tuning File"]
        #[help = "Custom curve and dead zone. Unset uses the built-in one."]
        pub mouse_tune: Option<Place> = None,
        #[title = "Mouse Sensitivity"]
        #[help = "Camera turn speed."]
        pub mouse_sensitivity: Sensitivity = Sensitivity::default(),
        #[title = "Aim Sensitivity"]
        #[help = "Turn speed while aiming."]
        pub mouse_aim_sensitivity: Sensitivity = Sensitivity::default(),
        #[title = "Invert Vertical Mouse"]
        #[help = "Moving the mouse up looks down."]
        pub mouse_invert_y: bool = false,
        #[title = "Mouse Capture for Mods"]
        #[help = "Keep the pointer in the window when keyboard and mouse controls are off."]
        pub mouse_capture: bool = false,
        #[help = "DualSense trigger resistance and vibration."]
        pub adaptive_triggers: bool = true,
        #[title = "Trigger Strength"]
        #[help = "Set to 0 to release the DualSense triggers."]
        pub trigger_strength: pengvin_game::pad_effects::TriggerStrength = pengvin_game::pad_effects::TriggerStrength::default(),
        #[title = "Rumble Strength"]
        #[help = "Set to 0 to turn off rumble."]
        pub rumble_strength: pengvin_hle::settings::RumbleStrength = pengvin_hle::settings::RumbleStrength::default(),
        #[title = "Steam Controller HD Haptics"]
        #[help = "Use PengVIn’s rumble strength for detailed grip feedback over USB or the Puck."]
        pub steam_haptics: bool = true,
        #[title = "USB Haptics Strength"]
        #[help = "How strongly a wired DualSense's haptics play."]
        pub haptics_strength: pengvin_game::haptics::HapticsStrength = pengvin_game::haptics::HapticsStrength::default(),
        #[title = "Light Bar Color"]
        #[help = "Follow the title or choose a fixed light bar color."]
        pub light_bar_color: pengvin_game::pad_effects::LightBarColor = pengvin_game::pad_effects::LightBarColor::default(),
        #[title = "Light Bar Level"]
        #[help = "Custom uses the Light Bar Brightness slider."]
        pub light_bar_level: pengvin_game::pad_effects::LightBarLevel = pengvin_game::pad_effects::LightBarLevel::default(),
        #[title = "Light Bar Brightness"]
        #[help = "Dims or turns off the DualSense and DualShock 4 light bar and player LEDs."]
        pub light_bar_brightness: pengvin_game::pad_effects::LightBarBrightness = pengvin_game::pad_effects::LightBarBrightness::default(),
        #[title = "Button Icons"]
        #[help = "Auto shows the buttons of the controller in use."]
        pub controller_icons: ControllerIcons = ControllerIcons::Auto,
        #[title = "Drive with the Left Stick"]
        #[help = "In land vehicles and boats, up accelerates and down brakes."]
        pub drive_with_stick: bool = false,
        #[title = "Background Controller Input"]
        #[help = "Keep the controller active when you switch to another window."]
        pub background_gamepad: bool = false,
        #[title = "Use Switch Button Labels"]
        #[help = "On Nintendo controllers, the button that says A accepts and B goes back. Turn it off if your controller has Xbox letters."]
        pub nintendo_by_label: bool = true,
    }
    sections {
        pub buttons: Buttons,
    }
}

pengvin_core::section! {
    pub struct Buttons / ButtonsLayer {
        #[title = "A"]
        pub a: Button = Button::A,
        #[title = "B"]
        pub b: Button = Button::B,
        #[title = "X"]
        pub x: Button = Button::X,
        #[title = "Y"]
        pub y: Button = Button::Y,
        #[title = "LB"]
        pub lb: Button = Button::Lb,
        #[title = "RB"]
        pub rb: Button = Button::Rb,
        #[title = "LT"]
        pub lt: Button = Button::Lt,
        #[title = "RT"]
        pub rt: Button = Button::Rt,
        #[title = "LS"]
        pub ls: Button = Button::Ls,
        #[title = "RS"]
        pub rs: Button = Button::Rs,
        #[title = "View"]
        pub view: Button = Button::View,
        #[title = "Menu"]
        pub menu: Button = Button::Menu,
        #[title = "D-pad Up"]
        pub up: Button = Button::Up,
        #[title = "D-pad Down"]
        pub down: Button = Button::Down,
        #[title = "D-pad Left"]
        pub left: Button = Button::Left,
        #[title = "D-pad Right"]
        pub right: Button = Button::Right,
    }
}

impl Buttons {
    pub fn pairs(&self) -> [(Button, Button); 16] {
        [
            (Button::A, self.a),
            (Button::B, self.b),
            (Button::X, self.x),
            (Button::Y, self.y),
            (Button::Lb, self.lb),
            (Button::Rb, self.rb),
            (Button::Lt, self.lt),
            (Button::Rt, self.rt),
            (Button::Ls, self.ls),
            (Button::Rs, self.rs),
            (Button::View, self.view),
            (Button::Menu, self.menu),
            (Button::Up, self.up),
            (Button::Down, self.down),
            (Button::Left, self.left),
            (Button::Right, self.right),
        ]
    }
}

pub fn button_pair(key: &str, value: Option<&toml::Value>) -> Option<(Button, Button)> {
    let from = pengvin_core::config::text::<Button>(key.strip_prefix("input.buttons.")?).ok()?;
    let to = value?.clone().try_into::<Button>().ok()?;
    Some((from, to))
}

pub fn button_line(title: &str, to: Button, label: &str) -> String {
    match to {
        Button::Nothing => format!("{title} does nothing."),
        _ => format!("{title} works as {label}."),
    }
}

pengvin_core::section! {
    pub struct Driver / DriverLayer {
        #[title = "Vulkan Driver"]
        #[help = "Auto uses RADV on AMD and picks NVK or the proprietary driver on NVIDIA."]
        pub vulkan: Vulkan = Vulkan::Auto,
        #[title = "Graphics Card"]
        #[help = "The card to play on, as vendor:device in hex, e.g. 1002:744c."]
        pub gpu: Option<Card> = None,
    }
    maps {
        pub env: BTreeMap<EnvName, String>,
    }
}

impl Driver {
    /// Whether the player picked the driver, which then is theirs to try.
    pub fn picked(&self) -> bool {
        self.vulkan != Vulkan::Auto || self.overrides_icd()
    }

    pub fn overrides_icd(&self) -> bool {
        self.env.keys().any(|key| {
            matches!(key.as_str(), "VK_DRIVER_FILES" | "VK_ICD_FILENAMES" | "VK_ADD_DRIVER_FILES")
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vulkan {
    Auto,
    Radv,
    Host,
    Manifest { icd: Place, family: Family },
}

pengvin_core::choices!(open Vulkan {
    Vulkan::Auto => "Auto",
    Vulkan::Radv => "Patched RADV",
    Vulkan::Host => "NVIDIA Driver",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Radv,
    Nvidia,
}

impl Serialize for Vulkan {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Manifest<'a> {
            icd: &'a Place,
            family: Family,
        }
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Radv => serializer.serialize_str("radv"),
            Self::Host => serializer.serialize_str("host"),
            Self::Manifest { icd, family } => Manifest { icd, family: *family }.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Vulkan {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Manifest {
            icd: Place,
            family: Family,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Named(String),
            Manifest(Manifest),
        }
        let expected = "\"auto\", \"radv\", \"host\", or { icd = \"/path/to/icd.json\", family = \"radv\" | \"nvidia\" }";
        let raw = Raw::deserialize(deserializer).ok();
        // An untagged enum's own error only says that no variant matched.
        match raw.ok_or_else(|| serde::de::Error::custom(format!("expected {expected}")))? {
            Raw::Named(name) => match name.as_str() {
                "auto" => Ok(Self::Auto),
                "radv" => Ok(Self::Radv),
                "host" => Ok(Self::Host),
                _ => Err(serde::de::Error::custom(format!("`{name}` is not {expected}"))),
            },
            Raw::Manifest(Manifest { icd, family }) => Ok(Self::Manifest { icd, family }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct EnvName(String);

impl EnvName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for EnvName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        let valid = !name.is_empty()
            && !name.starts_with(|c: char| c.is_ascii_digit())
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if valid {
            Ok(Self(name))
        } else {
            Err(serde::de::Error::custom(format!("`{name}` is not an environment variable's name")))
        }
    }
}

pengvin_core::section! {
    pub struct Run / RunLayer {
        #[title = "Precompile Shaders"]
        #[help = "Builds shaders before play, so the title stutters less."]
        pub precompile: Precompile = Precompile::All,
        #[title = "Shader Cache Size"]
        #[help = "Active shaders stay on disk even above this limit."]
        pub shader_cache: Memory = Memory::from_mib(16384),
        #[title = "Load Cached Shader Objects at Startup"]
        #[help = "Prepare previously used shader objects from stored binaries while the title starts."]
        pub warm_objects: bool = true,
        #[help = "On RDNA 1, spread adjacent descriptor writes across more locks."]
        pub rdna1_spread_slots: bool = true,
        #[help = "Starts with a smaller streaming reserve and expands it during bursts."]
        pub adaptive_stock: bool = true,
        #[help = "On RDNA 1, calculate mesh alignment and capacity in parallel across draws."]
        pub rdna1_parallel_regions: bool = true,
        #[help = "On RDNA 1, test the four child boxes of a ray node without a loop."]
        pub rdna1_box_unroll: bool = true,
        #[help = "On RDNA 1, sort ray hits using unsigned distance keys."]
        pub rdna1_box_keys: bool = true,
        #[help = "On RDNA 1, reuse mesh draw storage while recording a command list."]
        pub rdna1_reuse_batches: bool = true,
        #[help = "On RDNA 1, send only changed mesh constants after the first dispatch in a batch."]
        pub rdna1_stream_pushes: bool = true,
        #[help = "On RDNA 1, store only the mesh attributes read by the pixel shader."]
        pub rdna1_compact_streams: bool = true,
        #[title = "Keep Performance History"]
        #[help = "Save the last 60 seconds on exit. Shift+F3 captures another 30 seconds during play."]
        pub performance_history: bool = false,
        #[title = "Reserved RAM"]
        #[help = "Memory reserved for other applications, e.g. 8G."]
        pub keep_free: Memory = Memory::from_mib(8192),
        #[title = "Reserved RAM While Compiling"]
        #[help = "Memory reserved for other applications while `pengvin shaders compile` runs without the title, e.g. 2G."]
        pub compile_keep_free: Memory = Memory::from_mib(2048),
        #[title = "Swap Limit"]
        #[help = "Maximum swap usage, e.g. 2G."]
        pub swap_max: Memory = Memory::from_mib(2048),
    }
}

menu_choice! {
    /// `display.texture_detail`: how many top levels every streamed texture goes without.
    #[derive(Deserialize)]
    TextureDetail("display.texture_detail", rows) {
        Full: "full" => "100%",
        Half: "half" => "50%",
        Quarter: "quarter" => "25%",
    }
}

impl TextureDetail {
    /// The top levels dropped: 0, 1 or 2; also the menu's row.
    pub fn drop(self) -> u8 {
        self as u8
    }
}

pengvin_core::choices!(HudPlacement {
    HudPlacement::Edges => "Screen Edges",
    HudPlacement::Centered => "Centered",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudPlacement {
    Edges,
    Centered,
}

pengvin_core::choices!(Cutscenes {
    Cutscenes::FullWidth => "Full Width",
    Cutscenes::Original => "Original",
    Cutscenes::Fill => "Fill Screen",
});

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cutscenes {
    #[default]
    FullWidth,
    Original,
    Fill,
}

impl From<Cutscenes> for pengvin_game::ultrawide::CutsceneFrame {
    fn from(cutscenes: Cutscenes) -> Self {
        match cutscenes {
            Cutscenes::FullWidth => Self::FullWidth,
            Cutscenes::Original => Self::Original,
            Cutscenes::Fill => Self::Fill,
        }
    }
}

menu_choice! {
    /// `display.small_objects`: how much larger than the title's own size an object must be to be drawn.
    #[derive(Deserialize)]
    SmallObjects("display.small_objects", rows) {
        Default: "default" => "Default",
        Fewer: "fewer" => "Fewer",
        Fewest: "fewest" => "Fewest",
    }
}

impl SmallObjects {
    /// What the title's own small-object size is multiplied by.
    pub fn scale(self) -> f32 {
        [1.0, 2.0, 4.0][self as usize]
    }
}

menu_choice! {
    /// `display.menu_frame_rate`: the most frames a second the pause, map and settings pages draw.
    #[derive(Deserialize)]
    MenuFrameRate("display.menu_frame_rate", rows) {
        Off: "off" => "Off",
        Sixty: "60" => "60 FPS",
        Thirty: "30" => "30 FPS",
    }
}

impl MenuFrameRate {
    const FPS: [u32; 3] = [0, 60, 30];

    pub fn apply(self) {
        pengvin_gpu::pacing::policy().set_menu_limit(Self::FPS[self as usize]);
    }

    /// What runs now.
    pub fn running() -> Self {
        let fps = pengvin_gpu::pacing::policy().menu_limit();
        Self::at(Self::FPS.iter().position(|&f| f == fps).unwrap_or(0) as i32)
    }
}

menu_choice! {
    /// `display.fog_smoothing`: the title's own fog and smoke, filtered, or filtered and traced for every pixel.
    #[derive(Deserialize)]
    FogSmoothing("display.fog_smoothing", rows) {
        Off: "off" => "Off",
        Filter: "filter" => "Filter",
        Full: "full" => "Full",
    }
}

impl FogSmoothing {
    pub fn apply(self) {
        pengvin_gpu::external::fog::set(self != Self::Off);
        pengvin_gpu::external::every::set(self == Self::Full);
    }

    /// What runs now.
    pub fn running() -> Self {
        match (pengvin_gpu::external::fog::enabled(), pengvin_gpu::external::every::enabled()) {
            (false, _) => Self::Off,
            (true, false) => Self::Filter,
            (true, true) => Self::Full,
        }
    }
}

menu_choice! {
    /// `display.ray_tracing`: every part, the fewest (lighting and shadows left out), or the parts picked one by one.
    RayTracing("display.ray_tracing", rows) {
        On: "on" => "On",
        // Saved as `off`, its name before the rename, so a restored earlier build still reads the config.
        Minimal: "off" => "Minimal",
        Custom: "custom" => "Custom",
    }
}

impl RayTracing {
    /// Minimal is the least there is: Custom with every part off runs as Minimal.
    pub fn with_parts(self, on: [bool; 3]) -> Self {
        if self == Self::Custom && on == [false; 3] { Self::Minimal } else { self }
    }

    pub fn disables_gi(self, lighting: bool) -> bool {
        match self {
            Self::On => false,
            Self::Minimal => true,
            Self::Custom => !lighting,
        }
    }
}

impl RayTracing {
    /// As the performance HUD shows it: the choice, and under Custom the parts that are traced
    /// (`on` is reflections, lighting, shadows).
    pub fn shown(self, on: [bool; 3]) -> (&'static str, &'static str) {
        match self.with_parts(on) {
            Self::On => ("On", ""),
            Self::Minimal => ("Minimal", ""),
            Self::Custom => (
                "Custom",
                match on {
                    [true, true, true] => "Refl \u{b7} Light \u{b7} Shadow",
                    [true, true, false] => "Refl \u{b7} Light",
                    [true, false, true] => "Refl \u{b7} Shadow",
                    [false, true, true] => "Light \u{b7} Shadow",
                    [true, false, false] => "Refl",
                    [false, true, false] => "Light",
                    [false, false, true] => "Shadow",
                    [false, false, false] => "",
                },
            ),
        }
    }
}

/// Also reads the earlier switch, `true` or `false`, as On or Minimal, and `minimal` as Minimal: configs written before
/// Custom, or by hand with the shown name, keep working.
impl<'de> Deserialize<'de> for RayTracing {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Was {
            Switch(bool),
            Named(String),
        }
        match Was::deserialize(d)? {
            Was::Switch(on) => Ok(if on { Self::On } else { Self::Minimal }),
            Was::Named(name) if name == "minimal" => Ok(Self::Minimal),
            Was::Named(name) => Self::NAMES.iter().position(|&v| v == name)
                .map(|index| Self::ALL[index])
                .ok_or_else(|| serde::de::Error::unknown_variant(&name, Self::NAMES)),
        }
    }
}

menu_choice! {
    #[derive(Default, Deserialize)]
    FrameGeneration("display.frame_generation", rows) {
        #[default]
        Off: "off" => "Off",
        Fsr: "fsr" => "FSR",
        Lite: "lite" => "DLSS Lite",
        Full: "full" => "DLSS Full",
        Xefg: "xefg" => "Intel XeFG",
        ApexNr: "apex_nr" => "Apex NR",
    }
}

impl FrameGeneration {
    pub fn dlssg(self) -> dlssg::Mode {
        match self {
            Self::Lite => dlssg::Mode::Lite,
            Self::Full => dlssg::Mode::Full,
            _ => dlssg::Mode::Off,
        }
    }
}

menu_choice! {
    #[derive(Deserialize, clap::ValueEnum)]
    Precompile("run.precompile") {
        Smart: "smart" => "Start with Essential Shaders",
        First: "first" => "Previously Used Shaders",
        All: "all" => "All Shaders",
        Off: "off" => "Off",
    }
}

pengvin_core::text!(Memory, WorldKeys);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    mib: u64,
}

impl Memory {
    pub const fn from_mib(mib: u64) -> Self {
        Self { mib }
    }

    pub const fn mib(self) -> u64 {
        self.mib
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.mib.is_multiple_of(1024) {
            write!(f, "{}G", self.mib / 1024)
        } else {
            write!(f, "{}M", self.mib)
        }
    }
}

impl Serialize for Memory {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Memory {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        let trimmed = text.trim();
        let at = trimmed.find(|c: char| !c.is_ascii_digit()).unwrap_or(trimmed.len());
        let (digits, unit) = trimmed.split_at(at);
        let scale = match unit.trim().to_ascii_uppercase().as_str() {
            "M" | "MB" | "MIB" => Some(1),
            "G" | "GB" | "GIB" => Some(1024),
            _ => None,
        };
        digits
            .parse::<u64>()
            .ok()
            .zip(scale)
            .and_then(|(count, scale)| count.checked_mul(scale))
            .map(Self::from_mib)
            .ok_or_else(|| serde::de::Error::custom(format!("`{text}` is not a size like 8G or 512M")))
    }
}

pengvin_core::section! {
    pub struct Profiling / ProfilingLayer for diagnostics {
        pub sample_hz: SampleHz = SampleHz::default(),
        pub stack_bytes: StackBytes = StackBytes::default(),
        pub expand: Vec<String> = Vec::new(),
        pub gpu: CardDetail = CardDetail::Passes,
        pub ops: bool = false,
        pub deep_every: u32 = 0,
        pub deep_slow_ms: u32 = 0,
        pub bare_every: u32 = 0,
    }
}

pengvin_core::bounded!(
    pub struct StackBytes(u32) = 16384,
    bytes if (512..=61440).contains(&bytes) && bytes.is_multiple_of(8),
    "stack bytes per sample, a multiple of 8 from 512 to 61440"
);

pengvin_core::bounded!(
    pub struct StoreGib(u32),
    gib if (1..=512).contains(&gib),
    "GiB from 1 to 512"
);

pengvin_core::bounded!(
    pub struct SampleHz(u32) = 2000,
    hz if hz <= 20_000,
    "samples a second of each thread, from 0 (none) to 20000"
);

pengvin_core::bounded!(
    pub struct StreamingBudget(u32),
    workers if (1..=8).contains(&workers),
    "streaming workers from 1 to 8"
);

pengvin_core::section! {
    pub struct Dev / DevLayer for diagnostics {
        #[help = "Accept pengvin console commands from your account while the title runs."]
        pub console_socket: bool = false,
        #[help = "Press the backtick key to open the console while playing."]
        pub console_overlay: bool = false,
        #[help = "Run a file of console commands when the title starts."]
        pub console_script: Option<Place> = None,
        #[help = "Assign console commands to letters, digits or F1–F12, e.g. F7=get display.output."]
        pub console_binds: Vec<String> = Vec::new(),
        #[help = "Logs GPU calls that may be stalled. Disable markers to run a benchmark."]
        pub marks: bool = false,
        #[title = "Diagnostics Tab in the Pause Menu"]
        #[help = "The tab holds verbose logging, a diagnostics log and About."]
        pub menu_diagnostics: bool = false,
        #[title = "Pause Menu Verbose Logging"]
        #[help = "Logs each pause menu row as it is built and changed."]
        pub menu_verbose: bool = false,
        #[help = "Which cuts are live: all, none, names split by commas, or cycle:FRAMES. Empty leaves out those that have not run in the title yet."]
        pub cuts: Option<String> = None,
        #[help = "A file that gets a line each time one of our threads starts or ends: time, thread id, class and name."]
        pub threads_log: Option<Place> = None,
        #[help = "Ends the run after this many presented frames. Empty runs until you quit."]
        pub present_limit: Option<NonZeroU64> = None,
        #[help = "Cache decoded textures on disk up to this many GiB. Leave empty to disable."]
        pub decoded_store_gib: Option<StoreGib> = None,
        #[help = "Off: native descriptors where patched RADV maps title memory. Descriptors: indexed always."]
        pub portable: Portable = Portable::Off,
        #[title = "Compute Queues"]
        #[help = "Turning this off can prevent half-second stalls on AMD cards but may lower the frame rate and disable FSR frame generation."]
        pub compute_lanes: bool = true,
        #[title = "Shared Memory on NVIDIA"]
        #[help = "Leaves more video memory free on NVIDIA cards, using more system RAM."]
        pub unified_nvidia: bool = true,
        #[title = "Ray Tracing Cores on NVIDIA"]
        #[help = "Traces rays faster on NVIDIA cards. Needs shared memory."]
        pub rt_cores: bool = true,
        #[help = "Runs the title's own shader code on the card where the driver supports it. Off translates every shader."]
        pub recoded_shaders: bool = true,
        #[help = "Stops the title's watchdog ending the run after 30 s with no frame or a 300 s old heartbeat (the retail build only)."]
        pub hold_watchdog: bool = false,
        #[title = "Small Light Visibility"]
        #[help = "Keeps tiny lights visible when they are not blocked."]
        pub small_light_occlusion: bool = false,
        #[title = "Disable PS5 Pro Lighting Fixes"]
        #[help = "Restores the previous rendering for the selected lighting pass."]
        pub parity_off: SkipLighting = SkipLighting::None,
        #[help = "Limit streaming workers during simulation to reduce stutter at the cost of slower texture loading."]
        pub streaming_budget: Option<StreamingBudget> = None,
        #[help = "Uses fast-bcpack to unpack textures with less CPU work."]
        pub fast_bcpack: bool = true,
        #[help = "Include shared memory in core dumps. Large dumps can exhaust the title's memory limit."]
        pub dump_shared: bool = false,
        #[help = "Logs where the player and the camera are and face every 2 s, to find spots for routes."]
        pub fly_where: bool = false,
        #[help = "Where needed skips redundant clears. Fill batches clears. Each range uses a separate barrier for each clear."]
        pub discard_zero: DiscardZero = DiscardZero::default(),
        #[help = "Fills selected textures with 4096 instead of zero to expose reads before writes. Requires Fill or Where needed."]
        pub discard_poison: DiscardPoison = DiscardPoison::None,
        #[help = "Logs what discard clearing zeroed, skipped and poisoned every 1024 frames, and by texture class every 4096."]
        pub discard_tally: bool = false,
        #[help = "Checks at each release that the pager's copies in card memory still hold the title's bytes. The run stops if they cannot go to card memory."]
        pub pager_drift: PagerDrift = PagerDrift::Off,
        #[help = "Values set in a copy of the title's settings.xml for this run, as name=value;name=value. The file itself is untouched."]
        pub title_set: Option<TitleSet> = None,
        #[help = "Records the title's sound to this WAV file (48 kHz, stereo, 16-bit), silences included."]
        pub audio_capture: Option<Place> = None,
        #[help = "Watches this folder for draw filters, counts and shader dump requests."]
        pub draw_probe: Option<Place> = None,
        #[help = "Folder for command recordings from measured benchmark frames."]
        pub frame_work: Option<Place> = None,
        #[help = "Measured frames (1-based). 60,120-129,65s+10 records frame 60, frames 120 to 129 and ten frames after 65 seconds."]
        pub frame_work_at: Option<String> = None,
        #[help = "Save the presentation layers and reference image beside each command recording."]
        pub frame_work_images: bool = false,
        #[help = "Records real frame generation inputs (color, depth, motion vectors, camera) to this .pvfg file for offline A/B replay."]
        pub fg_capture: Option<Place> = None,
        #[help = "Number of real frames to record into dev.fg_capture."]
        pub fg_capture_frames: u32 = 90,
        #[help = "Save PNGs before and after UI composition for this captured frame (1-based, 0 disables)."]
        pub fg_capture_sample: u32 = 0,
        #[help = "Number of prepared frames to skip before dev.fg_capture starts recording."]
        pub fg_capture_skip: u32 = 0,
        #[help = "Wait until the benchmark route enters its measured segment before starting dev.fg_capture."]
        pub fg_capture_on_measured: bool = false,
        #[help = "Records pre-upscale HDR inputs and reference output into this .pvup file for offline A/B upscaler replay."]
        pub upscaler_capture: Option<Place> = None,
        #[help = "Number of frames to record into dev.upscaler_capture."]
        pub upscaler_capture_frames: u32 = 60,
        #[help = "Number of frames to skip before dev.upscaler_capture starts recording."]
        pub upscaler_capture_skip: u32 = 0,
        #[help = "Wait until the benchmark route enters its measured segment before starting dev.upscaler_capture."]
        pub upscaler_capture_on_measured: bool = false,
        #[help = "Keep frame generation active during benchmark present sampling (diagnostic runs)."]
        pub benchmark_allow_fg: bool = false,
    }
    maps {
        pub gpu: BTreeMap<String, bool>,
    }
    sections {
        pub keys: Keys,
        pub script: Script,
        pub rico: Rico,
    }
}

pengvin_core::choices!(PagerDrift {
    PagerDrift::Off => "Off",
    PagerDrift::All => "All",
    PagerDrift::MapData => "map_data only",
});

/// `dev.pager_drift`: off; `all`, every placed chunk hashed when final and at release and its
/// card copy compared with the title's bytes at release; `map_data`, only `map_data` chunks' card
/// copies compared, nothing hashed (a small part of the full check's cost).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PagerDrift {
    #[default]
    Off,
    All,
    MapData,
}

pengvin_core::section! {
    pub struct Keys / KeysLayer {
        #[help = "Keys pressed at set times after launch, as SECONDS[-SECONDS]:KEY, e.g. 3:Enter,4-5:!Down (! is keyboard only)."]
        pub always: Option<KeyScript> = None,
        #[help = "Keys pressed at set times after the title's menu first opens, written as in always. Not with benchmark_flight."]
        pub menu: Option<KeyScript> = None,
        #[help = "Keys timed from when a frame's draws fall in [low, high]: { keys = \"…\", draws = [low, high] }. They replace always."]
        pub world: Option<WorldKeys> = None,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldKeys {
    pub keys: KeyScript,
    pub draws: DrawRange,
}

pengvin_core::section! {
    pub struct Script / ScriptLayer {
        #[help = "What the player does after loading: here, downtown, or a teleport, tour, flight or scene (a file or built-in:NAME)."]
        pub route: Option<Route<Fly>> = None,
        #[help = "Set by pengvin benchmark: starts the benchmark flight at launch. Needs benchmark_session."]
        pub benchmark_flight: Option<Place> = None,
        #[help = "The benchmark session file the launcher writes; it turns on the in-game benchmark."]
        pub benchmark_session: Option<Place> = None,
        #[help = "A geometry probe manifest (JSON); its ledgers are written beside it, at paths no earlier run used."]
        pub geometry_probe: Option<Place> = None,
        #[help = "Makes real collision calls for the probe's volumes. Needs geometry_probe and the flight route its manifest names."]
        pub geometry_probe_verify_candidates: bool = false,
        #[help = "Milliseconds the camera turns at each tour stop; 11300 is one full turn at the default spin_stick. 0 for none."]
        pub spin: u32 = SPIN_TURN_MS,
        #[help = "Milliseconds the camera looks at the ground at each tour stop, before the spin. 0 for none."]
        pub look_down: u32 = 0,
        #[help = "The right stick's value, -1 to 1, that a tour stop spins at; the sign sets the direction."]
        pub spin_stick: SpinStick = SpinStick::default(),
        #[help = "Aims and fires during each tour stop's spin: Steady holds the aim, Random aims on and off."]
        pub aim: Aim = Aim::Off,
        #[help = "A weapon wheel pick at each tour stop, before the spin: x,y from -1 to 1, or cycle for its eight directions."]
        pub weapon_wheel: Option<Wheel> = None,
        #[help = "The title's clock, set once at the first tour stop: an hour or h:m, 24-hour, e.g. 12 or 18:30."]
        pub clock: Option<Clock> = None,
        #[help = "Closes the title when the route ends, finished or lost."]
        pub exit_at_end: bool = false,
        #[help = "The folder a scene route writes its named shots to, as PNG. Empty: shots in the logs folder."]
        pub shots: Option<Place> = None,
    }
}

pub struct Resolved {
    base: Option<Box<SettingsLayer>>,
    pub settings: Settings,
    pub origins: Origins,
    pub file: PathBuf,
    pub found: bool,
    pub profile: Option<String>,
    pub profiles: Vec<String>,
    /// How many keys each layer sets itself: the top of the file (None) and each [profile.NAME].
    pub explicit: BTreeMap<Option<String>, usize>,
}

/// The title of the setting at `key`, as the launcher and the pause menu show it.
pub fn title(key: &str) -> &'static str {
    static TITLES: std::sync::OnceLock<std::collections::HashMap<String, String>> = std::sync::OnceLock::new();
    let titles = TITLES.get_or_init(|| {
        let mut out = Vec::new();
        Settings::default().entries("", &Origins::default(), &mut out);
        out.into_iter().map(|entry| (entry.key, entry.title)).collect()
    });
    titles.get(key).map_or("", String::as_str)
}

impl Resolved {
    pub fn entries(&self) -> Vec<Entry> {
        let mut out = Vec::new();
        self.settings.entries("", &self.origins, &mut out);
        out
    }
}

pub(crate) mod measurement;

struct SetPair {
    key: String,
    value: toml::Value,
    retired: bool,
}

pub struct Flag {
    pub name: String,
    pub layer: SettingsLayer,
    set_pair: Option<SetPair>,
}

pub fn parsed(key: &str, raw: &str) -> Result<toml::Value, String> {
    let mut layer = SettingsLayer::default();
    Settings::set(&mut layer, key, raw)?;
    let mut settings = Settings::default();
    let mut origins = Origins::default();
    settings.apply(&layer, "", &Source::File, &mut origins);
    settings.graphics.validate()?;
    let mut entries = Vec::new();
    settings.entries("", &origins, &mut entries);
    entries
        .into_iter()
        .find(|entry| entry.key == key)
        .and_then(|entry| entry.value)
        .ok_or_else(|| format!("{key}: nothing to write for {raw}"))
}

pub fn binding_file(path: &Path) -> Result<String, String> {
    let meta = path.metadata().map_err(|err| format!("Couldn’t open key bindings: {err}"))?;
    if !meta.is_file() || meta.len() > 1_048_576 {
        return Err("Choose a key bindings file up to 1 MB.".to_owned());
    }
    std::fs::read_to_string(path).map_err(|e| format!("Couldn’t read key bindings: {e}"))
}

pub fn valid_profile(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._-".contains(c))
}

fn edit_value(value: &toml::Value) -> toml_edit::Value {
    match value {
        toml::Value::String(text) => text.as_str().into(),
        toml::Value::Integer(number) => (*number).into(),
        toml::Value::Float(number) => (*number).into(),
        toml::Value::Boolean(flag) => (*flag).into(),
        toml::Value::Datetime(when) => when.to_string().into(),
        toml::Value::Array(items) => toml_edit::Value::Array(items.iter().map(edit_value).collect()),
        toml::Value::Table(table) => {
            let mut inline = toml_edit::InlineTable::new();
            for (name, value) in table {
                inline.insert(name, edit_value(value));
            }
            toml_edit::Value::InlineTable(inline)
        }
    }
}

fn implicit() -> toml_edit::Item {
    let mut table = toml_edit::Table::new();
    table.set_implicit(true);
    toml_edit::Item::Table(table)
}

static OTHER_VERSIONS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn accept_other_versions() {
    OTHER_VERSIONS.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn known_part(table: toml::Table, at: &str, reads: &dyn Fn(toml::Table) -> bool) -> toml::Table {
    let mut known = toml::Table::new();
    for (key, value) in table {
        let alone = |value: toml::Value| reads(toml::Table::from_iter([(key.clone(), value)]));
        if alone(value.clone()) {
            known.insert(key, value);
        } else if let toml::Value::Table(inside) = value {
            let inside = known_part(inside, &format!("{at}{key}."), &|table| alone(toml::Value::Table(table)));
            if alone(toml::Value::Table(inside.clone())) {
                known.insert(key, toml::Value::Table(inside));
            }
        } else {
            tracing::warn!("{at}{key} is not a setting of this version");
        }
    }
    known
}

fn layer_of(text: &str) -> Result<SettingsLayer, String> {
    toml::from_str(text).or_else(|error: toml::de::Error| {
        let Ok(mut table) = toml::from_str::<toml::Table>(text) else {
            return Err(error.to_string());
        };
        let folded = retired::fold_config(&mut table);
        if OTHER_VERSIONS.load(std::sync::atomic::Ordering::Relaxed) {
            table = known_part(table, "", &|table| toml::Value::Table(table).try_into::<SettingsLayer>().is_ok());
        } else if !folded.any {
            return Err(error.to_string());
        }
        folded.warn();
        toml::Value::Table(table).try_into().map_err(|error: toml::de::Error| error.to_string())
    })
}

fn table_at<'a>(
    mut table: &'a mut dyn toml_edit::TableLike,
    tables: &[&str],
    create: bool,
) -> Result<Option<&'a mut dyn toml_edit::TableLike>, String> {
    for name in tables {
        if !table.contains_key(name) {
            if !create {
                return Ok(None);
            }
            table.insert(name, implicit());
            if !table.contains_key(name) {
                table.insert(name, toml_edit::Item::Value(toml_edit::Value::InlineTable(Default::default())));
            }
        }
        table = table
            .get_mut(name)
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("{name} is not a table"))?;
    }
    Ok(Some(table))
}

fn set_in(document: &mut toml_edit::DocumentMut, profile: Option<&str>, key: &str, value: Option<&toml::Value>) -> Result<(), String> {
    let path: Vec<&str> = profile.into_iter().flat_map(|name| ["profile", name]).chain(key.split('.')).collect();
    let (leaf, tables) = path.split_last().ok_or("an empty key")?;
    let Some(table) = table_at(document.as_table_mut(), tables, value.is_some())? else {
        return Ok(());
    };
    match value {
        Some(value) => {
            table.insert(leaf, toml_edit::value(edit_value(value)));
        }
        None => {
            table.remove(leaf);
        }
    }
    Ok(())
}

/// `text` with each key of `changes` set in `profile`'s part (removed for None), every other line as it was.
fn edited(text: &str, profile: Option<&str>, changes: &[(&str, Option<&toml::Value>)]) -> Result<String, String> {
    let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| format!("{error}"))?;
    retired::fold_document(&mut document);
    for (key, value) in changes {
        let redundant = profile.is_none()
            && matches!(*key, "display.vignette" | "display.depth_of_field" | "display.heat_haze")
            && value.and_then(toml::Value::as_bool) == Some(true);
        set_in(&mut document, profile, key, if redundant { None } else { *value })?;
    }
    if changes.iter().any(|(key, _)| *key == "display.upscaler" || *key == "display.frame_generation") {
        let layers = layer_of(&document.to_string())?;
        let mut display = Display::default();
        let mut origins = Origins::default();
        display.apply(&layers.display, "display", &Source::File, &mut origins);
        if let Some(layer) = profile.and_then(|name| layers.profile.get(name)) {
            display.apply(&layer.display, "display", &Source::File, &mut origins);
        }
        if display.fidelityfx().preset().is_none() && display.frame_generation != FrameGeneration::Off {
            set_in(&mut document, profile, "display.frame_generation", Some(&"off".into()))?;
        }
    }
    Ok(document.to_string())
}

fn rewrite(file: &Path, change: impl FnOnce(&str) -> Result<String, String>) -> Result<(), Failure> {
    rewrite_with(file, std::fs::File::lock, change)
}

pub fn try_write(file: &Path, profile: Option<&str>, key: &str, value: Option<&toml::Value>) -> Result<(), Failure> {
    try_write_all(file, profile, &[(key, value)])
}

pub fn try_write_all(file: &Path, profile: Option<&str>, changes: &[(&str, Option<&toml::Value>)]) -> Result<(), Failure> {
    rewrite_with(file, |lock| lock.try_lock().map_err(Into::into), |text| edited(text, profile, changes))
}

fn rewrite_with(
    file: &Path,
    acquire: fn(&std::fs::File) -> std::io::Result<()>,
    change: impl FnOnce(&str) -> Result<String, String>,
) -> Result<(), Failure> {
    let failed = |why: &dyn fmt::Display| Failure::Config(format!("{}: {why}", file.display()));
    let folder = file.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(folder).map_err(|error| failed(&error))?;
    // The launcher and the in-game menu can both write while a run is on: one read-change-replace at a time,
    // held on a file beside the config, since the replace gives the config itself a new inode.
    let mut lock_name = file.file_name().unwrap_or_default().to_os_string();
    lock_name.push(".lock");
    let lock = std::fs::File::create(folder.join(lock_name)).map_err(|error| failed(&error))?;
    match acquire(&lock) {
        Ok(()) => {}
        // A filesystem without locks still takes the write, unlocked, as before the lock.
        Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
            tracing::warn!(file = %file.display(), "config: no file locks here, writing without one");
        }
        Err(error) => return Err(failed(&error)),
    }
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(failed(&error)),
    };
    let new = change(&text).map_err(|why| failed(&why))?;
    let mut temporary = tempfile::NamedTempFile::new_in(folder).map_err(|error| failed(&error))?;
    std::io::Write::write_all(&mut temporary, new.as_bytes()).map_err(|error| failed(&error))?;
    temporary.persist(file).map_err(|error| failed(&error))?;
    Ok(())
}

pub fn repair_line(text: &str) -> Option<(String, String)> {
    if layer_of(text).is_ok() {
        return None;
    }
    let at = toml::from_str::<SettingsLayer>(text).err()?.span()?.start;
    let start = text.get(..at)?.rfind('\n').map_or(0, |i| i + 1);
    let end = text.get(at..)?.find('\n').map_or(text.len(), |i| at + i + 1);
    let line = &text[start..end];
    let key = line.split_once('=')?.0.trim();
    let document = toml_edit::Document::parse(text).ok()?;
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.') {
        return None;
    }
    fn setting_at(table: &toml_edit::Table, at: usize, start: usize, end: usize) -> Option<Vec<&str>> {
        for (name, item) in table {
            if let Some(nested) = item.as_table() {
                if let Some(mut path) = setting_at(nested, at, start, end) {
                    path.insert(0, name);
                    return Some(path);
                }
            } else if let Some(span) = item.span()
                && span.start >= start && span.end <= end
                && (span.contains(&at) || table.key(name).and_then(|key| key.span()).is_some_and(|range| range.contains(&at)))
            {
                return Some(vec![name]);
            }
        }
        None
    }
    let path = setting_at(document.as_table(), at, start, end)?;
    let (profile, parts) = match path.as_slice() {
        ["profile", name, parts @ ..] => (Some(*name), parts),
        parts => (None, parts),
    };
    let key = parts.join(".");
    let mut entries = Vec::new();
    Settings::default().entries("", &Origins::default(), &mut entries);
    let entry = entries.into_iter().find(|entry| entry.key == key)?;
    let label = match profile {
        Some(profile) => format!("{} for profile {profile}", entry.title),
        None => entry.title,
    };
    let mut fixed = text.to_owned();
    fixed.replace_range(start..end, "");
    layer_of(&fixed).ok()?;
    Some((label, fixed))
}

pub fn repair(file: &Path, original: &str) -> Result<PathBuf, Failure> {
    let mut backup = PathBuf::new();
    rewrite(file, |text| {
        if text != original || !file.symlink_metadata().is_ok_and(|meta| meta.is_file()) {
            return Err("Configuration changed. Reload before trying again.".into());
        }
        let (_, fixed) = repair_line(text).ok_or("Could not isolate a single setting.")?;
        backup = backed_up(file, text)?;
        Ok(fixed)
    })?;
    Ok(backup)
}

/// Keeps `text`, what `file` held, beside it before an edit that cannot be undone from the launcher.
fn backed_up(file: &Path, text: &str) -> Result<PathBuf, String> {
    let saved = tempfile::Builder::new().prefix("config-").suffix(".toml.bak")
        .tempfile_in(file.parent().ok_or("Missing configuration folder")?).map_err(|e| e.to_string())?;
    std::io::Write::write_all(&mut saved.as_file(), text.as_bytes()).map_err(|e| e.to_string())?;
    saved.as_file().sync_all().map_err(|e| e.to_string())?;
    Ok(saved.keep().map_err(|e| e.to_string())?.1)
}

pub fn write(file: &Path, profile: Option<&str>, key: &str, value: Option<&toml::Value>) -> Result<(), Failure> {
    write_all(file, profile, &[(key, value)])
}

/// [`write`] for several keys, in one rewrite of the file.
pub fn write_all(file: &Path, profile: Option<&str>, changes: &[(&str, Option<&toml::Value>)]) -> Result<(), Failure> {
    rewrite(file, |text| edited(text, profile, changes))
}

/// Commit the reviewed settings in one locked edit. A new profile takes the current
/// profile's overrides (including its save location), not just the graphics delta.
#[cfg(feature = "launcher")]
pub(crate) fn save_optimized(
    file: &Path,
    original: &str,
    source: Option<&str>,
    new_profile: Option<&str>,
    changes: &[(&str, toml::Value)],
) -> Result<(), Failure> {
    let edits = changes
        .iter()
        .map(|(key, value)| (*key, Some(value)))
        .collect::<Vec<_>>();
    rewrite(file, |text| {
        if text != original {
            return Err("Settings changed. Reopen the optimizer.".into());
        }
        let Some(name) = new_profile else {
            return edited(text, source, &edits);
        };
        if !valid_profile(name) || name == "default" {
            return Err(
                "Use a profile name with lowercase letters, digits, dots, dashes or underscores."
                    .into(),
            );
        }
        let mut document = text
            .parse::<toml_edit::DocumentMut>()
            .map_err(|why| why.to_string())?;
        let profiles =
            table_at(document.as_table_mut(), &["profile"], true)?.expect("created profile table");
        if profiles.contains_key(name) {
            return Err("Choose an unused profile name.".into());
        }
        let copy = match source {
            Some(from) => profiles
                .get(from)
                .ok_or("The source profile no longer exists.")?
                .clone(),
            None => toml_edit::Item::Table(toml_edit::Table::new()),
        };
        profiles.insert(name, copy);
        edited(&document.to_string(), Some(name), &edits)
    })
}

/// Writes each of `changes` that `profile`'s part of `file` (the top for None) does not set yet, all under one
/// lock, and gives the keys it wrote. A key the part sets keeps the file's value.
pub fn write_missing(file: &Path, profile: Option<&str>, changes: &[(&str, &toml::Value)]) -> Result<Vec<String>, Failure> {
    let mut wrote = Vec::new();
    rewrite(file, |text| {
        let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| format!("{error}"))?;
        retired::fold_document(&mut document);
        for (key, value) in changes {
            if !set_already(&document, profile, key) {
                set_in(&mut document, profile, key, Some(value))?;
                wrote.push((*key).to_owned());
            }
        }
        Ok(if wrote.is_empty() { text.to_owned() } else { document.to_string() })
    })?;
    Ok(wrote)
}

/// Whether `profile`'s part of `document` (the top for None) holds `key`.
fn set_already(document: &toml_edit::DocumentMut, profile: Option<&str>, key: &str) -> bool {
    let path: Vec<&str> = profile.into_iter().flat_map(|name| ["profile", name]).chain(key.split('.')).collect();
    let Some((leaf, tables)) = path.split_last() else {
        return false;
    };
    let mut table: &dyn toml_edit::TableLike = document.as_table();
    for name in tables {
        match table.get(name).and_then(toml_edit::Item::as_table_like) {
            Some(inner) => table = inner,
            None => return false,
        }
    }
    table.contains_key(leaf)
}

/// Where the in-game menu writes a change: the file and the profile the run read, and the keys a `--set`
/// gave, which win over the file on the next launch too.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Written {
    pub file: PathBuf,
    pub profile: Option<String>,
    pub pinned: Vec<String>,
}

impl Resolved {
    /// The [`Written`] for this run, with the keys a `--set` gave.
    pub fn written(&self) -> Written {
        Written {
            // The title process may run from another folder than the one a relative --config was given in.
            file: std::path::absolute(&self.file).unwrap_or_else(|_| self.file.clone()),
            profile: self.profile.clone(),
            pinned: self.entries().into_iter().filter(|entry| matches!(entry.source, Source::Flag(_))).map(|entry| entry.key).collect(),
        }
    }
}

static WRITTEN: std::sync::OnceLock<Written> = std::sync::OnceLock::new();

pub fn install_written(written: Written) {
    let _ = WRITTEN.set(written);
}

/// The run's [`Written`]: None in a process no run started, where nothing is written back.
pub fn written() -> Option<&'static Written> {
    WRITTEN.get()
}

/// Retired pre-native-loader mod preferences read from the raw config file/profile for
/// one-time migration into `.pengvin/state.toml` and Villain Wear's data folder.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LegacyModPrefs {
    pub villain_wear: Option<bool>,
    pub cheat_menu: Option<bool>,
    pub villain_wear_dir: Option<PathBuf>,
    pub config_found: bool,
}

impl LegacyModPrefs {
    pub fn has_any(&self) -> bool {
        self.villain_wear.is_some()
            || self.cheat_menu.is_some()
            || self.villain_wear_dir.is_some()
    }
}

/// Reads retired mod keys (`title.villain_wear`, `title.villain_wear_dir`, `title.mod_menu`,
/// `dev.mod_menu`) from `file` (and `profile` when active) before they are folded away.
pub fn legacy_mod_prefs(file: &Path, profile: Option<&str>) -> LegacyModPrefs {
    let Ok(raw) = std::fs::read_to_string(file) else {
        return LegacyModPrefs::default();
    };
    let mut prefs = LegacyModPrefs {
        config_found: true,
        ..LegacyModPrefs::default()
    };
    let Ok(table) = toml::from_str::<toml::Table>(&raw) else {
        return prefs;
    };
    apply_legacy_mod_table(&table, &mut prefs);
    if let Some(name) = profile
        && let Some(prof) = table
            .get("profile")
            .and_then(toml::Value::as_table)
            .and_then(|profiles| profiles.get(name))
            .and_then(toml::Value::as_table)
    {
        apply_legacy_mod_table(prof, &mut prefs);
    }
    prefs
}

fn expand_legacy_path(raw: &str) -> PathBuf {
    if raw == "~" {
        paths::home()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        paths::home().join(rest)
    } else {
        PathBuf::from(raw)
    }
}

fn apply_legacy_mod_table(table: &toml::Table, out: &mut LegacyModPrefs) {
    if let Some(dev) = table.get("dev").and_then(toml::Value::as_table)
        && let Some(val) = dev.get("mod_menu")
    {
        match val {
            toml::Value::Boolean(b) => out.cheat_menu = Some(*b),
            toml::Value::String(s) if !s.trim().is_empty() => out.cheat_menu = Some(true),
            _ => {}
        }
    }
    if let Some(title) = table.get("title").and_then(toml::Value::as_table) {
        if let Some(val) = title.get("mod_menu") {
            match val {
                toml::Value::Boolean(b) => out.cheat_menu = Some(*b),
                toml::Value::String(s) if !s.trim().is_empty() => out.cheat_menu = Some(true),
                _ => {}
            }
        }
        if let Some(val) = title.get("villain_wear") {
            match val {
                toml::Value::Boolean(b) => out.villain_wear = Some(*b),
                toml::Value::String(s) if !s.trim().is_empty() => {
                    out.villain_wear = Some(true);
                    out.villain_wear_dir = Some(expand_legacy_path(s.trim()));
                }
                _ => {}
            }
        }
        if let Some(val) = title.get("villain_wear_dir").and_then(toml::Value::as_str)
            && !val.trim().is_empty()
        {
            out.villain_wear_dir = Some(expand_legacy_path(val.trim()));
            if out.villain_wear.is_none() {
                out.villain_wear = Some(true);
            }
        }
    }
}

pub fn saves_folder(picked: &Path) -> Option<PathBuf> {
    let title = |dir: &Path| {
        dir.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.len() == 8 && name.bytes().all(|b| b.is_ascii_hexdigit()))
            && (dir.join("saves").is_dir() || dir.join("storage").is_dir())
    };
    if std::fs::read_dir(picked).into_iter().flatten().flatten().any(|entry| title(&entry.path())) {
        return None;
    }
    picked.ancestors().take(5).find(|dir| title(dir)).and_then(Path::parent).map(Path::to_owned)
}

/// Where a profile made with its own saves keeps them, apart from every other profile's.
pub fn profile_saves(name: &str) -> PathBuf {
    paths::data_home().join("profiles").join(name).join("saves")
}

/// Adds profile `name` to `file`. With `saves`, a profile that is new gets them as its `paths.saves`, so its saves
/// (and the in-game settings kept beside them) are its own; a profile already there keeps what it has.
pub fn add_profile(file: &Path, name: &str, saves: Option<&Path>) -> Result<(), Failure> {
    if !valid_profile(name) || name == "default" {
        return Err(Failure::Config(format!(
            "{name}: a profile name is lowercase letters, digits, '.', '-' or '_'"
        )));
    }
    rewrite(file, |text| with_profile(text, name, saves))
}

fn with_profile(text: &str, name: &str, saves: Option<&Path>) -> Result<String, String> {
    let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| format!("{error}"))?;
    let profiles = document
        .entry("profile")
        .or_insert_with(implicit)
        .as_table_mut()
        .ok_or("profile is not a table")?;
    if profiles.contains_key(name) {
        return Ok(document.to_string());
    }
    profiles.insert(name, toml_edit::Item::Table(toml_edit::Table::new()));
    match saves {
        Some(saves) => edited(&document.to_string(), Some(name), &[("paths.saves", Some(&toml::Value::String(saves.display().to_string())))]),
        None => Ok(document.to_string()),
    }
}

/// Takes profile `name` out of `file`, and gives the backup made of the file first. Only its settings go: its saves
/// stay on disk, and a profile made again under the same name with its own saves finds them.
#[cfg(feature = "launcher")]
pub fn remove_profile(file: &Path, name: &str) -> Result<PathBuf, Failure> {
    let mut backup = PathBuf::new();
    rewrite(file, |text| {
        let without = without_profile(text, name)?;
        backup = backed_up(file, text)?;
        Ok(without)
    })?;
    Ok(backup)
}

#[cfg(feature = "launcher")]
fn without_profile(text: &str, name: &str) -> Result<String, String> {
    let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| format!("{error}"))?;
    document
        .get_mut("profile")
        .and_then(toml_edit::Item::as_table_like_mut)
        .and_then(|profiles| profiles.remove(name))
        .ok_or_else(|| format!("no profile {name}"))?;
    Ok(document.to_string())
}

impl Flag {
    /// One run with no mods, built-in ones included: no `title.mods`, over the file and any profile.
    pub fn without_mods() -> Self {
        let mut layer = SettingsLayer::default();
        layer.title.mods = Some(None);
        Self::new("Play without mods", layer)
    }

    pub fn new(name: impl Into<String>, layer: SettingsLayer) -> Self {
        Self {
            name: name.into(),
            layer,
            set_pair: None,
        }
    }

    pub fn set(pair: &str) -> Result<Self, Failure> {
        let (key, raw) = pair.split_once('=').ok_or_else(|| {
            Failure::Config(format!("--set {pair}: expected KEY=VALUE, like display.output=1920x1080"))
        })?;
        let mut layer = SettingsLayer::default();
        let failed = |why: String| Failure::Config(format!("--set {pair}: {why}"));
        let key = key.trim();
        let value = pengvin_core::config::value::<toml::Value>(raw.trim()).map_err(failed)?;
        let mut part = toml::Table::new();
        retired::Part::set(&mut part, key, value.clone());
        let folded = retired::fold(&mut part, None);
        if folded.any {
            for (key, value) in &folded.set {
                Settings::set(&mut layer, key, &value.to_string()).map_err(failed)?;
            }
        } else {
            Settings::set(&mut layer, key, raw).map_err(failed)?;
        }
        Ok(Self {
            name: "--set".to_owned(),
            layer,
            set_pair: Some(SetPair {
                key: key.to_owned(),
                value,
                retired: folded.any,
            }),
        })
    }
}

fn settings_table(settings: &Settings) -> toml::Table {
    let mut entries = Vec::new();
    settings.entries("", &Origins::default(), &mut entries);
    let mut table = toml::Table::new();
    for entry in entries {
        if let Some(value) = entry.value {
            retired::Part::set(&mut table, &entry.key, value);
        }
    }
    table
}

pub fn resolve(file: Option<&Path>, profile: Option<&str>, flags: &[Flag]) -> Result<Resolved, Failure> {
    resolve_snapshot(file, profile, flags).map(|(resolved, _)| resolved)
}

/// The optimizer must compare against exactly the bytes it used to build its recommendation.
pub(crate) fn resolve_snapshot(file: Option<&Path>, profile: Option<&str>, flags: &[Flag]) -> Result<(Resolved, String), Failure> {
    let path = file.map_or_else(paths::config_file, Path::to_path_buf);
    resolve_at(path, file.is_none(), profile, flags, &[])
}

/// [`resolve`] for the file a run read: a run without one has not written it yet, so missing reads as empty.
pub fn resolve_run(file: &Path, profile: Option<&str>) -> Result<Resolved, Failure> {
    resolve_at(file.to_path_buf(), true, profile, &[], &[]).map(|(resolved, _)| resolved)
}

pub fn preview(file: Option<&Path>, profile: Option<&str>, edits: &[(&str, Option<&toml::Value>)]) -> Result<Resolved, Failure> {
    resolve_at(file.map_or_else(paths::config_file, Path::to_path_buf), file.is_none(), profile, &[], edits)
        .map(|(resolved, _)| resolved)
}

/// Resolves what a fresh empty profile named `name` would inherit from `file` before creating it.
pub(crate) fn preview_new_profile(file: Option<&Path>, name: &str) -> Result<Resolved, Failure> {
    let path = file.map_or_else(paths::config_file, Path::to_path_buf);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && file.is_none() => None,
        Err(error) => return Err(Failure::Config(format!("{}: {error}", path.display()))),
    };
    let found = text.is_some();
    let mut base: SettingsLayer = match &text {
        Some(text) => layer_of(text).map_err(|error| Failure::Config(format!("{}: {error}", path.display())))?,
        None => SettingsLayer::default(),
    };
    let profiles = std::mem::take(&mut base.profile);
    let mut settings = Settings::default();
    let mut origins = Origins::default();
    settings.apply(&base, "", &Source::File, &mut origins);
    settings.apply_defaults(&origins, settings.driver.gpu);
    settings.graphics.validate().map_err(Failure::Config)?;
    Ok(Resolved {
        settings,
        origins,
        file: path,
        found,
        profile: Some(name.to_owned()),
        explicit: std::iter::once((None, Settings::explicit(&base)))
            .chain(profiles.iter().map(|(k, layer)| (Some(k.clone()), Settings::explicit(layer))))
            .collect(),
        base: Some(Box::new(base)),
        profiles: profiles.into_keys().collect(),
    })
}

fn resolve_at(
    path: PathBuf, may_be_missing: bool, profile: Option<&str>, flags: &[Flag], edits: &[(&str, Option<&toml::Value>)],
) -> Result<(Resolved, String), Failure> {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && may_be_missing => None,
        Err(error) => return Err(Failure::Config(format!("{}: {error}", path.display()))),
    };
    let found = text.is_some();
    let text = if edits.is_empty() { text } else {
        Some(edited(text.as_deref().unwrap_or_default(), profile, edits)
            .map_err(|error| Failure::Config(format!("{}: {error}", path.display())))?)
    };
    let mut base: SettingsLayer = match &text {
        Some(text) => layer_of(text).map_err(|error| Failure::Config(format!("{}: {error}", path.display())))?,
        None => SettingsLayer::default(),
    };
    let profiles = std::mem::take(&mut base.profile);
    if let Some((name, _)) = profiles.iter().find(|(_, layer)| !layer.profile.is_empty()) {
        return Err(Failure::Config(format!(
            "{}: [profile.{name}] has profiles of its own; profiles go at the top",
            path.display()
        )));
    }
    let chosen = match profile {
        None => None,
        Some(name) => match profiles.get(name) {
            Some(layer) => Some((name, layer)),
            None if profiles.is_empty() => {
                return Err(Failure::Config(format!("no profile {name}: {} has no [profile.{name}]", path.display())));
            }
            None => {
                let known: Vec<&str> = profiles.keys().map(String::as_str).collect();
                return Err(Failure::Config(format!(
                    "no profile {name}: {} has {}",
                    path.display(),
                    known.join(", ")
                )));
            }
        },
    };
    let mut settings = Settings::default();
    let mut origins = Origins::default();
    settings.apply(&base, "", &Source::File, &mut origins);
    if let Some((name, layer)) = chosen {
        settings.apply(layer, "", &Source::Profile(name.to_owned()), &mut origins);
    }
    let mut i = 0;
    while i < flags.len() {
        if flags[i].set_pair.is_none() {
            settings.apply(&flags[i].layer, "", &Source::Flag(flags[i].name.clone()), &mut origins);
            i += 1;
            continue;
        }
        let start = i;
        while i < flags.len() && flags[i].set_pair.is_some() {
            i += 1;
        }
        let run = &flags[start..i];
        // Deduplicate exact keys within a contiguous --set batch, keeping only the last
        // occurrence so earlier mixed-format flags (e.g. `=fsr` followed by `=false`) cannot
        // be replayed over the later override.
        let mut last_idx = std::collections::HashMap::new();
        for (idx, flag) in run.iter().enumerate() {
            if let Some(pair) = &flag.set_pair {
                last_idx.insert(pair.key.as_str(), idx);
            }
        }
        let dedup: Vec<&Flag> = run
            .iter()
            .enumerate()
            .filter(|(idx, flag)| {
                flag.set_pair
                    .as_ref()
                    .is_none_or(|pair| last_idx.get(pair.key.as_str()) == Some(idx))
            })
            .map(|(_, flag)| flag)
            .collect();
        if !dedup.iter().any(|flag| flag.set_pair.as_ref().is_some_and(|pair| pair.retired)) {
            for flag in dedup {
                settings.apply(&flag.layer, "", &Source::Flag(flag.name.clone()), &mut origins);
            }
            continue;
        }
        let top = settings_table(&settings);
        let mut part = toml::Table::new();
        for flag in &dedup {
            if let Some(pair) = &flag.set_pair {
                retired::Part::set(&mut part, &pair.key, pair.value.clone());
            }
        }
        let folded = retired::fold_cli(&mut part, &top);
        folded.warn();
        let last_retired_idx = dedup
            .iter()
            .rposition(|flag| flag.set_pair.as_ref().is_some_and(|pair| pair.retired))
            .unwrap_or(0);
        for flag in &dedup[..last_retired_idx] {
            if flag.set_pair.as_ref().is_some_and(|pair| !pair.retired) {
                settings.apply(&flag.layer, "", &Source::Flag(flag.name.clone()), &mut origins);
            }
        }
        let mut folded_layer = SettingsLayer::default();
        for (key, value) in &folded.set {
            let failed = |why: String| Failure::Config(format!("--set {key}={value}: {why}"));
            Settings::set(&mut folded_layer, key, &value.to_string()).map_err(failed)?;
        }
        settings.apply(&folded_layer, "", &Source::Flag("--set".to_owned()), &mut origins);
        for flag in &dedup[last_retired_idx + 1..] {
            if flag.set_pair.as_ref().is_some_and(|pair| !pair.retired) {
                settings.apply(&flag.layer, "", &Source::Flag(flag.name.clone()), &mut origins);
            }
        }
    }
    settings.apply_defaults(&origins, settings.driver.gpu);
    settings.graphics.validate().map_err(Failure::Config)?;
    let resolved = Resolved {
        settings,
        origins,
        file: path,
        found,
        profile: chosen.map(|(name, _)| name.to_owned()),
        explicit: std::iter::once((None, Settings::explicit(&base)))
            .chain(profiles.iter().map(|(name, layer)| (Some(name.clone()), Settings::explicit(layer))))
            .collect(),
        base: profile.map(|_| Box::new(base)),
        profiles: profiles.into_keys().collect(),
    };
    Ok((resolved, text.unwrap_or_default()))
}

impl Resolved {
    fn inherited(&self) -> (Settings, Origins) {
        let (mut settings, mut origins) = (Settings::default(), Origins::default());
        if let Some(base) = &self.base {
            settings.apply(base, "", &Source::File, &mut origins);
        }
        (settings, origins)
    }

    pub fn values(&self) -> Values {
        let (mut settings, origins) = self.inherited();
        settings.apply_defaults(&origins, self.settings.driver.gpu);
        let mut inherited = Vec::new();
        settings.entries("", &origins, &mut inherited);
        Values { current: self.entries(), inherited }
    }
}

pub struct Values {
    pub current: Vec<Entry>,
    pub inherited: Vec<Entry>,
}

/// The graphics preset the title picks for `console`.
pub fn console_preset(console: Console) -> pengvin_game::graphics_settings::Preset {
    use pengvin_game::graphics_settings::Preset;
    if console == Console::SeriesS { Preset::SeriesS } else { Preset::SeriesX }
}

/// The graphics preset with none set: Handheld on a handheld's graphics, else [`console_preset`].
pub fn default_preset(console: Console, card: Option<Card>) -> pengvin_game::graphics_settings::Preset {
    use pengvin_game::graphics_settings::Preset;
    let card = card.or_else(|| {
        let gpu = Card::for_defaults(None)?;
        Some(Card { vendor: gpu.vendor, device: gpu.device_id()? })
    });
    if card.is_some_and(|card| pengvin_gpu::vk::host::MenuFacts::handheld(card.vendor, card.device)) {
        Preset::Handheld
    } else {
        console_preset(console)
    }
}

impl Settings {
    pub(crate) fn rt_shadow_passes(&self) -> Passes {
        use pengvin_game::graphics_settings::Quality;
        let g = &self.graphics;
        let preset = Graphics::preset_values(g.preset);
        let enabled = |quality: Option<Quality>| quality.is_some_and(|q| q != Quality::Low);
        Passes {
            local: enabled(g.rt_local_shadows.or(preset.rt_local_shadows)),
            sun: enabled(g.rt_directional_shadows.or(preset.rt_directional_shadows)),
            distant: g.rt_lod_light_shadows.or(preset.rt_lod_light_shadows) == Some(true),
            skip: self.dev.parity_off,
        }
    }

    fn apply_defaults(&mut self, origins: &Origins, gpu: Option<Card>) {
        if matches!(origins.of("graphics.preset"), Source::Default) {
            self.graphics.preset = default_preset(self.title.console, gpu);
        }
        self.apply_gpu_defaults(origins, gpu);
        if self.graphics.rt_directional_shadows.is_none() && self.sharpens_sun_shadows() {
            self.graphics.rt_directional_shadows = Some(pengvin_game::graphics_settings::Quality::High);
        }
        if self.display.output == Some(pengvin_game::resolution::Output::Monitor) {
            self.display.output = None;
        }
    }

    pub(crate) fn apply_gpu_defaults(&mut self, origins: &Origins, card: Option<Card>) {
        use crate::run::driver::AMD;
        use pengvin_gpu::vk::host::{MenuFacts, Rdna};
        let selected = Card::for_defaults(card);
        let card = card.or_else(|| {
            let gpu = selected?;
            Some(Card { vendor: gpu.vendor, device: gpu.device_id()? })
        });
        let rdna2 = card.is_some_and(|card| card.vendor == AMD && MenuFacts::discrete_rdna2(card.device));
        let strix_halo = card.is_some_and(|card| MenuFacts::strix_halo(card.vendor, card.device));
        let tuned = rdna2 || strix_halo || card.is_some_and(|card| MenuFacts::discrete_rdna3(card.vendor, card.device));
        if matches!(origins.of("display.frame_start"), Source::Default) {
            let gpu_timed = card.is_some_and(|card| {
                card.vendor == AMD && MenuFacts::discrete_rdna2(card.device)
                    || MenuFacts::discrete_rdna3(card.vendor, card.device)
                    || strix_halo && selected.is_some_and(|gpu| {
                        matches!(gpu.revision.as_str(), "0xc1" | "0xc3" | "0xc6" | "0xd1")
                    })
            });
            self.display.frame_start = if gpu_timed { FrameStart::GpuTimed } else { FrameStart::default() };
        }
        let threads_default = matches!(origins.of("experiments.recording_threads"), Source::Default);
        let async_default = matches!(origins.of("experiments.recording_async_compute"), Source::Default);
        let rdna4 = card.is_some_and(|c| MenuFacts::resolve(c.vendor, c.device, "").rdna == Rdna::Rdna4);
        if threads_default {
            let eight = (tuned || rdna4) && self.experiments.lighting_first != Switch::On
                && (async_default || !self.experiments.recording_async_compute);
            self.experiments.recording_threads = RecordingThreads(if eight { 8 } else { 5 });
        }
        if async_default {
            self.experiments.recording_async_compute =
                !((tuned || rdna4) && self.experiments.lighting_first != Switch::On && self.experiments.recording_threads.0 >= 6);
        }
        if matches!(origins.of("dev.compute_lanes"), Source::Default) {
            self.dev.compute_lanes =
                rdna4 || self.experiments.recording_async_compute || self.display.frame_generation == FrameGeneration::Fsr;
        }
    }
}

static INSTALLED: Installed<Settings> = Installed::new();

static DECIDED: Installed<Decided> = Installed::new();

pub fn decided() -> &'static Decided {
    DECIDED.get()
}

pub fn get() -> &'static Settings {
    INSTALLED.get()
}

pub(crate) fn selected_gpu() -> Option<Card> {
    INSTALLED.try_get().and_then(|settings| settings.driver.gpu)
}

fn session_settings(s: &Settings) -> (pengvin_runtime::settings::Settings, pengvin_game::settings::Settings, Option<Fly>) {
    let script = &s.dev.script;
    let benchmark_flight = script.benchmark_flight.is_some();
    let route = script
        .benchmark_flight
        .clone()
        .map(|place| Route::Flight(pengvin_runtime::route::Text::File(place)))
        .or_else(|| script.route.clone());
    let (drive, fly) = match route.map(Route::split) {
        Some(Ok(route)) => (Some(route), None),
        Some(Err(fly)) => (None, Some(fly)),
        None => (None, None),
    };
    let amd_fg = (s.display.frame_generation == FrameGeneration::Fsr && s.display.fidelityfx().preset().is_some())
        || (s.live_upscaling() && s.paths.fsr4().join(pengvin_hle::modules::fidelityfx::FRAMEGEN_DLL).is_file());
    let ngx_fg = s.prepare_dlssg() || s.prepare_apex();
    let title = pengvin_game::settings::Settings {
        output: s.display.output,
        fsr4: s.display.fidelityfx(),
        frame_interval: s.display.frame_interval,
        hold_watchdog: s.dev.hold_watchdog,
        separate_ui: amd_fg || ngx_fg || s.prepare_xefg(),
        series_s_ui: matches!(s.graphics.preset, pengvin_game::graphics_settings::Preset::Handheld | pengvin_game::graphics_settings::Preset::SeriesS),
        first_person: s.title.first_person,
    };
    let runtime = pengvin_runtime::settings::Settings {
        frame_generation: amd_fg || ngx_fg || s.prepare_xefg() || s.prepares_ray_regeneration()
            || (s.display.ray_reconstruction != dlss::Reconstruction::Off && s.display.upscaler == Upscaler::Dlss)
            || (s.live_upscaling() && s.paths.dlss().join(dlss::ENGINE).is_file()),
        // A folder with nothing to load keeps the plain run's loader.
        asi: s.title.mods.clone().filter(|root| crate::mods_folder::has_enabled_mods(Some(root))),
        discord: s.discord.status.then(|| pengvin_runtime::presence::Show {
            mission: s.discord.mission,
            location: s.discord.location,
            elapsed: s.discord.elapsed,
            icon: match s.discord.icon {
                DiscordIcon::Pengvin => pengvin_runtime::presence::Icon::Pengvin,
                DiscordIcon::Discord => pengvin_runtime::presence::Icon::Discord,
                DiscordIcon::Custom => pengvin_runtime::presence::Icon::Custom {
                    large: s.discord.custom_icon.clone(),
                    small: s.discord.custom_small_icon.clone(),
                },
            },
        }),
        benchmark_session: script.benchmark_session.clone(),
        script: drive.map(|route| pengvin_runtime::script_hook::Script {
            route,
            benchmark_flight,
            spin: script.spin,
            look_down: script.look_down,
            spin_stick: script.spin_stick,
            aim: script.aim,
            weapon_wheel: script.weapon_wheel,
            clock: script.clock,
            shots: script.shots.clone().map_or_else(|| s.paths.logs.join("shots"), PathBuf::from),
        }),
        geometry_probe: script.geometry_probe.clone(),
        geometry_probe_verify_candidates: script.geometry_probe_verify_candidates,
    };
    (runtime, title, fly)
}

impl Settings {
    pub fn amd_ray_regeneration(&self) -> bool {
        if !self.display.ray_regeneration || !self.display.can_regenerate() {
            return false;
        }
        let gpus = crate::run::driver::gpus();
        crate::run::driver::Driver::choose(self, &gpus).supports_ray_regeneration(self, &gpus)
    }

    pub fn supports_ray_regeneration(&self) -> bool {
        let gpus = crate::run::driver::gpus();
        crate::run::driver::Driver::choose(self, &gpus).supports_ray_regeneration(self, &gpus)
    }

    /// Whether Ray Regeneration is loaded: also while it is off, for the pause menu to turn it on.
    pub fn prepares_ray_regeneration(&self) -> bool {
        self.amd_ray_regeneration()
            || self.title.menu && self.supports_ray_regeneration() && crate::setup::Step::RayRegeneration.installed(self)
    }

    pub fn dlss_files(&self, native: bool) -> dlss::Files {
        let mut files = dlss::Files::new(&self.paths.dlss(), self.display.dlss_preset, self.display.ray_reconstruction);
        files.native = native;
        let gpus = crate::run::driver::gpus();
        files.arithmetic = crate::run::driver::Driver::choose(self, &gpus).dlss_arithmetic(self, &gpus);
        files
    }

    pub fn live_upscaling(&self) -> bool {
        self.title.menu && self.display.fidelityfx().preset().is_some()
    }

    pub fn traces_ultra_lighting(&self) -> bool {
        let quality = self.graphics.global_illumination_quality
            .or(Graphics::preset_values(self.graphics.preset).global_illumination_quality);
        quality == Some(pengvin_game::graphics_settings::Quality::Ultra) && self.display.traces_reflections()
    }

    pub fn regenerates_raw_reflections(&self) -> bool {
        if self.title.menu {
            return self.prepares_ray_regeneration();
        }
        (self.display.traces_full_reflections() || self.traces_ultra_lighting()) && self.amd_ray_regeneration()
    }

    pub fn reconstructs_rays(&self) -> bool {
        self.display.upscaler == Upscaler::Dlss && self.display.ray_reconstruction.active().is_some()
    }

    pub fn sharpens_sun_shadows(&self) -> bool {
        self.display.sharp_sun_shadows
            && self.display.traces_shadows()
            && (self.reconstructs_rays() || self.amd_ray_regeneration())
            && self.graphics.rt_directional_shadows != Some(pengvin_game::graphics_settings::Quality::Low)
    }

    pub fn full_reflections(&self) -> bool {
        self.display.traces_full_reflections()
            || self.reconstructs_rays() && pengvin_gpu::external::raw::FULL_RAYS.on()
    }

    pub fn smooths_reflection_shadows(&self) -> bool {
        self.display.smooth_reflection_shadows && self.display.traces_reflections()
    }

    /// Whether high-resolution reflection shadows have full reflections to be in.
    pub fn can_sharpen_reflection_shadows(&self) -> bool {
        self.display.traces_reflections() && self.full_reflections()
    }

    pub fn sharpens_reflection_shadows(&self) -> bool {
        self.display.sharp_reflection_shadows && self.can_sharpen_reflection_shadows()
    }

    pub fn raw_reflections(&self) -> bool {
        self.reconstructs_rays() || self.regenerates_raw_reflections() || self.live_upscaling() && crate::setup::dlss_models(self, true).iter().any(|model| model.ray())
    }

    pub fn verified_xess(&self) -> bool {
        crate::setup::Step::Xess.installed(self)
    }

    fn prepare_apex(&self) -> bool {
        self.display.frame_generation == FrameGeneration::ApexNr || (self.live_upscaling() && crate::setup::Step::ApexNr.installed(self))
    }

    fn prepare_xefg(&self) -> bool {
        self.display.frame_generation == FrameGeneration::Xefg || (self.live_upscaling() && crate::setup::Step::Xefg.installed(self))
    }

    pub fn prepare_dlssg(&self) -> bool {
        if self.display.frame_generation.dlssg() != dlssg::Mode::Off {
            return true;
        }
        self.live_upscaling() && crate::setup::Step::Dlssg.installed(self)
    }
}

fn fsr_options(display: &Display) -> (pengvin_gpu::settings::FsrPresenter, FsrMotion) {
    use pengvin_gpu::settings::FsrPresenter;
    let motion = if display.fsr_motion_available() { display.fsr_motion } else { FsrMotion::Off };
    let presenter = if display.hud {
        FsrPresenter::PacedOnly
    } else if display.fsr_paced || motion != FsrMotion::Off {
        FsrPresenter::PreferPaced
    } else {
        FsrPresenter::Amd
    };
    (presenter, motion)
}

fn gpu_settings(
    s: &Settings,
    decided: &Decided,
    driver: &crate::run::driver::Driver,
    files: Option<&dlss::Files>,
) -> pengvin_gpu::settings::Settings {
    let (fsr_presenter, fsr_motion) = fsr_options(&s.display);
    let ngx = files.and_then(crate::setup::ngx);
    pengvin_gpu::settings::Settings {
        cache: s.paths.cache.clone(),
        shader_cache_bytes: s.run.shader_cache.mib().saturating_mul(1 << 20),
        splash: s.title.splash,
        vsync: s.display.vsync,
        refresh_slots: s.display.refresh_slots,
        xefg_async: s.display.xefg_async,
        frame_catch_up: s.display.frame_catch_up,
        fsr_frames: (s.display.frame_generation == FrameGeneration::Fsr).then_some(s.display.frame_generation_frames),
        fsr_presenter,
        fsr_graphics_present: s.display.fsr_graphics_present,
        fsr_motion,
        world_mip_bias: s.display.scaling(true).mip_bias(s.display.upscaler, match s.display.output {
            Some(Output::Size(width, height)) => (width, height),
            _ => (3840, 2160),
        }),
        frame_generation_guard: s.display.frame_generation_guard,
        frame_warp: s.display.frame_warp && s.display.supports_frame_warp() && s.input.keyboard_mouse,
        hdr: pengvin_gpu::settings::Hdr {
            on: s.display.hdr,
            peak: s.display.hdr_peak,
            ui_white: s.display.hdr_ui_white,
        },
        present_limit: s.dev.present_limit,
        kept_mb: s.experiments.kept_mb,
        linear_readback: decided.linear_readback.is_on(),
        unified_nvidia: s.dev.unified_nvidia,
        keep_free: s.run.keep_free.mib().saturating_mul(1 << 20),
        rt_cores: s.dev.rt_cores,
        portable: s.dev.portable,
        compute_lanes: s.dev.compute_lanes,
        affinity: s.title.affinity,
        world_draws: s.dev.keys.world.as_ref().map(|world| world.draws),
        card_detail: s.profiling.gpu,
        deep: pengvin_gpu::settings::Deep { bare_every: s.profiling.bare_every, every: s.profiling.deep_every, slow_ms: s.profiling.deep_slow_ms },
        ray_tracing: s.display.ray_tracing_mode() != RayTracing::Minimal,
        ray_tracing_parts_off: s.display.ray_tracing_parts_off(),
        radiance_cache: s.display.radiance_cache,
        fast_lighting: s.title.fast_lighting,
        coarse_shading: s.graphics.coarse_shading.unwrap_or(false),
        load_ray_tracing: true,
        dlss: if s.display.upscaler == Upscaler::Dlss || ngx.is_some()
            || (s.live_upscaling() && [dlss::ENGINE, dlss::LEGACY].iter().any(|name| s.paths.dlss().join(name).is_file()))
        {
            Dlss::M
        } else {
            Dlss::Off
        },
        ngx,
        apex_nr: s.prepare_apex().then(|| dlssg::Asked {
            use_nvxrt: false,
            folder: s.paths.apex_nr(),
            mode: if s.display.frame_generation == FrameGeneration::ApexNr { dlssg::Mode::Apex } else { dlssg::Mode::Off },
            shown: s.display.frame_generation_frames,
        }),
        xefg: s.prepare_xefg().then(|| dlssg::xefg::Asked {
            folder: s.paths.xefg(),
            enabled: s.display.frame_generation == FrameGeneration::Xefg,
            shown: s.display.frame_generation_frames,
        }),
        fg_capture_sample: s.dev.fg_capture_sample,
        fg_capture: s.dev.fg_capture.clone().map(|path| pengvin_gpu::settings::FgCapture {
            path,
            frames: s.dev.fg_capture_frames,
            skip: s.dev.fg_capture_skip,
            on_measured: s.dev.fg_capture_on_measured,
        }),
        upscaler_capture: s.dev.upscaler_capture.clone().map(|path| pengvin_gpu::settings::UpscalerCapture {
            path,
            frames: s.dev.upscaler_capture_frames,
            skip: s.dev.upscaler_capture_skip,
            on_measured: s.dev.upscaler_capture_on_measured,
        }),
        benchmark_allow_fg: s.dev.benchmark_allow_fg,
        dlssg: driver.dlssg_through_nvxrt(s).map(|use_nvxrt| dlssg::Asked {
            use_nvxrt,
            mode: s.display.frame_generation.dlssg(),
            shown: s.display.frame_generation_frames,
            folder: s.paths.dlssg(),
        }),
        frame_start: s.display.frame_start,
        frame_latency: s.display.frame_latency,
        discard: pengvin_gpu::settings::Discard {
            zero: s.dev.discard_zero,
            poison: s.dev.discard_poison.clone(),
            tally: s.dev.discard_tally,
        },
        marks: s.dev.marks,
        fast_shaders: match s.display.fast_shaders {
            FastShaders::Auto => None,
            FastShaders::Set(on) => Some(on),
        },
        recoded_shaders: s.dev.recoded_shaders,
        rdna1_spread_slots: s.run.rdna1_spread_slots,
        rdna1_parallel_regions: s.run.rdna1_parallel_regions,
        rdna1_box_unroll: s.run.rdna1_box_unroll,
        rdna1_box_keys: s.run.rdna1_box_keys,
        rdna1_reuse_batches: s.run.rdna1_reuse_batches,
        rdna1_stream_pushes: s.run.rdna1_stream_pushes,
        rdna1_compact_streams: s.run.rdna1_compact_streams,
        card: s.driver.gpu,
    }
}

pub fn install(settings: &Settings, decided: &Decided) {
    install_title(settings, decided, false);
}

pub(crate) fn switch_host(settings: &Settings, driver: &crate::run::driver::Driver) -> pengvin_core::switch::Host {
    use pengvin_core::switch::Host;
    if driver.is_proprietary_nvidia(settings) {
        Host::Nvidia
    } else if driver.family == Family::Nvidia {
        Host::Nvk
    } else {
        Host::Other
    }
}

pub(crate) fn switched(settings: &Settings, driver: &crate::run::driver::Driver, switch: &pengvin_core::switch::Switch) -> bool {
    settings.dev.gpu.get(switch.name()).copied().unwrap_or_else(|| switch.starts().on(switch_host(settings, driver)))
}

pub fn install_title(settings: &Settings, decided: &Decided, measurement: bool) {
    let s = settings.clone();
    let output = match s.display.output {
        Some(Output::Size(w, h)) => Some((w, h)),
        _ => None,
    };
    pengvin_win32::settings::install(pengvin_win32::settings::Settings {
        fullscreen: s.display.fullscreen,
        monitor: s.display.monitor.clone(),
        window_system: s.display.window_system,
        fixed_output: output.filter(|_| measurement),
        output,
    });
    rico::settings::install(rico::settings::Settings {
        keyboard_mouse: s.input.keyboard_mouse,
        style: s.input.style,
        key_binds: s.input.key_binds.clone(),
        mouse_tune: s.input.mouse_tune.clone(),
        mouse_invert_y: s.input.mouse_invert_y,
        rico: s.dev.rico.clone(),
    });
    let gpus = crate::run::driver::gpus();
    let driver = crate::run::driver::Driver::choose(&s, &gpus);
    let dlss = (s.display.upscaler == Upscaler::Dlss || s.live_upscaling()).then(|| driver.dlss_files(&s, &gpus));
    let gpu = gpu_settings(&s, decided, &driver, dlss.as_ref());
    let (mut runtime, title, fly) = session_settings(&s);
    runtime.frame_generation |= s.live_upscaling() && gpu.ngx.as_ref().is_some_and(|libs| libs.reconstruction);
    pengvin_runtime::settings::install(runtime, title);
    pengvin_game::ultrawide::center_hud(s.display.hud_placement == HudPlacement::Centered);
    pengvin_game::ultrawide::frame_cutscenes(s.display.cutscenes.into());
    for name in pengvin_core::switch::unknown(&s.dev.gpu) {
        tracing::warn!("{}{name} is not in this build", pengvin_core::switch::PREFIX);
    }
    pengvin_core::switch::install(switch_host(&s, &driver), &s.dev.gpu);
    pengvin_gpu::settings::install(gpu);
    pengvin_gpu::vk::dlssnr::configure(
        s.paths.dlssnr(),
        s.display.neural_rendering,
        s.display.neural_model.into(),
        s.display.neural_layers as i32,
        s.display.neural_controls(),
    );
    pengvin_hle::settings::install(pengvin_hle::settings::Settings {
        skip_bink: s.title.skip_bink,
        add_ons: s.title.add_ons,
        #[cfg(not(feature = "launcher"))]
        text_entry: |_| None,
        #[cfg(feature = "launcher")]
        text_entry: crate::gui::ask::from_the_title,
        frame_generation: s.display.frame_generation == FrameGeneration::Fsr && s.display.fidelityfx().preset().is_some(),
        dlss: dlss.filter(|_| s.display.upscaler == Upscaler::Dlss),
        mute: s.audio.mute,
        speakers: s.audio.speakers,
        keyboard_mouse: s.input.keyboard_mouse,
        keyboard_to_title: s.input.keyboard_to_title,
        background_gamepad: s.input.background_gamepad,
        mouse_sensitivity: s.input.mouse_sensitivity,
        mouse_aim_sensitivity: s.input.mouse_aim_sensitivity,
        mouse_capture: s.input.mouse_capture,
        fly,
        fly_where: s.dev.fly_where,
        keys: pengvin_hle::settings::Keys {
            always: s.dev.keys.always.clone(),
            menu: if s.dev.script.benchmark_flight.is_none() {
                s.dev.keys.menu.clone()
            } else {
                None
            },
            world: s.dev.keys.world.as_ref().map(|world| world.keys.clone()),
        },
    });
    pengvin_game::pad_effects::set_adaptive_triggers(s.input.adaptive_triggers);
    pengvin_game::pad_effects::set_trigger_strength(s.input.trigger_strength);
    pengvin_hle::modules::set_rumble_strength(s.input.rumble_strength);
    for (from, to) in s.input.buttons.pairs() {
        rico::pad::layout::set(from, to);
    }
    pengvin_linux::input::steam::grips::set_enabled(s.input.steam_haptics);
    pengvin_game::haptics::set_haptics_strength(s.input.haptics_strength);
    pengvin_game::pad_effects::set_light_bar_color(s.input.light_bar_color);
    pengvin_game::pad_effects::set_light_bar_level(s.input.light_bar_level);
    pengvin_game::pad_effects::set_light_bar_brightness(s.input.light_bar_brightness);
    pengvin_linux::input::set_switch_labels(s.input.nintendo_by_label);
    pengvin_linux::input::icons::set(s.input.controller_icons.icons());
    rico::pad::layout::set_stick_drives(s.input.drive_with_stick);
    pengvin_game::haptics::set_controller_speaker(s.audio.controller_speaker);
    pengvin_gpu::console::set(s.title.console);
    crate::mips::set_texture_detail(s.display.texture_detail.drop());
    pengvin_runtime::hud::start(s.display.perf_hud, crate::pengvin_menu::config::perf_hud_pressed);
    pengvin_runtime::hud::set_mark_key(s.input.mark_key);
    pengvin_runtime::phone::set_walks_in_apps(s.input.phone_walk);
    pengvin_runtime::phone::set_rotate_key(s.input.rotate_phone_key);
    pengvin_gpu::hud::configure(
        s.display.perf_hud_look(),
        s.display.fidelityfx().preset().map_or("off", |preset| preset.name()),
        s.display.ray_tracing_shown(),
        crate::revision::SHORT,
    );
    pengvin_gpu::switch_frame_generation(s.display.frame_generation == FrameGeneration::Fsr);
    pengvin_gpu::vk::framegen::mfg::tune(s.display.mfg_lean.0, s.display.mfg_decisive.0);
    INSTALLED.install(s);
    DECIDED.install(decided.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(text: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let file = dir.path().join("config.toml");
        std::fs::write(&file, text).expect("config.toml written");
        (dir, file)
    }

    fn resolve_text(text: &str, profile: Option<&str>) -> Display {
        resolved(text, profile, &[]).settings.display
    }

    fn resolved(text: &str, profile: Option<&str>, flags: &[Flag]) -> Resolved {
        let (_dir, file) = config(text);
        resolve(Some(&file), profile, flags).expect("the config resolves")
    }

    #[test]
    fn a_file_with_the_old_fsr4_key_reads_as_the_upscaler_and_its_quality() {
        let cases = [
            ("a preset", "[display]\nfsr4 = \"balanced\"\n", None, Upscaler::Fsr4, Fsr4Preset::Balanced),
            ("off is the title's upscaler", "[display]\nfsr4 = \"off\"\n", None, Upscaler::Title, Fsr4Preset::Quality),
            (
                "a profile's off beats the top's preset; one quality serves every upscaler",
                "[display]\nfsr4 = \"balanced\"\n\n[profile.p.display]\nfsr4 = \"off\"\n",
                Some("p"),
                Upscaler::Title,
                Fsr4Preset::Balanced,
            ),
            (
                "a profile's off keeps a quality the profile sets",
                "[display]\nfsr4 = \"balanced\"\n\n[profile.p.display]\nfsr4 = \"off\"\nupscaler_quality = \"performance\"\n",
                Some("p"),
                Upscaler::Title,
                Fsr4Preset::Performance,
            ),
            (
                "a new key the file sets wins",
                "[display]\nfsr4 = \"performance\"\nupscaler = \"fsr3\"\n",
                None,
                Upscaler::Fsr3,
                Fsr4Preset::Performance,
            ),
            ("in a profile", "[profile.p.display]\nfsr4 = \"native\"\n", Some("p"), Upscaler::Fsr4, Fsr4Preset::NativeAA),
        ];
        for (name, text, profile, upscaler, quality) in cases {
            let display = resolved(text, profile, &[]).settings.display;
            assert_eq!((display.upscaler, display.upscaler_quality), (upscaler, quality), "case {name}");
        }
    }

    #[test]
    fn concurrent_writers_cannot_overwrite_each_others_changes() {
        let (_dir, file) = config("[display]\nvsync = true\n");
        let fullscreen = Some(&toml::Value::Boolean(true));
        rewrite(&file, |text| {
            assert!(try_write(&file, None, "display.fullscreen", fullscreen).is_err());
            edited(text, None, &[("display.output", Some(&"1920x1080".into()))])
        }).unwrap();
        write(&file, None, "display.fullscreen", fullscreen).unwrap();
        let display = resolve(Some(&file), None, &[]).unwrap().settings.display;
        assert!(display.fullscreen && display.vsync);
        assert_eq!(display.output, Some(Output::Size(1920, 1080)));
    }

    #[test]
    fn writing_any_key_moves_the_old_fsr4_key_and_keeps_the_other_lines() {
        let text = "# mine\n[display]\nfsr4 = \"balanced\" # FSR\nhdr = true\n\n[profile.p.display]\nfsr4 = \"off\"\n";
        let new = edited(text, None, &[("display.vsync", Some(&toml::Value::Boolean(true)))]).expect("edited");
        assert!(new.starts_with("# mine\n"), "the comment stays: {new}");
        let table: toml::Table = toml::from_str(&new).expect("still TOML");
        let display = table["display"].as_table().expect("a display table");
        assert_eq!(display.get("fsr4"), None, "{new}");
        assert_eq!(display["upscaler"].as_str(), Some("fsr4"), "{new}");
        assert_eq!(display["upscaler_quality"].as_str(), Some("balanced"), "{new}");
        assert_eq!(display["hdr"].as_bool(), Some(true), "{new}");
        assert_eq!(display["vsync"].as_bool(), Some(true), "{new}");
        let profile = table["profile"]["p"]["display"].as_table().expect("the profile's display");
        assert_eq!(profile.get("fsr4"), None, "{new}");
        assert_eq!(profile["upscaler"].as_str(), Some("title"), "a profile's \"off\" still overrides the top: {new}");
        assert_eq!(profile.get("upscaler_quality"), None, "{new}");
        assert_eq!(resolve_text(&new, Some("p")).upscaler, Upscaler::Title, "reads as the fold does: {new}");
        assert!(layer_of(&new).is_ok(), "the file reads without the fold: {new}");
    }

    #[test]
    fn a_new_profile_gets_its_own_saves_and_one_already_there_keeps_its_own() {
        let text = "[paths]\nsaves = \"/main\"\n\n[profile.old.paths]\nsaves = \"/old\"\n";
        let new = with_profile(text, "home", Some(Path::new("/home-saves"))).expect("added");
        let new = with_profile(&new, "old", Some(Path::new("/elsewhere"))).expect("kept");
        let new = with_profile(&new, "shared", None).expect("added");
        let table: toml::Table = toml::from_str(&new).expect("still TOML");
        let saves = |profile: &str| table["profile"][profile].get("paths").and_then(|p| p.get("saves")).and_then(toml::Value::as_str);
        assert_eq!(table["paths"]["saves"].as_str(), Some("/main"), "{new}");
        assert_eq!(saves("home"), Some("/home-saves"), "{new}");
        assert_eq!(saves("old"), Some("/old"), "{new}");
        assert_eq!(saves("shared"), None, "a profile made without its own saves uses the default's: {new}");
    }
}

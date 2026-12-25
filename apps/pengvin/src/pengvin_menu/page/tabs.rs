use super::*;
use super::accept::{ACT_CAPTURE, ACT_LOG_DIAG, benchmark_item};
use super::item::{Source, SectionVec, action_item, bool_item, float_item, graphics_item, int_item, push_item_to_section, section as open_section};
use crate::pengvin_menu::config::draft::{Control, controls::*, ids};
use crate::pengvin_menu::gameplay_fov::{self, Cam};
use pengvin_game::resolution::Upscaler;
use crate::pengvin_menu::{shared, ultrawide};
use crate::settings::{AntiAliasing, AspectRatio, FrameGeneration, RayTracing, SmallObjects, TextureDetail};
use crate::tree_lod;
use pengvin_core::hud::{Corner, Level};
use pengvin_game::pad_effects::{LightBarColor, LightBarLevel};
use pengvin_gpu::settings::FrameStart;
use pengvin_hle::modules::fidelityfx::{self, models::Fsr4Model};
use pengvin_runtime::script_hook::benchmark_availability;
use std::ffi::CStr;

struct Tab {
    id: u32,
    title: u32,
    when: When,
    parts: &'static [Part],
}

enum When {
    Always,
    Mods,
    Diagnostics,
}

enum Part {
    Section { title: u32, order: u32, rows: &'static [Row] },
    Layout(&'static str),
    Group { group: usize, order: u32 },
    Advanced { order: u32 },
    Mods,
    Saves,
}

enum Row {
    Setting(Setting),
    Benchmark,
    Action { title: u32, desc: u32, action: u32 },
    Capture,
    Mark,
    Controls,
    Info { title: u32, desc: u32 },
}

pub(super) struct Setting {
    pub(super) title: Text,
    pub(super) desc: Text,
    pub(super) kind: Kind,
    pub(super) available: fn() -> bool,
    pub(super) lock: Option<fn() -> Option<u32>>,
    pub(super) after: Then,
    pub(super) note: Option<fn() -> Option<String>>,
}

#[derive(Clone, Copy)]
pub(super) enum Text {
    Fixed(u32, &'static CStr),
    Fov(u32),
}

pub(super) enum Kind {
    Toggle(Control<bool>),
    Slider { steps: [f32; 3], percent: bool, value: Control<f32> },
    Rate(Control<pengvin_game::frame_rate::Interval>),
    Choice { first: i32, last: Last, label: Label, map: Map, value: Control<i32> },
}

pub(super) enum Last {
    Labels,
    Fixed(i32),
    Open(fn() -> i32),
    Live(fn() -> i32),
}

pub(super) enum Label {
    Numbers,
    List(&'static [&'static [u8]]),
    Each(fn(usize) -> Option<&'static [u8]>),
}

pub(super) enum Map {
    Index,
    Degrees,
    Upscalers,
    Generations,
}

pub(super) enum Then {
    Nothing,
    Dependents,
    Rebuild,
}

type Words = (u32, &'static CStr);

const WINDOW_MODES: &[&[u8]] = &[b"Fullscreen\0", b"Windowed\0"];
const MULTIPLIERS: &[&[u8]] = &[b"2x\0", b"3x\0", b"4x\0", b"5x\0", b"6x\0"];
const RAY_TRACED_KEYS: [&[&str]; 3] = [&[shared::RAY_TRACED[0]], &[shared::RAY_TRACED[1]], &[shared::RAY_TRACED[2]]];

const fn ray_part<const I: usize>() -> Control<bool> {
    Control { id: ids::SID_RT_REFLECTIONS + I as u32, read: || rt_part_shown(I), write: |on| draft::set_ray_traced(I, on), keys: RAY_TRACED_KEYS[I] }
}

static PLACED: &[Setting] = &[
    list(SID_WIN_MODE, (0x5056_0201, c"Window Mode"), (0x5056_0202, c"Fullscreen or windowed."), WINDOW_MODES),
    list(Control { id: ids::SID_ASPECT_RATIO, read: config::aspect_ratio, write: config::set_aspect_ratio, keys: &[shared::ASPECT_RATIO] }, (0x5056_020f, c"Aspect Ratio"), (0x5056_0210, c"Which output resolutions are listed."), AspectRatio::MENU)
        .then(Then::Dependents).noted(aspect_note),
    choice(Control { id: ids::SID_OUT_RES, read: config::output_res_preset, write: choose_output, keys: &[shared::OUTPUT] }, (0x5056_0203, c"Output Resolution"), (0x5056_0204, c"Size of the final picture."), Last::Live(config::output_res_last), Label::Each(output_label)).noted(output_note),
    rate(SID_FPS_CAP, (0x5056_0205, c"Frame Rate Limit"), (0x5056_0206, c"Move past 240 to uncap gameplay.")).noted(rate_note),
    toggle(SID_VSYNC, (0x5056_0207, c"VSync"), (0x5056_0208, c"Stops tearing. Adds some input lag.")).noted(vsync_note),
    choice(SID_FRAME_START, (0x5056_0329, c"Low Latency"), (0x5056_032a, c"GPU Wait can reduce input lag at the cost of frame rate."), Last::Open(config::frame_start_last), Label::List(FrameStart::MENU)),
    slider(SID_GAMMA, (0x5056_0209, c"Gamma"), (0x5056_020a, c"Midtone brightness. 15 is the middle."), crate::settings::Gamma::STEPS),
    fov(SID_FOV_THIRD_FOOT, Cam::ThirdFoot),
    fov(SID_FOV_THIRD_VEHICLE, Cam::ThirdVehicle),
    fov(SID_FOV_FIRST_FOOT, Cam::FirstFoot),
    fov(SID_FOV_FIRST_VEHICLE, Cam::FirstVehicle),
    percent(SID_HUD, (0x5056_020d, c"HUD and Minimap Size"), (0x5056_020e, c"Resizes the HUD and minimap."), crate::settings::HudScale::STEPS).noted(hud_note),
    choice(SID_MINIMAP_ZOOM, (0x5056_021b, c"Minimap Zoom"), (0x5056_021c, c"Lower values show more of the map. The default is 5."), Last::Fixed(10), Label::Numbers)
        .first(1).when(crate::pengvin_menu::hook::minimap_zoom_available),
    choice(SID_HDR_MODE, (0x5056_0409, c"HDR Output"), (0x5056_040a, c"HDR10 output. Applies on the next launch."), Last::Fixed(shared::HDR_ROWS.len() as i32 - 1), Label::Each(hdr_label)),
    choice(SID_UPS_ACTIVE, (0x5056_0301, c"Upscaler"), (0x5056_0302, c"FSR 4 needs RDNA 2+. Install DLSS or XeSS in Graphics Components."), Last::Open(upscaler_last), Label::Each(upscaler_label))
        .mapped(Map::Upscalers).then(Then::Dependents).noted(upscaler_note),
    choice(SID_UPS_QUAL.showing(draft::quality), (0x5056_0303, c"Upscaler Quality"), (0x5056_0304, c"Lower is faster but blurrier."), Last::Live(draft::quality_last), Label::Each(quality_label))
        .locked(|| (upscaler() == Upscaler::Off as i32).then_some(H_DIS_UPS_OFF)).noted(quality_note),
    toggle(SID_NEURAL_RENDERING, (0x5056_0397, c"DLSSNR-AMD"), (0x5056_0398, c"Refines fine detail at the cost of GPU time."))
        .when(|| draft::neural_rendering() || gpu_caps::neural_gpu()).locked(neural_rendering_lock).then(Then::Rebuild),
    list(SID_NEURAL_MODEL, (0x5056_0901, c"Model"), (0x5056_0902, c"Changes the neural rendering model on the next launch."), crate::settings::NeuralModel::MENU)
        .when(|| draft::neural_rendering() && gpu_caps::neural_gpu() && pengvin_gpu::vk::dlssnr::selectable()).locked(neural_controls_lock),
    list(SID_NEURAL_STYLE, (0x5056_0903, c"Style"), (0x5056_0904, c"Changes the colour and contrast of the picture."), crate::settings::NeuralStyle::MENU)
        .when(neural_controls).locked(neural_controls_lock).then(Then::Rebuild),
    toggle(SID_NEURAL_STYLE_GRADE, (0x5056_0917, c"Style grading"), (0x5056_0918, c"Applies the selected style's colour grade."))
        .when(|| neural_controls() && draft::neural_style() != 0).locked(neural_controls_lock).then(Then::Rebuild),
    toggle(SID_NEURAL_GRADE_ACCELERATION, (0x5056_0919, c"Accelerated grading"), (0x5056_091a, c"Reduces the cost of colour grading."))
        .when(|| neural_controls() && draft::neural_style() != 0 && draft::neural_style_grade()).locked(neural_controls_lock),
    percent(SID_NEURAL_INTENSITY, (0x5056_0905, c"Intensity"), (0x5056_0906, c"Higher values make the effect stronger."), crate::settings::NeuralStrength::STEPS)
        .when(neural_controls).locked(neural_controls_lock),
    percent(SID_NEURAL_LOCAL_TONE, (0x5056_0907, c"Local tone"), (0x5056_0908, c"Adjusts the contrast between nearby light and dark areas."), crate::settings::NeuralStrength::STEPS)
        .when(neural_controls).locked(neural_controls_lock),
    percent(SID_NEURAL_LOCAL_STRUCTURE, (0x5056_0909, c"Local detail"), (0x5056_090a, c"Adjusts the definition of fine textures."), crate::settings::NeuralStrength::STEPS)
        .when(neural_controls).locked(neural_controls_lock),
    toggle(SID_NEURAL_AUTOMATIC_MASK, (0x5056_090b, c"Detect skin"), (0x5056_090c, c"Lets you adjust skin detail separately."))
        .when(neural_controls).locked(neural_controls_lock).then(Then::Rebuild),
    toggle(SID_NEURAL_SKIN_LINKED, (0x5056_090d, c"Match local detail"), (0x5056_090e, c"Keeps skin detail at the same strength as other textures."))
        .when(|| neural_controls() && draft::neural_automatic_mask()).locked(neural_controls_lock).then(Then::Rebuild),
    percent(SID_NEURAL_SKIN_STRUCTURE, (0x5056_090f, c"Skin detail"), (0x5056_0910, c"Lower values soften skin textures."), crate::settings::NeuralStrength::STEPS)
        .when(|| neural_controls() && draft::neural_automatic_mask() && !draft::neural_skin_linked()).locked(neural_controls_lock),
    toggle(SID_NEURAL_SEED_FIXED, (0x5056_0911, c"Fixed noise pattern"), (0x5056_0912, c"Keeps the grain pattern steady across frames."))
        .when(neural_controls).locked(neural_controls_lock),
    toggle(SID_NEURAL_PRE_HISTORY, (0x5056_0913, c"Input history"), (0x5056_0914, c"Uses previous frames to stabilise detail."))
        .when(neural_controls).locked(neural_controls_lock),
    toggle(SID_NEURAL_HISTORY_F16, (0x5056_091b, c"16-bit history"), (0x5056_091c, c"Uses less video memory for previous frames."))
        .when(neural_controls).locked(neural_controls_lock),
    percent(SID_NEURAL_HISTORY_STRENGTH, (0x5056_0915, c"Frame blending"), (0x5056_0916, c"Higher values reduce flicker but can leave trails in motion."), crate::settings::NeuralHistory::STEPS)
        .when(neural_controls).locked(neural_controls_lock),
    list(SID_FSR4_MODEL, (0x5056_0309, c"FSR 4 Model"), (0x5056_030a, c"Auto uses AMD's choice for this card."), Fsr4Model::MENU)
        .when(|| fidelityfx::models::hooked() || fidelityfx::serving()).locked(|| (upscaler() != Upscaler::Fsr4 as i32).then_some(H_DIS_NEED_FSR4)),
    percent(SID_SHARPNESS, (0x5056_0307, c"FSR Sharpness"), (0x5056_0308, c"Higher is crisper. Too high adds halos."), pengvin_hle::settings::FsrSharpness::STEPS)
        .locked(|| (upscaler() != Upscaler::Fsr4 as i32 && upscaler() != Upscaler::Fsr3 as i32).then_some(H_DIS_NEED_FSR)),
    choice(SID_DLSS_PRESET, (0x5056_0305, c"DLSS Model Preset"), (0x5056_0306, c"M/L: sharpest, slowest. K: balanced. J: less ghosting, more flicker. E/F: fastest, softest."), Last::Open(config::dlss_last), Label::Each(dlss_label))
        .when(|| compact_choices().upscalers.contains(&Upscaler::Dlss) && config::dlss_last() > 0)
        .locked(|| (upscaler() != Upscaler::Dlss as i32).then_some(H_DIS_NEED_DLSS_ACTIVE)),
    list(SID_TAA.showing(|| config::title_taa(draft::taa_mode(), upscaler())), (0x5056_0401, c"Anti-Aliasing"), (0x5056_0402, c"Reduces shimmering along edges."), AntiAliasing::MENU)
        .locked(|| (upscaler() != Upscaler::Off as i32).then_some(H_DIS_UPS_ACTIVE_AA)),
    choice(SID_FG_BACKEND.showing(draft::generation), (0x5056_0323, c"Frame Generation"), (0x5056_0324, c"Lite needs less GPU time than Full."), Last::Open(generation_last), Label::Each(generation_label))
        .mapped(Map::Generations).locked(|| (!config::supports_generation(upscaler())).then_some(H_DIS_FRAME_GEN))
        .then(Then::Dependents).noted(generation_note),
    choice(SID_FG_MODE.showing(draft::multiplier), (0x5056_0321, c"Multiplier"), (0x5056_0322, c"Shown frames per rendered frame. FSR: 2x only."), Last::Live(|| draft::multiplier_top(draft::generation())), Label::List(MULTIPLIERS))
        .locked(multiplier_lock).noted(generation_note),
    toggle(SID_XEFG_ASYNC, (0x5056_046f, c"XeFG Async Compute"), (0x5056_0470, c"Can raise the frame rate when the graphics card is the limit."))
        .when(|| crate::settings::get().dev.compute_lanes)
        .locked(|| (draft::generation() != FrameGeneration::Xefg as i32).then_some(H_DIS_NEED_XEFG)),
    toggle(SID_FRAME_CATCH_UP, (0x5056_0477, c"Late-Frame Catch-Up"), (0x5056_0478, c"Shows late generated frames sooner, which can make motion less even."))
        .locked(|| (draft::generation() == FrameGeneration::Off as i32).then_some(H_DIS_FG_OFF)),
    toggle(SID_REFRESH_SLOTS, (0x5056_046b, c"Refresh-Slot Pacing"), (0x5056_046c, c"Spaces generated frames across display refreshes.")),
    list(SID_RAY_TRACING.showing(ray_tracing_shown), (0x5056_0430, c"Ray Tracing"), (0x5056_0431, c"Minimal turns off most ray-traced effects and can make rooms very dark."), RayTracing::MENU)
        .locked(|| (!pengvin_gpu::host_rt::ray_tracing_loaded()).then_some(H_DIS_RT_NOT_LOADED)).then(Then::Dependents),
    toggle(ray_part::<0>(), (0x5056_0432, c"Ray-Traced Reflections"), (0x5056_0433, c"Reflections in glass, water and shiny surfaces."))
        .locked(rt_part_lock),
    toggle(ray_part::<1>(), (0x5056_0434, c"Ray-Traced Lighting"), (0x5056_0435, c"Light bouncing off nearby surfaces."))
        .locked(rt_part_lock),
    toggle(ray_part::<2>(), (0x5056_0436, c"Ray-Traced Shadows"), (0x5056_0437, c"Ray-traced shadows from the sun and lights."))
        .locked(rt_part_lock),
    list(SID_TEX_DETAIL, (0x5056_0407, c"Texture Detail"), (0x5056_0408, c"Lower settings use less video memory."), TextureDetail::MENU),
    percent(SID_LOD, (0x5056_0419, c"Level of Detail"), (0x5056_041A, c"How far buildings and objects keep their detailed models. Lower values improve performance and use less video memory."), config::LOD_STEPS),
    percent(SID_GRASS, (0x5056_043a, c"Grass Detail Distance"), (0x5056_043b, c"How far away grass is drawn in detail."), config::GRASS_STEPS),
    slider(SID_TREE_LOD, (0x5056_041D, c"Tree Detail Distance"), (0x5056_041E, c"Higher values keep distant trees detailed for longer."), crate::settings::TreeDistance::STEPS)
        .when(tree_lod::available),
    list(SID_SMALL_OBJECTS, (0x5056_043c, c"Small Objects"), (0x5056_043d, c"Fewer and Fewest leave out more small objects."), SmallObjects::MENU),
    toggle(SID_MBLUR, (0x5056_0403, c"Motion Blur"), (0x5056_0404, c"Blurs fast movement of the camera and of objects.")).then(Then::Dependents),
    percent(SID_MBLUR_SCALE, (0x5056_0405, c"Motion Blur Strength"), (0x5056_0406, c"How much fast movement blurs."), config::BLUR_SCALE_STEPS)
        .locked(|| (!draft::motion_blur()).then_some(H_DIS_NEED_MBLUR)),
    toggle(SID_VIGNETTE, (0x5056_0415, c"Vignette"), (0x5056_0416, c"Also controls the screen colour gradient.")),
    toggle(SID_COLOUR_FILTER, (0x5056_046d, c"Colour Filter"), (0x5056_046e, c"Removes the warm yellow-green tint.")),
    toggle(SID_DOF, (0x5056_0417, c"Depth of Field"), (0x5056_0418, c"Blurs objects outside the camera's focus.")).noted(dof_note),
    toggle(SID_HEAT_HAZE, (0x5056_041B, c"Heat Haze"), (0x5056_041C, c"Controls the atmospheric distortion caused by hot air.")).when(crate::heat_haze::available),
    toggle(SID_SHOW_ADVANCED, (0x5056_043e, c"Show Advanced"), (0x5056_043f, c"Shows all graphics settings, grouped by category.")).then(Then::Rebuild),
    toggle(SID_PHONE_WALK, (0x5056_0484, c"Walk and Drive in Phone Apps"), (0x5056_0485, c"Off uses WASD and the left stick in mods' apps.")),
    percent(SID_MOUSE_SENSITIVITY, (0x5056_0467, c"Mouse Sensitivity"), (0x5056_0468, c"Camera turn speed. Applies on the next launch."), config::SENSITIVITY_STEPS),
    percent(SID_AIM_SENSITIVITY, (0x5056_0469, c"Aim Sensitivity"), (0x5056_046a, c"Turn speed while aiming. Applies on the next launch."), config::SENSITIVITY_STEPS),
    toggle(SID_ADAPTIVE_TRIGGERS, (0x5056_0461, c"Adaptive Triggers"), (0x5056_0462, c"DualSense trigger resistance and vibration.")).then(Then::Dependents),
    slider(SID_TRIGGER_STRENGTH, (0x5056_0471, c"Trigger Strength"), (0x5056_0472, c"Set to 0 to release the DualSense triggers."), pengvin_game::pad_effects::TriggerStrength::STEPS)
        .locked(|| (!draft::adaptive_triggers()).then_some(0)),
    slider(SID_RUMBLE_STRENGTH, (0x5056_0473, c"Rumble Strength"), (0x5056_0474, c"Set to 0 to turn off rumble."), pengvin_hle::settings::RumbleStrength::STEPS),
    slider(SID_HAPTICS_STRENGTH, (0x5056_0475, c"USB Haptics Strength"), (0x5056_0476, c"How strongly a wired DualSense's haptics play."), pengvin_game::haptics::HapticsStrength::STEPS),
    toggle(SID_CONTROLLER_SPEAKER, (0x5056_0463, c"DualSense Speaker"), (0x5056_0464, c"Route controller audio to the DualSense speaker (wired only). Off sends it to the main audio output.")),
    choice(SID_LIGHT_BAR_COLOR, (0x5056_0480, c"Light Bar Color"), (0x5056_0481, c"Follow the title or choose a fixed light bar color."), Last::Fixed(LightBarColor::ALL.len() as i32 - 1), Label::Each(color_label)),
    choice(SID_LIGHT_BAR_LEVEL, (0x5056_0482, c"Light Bar Level"), (0x5056_0483, c"Custom uses the Light Bar Brightness slider."), Last::Fixed(LightBarLevel::ALL.len() as i32 - 1), Label::Each(level_label))
        .then(Then::Dependents),
    percent(SID_LIGHT_BAR_BRIGHTNESS, (0x5056_0465, c"Light Bar Brightness"), (0x5056_0466, c"Dims or turns off the DualSense and DualShock 4 light bar and player LEDs."), pengvin_game::pad_effects::LightBarBrightness::STEPS)
        .locked(|| (draft::light_bar_level() != LightBarLevel::Custom as i32).then_some(0)),
    list(SID_PERF_HUD, (0x5056_0211, c"Performance Overlay"), (0x5056_0212, c"More detail at each step. F3 cycles."), Level::MENU).then(Then::Dependents),
    list(SID_PERF_CORNER, (0x5056_0213, c"Overlay Corner"), (0x5056_0214, c"Where the overlay sits."), Corner::MENU).locked(overlay_lock),
    percent(SID_PERF_SCALE, (0x5056_0215, c"Overlay Size"), (0x5056_0216, c"Not applied with frame generation."), [0.5, 2.0, 0.1]).locked(overlay_lock),
    percent(SID_PERF_ALPHA.showing(draft::opacity), (0x5056_0217, c"Overlay Opacity"), (0x5056_0218, c"Not applied with frame generation."), [0.1, 1.0, 0.05])
        .locked(overlay_lock),
    percent(SID_PERF_BACKGROUND, (0x5056_0219, c"Overlay Background Opacity"), (0x5056_021a, c"The panel behind the figures. Not applied with frame generation."), [0.0, 1.0, 0.05])
        .locked(panel_lock),
];

static TABS: &[Tab] = &[
    Tab {
        id: TAB_GENERAL_ID,
        title: H_TAB_GENERAL,
        when: When::Always,
        parts: &[
            Part::Section { title: H_SEC_REPORT, order: 120, rows: &[Row::Mark, Row::Controls] },
            Part::Section { title: H_SEC_BENCHMARK, order: 110, rows: &[Row::Benchmark] },
            Part::Layout("General"),
        ],
    },
    Tab { id: TAB_DISPLAY_ID, title: H_TAB_DISPLAY, when: When::Always, parts: &[Part::Layout("Display")] },
    Tab {
        id: TAB_GRAPHICS_ID,
        title: H_TAB_GRAPHICS,
        when: When::Always,
        parts: &[Part::Group { group: 0, order: 110 }, Part::Layout("Graphics"), Part::Advanced { order: 70 }],
    },
    Tab { id: TAB_INPUT_ID, title: H_TAB_INPUT, when: When::Always, parts: &[Part::Layout("Input")] },
    Tab { id: TAB_OVERLAYS_ID, title: H_TAB_OVERLAYS, when: When::Always, parts: &[Part::Layout("Overlays")] },
    Tab { id: save_names::TAB_ID, title: save_names::H_TAB, when: When::Always, parts: &[Part::Saves] },
    Tab { id: TAB_MODS_ID, title: H_TAB_MODS, when: When::Mods, parts: &[Part::Mods] },
    Tab {
        id: TAB_ADVANCED_ID,
        title: H_TAB_ADVANCED,
        when: When::Diagnostics,
        parts: &[
            Part::Section { title: H_SEC_RUNTIME, order: 100, rows: &[
                Row::Setting(toggle(SID_VERBOSE, (0x5056_050d, c"Verbose Event Logging"), (0x5056_050e, c"Records menu events in pengvin-menu.log."))),
                Row::Action { title: H_OPT_DIAG, desc: H_DESC_DIAG, action: ACT_LOG_DIAG },
                Row::Capture,
            ] },
            Part::Section { title: H_SEC_ABOUT, order: 90, rows: &[
                Row::Info { title: H_OPT_ABOUT_VER, desc: H_DESC_ABOUT_VER },
                Row::Info { title: H_OPT_ABOUT_BUILD, desc: H_DESC_ABOUT_BUILD },
                Row::Info { title: H_OPT_ABOUT_TITLE, desc: H_DESC_ABOUT_TITLE },
                Row::Info { title: H_OPT_ABOUT_GPU, desc: H_DESC_ABOUT_GPU },
            ] },
        ],
    },
];

fn always() -> bool {
    true
}

const fn plain(words: Words) -> Text {
    Text::Fixed(words.0, words.1)
}

const fn base(title: Text, desc: Text, kind: Kind) -> Setting {
    Setting { title, desc, kind, available: always, lock: None, after: Then::Nothing, note: None }
}

const fn toggle(value: Control<bool>, title: Words, desc: Words) -> Setting {
    base(plain(title), plain(desc), Kind::Toggle(value))
}

const fn slider(value: Control<f32>, title: Words, desc: Words, steps: [f32; 3]) -> Setting {
    base(plain(title), plain(desc), Kind::Slider { steps, percent: false, value })
}

const fn percent(value: Control<f32>, title: Words, desc: Words, steps: [f32; 3]) -> Setting {
    base(plain(title), plain(desc), Kind::Slider { steps, percent: true, value })
}

const fn rate(value: Control<pengvin_game::frame_rate::Interval>, title: Words, desc: Words) -> Setting {
    base(plain(title), plain(desc), Kind::Rate(value))
}

const fn choice(value: Control<i32>, title: Words, desc: Words, last: Last, label: Label) -> Setting {
    base(plain(title), plain(desc), Kind::Choice { first: 0, last, label, map: Map::Index, value })
}

const fn list(value: Control<i32>, title: Words, desc: Words, labels: &'static [&'static [u8]]) -> Setting {
    choice(value, title, desc, Last::Labels, Label::List(labels))
}

const fn fov(value: Control<i32>, cam: Cam) -> Setting {
    let kind = Kind::Choice {
        first: 0,
        last: Last::Fixed(gameplay_fov::OPTIONS as i32 - 1),
        label: Label::Each(gameplay_fov::stepper_label),
        map: Map::Degrees,
        value,
    };
    base(Text::Fov(gameplay_fov::title_hash(cam)), Text::Fov(gameplay_fov::desc_hash(cam)), kind)
}

impl Setting {
    const fn when(mut self, available: fn() -> bool) -> Self {
        self.available = available;
        self
    }

    const fn locked(mut self, lock: fn() -> Option<u32>) -> Self {
        self.lock = Some(lock);
        self
    }

    const fn then(mut self, after: Then) -> Self {
        self.after = after;
        self
    }

    const fn noted(mut self, note: fn() -> Option<String>) -> Self {
        self.note = Some(note);
        self
    }

    const fn first(mut self, row: i32) -> Self {
        if let Kind::Choice { first, .. } = &mut self.kind {
            *first = row;
        }
        self
    }

    const fn mapped(mut self, by: Map) -> Self {
        if let Kind::Choice { map, .. } = &mut self.kind {
            *map = by;
        }
        self
    }

    pub(super) fn sid(&self) -> u32 {
        self.ids().0
    }

    pub(super) fn keys(&self) -> &'static [&'static str] {
        self.ids().1
    }

    fn ids(&self) -> (u32, &'static [&'static str]) {
        match &self.kind {
            Kind::Toggle(value) => (value.id, value.keys),
            Kind::Slider { value, .. } => (value.id, value.keys),
            Kind::Rate(value) => (value.id, value.keys),
            Kind::Choice { value, .. } => (value.id, value.keys),
        }
    }

    pub(super) fn blocked(&self) -> Option<u32> {
        self.lock.and_then(|lock| lock())
    }

    pub(super) fn follows(&self) -> bool {
        self.lock.is_some() || matches!(self.kind, Kind::Choice { last: Last::Live(_), .. })
    }

    pub(super) fn live_last(&self) -> Option<i32> {
        match self.kind {
            Kind::Choice { last: Last::Live(last), .. } => Some(last()),
            _ => None,
        }
    }

    pub(super) fn last(&self) -> i32 {
        match &self.kind {
            Kind::Choice { last, label, .. } => last.of(label),
            _ => 0,
        }
    }

    pub(super) fn label(&self, at: usize) -> Option<&'static [u8]> {
        match &self.kind {
            Kind::Choice { label, .. } => label.at(at),
            _ => None,
        }
    }

    pub(super) fn relabels(&self) -> bool {
        matches!(self.kind, Kind::Rate(_) | Kind::Slider { percent: true, .. })
    }

    pub(super) fn on(&self) -> Option<bool> {
        match &self.kind {
            Kind::Toggle(value) => Some((value.read)()),
            _ => None,
        }
    }

    pub(super) fn amount(&self) -> Option<f32> {
        match &self.kind {
            Kind::Slider { value, .. } => Some((value.read)()),
            Kind::Rate(value) => Some(value.position()),
            _ => None,
        }
    }

    pub(super) fn row(&self) -> Option<i32> {
        match &self.kind {
            Kind::Choice { map, value, .. } => Some(map.row((value.read)())),
            _ => None,
        }
    }

    pub(super) fn set_on(&self, on: bool) {
        if let Kind::Toggle(value) = &self.kind {
            (value.write)(on);
        }
        graphics::sync_slider(self.sid(), false);
    }

    pub(super) fn set_amount(&self, amount: f32) {
        match &self.kind {
            Kind::Slider { value, .. } => (value.write)(amount),
            Kind::Rate(value) => value.pick(amount),
            _ => {}
        }
        graphics::sync_slider(self.sid(), false);
    }

    pub(super) fn set_row(&self, row: i32) {
        if let Kind::Choice { map, value, .. } = &self.kind {
            (value.write)(map.value(row));
        }
        graphics::sync_slider(self.sid(), false);
    }

    fn control(&'static self) -> *mut u8 {
        let (title, desc, blocked) = (self.title.hash(), self.desc.hash(), self.blocked());
        match self.kind {
            Kind::Toggle(ref value) => bool_item(title, desc, Source::Fixed(self), (value.read)(), blocked),
            Kind::Slider { steps, ref value, .. } => {
                let [min, max, step] = steps;
                float_item(title, desc, Source::Fixed(self), [(value.read)(), min, max, step], blocked)
            }
            Kind::Rate(ref value) => float_item(title, desc, Source::Fixed(self), [value.position(), 0.0, shared::slider_top(), 1.0], blocked),
            Kind::Choice { first, ref value, ref map, .. } => {
                let last = self.last();
                int_item(title, desc, Source::Fixed(self), [map.row((value.read)()).min(last).max(first), first, last, 1], blocked)
            }
        }
    }
}

impl Text {
    pub(super) fn hash(self) -> u32 {
        match self {
            Text::Fixed(hash, _) | Text::Fov(hash) => hash,
        }
    }
}

impl Last {
    fn of(&self, label: &Label) -> i32 {
        match (self, label) {
            (Last::Fixed(last), _) => *last,
            (Last::Open(last) | Last::Live(last), _) => last(),
            (Last::Labels, Label::List(list)) => list.len() as i32 - 1,
            (Last::Labels, _) => 0,
        }
    }
}

impl Label {
    fn at(&self, at: usize) -> Option<&'static [u8]> {
        match *self {
            Label::Numbers => None,
            Label::List(list) => list.get(at).copied(),
            Label::Each(label) => label(at),
        }
    }
}

impl Map {
    fn row(&self, value: i32) -> i32 {
        match self {
            Map::Index => value,
            Map::Degrees => gameplay_fov::index_of_degrees(value.max(0) as u32),
            Map::Upscalers => upscaler_compact_idx(value),
            Map::Generations => fg_backend_compact_idx(value),
        }
    }

    fn value(&self, row: i32) -> i32 {
        match self {
            Map::Index => row,
            Map::Degrees => gameplay_fov::degrees_of_index(row) as i32,
            Map::Upscalers => compact_choices().upscalers.get(row as usize).copied().unwrap_or(Upscaler::Off) as i32,
            Map::Generations => compact_choices().fg_backends.get(row as usize).copied().unwrap_or(0),
        }
    }
}

impl Part {
    fn rows(&self) -> &'static [Row] {
        match *self {
            Part::Section { rows, .. } => rows,
            _ => &[],
        }
    }
}

pub(super) fn settings() -> impl Iterator<Item = &'static Setting> {
    PLACED.iter().chain(TABS.iter().flat_map(|tab| tab.parts).flat_map(Part::rows).filter_map(|row| match row {
        Row::Setting(setting) => Some(setting),
        _ => None,
    }))
}

pub(super) fn section_title(index: usize) -> Option<String> {
    let name = crate::settings::layout::sections().nth(index)?.first()?.section;
    Some(if name == "Title" { "GAME".to_owned() } else { name.to_uppercase() })
}

pub(super) fn find(sid: u32) -> Option<&'static Setting> {
    settings().find(|setting| setting.sid() == sid)
}

pub(super) fn text(hash: u32) -> Option<&'static [u8]> {
    settings().flat_map(|setting| [setting.title, setting.desc]).find_map(|text| match text {
        Text::Fixed(at, text) if at == hash => Some(text.to_bytes_with_nul()),
        _ => None,
    })
}

/// Each tab's id and title: the launcher's groups that have rows here, then Diagnostics when asked for.
pub(super) fn menu_tabs(diagnostics: bool, mods: bool) -> impl Iterator<Item = (u32, u32)> {
    TABS.iter()
        .filter(move |tab| match tab.when {
            When::Always => true,
            When::Mods => mods,
            When::Diagnostics => diagnostics,
        })
        .map(|tab| (tab.id, tab.title))
}

pub(super) unsafe fn fill(base: usize, items: usize, tab: u32) {
    let Some(tab) = TABS.iter().find(|shown| shown.id == tab) else { return };
    for part in tab.parts {
        match *part {
            Part::Section { title: H_SEC_REPORT, .. } if !marker::available() => continue,
            Part::Section { title, order, rows } => {
                let section = unsafe { open_section(base, items, title, order) };
                for row in rows {
                    unsafe { push_row(base, section, row) };
                }
            }
            Part::Layout(group) => unsafe { push_layout(base, items, group) },
            Part::Group { group, order } => unsafe { push_graphics_group(base, items, group, order) },
            Part::Advanced { order } => {
                if draft::advanced_graphics() {
                    for group in 1..GROUPS.len() {
                        unsafe { push_graphics_group(base, items, group, order - group as u32) };
                    }
                }
            }
            Part::Mods => unsafe { super::mods::fill(base, items) },
            Part::Saves => unsafe { fill_saves(base, items) },
        }
    }
}

/// The Saves tab: the playthrough and what to do with it, then Save Game and the playthrough's saves.
unsafe fn fill_saves(base: usize, items: usize) {
    let rows = save_names::rows();
    let last = rows.playthroughs.max(1) as i32 - 1;
    unsafe {
        let pick = open_section(base, items, save_names::H_SEC_PLAYTHROUGH, 100);
        let stuck = (last == 0).then_some(save_names::H_PICK_DESC);
        push_item_to_section(base, pick, int_item(save_names::H_PICK, save_names::H_PICK_DESC, Source::Playthrough, [rows.shown, 0, last, 1], stuck));
        #[cfg(feature = "launcher")]
        push_item_to_section(base, pick, action_item(save_names::H_NEW, save_names::H_NEW_DESC, save_names::ACT_NEW, None));
        #[cfg(feature = "launcher")]
        push_item_to_section(base, pick, action_item(save_names::H_RENAME, save_names::H_RENAME_DESC, save_names::ACT_RENAME, None));
        if rows.startable {
            push_item_to_section(base, pick, action_item(save_names::H_START, save_names::H_START_DESC, save_names::ACT_START, None));
        }
        let saves = open_section(base, items, save_names::H_SEC_SAVES, 90);
        push_item_to_section(base, saves, action_item(save_names::H_SAVE_GAME, save_names::H_SAVE_GAME_DESC, save_names::ACT_SAVE_GAME, None));
        if rows.saves.is_empty() {
            push_item_to_section(base, saves, action_item(save_names::H_EMPTY, save_names::H_EMPTY_DESC, 0, Some(save_names::H_EMPTY_DESC)));
        }
        for (title, desc, action) in rows.saves {
            push_item_to_section(base, saves, action_item(title, desc, action, None));
        }
    }
}

unsafe fn push_row(base: usize, section: *mut SectionVec, row: &'static Row) {
    let item = match *row {
        Row::Setting(ref setting) => {
            if !(setting.available)() {
                return;
            }
            setting.control()
        }
        Row::Benchmark => benchmark_item(benchmark_availability()),
        Row::Action { title, desc, action } => action_item(title, desc, action, None),
        Row::Mark => {
            let title = if marker::marked() { H_DONE_MARK } else { H_OPT_MARK };
            action_item(title, H_DESC_MARK, accept::ACT_MARK, None)
        }
        Row::Controls => {
            let title = if marker::recording() { H_END_CONTROLS } else { H_OPT_CONTROLS };
            action_item(title, H_DESC_CONTROLS, accept::ACT_CONTROLS, None)
        }
        Row::Capture => {
            if !pengvin_gpu::light::available() {
                return;
            }
            let title = if pengvin_gpu::light::capturing() { H_END_CAPTURE } else { H_OPT_CAPTURE };
            action_item(title, H_DESC_CAPTURE, ACT_CAPTURE, None)
        }
        Row::Info { title, desc } => action_item(title, desc, 0, Some(desc)),
    };
    unsafe { push_item_to_section(base, section, item) };
}

unsafe fn push_layout(base: usize, items: usize, group: &str) {
    let mut order = 100;
    for (index, rows) in crate::settings::layout::sections().enumerate().filter(|(_, rows)| rows[0].group == group) {
        let keys: Vec<&str> = rows.iter().filter(|row| row.ui == crate::settings::layout::Ui::Both).map(|row| row.key).collect();
        if keys.is_empty() {
            continue;
        }
        if keys.first() == Some(&shared::NEURAL_RENDERING) && !draft::neural_rendering() && !gpu_caps::neural_gpu() {
            continue;
        }
        let section = unsafe { open_section(base, items, H_SECTION + index as u32, order) };
        order -= 2;
        for key in keys {
            unsafe { push_key(base, section, key) };
        }
    }
}

unsafe fn push_key(base: usize, section: *mut SectionVec, key: &str) {
    let item = match PLACED.iter().find(|setting| setting.keys().contains(&key)) {
        Some(setting) if setting.keys()[0] == key && (setting.available)() => setting.control(),
        Some(_) => return,
        None => match graphics::listed_sid(key).and_then(|sid| Some((sid, graphics::row(sid)?))) {
            Some((sid, row)) => graphics_item(sid, &row),
            None => return,
        },
    };
    unsafe { push_item_to_section(base, section, item) };
}

/// The settings of group `group` of `GROUPS`.
fn group_sids(group: usize) -> std::ops::Range<u32> {
    let before: usize = GROUPS[..group].iter().map(|group| group.keys.len()).sum();
    let first = FIRST_SID + before as u32;
    first..first + GROUPS[group].keys.len() as u32
}

fn graphics_loaded() -> bool {
    graphics::row(FIRST_SID).is_some()
}

/// Whether `key` of graphics group `group` gets a row there: group 0 is the preset, on top of the tab; the
/// others list only what the layout leaves to Advanced, the rest having rows of their own elsewhere.
fn graphics_row_shown(group: usize, key: &str) -> bool {
    group == 0 || crate::settings::layout::advanced(key)
}

/// The rows of group `group` as one section of the tab.
unsafe fn push_graphics_group(base: usize, items: usize, group: usize, sort_order: u32) {
    if !graphics_loaded() {
        return;
    }
    unsafe {
        let section = open_section(base, items, H_GFX_GROUP + group as u32, sort_order);
        for sid in group_sids(group) {
            if !graphics_row_shown(group, KEYS[(sid - FIRST_SID) as usize]) {
                continue;
            }
            if let Some(row) = graphics::row(sid) {
                push_item_to_section(base, section, graphics_item(sid, &row));
            }
        }
    }
}

struct CompactChoices {
    upscalers: Vec<Upscaler>,
    upscaler_labels: Vec<&'static [u8]>,
    fg_backends: Vec<i32>,
    fg_labels: Vec<&'static [u8]>,
}

static COMPACT_CHOICES: OnceLock<CompactChoices> = OnceLock::new();

fn compact_choices() -> &'static CompactChoices {
    COMPACT_CHOICES.get_or_init(|| {
        let upscalers = gpu_caps::supported_upscalers();
        let upscaler_labels = upscalers
            .iter()
            .map(|&b| leak_cstr(gpu_caps::name(b).to_string()))
            .collect();

        let fg_backends = gpu_caps::supported_fg_backends();
        let fg_labels = fg_backends
            .iter()
            .map(|&id| leak_cstr(config::frame_gen_backend_name(id).to_string()))
            .collect();

        CompactChoices {
            upscalers,
            upscaler_labels,
            fg_backends,
            fg_labels,
        }
    })
}

fn upscaler_compact_idx(backend_id: i32) -> i32 {
    let want = gpu_caps::upscaler(backend_id);
    compact_choices()
        .upscalers
        .iter()
        .position(|&b| b == want)
        .unwrap_or(0) as i32
}

fn fg_backend_compact_idx(fg_id: i32) -> i32 {
    compact_choices()
        .fg_backends
        .iter()
        .position(|&id| id == fg_id)
        .unwrap_or(0) as i32
}

fn quality_labels() -> &'static [&'static [u8]] {
    use pengvin_game::resolution::Fsr4Preset;

    static LABELS: OnceLock<[Vec<&'static [u8]>; 2]> = OnceLock::new();
    let labels = LABELS.get_or_init(|| {
        [Upscaler::Fsr4, Upscaler::Title].map(|upscaler| {
            Fsr4Preset::available(upscaler).iter()
                .map(|preset| leak_cstr(preset.label(upscaler).to_string()))
                .collect()
        })
    });
    &labels[usize::from(draft::upscaler_backend() == Upscaler::Title as i32)]
}

fn upscaler_last() -> i32 {
    compact_choices().upscalers.len().saturating_sub(1) as i32
}

fn upscaler_label(at: usize) -> Option<&'static [u8]> {
    compact_choices().upscaler_labels.get(at).copied()
}

fn generation_last() -> i32 {
    compact_choices().fg_backends.len() as i32 - 1
}

fn generation_label(at: usize) -> Option<&'static [u8]> {
    compact_choices().fg_labels.get(at).copied()
}

fn quality_label(at: usize) -> Option<&'static [u8]> {
    quality_labels().get(at).copied()
}

fn output_label(at: usize) -> Option<&'static [u8]> {
    config::output_res_label(at as i32)
}

fn dlss_label(at: usize) -> Option<&'static [u8]> {
    config::dlss_label(at as i32)
}

fn hdr_label(at: usize) -> Option<&'static [u8]> {
    shared::HDR_ROWS.get(at).map(|row| row.1)
}

fn color_label(at: usize) -> Option<&'static [u8]> {
    LightBarColor::ALL.get(at).map(|color| intern(color.label()))
}

fn level_label(at: usize) -> Option<&'static [u8]> {
    LightBarLevel::ALL.get(at).map(|level| intern(level.label()))
}

fn upscaler() -> i32 {
    draft::upscaler_backend()
}

fn choose_output(row: i32) {
    if config::output_res_value(row).is_none() {
        draft::reset_single(ids::SID_OUT_RES);
    } else {
        config::set_output_res_preset(row);
    }
}

fn neural_controls() -> bool {
    draft::neural_rendering() && gpu_caps::neural_gpu() && pengvin_gpu::vk::dlssnr::adjustable()
}

fn neural_rendering_lock() -> Option<u32> {
    // A saved choice must still be switchable after a change of GPU or output.
    if draft::neural_rendering() {
        return None;
    }
    neural_controls_lock()
}

fn neural_controls_lock() -> Option<u32> {
    use shared::NeuralIssue;
    gpu_caps::neural_issue().map(|issue| match issue {
        NeuralIssue::Gpu => H_DIS_NR_GPU,
        NeuralIssue::Model => H_DIS_NR_SETUP,
    })
}

fn multiplier_lock() -> Option<u32> {
    let backend = draft::generation();
    let only_double = backend == FrameGeneration::Fsr as i32;
    (draft::multiplier_top(backend) == 0).then_some(if only_double { H_DIS_FSR3_2X_ONLY } else { H_DIS_FG_OFF })
}

fn overlay_lock() -> Option<u32> {
    (!draft::perf_hud_shown()).then_some(H_DIS_PERF_HUD_OFF)
}

fn panel_lock() -> Option<u32> {
    overlay_lock().or_else(|| (!draft::perf_hud_has_background()).then_some(H_DIS_PERF_HUD_NO_PANEL))
}

/// What the Ray Tracing row shows: Minimal for the whole run while the structures were not loaded.
fn ray_tracing_shown() -> i32 {
    if pengvin_gpu::host_rt::ray_tracing_loaded() { draft::ray_tracing() } else { 1 }
}

/// What a part's row shows: whether its rays are traced now, so On and Minimal show every part on and off.
fn rt_part_shown(part: usize) -> bool {
    match ray_tracing_shown() {
        0 => true,
        2 => draft::ray_traced(part),
        _ => false,
    }
}

/// A part's row is switchable only in Custom, and says why not otherwise.
fn rt_part_lock() -> Option<u32> {
    if !pengvin_gpu::host_rt::ray_tracing_loaded() {
        Some(H_DIS_RT_NOT_LOADED)
    } else if draft::ray_tracing() != 2 {
        Some(H_DIS_NEED_RT_CUSTOM)
    } else {
        None
    }
}

fn restart(current: impl std::fmt::Display) -> String {
    format!("Restart required. Current: {current}.")
}

fn generation_note() -> Option<String> {
    crate::pengvin_menu::boot_state()?;
    config::generation_note(draft::generation(), draft::multiplier())
}

fn upscaler_note() -> Option<String> {
    let st = crate::pengvin_menu::boot_state()?;
    let cur = draft::upscaler_backend();
    if st.fsr_missing && matches!(gpu_caps::upscaler(cur), Upscaler::Fsr3 | Upscaler::Fsr4) {
        return Some("FSR files missing. Install them in Graphics Components.".to_owned());
    }
    if ultrawide::picked_upscaler_swaps_live(cur, draft::quality()) {
        return None;
    }
    if fidelityfx::switching() {
        use pengvin_gpu::upscaler::{self, Provider};
        let current = match upscaler::dispatch().provider() {
            Provider::Dlss => Upscaler::Dlss,
            Provider::Fsr3 => Upscaler::Fsr3,
            Provider::Fsr4 => Upscaler::Fsr4,
            Provider::Xess => Upscaler::Xess,
            Provider::Unknown => return None,
        };
        if !matches!(gpu_caps::upscaler(cur), Upscaler::Off | Upscaler::Title) {
            return (cur != current as i32).then(|| format!("Current: {}.", gpu_caps::name(current)));
        }
        return Some(restart(gpu_caps::name(current)));
    }
    let booted = config::on_this_gpu(st.upscaler);
    (cur != booted).then(|| restart(gpu_caps::name(gpu_caps::upscaler(booted))))
}

fn quality_note() -> Option<String> {
    let st = crate::pengvin_menu::boot_state()?;
    if ultrawide::picked_upscaler_swaps_live(draft::upscaler_backend(), draft::quality()) {
        return None;
    }
    if draft::upscaler_backend() == Upscaler::Title as i32 && crate::settings::get().display.render_scale.is_some() {
        return Some("Overridden by Render Scale.".to_owned());
    }
    (st.upscaler != Upscaler::Off as i32 && draft::quality() != st.quality)
        .then(|| restart(config::quality_name(st.upscaler, st.quality)))
}

fn aspect_note() -> Option<String> {
    let st = crate::pengvin_menu::boot_state()?;
    (config::aspect_ratio() != st.aspect).then(|| restart(config::aspect_ratio_name(st.aspect)))
}

fn rate_note() -> Option<String> {
    crate::pengvin_menu::boot_state()?;
    let booted = crate::settings::get().display.frame_interval;
    let cur = draft::frame_rate_interval();
    if shared::rate_waits_for_restart(cur, booted) {
        Some(restart(shared::rate_name(booted)))
    } else if !shared::slider_holds(cur) {
        Some(format!("Current: {}. Moving the slider replaces this setting.", shared::rate_name(cur)))
    } else {
        None
    }
}

fn hud_note() -> Option<String> {
    let st = crate::pengvin_menu::boot_state()?;
    if !st.use_vi_ultrawide {
        return None;
    }
    if draft::hud_scale() == st.hud_scale {
        return Some("Changes apply on the next launch.".to_owned());
    }
    Some(restart(format!("{:.0}%", st.hud_scale * 100.0)))
}

fn dof_note() -> Option<String> {
    crate::pengvin_menu::boot_state()?;
    let active = crate::title::depth_of_field_active();
    (draft::depth_of_field() != active).then(|| restart(if active { "On" } else { "Off" }))
}

fn output_note() -> Option<String> {
    crate::pengvin_menu::boot_state()?;
    (!config::picked_output_changes_live()).then(|| {
        let (w, h) = config::live_output();
        restart(format!("{w}x{h}"))
    })
}

fn vsync_note() -> Option<String> {
    shared::VsyncAdvice::from_context(pengvin_gpu::vk::swapchain::vsync_advice_context()).map(shared::VsyncAdvice::description)
}

use pengvin_core::config::Installed;

pub use crate::fly::{Fly, FlyFrom};
pub use crate::modules::bink::SkipBink;
pub use crate::modules::gameinput::KeyScript;

#[derive(Debug, Clone)]
pub struct Settings {
    pub skip_bink: SkipBink,
    /// `title.add_ons`: every add-on the title asks the store about is owned; off, none is.
    pub add_ons: bool,
    pub text_entry: fn(&TextEntry) -> Option<String>,
    pub frame_generation: bool,
    /// `display.upscaler = "dlss"`: where d4r's engine and the preset M model are; `None` when off.
    pub dlss: Option<pengvin_gpu::external::dlss::Files>,
    pub mute: bool,
    pub speakers: Speakers,
    pub keyboard_mouse: bool,
    pub keyboard_to_title: bool,
    pub background_gamepad: bool,
    pub mouse_sensitivity: Sensitivity,
    pub mouse_aim_sensitivity: Sensitivity,
    pub mouse_capture: bool,
    pub fly: Option<Fly>,
    pub fly_where: bool,
    pub keys: Keys,
}

/// The speakers the title mixes for (`crate::modules::audio::speakers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Speakers {
    /// The default output's own layout: 7.1 or 5.1 when it has those speakers, else stereo.
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "stereo")]
    Stereo,
    #[serde(rename = "5.1")]
    Surround51,
    #[serde(rename = "7.1")]
    Surround71,
}

pengvin_core::choices!(Speakers {
    Speakers::Auto => "Auto",
    Speakers::Stereo => "Stereo",
    Speakers::Surround51 => "5.1",
    Speakers::Surround71 => "7.1",
});

#[derive(Debug, Clone)]
pub struct TextEntry {
    pub heading: String,
    pub description: String,
    pub default: String,
    pub max: u32,
}

#[derive(Debug, Clone, Default)]
pub struct Keys {
    pub always: Option<KeyScript>,
    pub menu: Option<KeyScript>,
    pub world: Option<KeyScript>,
}

pengvin_core::bounded!(
    /// FSR's RCAS strength: 0 sharpens nothing, 1 the most.
    pub struct FsrSharpness(f32) = 0.2,
    strength if (0.0..=1.0).contains(&strength),
    "a strength from 0.0 to 1.0",
    slider 0.0 ..= 1.0 by 0.05
);

pengvin_core::bounded!(
    pub struct Sensitivity(f32) = 1.0,
    scale if scale.is_finite() && scale >= 0.05,
    "a scale from 0.05 up"
);

pengvin_core::bounded!(
    /// Controller rumble motor strength: 0.0 turns rumble off, 1.0 leaves it at the title's level.
    pub struct RumbleStrength(f32) = 1.0,
    level if (0.0..=1.0).contains(&level),
    "a strength from 0.0 to 1.0",
    slider 0.0 ..= 1.0 by 0.05
);

static SETTINGS: Installed<Settings> = Installed::new();

pub fn install(settings: Settings) {
    SETTINGS.install(settings);
}

pub fn settings() -> &'static Settings {
    SETTINGS.get()
}

/// The settings when installed; `None` before (unit tests run without them).
pub fn try_settings() -> Option<&'static Settings> {
    SETTINGS.try_get()
}

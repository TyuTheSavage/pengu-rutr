use std::fmt;

use pengvin_core::config::Installed;
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub fullscreen: bool,
    pub monitor: Option<Monitor>,
    pub window_system: WindowSystem,
    pub fixed_output: Option<(u32, u32)>,
    pub output: Option<(u32, u32)>,
}

/// `display.window_system`: the display server the title's window goes to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSystem {
    /// Wayland where there is one, but X11 under gamescope: gamescope offers HDR10 only to X11 windows (through its
    /// WSI layer) and no color management to Wayland ones.
    #[default]
    Auto,
    Wayland,
    X11,
}

pengvin_core::choices!(WindowSystem {
    WindowSystem::Auto => "Auto",
    WindowSystem::Wayland => "Wayland",
    WindowSystem::X11 => "X11",
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Monitor(String);

impl Monitor {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

pengvin_core::text!(Monitor);

impl fmt::Display for Monitor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Monitor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        let name = name.trim();
        if name.is_empty() {
            return Err(serde::de::Error::custom("a monitor's name, like DP-1, not an empty one"));
        }
        Ok(Self(name.to_owned()))
    }
}

static SETTINGS: Installed<Settings> = Installed::new();

pub fn install(settings: Settings) {
    SETTINGS.install(settings);
}

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_install(Settings::default)
}

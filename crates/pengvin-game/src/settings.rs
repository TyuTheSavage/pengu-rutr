use pengvin_core::config::Installed;
use crate::frame_rate::Interval;
use crate::resolution::{Fsr4, Output};

#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub output: Option<Output>,
    pub fsr4: Fsr4,
    pub frame_interval: Interval,
    pub hold_watchdog: bool,
    pub separate_ui: bool,
    pub series_s_ui: bool,
    pub first_person: bool,
}

impl Settings {
    pub(crate) fn reserves_ui(&self) -> bool {
        self.separate_ui || self.series_s_ui
    }
}

static SETTINGS: Installed<Settings> = Installed::new();

pub fn install(settings: Settings) {
    SETTINGS.install(settings);
}

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_install(Settings::default)
}

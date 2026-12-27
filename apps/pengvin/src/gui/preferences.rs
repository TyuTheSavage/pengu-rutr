use std::io::Write;
use std::path::{Path, PathBuf};

use pengvin_gui::Theme;
use serde::{Deserialize, Serialize};

use crate::install::{Channel, UpdateSource};
use crate::run::failure::{At, Failure};

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Stored {
    notify_updates: bool,
    auto_update: bool,
    /// The release commit whose last automatic update failed to install or open; skipped until a newer one is offered.
    auto_update_failed: Option<String>,
    update_channel: Channel,
    theme: String,
    /// The windows' language by its code, as `pt_BR`; empty follows the desktop.
    language: String,
    profile: Option<String>,
    /// The card Play last ran on, as `vendor:device` in hex.
    gpu: Option<String>,
    evidence_seen: u64,
    report_states: std::collections::BTreeMap<String, String>,
    fluxer_dismissed: bool,
    /// Off until it has been tried: updates remove cargo's earlier builds of PengVIn's crates
    /// before building (`install.sh --clean-builds`). Set only by editing gui.json for now.
    clean_builds: bool,
    /// The card experiments run on, as `vendor:device` in hex; none means they take turns on every card.
    #[serde(default)]
    lab_gpu: Option<String>,
    /// The graphics card warning last dismissed: a different one shows again.
    card_dismissed: Option<String>,
    priority_dismissed: bool,
    nvidia_preview: bool,
    /// Falling snow over the Christmas theme.
    snow: bool,
    /// The title's splash screen in the Christmas look while the launcher has it.
    christmas_splash: bool,
    /// The last year the Christmas theme turned itself on, on December 25.
    christmas_year: i32,
    /// Where updates come from.
    update_source: UpdateSource,
    /// The starred mods, by id: the same mod is starred in the mods folder and in the catalog.
    favorite_mods: std::collections::BTreeSet<String>,
    /// The Installed list shows the mods that are on first, rather than every mod by name.
    enabled_mods_first: bool,
    /// The catalog shows what was updated last first, rather than its own order.
    newest_mods_first: bool,
}

impl Default for Stored {
    fn default() -> Self {
        Self {
            notify_updates: true,
            auto_update: false,
            auto_update_failed: None,
            update_channel: Channel::Stable,
            theme: String::new(),
            language: String::new(),
            profile: None,
            gpu: None,
            evidence_seen: 0,
            report_states: std::collections::BTreeMap::new(),
            fluxer_dismissed: false,
            clean_builds: false,
            card_dismissed: None,
            lab_gpu: None,
            priority_dismissed: false,
            nvidia_preview: false,
            snow: true,
            christmas_splash: true,
            christmas_year: 0,
            update_source: UpdateSource::default(),
            favorite_mods: std::collections::BTreeSet::new(),
            enabled_mods_first: false,
            newest_mods_first: false,
        }
    }
}

pub fn file() -> PathBuf {
    pengvin_core::paths::config_home().join("gui.json")
}

/// The launcher's own choices, kept apart from config.toml: update notices and the theme.
pub struct Preferences {
    file: PathBuf,
    stored: Stored,
}

impl Preferences {
    pub fn load() -> Result<Self, Failure> {
        Self::load_from(file())
    }

    /// The defaults, saved to `file` on the first change.
    pub fn fresh(file: PathBuf) -> Self {
        Self {
            file,
            stored: Stored::default(),
        }
    }

    fn load_from(file: PathBuf) -> Result<Self, Failure> {
        let stored = read(&file)?;
        Ok(Self { file, stored })
    }

    pub fn profile(&self) -> Option<String> {
        self.stored.profile.clone()
    }

    pub fn set_profile(&mut self, profile: Option<String>) -> Result<(), Failure> {
        self.update(|stored| stored.profile = profile)
    }

    pub fn gpu(&self) -> Option<String> {
        self.stored.gpu.clone()
    }

    pub fn set_gpu(&mut self, gpu: String) -> Result<(), Failure> {
        self.update(|stored| stored.gpu = Some(gpu))
    }

    pub fn lab_gpu(&self) -> Option<String> {
        self.stored.lab_gpu.clone()
    }

    pub fn set_lab_gpu(&mut self, gpu: Option<String>) -> Result<(), Failure> {
        self.update(|stored| stored.lab_gpu = gpu)
    }

    pub fn evidence_seen(&self) -> u64 {
        self.stored.evidence_seen
    }

    pub fn set_evidence_seen(&mut self, seen: u64) -> Result<(), Failure> {
        self.update(|stored| stored.evidence_seen = stored.evidence_seen.max(seen))
    }

    pub fn report_states(&self) -> &std::collections::BTreeMap<String, String> {
        &self.stored.report_states
    }

    pub fn set_report_states(&mut self, states: std::collections::BTreeMap<String, String>) -> Result<(), Failure> {
        self.update(|stored| stored.report_states = states)
    }

    pub fn fluxer_dismissed(&self) -> bool {
        self.stored.fluxer_dismissed
    }

    pub fn dismiss_fluxer(&mut self) -> Result<(), Failure> {
        self.update(|stored| stored.fluxer_dismissed = true)
    }

    pub fn clean_builds(&self) -> bool {
        self.stored.clean_builds
    }

    pub fn card_dismissed(&self) -> Option<&str> {
        self.stored.card_dismissed.as_deref()
    }

    pub fn dismiss_card(&mut self, warning: &str) -> Result<(), Failure> {
        self.update(|stored| stored.card_dismissed = Some(warning.to_owned()))
    }

    pub fn priority_dismissed(&self) -> bool {
        self.stored.priority_dismissed
    }

    pub fn dismiss_priority(&mut self) -> Result<(), Failure> {
        self.update(|stored| stored.priority_dismissed = true)
    }

    /// Whether the player read what the NVIDIA preview can do to the computer.
    pub fn nvidia_preview(&self) -> bool {
        self.stored.nvidia_preview
    }

    pub fn accept_nvidia_preview(&mut self) -> Result<(), Failure> {
        self.update(|stored| stored.nvidia_preview = true)
    }

    pub fn notify_updates(&self) -> bool {
        self.stored.notify_updates
    }

    pub fn auto_update(&self) -> bool {
        self.stored.auto_update
    }

    pub fn set_auto_update(&mut self, enabled: bool) -> Result<(), Failure> {
        let source = self.update_source().clone();
        self.update(|stored| {
            if !enabled || stored.update_source == source {
                stored.auto_update = enabled;
                stored.auto_update_failed = None;
            }
        })
    }

    /// Remember a release commit that failed to install or open so startup does not retry it in a loop.
    pub fn record_auto_update_failure(
        &mut self,
        channel: Channel,
        source: &UpdateSource,
        commit: String,
    ) -> Result<(), Failure> {
        self.update(|stored| {
            if stored.auto_update && stored.update_channel == channel && stored.update_source == *source {
                stored.auto_update_failed = Some(commit);
            }
        })
    }

    pub fn clear_auto_update_failure(&mut self) -> Result<(), Failure> {
        self.update(|stored| stored.auto_update_failed = None)
    }

    /// A check can take long enough for another window to change the update settings.
    pub fn still_auto_updating(&self, channel: Channel, source: &UpdateSource, offer: &str) -> bool {
        self.auto_update()
            && self.update_source() == source
            && self.stored.auto_update_failed.as_deref() != Some(offer)
            && read(&self.file).is_ok_and(|stored| {
                stored.auto_update
                    && stored.update_channel == channel
                    && stored.update_source == *source
                    && stored.auto_update_failed.as_deref() != Some(offer)
            })
    }

    pub fn update_channel(&self) -> Channel {
        self.stored.update_channel
    }

    pub fn update_source(&self) -> &UpdateSource {
        &self.stored.update_source
    }

    pub fn set_update_source(&mut self, source: UpdateSource) -> Result<(), Failure> {
        self.update(|stored| {
            // A different source can supply unsigned builds or run a custom fetch command.
            if stored.update_source != source {
                stored.auto_update = false;
                stored.auto_update_failed = None;
                stored.update_source = source;
            }
        })
    }

    pub fn set_update_channel(&mut self, channel: Channel) -> Result<(), Failure> {
        self.update(|stored| {
            if stored.update_channel != channel {
                stored.auto_update_failed = None;
                stored.update_channel = channel;
            }
        })
    }

    pub fn theme(&self) -> Theme {
        match self.stored.theme.as_str() {
            "light" => Theme::Light,
            "dark" => Theme::Dark,
            "original" => Theme::Original,
            _ => Theme::Christmas,
        }
    }

    pub fn set_notify_updates(&mut self, enabled: bool) -> Result<(), Failure> {
        self.update(|stored| stored.notify_updates = enabled)
    }

    pub fn set_theme(&mut self, theme: Theme) -> Result<(), Failure> {
        let name = match theme {
            Theme::Light => "light",
            Theme::Dark => "dark",
            Theme::Christmas => "christmas",
            Theme::Original => "original",
        };
        self.update(|stored| stored.theme = name.to_owned())
    }

    /// The windows' language by its code; empty follows the desktop.
    pub fn language(&self) -> &str {
        &self.stored.language
    }

    pub fn set_language(&mut self, code: &str) -> Result<(), Failure> {
        self.update(|stored| stored.language = code.to_owned())
    }

    pub fn favorite_mods(&self) -> &std::collections::BTreeSet<String> {
        &self.stored.favorite_mods
    }

    pub fn set_favorite_mod(&mut self, id: &str, on: bool) -> Result<(), Failure> {
        self.update(|stored| {
            if on {
                stored.favorite_mods.insert(id.to_owned());
            } else {
                stored.favorite_mods.remove(id);
            }
        })
    }

    pub fn enabled_mods_first(&self) -> bool {
        self.stored.enabled_mods_first
    }

    pub fn set_enabled_mods_first(&mut self, on: bool) -> Result<(), Failure> {
        self.update(|stored| stored.enabled_mods_first = on)
    }

    pub fn newest_mods_first(&self) -> bool {
        self.stored.newest_mods_first
    }

    pub fn set_newest_mods_first(&mut self, on: bool) -> Result<(), Failure> {
        self.update(|stored| stored.newest_mods_first = on)
    }

    pub fn snow(&self) -> bool {
        self.stored.snow
    }

    pub fn set_snow(&mut self, on: bool) -> Result<(), Failure> {
        self.update(|stored| stored.snow = on)
    }

    /// Whether the title's splash screen shows the Christmas logo: with the Christmas theme, unless turned off.
    pub fn christmas_splash(&self) -> bool {
        self.theme() == Theme::Christmas && self.stored.christmas_splash
    }

    pub fn set_christmas_splash(&mut self, on: bool) -> Result<(), Failure> {
        self.update(|stored| stored.christmas_splash = on)
    }

    /// On December 25 (`today` as year, month, day), puts on the Christmas theme once that year; the player can change
    /// it back and it stays changed. Whether it did.
    /// Whether `christmas_day` would turn the theme on today, as this window last read the file.
    pub fn christmas_due(&self, (year, month, day): (i32, u32, u32)) -> bool {
        (month, day) == (12, 25) && self.stored.christmas_year != year
    }

    pub fn christmas_day(&mut self, (year, month, day): (i32, u32, u32)) -> Result<bool, Failure> {
        if !self.christmas_due((year, month, day)) {
            return Ok(false);
        }
        // Another launcher window may have done it already: then the theme the player has now stays.
        self.update(|stored| {
            if stored.christmas_year != year {
                stored.christmas_year = year;
                stored.theme = "christmas".to_owned();
            }
        })?;
        Ok(true)
    }

    /// One change, made to what the file holds now rather than to what this window read before, so a change from
    /// another launcher window is kept. Windows take turns through a lock beside the file. This window takes the
    /// result only once it is written: a change that fails leaves nothing behind for a later save to write.
    fn update(&mut self, change: impl FnOnce(&mut Stored)) -> Result<(), Failure> {
        let folder = self.file.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(folder).at(folder.display())?;
        let lock_file = self.file.with_extension("json.lock");
        let lock = std::fs::File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_file)
            .at(lock_file.display())?;
        lock.lock().at(lock_file.display())?;
        let mut stored = read(&self.file)?;
        change(&mut stored);
        let mut temporary = tempfile::NamedTempFile::new_in(folder).at(folder.display())?;
        let text = serde_json::to_string_pretty(&stored).unwrap_or_default();
        writeln!(temporary, "{text}").at(self.file.display())?;
        temporary
            .persist(&self.file)
            .map_err(|error| error.error)
            .at(self.file.display())?;
        self.stored = stored;
        Ok(())
    }
}

/// What the file holds, or the defaults when there is no file yet.
fn read(file: &Path) -> Result<Stored, Failure> {
    match std::fs::read_to_string(file) {
        Ok(text) => serde_json::from_str::<Stored>(&text).map_err(|error| Failure::Config(format!("{}: {error}", file.display()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Stored::default()),
        Err(error) => Err(error).at(file.display()),
    }
}

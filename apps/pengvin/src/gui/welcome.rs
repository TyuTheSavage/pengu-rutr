//! The first run: the title folder, saves from elsewhere, and the graphics Quick settings holds. Nothing is written
//! until Finish, so closing PengVIn part way starts it over next time.

use std::path::PathBuf;
use std::rc::Rc;

use pengvin_core::config::Source;
use pengvin_gpu::console::Console;
use pengvin_gui::locale::en;
use toml::Value;

use super::view::{s, short, strings};
use super::{Activity, App, worded};
use crate::graphics_ui::suggested::Suggested;
use crate::run::plan::{GAME_EXE, SHADERS};
use crate::settings;
use crate::setup::{State, Step};

#[derive(Default)]
pub(super) struct Welcome {
    game: Option<PathBuf>,
    saves: Vec<PathBuf>,
    pub(super) gpu: usize,
    /// 0 lets the compositor choose; above, one of the monitors found, counted from 1.
    monitor: usize,
    /// 0 matches the display; above, one of `sizes`, counted from 1.
    resolution: usize,
    sizes: Vec<(u32, u32)>,
    saved_series_x: bool,
    picked_series_x: Option<bool>,
    suggested: Option<Suggested>,
}

/// What is missing from a title folder, if anything.
fn missing(game: &std::path::Path) -> Vec<&'static str> {
    [GAME_EXE, SHADERS].into_iter().filter(|name| !game.join(name).is_file()).collect()
}

/// The sizes worth listing for a display: the common ones of its shape that fit on it, largest first.
pub(super) fn sizes_for((width, height): (u32, u32)) -> Vec<(u32, u32)> {
    let aspect = width as f32 / height.max(1) as f32;
    pengvin_game::resolution::common_sizes(aspect)
        .iter()
        .copied()
        .filter(|&(w, h)| w <= width && h <= height && (w, h) != (width, height))
        .collect()
}

impl Welcome {
    fn series_x(&self) -> bool {
        self.picked_series_x
            .or_else(|| self.suggested.map(|suggested| suggested.console == Console::SeriesX))
            .unwrap_or(self.saved_series_x)
    }

    pub(super) fn screenshot(gpu: usize) -> Self {
        Self {
            game: Some(pengvin_core::paths::home().join("Games/title")),
            saves: vec![pengvin_core::paths::home().join(".local/share/other-emulator/saves")],
            gpu,
            saved_series_x: true,
            ..Self::default()
        }
    }
}

impl App {
    /// Opens the first run when the settings hold no title folder: only on the very first startup.
    pub(super) fn welcome_if_new(&self) {
        let new = {
            let mut state = self.state.borrow_mut();
            // Only run on the first launch; after that, clearing `game` in Settings should not reopen the wizard.
            if !state.first_run {
                return;
            }
            state.first_run = false;
            state.welcome.is_none()
                && state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()).is_some_and(|loaded| loaded.resolved.settings.game.is_none())
        };
        if new {
            let welcome = {
                let state = self.state.borrow();
                let loaded = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok());
                let series_x = loaded.is_none_or(|loaded| loaded.resolved.settings.title.console == Console::SeriesX);
                let set = state.snapshot.as_ref().and_then(|snapshot| snapshot.entry("title.console")).is_some_and(|entry| entry.source != Source::Default);
                Welcome { gpu: state.gpu, saved_series_x: series_x, picked_series_x: set.then_some(series_x), ..Welcome::default() }
            };
            self.state.borrow_mut().welcome = Some(welcome);
            self.app().set_welcome_step(0);
            self.app().set_welcome_open(true);
            self.fill_welcome();
        }
    }

    pub(super) fn fill_welcome(&self) {
        let mut state = self.state.borrow_mut();
        let state = &mut *state;
        let display = state.welcome.as_ref().map_or(0, |welcome| welcome.monitor);
        // The monitor picked, else the first: the compositor's choice is not known ahead.
        let size = state.monitor_sizes.get(display.saturating_sub(1)).copied().flatten();
        let Some(welcome) = state.welcome.as_mut() else { return };
        let app = self.app();
        welcome.sizes = size.map(sizes_for).unwrap_or_default();
        welcome.resolution = welcome.resolution.min(welcome.sizes.len());
        let dlss = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()).is_some_and(|loaded| {
            loaded.native_dlss && loaded.components.iter().any(|status| status.step == Step::Dlss && matches!(status.state, State::Current))
        });
        let output = welcome.resolution.checked_sub(1).and_then(|i| welcome.sizes.get(i).copied()).or(size).unwrap_or_default();
        let card = state.gpus.get(welcome.gpu);
        let chosen = welcome.picked_series_x.map(|series_x| if series_x { Console::SeriesX } else { Console::SeriesS });
        welcome.suggested = card.and_then(|card| Suggested::of(card, output, dlss, chosen));
        let (game, note, ok) = match &welcome.game {
            None => (String::new(), String::new(), false),
            Some(game) => {
                let missing = missing(game);
                let note = match missing.as_slice() {
                    [] => en("Found the title.").to_owned(),
                    [file] => worded(&self.ui, en("This folder has no {file}."), &[("file", file)]),
                    files => worded(&self.ui, en("This folder has no {file} or {other}."), &[("file", files[0]), ("other", files[1])]),
                };
                (short(game), note, missing.is_empty())
            }
        };
        app.set_welcome_game(s(game));
        app.set_welcome_game_note(s(note));
        app.set_welcome_game_ok(ok);
        app.set_welcome_saves(strings(welcome.saves.iter().map(|folder| short(folder))));
        app.set_welcome_gpu(i32::try_from(welcome.gpu).unwrap_or(0));
        app.set_welcome_monitor(i32::try_from(welcome.monitor).unwrap_or(0));
        let matched = match size {
            Some((width, height)) => worded(&self.ui, en("Match the display ({size})"), &[("size", &format!("{width} × {height}"))]),
            None => worded(&self.ui, en("Match the display"), &[]),
        };
        let sizes = welcome.sizes.iter().map(|(width, height)| format!("{width} × {height}"));
        app.set_welcome_resolutions(strings(std::iter::once(matched).chain(sizes)));
        app.set_welcome_resolution(i32::try_from(welcome.resolution).unwrap_or(0));
        app.set_welcome_console(i32::from(welcome.series_x()));
        let suggested = welcome.suggested.filter(|suggested| (suggested.console == Console::SeriesX) == welcome.series_x());
        app.set_welcome_console_card(s(suggested.and(card).map(|card| super::gpu_label(card, None)).unwrap_or_default()));
        app.set_welcome_upscaler(s(welcome.suggested.map(|suggested| suggested.upscaler.label()).unwrap_or_default()));
        app.set_welcome_quality(s(welcome.suggested.map(|suggested| suggested.quality.label(suggested.upscaler)).unwrap_or_default()));
    }

    fn welcome_edit(&self, edit: impl FnOnce(&mut Welcome)) {
        if let Some(welcome) = self.state.borrow_mut().welcome.as_mut() {
            edit(welcome);
        }
        self.fill_welcome();
    }

    /// Writes everything picked at once, then imports the saves into the folder the settings now name.
    fn finish_welcome(&self) {
        if self.state.borrow().activity != Activity::Idle {
            return;
        }
        let Some(welcome) = self.state.borrow_mut().welcome.take() else { return };
        let Some(game) = welcome.game.clone() else { return };
        let (file, profile, monitor, console, suggested) = {
            let state = self.state.borrow();
            let Some(snapshot) = state.snapshot.as_ref() else { return };
            let monitor = welcome.monitor.checked_sub(1).and_then(|i| state.monitors.get(i)).map(|(name, _)| Value::String(name.clone()));
            let console = Self::console_value(snapshot, if welcome.series_x() { "series-x" } else { "series-s" });
            let suggested: Vec<_> = ["display.upscaler", "display.upscaler_quality", "display.dlss_preset"]
                .into_iter()
                .filter_map(|key| Some((key, welcome.suggested?.value(key)?)))
                .filter(|(key, value)| snapshot.entry(key).is_none_or(|entry| entry.source == Source::Default && entry.value.as_ref() != Some(value)))
                .collect();
            (snapshot.file(), snapshot.profile.clone(), monitor, console, suggested)
        };
        let game_value = Value::String(game.display().to_string());
        let output = welcome.resolution.checked_sub(1).and_then(|i| welcome.sizes.get(i)).map(|(width, height)| Value::String(format!("{width}x{height}")));
        let mut changes: Vec<(&str, Option<&Value>)> = vec![("game", Some(&game_value)), ("display.monitor", monitor.as_ref()), ("display.output", output.as_ref())];
        if let Some(console) = &console {
            changes.push(("title.console", Some(console)));
        }
        changes.extend(suggested.iter().map(|(key, value)| (*key, Some(value))));
        if let Err(failure) = settings::write_all(&file, profile.as_deref(), &changes) {
            self.state.borrow_mut().welcome = Some(welcome);
            return self.app().set_message(s(failure.message()));
        }
        {
            let mut state = self.state.borrow_mut();
            state.gpu = welcome.gpu.min(state.gpus.len().saturating_sub(1));
            if let Some(card) = state.gpus.get(state.gpu) {
                let picked = format!("{:04x}:{:04x}", card.vendor, card.device);
                if let Err(error) = state.preferences.set_gpu(picked) {
                    tracing::warn!(error = error.message(), "the picked card was not remembered");
                }
            }
        }
        self.app().set_gpu(i32::try_from(self.state.borrow().gpu).unwrap_or(0));
        self.follow_picked_card();
        self.app().set_welcome_open(false);
        if !welcome.saves.is_empty() {
            self.import_welcome_saves(&game, &welcome.saves);
        }
        self.refresh();
    }

    fn import_welcome_saves(&self, game: &std::path::Path, folders: &[PathBuf]) {
        let resolved = match self.profile_now() {
            Ok(resolved) => resolved,
            Err(failure) => return self.app().set_message(s(failure.message())),
        };
        let saves = resolved.settings.paths.saves.to_path_buf();
        let stamp = crate::run::clock::compact(crate::run::clock::now());
        let mut done = pengvin_hle::modules::ImportedSaves::default();
        for from in folders {
            match pengvin_hle::modules::import_saves(game, &saves, from, &stamp) {
                Ok(one) => {
                    done.imported += one.imported;
                    done.unchanged += one.unchanged;
                    done.failed += one.failed;
                    done.kept = done.kept.or(one.kept);
                }
                Err(error) => {
                    let said = worded(&self.ui, en("Couldn’t import saves from {folder}: {error}"), &[("folder", &short(from)), ("error", &error.to_string())]);
                    return self.app().set_message(s(said));
                }
            }
        }
        match super::view::imported_saves(&done) {
            Ok(text) => self.success(text),
            Err(text) => self.app().set_message(s(text)),
        }
    }

    pub(super) fn wire_welcome(self: &Rc<Self>) {
        let app = self.app();
        let me = self.clone();
        app.on_welcome_pick_game(move || {
            if let Some(folder) = pengvin_gui::pick_folder(&worded(&me.ui, en("Choose title folder"), &[])) {
                me.welcome_edit(|welcome| welcome.game = Some(folder));
            }
        });
        let me = self.clone();
        app.on_welcome_add_saves(move || {
            if let Some(folder) = pengvin_gui::pick_folder(&worded(&me.ui, en("Import saves"), &[])) {
                me.welcome_edit(|welcome| {
                    if !welcome.saves.contains(&folder) {
                        welcome.saves.push(folder);
                    }
                });
            }
        });
        let me = self.clone();
        app.on_welcome_remove_saves(move |index| {
            me.welcome_edit(|welcome| {
                if let Ok(index) = usize::try_from(index) && index < welcome.saves.len() {
                    welcome.saves.remove(index);
                }
            });
        });
        let me = self.clone();
        app.on_welcome_pick_gpu(move |index| {
            me.welcome_edit(|welcome| welcome.gpu = usize::try_from(index).unwrap_or(0));
            me.refresh();
        });
        let me = self.clone();
        app.on_welcome_pick_monitor(move |index| {
            me.welcome_edit(|welcome| {
                welcome.monitor = usize::try_from(index).unwrap_or(0);
                welcome.resolution = 0;
            });
        });
        let me = self.clone();
        app.on_welcome_pick_resolution(move |index| me.welcome_edit(|welcome| welcome.resolution = usize::try_from(index).unwrap_or(0)));
        let me = self.clone();
        app.on_welcome_pick_console(move |index| me.welcome_edit(|welcome| welcome.picked_series_x = Some(index == 1)));
        let me = self.clone();
        app.on_welcome_finish(move || me.finish_welcome());
    }
}

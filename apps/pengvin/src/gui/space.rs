//! The Updates page's disk space card: what earlier builds and old run logs take, and the dialog
//! that shows the exact commands before anything is removed.

use std::path::PathBuf;

use pengvin_gui::locale::en;

use super::view::{bytes, s};
use super::{App, post, worded};
use crate::space::{self, Cleanup, Confirmed};

#[derive(Default)]
pub(super) struct Space {
    builds: Option<Cleanup>,
    logs: Option<Cleanup>,
    /// The cleanup the dialog shows: Remove runs exactly this one.
    shown: Option<Cleanup>,
    /// Counts measurements, so an older one that finishes late is dropped.
    measured: u64,
}

fn size(count: u64) -> String {
    if count >= 1 << 30 {
        format!("{:.1} GB", count as f64 / (1u64 << 30) as f64)
    } else {
        bytes(count)
    }
}

impl App {
    fn logs_folder(&self) -> Option<PathBuf> {
        self.state
            .borrow()
            .snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.loaded.as_ref().ok())
            .map(|loaded| loaded.resolved.settings.paths.logs.to_path_buf())
    }

    /// Looks again at what earlier builds and old run logs take. Nothing is removed.
    pub(super) fn measure_space(&self) {
        // While an update or a mod build runs, cargo would wait for it to finish before listing.
        if !self.app().get_free() {
            return;
        }
        let installed = crate::install::runs_installed();
        let folder = self.logs_folder();
        let id = {
            let mut state = self.state.borrow_mut();
            state.space.measured += 1;
            state.space.measured
        };
        let app = self.app();
        app.set_space_measuring(true);
        app.set_space_error(s(""));
        std::thread::spawn(move || {
            let builds = if installed { space::builds() } else { Ok(None) };
            let logs = folder.as_deref().map_or(Ok(None), space::logs);
            post(move |app| {
                if app.state.borrow().space.measured == id {
                    app.show_space(builds, logs);
                }
            });
        });
    }

    /// Measures on this thread, for the screenshots: the installed build's target folder and the
    /// logs folder, whether or not this program is the installed one.
    pub(super) fn measure_space_now(&self) {
        let folder = self.logs_folder();
        self.show_space(
            space::builds(),
            folder.as_deref().map_or(Ok(None), space::logs),
        );
    }

    fn show_space(
        &self,
        builds: anyhow::Result<Option<Cleanup>>,
        logs: anyhow::Result<Option<Cleanup>>,
    ) {
        let errors: Vec<String> = [&builds, &logs]
            .into_iter()
            .filter_map(|found| found.as_ref().err().map(|error| format!("{error:#}")))
            .collect();
        let mut state = self.state.borrow_mut();
        state.space.builds = builds.ok().flatten();
        state.space.logs = logs.ok().flatten();
        let shown = |cleanup: &Option<Cleanup>| {
            cleanup
                .as_ref()
                .map_or_else(String::new, |found| size(found.bytes))
        };
        let ui = self.app();
        ui.set_space_builds(s(shown(&state.space.builds)));
        ui.set_space_logs(s(shown(&state.space.logs)));
        ui.set_space_error(s(errors.join(" ")));
        ui.set_space_measuring(false);
    }

    fn show_cleanup(&self, cleanup: Cleanup) {
        let ui = self.app();
        // Whole sentences for one file and for more, so each translates as it reads.
        let (title, detail) = match (cleanup.is_builds(), cleanup.files == 1) {
            (true, true) => (
                en("Remove earlier builds?"),
                en("Frees {size} in {folder}: 1 file, earlier builds of PengVIn and its mods; the next update builds them again. Nothing outside it is touched."),
            ),
            (true, false) => (
                en("Remove earlier builds?"),
                en("Frees {size} in {folder}: {count} files, earlier builds of PengVIn and its mods; the next update builds them again. Nothing outside it is touched."),
            ),
            (false, true) => (
                en("Remove old run logs?"),
                en("Frees {size} in {folder}: 1 file, logs of every run but the newest. Nothing outside it is touched."),
            ),
            (false, false) => (
                en("Remove old run logs?"),
                en("Frees {size} in {folder}: {count} files, logs of every run but the newest. Nothing outside it is touched."),
            ),
        };
        let values = [
            ("size", size(cleanup.bytes)),
            ("folder", cleanup.folder().display().to_string()),
            ("count", cleanup.files.to_string()),
        ];
        let values: Vec<(&str, &str)> = values.iter().map(|(name, value)| (*name, value.as_str())).collect();
        ui.set_cleanup_title(s(title));
        ui.set_cleanup_detail(s(worded(&self.ui, detail, &values)));
        ui.set_cleanup_commands(s(cleanup.shown()));
        ui.set_cleanup_error(s(""));
        ui.set_cleanup_open(true);
        self.state.borrow_mut().space.shown = Some(cleanup);
    }

    pub(super) fn review_cleanup(&self, which: i32) {
        if !self.app().get_free() {
            return;
        }
        let cleanup = {
            let state = self.state.borrow();
            if which == 0 {
                state.space.builds.clone()
            } else {
                state.space.logs.clone()
            }
        };
        if let Some(cleanup) = cleanup {
            self.show_cleanup(cleanup);
        }
    }

    pub(super) fn cancel_cleanup(&self) {
        if self.app().get_cleaning() {
            return;
        }
        self.state.borrow_mut().space.shown = None;
        self.app().set_cleanup_open(false);
    }

    /// Runs the cleanup the dialog shows, once it is still what it shows.
    pub(super) fn confirm_cleanup(&self) {
        let ui = self.app();
        if ui.get_cleaning() || self.state.borrow().activity != super::Activity::Idle {
            return;
        }
        let Some(approved) = self.state.borrow().space.shown.clone() else {
            return;
        };
        ui.set_cleaning(true);
        ui.set_cleanup_error(s(""));
        std::thread::spawn(move || {
            let confirmed = space::confirm(&approved);
            post(move |app| {
                let ui = app.app();
                ui.set_cleaning(false);
                match confirmed {
                    Ok(Confirmed::Freed {
                        bytes,
                        files: count,
                    }) => {
                        app.state.borrow_mut().space.shown = None;
                        ui.set_cleanup_open(false);
                        let said = if count == 1 { en("Removed 1 file, {size} freed") } else { en("Removed {count} files, {size} freed") };
                        app.success(worded(&app.ui, said, &[("count", &count.to_string()), ("size", &size(bytes))]));
                        app.measure_space();
                    }
                    Ok(Confirmed::Changed(Some(now))) => {
                        app.show_cleanup(now);
                        ui.set_cleanup_error(s(en(
                            "What Remove would remove changed. Check the commands again.",
                        )));
                    }
                    Ok(Confirmed::Changed(None)) => {
                        app.state.borrow_mut().space.shown = None;
                        ui.set_cleanup_open(false);
                        app.measure_space();
                    }
                    Err(error) => {
                        ui.set_cleanup_error(s(format!("{error:#}")));
                        app.measure_space();
                    }
                }
            });
        });
    }
}

//! Updates on the Mods page: PengVIn's build of one of its own mods whose source declares a later
//! version than the build carries, and a mod from the catalog that the catalog has a later build
//! of. Updating builds or installs it again where it is: its switch and its data stay, and one
//! that fails leaves the one there as it was.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_gui::ModEntry;
use pengvin_gui::locale::{self, en};

use super::library::Entry;
use super::offer::Refusals;
use super::super::{said, worded};
use super::{Activity, App, Shelf, post, s};
use crate::mod_browser::{self, CatalogSnapshot, ModStatus};
use crate::mod_builds::{self, Spec};

/// Where an update comes from.
#[derive(Clone)]
pub(super) enum Via {
    /// Built again from this program's source.
    Build(&'static Spec),
    /// Installed again from the catalog, by its entry's key there.
    Catalog(String),
    /// PengVIn's old build of Kerosene, replaced by the catalog's, by its entry's key there.
    Kerosene(String),
}

pub(super) struct Update {
    /// The row it updates.
    pub file: String,
    /// The version in the folder, and the one it updates to, where known.
    pub from: String,
    pub to: String,
    pub via: Via,
}

/// The updates of every mod that has one, while they run in turn.
pub(super) struct Queue {
    /// Set to end after the update that is running.
    stop: Arc<AtomicBool>,
    /// The mod that is updating, and its place among them.
    name: String,
    at: usize,
    total: usize,
}

impl Queue {
    pub(super) fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn says(&self) -> String {
        if self.stop.load(Ordering::Relaxed) {
            said(en("Stopping after {mod}…"), &[("mod", &self.name)])
        } else {
            let (at, total) = (self.at.to_string(), self.total.to_string());
            said(en("Updating {mod} ({at} of {total})…"), &[("mod", &self.name), ("at", &at), ("total", &total)])
        }
    }
}

/// One mod to update, by the title its row has.
struct Step {
    name: String,
    via: Via,
}

/// What came of a queue: how many mods are at their update, the ones that failed and why, and how
/// many it stopped before.
#[derive(Debug, Default, PartialEq)]
struct Outcome {
    updated: usize,
    failed: Vec<(String, String)>,
    left: usize,
}

impl Outcome {
    fn says(&self) -> String {
        let mods = |n: usize| if n == 1 { said(en("1 mod"), &[]) } else { said(en("{count} mods"), &[("count", &n.to_string())]) };
        let mut parts = Vec::new();
        if self.updated > 0 || self.failed.is_empty() {
            parts.push(said(en("Updated {mods}."), &[("mods", &mods(self.updated))]));
        }
        if self.left > 0 {
            parts.push(said(en("Stopped before {mods}."), &[("mods", &mods(self.left))]));
        }
        parts.extend(self.failed.iter().map(|(name, why)| said(en("{mod} did not update: {why}"), &[("mod", name), ("why", why)])));
        parts.join(" ")
    }
}

/// Runs `update` on each of `steps` in turn until `stop` is set, past the ones that fail. One that
/// `outstanding` says has nothing left to update counts as updated: it was, with a mod that needs it.
fn run_in_turn(
    steps: &[Step],
    stop: &AtomicBool,
    outstanding: impl Fn(&Via) -> bool,
    mut update: impl FnMut(usize, &Step) -> Result<(), String>,
) -> Outcome {
    let mut outcome = Outcome::default();
    for (index, step) in steps.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            outcome.left = steps.len() - index;
            break;
        }
        if !outstanding(&step.via) {
            outcome.updated += 1;
            continue;
        }
        match update(index, step) {
            Ok(()) => outcome.updated += 1,
            Err(why) => outcome.failed.push((step.name.clone(), why)),
        }
    }
    outcome
}

/// Whether the mods folder `root` still lacks the update `via` brings. Only a catalog mod can get
/// its update with another's, as something that one needs.
fn outstanding(via: &Via, snapshot: Option<&CatalogSnapshot>, root: &Path) -> bool {
    let Via::Catalog(key) = via else { return true };
    snapshot
        .and_then(|snapshot| snapshot.catalog.entry(key))
        .is_none_or(|item| matches!(mod_browser::status_of(item, root), ModStatus::UpdateAvailable { .. }))
}

/// Brings the update `via` to the mods folder `root`, telling `progress` what it does.
fn bring(
    via: &Via,
    snapshot: Option<&CatalogSnapshot>,
    root: &Path,
    cancel: &AtomicBool,
    progress: impl FnMut(mod_browser::InstallProgress),
) -> Result<(), String> {
    let catalog = || snapshot.ok_or_else(|| "The catalog is not loaded.".to_owned());
    match via {
        Via::Build(spec) => mod_builds::build_for_running(spec, root),
        Via::Catalog(key) => mod_browser::update_mod(catalog()?, key, root, cancel, progress).map(drop),
        Via::Kerosene(key) => mod_browser::migrate_old_kerosene(catalog()?, key, root, cancel, progress).map(drop),
    }
    .map_err(|why| format!("{why:#}"))
}

impl Shelf {
    /// The rows that have an update, in the order they are listed, whatever the search hides.
    pub(super) fn updatable(&self) -> impl Iterator<Item = (&ModEntry, &Update)> {
        self.all.iter().filter_map(|row| Some((row, self.updates.iter().find(|update| row.file == update.file)?)))
    }
}

/// The updates to PengVIn's own builds among `entries`, the mods folder `root`'s: those whose
/// source in `checkout` declares a later version, when `refusals`, what this program's source said
/// about building into `root`, let them be built there.
pub(super) fn built(root: &Path, entries: &[Entry], checkout: &Path, refusals: &Refusals) -> Vec<Update> {
    entries
        .iter()
        .filter_map(|entry| {
            let spec = mod_builds::SPECS.iter().find(|spec| spec.built(root, &entry.file))?;
            let to = mod_builds::declared(checkout, spec)?;
            (refusals.builds(spec) && mod_builds::newer(&to, &entry.meta.version)).then(|| Update {
                file: entry.file.clone(),
                from: entry.meta.version.clone(),
                to,
                via: Via::Build(spec),
            })
        })
        .collect()
}

/// The updates the catalog has, by `statuses` (keyed by catalog entry), to the packages it
/// installed among `rows`. Only the entry from the source a package was installed from offers one.
fn catalogued(rows: &[ModEntry], statuses: &HashMap<String, ModStatus>) -> Vec<Update> {
    rows.iter()
        .filter_map(|row| {
            // An offer's row, `/<id>`, names no package.
            let (id, _) = row.file.split_once('/')?;
            let (key, installed_version, latest_version) = statuses.iter().find_map(|(key, status)| match status {
                ModStatus::UpdateAvailable { installed_version, latest_version } if mod_browser::key_id(key) == id => {
                    Some((key, installed_version, latest_version))
                }
                _ => None,
            })?;
            Some(Update {
                file: row.file.to_string(),
                from: installed_version.clone(),
                to: latest_version.clone(),
                via: Via::Catalog(key.clone()),
            })
        })
        .collect()
}

/// The catalog's Kerosene as the update to PengVIn's old build of it among `rows`, while the
/// catalog's isn't in the folder. Kerosene's port moved from PengVIn to the community mods, so
/// nothing else updates the old build.
fn kerosene_moved(rows: &[ModEntry], snapshot: Option<&mod_browser::CatalogSnapshot>, statuses: &HashMap<String, ModStatus>) -> Option<Update> {
    let item = snapshot?.catalog.entry(mod_browser::KEROSENE)?;
    if !matches!(statuses.get(mod_browser::KEROSENE), Some(ModStatus::NotInstalled)) {
        return None;
    }
    let row = rows.iter().find(|row| row.kerosene && mod_browser::OLD_KEROSENE.contains(&row.file.as_str()))?;
    Some(Update {
        file: row.file.to_string(),
        from: String::new(),
        to: item.version.clone(),
        via: Via::Kerosene(mod_browser::KEROSENE.to_owned()),
    })
}

impl Update {
    /// Puts it on its row: the version it updates to under the title, and what updating changes.
    pub(super) fn mark(&self, row: &mut ModEntry) {
        let to = Some(self.to.as_str()).filter(|to| !to.is_empty() && *to != self.from);
        row.update_from = s(&self.from);
        row.update_to = s(to.unwrap_or_default());
        if row.problem.is_empty() {
            row.caption = s(if to.is_some() { en("Update to {to}") } else { en("Update available") });
        }
        if let Via::Kerosene(_) = self.via {
            row.update = s(en("Switch to the community version of Kerosene and keep your settings."));
            return;
        }
        row.update = s(match to {
            Some(_) if !self.from.is_empty() => en("Updates {from} to {to} and keeps your settings."),
            Some(_) => en("Updates to {to} and keeps your settings."),
            None => en("Gets its newest build and keeps your settings."),
        });
    }
}

impl App {
    /// Marks the listed rows that have an update: the builds the last read found, and the
    /// catalog's, once it is loaded.
    pub(super) fn mark_updates(&self) {
        let mut shelf = self.mods.borrow_mut();
        let shelf = &mut *shelf;
        shelf.updates.retain(|update| matches!(update.via, Via::Build(_)));
        shelf.updates.extend(catalogued(&shelf.all, &shelf.browser.statuses));
        shelf.updates.extend(kerosene_moved(&shelf.all, shelf.browser.snapshot.as_ref(), &shelf.browser.statuses));
    }

    /// Updates the row `file`, when it has an update and nothing else is running.
    pub(super) fn update_mod(&self, file: &str) {
        if self.state.borrow().activity != Activity::Idle || self.mods_ui().get_build_busy() || !self.app().get_free() {
            return self.fill_mods(None);
        }
        let (root, found) = {
            let shelf = self.mods.borrow();
            let found = shelf.updates.iter().find(|update| update.file == file).map(|update| (update.via.clone(), update.to.clone()));
            (shelf.root.clone(), found)
        };
        let (Some(root), Some((via, to))) = (root, found) else { return self.fill_mods(None) };
        match via {
            Via::Build(spec) => self.rebuild_mod(spec, root, file.to_owned(), to),
            Via::Catalog(id) => self.browser_update(&id),
            Via::Kerosene(id) => self.browser_move_kerosene(&id),
        }
    }

    /// Updates every mod that has an update, one after another, when nothing else is running.
    pub(super) fn update_all(&self) {
        let ui = self.mods_ui();
        // While sources are fetched, an install would wait on the build lock behind them.
        if self.state.borrow().activity != Activity::Idle
            || ui.get_busy()
            || ui.get_build_busy()
            || !self.app().get_free()
            || ui.get_browser_loading()
        {
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (root, snapshot, steps, cancel) = {
            let mut shelf = self.mods.borrow_mut();
            let steps: Vec<Step> =
                shelf.updatable().map(|(row, update)| Step { name: row.title.to_string(), via: update.via.clone() }).collect();
            let (Some(root), Some(first)) = (shelf.root.clone(), steps.first()) else { return };
            shelf.browser.cancel_install.store(true, Ordering::Relaxed);
            shelf.browser.cancel_install = Arc::new(AtomicBool::new(false));
            shelf.queue = Some(Queue { stop: stop.clone(), name: first.name.clone(), at: 1, total: steps.len() });
            (root, shelf.browser.snapshot.clone(), steps, shelf.browser.cancel_install.clone())
        };
        ui.set_build_busy(true);
        ui.set_updating_all(true);
        self.app().set_message(s(""));
        self.app().set_success(s(""));
        self.show_queue();
        self.off_thread(
            false,
            move || {
                let snapshot = snapshot.as_ref();
                run_in_turn(&steps, &stop, |via| outstanding(via, snapshot, &root), |index, step| {
                    let name = step.name.clone();
                    post(move |app| app.queue_reached(index, name));
                    bring(&step.via, snapshot, &root, &cancel, |update| {
                        post(move |app| app.show_browser_progress(update))
                    })
                })
            },
            |app, outcome| app.queue_ended(&outcome),
        );
    }

    /// Ends the queue after the update that is running.
    pub(super) fn stop_updates(&self) {
        if let Some(queue) = &self.mods.borrow().queue {
            queue.stop.store(true, Ordering::Relaxed);
            self.mods_ui().set_stopping(true);
        }
        self.show_queue();
    }

    fn queue_reached(&self, index: usize, name: String) {
        if let Some(queue) = &mut self.mods.borrow_mut().queue {
            (queue.at, queue.name) = (index + 1, name);
            self.clear_browser_progress();
        }
        self.show_queue();
    }

    fn show_queue(&self) {
        let says = self.mods.borrow().queue.as_ref().map(Queue::says);
        self.mods_ui().set_working(s(says.unwrap_or_default()));
    }

    /// The page says what came of the queue and lists the folder as it is now.
    fn queue_ended(&self, outcome: &Outcome) {
        self.mods.borrow_mut().queue = None;
        let ui = self.mods_ui();
        ui.set_build_busy(false);
        ui.set_updating_all(false);
        ui.set_stopping(false);
        self.clear_browser_progress();
        self.show_queue();
        let says = s(outcome.says());
        if outcome.failed.is_empty() {
            self.app().set_success(says);
        } else {
            self.app().set_message(says);
        }
        self.fill_mods(None);
        self.rescan_browser(None);
    }

    /// Builds `spec` again off the UI thread over its build `file` in the mods folder `root`.
    fn rebuild_mod(&self, spec: &'static Spec, root: PathBuf, file: String, to: String) {
        self.mods_ui().set_build_busy(true);
        self.mods_ui().set_working(s(en("Updating {mod}…")));
        self.mods_ui().set_working_mod(s(spec.name));
        self.app().set_message(s(worded(&self.ui, en("Updating {mod}…"), &[("mod", spec.name)])));
        std::thread::spawn(move || {
            let result = mod_builds::build_for_running(spec, &root).map_err(|why| format!("{why:#}"));
            post(move |app| app.mod_updated(spec, file, &to, result));
        });
    }

    /// What follows [`Self::rebuild_mod`]: the page says what it is now, or why it is as it was.
    pub(super) fn mod_updated(&self, spec: &Spec, file: String, to: &str, result: Result<(), String>) {
        self.mods_ui().set_build_busy(false);
        self.mods_ui().set_working(s(""));
        match result {
            Ok(()) => {
                self.app().set_message(s(""));
                let done = worded(&self.ui, en("{mod} updated to {version}."), &[("mod", spec.name)]);
                self.app().set_success(s(locale::fill(&done, "version", to)));
                self.fill_mods(Some(file));
            }
            Err(why) => {
                self.app().set_message(s(why));
                self.fill_mods(None);
            }
        }
    }
}

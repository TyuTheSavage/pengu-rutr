//! Keeping the Mods page tidy: the order of its lists, the starred mods, and removing the mods that
//! Browse installed.
use std::path::PathBuf;
use std::rc::Rc;

use pengvin_gui::locale::en;
use pengvin_gui::slint::{Model, ModelRc, VecModel};
use pengvin_gui::{ModEntry, RemovalChoice};
use pengvin_runtime::mods::discover_packages;

use super::super::{App, s, worded};
use super::count;
use crate::mod_browser;

/// What the removal dialog asks about, kept until it is answered.
#[derive(Default)]
pub(super) struct Removal {
    root: PathBuf,
    mods: Vec<Going>,
    /// The mods that are on: each one's name, and the ids it requires.
    users: Vec<(String, Vec<String>)>,
    /// They were picked for being off: one switched on since stays.
    unused: bool,
}

struct Going {
    id: String,
    name: String,
    /// Unticked in the dialog, it stays.
    ticked: bool,
}

impl Removal {
    fn ticked(&self) -> impl Iterator<Item = &Going> {
        self.mods.iter().filter(|going| going.ticked)
    }

    /// The mods that are on and need a ticked one.
    fn needed_by(&self) -> String {
        let going = |id: &String| self.ticked().any(|going| going.id == *id);
        let names: Vec<&str> =
            self.users.iter().filter(|(_, requires)| requires.iter().any(going)).map(|(name, _)| name.as_str()).collect();
        names.join(", ")
    }

    /// Removes the mods: the names of those it did, and why the others are still there.
    fn carry_out(self) -> (Vec<String>, Vec<String>) {
        let plan = discover_packages(&self.root);
        let on = |id: &str| plan.all.iter().any(|found| found.id == id && found.enabled);
        let (mut removed, mut failed) = (Vec::new(), Vec::new());
        for Going { id, name, .. } in self.mods.into_iter().filter(|going| going.ticked && (!self.unused || !on(&going.id))) {
            match mod_browser::remove_mod(&self.root, &id) {
                Ok(()) => removed.push(name),
                Err(why) => failed.push(format!("{name}: {why:#}")),
            }
        }
        (removed, failed)
    }
}

/// Sorts the Installed list by name, the mods that are on ahead of the others when `enabled_first`.
/// The mods PengVIn has yet to build stay under their heading, after the rest.
pub(super) fn arrange(rows: &mut [ModEntry], enabled_first: bool) {
    rows.sort_by_cached_key(|row| (row.offered, enabled_first && !row.enabled, row.title.to_lowercase()));
}

/// Whether Remove disabled mods takes `row`.
pub(super) fn unused(row: &ModEntry) -> bool {
    row.removable && !row.enabled
}

impl App {
    fn star_mod(&self, id: &str, on: bool) {
        let saved = self.state.borrow_mut().preferences.set_favorite_mod(id, on);
        self.mods_kept(saved);
    }

    /// Shows both lists again after a preference they follow was saved, or says why it was not.
    fn mods_kept(&self, saved: Result<(), crate::run::failure::Failure>) {
        if let Err(failure) = saved {
            self.app().set_message(s(failure.message()));
        }
        self.show_order();
        self.show_mods(None);
        self.show_readme(false);
        self.show_browser(None);
    }

    fn show_order(&self) {
        let ui = self.mods_ui();
        let state = self.state.borrow();
        ui.set_enabled_first(state.preferences.enabled_mods_first());
        ui.set_newest_first(state.preferences.newest_mods_first());
    }

    /// Asks before removing the row `file`, or with none, every mod from Browse that is off.
    fn ask_remove_mods(&self, file: &str) {
        let ui = self.mods_ui();
        let removal = {
            let shelf = self.mods.borrow();
            let Some(root) = shelf.root.clone() else { return };
            let wanted = |row: &&ModEntry| if file.is_empty() { unused(row) } else { row.removable && row.file == file };
            let mods: Vec<Going> = shelf
                .all
                .iter()
                .filter(wanted)
                .map(|row| Going { id: row.id.to_string(), name: row.title.to_string(), ticked: true })
                .collect();
            let users = discover_packages(&root)
                .all
                .iter()
                .filter(|found| found.enabled && !mods.iter().any(|going| going.id == found.id))
                .map(|found| (found.name().to_owned(), found.requires.clone()))
                .collect();
            Removal { root, mods, users, unused: file.is_empty() }
        };
        if removal.mods.is_empty() {
            return;
        }
        let choices: Vec<_> = removal.mods.iter().map(|going| RemovalChoice { name: s(&going.name), ticked: true }).collect();
        ui.set_remove_choices(ModelRc::new(VecModel::from(choices)));
        self.mods.borrow_mut().removal = removal;
        self.show_ticked();
        ui.set_remove_open(true);
    }

    /// Ticks the dialog's mod at `index`, or takes its tick.
    fn tick_removal(&self, index: usize, ticked: bool) {
        let name = {
            let mut shelf = self.mods.borrow_mut();
            let Some(going) = shelf.removal.mods.get_mut(index) else { return };
            going.ticked = ticked;
            s(&going.name)
        };
        self.mods_ui().get_remove_choices().set_row_data(index, RemovalChoice { name, ticked });
        self.show_ticked();
    }

    /// How many of the dialog's mods are ticked, and the mods that need one of them.
    fn show_ticked(&self) {
        let ui = self.mods_ui();
        let shelf = self.mods.borrow();
        ui.set_remove_count(count(shelf.removal.ticked().count()));
        ui.set_remove_needed_by(s(shelf.removal.needed_by()));
    }

    /// Removes the mods the dialog asked about, off the UI thread: some hold hundreds of megabytes.
    fn remove_mods(&self) {
        let removal = std::mem::take(&mut self.mods.borrow_mut().removal);
        let ui = self.mods_ui();
        if removal.ticked().next().is_none() || !self.app().get_free() || ui.get_busy() || ui.get_build_busy() {
            return;
        }
        ui.set_build_busy(true);
        self.app().set_message(s(""));
        self.app().set_success(s(""));
        self.off_thread(
            false,
            move || removal.carry_out(),
            |app, (removed, failed)| {
                app.mods_ui().set_build_busy(false);
                match removed.as_slice() {
                    [] => {}
                    [name] => app.app().set_success(s(worded(&app.ui, en("Removed {mod}."), &[("mod", name)]))),
                    names => app.app().set_success(s(worded(&app.ui, en("Removed {count} mods."), &[("count", &names.len().to_string())]))),
                }
                app.app().set_message(s(failed.join(" ")));
                app.fill_mods(None);
            },
        );
    }

    pub(super) fn wire_tidy(self: &Rc<Self>) {
        let ui = self.mods_ui();
        self.show_order();
        let me = self.clone();
        ui.on_star(move |id, on| me.star_mod(&id, on));
        let me = self.clone();
        ui.on_sort_enabled_first(move |on| {
            let saved = me.state.borrow_mut().preferences.set_enabled_mods_first(on);
            me.mods_kept(saved);
        });
        let me = self.clone();
        ui.on_sort_newest_first(move |on| {
            let saved = me.state.borrow_mut().preferences.set_newest_mods_first(on);
            me.mods_kept(saved);
        });
        let me = self.clone();
        ui.on_ask_remove(move |file| me.ask_remove_mods(&file));
        let me = self.clone();
        ui.on_tick_removal(move |index, on| {
            if let Ok(index) = usize::try_from(index) {
                me.tick_removal(index, on);
            }
        });
        let me = self.clone();
        ui.on_remove(move || me.remove_mods());
    }
}

//! What an export holds or an import changes, picked by group or one setting at a time before it is written.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pengvin_core::config::{Entry, Shape, Source};
use pengvin_gui::locale::en;
use pengvin_gui::{AppWindow, TransferItem};
use toml::Value;

use super::view::{self, model, s, short};
use super::{Activity, App, worded};
use crate::graphics_ui;
use crate::settings::layout;
use crate::settings::transfer;

pub(super) struct Dialog {
    /// Import reads this file; None exports.
    from: Option<PathBuf>,
    /// The profile the dialog was opened on: it writes there or nowhere.
    profile: Option<String>,
    picks: Vec<Pick>,
    open: BTreeSet<String>,
    note: String,
    /// Why the last try imported nothing.
    refused: Option<&'static str>,
}

struct Pick {
    group: String,
    key: String,
    title: String,
    detail: String,
    /// None removes the key: the setting goes back to its default.
    value: Option<Value>,
    on: bool,
}

/// Each setting's title, shape and group, from the rows the Settings page lists where there is one.
struct Known<'a> {
    by_key: BTreeMap<&'a str, &'a Entry>,
}

impl<'a> Known<'a> {
    fn new(lists: impl IntoIterator<Item = &'a Entry>) -> Self {
        Self { by_key: lists.into_iter().map(|entry| (entry.key.as_str(), entry)).collect() }
    }

    fn title(&self, key: &str) -> String {
        self.by_key.get(key).map_or_else(|| key.to_owned(), |entry| entry.title.clone())
    }

    fn group(&self, key: &str) -> String {
        match layout::find(key) {
            Some((row, _)) => row.group.to_owned(),
            None => self.by_key.get(key).map_or("Other", |entry| view::group(entry)).to_owned(),
        }
    }

    /// The value as the Settings page names it.
    fn label(&self, key: &str, value: Option<&Value>) -> String {
        let Some(value) = value else { return en("Default").to_owned() };
        if let Some(Shape::Choice { options, .. }) = self.by_key.get(key).map(|entry| &entry.shape)
            && let Some(option) = options.iter().find(|option| graphics_ui::same(&option.value, value))
        {
            return option.label.to_string();
        }
        match value {
            Value::Boolean(true) => en("On").to_owned(),
            Value::Boolean(false) => en("Off").to_owned(),
            // The list offers its steps and the value set now, so another value is shown as the list shows one.
            Value::Integer(degrees) if key.starts_with("display.fov_") => format!("{degrees}°"),
            Value::Table(_) if key == "input.key_binds" => en("Custom bindings").to_owned(),
            Value::String(text) if key == "input.key_binds" && text == "built-in" => en("Built-in bindings").to_owned(),
            other => view::plain(other),
        }
    }
}

/// One of two English sentences by the count, the second with the count in its `{count}`, in the window's language.
fn counted(ui: &AppWindow, count: usize, one: &str, many: &str, values: &[(&str, &str)]) -> String {
    let count = count.to_string();
    let mut all = vec![("count", count.as_str())];
    all.extend_from_slice(values);
    worded(ui, if count == "1" { one } else { many }, &all)
}

/// A sentence about a profile, in one English wording for the default profile and one naming the profile in its
/// `{name}`, so each translates whole.
fn about_profile(ui: &AppWindow, profile: Option<&str>, default: &str, named: &str, values: &[(&str, &str)]) -> String {
    let mut all = vec![("name", profile.unwrap_or_default())];
    all.extend_from_slice(values);
    worded(ui, if profile.is_some() { named } else { default }, &all)
}

fn sorted(mut picks: Vec<Pick>) -> Vec<Pick> {
    picks.sort_by_key(|pick| layout::GROUPS.iter().position(|name| *name == pick.group).unwrap_or(layout::GROUPS.len()));
    picks
}

impl Dialog {
    fn groups(&self) -> Vec<&str> {
        let mut groups: Vec<&str> = Vec::new();
        for pick in &self.picks {
            if !groups.contains(&pick.group.as_str()) {
                groups.push(&pick.group);
            }
        }
        groups
    }

    fn items(&self, ui: &AppWindow) -> Vec<TransferItem> {
        let mut items = Vec::new();
        for group in self.groups() {
            let members: Vec<&Pick> = self.picks.iter().filter(|pick| pick.group == group).collect();
            let on = members.iter().filter(|pick| pick.on).count();
            let open = self.open.contains(group);
            items.push(TransferItem {
                group: s(group),
                key: s(""),
                title: s(group),
                detail: s(if on == members.len() {
                    counted(ui, on, en("1 setting"), en("{count} settings"), &[])
                } else {
                    counted(ui, members.len(), en("{on} of 1 setting"), en("{on} of {count} settings"), &[("on", &on.to_string())])
                }),
                heading: true,
                on: on == members.len(),
                some: on > 0 && on < members.len(),
                open,
            });
            if open {
                items.extend(members.iter().map(|pick| TransferItem {
                    group: s(group),
                    key: s(&pick.key),
                    title: s(&pick.title),
                    detail: s(&pick.detail),
                    heading: false,
                    on: pick.on,
                    some: false,
                    open: false,
                }));
            }
        }
        items
    }

    fn toggle(&mut self, item: &TransferItem, on: bool) {
        for pick in &mut self.picks {
            if pick.group == item.group.as_str() && (item.heading || pick.key == item.key.as_str()) {
                pick.on = on;
            }
        }
    }

    fn picked(&self) -> Vec<(String, Option<Value>)> {
        self.picks.iter().filter(|pick| pick.on).map(|pick| (pick.key.clone(), pick.value.clone())).collect()
    }
}

impl App {
    /// The entries the Settings page lists, for the names the dialog shows.
    fn listed(&self) -> Vec<Entry> {
        let state = self.state.borrow();
        let Some(loaded) = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()) else { return Vec::new() };
        loaded.entries.iter().chain(loaded.graphics.iter().map(|row| &row.entry)).cloned().collect()
    }

    pub(super) fn import_saves(&self) {
        if self.state.borrow().activity != Activity::Idle {
            return;
        }
        let resolved = match self.profile_now() {
            Ok(resolved) => resolved,
            Err(failure) => return self.app().set_message(s(failure.message())),
        };
        let Some(game) = resolved.settings.game.clone() else {
            return self.app().set_message(s(en("Choose the title folder first.")));
        };
        let Some(from) = pengvin_gui::pick_folder(&worded(&self.ui, en("Import saves"), &[])) else { return };
        let saves = resolved.settings.paths.saves.to_path_buf();
        let stamp = crate::run::clock::compact(crate::run::clock::now());
        match pengvin_hle::modules::import_saves(&game, &saves, &from, &stamp) {
            Ok(done) => match view::imported_saves(&done) {
                Ok(text) => self.success(text),
                Err(text) => self.app().set_message(s(text)),
            },
            Err(error) => self.app().set_message(s(worded(&self.ui, en("Couldn’t import saves: {error}"), &[("error", &error.to_string())]))),
        }
        self.refresh();
    }

    pub(super) fn open_export(&self) {
        let resolved = match self.profile_now() {
            Ok(resolved) => resolved,
            Err(failure) => return self.app().set_message(s(failure.message())),
        };
        let (all, listed) = (resolved.entries(), self.listed());
        let known = Known::new(all.iter().chain(&listed));
        let picks = transfer::exported(&resolved)
            .into_iter()
            .map(|(key, value)| Pick {
                group: known.group(&key),
                title: known.title(&key),
                detail: known.label(&key, Some(&value)),
                value: Some(value),
                on: true,
                key,
            })
            .collect();
        self.show_dialog(Dialog { from: None, profile: resolved.profile, picks: sorted(picks), open: BTreeSet::new(), note: String::new(), refused: None });
    }

    /// The settings the file would change in the open profile: those it sets on, those it leaves at default off.
    /// A file that sets the graphics preset takes its graphics values along: the preset alone over the profile's own
    /// values would not give the file's look. Settings the profile already has as the file does are left out.
    pub(super) fn open_import(&self, file: &Path) {
        let read = self.profile_now().map_err(|failure| failure.message().to_owned()).and_then(|resolved| {
            let import = transfer::import(&transfer::read(file)?, &resolved)?;
            Ok((import, resolved))
        });
        let (import, resolved) = match read {
            Ok(read) => read,
            Err(why) => return self.app().set_message(s(why)),
        };
        let own = resolved.profile.clone().map_or(Source::File, Source::Profile);
        let (all, listed) = (resolved.entries(), self.listed());
        let known = Known::new(all.iter().chain(&listed));
        let preset = import.changes.iter().any(|change| change.key == "graphics.preset" && change.given);
        let mut same = 0;
        let mut picks = Vec::new();
        for transfer::Change { key, value, given } in import.changes {
            let entry = all.iter().find(|entry| entry.key == key);
            let now = entry.and_then(|entry| entry.value.as_ref());
            let unchanged = match &value {
                Some(value) => now.is_some_and(|now| graphics_ui::same(now, value)),
                // Removing a key the profile does not set changes nothing.
                None => entry.is_none_or(|entry| entry.source != own),
            };
            if unchanged {
                same += usize::from(given);
                continue;
            }
            picks.push(Pick {
                group: known.group(&key),
                title: known.title(&key),
                // Two values, not a sentence: each is translated on its own.
                detail: format!(
                    "{} → {}",
                    worded(&self.ui, &known.label(&key, now), &[]),
                    worded(&self.ui, &known.label(&key, value.as_ref()), &[]),
                ),
                on: given || (preset && key.starts_with("graphics.")),
                key,
                value,
            });
        }
        let mut notes = Vec::new();
        if same > 0 {
            notes.push(counted(&self.ui, same, en("1 setting already matches the file."), en("{count} settings already match the file."), &[]));
        }
        if !import.refused.is_empty() {
            let keys = import.refused.join(", ");
            notes.push(worded(&self.ui, en("Left out, as this version refuses the value: {keys}."), &[("keys", &keys)]));
        }
        if import.unknown > 0 {
            notes.push(counted(
                &self.ui,
                import.unknown,
                en("1 setting not in this version is skipped."),
                en("{count} settings not in this version are skipped."),
                &[],
            ));
        }
        let note = notes.join(" ");
        if picks.is_empty() && import.refused.is_empty() {
            return self.success(about_profile(
                &self.ui,
                resolved.profile.as_deref(),
                en("Nothing to import: the default profile has these settings already."),
                en("Nothing to import: profile {name} has these settings already."),
                &[],
            ));
        }
        if picks.is_empty() {
            return self.app().set_message(s(worded(&self.ui, en("Nothing to import. {note}"), &[("note", &note)])));
        }
        self.show_dialog(Dialog { from: Some(file.to_owned()), profile: resolved.profile, picks: sorted(picks), open: BTreeSet::new(), note, refused: None });
    }

    fn show_dialog(&self, dialog: Dialog) {
        self.app().set_message(s(""));
        *self.transfer.borrow_mut() = Some(dialog);
        self.show_transfer();
    }

    fn show_transfer(&self) {
        let app = self.app();
        let dialog = self.transfer.borrow();
        let Some(dialog) = dialog.as_ref() else {
            app.set_transfer_open(false);
            app.set_transfer_items(Default::default());
            return;
        };
        let profile = dialog.profile.as_deref();
        app.set_transfer_import(dialog.from.is_some());
        app.set_transfer_title(s(match dialog.from {
            Some(_) => en("Import settings"),
            None => en("Export settings"),
        }));
        app.set_transfer_source(s(match &dialog.from {
            Some(file) => {
                let file = file.file_name().unwrap_or_default().to_string_lossy();
                about_profile(&self.ui, profile, en("From {file} into the default profile"), en("From {file} into profile {name}"), &[("file", &file)])
            }
            None => about_profile(&self.ui, profile, en("From the default profile"), en("From profile {name}"), &[]),
        }));
        app.set_transfer_note(s(match dialog.refused {
            Some(why) if dialog.note.is_empty() => worded(&self.ui, why, &[]),
            Some(why) => format!("{}\n{}", worded(&self.ui, why, &[]), dialog.note),
            None => dialog.note.clone(),
        }));
        app.set_transfer_items(model(dialog.items(&self.ui)));
        app.set_transfer_picked(i32::try_from(dialog.picked().len()).unwrap_or(i32::MAX));
        app.set_transfer_open(true);
    }

    fn apply_transfer(&self) {
        let Some(mut dialog) = self.transfer.borrow_mut().take() else { return };
        let picked = dialog.picked();
        if picked.is_empty() {
            *self.transfer.borrow_mut() = Some(dialog);
            return;
        }
        let profile = dialog.profile.clone();
        if dialog.from.is_some() {
            let file = {
                let state = self.state.borrow();
                let snapshot = state.snapshot.as_ref().filter(|snapshot| snapshot.profile == dialog.profile);
                match (state.activity, snapshot) {
                    _ if state.profile != dialog.profile => Err(None),
                    (Activity::Idle, Some(snapshot)) => Ok(snapshot.file()),
                    (Activity::Idle, None) => Err(Some(en("Not imported: the profile was still loading. Try again."))),
                    (Activity::Playing, _) => Err(Some(en("Not imported: the title was running. Try again after it closes."))),
                    _ => Err(Some(en("Not imported: the launcher was busy. Try again when it is done."))),
                }
            };
            let file = match file {
                Ok(file) => file,
                Err(Some(why)) => {
                    dialog.refused = Some(why);
                    *self.transfer.borrow_mut() = Some(dialog);
                    return self.show_transfer();
                }
                Err(None) => {
                    self.show_transfer();
                    return self.app().set_message(s(en("Settings not imported. Reopen the profile and try again.")));
                }
            };
            let changes: Vec<(&str, Option<&Value>)> = picked.iter().map(|(key, value)| (key.as_str(), value.as_ref())).collect();
            let result = self.save(&file, &changes);
            self.show_transfer();
            let ok = result.is_ok();
            self.wrote(result);
            if ok {
                let count = picked.len().to_string();
                let said = match (picked.len(), profile.is_some()) {
                    (1, false) => en("1 setting imported into the default profile."),
                    (_, false) => en("{count} settings imported into the default profile."),
                    (1, true) => en("1 setting imported into profile {name}."),
                    (_, true) => en("{count} settings imported into profile {name}."),
                };
                self.success(worded(&self.ui, said, &[("count", &count), ("name", profile.as_deref().unwrap_or_default())]));
            }
            return;
        }
        let values: Vec<(String, Value)> = picked.into_iter().filter_map(|(key, value)| Some((key, value?))).collect();
        let name = match &dialog.profile {
            Some(profile) => format!("pengvin-{profile}.toml"),
            None => "pengvin-settings.toml".to_owned(),
        };
        let Some(destination) = pengvin_gui::pick_save_file(&worded(&self.ui, en("Export settings"), &[]), &name) else {
            *self.transfer.borrow_mut() = Some(dialog);
            return;
        };
        let written = transfer::export(&values).and_then(|text| std::fs::write(&destination, text).map_err(|error| error.to_string()));
        self.show_transfer();
        match written {
            Ok(()) => self.success(counted(&self.ui, values.len(), en("1 setting saved to {path}"), en("{count} settings saved to {path}"), &[("path", &short(&destination))])),
            Err(why) => self.app().set_message(s(worded(&self.ui, en("Couldn’t export settings: {error}"), &[("error", &why)]))),
        }
    }

    pub(super) fn wire_transfer(self: &Rc<Self>) {
        let app = self.app();
        let me = self.clone();
        app.on_transfer_toggle(move |item, on| {
            if let Some(dialog) = me.transfer.borrow_mut().as_mut() {
                dialog.toggle(&item, on);
            }
            me.show_transfer();
        });
        let me = self.clone();
        app.on_transfer_expand(move |group| {
            if let Some(dialog) = me.transfer.borrow_mut().as_mut()
                && !dialog.open.remove(group.as_str())
            {
                dialog.open.insert(group.to_string());
            }
            me.show_transfer();
        });
        let me = self.clone();
        app.on_transfer_all(move |on| {
            if let Some(dialog) = me.transfer.borrow_mut().as_mut() {
                for pick in &mut dialog.picks {
                    pick.on = on;
                }
            }
            me.show_transfer();
        });
        let me = self.clone();
        app.on_transfer_apply(move || me.apply_transfer());
        let me = self.clone();
        app.on_transfer_cancel(move || {
            me.transfer.borrow_mut().take();
            me.show_transfer();
        });
    }
}

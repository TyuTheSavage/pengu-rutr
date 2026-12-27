//! What an export holds or an import changes, picked by group or one setting at a time before it is written,
//! both for settings files and for Fluxer-friendly copy-paste strings.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pengvin_core::config::{Entry, Shape, Source};
use pengvin_gui::locale::en;
use pengvin_gui::slint::Model;
use pengvin_gui::{AppWindow, TransferItem};
use toml::Value;

use super::view::{self, model, s, short};
use super::{Activity, App, worded};
use crate::graphics_ui;
use crate::settings::{self, Resolved, Settings, layout, transfer};

#[derive(Default)]
pub(super) struct TransferState {
    dialog: Option<Dialog>,
    share_export: Option<ShareExport>,
}

enum Mode {
    ExportFile,
    ExportText,
    ImportFile(PathBuf),
    ImportText(ImportTarget),
}

enum ImportTarget {
    Current,
    NewProfile { name: String, separate_saves: bool },
}

struct Dialog {
    mode: Mode,
    /// The profile the dialog was opened on (or the new profile name for ImportText/NewProfile).
    profile: Option<String>,
    picks: Vec<Pick>,
    open: BTreeSet<String>,
    note: String,
    /// Why the last try imported nothing.
    refused: Option<&'static str>,
}

struct ShareExport {
    profile: Option<String>,
    settings: Settings,
    monitor_size: Option<(u32, u32)>,
    picks: Vec<Pick>,
    open: BTreeSet<String>,
    include_summary: bool,
    include_hardware: bool,
    hardware: String,
}

#[derive(Clone)]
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

impl Mode {
    fn is_import(&self) -> bool {
        matches!(self, Self::ImportFile(_) | Self::ImportText(_))
    }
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

impl ShareExport {
    fn picked_values(&self) -> Vec<(String, Value)> {
        self.picks
            .iter()
            .filter(|pick| pick.on)
            .filter_map(|pick| Some((pick.key.clone(), pick.value.clone()?)))
            .collect()
    }
}

impl App {
    /// The entries the Settings page lists, for the names the dialog shows.
    fn listed(&self) -> Vec<Entry> {
        let state = self.state.borrow();
        let Some(loaded) = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()) else { return Vec::new() };
        loaded.entries.iter().chain(loaded.graphics.iter().map(|row| &row.entry)).cloned().collect()
    }

    fn selected_gpu_label(&self) -> Option<String> {
        let index = usize::try_from(self.app().get_gpu()).ok()?;
        self.app()
            .get_gpus()
            .row_data(index)
            .map(|name| name.to_string())
            .filter(|name| !name.is_empty())
    }

    fn selected_monitor_size(&self) -> Option<(u32, u32)> {
        let state = self.state.borrow();
        if let Some(chosen) = state.monitor()
            && let Some(idx) = state.monitors.iter().position(|(port, _)| port == chosen)
            && let Some(size) = state.monitor_sizes.get(idx).copied().flatten()
        {
            return Some(size);
        }
        state.monitor_sizes.iter().copied().flatten().next()
    }

    fn build_export_picks(&self, resolved: &Resolved, select: impl Fn(&str) -> bool) -> Vec<Pick> {
        let (all, listed) = (resolved.entries(), self.listed());
        let known = Known::new(all.iter().chain(&listed));
        let picks = transfer::exported(resolved)
            .into_iter()
            .map(|(key, value)| {
                let group = known.group(&key);
                let on = select(&group);
                Pick {
                    title: known.title(&key),
                    detail: known.label(&key, Some(&value)),
                    value: Some(value),
                    on,
                    group,
                    key,
                }
            })
            .collect();
        sorted(picks)
    }

    fn build_import_dialog(&self, import: transfer::Import, resolved: &Resolved, mode: Mode) -> Result<Dialog, Result<String, String>> {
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
            let (one, many) = match &mode {
                Mode::ImportFile(_) => (en("1 setting already matches the file."), en("{count} settings already match the file.")),
                _ => (en("1 setting already matches this config."), en("{count} settings already match this config.")),
            };
            notes.push(counted(&self.ui, same, one, many, &[]));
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
            let msg = match &mode {
                Mode::ImportText(ImportTarget::NewProfile { .. }) => {
                    worded(&self.ui, en("Nothing to import: your base settings already match this config."), &[])
                }
                _ => about_profile(
                    &self.ui,
                    resolved.profile.as_deref(),
                    en("Nothing to import: the default profile has these settings already."),
                    en("Nothing to import: profile {name} has these settings already."),
                    &[],
                ),
            };
            return Err(Ok(msg));
        }
        if picks.is_empty() {
            return Err(Err(worded(&self.ui, en("Nothing to import. {note}"), &[("note", &note)])));
        }
        Ok(Dialog { mode, profile: resolved.profile.clone(), picks: sorted(picks), open: BTreeSet::new(), note, refused: None })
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
        let picks = self.build_export_picks(&resolved, |_| true);
        self.show_dialog(Dialog {
            mode: Mode::ExportFile,
            profile: resolved.profile,
            picks,
            open: BTreeSet::new(),
            note: String::new(),
            refused: None,
        });
    }

    pub(super) fn open_share_export(&self) {
        let resolved = match self.profile_now() {
            Ok(resolved) => resolved,
            Err(failure) => return self.app().set_message(s(failure.message())),
        };
        let mut picks = self.build_export_picks(&resolved, transfer::default_share_group);
        if !picks.iter().any(|pick| pick.on) {
            for pick in &mut picks {
                pick.on = true;
            }
        }
        let gpu = self.selected_gpu_label();
        let hardware = transfer::detect_hardware(gpu.as_deref());
        let monitor_size = self.selected_monitor_size();
        self.app().set_message(s(""));
        {
            let mut state = self.transfer.borrow_mut();
            state.dialog = None;
            state.share_export = Some(ShareExport {
                profile: resolved.profile,
                settings: resolved.settings,
                monitor_size,
                picks,
                open: BTreeSet::new(),
                include_summary: true,
                include_hardware: true,
                hardware,
            });
        }
        self.show_transfer();
        self.show_share_export();
    }

    pub(super) fn open_share_import(&self) {
        let app = self.app();
        app.set_message(s(""));
        app.set_share_import_text(s(""));
        app.set_share_import_new_profile(false);
        app.set_share_import_profile_name(s(""));
        app.set_share_import_separate_saves(false);
        app.set_share_import_error(s(""));
        app.set_share_import_open(true);
    }

    pub(super) fn review_share_import(&self, text: &str, new_profile: bool, profile_name_raw: &str, separate_saves: bool) {
        let app = self.app();
        let activity = self.state.borrow().activity;
        match activity {
            Activity::Idle => {}
            Activity::Playing => return app.set_share_import_error(s(worded(&self.ui, en("Try again after the title closes."), &[]))),
            _ => return app.set_share_import_error(s(worded(&self.ui, en("The launcher is busy. Try again when it is done."), &[]))),
        }

        let target_name = profile_name_raw.trim();
        if new_profile && (!settings::valid_profile(target_name) || target_name == "default") {
            return app.set_share_import_error(s(worded(
                &self.ui,
                en("Profile names use lowercase letters, digits, '.', '-' or '_'."),
                &[],
            )));
        }

        let decoded = match transfer::decode_share(text) {
            Ok(toml_text) => toml_text,
            Err(why) => return app.set_share_import_error(s(why)),
        };

        let (resolved, mode) = if new_profile {
            let config = self.state.borrow().config.clone();
            let resolved = match settings::preview_new_profile(config.as_deref(), target_name) {
                Ok(resolved) => resolved,
                Err(failure) => return app.set_share_import_error(s(failure.message())),
            };
            if resolved.profiles.iter().any(|existing| existing == target_name) {
                return app.set_share_import_error(s(worded(
                    &self.ui,
                    en("Profile {name} already exists."),
                    &[("name", target_name)],
                )));
            }
            (resolved, Mode::ImportText(ImportTarget::NewProfile { name: target_name.to_owned(), separate_saves }))
        } else {
            let resolved = match self.profile_now() {
                Ok(resolved) => resolved,
                Err(failure) => return app.set_share_import_error(s(failure.message())),
            };
            (resolved, Mode::ImportText(ImportTarget::Current))
        };

        let import = match transfer::import(&decoded, &resolved) {
            Ok(import) => import,
            Err(why) => return app.set_share_import_error(s(why)),
        };

        match self.build_import_dialog(import, &resolved, mode) {
            Ok(dialog) => {
                app.set_share_import_open(false);
                app.set_share_import_error(s(""));
                self.show_dialog(dialog);
            }
            Err(Ok(success)) => {
                app.set_share_import_open(false);
                app.set_share_import_error(s(""));
                self.success(success);
            }
            Err(Err(error)) => app.set_share_import_error(s(error)),
        }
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
        match self.build_import_dialog(import, &resolved, Mode::ImportFile(file.to_owned())) {
            Ok(dialog) => self.show_dialog(dialog),
            Err(Ok(success)) => self.success(success),
            Err(Err(error)) => self.app().set_message(s(error)),
        }
    }

    fn show_dialog(&self, dialog: Dialog) {
        self.app().set_message(s(""));
        self.transfer.borrow_mut().dialog = Some(dialog);
        self.show_transfer();
    }

    fn show_share_export(&self) {
        let app = self.app();
        let state = self.transfer.borrow();
        let Some(share) = state.share_export.as_ref().filter(|_| state.dialog.is_none()) else {
            app.set_share_export_open(false);
            return;
        };
        let picked = share.picked_values();
        app.set_share_export_source(s(about_profile(
            &self.ui,
            share.profile.as_deref(),
            en("From the default profile"),
            en("From profile {name}"),
            &[],
        )));
        app.set_share_export_picked(i32::try_from(picked.len()).unwrap_or(i32::MAX));
        app.set_share_export_summary(share.include_summary);
        app.set_share_export_hardware_on(share.include_hardware);
        if app.get_share_export_hardware().as_str() != share.hardware {
            app.set_share_export_hardware(s(&share.hardware));
        }
        if picked.is_empty() {
            app.set_share_export_preview(s(""));
            app.set_share_export_error(s(worded(&self.ui, en("Choose at least one setting to share."), &[])));
        } else {
            match transfer::encode_share(&picked) {
                Ok(token) => {
                    let summary = share
                        .include_summary
                        .then(|| transfer::summarize_share(&picked, &share.settings, share.monitor_size));
                    let hardware = share.include_hardware.then_some(share.hardware.as_str());
                    let preview = transfer::format_share_post(summary.as_deref(), hardware, &token);
                    app.set_share_export_preview(s(preview));
                    app.set_share_export_error(s(""));
                }
                Err(why) => {
                    app.set_share_export_preview(s(""));
                    app.set_share_export_error(s(why));
                }
            }
        }
        app.set_share_export_open(true);
    }

    fn show_transfer(&self) {
        let app = self.app();
        let state = self.transfer.borrow();
        let Some(dialog) = state.dialog.as_ref() else {
            app.set_transfer_open(false);
            app.set_transfer_items(Default::default());
            app.set_transfer_apply_label(s(""));
            return;
        };
        let profile = dialog.profile.as_deref();
        app.set_transfer_import(dialog.mode.is_import());
        app.set_transfer_title(s(match &dialog.mode {
            Mode::ExportFile => en("Export settings"),
            Mode::ExportText => en("Choose settings to share"),
            Mode::ImportFile(_) | Mode::ImportText(_) => en("Import settings"),
        }));
        app.set_transfer_source(s(match &dialog.mode {
            Mode::ImportFile(file) => {
                let file = file.file_name().unwrap_or_default().to_string_lossy();
                about_profile(&self.ui, profile, en("From {file} into the default profile"), en("From {file} into profile {name}"), &[("file", &file)])
            }
            Mode::ImportText(ImportTarget::Current) => about_profile(
                &self.ui,
                profile,
                en("From pasted config into the default profile"),
                en("From pasted config into profile {name}"),
                &[],
            ),
            Mode::ImportText(ImportTarget::NewProfile { name, .. }) => {
                worded(&self.ui, en("From pasted config into new profile {name}"), &[("name", name)])
            }
            Mode::ExportFile | Mode::ExportText => about_profile(&self.ui, profile, en("From the default profile"), en("From profile {name}"), &[]),
        }));
        app.set_transfer_apply_label(s(match &dialog.mode {
            Mode::ExportText => en("Done"),
            _ => "",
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
        let Some(mut dialog) = self.transfer.borrow_mut().dialog.take() else { return };
        let picked = dialog.picked();
        if picked.is_empty() {
            self.transfer.borrow_mut().dialog = Some(dialog);
            return;
        }
        let profile = dialog.profile.clone();
        match &dialog.mode {
            Mode::ExportText => {
                if let Some(share) = self.transfer.borrow_mut().share_export.as_mut() {
                    share.picks = dialog.picks;
                    share.open = dialog.open;
                }
                self.show_transfer();
                self.show_share_export();
            }
            Mode::ImportFile(_) | Mode::ImportText(ImportTarget::Current) => {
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
                        self.transfer.borrow_mut().dialog = Some(dialog);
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
            }
            Mode::ImportText(ImportTarget::NewProfile { name, separate_saves }) => {
                let name = name.clone();
                let separate_saves = *separate_saves;
                let file = {
                    let state = self.state.borrow();
                    match (state.activity, state.snapshot.as_ref()) {
                        (Activity::Idle, Some(snapshot)) => {
                            let exists = snapshot
                                .loaded
                                .as_ref()
                                .ok()
                                .is_some_and(|loaded| loaded.resolved.profiles.iter().any(|p| p == &name));
                            if exists {
                                Err(Some(en("Not imported: that profile already exists.")))
                            } else {
                                Ok(snapshot.file())
                            }
                        }
                        (Activity::Idle, None) => Err(Some(en("Not imported: settings were still loading. Try again."))),
                        (Activity::Playing, _) => Err(Some(en("Not imported: the title was running. Try again after it closes."))),
                        _ => Err(Some(en("Not imported: the launcher was busy. Try again when it is done."))),
                    }
                };
                let file = match file {
                    Ok(file) => file,
                    Err(Some(why)) => {
                        dialog.refused = Some(why);
                        self.transfer.borrow_mut().dialog = Some(dialog);
                        return self.show_transfer();
                    }
                    Err(None) => return self.show_transfer(),
                };
                if !self.flush_quick(false) {
                    self.transfer.borrow_mut().dialog = Some(dialog);
                    return self.show_transfer();
                }
                let saves = separate_saves.then(|| settings::profile_saves(&name));
                let changes: Vec<(&str, Option<&Value>)> = picked.iter().map(|(key, value)| (key.as_str(), value.as_ref())).collect();
                let result = settings::add_profile(&file, &name, saves.as_deref())
                    .and_then(|()| settings::write_all(&file, Some(&name), &changes));
                self.show_transfer();
                match result {
                    Ok(()) => {
                        self.state.borrow_mut().profile = Some(name.clone());
                        self.remember_profile();
                        self.wrote(Ok(()));
                        let count = picked.len().to_string();
                        let said = if picked.len() == 1 {
                            en("1 setting imported into profile {name}.")
                        } else {
                            en("{count} settings imported into profile {name}.")
                        };
                        self.success(worded(&self.ui, said, &[("count", &count), ("name", &name)]));
                    }
                    Err(failure) => self.wrote(Err(failure)),
                }
            }
            Mode::ExportFile => {
                let values: Vec<(String, Value)> = picked.into_iter().filter_map(|(key, value)| Some((key, value?))).collect();
                let name = match &dialog.profile {
                    Some(profile) => format!("pengvin-{profile}.toml"),
                    None => "pengvin-settings.toml".to_owned(),
                };
                let Some(destination) = pengvin_gui::pick_save_file(&worded(&self.ui, en("Export settings"), &[]), &name) else {
                    self.transfer.borrow_mut().dialog = Some(dialog);
                    return;
                };
                let written = transfer::export(&values).and_then(|text| std::fs::write(&destination, text).map_err(|error| error.to_string()));
                self.show_transfer();
                match written {
                    Ok(()) => self.success(counted(&self.ui, values.len(), en("1 setting saved to {path}"), en("{count} settings saved to {path}"), &[("path", &short(&destination))])),
                    Err(why) => self.app().set_message(s(worded(&self.ui, en("Couldn’t export settings: {error}"), &[("error", &why)]))),
                }
            }
        }
    }

    pub(super) fn wire_transfer(self: &Rc<Self>) {
        let app = self.app();
        let me = self.clone();
        app.on_transfer_toggle(move |item, on| {
            if let Some(dialog) = me.transfer.borrow_mut().dialog.as_mut() {
                dialog.toggle(&item, on);
            }
            me.show_transfer();
        });
        let me = self.clone();
        app.on_transfer_expand(move |group| {
            if let Some(dialog) = me.transfer.borrow_mut().dialog.as_mut()
                && !dialog.open.remove(group.as_str())
            {
                dialog.open.insert(group.to_string());
            }
            me.show_transfer();
        });
        let me = self.clone();
        app.on_transfer_all(move |on| {
            if let Some(dialog) = me.transfer.borrow_mut().dialog.as_mut() {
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
            let return_to_share = matches!(
                me.transfer.borrow_mut().dialog.take().map(|d| d.mode),
                Some(Mode::ExportText)
            );
            me.show_transfer();
            if return_to_share {
                me.show_share_export();
            }
        });

        let me = self.clone();
        app.on_export_share(move || me.open_share_export());
        let me = self.clone();
        app.on_import_share(move || me.open_share_import());
        let me = self.clone();
        app.on_share_export_toggle_summary(move |on| {
            if let Some(share) = me.transfer.borrow_mut().share_export.as_mut() {
                share.include_summary = on;
            }
            me.show_share_export();
        });
        let me = self.clone();
        app.on_share_export_toggle_hardware(move |on| {
            if let Some(share) = me.transfer.borrow_mut().share_export.as_mut() {
                share.include_hardware = on;
            }
            me.show_share_export();
        });
        let me = self.clone();
        app.on_share_export_set_hardware(move |text| {
            if let Some(share) = me.transfer.borrow_mut().share_export.as_mut() {
                share.hardware = text.to_string();
            }
            me.show_share_export();
        });
        let me = self.clone();
        app.on_share_export_edit_settings(move || {
            let dialog = {
                let state = me.transfer.borrow();
                let Some(share) = state.share_export.as_ref() else { return };
                Dialog {
                    mode: Mode::ExportText,
                    profile: share.profile.clone(),
                    picks: share.picks.clone(),
                    open: share.open.clone(),
                    note: String::new(),
                    refused: None,
                }
            };
            me.transfer.borrow_mut().dialog = Some(dialog);
            me.show_share_export();
            me.show_transfer();
        });
        let me = self.clone();
        app.on_share_export_close(move || {
            me.transfer.borrow_mut().share_export = None;
            me.show_share_export();
        });
        let me = self.clone();
        app.on_share_import_review(move |text, new_profile, name, separate_saves| {
            me.review_share_import(&text, new_profile, &name, separate_saves);
        });
        let me = self.clone();
        app.on_share_import_close(move || {
            let app = me.app();
            app.set_share_import_open(false);
            app.set_share_import_error(s(""));
        });
    }
}

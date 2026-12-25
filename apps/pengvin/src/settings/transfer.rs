//! A profile's settings as a file of its own, to keep or to give to someone else. What belongs to one computer
//! (folders, the card, the monitor) is in no such file, and reading one leaves it alone.

use std::path::Path;

use pengvin_core::config::{Entry, Origins, Section, Shape, Source};
use pengvin_game::graphics_settings::{Graphics, Preset};
use toml::Value;

use super::retired::{self, Part};
use super::{Resolved, Settings, console_preset, layout, parsed};

/// The key that marks a file as an export: every other key it holds is a setting.
const MARK: &str = "settings";
const KEY_BINDS: &str = "input.key_binds";
const PRESET: &str = "graphics.preset";
const CONSOLE: &str = "title.console";
const LARGEST: u64 = 1_048_576;

/// A setting a file can carry: one the Settings page lists, that is not of this computer.
fn movable(entry: &Entry) -> bool {
    let own = entry.shape == Shape::Path || entry.key == "display.monitor" || entry.key.starts_with("driver.");
    layout::find(&entry.key).is_some() && !entry.diagnostic && !own
}

/// Key bindings kept in a file of their own: a folder of this computer, like every other path.
fn binds_file(entry: &Entry) -> bool {
    entry.key == KEY_BINDS && entry.value.as_ref().and_then(Value::as_str).is_some_and(|text| text != "built-in")
}

/// The settings the open profile changes, its own and the ones it inherits. The graphics preset and the key bindings
/// are offered even at their defaults: the first depends on the console, and a file without the second leaves the
/// reader's own.
pub fn exported(resolved: &Resolved) -> Vec<(String, Value)> {
    resolved
        .entries()
        .into_iter()
        .filter(|entry| movable(entry) && !binds_file(entry))
        .filter(|entry| entry.source != Source::Default || matches!(entry.key.as_str(), PRESET | KEY_BINDS))
        .filter_map(|entry| Some((entry.key, entry.value?)))
        .collect()
}

/// A file holding `values`, some or all of [`exported`].
pub fn export(values: &[(String, Value)]) -> Result<String, String> {
    let mut table = toml::Table::new();
    for (key, value) in values {
        Part::set(&mut table, key, value.clone());
    }
    let body = toml::to_string(&table).map_err(|error| error.to_string())?;
    Ok(format!("{MARK} = \"pengvin\"\n\n{body}"))
}

#[derive(Debug, PartialEq)]
pub struct Change {
    pub key: String,
    /// None removes the key: the setting goes back to its default.
    pub value: Option<Value>,
    /// The file sets it; otherwise it is a setting the file leaves at its default.
    pub given: bool,
}

#[derive(Debug, PartialEq)]
pub struct Import {
    /// Every setting a file can carry, as the file has it.
    pub changes: Vec<Change>,
    /// How many settings of the file this build does not have.
    pub unknown: usize,
    /// The settings whose value in the file this build refuses.
    pub refused: Vec<String>,
}

pub fn read(file: &Path) -> Result<String, String> {
    let meta = file.metadata().map_err(|error| format!("Couldn’t open the file: {error}"))?;
    if !meta.is_file() || meta.len() > LARGEST {
        return Err("Choose a settings file up to 1 MB.".to_owned());
    }
    std::fs::read_to_string(file).map_err(|error| format!("Couldn’t read the file: {error}"))
}

fn leaves(table: &toml::Table) -> usize {
    table.values().map(|value| value.as_table().map_or(1, leaves)).sum()
}

/// What `text` changes in the open profile of `resolved`. A whole config.toml reads too, by its top part.
pub fn import(text: &str, resolved: &Resolved) -> Result<Import, String> {
    let mut table: toml::Table = text.parse().map_err(|error: toml::de::Error| format!("This isn’t a settings file: {}", error.message()))?;
    let mark = table.remove(MARK);
    table.remove("profile");
    retired::fold_config(&mut table);

    let mut defaults = Settings::default();
    defaults.apply_gpu_defaults(&Origins::default(), resolved.settings.driver.gpu);
    let preset = Part::get(&table, PRESET).and_then(|value| value.try_into::<Preset>().ok()).unwrap_or_else(|| {
        let console = Part::get(&table, CONSOLE).and_then(|value| value.try_into().ok());
        console_preset(console.unwrap_or(resolved.settings.title.console))
    });
    defaults.graphics = Graphics { preset, ..Graphics::preset_values(preset) };
    let mut entries = Vec::new();
    defaults.entries("", &Origins::default(), &mut entries);

    let (_, inherited) = resolved.inherited();
    let (mut changes, mut refused, mut found) = (Vec::new(), Vec::new(), false);
    for entry in &entries {
        let given = Part::get(&table, &entry.key);
        Part::remove(&mut table, &entry.key);
        if !movable(entry) {
            continue;
        }
        let (value, given) = match given {
            Some(value) => {
                found = true;
                let Ok(value) = parsed(&entry.key, &value.to_string()) else {
                    refused.push(entry.title.clone());
                    continue;
                };
                if binds_file(&Entry { value: Some(value.clone()), ..entry.clone() }) {
                    continue;
                }
                (Some(value), true)
            }
            None if entry.key == KEY_BINDS => continue,
            // A profile that only drops the key would take the base file's value instead of the default.
            None if *inherited.of(&entry.key) != Source::Default => (entry.value.clone(), false),
            None => (None, false),
        };
        changes.push(Change { key: entry.key.clone(), value, given });
    }
    if mark.is_none() && !found {
        return Err("This file has no settings to import.".to_owned());
    }
    Ok(Import { changes, unknown: if mark.is_some() { leaves(&table) } else { 0 }, refused })
}

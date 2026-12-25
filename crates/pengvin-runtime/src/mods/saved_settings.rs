//! Each mod's settings as it registered them the last time the title started with it, for the
//! launcher's Mods page. The title writes the record; the launcher reads it, and writes the values
//! the title then starts with.
//!
//! `<folder>/.pengvin/settings/<mod-id>.toml` holds one `[[setting]]` per setting but the buttons,
//! in the order the mod registered them:
//!
//! ```toml
//! [[setting]]
//! key = "scale"
//! label = "Scale"
//! description = "How large the badge is."
//! kind = "float"
//! default = 1.0
//! min = 0.5
//! max = 2.0
//! step = 0.05
//! ```
//!
//! `kind` is `bool`, `int`, `float` or `choice`; a choice has `options` instead of the range. The
//! values are in `.pengvin/config/<mod-id>.toml`, as the title keeps them: a setting never changed
//! is not there, and one the file has wrong is at its default, or inside its range.
//!
//! A setting whose key is `<switch>.<name>` belongs to the bool setting `<switch>` of the same
//! mod, and is switched off with it, or with a switch that one belongs to in turn: the page shows
//! it greyed out.
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use super::{ConfigKind, ModConfigRow};
use super::packages::{is_valid_mod_id, write_file_atomic};

/// One setting of a mod, at the value the title will start with.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedSetting {
    pub key: String,
    pub label: String,
    pub description: String,
    pub kind: ConfigKind,
    /// The switch it belongs to is off.
    pub switched_off: bool,
}

/// The keys of the switches a setting belongs to, from its own: the one right above it first.
fn switches_of(key: &str) -> impl Iterator<Item = &str> {
    key.rmatch_indices('.').map(|(at, _)| &key[..at])
}

/// A value for [`save_setting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SavedValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Choice(u32),
}

fn record_path(folder: &Path, mod_id: &str) -> PathBuf {
    folder
        .join(".pengvin")
        .join("settings")
        .join(format!("{mod_id}.toml"))
}

fn values_path(folder: &Path, mod_id: &str) -> PathBuf {
    folder
        .join(".pengvin")
        .join("config")
        .join(format!("{mod_id}.toml"))
}

fn record(items: &[ModConfigRow]) -> toml::Table {
    let settings = items
        .iter()
        .filter_map(|item| {
            let mut setting = toml::Table::new();
            let mut put = |name: &str, value: toml::Value| setting.insert(name.to_owned(), value);
            put("key", item.key.clone().into());
            put("label", item.label.clone().into());
            put("description", item.description.clone().into());
            match &item.kind {
                ConfigKind::Bool { default, .. } => {
                    put("kind", "bool".into());
                    put("default", (*default).into());
                }
                ConfigKind::Int {
                    default,
                    min,
                    max,
                    step,
                    ..
                } => {
                    put("kind", "int".into());
                    put("default", (*default).into());
                    put("min", (*min).into());
                    put("max", (*max).into());
                    put("step", (*step).into());
                }
                ConfigKind::Float {
                    default,
                    min,
                    max,
                    step,
                    ..
                } => {
                    put("kind", "float".into());
                    put("default", (*default).into());
                    put("min", (*min).into());
                    put("max", (*max).into());
                    put("step", (*step).into());
                }
                ConfigKind::Choice {
                    default, options, ..
                } => {
                    put("kind", "choice".into());
                    put("default", i64::from(*default).into());
                    put("options", options.clone().into());
                }
                // A button acts in the running title only.
                ConfigKind::Button => return None,
            }
            Some(toml::Value::Table(setting))
        })
        .collect::<Vec<_>>();
    let mut table = toml::Table::new();
    table.insert("setting".to_owned(), toml::Value::Array(settings));
    table
}

/// Records the settings `mod_id` registered at this start, or forgets the ones of an earlier
/// start when it registered none.
pub(super) fn write(folder: &Path, mod_id: &str, items: &[ModConfigRow]) {
    // The name becomes a file's: one that is no mod's could point out of the folder.
    if !is_valid_mod_id(mod_id) {
        return;
    }
    let path = record_path(folder, mod_id);
    let record = record(items);
    if record["setting"].as_array().is_none_or(Vec::is_empty) {
        if let Err(why) = fs::remove_file(&path)
            && why.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(path = %path.display(), mod_id, %why, "mods: could not remove the settings record");
        }
        return;
    }
    let written = toml::to_string_pretty(&record)
        .context("serializing")
        .and_then(|text| write_file_atomic(&path, text.as_bytes()));
    if let Err(why) = written {
        tracing::warn!(path = %path.display(), mod_id, %why, "mods: could not write the settings record");
    }
}

fn setting(recorded: &toml::Table, values: &toml::Table) -> Option<SavedSetting> {
    let text = |name: &str| recorded.get(name)?.as_str().map(str::to_owned);
    let int = |name: &str| recorded.get(name)?.as_integer();
    let float = |name: &str| recorded.get(name)?.as_float().filter(|v| v.is_finite());
    let key = text("key")?;
    let saved = values.get(&key);
    let kind = match recorded.get("kind")?.as_str()? {
        "bool" => {
            let default = recorded.get("default")?.as_bool()?;
            let value = saved.and_then(toml::Value::as_bool).unwrap_or(default);
            ConfigKind::Bool { value, default }
        }
        "int" => {
            let (default, min, max, step) = (int("default")?, int("min")?, int("max")?, int("step")?);
            if min > max {
                return None;
            }
            let value = saved.and_then(toml::Value::as_integer).unwrap_or(default);
            ConfigKind::Int {
                value: value.clamp(min, max),
                default,
                min,
                max,
                step,
            }
        }
        "float" => {
            let (default, min, max, step) =
                (float("default")?, float("min")?, float("max")?, float("step")?);
            if min > max {
                return None;
            }
            // A whole number typed into the file is a value too, as the title reads it.
            let value = saved
                .and_then(|saved| saved.as_float().or_else(|| saved.as_integer().map(|v| v as f64)))
                .filter(|v| v.is_finite())
                .unwrap_or(default);
            ConfigKind::Float {
                value: value.clamp(min, max),
                default,
                min,
                max,
                step,
            }
        }
        "choice" => {
            let options = recorded
                .get("options")?
                .as_array()?
                .iter()
                .map(|option| option.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()?;
            let index = |value: i64| u32::try_from(value).ok().filter(|&i| (i as usize) < options.len());
            let default = index(int("default")?)?;
            let value = saved
                .and_then(toml::Value::as_integer)
                .and_then(index)
                .unwrap_or(default);
            ConfigKind::Choice {
                value,
                default,
                options,
            }
        }
        _ => return None,
    };
    Some(SavedSetting {
        key,
        label: text("label")?,
        description: text("description")?,
        kind,
        switched_off: false,
    })
}

fn table(path: &Path) -> toml::Table {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| toml::from_str(&text).ok())
        .unwrap_or_default()
}

/// The settings `mod_id` registered the last time the title started with it, at the values the
/// title will start with. Empty for a mod the title has not started with, or one without settings.
pub fn saved_settings(folder: &Path, mod_id: &str) -> Vec<SavedSetting> {
    if !is_valid_mod_id(mod_id) {
        return Vec::new();
    }
    let recorded = table(&record_path(folder, mod_id));
    let values = table(&values_path(folder, mod_id));
    let mut settings: Vec<SavedSetting> = recorded
        .get("setting")
        .and_then(toml::Value::as_array)
        .map(|settings| {
            settings
                .iter()
                .filter_map(|recorded| setting(recorded.as_table()?, &values))
                .collect()
        })
        .unwrap_or_default();
    let off: Vec<String> = settings
        .iter()
        .filter(|setting| matches!(setting.kind, ConfigKind::Bool { value: false, .. }))
        .map(|setting| setting.key.clone())
        .collect();
    for setting in &mut settings {
        setting.switched_off =
            switches_of(&setting.key).any(|switch| off.iter().any(|key| key == switch));
    }
    settings
}

/// Keeps `value` for the setting `key` of `mod_id`, inside its range, for the title's next start.
/// Refuses a setting the mod did not register and a value of another kind.
pub fn save_setting(folder: &Path, mod_id: &str, key: &str, value: SavedValue) -> Result<()> {
    ensure!(is_valid_mod_id(mod_id), "not a mod's name: {mod_id}");
    let settings = saved_settings(folder, mod_id);
    let Some(setting) = settings.iter().find(|setting| setting.key == key) else {
        bail!("{mod_id} has no setting {key}");
    };
    ensure!(!setting.switched_off, "{} is disabled", setting.label);
    let kept = match (&setting.kind, value) {
        (ConfigKind::Bool { .. }, SavedValue::Bool(on)) => toml::Value::Boolean(on),
        (ConfigKind::Int { min, max, .. }, SavedValue::Int(number)) => {
            toml::Value::Integer(number.clamp(*min, *max))
        }
        (ConfigKind::Float { min, max, .. }, SavedValue::Float(number)) if number.is_finite() => {
            toml::Value::Float(number.clamp(*min, *max))
        }
        (ConfigKind::Choice { options, .. }, SavedValue::Choice(index))
            if (index as usize) < options.len() =>
        {
            toml::Value::Integer(i64::from(index))
        }
        _ => bail!("{value:?} is not a value of {mod_id}'s {key}"),
    };
    let path = values_path(folder, mod_id);
    let mut values = match fs::read_to_string(&path) {
        Ok(contents) => toml::from_str::<toml::Table>(&contents).with_context(|| format!("invalid settings in {}", path.display()))?,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
        Err(why) => return Err(why.into()),
    };
    values.insert(key.to_owned(), kept);
    let text = toml::to_string_pretty(&values).context("serializing")?;
    write_file_atomic(&path, text.as_bytes())
}

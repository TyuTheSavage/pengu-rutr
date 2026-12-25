//! Host-managed typed mod configuration registry with atomic `.pengvin/config/<mod-id>.toml`
//! persistence and script-thread callback dispatch.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use pengvin_mod::Utf8;
use pengvin_mod::config::{
    ConfigBoolFn, ConfigButtonFn, ConfigChoiceFn, ConfigFloatFn, ConfigId, ConfigIntFn,
};

use super::packages::{is_valid_mod_id, write_file_atomic};

const MAX_KEY_BYTES: usize = 128;
const MAX_LABEL_BYTES: usize = 256;
const MAX_DESC_BYTES: usize = 1024;

const MAX_CHOICE_OPTIONS: usize = 256;
const MAX_CHOICE_OPT_BYTES: usize = 256;

macro_rules! register {
    ($name:ident($($arg:ident: $ty:ty),*) => ($($value:expr),*)) => {
        pub(super) unsafe extern "C" fn $name(
            ctx: usize, key: Utf8, label: Utf8, description: Utf8, $($arg: $ty),*
        ) -> ConfigId {
            let Some(owner) = (unsafe { super::caller(ctx) }) else { return 0 };
            let (Some(key), Some(label), Some(description)) = (unsafe {
                (key.text(MAX_KEY_BYTES), label.text(MAX_LABEL_BYTES), description.text(MAX_DESC_BYTES))
            }) else { return 0 };
            owner.session.config.$name(&owner.identity.id, key, label, description, $($value),*)
        }
    };
}

macro_rules! access {
    ($get:ident, $set:ident, $ty:ty) => {
        pub(super) extern "C" fn $get(ctx: usize, id: ConfigId) -> $ty {
            unsafe { super::caller(ctx) }.map(|c| c.session.config.$get(id)).unwrap_or_default()
        }
        pub(super) extern "C" fn $set(ctx: usize, id: ConfigId, value: $ty) -> bool {
            unsafe { super::caller(ctx) }.is_some_and(|c| c.session.config.$set(id, value))
        }
    };
}

register!(register_bool(value: bool, cb: Option<ConfigBoolFn>, user: usize) => (value, cb, user));
register!(register_int(value: i64, min: i64, max: i64, step: i64, cb: Option<ConfigIntFn>, user: usize)
    => (value, min, max, step, cb, user));
register!(register_float(value: f64, min: f64, max: f64, step: f64, cb: Option<ConfigFloatFn>, user: usize)
    => (value, min, max, step, cb, user));
register!(register_button(cb: Option<ConfigButtonFn>, user: usize) => (cb, user));
register!(register_choice(options: *const Utf8, count: usize, index: u32, cb: Option<ConfigChoiceFn>, user: usize)
    => ({
        if !(1..=MAX_CHOICE_OPTIONS).contains(&count) || options.is_null() || !options.is_aligned() {
            return 0;
        }
        let mut names = Vec::with_capacity(count);
        for view in unsafe { std::slice::from_raw_parts(options, count) } {
            let Some(s) = (unsafe { view.text(MAX_CHOICE_OPT_BYTES) }) else { return 0 };
            names.push(s.to_owned());
        }
        names
    }, index, cb, user));
access!(get_bool, set_bool, bool);
access!(get_int, set_int, i64);
access!(get_float, set_float, f64);
access!(get_choice, set_choice, u32);

/// Typed value and constraints of one registered config item.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigKind {
    Bool {
        value: bool,
        default: bool,
    },
    Int {
        value: i64,
        default: i64,
        min: i64,
        max: i64,
        step: i64,
    },
    Float {
        value: f64,
        default: f64,
        min: f64,
        max: f64,
        step: f64,
    },
    Choice {
        value: u32,
        default: u32,
        options: Vec<String>,
    },
    Button,
}

struct Field<T> {
    value: T,
    default: T,
    on_change: Option<unsafe extern "C" fn(usize, ConfigId, T)>,
}

impl<T: Copy + PartialEq> Field<T> {
    fn set(&mut self, value: T, event: impl FnOnce(unsafe extern "C" fn(usize, ConfigId, T), T) -> Delivery) -> Update {
        if self.value == value {
            return Update::Unchanged;
        }
        self.value = value;
        Update::Changed(self.on_change.map(|cb| event(cb, value)))
    }
}

struct Range<T> {
    min: T,
    max: T,
    step: T,
}

enum Setting {
    Bool(Field<bool>),
    Int(Field<i64>, Range<i64>),
    Float(Field<f64>, Range<f64>),
    Choice(Field<u32>, Vec<String>),
    Button(Option<ConfigButtonFn>),
}

struct ConfigEntry {
    id: ConfigId,
    mod_id: String,
    key: String,
    label: String,
    description: String,
    user: usize,
    kind: Setting,
}

enum Delivery {
    Bool(ConfigBoolFn, bool),
    Int(ConfigIntFn, i64),
    Float(ConfigFloatFn, f64),
    Choice(ConfigChoiceFn, u32),
    Button(ConfigButtonFn),
}

struct Pending {
    id: ConfigId,
    user: usize,
    event: Delivery,
}

enum Update {
    Unchanged,
    Changed(Option<Delivery>),
}

impl Setting {
    fn view(&self) -> ConfigKind {
        match self {
            Self::Bool(f) => ConfigKind::Bool { value: f.value, default: f.default },
            Self::Int(f, r) => ConfigKind::Int {
                value: f.value, default: f.default, min: r.min, max: r.max, step: r.step,
            },
            Self::Float(f, r) => ConfigKind::Float {
                value: f.value, default: f.default, min: r.min, max: r.max, step: r.step,
            },
            Self::Choice(f, options) => ConfigKind::Choice {
                value: f.value, default: f.default, options: options.clone(),
            },
            Self::Button(_) => ConfigKind::Button,
        }
    }

    fn reset(&mut self) -> Option<Update> {
        Some(match self {
            Self::Bool(f) => f.set(f.default, Delivery::Bool),
            Self::Int(f, _) => f.set(f.default, Delivery::Int),
            Self::Float(f, _) => f.set(f.default, Delivery::Float),
            Self::Choice(f, _) => f.set(f.default, Delivery::Choice),
            Self::Button(_) => return None,
        })
    }

    fn saved(&self) -> Option<toml::Value> {
        Some(match self {
            Self::Bool(f) => toml::Value::Boolean(f.value),
            Self::Int(f, _) => toml::Value::Integer(f.value),
            Self::Float(f, _) => toml::Value::Float(f.value),
            Self::Choice(f, _) => toml::Value::Integer(i64::from(f.value)),
            Self::Button(_) => return None,
        })
    }

    fn restore(&mut self, saved: &toml::Value, mod_id: &str, key: &str) {
        match (self, saved) {
            (Self::Bool(f), toml::Value::Boolean(v)) => f.value = *v,
            (Self::Int(f, r), toml::Value::Integer(v)) => {
                f.value = (*v).clamp(r.min, r.max);
                if f.value != *v {
                    tracing::warn!(mod_id, key, persisted = v, clamped = f.value, "mods: integer out of range");
                }
            }
            (Self::Float(f, r), v) => {
                let raw = match v {
                    toml::Value::Integer(v) => *v as f64,
                    toml::Value::Float(v) if v.is_finite() => *v,
                    _ => {
                        tracing::warn!(mod_id, key, "mods: invalid float in config TOML; using default");
                        return;
                    }
                };
                f.value = raw.clamp(r.min, r.max);
                if f.value != raw {
                    tracing::warn!(mod_id, key, persisted = raw, clamped = f.value, "mods: float out of range");
                }
            }
            (Self::Choice(f, options), toml::Value::Integer(v)) if *v >= 0 && (*v as usize) < options.len() => {
                f.value = *v as u32;
            }
            _ => tracing::warn!(mod_id, key, "mods: invalid setting in config TOML; using default"),
        }
    }
}

struct ConfigState {
    config_dir: PathBuf,
    sealed: bool,
    next_id: ConfigId,
    entries: Vec<ConfigEntry>,
    loaded_files: HashMap<String, toml::Table>,
    pending: Vec<Pending>,
}

/// Host-managed typed settings registry for all loaded native mods.
///
/// Holds no process-global state; every instance is isolated to its `root` directory.
pub(crate) struct ConfigRegistry {
    state: Mutex<ConfigState>,
}

impl ConfigRegistry {
    /// Creates a registry backed by `<root>/.pengvin/config/<mod-id>.toml`.
    pub(crate) fn new(root: &Path) -> Self {
        Self {
            state: Mutex::new(ConfigState {
                config_dir: root.join(".pengvin").join("config"),
                sealed: false,
                next_id: 1,
                entries: Vec::new(),
                loaded_files: HashMap::new(),
                pending: Vec::new(),
            }),
        }
    }

    /// Seals registration after mod initialization completes. Later `register_*` calls return `0`.
    pub(crate) fn seal_registration(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sealed = true;
    }

    fn register(&self, mod_id: &str, key: &str, label: &str, description: &str, user: usize, mut kind: Setting) -> ConfigId {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some((id, label)) = prepare_registration(&state, mod_id, key, label, description) else {
            return 0;
        };
        if !matches!(kind, Setting::Button(_)) && let Some(saved) = load_mod_table(&mut state, mod_id).get(key) {
            kind.restore(saved, mod_id, key);
        }
        state.next_id = id + 1;
        state.entries.push(ConfigEntry {
            id, label, mod_id: mod_id.to_owned(), key: key.to_owned(), description: description.to_owned(), user, kind,
        });
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_bool(
        &self,
        mod_id: &str,
        key: &str,
        label: &str,
        description: &str,
        default_val: bool,
        on_change: Option<ConfigBoolFn>,
        user: usize,
    ) -> ConfigId {
        let kind = Setting::Bool(Field { value: default_val, default: default_val, on_change });
        self.register(mod_id, key, label, description, user, kind)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_int(
        &self,
        mod_id: &str,
        key: &str,
        label: &str,
        description: &str,
        default_val: i64,
        min: i64,
        max: i64,
        step: i64,
        on_change: Option<ConfigIntFn>,
        user: usize,
    ) -> ConfigId {
        if min > max {
            return 0;
        }
        let default = default_val.clamp(min, max);
        let step = if step > 0 { step } else { 1 };

        let kind = Setting::Int(Field { value: default, default, on_change }, Range { min, max, step });
        self.register(mod_id, key, label, description, user, kind)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_float(
        &self,
        mod_id: &str,
        key: &str,
        label: &str,
        description: &str,
        default_val: f64,
        min: f64,
        max: f64,
        step: f64,
        on_change: Option<ConfigFloatFn>,
        user: usize,
    ) -> ConfigId {
        if !default_val.is_finite() || !min.is_finite() || !max.is_finite() || min > max {
            return 0;
        }
        let default = default_val.clamp(min, max);
        let step = if step.is_finite() && step > 0.0 {
            step
        } else if max > min {
            (max - min) / 100.0
        } else {
            0.1
        };

        let kind = Setting::Float(Field { value: default, default, on_change }, Range { min, max, step });
        self.register(mod_id, key, label, description, user, kind)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_choice(
        &self,
        mod_id: &str,
        key: &str,
        label: &str,
        description: &str,
        options: Vec<String>,
        default_index: u32,
        on_change: Option<ConfigChoiceFn>,
        user: usize,
    ) -> ConfigId {
        if options.is_empty() || (default_index as usize) >= options.len() {
            return 0;
        }

        let kind = Setting::Choice(Field { value: default_index, default: default_index, on_change }, options);
        self.register(mod_id, key, label, description, user, kind)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_button(
        &self,
        mod_id: &str,
        key: &str,
        label: &str,
        description: &str,
        on_press: Option<ConfigButtonFn>,
        user: usize,
    ) -> ConfigId {
        let kind = Setting::Button(on_press);
        self.register(mod_id, key, label, description, user, kind)
    }

    /// Removes all settings registered by `mod_id` (used when `pengvin_mod_entry` fails).
    pub(crate) fn rollback_mod(&self, mod_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed_ids = Vec::new();
        state.entries.retain(|entry| {
            if entry.mod_id == mod_id {
                removed_ids.push(entry.id);
                false
            } else {
                true
            }
        });
        state.loaded_files.remove(mod_id);
        if !removed_ids.is_empty() {
            state.pending.retain(|cb| !removed_ids.contains(&cb.id));
        }
    }

    fn read<T: Default>(&self, id: ConfigId, get: impl FnOnce(&Setting) -> Option<T>) -> T {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.iter().find(|e| e.id == id).and_then(|e| get(&e.kind)).unwrap_or_default()
    }

    fn edit(&self, id: ConfigId, update: impl FnOnce(&mut Setting) -> Option<Update>) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ConfigState { entries, pending, .. } = &mut *state;
        let Some(entry) = entries.iter_mut().find(|e| e.id == id) else { return false };
        let Some(change) = update(&mut entry.kind) else { return false };
        if let Update::Changed(event) = change {
            if let Some(event) = event {
                pending.push(Pending { id, user: entry.user, event });
            }
            if !matches!(entry.kind, Setting::Button(_)) {
                let mod_id = entry.mod_id.clone();
                persist_mod_config(&state, &mod_id);
            }
        }
        true
    }

    pub(crate) fn get_bool(&self, id: ConfigId) -> bool {
        self.read(id, |kind| match kind { Setting::Bool(f) => Some(f.value), _ => None })
    }

    pub(crate) fn set_bool(&self, id: ConfigId, value: bool) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Bool(f) => Some(f.set(value, Delivery::Bool)),
            _ => None,
        })
    }

    pub(crate) fn get_int(&self, id: ConfigId) -> i64 {
        self.read(id, |kind| match kind { Setting::Int(f, _) => Some(f.value), _ => None })
    }

    pub(crate) fn set_int(&self, id: ConfigId, value: i64) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Int(f, r) => Some(f.set(value.clamp(r.min, r.max), Delivery::Int)),
            _ => None,
        })
    }

    pub(crate) fn get_float(&self, id: ConfigId) -> f64 {
        self.read(id, |kind| match kind { Setting::Float(f, _) => Some(f.value), _ => None })
    }

    pub(crate) fn set_float(&self, id: ConfigId, value: f64) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Float(f, r) if value.is_finite() => Some(f.set(value.clamp(r.min, r.max), Delivery::Float)),
            _ => None,
        })
    }

    pub(crate) fn get_choice(&self, id: ConfigId) -> u32 {
        self.read(id, |kind| match kind { Setting::Choice(f, _) => Some(f.value), _ => None })
    }

    pub(crate) fn set_choice(&self, id: ConfigId, value: u32) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Choice(f, options) if (value as usize) < options.len() => Some(f.set(value, Delivery::Choice)),
            _ => None,
        })
    }

    pub(super) fn set_row(&self, id: ConfigId, value: i32) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Int(f, r) => Some(f.set(i64::from(value).clamp(r.min, r.max), Delivery::Int)),
            Setting::Choice(f, options) if (value as usize) < options.len() => Some(f.set(value as u32, Delivery::Choice)),
            _ => None,
        })
    }

    pub(crate) fn trigger_button(&self, id: ConfigId) -> bool {
        self.edit(id, |kind| match kind {
            Setting::Button(cb) => Some(Update::Changed(cb.map(Delivery::Button))),
            _ => None,
        })
    }

    pub(crate) fn reset_item(&self, id: ConfigId) -> bool {
        self.edit(id, Setting::reset)
    }

    pub(crate) fn reset_all(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ConfigState { entries, pending, .. } = &mut *state;
        let mut mods = BTreeSet::new();
        for entry in entries {
            let Some(change) = entry.kind.reset() else { continue };
            mods.insert(entry.mod_id.clone());
            if let Update::Changed(Some(event)) = change {
                pending.push(Pending { id: entry.id, user: entry.user, event });
            }
        }
        for mod_id in mods {
            persist_mod_config(&state, &mod_id);
        }
    }

    pub(super) fn rows(&self) -> HashMap<String, Vec<super::ModConfigRow>> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows = HashMap::<_, Vec<_>>::new();
        for e in &state.entries {
            rows.entry(e.mod_id.clone()).or_default().push(super::ModConfigRow {
                id: e.id,
                key: e.key.clone(),
                label: e.label.clone(),
                description: e.description.clone(),
                kind: e.kind.view(),
            });
        }
        rows
    }

    pub(super) fn save_records<'a>(&self, root: &Path, loaded: impl IntoIterator<Item = &'a str>) {
        let rows = self.rows();
        for id in loaded {
            super::saved_settings::write(root, id, rows.get(id).map_or(&[], Vec::as_slice));
        }
    }

    pub(super) fn kind(&self, id: ConfigId) -> Option<ConfigKind> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.iter().find(|e| e.id == id).map(|e| e.kind.view())
    }

    /// Invokes all queued change/button callbacks on the script tick thread with all locks dropped.
    pub(crate) fn drain_pending(&self) {
        let pending = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut state.pending)
        };
        for Pending { id, user, event } in pending {
            unsafe {
                match event {
                    Delivery::Bool(cb, v) => cb(user, id, v),
                    Delivery::Int(cb, v) => cb(user, id, v),
                    Delivery::Float(cb, v) => cb(user, id, v),
                    Delivery::Choice(cb, v) => cb(user, id, v),
                    Delivery::Button(cb) => cb(user, id),
                }
            }
        }
    }
}

fn prepare_registration(
    state: &ConfigState,
    mod_id: &str,
    key: &str,
    label: &str,
    description: &str,
) -> Option<(ConfigId, String)> {
    if state.sealed
        || !is_valid_mod_id(mod_id)
        || key.trim().is_empty()
        || key.len() > MAX_KEY_BYTES
        || label.len() > MAX_LABEL_BYTES
        || description.len() > MAX_DESC_BYTES
    {
        return None;
    }
    if state
        .entries
        .iter()
        .any(|e| e.mod_id == mod_id && e.key == key)
    {
        return None;
    }
    let id = state.next_id;
    id.checked_add(1)?;
    let clean_label = if label.trim().is_empty() {
        key.to_owned()
    } else {
        label.to_owned()
    };
    Some((id, clean_label))
}

fn mod_config_path(config_dir: &Path, mod_id: &str) -> PathBuf {
    config_dir.join(format!("{mod_id}.toml"))
}

fn load_mod_table<'a>(state: &'a mut ConfigState, mod_id: &str) -> &'a toml::Table {
    if !state.loaded_files.contains_key(mod_id) {
        let path = mod_config_path(&state.config_dir, mod_id);
        let table = match fs::read_to_string(&path) {
            Ok(raw) => match toml::from_str::<toml::Table>(&raw) {
                Ok(t) => t,
                Err(why) => {
                    tracing::warn!(
                        path = %path.display(),
                        mod_id,
                        %why,
                        "mods: malformed config TOML; using defaults"
                    );
                    toml::Table::new()
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
            Err(why) => {
                tracing::warn!(
                    path = %path.display(),
                    mod_id,
                    %why,
                    "mods: could not read config TOML; using defaults"
                );
                toml::Table::new()
            }
        };
        state.loaded_files.insert(mod_id.to_owned(), table);
    }
    state
        .loaded_files
        .get(mod_id)
        .expect("mod config table just inserted")
}

fn persist_mod_config(state: &ConfigState, mod_id: &str) {
    let mut table = toml::Table::new();
    for entry in &state.entries {
        if entry.mod_id == mod_id && let Some(value) = entry.kind.saved() {
            table.insert(entry.key.clone(), value);
        }
    }

    let path = mod_config_path(&state.config_dir, mod_id);
    match toml::to_string_pretty(&table) {
        Ok(serialized) => {
            if let Err(why) = write_file_atomic(&path, serialized.as_bytes()) {
                tracing::warn!(path = %path.display(), mod_id, %why, "mods: failed writing config TOML");
            }
        }
        Err(why) => {
            tracing::warn!(mod_id, %why, "mods: failed serializing config TOML");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn reentrant_bool(user: usize, id: ConfigId, _val: bool) {
        let (reg, observed) = unsafe { &*(user as *const (&ConfigRegistry, Mutex<Vec<bool>>)) };
        observed.lock().unwrap().push(reg.get_bool(id));
    }

    #[test]
    fn drain_pending_releases_internal_lock_before_invoking_callbacks() {
        let tmp = tempfile::tempdir().unwrap();
        let reg = ConfigRegistry::new(tmp.path());
        let ctx = (&reg, Mutex::new(Vec::<bool>::new()));
        let id = reg.register_bool(
            "demo",
            "reentrant",
            "Reentrant",
            "",
            false,
            Some(reentrant_bool),
            &raw const ctx as usize,
        );
        reg.seal_registration();

        assert!(reg.set_bool(id, true));
        reg.drain_pending();
        assert_eq!(*ctx.1.lock().unwrap(), vec![true]);
    }
}

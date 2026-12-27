//! The `[graphics]` rows as the launcher and the PengVIn menu both show them: order, choices, inheritance and warnings.

pub mod impact;

use std::sync::OnceLock;

use pengvin_core::config::{Entry, Origins, Section, Shape, Source, en};
use pengvin_game::graphics_settings::{Graphics, Preset};

use crate::settings::{self, Resolved};

pub mod suggested;

pub const NEXT_LAUNCH: &str = en("Applies on next launch.");

/// Puts English text and the values of its placeholders together, in a language of the caller's choosing: the
/// launcher passes one that speaks the window's language, the title's menu stays in English.
pub type Say<'a> = &'a dyn Fn(&str, &[(&str, &str)]) -> String;

/// English text with values in its placeholders.
pub fn english(text: &str, values: &[(&str, &str)]) -> String {
    values.iter().fold(text.to_owned(), |text, (name, value)| text.replace(&format!("{{{name}}}"), value))
}

/// Follows the name of a value a row takes from elsewhere because the open layer does not set it.
pub const INHERITED_MARK: &str = " *";

pub struct Group {
    pub title: &'static str,
    pub keys: &'static [&'static str],
}

macro_rules! groups {
    ($($title:literal: [$($name:ident),+ $(,)?]),+ $(,)?) => {
        /// The rows in the order both UIs list them.
        pub const GROUPS: &[Group] =
            &[$(Group { title: $title, keys: &[$(concat!("graphics.", stringify!($name))),+] }),+];
        /// The keys of [`GROUPS`], flat and in the same order.
        pub const KEYS: &[&str] = &[$($(concat!("graphics.", stringify!($name))),+),+];
    };
}

groups! {
    "Preset": [preset],
    "Lighting": [
        ambient_lighting_quality, lighting_quality, global_illumination_quality, reflection_quality, mirror_quality,
        subsurface_scatter_quality, alpha_transmission, scattering_volume_quality, volumetrics_lighting_quality,
        volumetrics_raymarch_quality, volumetrics_raymarch_resolution_unclamped, timecycle_quality,
    ],
    "Shadows": [
        sun_shadow_quality, local_shadow_quality, directional_screen_space_shadow_quality,
        shadow_alpha_shadow_quality, shadow_alpha_tinted_shadows, shadow_grass_shadows, shadow_long_shadows,
        shadow_particle_shadows, shadow_soft_shadows, terrain_shadow_quality, world_height_shadow_quality,
    ],
    "Ray Tracing Quality": [bvh_quality, rt_directional_shadows, rt_local_shadows, rt_lod_light_shadows, rt_dynamic_shadows],
    "Textures": [
        texture_quality, texture_streaming_quality, max_tex_upgrades_per_frame, manual_mip_bias,
        vehicle_max_texture_quality, weapon_max_texture_quality, pom_quality, decal_quality, tessellation,
    ],
    "World": [
        lod_scale, grass_lod, tree_quality, tree_tessellation_enabled, imposter_quality, terrain_quality,
        deepsurface_quality, vehicle_lod_bias, vehicle_hd_count, decoration_resolution_shift,
    ],
    "Characters and Effects": [
        hair_quality, hair_simulation_quality, hair_gpu_memory_budget, fur_display_quality, particle_quality,
        particle_lighting_quality, damage_models_enabled,
    ],
    "Water": [
        water_lighting_quality, water_reflection_res_x, water_reflection_res_y, water_reflection_ssr,
        water_simulation_quality, water_surface_wave_sim_quality, water_tessellation_quality,
    ],
    "Image and Performance": [
        motion_blur, motion_blur_limit, motion_blur_scale, sharpen_enabled, ssro_sample_count, coarse_shading,
        transfer_queues_enabled,
    ],
}

// The settings that declare no choices: the steps a list offers, around the console presets' values.
const FLOAT_STEPS: &[(&str, &[f64])] = &[
    ("display.hdr_peak", &[400.0, 600.0, 800.0, 1000.0, 1500.0, 2000.0, 4000.0, 10000.0]),
    ("display.hdr_ui_white", &[100.0, 150.0, 203.0, 250.0, 300.0, 400.0]),
    ("display.render_scale", &[0.5, 0.6, 0.67, 0.75, 0.8, 0.9, 1.0]),
    (
        "graphics.directional_screen_space_shadow_quality",
        &[0.0, 0.25, 0.5, 0.75, 1.0],
    ),
    ("graphics.grass_lod", &[0.25, 0.5, 0.75, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0]),
    (
        "graphics.lod_scale",
        &[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0],
    ),
    (
        "graphics.manual_mip_bias",
        &[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0],
    ),
    ("graphics.motion_blur_limit", &[0.0, 4.0, 8.0, 16.0, 32.0]),
    (
        "graphics.motion_blur_scale",
        &[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    ),
    ("graphics.vehicle_lod_bias", &[-1.0, -0.5, 0.0, 0.5, 1.0]),
    (
        "graphics.world_height_shadow_quality",
        &[0.0, 0.25, 0.5, 0.75, 1.0],
    ),
];
const INT_STEPS: &[(&str, &[i64])] = &[
    ("display.frame_latency", &[1, 2]),
    ("graphics.decoration_resolution_shift", &[0, 1, 2]),
    ("graphics.max_tex_upgrades_per_frame", &[1, 2, 4, 8, 16, 32]),
    ("graphics.ssro_sample_count", &[1, 2, 4, 8]),
    ("graphics.vehicle_hd_count", &[0, 1, 2, 4, 6, 8]),
    ("graphics.water_reflection_res_x", &[256, 512, 1024]),
    ("graphics.water_reflection_res_y", &[128, 256, 512]),
];

/// One entry of a row's list.
#[derive(Debug, Clone, PartialEq)]
pub struct Pick {
    /// What to write under the row's key; None removes it from the open layer.
    pub value: Option<toml::Value>,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct Row {
    /// Its value is the one the file and profile set, None where the preset decides.
    pub entry: Entry,
    /// The open layer sets the key itself.
    pub here: bool,
    /// What the base file itself sets, when a profile is open.
    pub base: Option<toml::Value>,
    /// The preset the next launch loads.
    pub preset: Preset,
    /// The preset with none set.
    pub default_preset: Preset,
    /// On the preset's row: a setting's value differs from the preset's, so the list names it "Custom".
    pub custom: bool,
}

/// The rows of `resolved`, one for each of [`KEYS`] and in that order.
pub fn rows(resolved: &Resolved, values: &settings::Values) -> Vec<Row> {
    let own = resolved
        .profile
        .clone()
        .map_or(Source::File, Source::Profile);
    let settings = &resolved.settings;
    let mut rows: Vec<Row> = KEYS
        .iter()
        .map(|key| {
            let entry = find(&values.current, key).clone();
            Row {
                here: entry.source == own,
                base: values.inherited
                    .iter()
                    .find(|entry| entry.key == *key && entry.source == Source::File)
                    .and_then(|entry| entry.value.clone()),
                preset: settings.graphics.preset,
                default_preset: settings::default_preset(settings.title.console, settings.driver.gpu),
                custom: false,
                entry,
            }
        })
        .collect();
    mark_custom(&mut rows);
    rows
}

/// Marks the preset's row custom when a setting's value differs from the one its preset gives.
pub fn mark_custom<'a>(rows: impl IntoIterator<Item = &'a mut Row>) {
    let mut preset_row = None;
    let mut custom = false;
    for row in rows {
        if row.optional() {
            let own = row.entry.value.clone().unwrap_or_else(|| row.inherited());
            custom |= !same(&own, find(under(row.preset), &row.entry.key).value.as_ref().expect("a preset value"));
        } else {
            preset_row = Some(row);
        }
    }
    if let Some(row) = preset_row {
        row.custom = custom;
    }
}

/// What picking `preset` writes: the preset and every setting at the value it gives, so each starts from the
/// preset and can be changed on its own.
pub fn preset_fill(preset: Preset) -> Vec<(&'static str, toml::Value)> {
    let values = under(preset);
    std::iter::once(("graphics.preset", pengvin_core::config::shown(&preset).expect("a preset is a string")))
        .chain(KEYS[1..].iter().map(|key| (*key, shortest(find(values, key).value.as_ref().expect("a preset value")))))
        .collect()
}

impl Row {
    // The preset always has a value: its list offers no removal.
    fn optional(&self) -> bool {
        self.entry.key != "graphics.preset"
    }

    /// What removing the key from the open layer leaves: the base file's value, else the preset's.
    pub fn inherited(&self) -> toml::Value {
        if let Some(value) = &self.base {
            return value.clone();
        }
        if !self.optional() {
            return pengvin_core::config::shown(&self.default_preset).expect("a preset is a string");
        }
        find(under(self.preset), &self.entry.key)
            .value
            .clone()
            .expect("every setting has a value under every preset")
    }

    /// Whether removing the key from the open layer changes the value: it is set there, off what it would inherit.
    pub fn resettable(&self) -> bool {
        self.here && self.entry.value.as_ref().is_some_and(|value| !same(value, &self.inherited()))
    }

    /// The list entry and field placeholder of a row the open layer does not set, in the words `say` gives.
    pub fn unset_label_in(&self, say: Say) -> String {
        format!("{}{INHERITED_MARK}", say(&label(&self.entry, &self.inherited()), &[]))
    }

    /// Where an unset row's value comes from and what takes priority over the row; empty when neither applies.
    pub fn source_note(&self) -> String {
        self.source_note_in(&english)
    }

    /// The same in the words `say` gives.
    pub fn source_note_in(&self, say: Say) -> String {
        let mut notes = Vec::new();
        if !self.here {
            if self.base.is_some() {
                notes.push(say(if self.optional() { en("* From the base config.") } else { en("From the base config.") }, &[]));
            } else if self.optional() {
                notes.push(say(en("* From the {preset} preset."), &[("preset", &say(&self.preset_name(), &[]))]));
            }
        }
        notes.join(" ")
    }

    fn preset_name(&self) -> String {
        let value = pengvin_core::config::shown(&self.preset).expect("a preset is a string");
        label(find(defaults(), "graphics.preset"), &value)
    }

    /// Takes a pick of the row's list: None removes the key from the open layer.
    pub fn put(&mut self, value: Option<&toml::Value>) {
        self.here = value.is_some();
        self.entry.value = match value {
            Some(value) => Some(value.clone()),
            None if self.optional() => self.base.clone(),
            None => Some(self.inherited()),
        };
    }

    /// Takes the preset row's value, after a pick there.
    pub fn follow(&mut self, preset: &toml::Value) {
        self.preset = preset
            .clone()
            .try_into()
            .expect("the preset row holds a preset");
    }

    /// The row's list and the place of the current pick in it.
    pub fn options(&self) -> (Vec<Pick>, usize) {
        self.options_in(&english)
    }

    /// The same, with the labels it puts together in the words `say` gives.
    pub fn options_in(&self, say: Say) -> (Vec<Pick>, usize) {
        let optional = self.optional();
        let current = self.entry.value.as_ref().filter(|_| self.here || !optional);
        let (mut picks, chosen) = choices(
            &self.entry,
            current,
            Some(&self.inherited()),
            optional.then(|| self.unset_label_in(say)),
        );
        if self.custom {
            picks[chosen].label = say(en("Custom {preset}"), &[("preset", &say(&picks[chosen].label, &[]))]);
        }
        (picks, chosen)
    }
}

pub fn menu_options(entry: &Entry) -> (Vec<Pick>, usize) {
    let auto = matches!(entry.key.as_str(), "display.hdr_peak" | "display.hdr_ui_white" | "display.render_scale");
    choices(entry, entry.value.as_ref(), None, auto.then(|| en("Auto").to_owned()))
}

fn choices(
    entry: &Entry,
    current: Option<&toml::Value>,
    inherited: Option<&toml::Value>,
    unset: Option<String>,
) -> (Vec<Pick>, usize) {
    let mut values = offered(entry);
    for value in inherited.into_iter().chain(current) {
        if !values.iter().any(|listed| same(listed, value)) {
            values.push(shortest(value));
            values.sort_by(|a, b| number(a).total_cmp(&number(b)));
        }
    }
    let mut picks: Vec<_> = unset.into_iter().map(|label| Pick { value: None, label }).collect();
    picks.extend(values.into_iter().map(|value| Pick {
        label: label(entry, &value),
        value: Some(value),
    }));
    let chosen = current.map_or(0, |value| {
        picks.iter().position(|pick| pick.value.as_ref().is_some_and(|other| same(other, value)))
            .expect("the current value is listed")
    });
    (picks, chosen)
}

fn find<'a>(entries: &'a [Entry], key: &str) -> &'a Entry {
    entries
        .iter()
        .find(|entry| entry.key == key)
        .expect("a graphics key is an entry")
}

fn entries_of(graphics: &Graphics) -> Vec<Entry> {
    let mut out = Vec::new();
    graphics.entries("graphics", &Origins::default(), &mut out);
    out
}

// Built once per preset: rows are redrawn far more often than a preset is picked.
pub fn preset_label(preset: Preset) -> String {
    let entry = find(defaults(), "graphics.preset");
    label(entry, &pengvin_core::config::shown(&preset).expect("a preset is a string"))
}

fn under(preset: Preset) -> &'static [Entry] {
    static UNDER: [OnceLock<Vec<Entry>>; 5] = [const { OnceLock::new() }; 5];
    UNDER[preset as usize].get_or_init(|| entries_of(&Graphics::preset_values(preset)))
}

fn defaults() -> &'static [Entry] {
    static DEFAULTS: OnceLock<Vec<Entry>> = OnceLock::new();
    DEFAULTS.get_or_init(|| entries_of(&Graphics::default()))
}

/// The graphics numbers that multiply a distance or a strength: shown, and listed, as percents.
pub const PERCENT: [&str; 3] = ["graphics.lod_scale", "graphics.grass_lod", "graphics.motion_blur_scale"];

pub fn next_launch(key: &str) -> bool {
    use crate::settings::layout::{self, Applies};
    layout::find(key).is_some_and(|(row, _)| row.applies == Applies::NextLaunch)
}

pub fn label(entry: &Entry, value: &toml::Value) -> String {
    if (entry.key == "display.render_scale" || PERCENT.contains(&entry.key.as_str()))
        && let Some(number) = value.as_float().or_else(|| value.as_integer().map(|n| n as f64))
    {
        return format!("{}%", (number * 100.0).round());
    }
    if let Shape::Choice { options, .. } = &entry.shape
        && let Some(option) = options.iter().find(|option| option.value == *value)
    {
        return option.label.to_string();
    }
    match value {
        toml::Value::Boolean(true) => en("On").to_owned(),
        toml::Value::Boolean(false) => en("Off").to_owned(),
        toml::Value::Float(number) => (*number as f32).to_string(),
        other => other.to_string(),
    }
}

/// The warning for a value that aborted in a 4K test; `value` is the one in effect.
pub fn warning(key: &str, value: Option<&toml::Value>) -> Option<&'static str> {
    match (key, value?.as_str()?) {
        ("graphics.local_shadow_quality" | "graphics.global_illumination_quality", "ultra") => {
            Some(en("Crashed the title in a 4K test with the PS5 Pro preset and the other settings on Ultra."))
        }
        ("graphics.rt_local_shadows", "high" | "ultra") => Some(en("Crashed the title in a 4K test on its own.")),
        _ => None,
    }
}

pub(crate) fn offered(entry: &Entry) -> Vec<toml::Value> {
    let key = entry.key.as_str();
    match &entry.shape {
        Shape::Choice { options, .. } => {
            options.iter().map(|option| option.value.clone()).collect()
        }
        Shape::Switch => vec![toml::Value::Boolean(false), toml::Value::Boolean(true)],
        Shape::Text | Shape::Path | Shape::Slider { .. } => {
            let floats = FLOAT_STEPS
                .iter()
                .filter(|(at, _)| *at == key)
                .flat_map(|(_, steps)| *steps);
            let ints = INT_STEPS
                .iter()
                .filter(|(at, _)| *at == key)
                .flat_map(|(_, steps)| *steps);
            floats
                .map(|&step| toml::Value::Float(step))
                .chain(ints.map(|&step| toml::Value::Integer(step)))
                .collect()
        }
    }
}

// Settings hold f32, so a float from a resolved config only equals the written one at that width.
pub(crate) fn same(a: &toml::Value, b: &toml::Value) -> bool {
    match (a, b) {
        (toml::Value::Float(a), toml::Value::Float(b)) => *a as f32 == *b as f32,
        _ => a == b,
    }
}

/// A float as typed, not as its f32 widens; what both UIs write.
pub fn shortest(value: &toml::Value) -> toml::Value {
    match value {
        toml::Value::Float(number) => toml::Value::Float(
            (*number as f32)
                .to_string()
                .parse()
                .expect("a printed float parses"),
        ),
        other => other.clone(),
    }
}

fn number(value: &toml::Value) -> f64 {
    value
        .as_float()
        .or_else(|| value.as_integer().map(|number| number as f64))
        .expect("only numbers have custom values")
}

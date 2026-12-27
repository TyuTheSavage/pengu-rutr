//! The `[graphics]` rows of the PengVIn menu: read from config.toml when the menu opens, saved as its other settings are.

use pengvin_core::config::{Entry, Origins, Section};
use pengvin_probe::Mutex;

use crate::graphics_ui::{self, KEYS, Pick, Row};
use pengvin_game::graphics_settings::Preset;
use crate::run::failure::Failure;
use crate::settings::{self, Settings, Written};

/// The row of `KEYS[0]`; the others follow in that order.
pub(super) const FIRST_SID: u32 = 100;

pub(super) const PINNED_NOTE: &str = "Launch options override saved settings.";

/// One row as the page draws it.
pub(super) struct MenuRow {
    pub title: String,
    pub help: String,
    pub labels: Vec<String>,
    /// The place in `labels` the row stands at.
    pub selected: usize,
    /// Whether a row that is only on or off is on.
    pub on: Option<bool>,
    /// A `--set` of this run gives the key.
    pub pinned: bool,
}

/// The title shows this panel when a row gains focus. Use plain text in its own font.
pub(super) fn impact_help(key: &str, native: &str) -> Option<String> {
    use super::shared;

    let impact = graphics_ui::impact::lookup(key)?;
    // The camera descriptions include this run's measured field of view.
    let visual = if shared::FOV.contains(&key) {
        native
    } else {
        impact.visual
    };
    let mut help = format!("[i] {visual}\n{}", impact.performance);
    // Keep instructions specific to the picker or slider alongside the shared tradeoff.
    if matches!(
        key,
        shared::FRAME_INTERVAL
            | shared::UPSCALER
            | shared::FSR4_MODEL
            | shared::DLSS_PRESET
            | shared::FRAME_GENERATION
            | "display.hdr_peak"
            | "display.hdr_ui_white"
    ) {
        help.push('\n');
        help.push_str(native);
    }
    Some(help)
}

enum Field {
    Graphics(Row),
    Direct { entry: Entry, inherited: Option<toml::Value> },
}

struct Item {
    key: &'static str,
    field: Field,
    launch: Option<LaunchValues>,
    picks: Vec<Pick>,
    selected: usize,
    /// A `--set` of this run gives the key; the row then holds that value.
    pinned: bool,
}

/// Ignore both an edit undone on this page and a previously deferred change put back to the running value.
struct LaunchValues {
    opened: Option<toml::Value>,
    running: Option<toml::Value>,
}

struct Page {
    items: Vec<Item>,
    asked: Option<usize>,
}

static PAGE: Mutex<Page> = Mutex::new(Page { items: Vec::new(), asked: None });

/// The settings the launcher shows that the pause menu has no row of its own for. Their rows follow the graphics
/// ones, from `FIRST_SID + KEYS.len()`.
pub(super) fn listed() -> &'static [&'static str] {
    static LISTED: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    LISTED.get_or_init(|| {
        let rows = settings::layout::sections().flatten();
        rows.filter(|row| row.ui == settings::layout::Ui::Both && !super::page::placed(row.key)).map(|row| row.key).collect()
    })
}

/// Whether `key` changes anything with what the menu holds now, as in the launcher.
pub(super) fn offered(key: &str) -> bool {
    use super::config::draft;
    use pengvin_gpu::{settings::FsrMotion, vk::dlssg::Shown};
    use settings::FrameGeneration;
    let settings = settings::get();
    let mut display = settings.display.clone();
    display.upscaler = super::gpu_caps::upscaler(draft::upscaler_backend());
    display.upscaler_quality = super::shared::quality_of(draft::quality());
    display.neural_rendering = draft::neural_rendering();
    display.frame_generation = FrameGeneration::at(draft::generation());
    display.frame_generation_frames = Shown::new(draft::multiplier() as u32 + 2).unwrap_or_default();
    let fsr = display.frame_generation == FrameGeneration::Fsr;
    let many = fsr && display.frame_generation_frames.get() >= 3;
    let motion = display.fsr_motion_available() && display.fsr_motion != FsrMotion::Off;
    match key {
        "display.sharp_sun_shadows" => super::page::reconstructs_rays() || draft::ray_regeneration() && settings.supports_ray_regeneration(),
        "display.frame_generation_guard" => display.frame_generation != FrameGeneration::Off,
        "display.fsr_paced" => fsr && !many && !display.hud && !motion,
        "display.fsr_motion" => display.fsr_motion_available(),
        "display.fsr_graphics_present" => fsr && (display.fsr_paced || motion || many || display.hud),
        "display.mfg_lean" | "display.mfg_decisive" => many,
        "input.mouse_invert_y" => settings.input.keyboard_mouse,
        "display.frame_warp" => settings.input.keyboard_mouse && display.supports_frame_warp(),
        _ => true,
    }
}

pub(super) fn listed_sid(key: &str) -> Option<u32> {
    let at = listed().iter().position(|&listed| listed == key)?;
    Some(FIRST_SID + (KEYS.len() + at) as u32)
}

/// Reads the rows again: the launcher or an editor may have written config.toml since.
pub(super) fn reload() {
    // A pick no save has reached yet would read back as the old value.
    super::config::write_back();
    let rows = match settings::written() {
        Some(written) => load(written, settings::get()).unwrap_or_else(|failure| {
            super::log(&format!(
                "graphics: no rows, config.toml does not load: {failure}"
            ));
            Vec::new()
        }),
        None => {
            super::log("graphics: no rows, no run's config.toml");
            Vec::new()
        }
    };
    if let Ok(mut page) = PAGE.lock() {
        *page = Page { items: rows, asked: None };
    }
}

pub(super) fn needs_restart() -> bool {
    PAGE.lock().is_ok_and(|page| page.items.iter().any(Item::needs_restart))
}

pub(super) fn row(sid: u32) -> Option<MenuRow> {
    let at = sid.checked_sub(FIRST_SID)? as usize;
    PAGE.lock().ok()?.items.get(at).map(Item::menu_row)
}

pub(super) fn choose(sid: u32, index: usize) {
    let Some(at) = sid.checked_sub(FIRST_SID) else { return };
    let Ok(mut page) = PAGE.lock() else { return };
    if at == 0 {
        if !page.items.first().is_some_and(|item| !item.pinned && index < item.picks.len()) {
            return;
        }
        page.asked = Some(index);
        drop(page);
        super::menu::push_preset_confirm_modal();
        return;
    }
    let Some((key, value)) = pick_at(&mut page.items, at as usize, index) else { return };
    drop(page);
    apply_live(key, value.as_ref());
    super::config::queue(key, value);
}

/// Turns the row of a setting that is only on or off to `on`.
pub(super) fn switch(sid: u32, on: bool) {
    let index = sid.checked_sub(FIRST_SID).and_then(|at| {
        PAGE.lock().ok()?.items.get(at as usize)?.states()?.iter().position(|&state| state == on)
    });
    if let Some(index) = index {
        choose(sid, index);
    }
}

pub(super) fn answer_preset(confirmed: bool) {
    let fill = PAGE.lock().ok().and_then(|mut page| {
        let index = page.asked.take().filter(|_| confirmed)?;
        fill_preset(&mut page.items, index)
    });
    if let Some(fill) = fill {
        for (key, value) in &fill {
            if super::config::pinned(key) {
                continue;
            }
            match *key {
                "graphics.lod_scale" => super::config::draft::set_lod_scale(number(value)),
                "graphics.grass_lod" => super::config::draft::set_grass_lod(number(value)),
                "graphics.motion_blur" => super::config::draft::set_motion_blur(value.as_bool().unwrap_or(true)),
                "graphics.motion_blur_scale" => super::config::draft::set_motion_blur_scale(number(value)),
                _ => {}
            }
        }
        super::log(&format!("graphics: preset applied, {} settings set", fill.len()));
        for (key, value) in fill {
            super::config::queue(key, Some(value));
        }
    }
    super::page::show_tab_in_place();
}

pub(super) fn sync_slider(sid: u32, reset: bool) {
    use super::config::draft::{self, ids::*};
    let (key, value) = match sid {
        SID_LOD => ("graphics.lod_scale", toml::Value::Float(draft::lod_scale().into())),
        SID_GRASS => ("graphics.grass_lod", toml::Value::Float(draft::grass_lod().into())),
        SID_MBLUR => ("graphics.motion_blur", toml::Value::Boolean(draft::motion_blur())),
        SID_MBLUR_SCALE => ("graphics.motion_blur_scale", toml::Value::Float(draft::motion_blur_scale().into())),
        _ => return,
    };
    let Ok(mut page) = PAGE.lock() else { return };
    let Some(item) = page.items.iter_mut().find(|item| item.key == key && !item.pinned) else { return };
    item.put((!reset).then_some(&graphics_ui::shortest(&value)));
    refresh(&mut page.items, false);
}

fn number(value: &toml::Value) -> f32 {
    value.as_float().or_else(|| value.as_integer().map(|n| n as f64)).unwrap_or(1.0) as f32
}

/// Sets the preset at `index` of its row's list and every row to the value it gives; gives the writes.
fn fill_preset(rows: &mut [Item], index: usize) -> Option<Vec<(&'static str, toml::Value)>> {
    let preset: Preset = rows.first().filter(|row| !row.pinned)?.picks.get(index)?.value.clone()?.try_into().ok()?;
    let fill = graphics_ui::preset_fill(preset);
    for (item, (_, value)) in rows.iter_mut().zip(&fill) {
        if !item.pinned {
            item.put(Some(value));
        }
    }
    refresh(rows, true);
    Some(fill)
}

/// What a row that changes live runs with since its last change, by key.
static APPLIED: Mutex<std::collections::BTreeMap<&'static str, Option<toml::Value>>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The value `key` runs with, where a live change of this run gave it one.
pub(super) fn applied(key: &str) -> Option<Option<toml::Value>> {
    APPLIED.lock().ok()?.get(key).cloned()
}

pub(super) fn apply_live(key: &'static str, value: Option<&toml::Value>) {
    if matches!(key, "display.hud_placement" | "display.cutscenes" | "title.achievement_popups" | "input.controller_icons" | "audio.mute" | "input.mouse_invert_y" | "input.background_gamepad" | "input.nintendo_by_label") || key.starts_with("input.buttons.") {
        if let Ok(mut applied) = APPLIED.lock() {
            applied.insert(key, value.cloned());
        }
    }
    if key == "display.hud_placement" {
        pengvin_game::ultrawide::center_hud(value.and_then(toml::Value::as_str) == Some("centered"));
    }
    if key == "display.cutscenes" {
        let cutscenes = value.and_then(|value| value.clone().try_into::<settings::Cutscenes>().ok()).unwrap_or_default();
        pengvin_game::ultrawide::frame_cutscenes(cutscenes.into());
    }
    if key == "title.achievement_popups" {
        pengvin_win32::achievements::set_popups(value.and_then(toml::Value::as_bool) != Some(false));
    }
    let on = value.and_then(toml::Value::as_bool) == Some(true);
    match key {
        "audio.mute" => pengvin_hle::modules::audio::sink::mute(on),
        "input.mouse_invert_y" => rico::mouse_tune::invert_y(on),
        "input.background_gamepad" => pengvin_hle::modules::set_background_gamepad(on),
        "input.nintendo_by_label" => pengvin_linux::input::set_switch_labels(value.and_then(toml::Value::as_bool) != Some(false)),
        _ => {}
    }
    if key == "input.controller_icons" {
        let icons = value.and_then(|value| value.clone().try_into().ok()).unwrap_or(settings::ControllerIcons::Auto);
        pengvin_linux::input::icons::set(icons.icons());
    }
    if let Some((from, to)) = settings::button_pair(key, value) {
        rico::pad::layout::set(from, to);
        pengvin_game::pad_effects::follow_button_layout();
    }
}

pub(super) fn reset(sid: u32) -> Option<&'static str> {
    let at = sid.checked_sub(FIRST_SID)? as usize;
    let mut page = PAGE.lock().ok()?;
    let key = restore(&mut page.items, at)?;
    let value = page.items[at].entry().value.clone();
    drop(page);
    apply_live(key, value.as_ref());
    super::config::queue::<toml::Value>(key, None);
    Some(key)
}

fn pick_at(rows: &mut [Item], at: usize, index: usize) -> Option<(&'static str, Option<toml::Value>)> {
    let change = rows.get_mut(at)?.choose(index)?;
    if at < KEYS.len() {
        refresh(rows, at == 0);
    }
    Some(change)
}

fn refresh(rows: &mut [Item], preset_changed: bool) {
    if preset_changed && let Some(preset) = rows.first().and_then(|item| item.entry().value.clone()) {
        for row in rows.iter_mut().filter_map(Item::graphics) {
            row.follow(&preset);
        }
    }
    graphics_ui::mark_custom(rows.iter_mut().filter_map(Item::graphics));
    for item in rows {
        if let Field::Graphics(row) = &item.field {
            (item.picks, item.selected) = options(row);
        }
    }
}

/// The row's list minus the set copy of its unset value, unless selected: a preset pick overwrites both anyway.
fn options(row: &Row) -> (Vec<Pick>, usize) {
    let (mut picks, mut selected) = row.options();
    if picks.first().is_some_and(|pick| pick.value.is_none()) {
        let inherited = row.inherited();
        if let Some(at) = picks
            .iter()
            .position(|pick| pick.value.as_ref().is_some_and(|value| graphics_ui::same(value, &inherited)))
            .filter(|&at| at != selected)
        {
            picks.remove(at);
            selected -= usize::from(selected > at);
        }
    }
    (picks, selected)
}

fn restore(rows: &mut [Item], at: usize) -> Option<&'static str> {
    let item = rows.get_mut(at).filter(|item| !item.pinned)?;
    let key = item.key;
    match &mut item.field {
        Field::Direct { entry, inherited } => {
            entry.value.clone_from(inherited);
            (item.picks, item.selected) = graphics_ui::menu_options(entry);
        }
        Field::Graphics(row) => {
            row.put(None);
            refresh(rows, at == 0);
        }
    }
    Some(key)
}

fn load(written: &Written, booted: &Settings) -> Result<Vec<Item>, Failure> {
    let mut resolved = settings::resolve_run(&written.file, written.profile.as_deref())?;
    let pinned = |key: &str| written.pinned.iter().any(|pin| pin == key);
    if pinned("title.console") {
        resolved.settings.title.console = booted.title.console;
        if matches!(resolved.origins.of("graphics.preset"), pengvin_core::config::Source::Default) {
            resolved.settings.graphics.preset = settings::default_preset(booted.title.console, booted.driver.gpu);
        }
    }
    let mut values = resolved.values();
    if !written.pinned.is_empty() {
        let booted = entries(booted);
        for entry in values.current.iter_mut().filter(|entry| pinned(&entry.key)) {
            entry.value = value_of(&booted, &entry.key);
        }
    }
    let mut items: Vec<_> = graphics_ui::rows(&resolved, &values).into_iter().zip(KEYS).map(|(mut row, &key)| {
        row.here |= pinned(key);
        Item { key, field: Field::Graphics(row), launch: None, pinned: pinned(key), picks: Vec::new(), selected: 0 }
    }).collect();
    refresh(&mut items, true);
    for &key in listed() {
        let entry = values.current.iter().find(|entry| entry.key == key).expect("a menu key is a setting").clone();
        let inherited = value_of(&values.inherited, key);
        let (picks, selected) = graphics_ui::menu_options(&entry);
        items.push(Item { key, field: Field::Direct { entry, inherited }, launch: None, picks, selected, pinned: pinned(key) });
    }
    let running = entries(booted);
    let preset = graphics_ui::preset_fill(booted.graphics.preset);
    for (at, item) in items.iter_mut().enumerate() {
        if !item.pinned && graphics_ui::next_launch(item.key) {
            // A graphics row the run left unset booted with its preset's value.
            let running = value_of(&running, item.key).or_else(|| preset.get(at).map(|(_, value)| value.clone()));
            item.launch = Some(LaunchValues { opened: item.value(), running });
        }
    }
    Ok(items)
}

pub(super) fn entries(settings: &Settings) -> Vec<Entry> {
    let mut out = Vec::new();
    settings.entries("", &Origins::default(), &mut out);
    out
}

fn value_of(entries: &[Entry], key: &str) -> Option<toml::Value> {
    entries.iter().find(|entry| entry.key == key)?.value.clone()
}

impl Item {
    fn value(&self) -> Option<toml::Value> {
        match &self.field {
            Field::Graphics(row) => Some(row.entry.value.clone().unwrap_or_else(|| row.inherited())),
            Field::Direct { entry, .. } => entry.value.clone(),
        }
    }

    fn needs_restart(&self) -> bool {
        let same = |a: &Option<toml::Value>, b: &Option<toml::Value>| match (a, b) {
            (Some(a), Some(b)) => graphics_ui::same(a, b),
            (a, b) => a == b,
        };
        self.launch.as_ref().is_some_and(|launch| {
            let picked = self.value();
            !same(&picked, &launch.opened) && !same(&picked, &launch.running)
        })
    }

    fn entry(&self) -> &Entry {
        match &self.field {
            Field::Graphics(row) => &row.entry,
            Field::Direct { entry, .. } => entry,
        }
    }

    fn graphics(&mut self) -> Option<&mut Row> {
        match &mut self.field {
            Field::Graphics(row) => Some(row),
            Field::Direct { .. } => None,
        }
    }

    fn put(&mut self, value: Option<&toml::Value>) {
        match &mut self.field {
            Field::Graphics(row) => row.put(value),
            Field::Direct { entry, .. } => entry.value = value.cloned(),
        }
    }

    fn menu_row(&self) -> MenuRow {
        let entry = self.entry();
        let value = entry.value.as_ref();
        let mut help =
            vec![impact_help(self.key, entry.help).unwrap_or_else(|| entry.help.to_owned())];
        if let Field::Graphics(row) = &self.field {
            help.push(row.source_note());
            help.extend(graphics_ui::warning(self.key, value).map(str::to_owned));
            if self.pinned && let Some(value) = value {
                help.push(format!("Launch options override saved settings ({}).", graphics_ui::label(entry, value)));
            }
        } else {
            if let Some((_, to)) = settings::button_pair(self.key, value) {
                help.push(settings::button_line(&entry.title, to, &self.picks[self.selected].label));
            }
            if self.pinned {
                help.push(PINNED_NOTE.to_owned());
            }
        }
        if graphics_ui::next_launch(self.key) {
            help.push(graphics_ui::NEXT_LAUNCH.to_owned());
        }
        help.retain(|line| !line.is_empty());
        MenuRow {
            title: entry.title.clone(),
            help: help.join("\n"),
            labels: self.picks.iter().map(|pick| pick.label.clone()).collect(),
            selected: self.selected,
            on: self.states().and_then(|states| states.get(self.selected).copied()),
            pinned: self.pinned,
        }
    }

    /// Whether each pick turns the setting on, for a setting that is only on or off.
    fn states(&self) -> Option<Vec<bool>> {
        self.picks.iter().map(|pick| match (&pick.value, &self.field) {
            (Some(value), _) => value.as_bool(),
            (None, Field::Graphics(row)) => row.inherited().as_bool(),
            (None, Field::Direct { .. }) => None,
        }).collect()
    }

    fn choose(&mut self, index: usize) -> Option<(&'static str, Option<toml::Value>)> {
        if self.pinned || index == self.selected {
            return None;
        }
        let value = self.picks.get(index)?.value.clone();
        self.put(value.as_ref());
        self.selected = index;
        Some((self.key, value))
    }
}

use toml::Value;

use pengvin_game::resolution::Fsr4Preset;

pub(crate) struct Retired {
    pub key: &'static str,
    pub now: Now,
}

pub(crate) enum Now {
    Always(Lit),
    Gone(Kind, &'static str),
    Moved(&'static str),
    Switch(&'static str),
    Computed(fn(&Value, &Seen<'_>) -> Option<Vec<Assign>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Bool,
    Str,
    BoolOrStr,
    Number,
    NumberPair,
}

impl Kind {
    fn matches(self, value: &Value) -> bool {
        match self {
            Self::Bool => value.is_bool(),
            Self::Str => value.is_str(),
            Self::BoolOrStr => value.is_bool() || value.is_str(),
            Self::Number => value.is_float() || value.is_integer(),
            Self::NumberPair => value.as_array().is_some_and(|arr| {
                arr.len() == 2 && arr.iter().all(|v| v.is_float() || v.is_integer())
            }),
        }
    }
}

pub(crate) enum Lit {
    Bool(bool),
    Float(f64),
    Str(&'static str),
}

impl Lit {
    fn matches_type(&self, value: &Value) -> bool {
        match self {
            Self::Bool(_) => value.is_bool(),
            Self::Float(_) => value.is_float() || value.is_integer(),
            Self::Str(_) => value.is_str(),
        }
    }

    fn holds(&self, value: &Value) -> bool {
        match (self, value) {
            (Self::Bool(want), Value::Boolean(have)) => want == have,
            (Self::Float(want), Value::Float(have)) => want == have,
            (Self::Float(want), Value::Integer(have)) => *want == *have as f64,
            (Self::Str(want), Value::String(have)) => want == have,
            _ => false,
        }
    }

    fn shown(&self) -> String {
        match self {
            Self::Bool(value) => value.to_string(),
            Self::Float(value) => value.to_string(),
            Self::Str(value) => format!("{value:?}"),
        }
    }
}

pub(crate) struct Assign {
    key: &'static str,
    value: Value,
    over: bool,
}

impl Assign {
    pub fn unless_set(key: &'static str, value: impl Into<Value>) -> Self {
        Self { key, value: value.into(), over: false }
    }

    pub fn over(key: &'static str, value: impl Into<Value>) -> Self {
        Self { key, value: value.into(), over: true }
    }
}

#[derive(Clone, Copy)]
enum Above<'a> {
    None,
    Profile(&'a toml::Table),
    Cli(&'a toml::Table),
}

pub(crate) struct Seen<'a> {
    part: &'a dyn Part,
    above: Above<'a>,
}

impl Seen<'_> {
    pub fn get(&self, key: &str) -> Option<Value> {
        self.part.get(key)
    }

    pub fn above(&self, key: &str) -> Option<Value> {
        match self.above {
            Above::None => None,
            Above::Profile(top) | Above::Cli(top) => Part::get(top, key),
        }
    }

    pub fn in_profile(&self) -> bool {
        matches!(self.above, Above::Profile(_))
    }

    pub fn has_above(&self) -> bool {
        !matches!(self.above, Above::None)
    }
}

pub(crate) const RETIRED: &[Retired] = &[
    Retired { key: "graphics.directional_shadow_quality", now: Now::Computed(sun_shadow_quality) },
    Retired { key: "display.fsr4", now: Now::Computed(fsr4) },
    Retired { key: "display.full_regeneration", now: Now::Computed(full_regeneration) },
    Retired { key: "dev.anti_lag", now: Now::Computed(anti_lag) },
    Retired { key: "display.hdr_paper_white", now: Now::Gone(Kind::Number, "HDR passes through, so set paper white in the title") },
    Retired { key: "dev.shadow_batch", now: Now::Switch("experiments.shadow_batch") },
    Retired { key: "dev.lighting_first", now: Now::Switch("experiments.lighting_first") },
    Retired { key: "dev.slot2_demand", now: Now::Switch("experiments.slot2_demand") },
    Retired { key: "dev.shared_tables", now: Now::Always(Lit::Bool(false)) },
    Retired { key: "dev.linear_readback", now: Now::Switch("experiments.linear_readback") },
    Retired { key: "dev.recording_threads", now: Now::Moved("experiments.recording_threads") },
    Retired { key: "dev.recording_async_compute", now: Now::Moved("experiments.recording_async_compute") },
    Retired { key: "run.rdna1_adaptive_stock", now: Now::Moved("run.adaptive_stock") },
    Retired { key: "dev.kept_mb", now: Now::Moved("experiments.kept_mb") },
    Retired { key: "dev.fsr_sharpness", now: Now::Moved("display.fsr_sharpness") },
    Retired { key: "dev.nv05", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.pager_vram", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.targets_on_card", now: Now::Always(Lit::Str("auto")) },
    Retired { key: "dev.glass_scene", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "graphics.vrs_enabled", now: Now::Gone(Kind::Bool, "Variable Rate Shading did nothing before 0.3.2 and now blurs textures; turn it on again to use it") },
    Retired { key: "graphics.rt_local_shadow_fix", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.dlss_frame_generation_camera", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.arena", now: Now::Always(Lit::Bool(false)) },
    Retired { key: "dev.mip_bias", now: Now::Always(Lit::Float(0.0)) },
    Retired { key: "dev.lod_scale", now: Now::Moved("graphics.lod_scale") },
    Retired { key: "dev.portable", now: Now::Computed(portable) },
    Retired { key: "title.affinity", now: Now::Computed(affinity) },
    Retired { key: "dev.rico.mouse_device", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.vehicle_hold", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.live_prompts", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.icon_art", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.key_prompts", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.wheel_pointer", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "dev.rico.wheel_offset", now: Now::Gone(Kind::NumberPair, "the weapon wheel's pointer is no longer tuned") },
    Retired { key: "dev.rico.wheel_margin", now: Now::Gone(Kind::Number, "the weapon wheel's pointer is no longer tuned") },
    Retired { key: "dev.rico.wheel_speed", now: Now::Gone(Kind::Number, "the weapon wheel's pointer is no longer tuned") },
    Retired { key: "display.dlss", now: Now::Computed(dlss) },
    Retired { key: "display.xefg", now: Now::Computed(provider_xefg) },
    Retired { key: "display.apex_nr", now: Now::Computed(provider_apex_nr) },
    Retired { key: "display.dlss_frame_generation", now: Now::Computed(provider_dlss) },
    Retired { key: "display.frame_generation", now: Now::Computed(provider_fsr) },
    Retired { key: "display.dlss_frame_generation_frames", now: Now::Moved("display.frame_generation_frames") },
    Retired { key: "display.interpolate_floating_ui", now: Now::Always(Lit::Bool(true)) },
    Retired { key: "run.rest", now: Now::Gone(Kind::Bool, "shaders no longer compile after the title exits; run.precompile = \"all\" compiles them before launch") },
    Retired { key: "dev.asi", now: Now::Moved("title.mods") },
    Retired { key: "dev.mod_menu", now: Now::Gone(Kind::BoolOrStr, "the cheat menu is now a native mod on the Mods page") },
    Retired { key: "title.mod_menu", now: Now::Gone(Kind::BoolOrStr, "the cheat menu is now a native mod on the Mods page") },
    Retired { key: "title.mod_menu_dir", now: Now::Gone(Kind::Str, "the cheat menu is now a native mod on the Mods page") },
    Retired { key: "title.villain_wear", now: Now::Gone(Kind::BoolOrStr, "Villain Wear is now a native mod on the Mods page") },
    Retired { key: "title.villain_wear_dir", now: Now::Gone(Kind::Str, "Villain Wear is now a native mod on the Mods page") },
    Retired { key: "display.load_ray_tracing", now: Now::Computed(load_ray_tracing) },
    Retired { key: "display.detail_distance", now: Now::Computed(detail_distance) },
    Retired { key: "display.grass_distance", now: Now::Computed(grass_distance) },
    Retired { key: "graphics.preset", now: Now::Computed(console_preset) },
];

/// The "console" preset was the title's pick for `title.console`: Series S on a Series S, else Series X.
fn console_preset(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    if value.as_str()? != "console" {
        return None;
    }
    let console = seen.get("title.console").or_else(|| seen.above("title.console"));
    let preset = if console.as_ref().and_then(Value::as_str) == Some("series-s") { "series_s" } else { "series_x" };
    Some(vec![Assign::over("graphics.preset", preset)])
}

/// Ray tracing can no longer be off: Minimal, saved as `off`, is the least.
fn load_ray_tracing(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    Some(if value.as_bool()? { Vec::new() } else { vec![Assign::over("display.ray_tracing", "off")] })
}

fn detail_distance(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    shared_distance(value, seen, "graphics.lod_scale", |values| values.lod_scale)
}

fn grass_distance(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    shared_distance(value, seen, "graphics.grass_lod", |values| values.grass_lod)
}

/// A distance kept as a share of the title's own becomes the value it gave: the share of what `key` holds, set
/// here, above or by the preset. All of it leaves `key` as it is.
fn shared_distance(
    value: &Value,
    seen: &Seen<'_>,
    key: &'static str,
    preset: fn(&pengvin_game::graphics_settings::Graphics) -> Option<f32>,
) -> Option<Vec<Assign>> {
    let share = match value.as_str()? {
        "full" => return Some(Vec::new()),
        "three_quarters" => 0.75,
        "half" => 0.5,
        "quarter" => 0.25,
        _ => return None,
    };
    let number = |value: Value| value.as_float().or_else(|| value.as_integer().map(|n| n as f64));
    let own = seen.get(key).or_else(|| seen.above(key)).and_then(number);
    let own = own.unwrap_or_else(|| f64::from(preset(&preset_values(seen)).unwrap_or(1.0)));
    Some(vec![Assign::over(key, (own * share * 1000.0).round() / 1000.0)])
}

/// Every graphics value the preset the part reads gives.
fn preset_values(seen: &Seen<'_>) -> pengvin_game::graphics_settings::Graphics {
    use pengvin_game::graphics_settings::{Graphics, Preset};
    let either = |key: &str| seen.get(key).or_else(|| seen.above(key));
    let series_s = either("title.console").is_some_and(|console| console.as_str() == Some("series-s"));
    let preset = either("graphics.preset").and_then(|value| value.try_into::<Preset>().ok());
    Graphics::preset_values(preset.unwrap_or(if series_s { Preset::SeriesS } else { Preset::SeriesX }))
}

fn sun_shadow_quality(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    let quality = match value.as_str()? {
        "high" => "medium",
        other => other,
    };
    Some(vec![Assign::unless_set("graphics.sun_shadow_quality", quality)])
}

fn full_regeneration(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    let quality = if value.as_bool()? { "native" } else { "performance" };
    Some(vec![Assign::unless_set("display.regeneration_quality", quality)])
}

fn fsr4(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    let preset = value.as_str()?;
    if preset == "off" {
        return Some(vec![Assign::unless_set("display.upscaler", "title")]);
    }
    value.clone().try_into::<Fsr4Preset>().ok()?;
    Some(vec![Assign::unless_set("display.upscaler", "fsr4"), Assign::unless_set("display.upscaler_quality", preset)])
}

fn anti_lag(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    let above = seen.above("display.frame_start");
    let start = match (value.as_bool()?, above.as_ref().and_then(Value::as_str)) {
        (true, _) => Some("anti_lag"),
        (false, None | Some("anti_lag")) => Some("present_timed"),
        (false, Some(_)) => None,
    };
    Some(start.map(|start| Assign::unless_set("display.frame_start", start)).into_iter().collect())
}

fn portable(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    (value.as_str()? == "structures").then(|| vec![Assign::unless_set("dev.portable", "descriptors")])
}

fn affinity(value: &Value, _: &Seen<'_>) -> Option<Vec<Assign>> {
    matches!(value.as_str()?, "ccd" | "title").then(|| vec![Assign::unless_set("title.affinity", "split")])
}

fn dlss(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    let asked = match value.as_str()? {
        "off" => false,
        "m" => true,
        _ => return None,
    };
    let over_fsr4 = match (seen.get("display.upscaler"), seen.get("display.fsr4")) {
        (Some(upscaler), _) => upscaler.as_str() == Some("fsr4"),
        (None, Some(preset)) => preset.as_str().is_some_and(|preset| preset != "off"),
        (None, None) if seen.in_profile() => seen.above("display.upscaler").is_some_and(|upscaler| upscaler.as_str() == Some("fsr4")),
        (None, None) => true,
    };
    Some(if asked && over_fsr4 { vec![Assign::over("display.upscaler", "dlss")] } else { Vec::new() })
}

fn any_legacy_fg_on(seen: &Seen<'_>) -> bool {
    let switch = |key: &str| seen.get(key).and_then(|value| value.as_bool()) == Some(true);
    let dlss_on = seen
        .get("display.dlss_frame_generation")
        .and_then(|value| value.as_str().map(|mode| matches!(mode, "lite" | "full")))
        .unwrap_or(false);
    switch("display.xefg") || switch("display.apex_nr") || dlss_on || switch("display.frame_generation")
}

fn provider_off(seen: &Seen<'_>, stops: &[&str]) -> Vec<Assign> {
    if any_legacy_fg_on(seen) {
        return Vec::new();
    }
    let explicit_new = seen
        .get("display.frame_generation")
        .and_then(|value| value.as_str().map(str::to_owned));
    if let Some(current) = explicit_new.as_deref() {
        return if stops.contains(&current) {
            vec![Assign::unless_set("display.frame_generation", "off")]
        } else {
            Vec::new()
        };
    }
    let below = seen.above("display.frame_generation");
    let turned_off = below
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|below| stops.contains(&below));
    if turned_off || !seen.has_above() {
        vec![Assign::unless_set("display.frame_generation", "off")]
    } else {
        Vec::new()
    }
}

fn provider_switch_for(value: &Value, seen: &Seen<'_>, name: &'static str, stops: &[&str]) -> Option<Vec<Assign>> {
    if value.as_bool()? {
        Some(vec![Assign::unless_set("display.frame_generation", name)])
    } else {
        Some(provider_off(seen, stops))
    }
}

fn provider_xefg(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    provider_switch_for(value, seen, "xefg", &["xefg"])
}

fn provider_apex_nr(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    provider_switch_for(value, seen, "apex_nr", &["apex_nr"])
}

fn provider_fsr(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    provider_switch_for(value, seen, "fsr", &["fsr"])
}

fn provider_dlss(value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
    match value.as_str()? {
        "lite" => Some(vec![Assign::unless_set("display.frame_generation", "lite")]),
        "full" => Some(vec![Assign::unless_set("display.frame_generation", "full")]),
        "off" => Some(provider_off(seen, &["lite", "full"])),
        _ => None,
    }
}

impl Retired {
    fn assigns(&self, value: &Value, seen: &Seen<'_>) -> Option<Vec<Assign>> {
        match &self.now {
            Now::Always(lit) => lit.matches_type(value).then(Vec::new),
            Now::Gone(kind, _) => kind.matches(value).then(Vec::new),
            Now::Moved(key) => Some(vec![Assign::unless_set(key, value.clone())]),
            Now::Switch(key) => Some(vec![Assign::unless_set(key, if value.as_bool()? { "on" } else { "off" })]),
            Now::Computed(from) => from(value, seen),
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct Folded {
    pub any: bool,
    pub set: Vec<(&'static str, Value)>,
    pub differs: Vec<(&'static str, Value)>,
    pub dropped: Vec<String>,
}

impl Folded {
    fn add(&mut self, other: Self) {
        self.any |= other.any;
        self.set.extend(other.set);
        self.differs.extend(other.differs);
        self.dropped.extend(other.dropped);
    }

    pub fn warn(&self) {
        for why in &self.dropped {
            tracing::warn!("{why}");
        }
    }
}

pub(crate) trait Part {
    fn get(&self, key: &str) -> Option<Value>;
    fn remove(&mut self, key: &str);
    fn set(&mut self, key: &str, value: Value);
}

fn split(key: &str) -> (&str, Vec<&str>) {
    let mut tables: Vec<&str> = key.split('.').collect();
    let leaf = tables.pop().unwrap_or_default();
    (leaf, tables)
}

impl Part for toml::Table {
    fn get(&self, key: &str) -> Option<Value> {
        let (leaf, tables) = split(key);
        let mut table = self;
        for name in tables {
            table = table.get(name)?.as_table()?;
        }
        table.get(leaf).cloned()
    }

    fn remove(&mut self, key: &str) {
        let (leaf, tables) = split(key);
        let mut table = self;
        for name in tables {
            match table.get_mut(name).and_then(Value::as_table_mut) {
                Some(inner) => table = inner,
                None => return,
            }
        }
        table.remove(leaf);
    }

    fn set(&mut self, key: &str, value: Value) {
        let (leaf, tables) = split(key);
        let mut table = self;
        for name in tables {
            let Some(inner) = table.entry(name).or_insert_with(|| toml::Table::new().into()).as_table_mut() else {
                return;
            };
            table = inner;
        }
        table.insert(leaf.to_owned(), value);
    }
}

pub(crate) struct Edited<'a>(pub &'a mut dyn toml_edit::TableLike);

impl Part for Edited<'_> {
    fn get(&self, key: &str) -> Option<Value> {
        let (leaf, tables) = split(key);
        let mut table: &dyn toml_edit::TableLike = &*self.0;
        for name in tables {
            table = table.get(name)?.as_table_like()?;
        }
        plain(table.get(leaf)?.as_value()?)
    }

    fn remove(&mut self, key: &str) {
        let (leaf, tables) = split(key);
        if let Ok(Some(table)) = super::table_at(&mut *self.0, &tables, false) {
            table.remove(leaf);
        }
    }

    fn set(&mut self, key: &str, value: Value) {
        let (leaf, tables) = split(key);
        if let Ok(Some(table)) = super::table_at(&mut *self.0, &tables, true) {
            table.insert(leaf, toml_edit::value(super::edit_value(&value)));
        }
    }
}

fn plain(value: &toml_edit::Value) -> Option<Value> {
    let mut bare = value.clone();
    bare.decor_mut().clear();
    toml::from_str::<toml::Table>(&format!("value = {bare}")).ok()?.remove("value")
}

fn is_path_key(key: &str) -> bool {
    matches!(
        key,
        "dev.asi"
            | "title.mods"
            | "dev.mod_menu"
            | "title.mod_menu"
            | "title.mod_menu_dir"
            | "title.villain_wear"
            | "title.villain_wear_dir"
    )
}

pub(crate) fn fold(part: &mut dyn Part, top: Option<&toml::Table>) -> Folded {
    fold_with(part, top.map_or(Above::None, Above::Profile))
}

pub(crate) fn fold_cli(part: &mut dyn Part, top: &toml::Table) -> Folded {
    fold_with(part, Above::Cli(top))
}

fn fold_with(part: &mut dyn Part, above: Above<'_>) -> Folded {
    let seen = Seen { part: &*part, above };
    let found: Vec<_> = RETIRED
        .iter()
        .filter_map(|retired| {
            let value = part.get(retired.key)?;
            let assigns = retired.assigns(&value, &seen)?;
            Some((retired, value, assigns))
        })
        .collect();
    let mut folded = Folded { any: !found.is_empty(), ..Folded::default() };
    for (retired, ..) in &found {
        part.remove(retired.key);
    }
    for (retired, value, assigns) in found {
        match &retired.now {
            Now::Always(runs) if !runs.holds(&value) => {
                folded.dropped.push(format!("{} = {value} no longer applies: it is always {}", retired.key, runs.shown()));
                folded.differs.push((retired.key, value.clone()));
            }
            Now::Gone(_, why) => folded.dropped.push(format!("{} no longer applies: {why}", retired.key)),
            _ => {}
        }
        for assign in assigns {
            if assign.over {
                part.set(assign.key, assign.value.clone());
                folded.set.push((assign.key, assign.value));
            } else if let Some(existing) = part.get(assign.key) {
                if existing != assign.value {
                    if is_path_key(retired.key) || is_path_key(assign.key) {
                        folded.dropped.push(format!(
                            "{} ignored: {} takes precedence",
                            retired.key, assign.key
                        ));
                    } else {
                        folded.dropped.push(format!(
                            "{} = {value} ignored: {} = {existing} takes precedence",
                            retired.key, assign.key
                        ));
                    }
                }
            } else {
                part.set(assign.key, assign.value.clone());
                folded.set.push((assign.key, assign.value));
            }
        }
    }
    folded
}

pub(crate) fn fold_config(table: &mut toml::Table) -> Folded {
    let mut folded = fold(table, None);
    let mut top = table.clone();
    top.remove("profile");
    if let Some(Value::Table(profiles)) = table.get_mut("profile") {
        for (_, part) in profiles.iter_mut() {
            if let Value::Table(part) = part {
                folded.add(fold(part, Some(&top)));
            }
        }
    }
    folded
}

pub(crate) fn fold_document(document: &mut toml_edit::DocumentMut) -> Folded {
    let mut folded = fold(&mut Edited(document.as_table_mut()), None);
    let mut top: toml::Table = toml::from_str(&document.to_string()).unwrap_or_default();
    top.remove("profile");
    if let Some(profiles) = document.get_mut("profile").and_then(toml_edit::Item::as_table_like_mut) {
        for (_, part) in profiles.iter_mut() {
            if let Some(part) = part.as_table_like_mut() {
                folded.add(fold(&mut Edited(part), Some(&top)));
            }
        }
    }
    folded
}

pub(crate) fn current(keys: impl IntoIterator<Item = (String, Value)>) -> (toml::Table, Vec<(&'static str, Value)>) {
    let mut part = toml::Table::new();
    for (key, value) in keys {
        part.set(&key, value);
    }
    let differs = fold(&mut part, None).differs;
    (part, differs)
}

pub(crate) fn find(key: &str) -> Option<&'static Retired> {
    RETIRED.iter().find(|retired| retired.key == key)
}

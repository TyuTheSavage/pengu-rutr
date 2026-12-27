use super::*;
use pengvin_core::config::Shape;

fn variable(entry: &Entry) -> bool {
    let Some((section, key)) = entry.key.split_once('.') else {
        return false;
    };
    if entry.key.starts_with(pengvin_core::switch::PREFIX) {
        return true;
    }
    if key.contains('.') || matches!(entry.shape, Shape::Path) {
        return false;
    }
    match section {
        "graphics" | "experiments" | "audio" => true,
        "display" => !matches!(key, "monitor" | "window_system" | "hud"),
        "input" => !matches!(key, "key_binds" | "mark_key" | "rotate_phone_key"),
        "title" => !matches!(key, "mod_menu" | "mods"),
        "run" => matches!(key, "precompile" | "warm_objects"),
        "dev" => matches!(
            key,
            "portable"
                | "discard_zero"
                | "discard_poison"
                | "discard_tally"
                | "pager_drift"
                | "title_set"
        ),
        _ => false,
    }
}

#[cfg(feature = "launcher")]
fn schema() -> Vec<Entry> {
    let mut entries = Vec::new();
    Settings::default().entries("", &Origins::default(), &mut entries);
    entries.into_iter().filter(variable).collect()
}

#[cfg(feature = "launcher")]
pub(crate) fn catalog() -> serde_json::Value {
    use serde_json::json;
    let controls = schema()
        .into_iter()
        .map(|entry| {
            let mut detail = json!({"default":entry.value,"title":entry.title});
            match entry.shape {
                Shape::Switch => detail["values"] = json!([false, true]),
                Shape::Choice { options, open } => {
                    detail[if open { "examples" } else { "values" }] =
                        json!(options.into_iter().map(|c| c.value).collect::<Vec<_>>());
                }
                Shape::Slider { min, max, step } => {
                    detail["range"] = json!({"min":min,"max":max,"step":step})
                }
                _ => (),
            }
            if !entry.help.is_empty() {
                detail["help"] = json!(entry.help);
            }
            (entry.key, detail)
        })
        .chain(pengvin_core::switch::all().into_iter().map(|switch| {
            let detail = json!({
                "help": switch.help(),
                "live": switch.applies() == pengvin_core::switch::Applies::Live,
                "parameter": true,
                "values": [0, 1],
            });
            (switch.key().to_owned(), detail)
        }))
        .collect::<serde_json::Map<_, _>>();
    controls.into()
}

pub(crate) fn applied(s: &Settings, decided: &Decided) -> BTreeMap<String, String> {
    let mut entries = Vec::new();
    s.entries("", &Origins::default(), &mut entries);
    decided
        .ran(entries)
        .into_iter()
        .filter(variable)
        .filter_map(|entry| {
            let value = entry.value?;
            let value = value
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| value.to_string());
            (value.len() <= 160 && !value.chars().any(char::is_control))
                .then_some((entry.key, value))
        })
        .collect()
}

#[cfg(feature = "launcher")]
impl Settings {
    pub(crate) fn check_graphics(config: &str, deps: &Path) -> anyhow::Result<()> {
        let mut settings = Self::default();
        let layer: SettingsLayer = toml::from_str(config)?;
        settings.apply(&layer, "", &Source::File, &mut Origins::default());
        settings.paths.deps = Place::new(deps);
        if let Some(step) = crate::setup::pending(&settings).first() {
            anyhow::bail!(step.missing(&settings));
        }
        Ok(())
    }

    pub fn measurement(
        &self,
        gpu: Option<[u32; 2]>,
        v: &pengvin_experiments::Config,
        legacy: bool,
    ) -> anyhow::Result<String> {
        v.validate_controls()?;
        let mut settings = if v.defaults {
            let mut defaults = Self::default();
            defaults.driver.vulkan = self.driver.vulkan.clone();
            defaults
        } else {
            self.clone()
        };
        settings.experiments = Experiments::default();
        let schema = schema();
        for key in v.set.keys() {
            anyhow::ensure!(
                schema.iter().any(|e| e.key == *key),
                "not available in experiments: {key}"
            );
        }
        let mut overrides = SettingsLayer::default();
        let mut set = |key: &str, value: &str| {
            Settings::set(&mut overrides, key, value)
                .map_err(|err| anyhow::anyhow!("{key}={value}: {err}"))
        };
        if let Some(preset) = v.preset {
            settings.graphics = Graphics::default();
            set("graphics.preset", preset.name())?;
        }
        if let Some([w, h]) = v.resolution {
            set("display.output", &format!("{w}x{h}"))?;
        }
        if let Some(value) = &v.upscaler {
            set("display.upscaler", value)?;
        }
        if let Some(value) = &v.quality {
            set("display.upscaler_quality", value)?;
        }
        if let Some(value) = v.rt {
            set("display.ray_tracing", if value { "on" } else { "off" })?;
        }
        set("display.frame_generation", v.fg.as_deref().unwrap_or("off"))?;
        for (key, value) in &v.set {
            set(key, &value.to_string())?;
        }
        if let Some(policy) = v.precompile {
            set(
                "run.precompile",
                match policy {
                    pengvin_experiments::Precompile::First => "first",
                    pengvin_experiments::Precompile::All => "all",
                    pengvin_experiments::Precompile::Off => "off",
                },
            )?;
        }
        if let Some([vendor, device]) = gpu {
            set("driver.gpu", &format!("{vendor:04x}:{device:04x}"))?;
        }
        overrides.display.window_system = Some(WindowSystem::Wayland);
        overrides.display.fullscreen.get_or_insert(true);
        overrides.display.hud_config = Some(None);
        let mut origins = Origins::default();
        settings.apply(&overrides, "", &Source::File, &mut origins);
        if v.defaults {
            settings.apply_gpu_defaults(&origins, settings.driver.gpu);
        }
        anyhow::ensure!(
            !matches!(settings.driver.vulkan, Vulkan::Manifest { .. }),
            "custom driver paths are not allowed"
        );
        if let Some(problem) = settings.display.conflicts().first() {
            anyhow::bail!("{problem}");
        }
        if let Some(problem) = settings.experiments.conflict() {
            anyhow::bail!("{problem}");
        }
        settings.graphics.validate().map_err(anyhow::Error::msg)?;
        let mut entries = Vec::new();
        settings.entries("", &origins, &mut entries);
        let mut allowed = toml::Table::new();
        for entry in entries {
            let Some((section, key)) = entry.key.split_once('.') else {
                continue;
            };
            let inherited = (matches!(section, "graphics" | "display")
                && !matches!(entry.shape, Shape::Path))
                || matches!(
                    entry.key.as_str(),
                    "title.console"
                        | "title.affinity"
                        | "title.docked_power"
                        | "title.fast_simulation"
                        | "title.fast_lighting"
                        | "run.precompile"
                        | "run.warm_objects"
                        | "driver.vulkan"
                        | "driver.gpu"
                );
            let inherited = inherited
                && !(entry.key == "display.frame_warp" && !settings.display.frame_warp)
                && !(entry.key == "display.fsr_motion" && settings.display.fsr_motion == FsrMotion::Off)
                && !(entry.key == "display.frame_generation_guard" && !settings.display.frame_generation_guard)
                && !(entry.key == "display.xefg_async" && settings.display.xefg_async)
                && !(entry.key == "display.frame_catch_up" && settings.display.frame_catch_up)
                && !(entry.key == "display.fsr_graphics_present" && !settings.display.fsr_graphics_present)
                && !(entry.key == "display.hud_placement" && settings.display.hud_placement == HudPlacement::Edges)
                && !(entry.key == "display.cutscenes" && settings.display.cutscenes == Cutscenes::default())
                && !(entry.key.starts_with("display.neural_") && !settings.display.neural_rendering)
                && !(entry.key == "display.colour_filter" && !settings.display.colour_filter)
                && !(entry.key == "display.water_filter" && settings.display.water_filter)
                && !(entry.key == "display.menu_frame_rate" && settings.display.menu_frame_rate == MenuFrameRate::Off)
                && !(entry.key == "display.fog_smoothing" && settings.display.fog_smoothing == FogSmoothing::Filter)
                && !(legacy
                    && (entry.diagnostic
                        || key.contains('.')
                        || entry.key == "display.refresh_slots"));
            if !inherited && !v.set.contains_key(&entry.key) {
                continue;
            }
            if let Some(value) = entry.value {
                allowed
                    .entry(section)
                    .or_insert_with(|| toml::Table::new().into())
                    .as_table_mut()
                    .unwrap()
                    .insert(key.into(), value);
            }
        }
        for key in v.set.keys() {
            let (section, field) = key.split_once('.').unwrap();
            anyhow::ensure!(
                allowed.get(section).and_then(|s| s.get(field)).is_some(),
                "setting is not available: {key}"
            );
        }
        allowed.insert("game".into(), "/title".into());
        allowed.insert(
            "paths".into(),
            toml::Table::from_iter([("deps".into(), "/deps".into())]).into(),
        );
        Ok(toml::to_string(&allowed)?)
    }
}

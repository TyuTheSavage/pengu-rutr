//! The title's commands. All changes go through a single menu draft and its profile-aware save.

use std::collections::{BTreeMap, BTreeSet};

use pengvin_core::config::{Entry, Origins, Section, Shape, Source};
use pengvin_core::console::{Action, Command, Error, Handler, Outcome, Registry};
use serde_json::{Value, json};

use super::config::{self, console as rows, draft};
use super::{gpu_caps, graphics, menu, page, shared, ultrawide};
use crate::graphics_ui;
use crate::settings::{self, FrameGeneration, Settings, SettingsLayer};
use pengvin_game::resolution::Upscaler;

const PRESET: &str = "graphics.preset";

pub fn keys() -> Vec<&'static str> {
    rows::keys()
        .map(|(_, key)| key)
        .chain(graphics_ui::KEYS.iter().chain(graphics::listed()).copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn entries(settings: &Settings) -> Vec<Entry> {
    let mut all = Vec::new();
    settings.entries("", &Origins::default(), &mut all);
    let keys = keys();
    all.retain(|e| keys.contains(&e.key.as_str()));
    all
}

fn next_launch_only(key: &str) -> bool {
    graphics_ui::next_launch(key)
        || key == shared::RAY_REGENERATION && !pengvin_gpu::external::rr::attached()
        || key == shared::DEPTH_OF_FIELD
        || key == shared::RAY_TRACED[2] && config::shadows_at_launch().is_some()
        || key == shared::HUD_SCALE && super::boot_state().is_some_and(|st| st.use_vi_ultrawide)
}

fn needs_menu(key: &str) -> bool {
    shared::FOV.contains(&key)
        || matches!(
            key,
            shared::MINIMAP_ZOOM
                | shared::HUD_SCALE
                | shared::OUTPUT
                | shared::ASPECT_RATIO
                | shared::UPSCALER
                | shared::UPSCALER_QUALITY
                | shared::DLSS_PRESET
                | shared::RECONSTRUCTION
        )
}

fn schema(entry: Entry) -> Value {
    let key = entry.key.as_str();
    let slider = |[min, max, step]: [f32; 3]| Shape::Slider {
        min: f64::from(min),
        max: f64::from(max),
        step: f64::from(step),
    };
    let shape = match key {
        shared::MULTIPLIER => slider([2.0, 6.0, 1.0]),
        shared::LOD_SCALE => slider(config::LOD_STEPS),
        shared::GRASS_LOD => slider(config::GRASS_STEPS),
        shared::MOTION_BLUR_SCALE => slider(config::BLUR_SCALE_STEPS),
        shared::PERF_HUD_SCALE => slider([0.5, 2.0, 0.1]),
        shared::PERF_HUD_ALPHA => slider([0.1, 1.0, 0.05]),
        shared::PERF_HUD_BACKGROUND => slider([0.0, 1.0, 0.05]),
        shared::MOUSE_SENSITIVITY | shared::AIM_SENSITIVITY => slider(config::SENSITIVITY_STEPS),
        _ => entry.shape.clone(),
    };
    let mut detail = match shape {
        Shape::Switch => json!({"type":"boolean","values":[false,true]}),
        Shape::Choice { options, open } => {
            let choices: Vec<_> = options.into_iter().map(|option| option.value).collect();
            json!({"type":"choice", "values":choices, "open":open})
        }
        Shape::Slider { min, max, step } => {
            let number = |n: f64| pengvin_core::config::shown(&n);
            json!({"type":"number","min":number(min),"max":number(max),"step":number(step)})
        }
        _ => {
            let values = if graphics::listed().contains(&key) {
                graphics_ui::menu_options(&entry)
                    .0
                    .into_iter()
                    .filter_map(|pick| pick.value)
                    .collect()
            } else {
                graphics_ui::offered(&entry)
            };
            json!({"type":"number","values":values,"open":true})
        }
    };
    detail["help"] = json!(entry.help);
    detail["next_launch"] = json!(next_launch_only(key));
    if needs_menu(key) {
        detail["requires_menu"] = json!(true);
    }
    detail["pinned"] = json!(config::pinned(&entry.key));
    detail
}

fn list(registry: &Registry, args: &[String]) -> Outcome {
    no_args(args)?;
    let settings: BTreeMap<_, _> = entries(&Settings::default())
        .into_iter()
        .map(|entry| (entry.key.clone(), schema(entry)))
        .collect();
    Ok(json!({"commands":registry.describe(), "settings":settings}))
}

fn no_args(args: &[String]) -> Result<(), Error> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(Error::new("invalid_arguments", "Expected no arguments"))
    }
}

fn unknown(key: &str) -> Error {
    Error::new("unknown_setting", pengvin_core::console::unknown(key, keys()))
}

fn get(_: &Registry, args: &[String]) -> Outcome {
    let settings = settings::get();
    let mut live = BTreeMap::new();
    let preset: BTreeMap<_, _> = graphics_ui::preset_fill(settings.graphics.preset)
        .into_iter()
        .collect();
    for entry in entries(settings) {
        let key = entry.key.as_str();
        if !args.is_empty() && !args.iter().any(|arg| arg == key) {
            continue;
        }
        let boot = &settings.display;
        let value = match key {
            shared::DEPTH_OF_FIELD => Some(crate::title::depth_of_field_active().into()),
            shared::OUTPUT => {
                let (w, h) = config::live_output();
                if w == 0 || h == 0 {
                    entry.value
                } else {
                    Some(format!("{w}x{h}").into())
                }
            }
            shared::UPSCALER | shared::UPSCALER_QUALITY => match ultrawide::running_upscaler() {
                Some((backend, _)) if key == shared::UPSCALER => {
                    pengvin_core::config::shown(&gpu_caps::upscaler(backend))
                }
                Some((_, quality)) => pengvin_core::config::shown(&shared::quality_of(quality)),
                None => entry.value,
            },
            shared::FRAME_GENERATION => {
                pengvin_core::config::shown(&FrameGeneration::at(config::running_generation().0))
            }
            shared::MULTIPLIER => {
                let shown = config::running_generation().1;
                (shown >= 2).then(|| (shown as i64).into())
            }
            shared::FRAME_INTERVAL
                if shared::rate_waits_for_restart(
                    config::frame_rate_interval(),
                    boot.frame_interval,
                ) =>
            {
                entry.value
            }
            _ if next_launch_only(key) => entry.value.or_else(|| preset.get(key).cloned()),
            _ if rows::keys().any(|(_, row)| row == key) => rows::get(key),
            // No draft row: the value the menu's own setter last applied, else the launch value.
            _ => super::graphics::applied(key).unwrap_or(entry.value),
        };
        live.insert(entry.key, value);
    }
    for key in args {
        if !live.contains_key(key) {
            return Err(unknown(key));
        }
    }
    Ok(json!(live))
}

struct Batch {
    requested: BTreeSet<&'static str>,
    setters: Vec<Box<dyn FnOnce()>>,
    writes: Vec<(&'static str, toml::Value)>,
    output: Vec<Box<dyn FnOnce()>>,
    confirm: bool,
}

fn alert(name: &str) -> Error {
    Error::new(
        "confirmation_required",
        format!("{name} requires --confirm"),
    )
}

fn prepare(args: &[String], mut candidate: Settings) -> Result<Batch, Error> {
    let keys = keys();
    let mut layer = SettingsLayer::default();
    let mut requested = BTreeSet::new();
    let mut confirm = false;
    for arg in args {
        if arg == "--confirm" && !confirm {
            confirm = true;
            continue;
        }
        let (key, raw) = arg
            .split_once('=')
            .ok_or_else(|| Error::new("invalid_arguments", "Expected KEY=VALUE"))?;
        let key = *keys
            .iter()
            .find(|&&k| k == key)
            .ok_or_else(|| unknown(key))?;
        if !requested.insert(key) {
            return Err(Error::new("duplicate_setting", key));
        }
        if config::pinned(key) {
            return Err(Error::new("pinned", key));
        }
        Settings::set(&mut layer, key, raw)
            .map_err(|e| Error::new("invalid_value", format!("{key}: {e}")))?;
    }
    if requested.is_empty() {
        return Err(Error::new("invalid_arguments", "Expected KEY=VALUE"));
    }
    if !candidate.title.menu
        && let Some(key) = requested.iter().find(|key| needs_menu(key))
    {
        return Err(Error::new(
            "menu_disabled",
            format!("{key} requires title.menu"),
        ));
    }
    if requested.contains(shared::ASPECT_RATIO) && config::pinned(shared::OUTPUT) {
        return Err(Error::new("pinned", shared::OUTPUT));
    }
    if let Some(backend) = layer.display.upscaler
        && matches!(backend, Upscaler::Off | Upscaler::Title)
        && config::pinned(shared::FRAME_GENERATION)
    {
        return Err(Error::new("pinned", shared::FRAME_GENERATION));
    }
    let preset = requested.contains(PRESET);
    if preset {
        if !confirm {
            return Err(alert(crate::settings::title(PRESET)));
        }
        // The same fill as the preset alert. Explicit picks in the batch win, in either order.
        let fill = graphics_ui::preset_fill(layer.graphics.preset.expect("preset parsed"));
        for (key, value) in fill {
            if !config::pinned(key) && requested.insert(key) {
                Settings::set(&mut layer, key, &value.to_string())
                    .map_err(|e| Error::new("invalid_value", e))?;
            }
        }
    }
    candidate.apply(&layer, "", &Source::File, &mut Origins::default());
    candidate
        .graphics
        .validate()
        .map_err(|e| Error::new("invalid_value", e))?;
    let mut setters = Vec::new();
    let mut output = Vec::new();
    let mut writes = Vec::new();
    let values = entries(&candidate);
    for key in &requested {
        let draft_row = rows::keys().any(|(_, k)| k == *key);
        if draft_row {
            let target = if matches!(*key, shared::ASPECT_RATIO | shared::OUTPUT) {
                &mut output
            } else {
                &mut setters
            };
            target.push(
                rows::prepare(key, &candidate)
                    .map_err(|e| Error::new("invalid_value", format!("{key}: {e}")))?,
            );
        }
        // Store the entire preset even where a draft setter sees an unchanged value.
        if !draft_row || preset && key.starts_with("graphics.") {
            let value = values
                .iter()
                .find(|entry| entry.key == *key)
                .and_then(|entry| entry.value.clone())
                .ok_or_else(|| Error::new("invalid_value", *key))?;
            writes.push((*key, value));
        }
    }
    Ok(Batch {
        requested,
        setters,
        writes,
        output,
        confirm,
    })
}

fn idle() -> Result<(), Error> {
    if page::is_active() || draft::active() || menu::confirming() {
        return Err(Error::new("busy", "Close the open menu or alert first"));
    }
    Ok(())
}

fn set(args: &[String]) -> Result<Action, Error> {
    idle()?;
    // Validate dependent rows against the current selection, including earlier console and menu edits.
    let mut current = settings::get().clone();
    current.display.upscaler = gpu_caps::upscaler(config::upscaler_backend());
    current.display.frame_generation = FrameGeneration::at(config::frame_gen_backend());
    current.display.ray_tracing = config::ray_tracing_mode();
    (
        current.display.dlss_preset,
        current.display.ray_reconstruction,
    ) = config::dlss_selection();
    let boot_rate = current.display.frame_interval;
    let batch = prepare(args, current)?;
    let touches_output = !batch.output.is_empty();
    let mut next_launch = BTreeSet::new();
    // The menu holds these two picks separately. Stage aspect before size, and roll both
    // back on refusal before any other setter (including controller previews) runs.
    if touches_output {
        for pick in batch.output {
            pick();
        }
        if !batch.confirm && config::output_unconfirmed() {
            config::finish_output(false);
            return Err(alert("Output size"));
        }
        if !config::picked_output_changes_live() {
            next_launch.insert(shared::OUTPUT);
        }
    }
    next_launch.extend(
        batch
            .requested
            .iter()
            .copied()
            .filter(|key| next_launch_only(key)),
    );
    let rate = batch.requested.contains(shared::FRAME_INTERVAL);
    let upscaling = [shared::UPSCALER, shared::UPSCALER_QUALITY]
        .into_iter()
        .filter(|key| batch.requested.contains(key))
        .collect::<Vec<_>>();
    Ok(Box::new(move || {
        if touches_output {
            config::finish_output(batch.confirm);
        }
        draft::begin();
        for set in batch.setters {
            set();
        }
        for (key, value) in batch.writes {
            // As the menu's row does: live where the setting is, and saved.
            super::graphics::apply_live(key, Some(&value));
            config::queue(key, Some(value));
        }
        if rate && shared::rate_waits_for_restart(draft::frame_rate_interval(), boot_rate) {
            next_launch.insert(shared::FRAME_INTERVAL);
        }
        if !upscaling.is_empty()
            && !ultrawide::picked_upscaler_swaps_live(draft::upscaler_backend(), draft::quality())
        {
            next_launch.extend(upscaling);
        }
        draft::finish();
        if !config::try_save() {
            return Err(Error::new(
                "save_failed",
                "Applied changes could not be saved",
            ));
        }
        Ok(json!({"saved":true,"next_launch":next_launch}))
    }))
}

fn restart(args: &[String]) -> Result<Action, Error> {
    no_args(args)?;
    idle()?;
    if !crate::run::restart::can_restart() {
        return Err(Error::new(
            "restart_unavailable",
            "Restart is unavailable in this run",
        ));
    }
    Ok(Box::new(|| {
        if !config::try_save() {
            return Err(Error::new(
                "save_failed",
                "Could not save before restarting",
            ));
        }
        crate::run::restart::request().map_err(|why| Error::new("restart_failed", why))?;
        Ok(json!("Restart requested"))
    }))
}

fn quit(args: &[String]) -> Result<Action, Error> {
    no_args(args)?;
    idle()?;
    Ok(Box::new(|| {
        if !config::try_save() {
            return Err(Error::new("save_failed", "Could not save before closing"));
        }
        pengvin_win32::psm::end_title("console quit");
        Ok(json!("Closing the title"))
    }))
}

pub fn registry() -> Registry {
    let mut registry = Registry::default();
    let help = Command {
        name: "console.help",
        alias: "help",
        help: "List commands and settings.",
        arguments: json!([]),
        changes_state: false,
        benchmark_safe: true,
        confirmation: "never",
        handler: Handler::Query(list),
    };
    let commands = [
        Command {
            name: "console.list",
            alias: "list",
            arguments: json!([]),
            ..help
        },
        Command {
            name: "settings.get",
            alias: "get",
            help: "Read live values for [KEY…].",
            arguments: json!([{"name":"KEY","type":"setting","values":"settings","repeated":true,"required":false}]),
            handler: Handler::Query(get),
            ..help
        },
        Command {
            name: "settings.set",
            alias: "set",
            help: "Apply KEY=VALUE… together. Use --confirm to accept alerts.",
            arguments: json!([{"name":"KEY=VALUE","type":"assignment","values":"settings","repeated":true,"required":true},
                {"name":"--confirm","type":"flag","required":false}]),
            changes_state: true,
            benchmark_safe: false,
            confirmation: "conditional",
            handler: Handler::Prepare(set),
        },
        Command {
            name: "title.restart",
            alias: "restart",
            help: "Restart with saved settings. Progress since the last save is lost.",
            arguments: json!([]),
            changes_state: true,
            benchmark_safe: false,
            confirmation: "never",
            handler: Handler::Prepare(restart),
        },
        Command {
            name: "title.quit",
            alias: "quit",
            help: "Close the title.",
            arguments: json!([]),
            changes_state: true,
            benchmark_safe: false,
            confirmation: "never",
            handler: Handler::Prepare(quit),
        },
        help,
    ];
    for command in commands {
        registry.register(command).expect("unique console command");
    }
    registry
}

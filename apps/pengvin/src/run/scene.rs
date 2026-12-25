use std::fmt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use pengvin_hle::settings::KeyScript;
use pengvin_runtime::route::{Route, Scenes, Text};
use serde::{Deserialize, Serialize};

use super::bench::{ENTER_AT_THE_MENU, Verdict};
use super::channel::Message;
use super::child::Exit;
use crate::settings::{Flag, ScriptLayer, SettingsLayer};

/// A scene for `--scene`: `built-in:NAME` or a file, made absolute here since the title runs elsewhere.
pub fn parse(text: &str) -> Result<Text<Scenes>, String> {
    use serde::de::IntoDeserializer;
    let scene = Text::<Scenes>::deserialize(IntoDeserializer::<serde::de::value::Error>::into_deserializer(text))
        .map_err(|error| error.to_string())?;
    let scene = match scene {
        Text::File(file) => {
            let file = std::path::absolute(&*file).map_err(|error| format!("{text}: {error}"))?;
            if !file.is_file() {
                return Err(format!("{}: no such file", file.display()));
            }
            Text::File(pengvin_core::paths::Place::new(file))
        }
        built_in => built_in,
    };
    pengvin_runtime::route::scene::validate(&scene)?;
    Ok(scene)
}

/// The title takes itself from its menu into the world, runs the scene, and closes when it ends.
pub fn flag(scene: &Text<Scenes>) -> Flag {
    let mut layer = SettingsLayer::default();
    layer.display.hud = Some(false);
    layer.dev.keys.menu = Some(Some(
        KeyScript::parse(ENTER_AT_THE_MENU).expect("the keys a scene presses at the menu"),
    ));
    layer.dev.script = ScriptLayer {
        route: Some(Some(Route::Scene(scene.clone()))),
        exit_at_end: Some(true),
        ..ScriptLayer::default()
    };
    Flag::new(format!("--scene {scene}"), layer)
}

/// The shots a run wrote, by name.
fn shots(folder: &Path) -> Vec<PathBuf> {
    let mut shots: Vec<PathBuf> = std::fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(|entry| Some(entry.ok()?.path()))
                .filter(|path| path.extension().is_some_and(|e| e == "png"))
                .collect()
        })
        .unwrap_or_default();
    shots.sort();
    shots
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Scened {
    pub scene: String,
    #[serde(flatten)]
    pub verdict: Verdict,
    pub shots: Vec<PathBuf>,
}

impl Scened {
    pub fn new(scene: &Text<Scenes>, said: &[Message], folder: &Path) -> Self {
        Self {
            scene: scene.to_string(),
            verdict: Verdict::heard(said),
            shots: shots(folder),
        }
    }

    pub fn exit(&self, title: Exit) -> ExitCode {
        self.verdict.exit(title)
    }
}

impl fmt::Display for Scened {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scene {}: {}", self.scene, self.verdict)?;
        for shot in &self.shots {
            write!(f, "\n  shot {}", shot.display())?;
        }
        Ok(())
    }
}

pub fn measurement() -> anyhow::Result<Text<Scenes>> {
    let Some(plan) = crate::benchmark::cli::instruments(false)
        .filter(|i| !i.shots.is_empty() || !i.points.is_empty())
    else {
        return parse("built-in:downtown").map_err(anyhow::Error::msg);
    };
    use std::fmt::Write;
    let mut text = String::new();
    let capture = plan.points.is_empty();
    anyhow::ensure!(
        plan.shots.len() <= 16 && plan.points.len() <= 64 && (capture || plan.shots.is_empty()),
        "invalid route plan"
    );
    for (i, shot) in plan.shots.iter().chain(&plan.points).enumerate() {
        anyhow::ensure!(shot.valid(), "invalid capture {}", i + 1);
        if let Some([x, y, z]) = shot.position {
            let heading = shot
                .heading
                .map_or_else(|| "-".to_owned(), |v| v.to_string());
            writeln!(&mut text, "go point{i} {x} {y} {z} {heading}")?;
        }
        if let Some([h, m]) = shot.clock {
            writeln!(&mut text, "clock {h}:{m:02}")?;
        }
        if let Some(weather) = &shot.weather {
            writeln!(&mut text, "weather {weather}")?;
        }
        for (key, value) in [("freeze", shot.freeze), ("empty", shot.empty)] {
            if let Some(enabled) = value {
                writeln!(&mut text, "{key} {}", if enabled { "on" } else { "off" })?;
            }
        }
        if let Some(hide) = shot.hide_player {
            writeln!(&mut text, "player {}", if hide { "hide" } else { "show" })?;
        }
        if shot.wait_ms > 0 {
            writeln!(
                &mut text,
                "wait {}.{:03}",
                shot.wait_ms / 1000,
                shot.wait_ms % 1000
            )?;
        }
        if capture {
            writeln!(&mut text, "shot frame{i:02}")?;
        }
    }
    std::fs::write("/out/scene.txt", text)?;
    parse("/out/scene.txt").map_err(anyhow::Error::msg)
}

pub fn pictures(scene: &Scened) -> anyhow::Result<()> {
    use pengvin_core::measurement::Event;
    let inputs = crate::benchmark::cli::instruments(false);
    if inputs.as_ref().is_some_and(|i| !i.points.is_empty()) {
        return Ok(());
    }
    let Some(plan) = inputs.filter(|i| !i.shots.is_empty()) else {
        if let [path] = &scene.shots[..] {
            use base64::Engine;
            let rgb = image::open(path)?
                .resize_exact(320, 180, image::imageops::FilterType::Triangle)
                .to_rgb8();
            super::emit(Event::Pixels {
                rgb_320x180: base64::engine::general_purpose::STANDARD.encode(rgb.as_raw()),
            });
        }
        return Ok(());
    };
    let mut remaining = plan.pixels.min(pengvin_core::measurement::scene::PIXELS);
    for (i, shot) in plan.shots.iter().enumerate() {
        let name = format!("frame{i:02}.png");
        let Some(path) = scene
            .shots
            .iter()
            .find(|path| path.file_name() == Some(name.as_ref()))
        else {
            break;
        };
        let image = image::open(path)?;
        let source = [image.width(), image.height()];
        if let Some([x, y, w, h]) = shot.region(source) {
            let pixels = w as usize * h as usize;
            if pixels <= remaining {
                let rgb = image.crop_imm(x, y, w, h).into_rgb8();
                std::fs::write(format!("/out/frame{i:02}.rgb"), rgb.as_raw())?;
                remaining -= pixels;
            }
        }
        super::emit(Event::Picture { source });
    }
    Ok(())
}

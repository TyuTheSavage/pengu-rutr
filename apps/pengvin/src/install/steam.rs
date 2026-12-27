//! Native port of larp-xmem's linux/launcher/steam_shortcut.py.
//! Steam owns its in-memory shortcuts while running; only edit its files while it is closed.
mod vdf;

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use vdf::{Map, Value};

#[derive(Clone, Copy)]
pub enum Target {
    Launcher,
    Title,
}

impl Target {
    fn name(self) -> &'static str {
        match self {
            Self::Launcher => "PengVIn Launcher",
            Self::Title => "Grand Theft Auto VI",
        }
    }
}

pub struct Shortcut {
    target: Target,
    exe: String,
    /// The executable itself, which a shortcut made before the distrobox was entered names.
    direct: Option<String>,
    start: String,
    options: String,
    artwork: Vec<(&'static str, Vec<u8>)>,
}

impl Shortcut {
    pub fn new(
        target: Target,
        config: &Path,
        profile: Option<&str>,
        game: Option<&Path>,
    ) -> Result<Self> {
        // Keep installed shortcuts following updates, but let a development build add itself.
        let exe = if super::runs_installed() {
            super::current().join("pengvin")
        } else {
            std::env::current_exe()?
        };
        Self::prepare(
            target,
            &exe,
            super::Distrobox::current().as_ref(),
            &std::env::current_dir()?,
            config,
            profile,
            game,
        )
    }

    fn prepare(
        target: Target,
        exe: &Path,
        distrobox: Option<&super::Distrobox>,
        start: &Path,
        config: &Path,
        profile: Option<&str>,
        game: Option<&Path>,
    ) -> Result<Self> {
        let command = match target {
            Target::Launcher => "gui",
            Target::Title => "run",
        };
        let mut options = format!(
            "{command} --config {}",
            quote(path_text(&std::path::absolute(config)?)?)?
        );
        if let Some(profile) = profile {
            options.push_str(&format!(" --profile {}", quote(profile)?));
        }
        let direct = quote(path_text(exe)?)?;
        let (exe, direct) = match distrobox {
            // Steam runs on the host, which may lack the box's libraries. Its LD_PRELOAD is not for distrobox.
            Some(distrobox) => {
                options = format!(
                    "-u LD_PRELOAD {} enter -n {} -- {direct} {options}",
                    quote(&distrobox.enter)?,
                    quote(&distrobox.name)?
                );
                (quote("/usr/bin/env")?, Some(direct))
            }
            None => (direct, None),
        };
        let icon = match target {
            Target::Launcher => pengvin_gui::ICON_LARGE,
            Target::Title => pengvin_gui::TITLE_ICON_LARGE,
        };
        let mut artwork = vec![];
        for (suffix, candidates) in [
            (
                "_icon",
                &[
                    "xbs_logo_150.png",
                    "xbs_logo_480.png",
                    "xbs_logo_44.png",
                    "xbs_logo_store.png",
                ][..],
            ),
            (
                "p",
                &["xbs_logo_store.png", "xbs_logo_480.png", "xbs_splash.png"][..],
            ),
            ("_hero", &["xbs_splash.png", "xbs_logo_480.png"][..]),
            (
                "_logo",
                &["xbs_logo_480.png", "xbs_logo_150.png", "xbs_logo_store.png"][..],
            ),
        ] {
            let source = if matches!(target, Target::Title) {
                let game = game.context("Choose the title folder first")?;
                ensure!(
                    game.join(crate::run::plan::GAME_EXE).is_file(),
                    "Choose a valid title folder first"
                );
                candidates
                    .iter()
                    .map(|name| game.join(name))
                    .find(|path| path.is_file())
            } else {
                None
            };
            let bytes = match source {
                Some(path) => fs::read(&path)
                    .with_context(|| format!("Reading artwork from {}", path.display()))?,
                None => icon.to_vec(),
            };
            if suffix == "_hero" {
                artwork.push(("", bytes.clone()));
            }
            artwork.push((suffix, bytes));
        }
        Ok(Self {
            target,
            exe,
            direct,
            start: quote(path_text(start)?)?,
            options,
            artwork,
        })
    }

    pub fn add(&self) -> Result<()> {
        let configs = configs(&pengvin_core::paths::home())?;
        self.write(&configs, steam_closed)
    }

    fn write(&self, configs: &[PathBuf], closed: impl Fn() -> Result<()>) -> Result<()> {
        closed()?;
        ensure!(
            !configs.is_empty(),
            "Open Steam and sign in once before adding a shortcut"
        );
        // Validate every account before writing any of them. Keep our locks until the whole operation ends.
        let mut pending = vec![];
        for config in configs {
            let lock = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(config.join("pengvin-shortcuts.lock"))?;
            lock.try_lock()
                .context("Another PengVIn window is adding a Steam shortcut")?;
            let path = config.join("shortcuts.vdf");
            let original = read_optional(&path)?;
            let (bytes, appid) = self
                .update(original.as_deref().unwrap_or_default(), config)
                .with_context(|| format!("Reading {}", path.display()))?;
            pending.push((lock, path, original, bytes, appid));
        }
        for (_lock, path, original, bytes, appid) in &pending {
            let config = path.parent().unwrap();
            closed()?;
            ensure!(
                read_optional(path)? == *original,
                "Steam shortcuts changed; try again with Steam closed"
            );
            let grid = config.join("grid");
            fs::create_dir_all(&grid)?;
            for (suffix, art) in &self.artwork {
                atomic_write(&grid.join(format!("{appid}{suffix}.png")), art)?;
            }
            if let Some(original) = original {
                back_up(config, original)?;
            }
            closed()?;
            ensure!(
                read_optional(path)? == *original,
                "Steam shortcuts changed; try again with Steam closed"
            );
            atomic_write(path, bytes).with_context(|| format!("Saving {}", path.display()))?;
        }
        Ok(())
    }

    fn update(&self, bytes: &[u8], config: &Path) -> Result<(Vec<u8>, u32)> {
        let mut root = vdf::parse(bytes)?;
        let Some(Value::Map(entries)) = root
            .iter_mut()
            .find(|(key, _)| key.eq_ignore_ascii_case(b"shortcuts"))
            .map(|(_, value)| value)
        else {
            anyhow::bail!("Missing Steam shortcuts map");
        };
        ensure!(
            entries.iter().all(|(key, value)| !key.is_empty()
                && key.iter().all(u8::is_ascii_digit)
                && matches!(value, Value::Map(_))),
            "Invalid Steam shortcut entry"
        );
        let name = vdf::string(self.target.name());
        let exe = vdf::string(&self.exe);
        let naming = |exe: &Value| {
            entries.iter().position(|(_, value)| match value {
                Value::Map(entry) => {
                    vdf::get(entry, "AppName") == Some(&name) && vdf::get(entry, "Exe") == Some(exe)
                }
                _ => false,
            })
        };
        let found = naming(&exe).or_else(|| {
            self.direct
                .as_deref()
                .and_then(|direct| naming(&vdf::string(direct)))
        });
        let mut entry = match found {
            Some(index) => match &entries[index].1 {
                Value::Map(entry) => entry.clone(),
                _ => unreachable!(),
            },
            None => Map::new(),
        };
        let appid = match vdf::get(&entry, "appid") {
            Some(Value::Scalar(2, value)) => u32::from_le_bytes(value.as_slice().try_into()?),
            None => {
                libdeflater::crc32(format!("{}{}", self.exe, self.target.name()).as_bytes())
                    | 0x8000_0000
            }
            _ => anyhow::bail!("Invalid Steam shortcut AppID"),
        };
        ensure!(!entries.iter().enumerate().any(|(index, (_, value))| Some(index) != found && matches!(value, Value::Map(other) if vdf::get(other, "appid") == Some(&vdf::int(appid)))), "Another Steam shortcut has the same AppID");
        for (key, value) in [
            ("appid", vdf::int(appid)),
            ("AppName", name),
            ("Exe", exe),
            ("StartDir", vdf::string(&self.start)),
            ("LaunchOptions", vdf::string(&self.options)),
            (
                "icon",
                vdf::string(path_text(&config.join(format!("grid/{appid}_icon.png")))?),
            ),
        ] {
            vdf::set(&mut entry, key, value);
        }
        if found.is_none() {
            for key in [
                "IsHidden",
                "OpenVR",
                "Devkit",
                "DevkitOverrideAppID",
                "LastPlayTime",
            ] {
                vdf::set(&mut entry, key, vdf::int(0));
            }
            for key in ["AllowDesktopConfig", "AllowOverlay"] {
                vdf::set(&mut entry, key, vdf::int(1));
            }
            for key in ["ShortcutPath", "DevkitGameID", "FlatpakAppID"] {
                vdf::set(&mut entry, key, vdf::string(""));
            }
            vdf::set(&mut entry, "tags", Value::Map(vec![]));
        }
        if let Some(index) = found {
            entries[index].1 = Value::Map(entry);
        } else {
            let index = (0..)
                .find(|index: &usize| {
                    !entries
                        .iter()
                        .any(|(key, _)| key == index.to_string().as_bytes())
                })
                .unwrap();
            entries.push((index.to_string().into_bytes(), Value::Map(entry)));
        }
        Ok((vdf::encode(&root), appid))
    }
}

fn path_text(path: &Path) -> Result<&str> {
    path.to_str().context("Steam requires a UTF-8 path")
}

fn quote(text: &str) -> Result<String> {
    ensure!(
        !text.contains(['\0', '\n', '\r']),
        "Steam shortcut arguments cannot contain line breaks or NUL"
    );
    Ok(format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('$', "\\$")
            .replace('`', "\\`")
    ))
}

fn configs(home: &Path) -> Result<Vec<PathBuf>> {
    let mut configs = vec![];
    let mut seen = HashSet::new();
    for root in [
        ".local/share/Steam/userdata",
        ".steam/root/userdata",
        ".steam/steam/userdata",
        ".var/app/com.valvesoftware.Steam/.local/share/Steam/userdata",
        "snap/steam/common/.local/share/Steam/userdata",
    ] {
        let entries = match fs::read_dir(home.join(root)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name == "0" || !name.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let config = entry.path().join("config");
            if config.is_dir() {
                let path = config.canonicalize()?;
                let meta = fs::metadata(&path)?;
                if seen.insert((meta.dev(), meta.ino())) {
                    configs.push(path);
                }
            }
        }
    }
    configs.sort();
    Ok(configs)
}

fn steam_closed() -> Result<()> {
    let uid = fs::metadata("/proc/self")?.uid();
    for process in fs::read_dir("/proc")? {
        let process = process?;
        if process.metadata().is_ok_and(|m| m.uid() == uid)
            && fs::read(process.path().join("comm")).is_ok_and(|name| name == b"steam\n")
        {
            anyhow::bail!(
                "Exit Steam before adding a shortcut, then reopen it to see your library"
            );
        }
    }
    Ok(())
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Keep every list a shortcut was added to. A list that Steam lost must not replace the good one.
fn back_up(config: &Path, original: &[u8]) -> Result<()> {
    let mut path = config.join("shortcuts.vdf.bak");
    let mut number = 0;
    while let Some(kept) = read_optional(&path)? {
        if kept == original {
            return Ok(());
        }
        number += 1;
        path = config.join(format!("shortcuts.vdf.bak.{number}"));
    }
    atomic_write(&path, original)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file =
        tempfile::NamedTempFile::new_in(path.parent().context("Missing Steam config folder")?)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;

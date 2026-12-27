//! The benchmark tab: the exports the checkout wrote, the export the details page reads, and the one a
//! button starts. The run itself is the checkout's own `pengvin benchmark`, on the window's profile.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use pengvin_core::paths;
use pengvin_gui::locale::en;
use serde::Deserialize;

use super::{details, said};

/// A shareable benchmark export in the data folder, named by its run ID.
pub(super) struct Export {
    pub run_id: String,
    pub modified: SystemTime,
}

/// The folder the checkout writes its exports to: `benchmarks/` under the data home.
pub(super) fn folder() -> PathBuf {
    paths::data_home().join("benchmarks")
}

/// Whether `name` is a run ID: 32 lowercase hex digits, optionally `-<index>` for an in-game run.
pub(super) fn run_id_shaped(name: &str) -> bool {
    let (session, index) = match name.split_once('-') {
        Some((session, index)) => (session, Some(index)),
        None => (name, None),
    };
    session.len() == 32
        && session
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        && index.is_none_or(|index| {
            index
                .parse::<u64>()
                .is_ok_and(|value| value != 0 && value.to_string() == index)
        })
}

/// Every export in `dir`, newest first. A benchmark CLI run is its 32-digit ID; an in-game run is
/// `<session-id>-<index>`, so the file name is the run ID in both cases. Only run-ID names are
/// listed, so a session or settings snapshot dropped in the folder is never offered as an export.
pub(super) fn exports(dir: &Path) -> Vec<Export> {
    let mut exports: Vec<Export> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension()? != "json" {
                return None;
            }
            let run_id = path.file_stem()?.to_str()?;
            if !run_id_shaped(run_id) {
                return None;
            }
            let metadata = entry.metadata().ok()?;
            Some(Export {
                run_id: run_id.to_owned(),
                modified: metadata.modified().ok()?,
            })
        })
        .collect();
    exports.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| b.run_id.cmp(&a.run_id)));
    exports
}

/// The export file Export saves for `run_id`.
pub(super) fn export_path(dir: &Path, run_id: &str) -> PathBuf {
    dir.join(pengvin_core::measurement::benchmark::export_name(run_id))
}

/// Deletes the export of `run_id` from `dir`, any saved name for it, and its recorded frames
/// folder (`<dir>/frames/<run_id>`). Only a run-ID name referring to a regular export file in
/// `dir` is accepted, and symlinks are refused so nothing outside the run's own files can be
/// removed through it.
pub(super) fn delete_export(dir: &Path, run_id: &str) -> Result<(), String> {
    if !run_id_shaped(run_id) {
        return Err("not a benchmark run".into());
    }
    let path = export_path(dir, run_id);
    let meta = std::fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
    if !meta.file_type().is_file() {
        return Err("not a benchmark run export".into());
    }
    std::fs::remove_file(&path).map_err(|error| error.to_string())?;
    if let Err(error) = forget_name(dir, run_id) {
        tracing::warn!(%error, run_id, "deleted benchmark run export, but kept its entry in run-names.json");
    }
    delete_frames(dir, run_id)
}

/// Removes `<dir>/frames/<run_id>` when it is a real directory. Missing folders are ignored;
/// symlinks (either `frames` itself or `<run_id>`) and other non-directories are refused.
fn delete_frames(dir: &Path, run_id: &str) -> Result<(), String> {
    let frames_root = dir.join("frames");
    match std::fs::symlink_metadata(&frames_root) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => return Err("recorded frames: not a directory".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("recorded frames: {error}")),
    }
    let frames_dir = frames_root.join(run_id);
    match std::fs::symlink_metadata(&frames_dir) {
        Ok(meta) if meta.file_type().is_dir() => std::fs::remove_dir_all(&frames_dir)
            .map_err(|error| format!("recorded frames: {error}")),
        Ok(_) => Err("recorded frames: not a directory".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("recorded frames: {error}")),
    }
}

/// Drops `run_id` from `run-names.json` if the file exists and carries a name for it.
/// A missing file is not created; an unreadable file is left as it is.
fn forget_name(dir: &Path, run_id: &str) -> Result<(), String> {
    let file = names_file(dir);
    if !file.exists() {
        return Ok(());
    }
    let failed = |error: &dyn std::fmt::Display| format!("run-names.json: {error}");
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".run-names.lock"))
        .map_err(|error| failed(&error))?;
    lock.lock().map_err(|error| failed(&error))?;
    let mut names = read_names(&file)?;
    if names.remove(run_id).is_none() {
        return Ok(());
    }
    let mut temporary = tempfile::NamedTempFile::new_in(dir).map_err(|error| failed(&error))?;
    let json = serde_json::to_string_pretty(&names).map_err(|error| failed(&error))?;
    writeln!(temporary, "{json}").map_err(|error| failed(&error))?;
    temporary
        .persist(&file)
        .map_err(|error| failed(&error.error))?;
    Ok(())
}

/// The names the player gave runs, by run ID.
pub(super) type Names = std::collections::BTreeMap<String, String>;

/// The longest name a run is given, in characters: a label for the list, not a description.
const NAME_LIMIT: usize = 60;

/// Where the names are kept: beside the exports and never inside them, so a shared export says only what was measured.
fn names_file(dir: &Path) -> PathBuf {
    dir.join("run-names.json")
}

/// `text` as a name: one line, the spaces around it gone, at most `NAME_LIMIT` characters. `None` when nothing is
/// left of it, which takes a run's name away.
fn clean_name(text: &str) -> Option<String> {
    let line: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let name: String = line
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(NAME_LIMIT)
        .collect();
    let name = name.trim_end();
    (!name.is_empty()).then(|| name.to_owned())
}

fn read_names(file: &Path) -> Result<Names, String> {
    match std::fs::read(file) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).map_err(|error| format!("run-names.json: {error}"))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Names::new()),
        Err(error) => Err(format!("run-names.json: {error}")),
    }
}

/// The names in `dir`. A file that cannot be read gives none, and every run is still listed.
pub(super) fn names(dir: &Path) -> Names {
    read_names(&names_file(dir)).unwrap_or_default()
}

/// Gives `run_id` the name `text` stands for, or takes its name away when nothing is left of `text`, and returns the
/// name it has now. The change is made to what the file holds now, so a name set in another launcher window is kept;
/// a file that cannot be read is left as it is.
pub(super) fn name_run(dir: &Path, run_id: &str, text: &str) -> Result<Option<String>, String> {
    if !run_id_shaped(run_id) {
        return Err("not a benchmark run".to_owned());
    }
    let file = names_file(dir);
    // Launcher windows take turns through a lock beside the file, from the read to the replace.
    let failed = |error: &dyn std::fmt::Display| format!("run-names.json: {error}");
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".run-names.lock"))
        .map_err(|error| failed(&error))?;
    lock.lock().map_err(|error| failed(&error))?;
    let mut names = read_names(&file)?;
    let name = clean_name(text);
    if names.get(run_id) == name.as_ref() {
        return Ok(name);
    }
    match &name {
        Some(name) => {
            names.insert(run_id.to_owned(), name.clone());
        }
        None => {
            names.remove(run_id);
        }
    }
    let mut temporary = tempfile::NamedTempFile::new_in(dir).map_err(|error| failed(&error))?;
    let json = serde_json::to_string_pretty(&names).map_err(|error| failed(&error))?;
    writeln!(temporary, "{json}").map_err(|error| failed(&error))?;
    temporary
        .persist(&file)
        .map_err(|error| failed(&error.error))?;
    Ok(name)
}

/// Saves the export exactly as the checkout wrote it, so a run that does not count is still exportable.
/// The bytes are checked as a shareable export of `run_id` first, and refused onto its own file.
pub(super) fn copy_export(source: &Path, destination: &Path) -> Result<(), String> {
    let run_id = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| run_id_shaped(stem))
        .ok_or_else(|| "not a benchmark run export".to_owned())?;
    crate::benchmark::export::copy_saved(source, run_id, destination)
}

/// Runs the checkout's benchmark on `profile`, its events (and the title's output) on `reporter`. Only a performance
/// run keeps frame generation (`allow_fg`): a recorded frame is the title's own work.
pub(super) fn run(config: Option<&Path>, profile: Option<&str>, mode: crate::benchmark::cli::Mode, allow_fg: bool, reporter: &crate::run::Reporter) -> Result<std::process::ExitCode, String> {
    let mut cli = crate::benchmark::cli::from_gui(config, profile)?;
    cli.mode = mode;
    cli.allow_fg = allow_fg && mode == crate::benchmark::cli::Mode::Performance;
    crate::benchmark::cli::run_with(cli, reporter).map_err(|error| error.to_string())
}

pub(super) fn when(modified: SystemTime) -> String {
    let seconds = modified.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs();
    crate::run::clock::journal(seconds as libc::time_t)
}

/// The newest finished run, and the best average at its output and upscaler, as (fps, low, when, setup) and
/// (fps, when).
pub(super) fn summary(rows: &[Row]) -> Option<((f64, Option<f64>, &str, String), (f64, &str))> {
    let latest = rows.iter().find(|row| !row.instrumented && row.fps.is_some())?;
    let same = |row: &&Row| !row.instrumented && row.output == latest.output && row.preset == latest.preset && row.generated == latest.generated;
    let best = rows.iter().filter(same).filter_map(|row| Some((row.fps?, row.when.as_str()))).max_by(|a, b| a.0.total_cmp(&b.0))?;
    let preset = latest.setup();
    let setup = [latest.output.as_str(), preset.as_str()].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join(" · ");
    Some(((latest.fps?, latest.low, latest.when.as_str(), setup), best))
}

#[derive(Default)]
pub(super) struct Row {
    pub id: String,
    pub name: String,
    pub when: String,
    pub preset: String,
    pub output: String,
    pub fps: Option<f64>,
    pub low: Option<f64>,
    /// Whether frame generation ran. Part of the setup: the real frames are slower, so such a run is never the best
    /// of the runs without it.
    pub generated: bool,
    /// The average with the generated frames counted, for a run that kept frame generation on.
    pub shown: Option<f64>,
    pub delta: Option<f64>,
    pub baseline: String,
    pub problem: String,
    pub instrumented: bool,
    pub replay: bool,
}

impl Row {
    /// The upscaler and whether frame generation ran, in the window's language.
    pub fn setup(&self) -> String {
        let generated = if self.generated { said(en("Frame gen"), &[]) } else { String::new() };
        [details::upscaler(&self.preset), generated].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join(" · ")
    }
}

#[derive(Deserialize)]
struct Header {
    evidence: Evidence,
    statistics: Option<serde_json::Value>,
    shown: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Evidence {
    run_id: String,
    route_hash: Option<String>,
    provenance: Display,
    launch_snapshot: Option<Snapshot>,
}

#[derive(Deserialize)]
struct Snapshot {
    menu: Option<crate::benchmark::provenance::MenuGraphics>,
    settings: std::collections::BTreeMap<String, Setting>,
}

#[derive(Deserialize)]
struct Setting {
    value: serde_json::Value,
}

impl Snapshot {
    fn graphics(self) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let menu = self.menu?;
        // The public snapshot records presence, never the settings XML or a local path.
        if ["dev.title_set", "dev.audio_capture"].iter().any(|key| self.settings.get(*key).is_some_and(|s| s.value == "set")) {
            return None;
        }
        let recorded = self.settings.into_iter().filter_map(|(key, setting)| Some((key, toml::Value::try_from(setting.value).ok()?)));
        let (now, differs) = crate::settings::retired::current(recorded);
        let mut settings = std::collections::BTreeMap::new();
        dotted("", now, &mut settings);
        if !settings.contains_key("display.frame_interval") || !settings.contains_key("title.console") { return None; }
        let plain = crate::settings::experiments::plain();
        let mut defaults = Vec::new();
        pengvin_core::config::Section::entries(&crate::settings::Settings::default(), "", &Default::default(), &mut defaults);
        let ran = |key: &str, value: &toml::Value| {
            value.as_str() != Some("auto") && !plain.iter().any(|(plain, was)| plain == key && was == value)
        };
        let default = |key: &str, value: &toml::Value| defaults.iter().any(|entry| entry.key == key && entry.value.as_ref() == Some(value));
        let mut graphics: std::collections::BTreeMap<_, _> = settings.into_iter()
            .filter(|(key, value)| {
                (key.starts_with("display.") || key.starts_with("graphics.")
                    || matches!(key.as_str(), "title.console" | "title.menu" | "run.warm_objects"))
                    && !default(key, value)
                    || (key.starts_with("experiments.") && ran(key, value))
            })
            .chain(differs.into_iter().map(|(key, value)| (key.to_owned(), value)))
            .filter_map(|(key, value)| Some((key, serde_json::to_value(value).ok()?)))
            .collect();
        graphics.insert("menu".into(), serde_json::to_value(menu).ok()?);
        Some(graphics)
    }
}

fn dotted(at: &str, table: toml::Table, out: &mut std::collections::BTreeMap<String, toml::Value>) {
    for (name, value) in table {
        let key = if at.is_empty() { name } else { format!("{at}.{name}") };
        match value {
            toml::Value::Table(inner) => dotted(&key, inner, out),
            value => {
                out.insert(key, value);
            }
        }
    }
}

#[derive(Deserialize, Hash, PartialEq, Eq)]
struct Display {
    gpu: Option<String>,
    title_build_id: Option<String>,
    cpu: Option<String>,
    output_extent_px: Option<[u32; 2]>,
    render_extent_px: Option<[u32; 2]>,
    upscaler: Option<String>,
    frame_generation: Option<bool>,
}

pub(super) fn history(dir: &Path) -> Vec<Row> {
    let names = names(dir);
    let mut previous = std::collections::HashMap::new();
    let mut rows = Vec::new();
    for export in exports(dir).into_iter().rev() {
        let path = export_path(dir, &export.run_id);
        let name = names.get(&export.run_id).cloned().unwrap_or_default();
        let mut row = Row { id: export.run_id, name, when: when(export.modified), ..Row::default() };
        let header = std::fs::read(&path).ok().and_then(|bytes| serde_json::from_slice::<Header>(&bytes).ok());
        if let Some(header) = header.filter(|h| h.evidence.run_id == row.id) {
            row.replay = crate::frame_work::folder(&row.id).is_dir();
            row.instrumented = row.replay || header.evidence.launch_snapshot.as_ref()
                .and_then(|snapshot| snapshot.settings.get("dev.frame_work"))
                .is_some_and(|setting| setting.value == "set");
            let p = header.evidence.provenance;
            if let Some([w, h]) = p.output_extent_px { row.output = format!("{w} × {h}"); }
            if let Some(upscaler) = &p.upscaler { row.preset = upscaler.clone(); }
            if p.frame_generation == Some(true) {
                row.generated = true;
                row.shown = header.shown.as_ref().and_then(details::shown_fps);
            }
            let measured = header.statistics.as_ref().map(details::measurements_from_summary)
                .or_else(|| details::read(&path).ok().map(|report| report.measurements));
            if let Some(measured) = measured {
                row.fps = measured.mean_fps.filter(|fps| *fps > 0.0);
                row.low = measured.low_1_percent_fps;
            }
            if !row.instrumented && p.cpu.is_some() && p.title_build_id.is_some() && p.gpu.is_some() && p.output_extent_px.is_some() && p.render_extent_px.is_some()
                && p.upscaler.is_some() && p.frame_generation.is_some()
                && let (Some(route), Some(fps)) = (header.evidence.route_hash, row.fps)
                && let Some(graphics) = header.evidence.launch_snapshot.and_then(Snapshot::graphics)
                && let Some((base, when)) = previous.insert((route, p, graphics), (fps, row.when.clone()))
            {
                row.delta = Some((fps / base - 1.0) * 100.0);
                row.baseline = format!("{when}: {base:.1} FPS");
            }
        } else {
            row.problem = en("Unreadable report").into();
        }
        rows.push(row);
    }
    rows.reverse();
    rows
}

#[cfg(test)]
mod tests {
    use super::{
        Names, delete_export, export_path, exports, name_run, names,
    };

    const CLI_RUN: &str = "0123456789abcdef0123456789abcdef";
    const GAME_RUN: &str = "0123456789abcdef0123456789abcdef-2";

    /// The smallest document `copy_export` accepts: the envelope plus every derived key an
    /// `export::write` document carries, with empty evidence.
    fn export_body(run_id: &str) -> Vec<u8> {
        format!(
            concat!(
                r#"{{"schema_version":5,"#,
                r#""evidence":{{"run_id":"{run_id}","provenance":{{}},"events":[]}},"#,
                r#""diagnosis":{{"segments":[]}},"#,
                r#""hud":{{"levels":[],"overhead_included":true}},"#,
                r#""timing":{{"hud":{{}}}},"#,
                r#""lows_definition":"worst_frame_time_mean_v1"}}"#
            ),
            run_id = run_id
        )
        .into_bytes()
    }

    #[test]
    fn delete_export_removes_only_the_chosen_run_and_its_saved_name() {
        let dir = tempfile::tempdir().unwrap();
        for id in [CLI_RUN, GAME_RUN] {
            std::fs::write(export_path(dir.path(), id), export_body(id)).unwrap();
            let frames = dir.path().join("frames").join(id);
            std::fs::create_dir_all(&frames).unwrap();
            std::fs::write(frames.join("frame.pvwork"), "work").unwrap();
        }
        std::fs::write(dir.path().join("notes.json"), "{}").unwrap();
        name_run(dir.path(), CLI_RUN, "keep me").unwrap();
        name_run(dir.path(), GAME_RUN, "drop me").unwrap();

        delete_export(dir.path(), GAME_RUN).unwrap();
        let left: Vec<String> = exports(dir.path())
            .into_iter()
            .map(|export| export.run_id)
            .collect();
        assert_eq!(left, [CLI_RUN]);
        assert!(dir.path().join("notes.json").exists());
        assert!(
            !dir.path().join("frames").join(GAME_RUN).exists(),
            "deleting a run removes its recorded frames folder"
        );
        assert!(
            dir.path()
                .join("frames")
                .join(CLI_RUN)
                .join("frame.pvwork")
                .exists(),
            "other runs' recorded frames folders stay intact"
        );
        assert_eq!(
            names(dir.path()),
            Names::from([(CLI_RUN.into(), "keep me".into())]),
            "deleting a run drops its saved name and keeps others"
        );

        assert!(
            delete_export(dir.path(), GAME_RUN).is_err(),
            "deleting a run already gone fails"
        );
        for bad in [
            "",
            "notes",
            "../notes",
            "run-names",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdef-0",
            "0123456789abcdef0123456789abcdef-02",
            "0123456789abcdef0123456789abcdef/sub",
        ] {
            assert!(delete_export(dir.path(), bad).is_err(), "case {bad:?}");
        }
        assert!(dir.path().join("notes.json").exists());
        assert!(export_path(dir.path(), CLI_RUN).exists());
        assert!(
            dir.path()
                .join("frames")
                .join(CLI_RUN)
                .join("frame.pvwork")
                .exists()
        );
    }
}

//! The disk space PengVIn's own leftovers take, and the commands that free it: the earlier builds
//! of its crates that cargo keeps from every update, and the logs of old runs.
//!
//! Nothing is removed until the player has seen the exact commands and confirmed them. A confirmed
//! cleanup looks again, holding the locks that keep updates, mod builds and runs out, and runs the
//! commands only when they, and every path they remove, are still what the player saw. The
//! commands run as they are shown, with no shell.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use pengvin_core::paths;

/// rm takes this many files a command, so a long list stays under the system's argument limit.
const FILES_PER_RM: usize = 200;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Source {
    Builds { root: PathBuf, folder: PathBuf },
    /// A run logs folder.
    Logs { folder: PathBuf },
}

/// A cleanup to show the player: the commands it runs, in order, and what they remove.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cleanup {
    source: Source,
    /// Each command's program, then its arguments.
    commands: Vec<Vec<OsString>>,
    /// Every path the commands remove, sorted.
    removed: Vec<PathBuf>,
    pub bytes: u64,
    pub files: usize,
}

pub enum Confirmed {
    Freed {
        bytes: u64,
        files: usize,
    },
    /// What the commands would remove is no longer what the player saw: this is the cleanup now,
    /// if anything is left to remove. Nothing was run.
    Changed(Option<Cleanup>),
}

impl Cleanup {
    pub fn is_builds(&self) -> bool {
        matches!(self.source, Source::Builds { .. })
    }

    /// The commands as a shell would read them, each path on a continued line of its own.
    pub fn shown(&self) -> String {
        let mut shown = String::new();
        for command in &self.commands {
            for (index, arg) in command.iter().enumerate() {
                let arg = arg.to_string_lossy();
                if index > 0 {
                    shown.push_str(if arg.starts_with('/') {
                        " \\\n    "
                    } else {
                        " "
                    });
                }
                shown.push_str(&quoted(&arg));
            }
            shown.push('\n');
        }
        shown.pop();
        shown
    }

    /// The folder every removed path is in.
    pub fn folder(&self) -> &Path {
        match &self.source {
            Source::Builds { folder, .. } | Source::Logs { folder } => folder,
        }
    }

    fn plan(&self) -> Result<Option<Self>> {
        match &self.source {
            Source::Builds { .. } => builds(),
            Source::Logs { folder } => logs(folder),
        }
    }

    fn run(&self) -> Result<()> {
        for command in &self.commands {
            let (program, args) = command.split_first().context("an empty command")?;
            let mut child = Command::new(program);
            child.args(args).stdin(Stdio::null());
            if let Source::Builds { root, .. } = &self.source {
                // In the checkout, rustup picks the toolchain the build was made with.
                child
                    .current_dir(root)
                    .env("PATH", crate::mod_builds::search_path());
            }
            let output = child
                .output()
                .with_context(|| program.to_string_lossy().into_owned())?;
            if !output.status.success() {
                let said = String::from_utf8_lossy(&output.stderr);
                let why = said
                    .lines()
                    .rev()
                    .find(|line| !line.trim().is_empty())
                    .unwrap_or("no output");
                bail!(
                    "{} stopped ({}): {}",
                    program.to_string_lossy(),
                    output.status,
                    why.trim()
                );
            }
        }
        Ok(())
    }
}

/// Runs `approved` once it is still what the player saw, holding the lock it needs: the
/// installer's for builds, so no update or mod build writes to the target folder meanwhile, and
/// the run lock for logs, so no run writes a log meanwhile.
pub fn confirm(approved: &Cleanup) -> Result<Confirmed> {
    let _locked: Box<dyn std::any::Any> = match &approved.source {
        Source::Builds { .. } => Box::new(crate::mod_builds::lock()?),
        Source::Logs { .. } => Box::new(
            crate::run::session::take_run_lock(&paths::state_home(), "pengvin gui", None)
                .map_err(|_| anyhow!("Close the title, then try again."))?,
        ),
    };
    let now = approved.plan()?;
    if now.as_ref() != Some(approved) {
        return Ok(Confirmed::Changed(now));
    }
    approved.run()?;
    Ok(Confirmed::Freed {
        bytes: approved.bytes,
        files: approved.files,
    })
}

pub fn builds() -> Result<Option<Cleanup>> {
    let home = paths::data_home();
    let root = crate::install::installed()
        .and_then(|installed| {
            let folder = installed.exe.parent()?;
            let versions = crate::install::versions().canonicalize().ok()?;
            (folder.parent() == Some(&versions)).then(|| crate::mod_builds::installed_root(folder))
        })
        .unwrap_or_else(|| home.join("build"));
    let manifest = root.join("Cargo.toml");
    if !manifest.is_file() {
        return Ok(None);
    }
    no_links_above(std::slice::from_ref(&manifest), root.parent().context("missing source directory")?)?;
    let mut commands = Vec::new();
    let mut removed = Vec::new();
    let mut folder = None;
    for target in [home.join("staging/target"), home.join("target")] {
        if !target.is_dir() {
            continue;
        }
        no_links_above(&[target.join("release")], &home)?;
        let command = clean(&manifest, &target);
        let paths = preview(&root, &target, &command)?;
        if !paths.is_empty() {
            no_links_above(&paths, &target)?;
            folder = Some(if commands.is_empty() { target } else { home.clone() });
            commands.push(command);
            removed.extend(paths);
        }
    }
    let Some(folder) = folder else { return Ok(None) };
    let (bytes, files) = measure(&removed);
    Ok(Some(Cleanup { source: Source::Builds { root, folder }, commands, removed, bytes, files }))
}

fn clean(manifest: &Path, target: &Path) -> Vec<OsString> {
    let mut command: Vec<OsString> = [
        "cargo",
        "clean",
        "--release",
        "--workspace",
        "--locked",
        "--offline",
        "--manifest-path",
    ]
    .map(OsString::from)
    .to_vec();
    command.push(manifest.into());
    command.push("--target-dir".into());
    command.push(target.into());
    command
}

fn preview(root: &Path, target: &Path, command: &[OsString]) -> Result<Vec<PathBuf>> {
    let output = Command::new(&command[0])
        .args(&command[1..2])
        .args(["--dry-run", "--verbose"])
        .args(&command[2..])
        .current_dir(root)
        .env("PATH", crate::mod_builds::search_path())
        .stdin(Stdio::null())
        .output()
        .context("cargo")?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        let why = said
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("no output");
        bail!("cargo could not list the earlier builds: {}", why.trim());
    }
    listed(&String::from_utf8_lossy(&output.stdout), target)
}

/// The paths a dry run of `cargo clean --release` lists, one a line. Every one must be inside
/// `<target>/release`: a path anywhere else refuses the whole cleanup.
fn listed(stdout: &str, target: &Path) -> Result<Vec<PathBuf>> {
    let release = target.join("release");
    let mut paths = Vec::new();
    for line in stdout.lines().filter(|line| !line.is_empty()) {
        let path = PathBuf::from(line);
        let inside = path.strip_prefix(&release).is_ok_and(|rest| {
            rest.components().next().is_some()
                && rest
                    .components()
                    .all(|part| matches!(part, Component::Normal(_)))
        });
        ensure!(
            inside,
            "cargo would remove {}, outside {}, so nothing is removed.",
            path.display(),
            release.display()
        );
        paths.push(path);
    }
    paths.sort();
    paths.dedup();
    Ok(paths)
}

/// Refuses when a folder between `target` and any of `paths` is a link: removing through it
/// would remove from wherever it points.
fn no_links_above(paths: &[PathBuf], target: &Path) -> Result<()> {
    let mut checked = std::collections::HashSet::new();
    for path in paths {
        for folder in path
            .ancestors()
            .skip(1)
            .take_while(|folder| *folder != target)
        {
            if !checked.insert(folder.to_path_buf()) {
                break;
            }
            let real = fs::symlink_metadata(folder).is_ok_and(|data| data.file_type().is_dir());
            ensure!(
                real,
                "{} is not a plain folder, so nothing is removed.",
                folder.display()
            );
        }
    }
    Ok(())
}

/// The size and number of the files among `paths`, without following links.
/// cargo lists some folders without what they hold, which goes with them: their files count too,
/// each once, however often it is listed.
fn measure(paths: &[PathBuf]) -> (u64, usize) {
    let mut counted = std::collections::HashSet::new();
    let mut waiting: Vec<PathBuf> = paths.to_vec();
    let (mut bytes, mut files) = (0, 0);
    while let Some(path) = waiting.pop() {
        let Ok(data) = fs::symlink_metadata(&path) else {
            continue;
        };
        if data.is_dir() {
            waiting.extend(
                fs::read_dir(&path)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|entry| entry.path()),
            );
        } else if data.is_file() && counted.insert(path) {
            bytes += data.len();
            files += 1;
        }
    }
    (bytes, files)
}

/// A run's name, `<date>-<time>-<process id>`, as `pengvin run` gives it: ordered by when it started.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Run {
    started: String,
    process: u64,
}

/// The files every run writes to the logs folder: its log, the kernel's lines from it, and its record.
const RUN_FILES: [&str; 3] = [".kernel.log", ".log", ".json"];

/// The run whose file `name` is, when it is one of the files every run writes.
fn run_of(name: &str) -> Option<Run> {
    let stem = RUN_FILES.iter().find_map(|kind| name.strip_suffix(kind))?;
    let (started, process) = stem.rsplit_once('-')?;
    let (date, time) = started.split_once('-')?;
    let digits = |text: &str, len: usize| {
        text.len() == len && text.bytes().all(|byte| byte.is_ascii_digit())
    };
    let process_ok = !process.is_empty()
        && process.len() <= 10
        && process.bytes().all(|byte| byte.is_ascii_digit());
    (digits(date, 8) && digits(time, 6) && process_ok).then(|| Run {
        started: started.to_owned(),
        process: process.parse().unwrap_or(0),
    })
}

/// The logs of every run but the newest, and the one `last.log` and `last.json` point to. Only
/// the files a run writes are removed, by their exact names; anything else in the folder, a
/// benchmark's files, captures, GPU dumps and screenshots included, stays.
pub fn logs(folder: &Path) -> Result<Option<Cleanup>> {
    if !folder.is_dir() {
        return Ok(None);
    }
    let mut runs: BTreeMap<Run, Vec<PathBuf>> = BTreeMap::new();
    for entry in fs::read_dir(folder).with_context(|| folder.display().to_string())? {
        let entry = entry.with_context(|| folder.display().to_string())?;
        let Some(run) = entry.file_name().to_str().and_then(run_of) else {
            continue;
        };
        // The entry's own type, so a link is never taken for the file it points to.
        if entry.file_type().is_ok_and(|kind| kind.is_file()) {
            runs.entry(run).or_default().push(entry.path());
        }
    }
    let mut kept: Vec<Run> = runs.keys().next_back().cloned().into_iter().collect();
    for link in ["last.log", "last.json"] {
        if let Some(run) = fs::read_link(folder.join(link)).ok().and_then(|to| {
            to.file_name()
                .and_then(|name| name.to_str())
                .and_then(run_of)
        }) {
            kept.push(run);
        }
    }
    let mut removed: Vec<PathBuf> = runs
        .into_iter()
        .filter(|(run, _)| !kept.contains(run))
        .flat_map(|(_, files)| files)
        .collect();
    if removed.is_empty() {
        return Ok(None);
    }
    removed.sort();
    let commands = removed
        .chunks(FILES_PER_RM)
        .map(|files| {
            let mut command = vec![OsString::from("rm"), OsString::from("--")];
            command.extend(files.iter().map(|file| file.as_os_str().to_owned()));
            command
        })
        .collect();
    let (bytes, files) = measure(&removed);
    Ok(Some(Cleanup {
        source: Source::Logs {
            folder: folder.to_path_buf(),
        },
        commands,
        removed,
        bytes,
        files,
    }))
}

/// `text` as a shell reads it back: as it is when it holds nothing a shell treats specially, else
/// in single quotes.
fn quoted(text: &str) -> String {
    let plain = !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-./=:+,@%".contains(&byte));
    if plain {
        text.to_owned()
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_cargo_lists_outside_the_release_folder_refuses_the_cleanup() {
        let target = Path::new("/data/PengVIn/target");
        let cases = [
            (
                "inside",
                "/data/PengVIn/target/release/build/pengvin/0a1b/out/x.rlib\n",
                true,
            ),
            (
                "the release folder itself",
                "/data/PengVIn/target/release\n",
                false,
            ),
            ("the target folder", "/data/PengVIn/target\n", false),
            ("a sibling", "/data/PengVIn/saves/slot1\n", false),
            (
                "climbing out",
                "/data/PengVIn/target/release/../../saves\n",
                false,
            ),
            ("relative", "release/build/x\n", false),
            (
                "one bad line among good",
                "/data/PengVIn/target/release/build/a\n/home/me\n",
                false,
            ),
        ];
        for (name, stdout, accepted) in cases {
            assert_eq!(listed(stdout, target).is_ok(), accepted, "case {name}");
        }
    }
}

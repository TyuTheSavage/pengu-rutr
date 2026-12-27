use std::fs::File;
use std::io::{self, Seek};
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use pengvin_core::paths;
use rustix::fs::{self as at, AtFlags, Dir, FileType, Mode, OFlags};
use rustix::io::Errno;

use crate::revision;
use crate::run::Reporter;
use crate::run::failure::{At, Failure};
use crate::setup::tool;

pub mod steam;

const EXE: &str = "pengvin";
const ENTRY: &str = "applications/pengvin.desktop";
const TITLE_ENTRY: &str = "applications/pengvin-title.desktop";
const ICONS: [(&str, &[u8]); 4] = [
    ("icons/hicolor/256x256/apps/pengvin.png", pengvin_gui::ICON),
    ("icons/hicolor/512x512/apps/pengvin.png", pengvin_gui::ICON_LARGE),
    ("icons/hicolor/256x256/apps/pengvin-title.png", pengvin_gui::TITLE_ICON),
    ("icons/hicolor/512x512/apps/pengvin-title.png", pengvin_gui::TITLE_ICON_LARGE),
];

pub(crate) fn versions() -> PathBuf {
    paths::data_home().join("versions")
}

pub fn current() -> PathBuf {
    paths::data_home().join("current")
}

#[derive(clap::Args)]
pub struct Args {
    /// The checkout this program was built from, as install.sh's. Cheat Menu, Villain Wear and the
    /// other mods PengVIn builds are built from it into the mods folders that switch them on, unless an earlier
    /// build of the same source is kept; one switched off waits until a player switches it on.
    #[arg(long, value_name = "FOLDER")]
    pub source: Option<PathBuf>,
    #[arg(long, hide = true, requires = "source")]
    staged: bool,
    /// What install.sh passed before mods were built on demand: Kerosene's folder (mods/kerosene)
    /// of the checkout, from which it had built every mod beside this program.
    #[arg(long, value_name = "FOLDER", hide = true)]
    pub kerosene: Option<PathBuf>,
}

impl Args {
    /// The checkout, and the folder an older install.sh built the mods into.
    fn checkout(&self) -> Option<(PathBuf, Option<PathBuf>)> {
        if let Some(source) = &self.source {
            return Some((source.clone(), None));
        }
        let source = self.kerosene.as_deref()?.parent()?.parent()?.to_path_buf();
        let exe = std::env::current_exe().ok()?;
        Some((source, exe.parent().map(Path::to_path_buf)))
    }
}

/// The mods folders an update keeps the mods it builds up to date in: the default one, and the one
/// the default profile's `title.mods` names.
fn mods_folders() -> Vec<PathBuf> {
    let mut folders = vec![paths::mods()];
    let named = crate::settings::resolve(None, None, &[])
        .ok()
        .and_then(|resolved| resolved.settings.title.mods.as_deref().map(Path::to_path_buf));
    folders.extend(named.filter(|named| !folders.contains(named)));
    folders
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    pub commit: String,
    pub exe: PathBuf,
    /// The channel whose update installed this build; Stable when no update recorded one, as for a local build.
    pub channel: Channel,
}

pub fn installed() -> Option<Installed> {
    let folder = std::fs::canonicalize(current()).ok()?;
    let exe = folder.join(EXE);
    let name = folder.file_name()?.to_str()?;
    let commit = name.split_once('-').map_or(name, |(commit, _)| commit).to_owned();
    let channel = channel_of(&folder, &commit);
    exe.is_file().then_some(Installed { commit, exe, channel })
}

/// What install.sh recorded in the build's folder: the branch and the full commit it installed. A record for
/// another commit belongs to an earlier install and does not count.
fn recorded_channel(record: &str, commit: &str) -> Channel {
    match record.trim().split_once(' ') {
        Some(("unstable", full)) if full.len() == 40 && short(full) == commit => Channel::Unstable,
        _ => Channel::Stable,
    }
}

fn channel_of(folder: &Path, commit: &str) -> Channel {
    std::fs::read_to_string(folder.join("channel")).map_or(Channel::Stable, |record| recorded_channel(&record, commit))
}

/// Whether this process is a stable release, rather than a nightly or a build of one's own.
pub fn stable_release() -> bool {
    runs_installed()
        && installed().is_some_and(|installed| {
            let record = installed.exe.parent().and_then(|folder| std::fs::read_to_string(folder.join("channel")).ok());
            let record = record.unwrap_or_default();
            matches!(record.trim().split_once(' '), Some(("main", full)) if short(full) == installed.commit)
        })
}

pub fn runs_installed() -> bool {
    let running = std::env::current_exe().and_then(std::fs::canonicalize).ok();
    running.is_some() && running == installed().map(|installed| installed.exe)
}

pub(crate) fn short(commit: &str) -> &str {
    commit.get(..12).unwrap_or(commit)
}

fn in_use() -> impl Iterator<Item = PathBuf> {
    std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|process| std::fs::read_link(process.path().join("exe")).ok())
        .filter_map(|exe| exe.parent().map(Path::to_path_buf))
}

struct Folder(OwnedFd);

impl Folder {
    fn open(parent: impl AsFd, path: impl rustix::path::Arg) -> io::Result<Self> {
        let flags = OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        Ok(Self(at::openat(parent, path, flags, Mode::empty())?))
    }

    fn ensure(parent: impl AsFd, path: &Path) -> io::Result<Self> {
        match at::mkdirat(&parent, path, Mode::from_raw_mode(0o777)) {
            Ok(()) | Err(Errno::EXIST) => Self::open(parent, path),
            Err(err) => Err(err.into()),
        }
    }

    fn contains(&self, name: &str, kind: FileType) -> io::Result<bool> {
        match at::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) if FileType::from_raw_mode(stat.st_mode) == kind => Ok(true),
            Ok(_) => Err(Errno::INVAL.into()),
            Err(Errno::NOENT) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }

    fn copy_exe(&self, mut input: File, partial: &str, name: &str) -> io::Result<()> {
        input.rewind()?;
        let mode = input.metadata()?.permissions().mode() & 0o777;
        let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC | OFlags::NOFOLLOW;
        let mut output = File::from(at::openat(&self.0, partial, flags, Mode::from_raw_mode(mode))?);
        io::copy(&mut input, &mut output)
            .and_then(|_| output.set_permissions(std::fs::Permissions::from_mode(mode)))
            .and_then(|_| {
                drop(output);
                at::renameat(&self.0, partial, &self.0, name).map_err(Into::into)
            })
            .inspect_err(|_| {
                let _ = at::unlinkat(&self.0, partial, AtFlags::empty());
            })
    }

    fn prune(&self, active: &Self, keep: impl IntoIterator<Item = PathBuf>) {
        let Ok(active) = at::fstat(&active.0) else { return };
        let mut kept = vec![active];
        kept.extend(keep.into_iter().filter_map(|path| at::stat(path).ok()));
        self.clear(Some(&kept));
    }

    fn clear(&self, versions: Option<&[at::Stat]>) {
        let Ok(entries) = Dir::read_from(&self.0) else { return };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if matches!(name.to_bytes(), b"." | b"..") {
                continue;
            }
            let Ok(stat) = at::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW) else { continue };
            let keep = |target: at::Stat| versions.is_some_and(|files| {
                files.iter().any(|s| (s.st_dev, s.st_ino) == (target.st_dev, target.st_ino))
            });
            let flags = match FileType::from_raw_mode(stat.st_mode) {
                FileType::Directory => {
                    let Ok(child) = Self::open(&self.0, name) else { continue };
                    if versions.is_some() && at::fstat(&child.0).map_or(true, keep) {
                        continue;
                    }
                    child.clear(None);
                    AtFlags::REMOVEDIR
                }
                FileType::Symlink if versions.is_some() => {
                    if at::statat(&self.0, name, AtFlags::empty()).is_ok_and(keep) {
                        continue;
                    }
                    AtFlags::empty()
                }
                _ if versions.is_some() => continue,
                _ => AtFlags::empty(),
            };
            let _ = at::unlinkat(&self.0, name, flags);
        }
    }
}

fn unique_temp_suffix() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}.{seq}", std::process::id())
}

pub fn install(args: &Args) -> Result<Installed, Failure> {
    let exe = std::env::current_exe().at("this program's own file")?;
    let mut input = File::open(&exe).at(exe.display())?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&mut input).at(exe.display())?;
    let name = format!("{}-{}", short(revision::COMMIT), &hasher.finalize().to_hex()[..8]);
    let versions_dir = versions();
    std::fs::create_dir_all(paths::data_home()).at(versions_dir.display())?;
    let builds = Folder::ensure(at::CWD, &versions_dir).at(versions_dir.display())?;
    let folder = versions_dir.join(&name);
    let to = folder.join(EXE);
    let build = Folder::ensure(&builds.0, Path::new(&name)).at(folder.display())?;
    if !build.contains(EXE, FileType::RegularFile).at(to.display())? {
        build.copy_exe(input, &format!(".partial.{}", unique_temp_suffix()), EXE).at(to.display())?;
    }
    let mut checkout = args.checkout();
    if let Some((source, _)) = &mut checkout && args.staged {
        let staging = paths::data_home().join("staging/source");
        let stored = folder.join("source");
        if source.canonicalize().at(source.display())? != staging.canonicalize().at(staging.display())? {
            return Err(Failure::Source("The update folder changed.".into()));
        }
        let exists = build.contains("source", FileType::Directory).at(stored.display())?;
        crate::mod_builds::Source::verified(if exists { stored.clone() } else { staging.clone() })
            .map_err(|why| Failure::Source(why.to_string()))?;
        if !exists {
            at::renameat(at::CWD, &staging, &build.0, "source")
                .map_err(io::Error::from)
                .at(stored.display())?;
        }
        *source = stored;
    }
    let previous = std::fs::canonicalize(current()).ok();
    shortcut(&current().join(EXE))?;
    activate(&folder)?;
    // The Mods page lists the default mods folder once the install made it, with the mods it offers to build.
    let _ = std::fs::create_dir_all(paths::mods());
    // The mods are extra: whatever happens to them, the install stands.
    if let Some((source, adopt)) = checkout {
        crate::mod_builds::install(&crate::mod_builds::Source::installer(source), &mods_folders(), adopt.as_deref());
    }
    builds.prune(&build, in_use().chain(previous));
    let commit = short(revision::COMMIT).to_owned();
    Ok(Installed {
        channel: channel_of(&folder, &commit),
        commit,
        exe: to,
    })
}

fn activate(folder: &Path) -> Result<(), Failure> {
    let link = current();
    let next = link.with_file_name(format!(".current.{}", unique_temp_suffix()));
    let version = folder.file_name().ok_or_else(|| Failure::Source("Missing build ID".into()))?;
    std::os::unix::fs::symlink(Path::new("versions").join(version), &next).at(next.display())?;
    std::fs::rename(&next, &link).inspect_err(|_| {
        let _ = std::fs::remove_file(&next);
    }).at(link.display())
}

pub fn roll_back(failed: &Path) -> bool {
    let Ok(_lock) = crate::mod_builds::lock() else { return false };
    let Ok(previous) = std::env::current_exe().and_then(std::fs::canonicalize) else { return false };
    let Some(folder) = previous.parent() else { return false };
    if previous == failed || !previous.is_file() || !versions().canonicalize().is_ok_and(|v| Some(v.as_path()) == folder.parent())
        || !installed().is_some_and(|active| active.exe == failed) || activate(folder).is_err()
    {
        return false;
    }
    if let Ok(source) = crate::mod_builds::Source::of_running() {
        crate::mod_builds::install(&source, &mods_folders(), None);
    }
    true
}

fn desktop_home() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|base| base.is_absolute())
        .unwrap_or_else(|| paths::home().join(".local/share"))
}

fn quoted(path: &Path) -> Result<String, Failure> {
    let refused = |why: &str| Failure::Config(format!("{}: {why}, which an application shortcut cannot name", path.display()));
    let text = path.to_str().ok_or_else(|| refused("not UTF-8"))?;
    if text.chars().any(char::is_control) {
        return Err(refused("control characters"));
    }
    let escaped = text
        .replace('%', "%%")
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`");
    Ok(format!("\"{escaped}\""))
}

/// The distrobox this process runs in. The menu entries start PengVIn in it again, so that updates
/// and setup keep the box's compilers and libraries, which the host may not have.
struct Distrobox {
    enter: String,
    name: String,
}

impl Distrobox {
    fn current() -> Option<Self> {
        let name = std::env::var("CONTAINER_ID").ok().filter(|name| !name.is_empty())?;
        if !tool::in_container() {
            return None;
        }
        // A rootful box is entered through sudo, which a menu entry cannot answer.
        let containerenv = std::fs::read_to_string("/run/.containerenv").unwrap_or_default();
        if containerenv.lines().any(|line| line == "rootless=0") {
            return None;
        }
        let enter = std::env::var("DISTROBOX_PATH")
            .ok()
            .filter(|path| path.starts_with('/'))
            .unwrap_or_else(|| "distrobox".to_owned());
        Some(Self { enter, name })
    }
}

pub fn from_host(command: &str) -> String {
    match Distrobox::current() {
        Some(distrobox) if container_name(&distrobox.name) => {
            format!("distrobox enter -n {} -- {command}", distrobox.name)
        }
        _ => command.to_owned(),
    }
}

fn container_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|first| first.is_ascii_alphanumeric())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
}

/// The start of an entry's `Exec` line: the executable, entered through the distrobox when there is one.
fn launch(exe: &Path, distrobox: Option<&Distrobox>) -> Result<String, Failure> {
    let exe = quoted(exe)?;
    Ok(match distrobox {
        Some(distrobox) => format!(
            "{} enter -n {} -- {exe}",
            quoted(Path::new(&distrobox.enter))?,
            quoted(Path::new(&distrobox.name))?
        ),
        None => exe,
    })
}

fn shortcut(exe: &Path) -> Result<(), Failure> {
    let home = desktop_home();
    for (path, bytes) in ICONS {
        let icon = home.join(path);
        if let Some(folder) = icon.parent() {
            std::fs::create_dir_all(folder).at(folder.display())?;
        }
        std::fs::write(&icon, bytes).at(icon.display())?;
    }
    let (entry, title_entry) = (home.join(ENTRY), home.join(TITLE_ENTRY));
    if let Some(folder) = entry.parent() {
        std::fs::create_dir_all(folder).at(folder.display())?;
    }
    let exe = launch(exe, Distrobox::current().as_ref())?;
    // Let desktops resolve the running title without adding a second menu item.
    let title = format!(
        "[Desktop Entry]\nType=Application\nName=PengVIn Title\nExec={exe} run\nIcon=pengvin-title\nNoDisplay=true\nStartupWMClass=pengvin-title\nTerminal=false\n"
    );
    std::fs::write(&title_entry, title).at(title_entry.display())?;
    let text = format!(
        "[Desktop Entry]\nType=Application\nName=PengVIn Launcher\nComment=Set up and run the title\nExec={exe} gui\nIcon=pengvin\nCategories=Game;\nStartupWMClass=pengvin\nTerminal=false\n"
    );
    std::fs::write(&entry, text).at(entry.display())
}

/// Whether the application menu entry is there (Remove shortcut takes it out; Add shortcut puts it back).
pub fn has_shortcut() -> bool {
    desktop_home().join(ENTRY).is_file()
}

/// Puts the application menu entry back, for the installed build (`current`), as installing does.
pub fn add_shortcut() -> Result<(), Failure> {
    shortcut(&current().join(EXE))
}

pub fn remove_shortcut() -> Result<(), Failure> {
    let home = desktop_home();
    for path in [ENTRY, TITLE_ENTRY].into_iter().chain(ICONS.map(|(path, _)| path)) {
        let file = home.join(path);
        match std::fs::remove_file(&file) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error).at(file.display()),
            _ => {}
        }
    }
    Ok(())
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    #[default]
    Stable,
    Unstable,
}

/// Where updates come from: Radicle, or another git host. Only Radicle's are signed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Host {
    #[default]
    Radicle,
    GitHub,
    GitLab,
    Custom,
}

/// How a git host is fetched from.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fetch {
    #[default]
    Git,
    Gh,
    Custom,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct UpdateSource {
    pub host: Host,
    /// The repository's address.
    pub address: String,
    pub fetch: Fetch,
    /// For a custom fetch: bash, given the mirror folder and the address, fills the mirror's main and unstable.
    pub command: String,
}

impl UpdateSource {
    fn args(&self) -> Result<Vec<String>, Failure> {
        let address = self.address.trim();
        let address = match self.host {
            Host::Radicle => return Ok(Vec::new()),
            _ if address.is_empty() => return Err(Failure::Requirement("Add the update address first".into())),
            _ => address,
        };
        let fetch = match self.fetch {
            Fetch::Git => "git",
            Fetch::Gh => "gh",
            Fetch::Custom if self.command.trim().is_empty() => {
                return Err(Failure::Requirement("Add the fetch command first".into()));
            }
            Fetch::Custom => self.command.trim(),
        };
        Ok(vec![format!("--host={address}"), format!("--fetch={fetch}")])
    }
}

fn installer(mode: &str, channel: Channel, source: &UpdateSource) -> Result<Command, Failure> {
    let mut command = Command::new("bash");
    command.args(["-c", include_str!("../../../install.sh"), "install.sh", mode]);
    if channel == Channel::Unstable {
        command.arg("--unstable");
    }
    command.args(source.args()?);
    Ok(command)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Build {
    pub commit: String,
    pub date: String,
    pub subject: String,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offer {
    pub commit: String,
    pub notes: String,
    /// Whether the currently installed commit appears in the channel's release history.
    pub installed_in_history: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Releases {
    pub offer: Option<Offer>,
    pub installed_notes: String,
    pub previous: Vec<Build>,
}

fn is_commit(id: &str) -> bool {
    id.len() == 40 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Notes shown below the subject when rolling back to an earlier build: the body after a blank
/// line, or the whole message when a plain multi-line list has no separate title.
fn previous_notes(message: &str) -> &str {
    if let Some((_, body)) = message.split_once("\n\n") {
        body.trim()
    } else if let Some((_, body)) = message.split_once("\r\n\r\n") {
        body.trim()
    } else if message.contains('\n') {
        message
    } else {
        ""
    }
}

/// `install.sh --check --history` prints the newest release ID on its own line, then one NUL-ended
/// record per build: commit, date, subject and whole message, split by tabs.
fn parse_history(text: &str, current: &str) -> Result<Releases, Failure> {
    let (newest, history) = text.split_once('\n').unwrap_or((text, ""));
    let newest = newest.trim_end_matches('\r');
    if !is_commit(newest) {
        return Err(Failure::Fetch("Invalid signed release ID".into()));
    }
    let mut offer = (current != short(newest)).then(|| Offer {
        commit: short(newest).to_owned(),
        notes: String::new(),
        installed_in_history: false,
    });
    let mut installed_in_history = false;
    let mut installed_notes = String::new();
    let mut previous = Vec::new();
    for record in history.split('\0') {
        let mut fields = record.trim_start_matches('\n').splitn(4, '\t');
        let (Some(commit), Some(date), Some(subject)) = (fields.next(), fields.next(), fields.next()) else {
            continue;
        };
        if !is_commit(commit) {
            continue;
        }
        let message = fields.next().unwrap_or_default().trim();
        if short(commit) == current {
            installed_in_history = true;
            installed_notes = message.to_owned();
        } else if commit == newest {
            if let Some(offer) = &mut offer {
                offer.notes = message.to_owned();
            }
        } else {
            previous.push(Build {
                commit: commit.to_owned(),
                date: date.to_owned(),
                subject: subject.to_owned(),
                notes: previous_notes(message).to_owned(),
            });
        }
    }
    if let Some(offer) = &mut offer {
        offer.installed_in_history = installed_in_history;
    }
    Ok(Releases { offer, installed_notes, previous })
}

pub fn available(channel: Channel, source: &UpdateSource, refresh: bool) -> Result<Releases, Failure> {
    let current = installed().ok_or_else(|| Failure::Source("No installed build found".into()))?;
    let mut command = installer("--check", channel, source)?;
    if refresh {
        command.arg("--refresh");
    }
    let output = command.arg("--history").output().at("update check")?;
    if !output.status.success() {
        let why = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(if output.status.code() == Some(12) {
            Failure::Requirement(why)
        } else {
            Failure::Fetch(why)
        });
    }
    parse_history(&String::from_utf8_lossy(&output.stdout), &current.commit)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Updated {
    Already(String),
    To(String),
}

pub fn update(
    reporter: &Reporter,
    channel: Channel,
    source: &UpdateSource,
    restore: Option<&str>,
    clean_builds: bool,
) -> Result<Updated, Failure> {
    let previous = installed();
    reporter.note(if source.host == Host::Radicle { "update: syncing with Radicle" } else { "update: fetching from the chosen update host" });
    let mut command = installer("--update", channel, source)?;
    if let Some(commit) = restore {
        command.arg(format!("--restore={commit}"));
    }
    if clean_builds {
        command.arg("--clean-builds");
    }
    if reporter.listens() {
        command
            .arg("--progress")
            .env("CARGO_TERM_PROGRESS_WHEN", "always")
            .env("CARGO_TERM_PROGRESS_WIDTH", "120")
            .env("CARGO_TERM_COLOR", "never");
    }
    let status = tool::status(command, reporter).at("update")?;
    if !status.success() {
        return Err(match status.code() {
            Some(12) => Failure::Requirement("Missing update requirements".into()),
            Some(14) => Failure::Locked("Another update is running".into()),
            Some(20) => Failure::Fetch("Could not fetch a verified release".into()),
            Some(30) => Failure::Source("Could not update the source checkout".into()),
            Some(40) => Failure::Build("Could not install the release".into()),
            _ => Failure::Tool(format!("update: {status}")),
        });
    }
    let current = installed().ok_or_else(|| Failure::Build("No installed build found".into()))?;
    if restore.is_some_and(|commit| short(commit) != current.commit) {
        return Err(Failure::Build(
            "The installed build does not match the selected commit".into(),
        ));
    }
    // A switch of channel onto the build already installed is no new build.
    if previous.is_some_and(|previous| previous.commit == current.commit && previous.exe == current.exe) {
        return Ok(Updated::Already(current.commit));
    }
    fit_config(reporter, &current.exe);
    Ok(Updated::To(current.commit))
}

fn fit_config(reporter: &Reporter, exe: &Path) {
    let config = paths::config_file();
    match crate::settings::aside::fit(&config, |text| refusal(exe, text)) {
        Ok(keys) if keys.is_empty() => {}
        Ok(keys) => reporter.note(&format!(
            "update: kept in {} for a build that has them: {}",
            crate::settings::aside::file(&config).display(),
            keys.join(", ")
        )),
        Err(failure) => reporter.note(&format!("update: config.toml stays as it was: {failure}")),
    }
}

fn refusal(exe: &Path, text: &str) -> Result<Option<usize>, String> {
    let folder = tempfile::tempdir().map_err(|error| error.to_string())?;
    let file = folder.path().join("config.toml");
    std::fs::write(&file, text).map_err(|error| error.to_string())?;
    let profiles = toml::from_str::<toml::Table>(text)
        .ok()
        .and_then(|table| table.get("profile")?.as_table().map(|profiles| profiles.keys().cloned().collect::<Vec<_>>()))
        .unwrap_or_default();
    let mut profile = "pengvin-probe".to_owned();
    while profiles.contains(&profile) {
        profile.push('_');
    }
    let output = Command::new("timeout")
        .args(["-k", "2", "20"])
        .arg(exe)
        .args(["census", "--config"])
        .arg(&file)
        .args(["--profile", &profile])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .output()
        .map_err(|error| format!("timeout: {error}"))?;
    let said = String::from_utf8_lossy(&output.stderr);
    if said.contains(&format!("no profile {profile}:")) {
        return Ok(None);
    }
    let place = said.split_once("TOML parse error at line ").and_then(|(_, rest)| {
        let (line, rest) = rest.split_once(", column ")?;
        let column: String = rest.chars().take_while(char::is_ascii_digit).collect();
        Some((line.parse().ok()?, column.parse().ok()?))
    });
    place
        .and_then(|(line, column)| offset(text, line, column))
        .map(Some)
        .ok_or_else(|| format!("{} {}", exe.display(), said.lines().last().unwrap_or("said nothing").trim()))
}

fn offset(text: &str, line: usize, column: usize) -> Option<usize> {
    let start = match line.checked_sub(2) {
        None => 0,
        Some(before) => text.match_indices('\n').nth(before)?.0 + 1,
    };
    let mut chars = text.get(start..)?.char_indices().map(|(at, _)| start + at);
    chars.nth(column.checked_sub(1)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_unlinks_symlinks_without_deleting_targets_and_keeps_active_versions() {
        let root = tempfile::tempdir().expect("tempdir");
        let versions_dir = root.path().join("versions");
        let outside_dir = root.path().join("outside");
        std::fs::create_dir_all(&versions_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        let precious = outside_dir.join("precious.txt");
        std::fs::write(&precious, b"do not delete").unwrap();

        let keep_dir = versions_dir.join("keep-build");
        let running_dir = versions_dir.join("running-build");
        let old_dir = versions_dir.join("old-build");
        std::fs::create_dir_all(&keep_dir).unwrap();
        std::fs::create_dir_all(&running_dir).unwrap();
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::write(old_dir.join("pengvin"), b"old").unwrap();

        let link_outside = versions_dir.join("link-outside");
        let link_keep = versions_dir.join("link-keep");
        let broken_link = versions_dir.join("broken-link");
        let stray_file = versions_dir.join("notes.txt");
        let nested_link = old_dir.join("nested-link");
        std::os::unix::fs::symlink(&outside_dir, &link_outside).unwrap();
        std::os::unix::fs::symlink(&keep_dir, &link_keep).unwrap();
        std::os::unix::fs::symlink(root.path().join("missing"), &broken_link).unwrap();
        std::os::unix::fs::symlink(&outside_dir, &nested_link).unwrap();
        std::fs::write(&stray_file, b"keep unrelated regular file").unwrap();

        let active = Folder::open(at::CWD, &keep_dir).unwrap();
        Folder::open(at::CWD, &versions_dir).unwrap().prune(&active, [running_dir.clone()]);

        assert!(precious.is_file(), "symlink target contents must never be deleted");
        assert_eq!(std::fs::read(&precious).unwrap(), b"do not delete");
        assert!(link_outside.symlink_metadata().is_err(), "stale symlink itself should be unlinked");
        assert!(broken_link.symlink_metadata().is_err(), "dangling symlink should be unlinked");
        assert!(!old_dir.exists(), "stale version directory should be removed");
        assert!(stray_file.is_file(), "unrelated regular files in versions/ must be skipped");
        assert_eq!(std::fs::read(&stray_file).unwrap(), b"keep unrelated regular file");
        assert!(keep_dir.is_dir(), "kept version directory must remain");
        assert!(running_dir.is_dir(), "running version directory must remain");
        assert!(link_keep.symlink_metadata().is_ok(), "symlink pointing to kept version must remain");
    }
}

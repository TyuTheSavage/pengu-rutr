use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use pengvin_core::paths;
use pengvin_linux::priority::{FOLDERS, socket};

use crate::run::nouveau::refused;
use crate::setup::tool;

static PROGRAM: &[u8] = include_bytes!("../../pengvin-priority/signed/pengvin-priority");
const INSTALLED: &str = "usr/local/libexec/pengvin-priority";
const SIGNATURE: usize = 64;
const LAUNCHERS: &str = "etc/pengvin-priority";
const PKEXEC: &str = "/usr/bin/pkexec";
const FIRST: &str = r#"set -eu
umask 022
mkdir -p /usr/local/libexec
folder=$(mktemp -d /usr/local/libexec/.pengvin-priority.XXXXXX)
trap 'rm -rf "$folder"' EXIT
head -c 16777216 -- "$1" >"$folder/program"
if ! printf '%s  %s\n' "$2" "$folder/program" | sha256sum --check --status; then
  echo 'Another program changed the file.' >&2
  exit 1
fi
chmod 700 "$folder/program"
shift 2
"$folder/program" "$@""#;
const DISMISSED: i32 = 126;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Missing,
    Off,
    On,
    Old,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Status {
    pub state: State,
    pub other: Option<String>,
}

pub fn docks() -> bool {
    std::fs::read_to_string("/sys/class/dmi/id/board_name").is_ok_and(|board| board.trim() == "RC73XA")
}

fn bundled() -> u32 {
    let release = PROGRAM.len().checked_sub(SIGNATURE).and_then(|end| PROGRAM[..end].last_chunk());
    release.map_or(0, |release| u32::from_le_bytes(*release))
}

fn launcher() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let versions = crate::install::versions().canonicalize().ok();
    Some(versions.filter(|versions| exe.parent().and_then(Path::parent) == Some(versions)).unwrap_or(exe))
}

fn known(host: &Path) -> bool {
    let list = host.join(LAUNCHERS).join(unsafe { libc::getuid() }.to_string());
    let known = std::fs::read_to_string(list).unwrap_or_default();
    launcher().is_some_and(|launcher| known.lines().any(|known| Path::new(known) == launcher))
}

fn installed(host: &Path) -> Option<u32> {
    let output = Command::new(host.join(INSTALLED)).arg("version").stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    let said = String::from_utf8(output.stdout).ok()?;
    said.strip_prefix("release ")?.split_whitespace().next()?.parse().ok()
}

fn listens() -> bool {
    FOLDERS.iter().any(|folder| socket(folder).exists())
}

fn other() -> Option<String> {
    let named = std::fs::read_to_string("/sys/kernel/sched_ext/root/ops").ok()?;
    let short = named.trim().split('_').next().filter(|name| !name.is_empty() && *name != "pengvin")?;
    Some(format!("scx_{short}"))
}

pub fn status() -> Status {
    let host = tool::host();
    let ready = Path::new("/sys/kernel/sched_ext").is_dir()
        && Path::new("/sys/kernel/btf/vmlinux").is_file()
        && host.join("run/systemd/system").is_dir()
        && !host.join("etc/NIXOS").exists()
        && host.join(PKEXEC.trim_start_matches('/')).is_file();
    if !ready {
        return Status::default();
    }
    let state = match listens() {
        false => State::Off,
        true if installed(&host).is_none() => State::Old,
        true if !known(&host) => State::Off,
        true => State::On,
    };
    Status { state, other: other() }
}

pub enum Asked {
    Done,
    Dismissed,
    Failed(String),
}

pub fn update() {
    let host = tool::host();
    if !listens() || !known(&host) || installed(&host).is_none_or(|installed| installed >= bundled()) {
        return;
    }
    match pengvin_linux::priority::update(PROGRAM) {
        Ok(()) => tracing::info!(release = bundled(), "CPU priority: updated"),
        Err(why) => tracing::warn!(why, "CPU priority: not updated"),
    }
}

fn as_root(on: bool, launcher: &Path) -> std::io::Result<Output> {
    let host = tool::host();
    let mut command = tool::on_host(PKEXEC);
    let trusted = if on { installed(&host).is_some() } else { host.join(INSTALLED).is_file() };
    let mut copy = None;
    if trusted {
        command.arg(Path::new("/").join(INSTALLED));
    } else {
        let mut file = tempfile::Builder::new().prefix(".priority.").tempfile_in(paths::data_home())?;
        file.write_all(PROGRAM)?;
        command.args(["/bin/sh", "-c", FIRST, "pengvin-priority"]).arg(file.path()).arg(tool::sha256(PROGRAM));
        copy = Some(file);
    }
    let user = unsafe { libc::getuid() }.to_string();
    let output = command.arg(if on { "install" } else { "remove" }).arg(user).arg(launcher).stdin(Stdio::null()).output();
    drop(copy);
    output
}

pub fn ask(on: bool) -> Asked {
    let output = launcher().ok_or_else(|| ErrorKind::NotFound.into()).and_then(|launcher| as_root(on, &launcher));
    let output = match output {
        Ok(output) => output,
        Err(error) => return Asked::Failed(error.to_string()),
    };
    if output.status.success() {
        return Asked::Done;
    }
    let said = String::from_utf8_lossy(&output.stderr);
    tracing::warn!(status = %output.status, said = %said.trim(), "CPU priority");
    match output.status.code() {
        Some(DISMISSED) => Asked::Dismissed,
        _ => Asked::Failed(refused(&said).or(said.lines().next()).unwrap_or("It stopped without saying why.").to_owned()),
    }
}

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use pengvin_linux::priority::{FOLDERS, socket};

use crate::setup::tool;

pub const PROGRAM: &str = "pengvin-priority";
const INSTALLED: &str = "usr/local/libexec/pengvin-priority";
const DISMISSED: i32 = 126;
const REFUSED: i32 = 127;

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

fn bundled() -> Option<PathBuf> {
    std::env::current_exe().ok()?.canonicalize().ok().map(|exe| exe.with_file_name(PROGRAM)).filter(|program| program.is_file())
}

pub fn host() -> PathBuf {
    if tool::in_container() && Path::new("/run/host/usr").is_dir() { "/run/host".into() } else { "/".into() }
}

fn found(program: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|path| std::env::split_paths(&path).any(|folder| folder.join(program).is_file()))
}

fn version(program: &Path) -> Option<String> {
    let output = Command::new(program).arg("version").stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn other() -> Option<String> {
    let named = std::fs::read_to_string("/sys/kernel/sched_ext/root/ops").ok()?;
    let short = named.trim().split('_').next().filter(|name| !name.is_empty() && *name != "pengvin")?;
    Some(format!("scx_{short}"))
}

pub fn status() -> Status {
    let host = host();
    let ready = Path::new("/sys/kernel/sched_ext").is_dir()
        && Path::new("/sys/kernel/btf/vmlinux").is_file()
        && host.join("run/systemd/system").is_dir()
        && !host.join("etc/NIXOS").exists()
        && (host != Path::new("/") || found("pkexec"));
    let Some(program) = bundled().filter(|_| ready) else { return Status::default() };
    let on = FOLDERS.iter().any(|folder| socket(folder).exists());
    let state = match on {
        false => State::Off,
        true if version(&program) != version(&host.join(INSTALLED)) => State::Old,
        true => State::On,
    };
    Status { state, other: other() }
}

pub enum Asked {
    Done,
    Dismissed,
    Failed(String),
}

pub fn ask(on: bool) -> Asked {
    let Some(program) = bundled() else { return Asked::Failed("This build came without it.".into()) };
    let mut command = if host() == Path::new("/") {
        Command::new("pkexec")
    } else {
        let mut command = Command::new("distrobox-host-exec");
        command.arg("pkexec");
        command
    };
    let user = unsafe { libc::getuid() }.to_string();
    let output = command.arg(&program).arg(if on { "install" } else { "remove" }).arg(user).stdin(Stdio::null()).output();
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
        Some(REFUSED) => Asked::Failed("This desktop didn’t ask for your password.".into()),
        _ => Asked::Failed(said.lines().next().unwrap_or("It stopped without saying why.").to_owned()),
    }
}

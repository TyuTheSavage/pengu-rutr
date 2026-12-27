use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use sha2::{Digest, Sha256};

use pengvin_core::config::en;

use crate::run::Event;
use crate::run::Reporter;
use crate::run::child::{self, Tracked};
use crate::run::failure::{Failure, MissingPackages};
use crate::run::plan::on_path;

const TAIL: usize = 30;
const LLVM_VERSION: char = '*';
/// Where Debian keeps kmod's tools, which a user's `PATH` leaves out.
const SBIN: &str = "/usr/sbin";
pub(crate) const ROOT_PATH: &str = "/usr/sbin:/usr/bin:/sbin:/bin";
const OUTSIDE_NOTE: &str = en("Install them outside the Distrobox. If your system is immutable, restart the computer afterwards.");

#[derive(Clone, Copy)]
pub struct Need {
    what: &'static str,
    kind: Kind,
    arch: &'static str,
    fedora: &'static str,
    debian: &'static str,
}

#[derive(Clone, Copy)]
enum Kind {
    Tool,
    Python,
    Module,
    LlvmModule,
    Library,
    Header,
}

pub const fn tool(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::Tool, arch, fedora, debian }
}

pub const fn python(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::Python, arch, fedora, debian }
}

pub const fn module(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::Module, arch, fedora, debian }
}

/// A library built on LLVM, which Mesa takes only from the release of the LLVM it builds with.
pub const fn llvm_module(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::LlvmModule, arch, fedora, debian }
}

/// A shared library the linker must find (`lib<what>.so`), checked via `pkg-config` or `cc -print-file-name`:
/// Fedora splits `vulkan-loader-devel` from `vulkan-headers` and `vulkan-loader`, and a host without `pkg-config`
/// still has `cc` to probe the unversioned `.so` symlink.
pub const fn library(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::Library, arch, fedora, debian }
}

/// A C header the system compiler must find, for builds that include it without asking pkg-config:
/// on Arch the `vulkan` pkg-config module comes with the loader while the headers are a package of their own.
pub const fn header(what: &'static str, arch: &'static str, fedora: &'static str, debian: &'static str) -> Need {
    Need { what, kind: Kind::Header, arch, fedora, debian }
}

impl Need {
    fn name(&self) -> String {
        match (self.kind, llvm_release()) {
            (Kind::LlvmModule, Some([major, minor])) => format!("{} {major}.{minor}", self.what),
            _ => self.what.to_owned(),
        }
    }

    fn there(&self, config: &PkgConfig) -> bool {
        match self.kind {
            Kind::Tool => on_path(self.what) || Path::new(SBIN).join(self.what).is_file(),
            Kind::Python => quiet(Command::new("python3").args(["-c", &format!("import {}", self.what)])),
            Kind::Module => {
                let mut probe = Command::new("pkg-config");
                config.apply(&mut probe);
                !on_path("pkg-config") || quiet(probe.args(["--exists", self.what]))
            }
            Kind::LlvmModule => {
                let mut probe = Command::new("pkg-config");
                config.apply(&mut probe);
                match llvm_release() {
                    Some([major, minor]) => {
                        probe.args(["--exists", &format!("{} >= {major}.{minor}", self.what), &format!("{} < {major}.{}", self.what, minor + 1)])
                    }
                    None => probe.args(["--exists", self.what]),
                };
                !on_path("pkg-config") || quiet(&mut probe)
            }
            Kind::Library => has_library(self.what),
            Kind::Header => !on_path("cc") || compiles(&format!("#include <{}>\n", self.what)),
        }
    }
}

fn resolved_library(soname: &str, output: &str) -> bool {
    let path = output.trim();
    !path.is_empty() && path != soname && Path::new(path).is_file()
}

fn cc_finds_library(name: &str) -> bool {
    let soname = format!("lib{name}.so");
    Command::new("cc")
        .arg(format!("-print-file-name={soname}"))
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|out| {
            out.status.success()
                && resolved_library(&soname, &String::from_utf8_lossy(&out.stdout))
        })
}

fn has_library(name: &str) -> bool {
    let pkg = on_path("pkg-config");
    let cc = on_path("cc");
    if !pkg && !cc {
        return true;
    }
    (pkg && quiet(Command::new("pkg-config").args(["--exists", name])))
        || (cc && cc_finds_library(name))
}

fn quiet(command: &mut Command) -> bool {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn compiles(source: &str) -> bool {
    let Ok(mut child) = Command::new("cc")
        .args(["-fsyntax-only", "-x", "c", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let written = child.stdin.take().is_some_and(|mut stdin| stdin.write_all(source.as_bytes()).is_ok());
    child.wait().is_ok_and(|status| status.success()) && written
}

#[cfg_attr(test, derive(Debug, Clone, Copy, PartialEq, Eq))]
pub(super) enum Distro {
    Arch,
    Fedora,
    Debian,
    Immutable,
}

pub(crate) const IMMUTABLE_DISTROBOX_NOTE: &str = en("Run PengVIn in a Distrobox (install.sh sets one up).");

fn os_release_values<'a>(text: &'a str, key: &str) -> impl Iterator<Item = &'a str> {
    text.lines()
        .filter_map(move |line| {
            let line = line.trim();
            if line.starts_with('#') {
                return None;
            }
            let (name, value) = line.split_once('=')?;
            (name.trim() == key).then(|| value.trim().trim_matches(['"', '\'']))
        })
        .flat_map(str::split_whitespace)
}

pub(crate) fn in_container() -> bool {
    Path::new("/run/.containerenv").exists() || Path::new("/.dockerenv").exists()
}

pub(crate) fn host() -> PathBuf {
    if in_container() && Path::new("/run/host/usr").is_dir() { "/run/host".into() } else { "/".into() }
}

/// Runs `program` on the host, also from a Distrobox.
pub(crate) fn on_host(program: &str) -> Command {
    if host() == Path::new("/") {
        let mut command = Command::new(program);
        command.env("PATH", format!("{}:{SBIN}", std::env::var("PATH").unwrap_or_else(|_| "/usr/bin".into())));
        return command;
    }
    let mut command = Command::new("distrobox-host-exec");
    command.args(["sh", "-c", &format!("PATH=$PATH:{SBIN} exec \"$0\" \"$@\""), program]);
    command
}

pub(crate) fn is_immutable_host(os_release: &str, ostree_booted: bool, contained: bool) -> bool {
    !contained
        && (ostree_booted || os_release_values(os_release, "ID").any(|id| matches!(id, "steamos" | "bazzite")))
}

fn detect_distro(os_release: &str, ostree_booted: bool, contained: bool) -> Option<Distro> {
    if is_immutable_host(os_release, ostree_booted, contained) {
        return Some(Distro::Immutable);
    }
    os_release_values(os_release, "ID")
        .chain(os_release_values(os_release, "ID_LIKE"))
        .find_map(|id| match id {
            "arch" | "cachyos" | "manjaro" | "endeavouros" => Some(Distro::Arch),
            "fedora" | "nobara" | "rhel" | "centos" => Some(Distro::Fedora),
            "debian" | "ubuntu" | "linuxmint" | "pop" => Some(Distro::Debian),
            _ => None,
        })
}

fn distro() -> Option<Distro> {
    let text = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let ostree_booted = Path::new("/run/ostree-booted").exists();
    detect_distro(&text, ostree_booted, in_container())
}

fn apt_shows(package: &str) -> Option<String> {
    let mut show = Command::new("apt-cache");
    show.args(["show", "--no-all-versions", package]);
    output(show).ok()
}

fn llvm_version() -> Option<String> {
    let mut config = Command::new("llvm-config");
    config.arg("--version");
    output(config).ok()
}

fn llvm_release() -> Option<[u32; 2]> {
    let version = llvm_version()?;
    let mut numbers = version.trim().split('.').map(|part| part.parse().ok());
    Some([numbers.next()??, numbers.next()??])
}

fn apt_llvm() -> Option<String> {
    let version = llvm_version().or_else(|| {
        let shown = apt_shows("llvm-dev")?;
        let version = shown.lines().find_map(|line| line.strip_prefix("Version: "))?;
        Some(version.rsplit(':').next()?.to_owned())
    })?;
    let major = version.split('.').next()?;
    major.parse::<u32>().is_ok().then(|| major.to_owned())
}

fn apt_name(name: &str) -> String {
    if let Some((new, old)) = name.split_once('|') {
        return if apt_shows(new).is_some() { new } else { old }.to_owned();
    }
    match name.contains(LLVM_VERSION).then(apt_llvm).flatten() {
        Some(major) => name.replace(LLVM_VERSION, &major),
        None => name.to_owned(),
    }
}

fn apt_packages(lacking: &[&Need]) -> String {
    packages(lacking, |need| need.debian).split(' ').map(apt_name).collect::<Vec<_>>().join(" ")
}

fn packages(lacking: &[&Need], of: fn(&Need) -> &'static str) -> String {
    let mut names: Vec<&str> = Vec::new();
    for name in lacking.iter().flat_map(|need| of(need).split_whitespace()) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names.join(" ")
}

pub(super) fn missing_for(lacking: &[&Need], distro: Option<Distro>) -> Option<MissingPackages> {
    if lacking.is_empty() {
        return None;
    }
    let what: Vec<String> = lacking.iter().map(|need| need.name()).collect();
    let arch = packages(lacking, |need| need.arch);
    let fedora = packages(lacking, |need| need.fedora);
    let command = match distro {
        Some(Distro::Arch) => Some(format!("sudo pacman -S --needed {arch}")),
        Some(Distro::Fedora) => Some(format!("sudo dnf install {fedora}")),
        Some(Distro::Debian) => Some(format!("sudo apt install {}", apt_packages(lacking))),
        Some(Distro::Immutable) | None => None,
    };
    let note = matches!(distro, Some(Distro::Immutable)).then(|| IMMUTABLE_DISTROBOX_NOTE.to_owned());
    let names = what.join(", ");
    let install = note.as_deref().or(command.as_deref()).map_or_else(
        || format!("Arch: {arch}\n  Fedora: {fedora}\n  Debian or Ubuntu: {}", apt_packages(lacking)),
        str::to_owned,
    );
    Some(MissingPackages {
        message: format!("install first: {names}\n  {install}"),
        names,
        command,
        note,
        outside: false,
    })
}

pub(super) enum PkgConfig {
    Inherited,
    SystemWithExtras,
    System,
}

impl PkgConfig {
    pub(super) fn paths(&self) -> Vec<PathBuf> {
        match (self, std::env::var_os("PKG_CONFIG_PATH")) {
            (Self::System, _) | (_, None) => Vec::new(),
            (_, Some(paths)) => std::env::split_paths(&paths).filter(|p| !p.as_os_str().is_empty()).collect(),
        }
    }

    pub(super) fn apply(&self, command: &mut Command) {
        if !matches!(self, Self::Inherited) {
            command.env_remove("PKG_CONFIG_LIBDIR");
        }
        if matches!(self, Self::System) {
            command.env_remove("PKG_CONFIG_PATH");
        }
    }
}

fn check(needs: &[Need]) -> Result<PkgConfig, MissingPackages> {
    let missing = |config: &PkgConfig| needs.iter().filter(|need| !need.there(config)).collect::<Vec<_>>();
    let mut config = PkgConfig::Inherited;
    let mut lacking = missing(&config);
    for (name, candidate) in [("PKG_CONFIG_LIBDIR", PkgConfig::SystemWithExtras), ("PKG_CONFIG_PATH", PkgConfig::System)] {
        if !lacking.iter().any(|need| matches!(need.kind, Kind::Module | Kind::LlvmModule)) {
            break;
        }
        if std::env::var_os(name).is_some() {
            let absent = missing(&candidate);
            if absent.len() < lacking.len() {
                config = candidate;
                lacking = absent;
            }
        }
    }
    match missing_for(&lacking, distro()) {
        Some(missing) => Err(missing),
        None => Ok(config),
    }
}

pub fn missing(needs: &[Need]) -> Option<String> {
    check(needs).err().map(|missing| missing.message)
}

pub(super) fn require(step: &str, needs: &[Need]) -> Result<PkgConfig, Failure> {
    check(needs).map_err(|mut missing| {
        missing.message = format!("{step}: {}", missing.message);
        Failure::Packages(Box::new(missing))
    })
}

pub(super) fn require_for_root(step: &str, needs: &[Need]) -> Result<(), Failure> {
    let mut probe = on_host("sh");
    probe.arg("-c");
    probe.arg(format!("PATH={ROOT_PATH}; for tool; do command -v \"$tool\" >/dev/null || echo \"$tool\"; done"));
    probe.arg("sh").args(needs.iter().map(|need| need.what));
    let absent = output(probe).map_err(Failure::Tool)?;
    let lacking: Vec<&Need> = needs.iter().filter(|need| absent.lines().any(|name| name == need.what)).collect();
    let text = std::fs::read_to_string(host().join("etc/os-release")).unwrap_or_default();
    let Some(mut missing) = missing_for(&lacking, detect_distro(&text, false, true)) else {
        return Ok(());
    };
    if host().join("run/ostree-booted").exists() {
        let command = format!("rpm-ostree install {}", packages(&lacking, |need| need.fedora));
        missing.message = format!("install first: {}\n  {command}", missing.names);
        missing.command = Some(command);
    }
    if in_container() {
        missing.outside = true;
        missing.message += &format!("\n  {OUTSIDE_NOTE}");
        missing.note = Some(OUTSIDE_NOTE.to_owned());
    }
    missing.message = format!("{step}: {}", missing.message);
    Err(Failure::Packages(Box::new(missing)))
}

fn spawn(command: &mut Command, reporter: &Reporter) -> std::io::Result<(std::process::Child, Option<Tracked>)> {
    if !reporter.listens() {
        return Ok((command.spawn()?, None));
    }
    let child = command.process_group(0).spawn()?;
    let tracked = child::track(child.id() as i32);
    Ok((child, Some(tracked)))
}

fn shown(command: &Command) -> String {
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|word| word.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn output(command: Command) -> Result<String, String> {
    bytes(command).map(|bytes| String::from_utf8_lossy(&bytes).trim().to_owned())
}

pub fn bytes(mut command: Command) -> Result<Vec<u8>, String> {
    let shown = shown(&command);
    let output = command
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("{shown}: {error}"))?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        Err(format!("{shown}: {}", String::from_utf8_lossy(&output.stderr).trim()))
    }
}

pub fn status(mut command: Command, reporter: &Reporter) -> std::io::Result<std::process::ExitStatus> {
    status_of(&mut command, reporter)
}

fn status_of(command: &mut Command, reporter: &Reporter) -> std::io::Result<std::process::ExitStatus> {
    command.stdin(Stdio::null());
    if reporter.listens() {
        let (mut output, sink) = std::io::pipe()?;
        command.stdout(sink.try_clone()?).stderr(sink);
        let spawned = spawn(command, reporter);
        command.stdout(Stdio::null()).stderr(Stdio::null());
        let (mut child, _tracked) = spawned?;
        let mut chunk = [0u8; 4096];
        while let Ok(read @ 1..) = output.read(&mut chunk) {
            reporter.output(&chunk[..read]);
        }
        child.wait()
    } else {
        command.status()
    }
}

pub fn shows(command: &mut Command, reporter: &Reporter) -> Result<(), String> {
    let shown = shown(command);
    if !reporter.listens() {
        command.stdout(Stdio::from(std::io::stderr()));
    }
    let status = status_of(command, reporter).map_err(|error| format!("{shown}: {error}"))?;
    if status.success() { Ok(()) } else { Err(format!("{shown}: {status}")) }
}

/// A `git fetch` (or clone) with its progress where a window shows it: git prints `Receiving objects:  45%
/// (…), 23.40 MiB | 390.00 KiB/s` lines (with `--progress`, ended by `\r`), turned here into the step's text and
/// progress bar, and one log line per percent instead of one per redraw. Without a window it runs as `shows`.
pub fn fetched(command: &mut Command, what: &str, reporter: &Reporter) -> Result<(), String> {
    if !reporter.listens() {
        return shows(command, reporter);
    }
    let shown = shown(command);
    let failed = |error: std::io::Error| format!("{shown}: {error}");
    let (mut output, sink) = std::io::pipe().map_err(failed)?;
    command.stdin(Stdio::null()).stdout(sink.try_clone().map_err(failed)?).stderr(sink);
    let (mut child, _tracked) = spawn(command, reporter).map_err(failed)?;
    command.stdout(Stdio::null()).stderr(Stdio::null());
    reporter.installing_named(en("Downloading {name}…"), what);
    let mut pending = Vec::new();
    let mut last = None;
    let mut logged = None;
    let mut chunk = [0u8; 4096];
    while let Ok(read @ 1..) = output.read(&mut chunk) {
        for &byte in &chunk[..read] {
            if byte != b'\n' && byte != b'\r' {
                pending.push(byte);
                continue;
            }
            let line = String::from_utf8_lossy(&pending).trim().to_owned();
            pending.clear();
            if line.is_empty() {
                continue;
            }
            match git_progress(&line) {
                Some((stage, percent, rest)) => {
                    let verb = if stage == 0 { en("Downloading {name}") } else { en("Unpacking {name}") };
                    let rest = if rest.is_empty() { String::new() } else { format!(" · {rest}") };
                    let shown = format!(" · {percent}%{rest}");
                    let text = format!("{verb}{shown}");
                    if last.as_ref() != Some(&text) {
                        reporter.progress(verb, what, &shown);
                        reporter.event(Event::Building { what: "download", done: percent, total: 100 });
                        last = Some(text);
                    }
                    if logged != Some((stage, percent / 10)) {
                        logged = Some((stage, percent / 10));
                        reporter.detail(&format!("{what}: {}{rest}", if stage == 0 { format!("{percent}%") } else { format!("unpacking {percent}%") }));
                    }
                }
                None => reporter.detail(&line),
            }
        }
    }
    let status = child.wait().map_err(failed)?;
    if status.success() { Ok(()) } else { Err(format!("{shown}: {status}")) }
}

/// A `curl` download with its progress where a window shows it: curl's meter (no `-s`) redraws a line like
/// `45 23.4M   45 10.5M    0     0  1234k      0  0:00:19  0:00:08  0:00:11 1250k` ended by `\r`, turned here
/// into the step's text and ring, and one log line per tenth. Without a window it runs as `shows`.
pub fn downloaded(command: &mut Command, what: &str, reporter: &Reporter) -> Result<(), String> {
    if !reporter.listens() {
        return shows(command, reporter);
    }
    let shown = shown(command);
    let failed = |error: std::io::Error| format!("{shown}: {error}");
    let (mut output, sink) = std::io::pipe().map_err(failed)?;
    command.stdin(Stdio::null()).stdout(sink.try_clone().map_err(failed)?).stderr(sink);
    let (mut child, _tracked) = spawn(command, reporter).map_err(failed)?;
    command.stdout(Stdio::null()).stderr(Stdio::null());
    reporter.installing_named(en("Downloading {name}…"), what);
    let mut pending = Vec::new();
    let mut last = None;
    let mut logged = None;
    let mut chunk = [0u8; 4096];
    while let Ok(read @ 1..) = output.read(&mut chunk) {
        for &byte in &chunk[..read] {
            if byte != b'\n' && byte != b'\r' {
                pending.push(byte);
                continue;
            }
            let line = String::from_utf8_lossy(&pending).trim().to_owned();
            pending.clear();
            if line.is_empty() {
                continue;
            }
            match curl_progress(&line) {
                Some(progress) => {
                    let shown = format!(" · {}%{}", progress.percent, progress.rest());
                    if last.as_ref() != Some(&shown) {
                        reporter.progress(en("Downloading {name}"), what, &shown);
                        reporter.event(Event::Building { what: "download", done: progress.percent, total: 100 });
                        last = Some(shown);
                    }
                    let tenth = progress.percent / 10;
                    if logged != Some(tenth) && progress.total.is_some() {
                        logged = Some(tenth);
                        reporter.detail(&format!("{what}: {}%{}", progress.percent, progress.rest()));
                    }
                }
                // The meter's header, and curl's own messages (errors with -S).
                None if line.starts_with('%') || line.starts_with("Dload") => {}
                None => reporter.detail(&line),
            }
        }
    }
    let status = child.wait().map_err(failed)?;
    if status.success() { Ok(()) } else { Err(format!("{shown}: {status}")) }
}

#[derive(Debug, PartialEq)]
struct CurlProgress {
    percent: u64,
    received: String,
    /// None while curl does not know the size.
    total: Option<String>,
    speed: String,
}

impl CurlProgress {
    fn rest(&self) -> String {
        let size = match &self.total {
            Some(total) => format!(" · {} of {total}", self.received),
            None => format!(" · {}", self.received),
        };
        if self.speed.is_empty() { size } else { format!("{size} · {}", self.speed) }
    }
}

/// curl's `k`, `M`, `G` (powers of 1024) as `KiB`, `MiB`, `GiB`.
fn curl_size(size: &str) -> String {
    let (number, unit) = match size.char_indices().last() {
        Some((at, unit @ ('k' | 'M' | 'G' | 'T'))) => (&size[..at], unit),
        _ => (size, ' '),
    };
    match unit {
        'k' => format!("{number} KiB"),
        'M' => format!("{number} MiB"),
        'G' => format!("{number} GiB"),
        'T' => format!("{number} TiB"),
        _ => format!("{number} B"),
    }
}

/// `45 23.4M   45 10.5M    0     0  1234k      0  0:00:19  0:00:08  0:00:11 1250k`: total percent and size,
/// received percent and size, … and the current speed last.
fn curl_progress(line: &str) -> Option<CurlProgress> {
    // Newer curls leave the three time columns blank until they know them: 9 fields then, 12 after.
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() != 9 && fields.len() != 12 {
        return None;
    }
    let percent: u64 = fields[2].parse().ok()?;
    fields[0].parse::<u64>().ok()?;
    let total = (fields[1] != "0").then(|| curl_size(fields[1]));
    let last = fields[fields.len() - 1];
    let speed = if last == "0" { String::new() } else { format!("{}/s", curl_size(last)) };
    Some(CurlProgress { percent: percent.min(100), received: curl_size(fields[3]), total, speed })
}

/// `Receiving objects:  45% (3/7), 23.40 MiB | 390.00 KiB/s` → (0, 45, "23.40 MiB · 390.00 KiB/s"), and
/// `Resolving deltas:  12% (…)` → (1, 12, ""): the stage, its percent, and what it says of size and speed.
fn git_progress(line: &str) -> Option<(u8, u64, String)> {
    let (stage, rest) = if let Some(rest) = line.strip_prefix("Receiving objects:") {
        (0, rest)
    } else if let Some(rest) = line.strip_prefix("Resolving deltas:") {
        (1, rest)
    } else {
        return None;
    };
    let (percent, rest) = rest.trim_start().split_once('%')?;
    let percent = percent.trim().parse().ok()?;
    let size = rest.split_once("), ").map_or("", |(_, size)| size.trim_end_matches(", done.").trim());
    Some((stage, percent, size.replace(" | ", " · ")))
}

fn ninja_step(line: &str) -> Option<(u64, u64)> {
    let (step, _) = line.strip_prefix('[')?.split_once(']')?;
    let (done, total) = step.split_once('/')?;
    Some((done.parse().ok()?, total.parse().ok()?))
}

pub fn logged(mut command: Command, log: &mut File, what: &'static str, reporter: &Reporter) -> Result<(), String> {
    let shown = shown(&command);
    let failed = |error: std::io::Error| format!("{shown}: {error}");
    let _ = writeln!(log, "$ {shown}");
    reporter.detail(&format!("$ {shown}"));
    let (output, sink) = std::io::pipe().map_err(failed)?;
    command
        .stdin(Stdio::null())
        .stdout(sink.try_clone().map_err(failed)?)
        .stderr(sink);
    let (mut child, _tracked) = spawn(&mut command, reporter).map_err(failed)?;
    drop(command);
    let mut tail = VecDeque::with_capacity(TAIL);
    for line in BufReader::new(output).split(b'\n') {
        let Ok(line) = line else { break };
        let _ = log.write_all(&line).and_then(|()| log.write_all(b"\n"));
        let text = String::from_utf8_lossy(&line).into_owned();
        reporter.detail(&text);
        if let Some((done, total)) = ninja_step(&text) {
            reporter.event(Event::Building { what, done, total });
        }
        if tail.len() == TAIL {
            tail.pop_front();
        }
        tail.push_back(text);
    }
    let status = child.wait().map_err(failed)?;
    if status.success() {
        return Ok(());
    }
    let tail: Vec<String> = tail.into_iter().collect();
    Err(format!("{shown}: {status}\n{}", tail.join("\n")))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hasher)?;
    Ok(hex(&hasher.finalize()))
}

pub fn sha1(parts: &[&[u8]]) -> String {
    let mut hasher = sha1::Sha1::new();
    for part in parts {
        hasher.update(part);
    }
    hex(&hasher.finalize())
}

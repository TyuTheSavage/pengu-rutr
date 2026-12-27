mod nouveau;

use std::borrow::Cow;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use pengvin_core::diagnostics::FileFault;
#[cfg(feature = "launcher")]
use pengvin_gui::locale::en;
use pengvin_win32::settings::WindowSystem;

use super::child::Exit;
use super::driver::{AMD, Gpu};
use super::plan::sudo;
use super::report::Outcome;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Xid {
    pub number: u32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pci: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub channel: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub info: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

impl Xid {
    pub(crate) fn gpu_wide(&self) -> bool {
        matches!(self.number, 79 | 119 | 120)
    }

    pub fn is_fatal(&self) -> bool {
        self.gpu_wide() || (self.pid.is_some() && matches!(self.number, 13 | 31 | 43 | 109))
    }

    pub fn applies_to(&self, title_pid: Option<u32>, gpu_pcis: &[String]) -> bool {
        if let Some(pci) = &self.pci
            && !gpu_pcis.is_empty()
            && !gpu_pcis.iter().any(|gpu| pci_matches(pci, gpu))
        {
            return false;
        }
        // gpu-wide faults affect every process on the card.
        if self.gpu_wide() {
            return true;
        }
        // the driver can log channel details separately from the owner pid.
        let Some(pid) = self.pid else {
            return true;
        };
        title_pid.is_none_or(|ours| pid == ours)
    }
}

impl fmt::Display for Xid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(timestamp) = &self.timestamp {
            write!(f, "{timestamp}: ")?;
        }
        write!(f, "NVIDIA Xid {}", self.number)?;
        if let Some(pci) = &self.pci {
            write!(f, " ({pci})")?;
        }
        if let Some(pid) = self.pid {
            write!(f, ", pid {pid}")?;
        } else if !self.gpu_wide() {
            write!(f, ", unattributed")?;
        }
        if let Some(channel) = &self.channel {
            write!(f, ", channel {channel}")?;
        }
        if let Some(error) = &self.error {
            write!(f, ", {error}")?;
        }
        if let Some(info) = &self.info {
            write!(f, ", Info {info}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct KernelReport {
    pub reset: bool,
    pub xids: Vec<Xid>,
    /// amdgpu refused a command submission for want of memory on the title's card.
    pub out_of_memory: bool,
    pub compute_dead: bool,
}

#[cfg(not(feature = "launcher"))]
const fn en(text: &'static str) -> &'static str {
    text
}

/// Why a device loss happened, when the run's evidence says.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    /// The kernel's RAM side for the card filled up.
    GpuMemory,
    /// As `GpuMemory`, on a card whose resizable BAR is off, which puts the title's memory there.
    GpuMemoryRebarOff,
    SystemMemory,
    Display(WindowSystem),
    TitleFile { file: String, fault: FileFault },
    MapLimit { most: u64 },
    NeedsRestart,
}

impl Cause {
    pub fn message(&self) -> Cow<'static, str> {
        let text = match self {
            Self::TitleFile { file, fault: FileFault::Missing } => return format!("{file} is missing. Copy it to the title folder.").into(),
            Self::TitleFile { file, fault: FileFault::Damaged } => return format!("{file} is damaged. Copy it to the title folder again.").into(),
            Self::TitleFile { file, fault: FileFault::Unreadable } => {
                return format!("The disk failed to read {file}. Check the disk, then copy the file again.").into();
            }
            Self::MapLimit { most } => {
                return format!(
                    "The title needs more than the {most} memory maps this system allows. Run: \
                     echo vm.max_map_count=1048576 | sudo tee /etc/sysctl.d/90-pengvin.conf && sudo sysctl --system"
                )
                .into();
            }
            Self::GpuMemory => "the GPU ran out of the system RAM it may use; close other programs using the GPU and try again",
            Self::GpuMemoryRebarOff => {
                "the GPU ran out of the system RAM it may use because resizable BAR is off; turn on Above 4G Decoding \
                 and Re-Size BAR (Smart Access Memory) in the BIOS, with CSM off"
            }
            Self::SystemMemory => "the computer was about to run out of memory",
            Self::Display(WindowSystem::Wayland) => "Wayland failed: set Window System to Auto.",
            Self::Display(WindowSystem::X11) => "X11 failed: set Window System to Auto.",
            Self::Display(WindowSystem::Auto) => "Could not connect to Wayland or X11.",
            Self::NeedsRestart => en("The graphics card did not recover. Restart the computer."),
        };
        text.into()
    }

    pub fn said(&self) -> String {
        match self {
            Self::Display(_) | Self::TitleFile { .. } | Self::MapLimit { .. } | Self::NeedsRestart => self.message().into_owned(),
            Self::SystemMemory => format!("PengVIn ended the title: {}", self.message()),
            Self::GpuMemory | Self::GpuMemoryRebarOff => format!("GPU device lost: {}", self.message()),
        }
    }
}

/// The cause of a device loss: the kernel log's refused submissions, or the title's own word on the loss.
pub fn cause(outcome: Outcome, kernel: &KernelReport, lost_why: &[&str], unreached: bool, lost_before: bool) -> Option<Cause> {
    if outcome != Outcome::DeviceLost {
        return None;
    }
    let full = kernel.out_of_memory || lost_why.iter().any(|why| why.contains(pengvin_gpu::d3d12x::RAM_SIDE_FULL));
    match (full, unreached) {
        (false, _) => (kernel.compute_dead || lost_before).then_some(Cause::NeedsRestart),
        (true, false) => Some(Cause::GpuMemory),
        (true, true) => Some(Cause::GpuMemoryRebarOff),
    }
}

pub(crate) fn gpu_pci_slots(gpus: &[Gpu]) -> Vec<String> {
    gpus.iter()
        .filter_map(|gpu| gpu.sysfs.file_name()?.to_str().map(normalize_pci))
        .collect()
}

fn normalize_pci(raw: &str) -> String {
    let trimmed = raw.trim();
    let without_prefix = trimmed
        .strip_prefix("PCI:")
        .or_else(|| trimmed.strip_prefix("pci:"))
        .unwrap_or(trimmed);
    let slot = without_prefix.split('.').next().unwrap_or(without_prefix);
    slot.to_ascii_lowercase()
}

fn pci_matches(a: &str, b: &str) -> bool {
    normalize_pci(a) == normalize_pci(b)
}

pub fn scan_kernel(kernel: Option<&Path>, title_pid: Option<u32>, gpus: &[Gpu]) -> KernelReport {
    let Some(bytes) = kernel.and_then(|file| std::fs::read(file).ok()) else {
        return KernelReport::default();
    };
    let gpu_pcis = gpu_pci_slots(gpus);
    parse_kernel(&String::from_utf8_lossy(&bytes), title_pid, &gpu_pcis)
}

fn parse_kernel(text: &str, title_pid: Option<u32>, gpu_pcis: &[String]) -> KernelReport {
    let mut report = KernelReport::default();
    let mut pending = None;
    let mut stuck = false;
    let mut silent = false;
    for line in text.lines() {
        if line.contains("GPU reset")
            || line.split_once("ring ").is_some_and(|(_, rest)| rest.contains(" timeout"))
        {
            report.reset = true;
            report.out_of_memory = false;
        }
        if line.contains("Not enough memory for command submission") && amdgpu_line_applies(line, gpu_pcis) {
            report.out_of_memory = true;
        }
        if line.contains("amdgpu") && amdgpu_line_applies(line, gpu_pcis) {
            if line.contains("GPU reset(") && line.contains("succeeded") {
                pending = None;
                stuck = false;
                silent = false;
            } else if line.contains("MES") && line.contains("failed to respond") {
                silent = true;
            } else if let Some(left) = compute_timeout(line) {
                stuck |= pending == Some(left);
                pending = Some(left);
            }
        }
        if let Some(xid) = parse_xid(line)
            && xid.applies_to(title_pid, gpu_pcis)
        {
            report.xids.push(xid);
        }
    }
    report.compute_dead = silent && stuck;
    nouveau::read(text, title_pid, gpu_pcis, &mut report);
    report
}

fn compute_timeout(line: &str) -> Option<u64> {
    let (_, timeout) = line.split_once("ring comp")?.1.split_once(" timeout")?;
    let seq = |key: &str| timeout.split_once(key)?.1.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok();
    seq("emitted seq=")?.checked_sub(seq("signaled seq=")?).filter(|&left| left > 0)
}

/// Whether an `amdgpu 0000:09:00.0: ...` line is about one of the run's cards; a line naming no card is.
pub(crate) fn amdgpu_line_applies(line: &str, gpu_pcis: &[String]) -> bool {
    let Some((_, rest)) = line.split_once("amdgpu ") else {
        return true;
    };
    let Some(pci) = rest.split_whitespace().next().map(|word| word.trim_end_matches(':')) else {
        return true;
    };
    if !pci.contains(':') || gpu_pcis.is_empty() {
        return true;
    }
    gpu_pcis.iter().any(|gpu| pci_matches(pci, gpu))
}

fn parse_timestamp(prefix: &str) -> Option<String> {
    let trimmed = prefix.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_kernel = trimmed
        .strip_suffix("kernel:")
        .map(|before| {
            let before = before.trim_end();
            match before.rsplit_once(char::is_whitespace) {
                Some((ts, tail)) if !tail.contains(':') => ts.trim_end(),
                _ => before,
            }
        })
        .unwrap_or(trimmed);
    (!without_kernel.is_empty()).then(|| without_kernel.to_owned())
}

fn parse_xid(line: &str) -> Option<Xid> {
    let start = line.find("NVRM: Xid")?;
    let body = &line[start + "NVRM: Xid".len()..];
    let (pci, after) = match body.split_once("): ") {
        Some((head, tail)) => {
            let pci = head
                .split_once('(')
                .map(|(_, addr)| normalize_pci(addr))
                .filter(|addr| !addr.is_empty());
            (pci, tail)
        }
        None => (None, body),
    };
    let number = after
        .trim_start()
        .split(|ch: char| !ch.is_ascii_digit())
        .next()?
        .parse()
        .ok()?;
    let value = |key: &str| after.split_once(key).map(|(_, rest)| rest.trim_start());
    let token = |v: &str| {
        v.split(|ch: char| ch == ',' || ch.is_whitespace())
            .next()
            .filter(|tok| !tok.is_empty())
            .map(str::to_owned)
    };
    let pid = value("pid=").and_then(|v| {
        v.split(|ch: char| !ch.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    });
    let channel = value("channel ")
        .or_else(|| value("Channel "))
        .or_else(|| value("Ch "))
        .and_then(token);
    let error = value("errorString ")
        .map(|v| {
            v.split_once(", Info ")
                .map_or(v, |(err, _)| err)
                .trim_end_matches([',', '.'])
                .trim()
                .to_owned()
        })
        .or_else(|| {
            after
                .find("MMU Fault:")
                .map(|idx| after[idx..].trim().to_owned())
        })
        .or_else(|| {
            after
                .find("GPU has fallen off the bus")
                .map(|idx| after[idx..].trim_end_matches('.').trim().to_owned())
        })
        .or_else(|| {
            after
                .find(", Timeout ")
                .or_else(|| after.find(", Graphics "))
                .map(|idx| {
                    after[idx + 2..]
                        .trim_end_matches(|c: char| c == '.' || c.is_whitespace())
                        .to_owned()
                })
        })
        .filter(|s| !s.is_empty());
    let info = value("Info ").and_then(token);
    let timestamp = parse_timestamp(&line[..start]);
    Some(Xid {
        number,
        pci,
        pid,
        channel,
        error,
        info,
        timestamp,
    })
}

fn tee(path: &Path, text: &str) -> bool {
    let child = Command::new("sudo")
        .args(["-n", "tee"])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(mut child) = child {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        return child.wait().is_ok_and(|status| status.success());
    }
    false
}

pub struct Awake {
    woken: Vec<(PathBuf, String)>,
}

impl Drop for Awake {
    fn drop(&mut self) {
        for (control, mode) in &self.woken {
            tee(control, mode);
        }
    }
}

pub fn keep_gpus_awake(gpus: &[Gpu]) -> Awake {
    let mut woken = Vec::new();
    for gpu in gpus.iter().filter(|gpu| gpu.vendor == AMD) {
        let control = gpu.sysfs.join("power/control");
        let Ok(mode) = std::fs::read_to_string(&control) else {
            continue;
        };
        let mode = mode.trim();
        if mode == "on" {
            continue;
        }
        tee(&control, "on");
        if std::fs::read_to_string(&control).is_ok_and(|now| now.trim() == "on") {
            woken.push((control, mode.to_owned()));
        }
    }
    Awake { woken }
}

fn save_dump(source: &Path, to: &Path) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let bytes = match std::fs::read(source) {
        Err(error) if error.kind() == ErrorKind::PermissionDenied => {
            sudo(&["cat", &source.to_string_lossy()]).ok_or(error)?
        }
        result => result?,
    };
    if bytes.is_empty() {
        return Err(Error::new(ErrorKind::UnexpectedEof, "empty GPU dump"));
    }
    let mut file = tempfile::NamedTempFile::new_in(to.parent().unwrap_or(Path::new(".")))?;
    file.write_all(&bytes)?;
    file.as_file().sync_all()?;
    file.persist_noclobber(to)?;
    Ok(())
}

#[derive(Default)]
pub struct GpuDumps {
    previous: Vec<PathBuf>,
    pub preserved: Vec<PathBuf>,
    pub saved: Vec<PathBuf>,
    pub errors: Vec<String>,
}

impl GpuDumps {
    // The PCI link points at a particular devcdN. Never attribute a surviving
    // dump to this run or clear an earlier dump before preserving its contents.
    pub fn collect(&mut self, gpus: &[Gpu], to: &Path, before: bool, note: impl Fn(&str)) {
        for (index, gpu) in gpus.iter().enumerate() {
            let source = gpu.sysfs.join("devcoredump/data");
            let path = match source.canonicalize() {
                Ok(path) => path,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    self.failed(&source, e, &note);
                    continue;
                }
            };
            if before {
                self.previous.push(path.clone());
            } else if self.previous.contains(&path) {
                continue;
            }
            let target = if before {
                to.with_extension(format!("previous-{index}.dump"))
            } else if self.saved.is_empty() {
                to.to_owned()
            } else {
                to.with_extension(format!("{index}.dump"))
            };
            // Keep the PCI path used by existing noninteractive read permissions.
            if let Err(e) = save_dump(&source, &target) {
                self.failed(&source, e, &note);
                if before {
                    note("An earlier GPU dump remains pending and may prevent a new dump.");
                }
                continue;
            }
            note(&format!("GPU dump saved to {}.", target.display()));
            if before {
                self.preserved.push(target);
                // Only release this devcd instance, even if the PCI link has changed.
                if path.exists() && std::fs::write(&path, "1").is_err() && !tee(&path, "1") && path.exists() {
                    let message = format!("An earlier dump at {} may prevent a new GPU dump.", path.display());
                    note(&message);
                    self.errors.push(message);
                }
            } else {
                self.saved.push(target);
            }
        }
    }

    fn failed(&mut self, path: &Path, error: std::io::Error, note: &impl Fn(&str)) {
        if error.kind() == std::io::ErrorKind::PermissionDenied {
            super::plan::offer_gpu_dumps();
        }
        let message = format!("Could not save the GPU dump from {}: {error}", path.display());
        note(&message);
        self.errors.push(message);
    }
}

fn printed(command: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new(command[0])
        .args(&command[1..])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

fn has_entries(log: &[u8]) -> bool {
    log.split(|&byte| byte == b'\n')
        .any(|line| !line.is_empty() && !line.starts_with(b"-- "))
}

pub fn kernel_log(since: &str, to: &Path) -> Option<PathBuf> {
    let journal = ["journalctl", "-k", "--since", since, "--no-pager"];
    let told = |command: &[&str]| printed(command).filter(|log| has_entries(log));
    let bytes = told(&journal)
        .or_else(|| told(&["journalctl", "-k", "-n", "1", "--no-pager"]).map(|_| Vec::new()))
        .or_else(|| printed(&["dmesg", "--time-format", "iso", "--since", since]))
        .or_else(|| sudo(&journal))?;
    std::fs::write(to, bytes).ok()?;
    Some(to.to_path_buf())
}

pub fn session_locked() -> &'static str {
    let Some(session) = std::env::var_os("XDG_SESSION_ID") else {
        return "unknown";
    };
    let hint = Command::new("loginctl")
        .arg("show-session")
        .arg(session)
        .args(["-p", "LockedHint", "--value"])
        .stderr(Stdio::null())
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned());
    match hint.as_deref() {
        Ok("yes") => "yes",
        Ok("no") => "no",
        _ => "unknown",
    }
}

pub fn outcome(
    exit: Exit,
    interrupted: bool,
    device_lost: bool,
    kernel: &KernelReport,
    dump: Option<&Path>,
) -> Outcome {
    let fatal_xid = kernel.xids.iter().any(Xid::is_fatal);
    match exit {
        _ if device_lost || kernel.reset || fatal_xid || dump.is_some() => Outcome::DeviceLost,
        _ if interrupted => Outcome::Interrupted,
        Exit::Code(0) => Outcome::Exited,
        Exit::Code(_) => Outcome::Failed,
        Exit::Signal(_) => Outcome::Killed,
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Last {
    pub started: String,
    pub profile: Option<String>,
    pub exit_code: i32,
    pub outcome: Outcome,
    #[serde(default)]
    pub cause: Option<Cause>,
    pub log: PathBuf,
}

pub fn last(logs: &Path) -> Option<Last> {
    serde_json::from_str(&std::fs::read_to_string(logs.join("last.json")).ok()?).ok()
}

pub fn link(target: &Path, name: &str) {
    let Some(dir) = target.parent() else {
        return;
    };
    let link = dir.join(name);
    let _ = std::fs::remove_file(&link);
    if let Some(file) = target.file_name() {
        let _ = std::os::unix::fs::symlink(file, link);
    }
}

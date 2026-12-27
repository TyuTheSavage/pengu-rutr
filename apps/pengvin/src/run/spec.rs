use std::collections::BTreeMap;
use std::fs::File;
use std::io::{PipeReader, PipeWriter, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde::Serialize;

use super::failure::{At, Failure};
use super::vkbasalt::{self, Filter};

const DRIVER_PREFIXES: [&str; 5] = ["RADV_", "ACO_", "MESA_", "AMD_", "__GL_"];
const DRIVER_VARIABLES: [&str; 12] = [
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "VK_ADD_DRIVER_FILES",
    "VK_INSTANCE_LAYERS",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_LAYERS_ENABLE",
    "VK_LOADER_LAYERS_DISABLE",
    "MANGOHUD",
    "MANGOHUD_CONFIG",
    "MANGOHUD_CONFIGFILE",
    "DISABLE_MANGOHUD",
];

pub fn driver_variable(key: &str) -> bool {
    DRIVER_PREFIXES.iter().any(|prefix| key.starts_with(prefix)) || DRIVER_VARIABLES.contains(&key)
}

pub(crate) fn clear_driver_env(command: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(driver_variable) {
            command.env_remove(key);
        }
    }
}

pub struct Unit {
    pub name: String,
    pub memory_mib: u64,
    pub cpu_weight: Option<u32>,
    pub swap: crate::settings::Memory,
    pub stop_within_s: Option<u32>,
    pub yields: bool,
}

pub struct Spec<H> {
    pub unit: Option<Unit>,
    pub exe: PathBuf,
    pub command: &'static str,
    pub env: BTreeMap<String, String>,
    pub handoff: H,
    pub channel: bool,
    pub inherit: Vec<RawFd>,
    pub tail: Vec<String>,
}

pub struct Prepared {
    pub command: Command,
    pub files: Vec<OwnedFd>,
    pub note: Option<&'static str>,
    pub channel: Option<(PipeReader, PipeWriter)>,
}

fn memfd(bytes: &[u8]) -> Result<OwnedFd, Failure> {
    let fd = unsafe { libc::memfd_create(c"pengvin-handoff".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error()).at("memfd_create");
    }
    let mut file = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    file.write_all(bytes).at("the handoff")?;
    Ok(file.into())
}

impl<H: Serialize> Spec<H> {
    pub fn prepare(&self) -> Result<Prepared, Failure> {
        let bytes = serde_json::to_vec(&self.handoff).map_err(|error| Failure::Tool(format!("the handoff: {error}")))?;
        let handoff = memfd(&bytes)?;
        let channel = if self.channel { Some(std::io::pipe().at("a pipe")?) } else { None };
        let mut command = match &self.unit {
            Some(unit) => {
                // A missing program would look like a child that started and died
                // because the process we spawn here is the scope manager.
                if !self.exe.try_exists().at(self.exe.display())? {
                    return Err(Failure::Tool("Restart PengVIn because its executable is no longer available.".into()));
                }
                let mut command = Command::new("systemd-run");
                command
                    .args(["--user", "--scope", "--collect", "--quiet", "--unit", &unit.name])
                    .args(["-p", &format!("MemoryMax={}M", unit.memory_mib)])
                    .args(["-p", &format!("MemorySwapMax={}M", unit.swap.mib())]);
                if let Some(weight) = unit.cpu_weight {
                    command.args(["-p", &format!("CPUWeight={weight}")]);
                }
                if let Some(seconds) = unit.stop_within_s {
                    command.args(["-p", &format!("TimeoutStopSec={seconds}")]);
                }
                if unit.yields {
                    command.args(["-p", "CPUWeight=1", "-p", "IOWeight=1"]);
                }
                command.arg("--").arg(&self.exe);
                command
            }
            None => Command::new(&self.exe),
        };
        command.arg(self.command).arg("--handoff-fd").arg(handoff.as_raw_fd().to_string());
        let mut inherited: Vec<RawFd> = vec![handoff.as_raw_fd()];
        inherited.extend(&self.inherit);
        if let Some((_, writer)) = &channel {
            command.arg("--channel-fd").arg(writer.as_raw_fd().to_string());
            inherited.push(writer.as_raw_fd());
        }
        if !self.tail.is_empty() {
            command.arg("--").args(&self.tail);
        }
        clear_driver_env(&mut command);
        command.envs(&self.env).stdin(Stdio::null()).process_group(0);
        let mut files = vec![handoff];
        let mut note = None;
        if self.command == "title" && let Some(filter) = vkbasalt::filtered(&self.env) {
            match filter {
                Filter::Disable => {
                    command.env_remove("ENABLE_VKBASALT");
                }
                Filter::Keep(config) => {
                    let file = memfd(config.as_bytes())?;
                    inherited.push(file.as_raw_fd());
                    command.env("VKBASALT_CONFIG_FILE", format!("/proc/self/fd/{}", file.as_raw_fd()));
                    files.push(file);
                }
            }
            note = Some("Missing vkBasalt effects will be skipped.");
        }
        unsafe {
            command.pre_exec(move || {
                for fd in &inherited {
                    if libc::fcntl(*fd, libc::F_SETFD, 0) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        Ok(Prepared { command, files, note, channel })
    }
}

pub fn shown(command: &Command) -> String {
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|part| part.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(" ")
}

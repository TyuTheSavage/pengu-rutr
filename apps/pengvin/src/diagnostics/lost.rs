use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::Result;
use pengvin_core::diagnostics::crash::{
    self, Crash, Exception, FRAMES, Frame, Kind, Memory, Origin, Stage, Thread,
};
use pengvin_core::diagnostics::{Outcome, Stability};
use serde::{Deserialize, Serialize};

use super::{gpu, home, now, session, storage};
use crate::run::{self, bus::Bus, channel::Message, child::Exit, record};

const SLACK: u64 = 90;
const SHUTDOWN: [&str; 3] = [
    "systemd[1]: Stopped target ",
    "Journal stopped",
    "systemd-shutdown",
];
const DESKTOPS: [&str; 16] = [
    "kwin_wayland",
    "kwin_x11",
    "gnome-shell",
    "Hyprland",
    "cosmic-comp",
    "gamescope",
    "niri",
    "sway",
    "labwc",
    "wayfire",
    "river",
    "weston",
    "Xorg",
    "Xwayland",
    "plasmashell",
    "gnome-session",
];
const DISPLAY_SIGNS: [&str; 3] = [
    "flip_done timed out",
    "Not enough memory for command submission",
    "device wedged",
];

struct Dump {
    pid: u32,
    program: String,
    signal: String,
    message: String,
}

impl Dump {
    fn read(line: &str) -> Option<Self> {
        let entry: serde_json::Value = serde_json::from_str(line).ok()?;
        let field = |name: &str| entry[name].as_str().unwrap_or_default().to_owned();
        Some(Self {
            pid: field("COREDUMP_PID").parse().ok()?,
            program: field("COREDUMP_COMM"),
            signal: field("COREDUMP_SIGNAL_NAME"),
            message: field("MESSAGE"),
        })
    }

    fn desktop(&self) -> Option<usize> {
        DESKTOPS
            .iter()
            .position(|name| self.program.trim_start_matches('.').starts_with(name))
    }

    fn frames(&self) -> Vec<Frame> {
        let Some((_, traces)) = self.message.split_once("Stack trace of thread ") else {
            return Vec::new();
        };
        let trace = traces.split("\n\n").next().unwrap_or_default();
        trace.lines().filter_map(frame).take(FRAMES).collect()
    }

    fn explain(&self, program: &str, lost: &mut Crash) {
        let frames = self.frames();
        lost.signature = crash::signature(lost.kind, &self.signal, &frames);
        lost.exception = Some(Exception {
            name: crash::label(&self.signal),
            ..Exception::default()
        });
        lost.threads = vec![Thread {
            name: program.to_owned(),
            crashed: true,
            frames,
            ..Thread::default()
        }];
    }
}

fn frame(line: &str) -> Option<Frame> {
    let rest = line.trim_start().strip_prefix('#')?;
    let (_, rest) = rest.split_once("0x")?;
    let (_, rest) = rest.split_once(' ')?;
    let (function, module) = rest.rsplit_once(" (")?;
    let (module, offset) = module.trim_end().strip_suffix(')')?.rsplit_once(" + 0x")?;
    let module = crash::file_name(module);
    let origin = if module.starts_with("pengvin") {
        Origin::Pengvin
    } else if ["libvulkan_", "libgallium", "radeonsi", "libdrm"]
        .iter()
        .any(|driver| module.starts_with(driver))
    {
        Origin::Driver
    } else {
        Origin::Library
    };
    Some(Frame {
        module,
        origin,
        offset: u64::from_str_radix(offset, 16).ok()?,
        function: crash::function(function.strip_prefix("n/a").unwrap_or(function)),
        ..Frame::default()
    })
}

#[derive(Serialize, Deserialize)]
struct Trace {
    report: String,
    boot: String,
    started: u64,
    launcher: u32,
    title: u32,
    group: String,
}

fn path() -> PathBuf {
    home().join("session.json")
}

fn told_path() -> PathBuf {
    home().join("session-gpu.jsonl")
}

fn boot() -> Option<String> {
    let id = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    Some(id.trim().replace('-', ""))
}

fn group() -> String {
    std::fs::read_to_string("/proc/self/cgroup")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .unwrap_or_default()
        .to_owned()
}

pub(super) fn began(report: &str, title: u32) {
    let Some(boot) = boot() else {
        return;
    };
    let _ = std::fs::remove_file(told_path());
    let trace = Trace {
        report: report.to_owned(),
        boot,
        started: now(),
        launcher: std::process::id(),
        title,
        group: group(),
    };
    let saved = serde_json::to_vec(&trace)
        .map_err(std::io::Error::from)
        .and_then(|trace| std::fs::write(path(), trace));
    if let Err(error) = saved {
        tracing::warn!(%error, "A lost session will not say how it ended");
    }
}

pub(super) fn heard(message: &Message) {
    if !matches!(message, Message::GpuFault { .. } | Message::DeviceLost { .. }) {
        return;
    }
    let saved = serde_json::to_vec(message)
        .map_err(std::io::Error::from)
        .and_then(|mut line| {
            line.push(b'\n');
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(told_path())?
                .write_all(&line)
        });
    if let Err(error) = saved {
        tracing::warn!(%error, "A lost session will not say what the card was doing");
    }
}

pub(super) fn ended() {
    let _ = std::fs::remove_file(path());
    let _ = std::fs::remove_file(told_path());
}

pub(super) fn settle() {
    let Ok(trace) = std::fs::read(path()) else {
        return;
    };
    let told = std::fs::read_to_string(told_path()).unwrap_or_default();
    ended();
    let told: Vec<Message> = told
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let Ok(trace) = serde_json::from_slice::<Trace>(&trace) else {
        return;
    };
    let settled = storage::settle(&trace.report, |created, report| {
        let alive = created + u64::from(report.duration_secs);
        explain(&trace, &told, alive, report)
    });
    if let Err(error) = settled {
        tracing::warn!(%error, "Could not say how the last session ended");
    }
}

impl Trace {
    fn journal(&self, args: &[&str]) -> Option<String> {
        let boot = format!("--boot={}", self.boot);
        let mut journal = vec!["journalctl", "--no-pager", "--quiet", &boot];
        journal.extend(args);
        let plain = Command::new(journal[0])
            .args(&journal[1..])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success() && !output.stdout.is_empty())
            .map(|output| output.stdout);
        let bytes = plain.or_else(|| run::plan::sudo(&journal))?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn during(&self, alive: u64, filter: &str) -> Option<String> {
        let since = format!("--since=@{}", self.started);
        let until = format!("--until=@{}", alive + SLACK);
        self.journal(&[&since, &until, filter])
    }

    fn killed_for_memory(&self, alive: u64, kernel: &str) -> bool {
        let killed = |pid: u32| {
            let pid = pid.to_string();
            kernel
                .lines()
                .filter_map(|line| line.split_once("ut of memory: Killed process "))
                .any(|(_, rest)| rest.split_whitespace().next() == Some(pid.as_str()))
        };
        if killed(self.title) || killed(self.launcher) {
            return true;
        }
        let daemon = self.during(alive, "SYSLOG_IDENTIFIER=systemd-oomd");
        daemon.unwrap_or_default().lines().any(|line| {
            line.contains("Killed ")
                && (line.contains("pengvin-title-")
                    || (self.group.len() > 1 && line.contains(&self.group)))
        })
    }

    fn dumps(&self, alive: u64) -> Vec<Dump> {
        let since = format!("--since=@{}", self.started);
        let until = format!("--until=@{}", alive + SLACK);
        let dumps = self.journal(&[
            &since,
            &until,
            "--all",
            "--output=json",
            "--output-fields=COREDUMP_PID,COREDUMP_COMM,COREDUMP_SIGNAL_NAME,MESSAGE",
            "SYSLOG_IDENTIFIER=systemd-coredump",
        ]);
        let dumps = dumps.unwrap_or_default();
        dumps.lines().filter_map(Dump::read).collect()
    }

    fn ending(&self, alive: u64, lost: &mut Crash) -> &'static str {
        if boot().as_deref() != Some(self.boot.as_str()) {
            let Some(tail) = self.journal(&["--lines=200", "--output=short-unix"]) else {
                return "not_in_journal";
            };
            let last = tail
                .lines()
                .last()
                .and_then(|line| line.split('.').next()?.parse::<u64>().ok())
                .unwrap_or(0);
            if last <= alive + SLACK {
                return if SHUTDOWN.iter().any(|sign| tail.contains(sign)) {
                    "computer_shut_down"
                } else {
                    "computer_stopped"
                };
            }
        }
        let dumps = self.dumps(alive);
        if let Some(dump) = dumps.iter().find(|dump| dump.pid == self.launcher) {
            dump.explain("launcher", lost);
            return "launcher_crashed";
        }
        let logins = self.during(alive, "SYSLOG_IDENTIFIER=systemd-logind");
        if logins.is_some_and(|text| text.contains("logged out")) {
            let ended = dumps
                .iter()
                .filter_map(|dump| Some((dump.desktop()?, dump)))
                .min_by_key(|(rank, _)| *rank);
            if let Some((rank, dump)) = ended {
                dump.explain(DESKTOPS[rank], lost);
            }
            return "desktop_session_ended";
        }
        "launcher_ended"
    }
}

fn explain(trace: &Trace, told: &[Message], alive: u64, report: &mut Stability) -> Result<()> {
    let mut lost = Crash {
        kind: Kind::Interrupted,
        stage: Stage::Running,
        ..Crash::default()
    };
    if let Some(kernel) = trace.during(alive, "_TRANSPORT=kernel") {
        let mut log = tempfile::NamedTempFile::new_in(home())?;
        log.write_all(kernel.as_bytes())?;
        let gpus = pengvin_core::gpu::gpus();
        let bus = Bus::of(&gpus);
        let title = Some(trace.title);
        let same_boot = boot().as_deref() == Some(trace.boot.as_str());
        let dump = same_boot
            .then(|| gpus.iter().map(|gpu| gpu.sysfs.join("devcoredump/data")))
            .and_then(|mut dumps| dumps.find(|dump| dump.exists()));
        let facts = record::scan_kernel(Some(log.path()), title, &gpus);
        if same_boot && facts.compute_dead {
            run::hung::compute_lost();
        }
        let found = gpu::collect(&gpu::Evidence {
            said: told,
            kernel_log: Some(log.path()),
            log: None,
            kernel: &facts,
            dump: dump.as_deref(),
            title_pid: title,
            gpus: &gpus,
            bus: bus.as_ref(),
        });
        report.gpu = found.fault.map(|mut fault| {
            fault.memory.pressure = None;
            fault
        });
        let killed = Exit::Signal(libc::SIGKILL);
        let device_lost = told
            .iter()
            .any(|message| matches!(message, Message::DeviceLost { .. }));
        if record::outcome(killed, false, device_lost, &facts, None) == run::Outcome::DeviceLost {
            if !facts.out_of_memory {
                run::hung::lost();
            }
            report.outcome = Outcome::DeviceLost;
            session::add_notes(report, found.stood);
            return Ok(());
        }
        if trace.killed_for_memory(alive, &kernel) {
            report.outcome = Outcome::Killed;
            report.signal = Some(libc::SIGKILL);
            lost.kind = Kind::OutOfMemory;
            lost.signature = crash::signature(lost.kind, "", &[]);
            lost.memory = Some(Memory {
                oom_kills: 1,
                ..Memory::default()
            });
            report.crash = Some(lost);
            return Ok(());
        }
        let signs = DISPLAY_SIGNS
            .into_iter()
            .filter(|sign| kernel.contains(sign));
        lost.related = signs.map(str::to_owned).collect();
    }
    let ending = trace.ending(alive, &mut lost);
    ending.clone_into(&mut lost.subsystem);
    report.crash = Some(lost);
    Ok(())
}

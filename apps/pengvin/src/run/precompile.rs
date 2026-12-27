use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use pengvin_gpu::d3d12x::precompile::Left;
use serde::{Deserialize, Serialize};

use super::channel::Message;
use super::child;
use super::failure::Failure;
use super::plan::{GameDir, Stamp, Steps};
use super::report::{Event, Phase, Reporter, Stage};
use super::spec::{Spec, Unit};
use crate::settings::{Precompile, Settings};

const LAUNCHES: u32 = 64;

#[derive(Serialize, Deserialize)]
pub struct StepHandoff {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruments: Option<pengvin_core::measurement::Instruments>,
    pub settings: Settings,
    pub decided: crate::settings::Decided,
    pub game: GameDir,
    pub stamp: Stamp,
    pub memory_mib: u64,
    pub work: Work,
}

#[derive(Serialize, Deserialize)]
pub enum Work {
    Inspect {
        smart: bool,
    },
    Probe {
        compute: Option<u32>,
    },
    Pass {
        first_uses: bool,
        smart: bool,
        #[serde(default)]
        beside: bool,
        died: Option<i32>,
    },
    Alone {
        which: String,
        spirv: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Passed {
    Done,
    Failed,
    Interrupted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    FirstUses,
    All,
}

fn inspect(steps: &Steps, smart: bool) -> Left {
    let spec = step_spec(steps, None, Work::Inspect { smart });
    let quiet = Reporter::to(|_| {});
    let checked = child::run(&spec, &quiet, None).ok().flatten();
    checked
        .and_then(|ran| {
            ran.said.into_iter().find_map(|m| match m {
                Message::Coverage { first, all, poisoned } => Some(Left {
                    first_uses: first,
                    all,
                    poisoned,
                }),
                _ => None,
            })
        })
        .unwrap_or(Left {
            first_uses: true,
            all: true,
            poisoned: None,
        })
}

pub fn ready(steps: &Steps, wanted: Precompile) -> bool {
    let left = inspect(steps, wanted == Precompile::Smart);
    !left.first_uses
        && match wanted {
            Precompile::Off => false,
            Precompile::Smart | Precompile::First => true,
            Precompile::All => !left.all,
        }
}

fn choose(wanted: Precompile, left: &Left, reporter: &Reporter) -> Option<Pass> {
    match wanted {
        Precompile::Off => {
            if left.first_uses {
                reporter.note(
                    "shaders: loading can pause for minutes while new shaders build; \
                     \"Previously used shaders\" (--precompile first) builds them before launch.",
                );
            }
            None
        }
        Precompile::All if left.all => Some(Pass::All),
        Precompile::Smart | Precompile::First | Precompile::All if left.first_uses => Some(Pass::FirstUses),
        Precompile::Smart | Precompile::First | Precompile::All => None,
    }
}

pub fn step_spec(steps: &Steps, unit: Option<String>, work: Work) -> Spec<StepHandoff> {
    Spec {
        unit: unit.filter(|_| steps.scoped).map(|name| Unit {
            name,
            memory_mib: steps.memory_mib,
            cpu_weight: None,
            swap: steps.settings.run.swap_max,
            stop_within_s: None,
            yields: matches!(work, Work::Pass { beside: true, .. }),
        }),
        exe: steps.exe.clone(),
        command: "step",
        env: steps.env.clone(),
        handoff: StepHandoff {
            instruments: crate::benchmark::cli::instruments(true),
            settings: steps.settings.clone(),
            decided: steps.decided.clone(),
            game: steps.game.clone(),
            stamp: steps.stamp.clone(),
            memory_mib: steps.memory_mib,
            work,
        },
        channel: true,
        inherit: Vec::new(),
        tail: Vec::new(),
    }
}

fn has_display() -> bool {
    ["WAYLAND_DISPLAY", "DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

struct ProgressWindow<'a> {
    subscription: Option<super::report::ShadersSubscription<'a>>,
    child: Option<Child>,
    writer: Option<std::thread::JoinHandle<()>>,
}

impl<'a> ProgressWindow<'a> {
    fn open(steps: &Steps, reporter: &'a Reporter) -> Option<Self> {
        let mut cmd = Command::new(&steps.exe);
        cmd.arg("shaders-progress");
        for var in [
            "LD_PRELOAD",
            "VK_INSTANCE_LAYERS",
            "VK_LOADER_LAYERS_ENABLE",
            "MANGOHUD",
        ] {
            cmd.env_remove(var);
        }
        Self::open_command(cmd, reporter)
    }

    fn open_command(mut cmd: Command, reporter: &'a Reporter) -> Option<Self> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        };
        let (tx, rx) = mpsc::channel::<super::channel::Progress>();
        let Ok(writer) = std::thread::Builder::new()
            .name("shaders-progress-pipe".to_owned())
            .spawn(move || {
                while let Ok(progress) = rx.recv() {
                    let Ok(mut line) = serde_json::to_vec(&progress) else {
                        continue;
                    };
                    line.push(b'\n');
                    if stdin.write_all(&line).is_err() || stdin.flush().is_err() {
                        break;
                    }
                }
            })
        else {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        };
        let subscription = reporter.subscribe_shaders(tx);
        Some(Self {
            subscription: Some(subscription),
            child: Some(child),
            writer: Some(writer),
        })
    }
}

impl Drop for ProgressWindow<'_> {
    fn drop(&mut self) {
        // Drop the subscription first so the mpsc Sender closes and the writer exits on EOF.
        drop(self.subscription.take());
        if let Some(mut child) = self.child.take() {
            let deadline = Instant::now() + Duration::from_secs(1);
            while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

fn preparation_lock(steps: &Steps, stopped: impl Fn() -> bool) -> std::io::Result<File> {
    let dir = steps.settings.paths.cache.join("shaders");
    std::fs::create_dir_all(&dir)?;
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("preparation.lock"))?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
            Err(std::fs::TryLockError::WouldBlock) if stopped() => {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Err(std::fs::TryLockError::WouldBlock) => std::thread::park_timeout(Duration::from_millis(150)),
        }
    }
}

pub fn pass(
    steps: &Steps,
    wanted: Precompile,
    unit: Option<&str>,
    reporter: &Reporter,
    log: Option<&File>,
    show_window: bool,
) -> Result<Passed, Failure> {
    pass_left(steps, wanted, unit, reporter, log, show_window).map(|(passed, _)| passed)
}

pub fn pass_left(
    steps: &Steps,
    wanted: Precompile,
    unit: Option<&str>,
    reporter: &Reporter,
    log: Option<&File>,
    show_window: bool,
) -> Result<(Passed, bool), Failure> {
    let _lease = if wanted == Precompile::Off {
        None
    } else {
        match preparation_lock(steps, child::stopped) {
            Ok(lock) => Some(lock),
            Err(_) if child::stopped() => return Ok((Passed::Interrupted, true)),
            Err(why) => {
                reporter.note(&format!("shaders: cannot reserve the preparation journal: {why}"));
                return Ok((Passed::Failed, true));
            }
        }
    };
    let left = inspect(steps, wanted == Precompile::Smart);
    let Some(chosen) = choose(wanted, &left, reporter) else {
        if let Some(poisoned) = &left.poisoned {
            reporter.note(poisoned);
        }
        return Ok((Passed::Done, left.all));
    };
    let _window = (show_window && reporter.allows_progress_window() && has_display())
        .then(|| ProgressWindow::open(steps, reporter))
        .flatten();
    reporter.event(Event::Phase {
        phase: Phase::Shaders,
        state: Stage::Started,
        code: None,
    });
    let passed = launched(
        steps,
        unit,
        reporter,
        |died| Work::Pass {
            first_uses: chosen == Pass::FirstUses,
            smart: wanted == Precompile::Smart,
            beside: false,
            died,
        },
        |spec| child::run(spec, reporter, log),
    )?;
    match passed {
        Passed::Done => {}
        Passed::Failed => reporter.note("shaders: precompiling stopped; what it did not reach compiles in game"),
        Passed::Interrupted => {
            reporter.note("shaders: precompiling interrupted; what it did not reach compiles in game");
        }
    }
    reporter.event(Event::Phase {
        phase: Phase::Shaders,
        state: Stage::Finished,
        code: (passed == Passed::Failed).then_some(1),
    });
    Ok((passed, left.all && chosen != Pass::All))
}

fn launched(
    steps: &Steps,
    unit: Option<&str>,
    reporter: &Reporter,
    work: impl Fn(Option<i32>) -> Work,
    run: impl Fn(&Spec<StepHandoff>) -> Result<Option<child::Ran>, Failure>,
) -> Result<Passed, Failure> {
    let mut died = None;
    let mut launches = 0;
    let passed = loop {
        let work = work(died.take());
        let beside = matches!(work, Work::Pass { beside: true, .. });
        let spec = step_spec(steps, unit.map(|unit| format!("{unit}-{launches}")), work);
        launches += 1;
        let Some(ran) = run(&spec)? else {
            break Passed::Interrupted;
        };
        let last = ran.said.into_iter().rev().find(|message| {
            matches!(message, Message::Checkpoint | Message::Finished | Message::Failed { .. })
        });
        match last {
            _ if child::stopped() || ran.stop.is_some() => break Passed::Interrupted,
            Some(Message::Finished) => break Passed::Done,
            Some(Message::Failed { why }) => {
                reporter.note(&format!("shaders: {why}"));
                break Passed::Failed;
            }
            _ if launches >= LAUNCHES => break Passed::Failed,
            Some(Message::Checkpoint) => {}
            _ if beside && ran.exit == child::Exit::Signal(libc::SIGKILL) => break Passed::Failed,
            _ => {
                reporter.note(&format!(
                    "shaders: the precompile step died (exit {}); it goes on without what it was compiling",
                    ran.exit.code()
                ));
                died = Some(ran.exit.code());
            }
        }
    };
    Ok(passed)
}

const BESIDE_MIB: u64 = 4096;
const BESIDE_SPARE_MIB: u64 = 3072;
const TITLE_MIB: u64 = 17 << 10;
const TITLE_STARTS: Duration = Duration::from_secs(60);

pub struct Over<'a>(pub &'a AtomicBool);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub fn fits_beside() -> bool {
    super::plan::available_ram_mib() >= TITLE_MIB + BESIDE_MIB + BESIDE_SPARE_MIB
}

pub fn beside(steps: &Steps, unit: &str, log: &File, over: &AtomicBool) {
    let stopped = || over.load(Ordering::Relaxed) || child::stopped();
    let started = Instant::now();
    while started.elapsed() < TITLE_STARTS || super::plan::available_ram_mib() < BESIDE_MIB + BESIDE_SPARE_MIB {
        if stopped() {
            return;
        }
        std::thread::park_timeout(Duration::from_millis(250));
    }
    let Ok(_lease) = preparation_lock(steps, stopped) else { return };
    let steps = Steps { memory_mib: BESIDE_MIB, settings: without_swap(&steps.settings), ..steps.clone() };
    let quiet = Reporter::to(|_| {});
    let stop = || stopped().then_some(child::Stop::Cancelled);
    let passed = launched(
        &steps,
        Some(unit),
        &quiet,
        |died| Work::Pass { first_uses: false, smart: false, beside: true, died },
        |spec| child::supervised(spec, &quiet, Some(log), child::Supervision { spawned: &|_| {}, heard: &|_, _| {}, stop: &stop }),
    );
    let said = match passed {
        Ok(Passed::Done) => "shaders: every shader is prepared".to_owned(),
        Ok(Passed::Interrupted) => "shaders: the next run goes on preparing what is left".to_owned(),
        Ok(Passed::Failed) => "shaders: preparing while the title runs stopped; the next run tries again".to_owned(),
        Err(why) => format!("shaders: preparing while the title runs failed: {}", why.message()),
    };
    let _ = writeln!(&mut &*log, "{said}");
}

fn without_swap(settings: &Settings) -> Settings {
    let mut settings = settings.clone();
    settings.run.swap_max = crate::settings::Memory::from_mib(0);
    settings
}

mod bench;
pub mod bus;
pub mod channel;
pub mod child;
pub mod clock;
pub mod console;
pub mod driver;
pub mod failure;
pub mod hung;
pub mod lock;
mod nvidia_cache;
pub mod plan;
pub mod precompile;
pub mod record;
pub mod nouveau;
pub(crate) mod recording;
pub(crate) mod report;
pub(crate) mod restart;
pub(crate) mod scene;
pub(crate) mod session;
pub(crate) mod spec;
mod vkbasalt;

use std::fs::File;
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::process::ExitCode;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::settings::{Flag, Precompile, Settings, SettingsLayer};
use bench::{Bench, Benched};
use channel::Message;
use failure::{At, Failure};
use plan::Plan;
use precompile::{Passed, Work};
use recording::{Recording, Sampling};
use restart::After;
use scene::Scened;
pub use report::{Event, Outcome, Phase, Reporter, Said, Stage};
pub use session::{Asked, Session};
use spec::{Spec, Unit};

#[derive(clap::Args)]
pub struct Layers {
    /// A [profile.NAME] of the config file, applied over the rest of it. Without one, `pengvin run` takes the
    /// profile last picked in the launcher; `default` names none.
    #[arg(short, long, value_name = "NAME")]
    profile: Option<String>,
    /// Override any config key for this run, like display.output=1920x1080.
    #[arg(long = "set", value_name = "KEY=VALUE")]
    sets: Vec<String>,
    /// Another config file than ~/.config/PengVIn/config.toml.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
}

impl Layers {
    pub fn asked(&self, mut flags: Vec<Flag>) -> Result<Asked, Failure> {
        for pair in &self.sets {
            flags.push(Flag::set(pair)?);
        }
        Ok(Asked {
            file: self.config.clone(),
            // `--profile default` names the top of the file, the profile the launcher calls default.
            profile: self.profile.clone().filter(|name| name != "default"),
            flags,
        })
    }
}

/// The profile for a run: the one named, else (for a plain run of the usual config file, not a benchmark) the one
/// last picked in the launcher, so a run here plays the same saves as Play there.
fn chosen(named: Option<&str>, own_config: bool, benched: bool, last: impl FnOnce() -> Option<String>) -> Option<String> {
    match named {
        Some("default") => None,
        Some(name) => Some(name.to_owned()),
        None if own_config || benched => None,
        None => last(),
    }
}

#[cfg(not(feature = "launcher"))]
fn last_picked() -> Option<String> {
    None
}

#[cfg(feature = "launcher")]
fn last_picked() -> Option<String> {
    let name = crate::gui::preferences::Preferences::load().ok()?.profile()?;
    crate::settings::resolve(None, Some(&name), &[]).ok()?;
    eprintln!("pengvin: profile {name}, last picked in the launcher (--profile default for none)");
    Some(name)
}

#[derive(clap::Args)]
pub struct Config {
    #[command(flatten)]
    layers: Layers,
    /// The folder with the title's files, for this run.
    #[arg(long, value_name = "DIR")]
    game: Option<PathBuf>,
}

impl Config {
    pub(crate) fn measurement() -> Self {
        Self {
            layers: Layers {
                profile: None,
                sets: vec![],
                config: Some("/config.toml".into()),
            },
            game: None,
        }
    }

    pub fn asked(
        &self,
        bench: Option<Bench>,
        precompile: Option<Precompile>,
    ) -> Result<Asked, Failure> {
        let mut flags: Vec<Flag> = bench.map(Bench::flag).into_iter().collect();
        if let Some(game) = &self.game {
            let layer = SettingsLayer {
                game: Some(Some(pengvin_core::paths::Place::new(game))),
                ..SettingsLayer::default()
            };
            flags.push(Flag::new("--game", layer));
        }
        if let Some(precompile) = precompile {
            let mut layer = SettingsLayer::default();
            layer.run.precompile = Some(precompile);
            flags.push(Flag::new("--precompile", layer));
        }
        self.layers.asked(flags)
    }
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Capture {
    Normal,
    Full,
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    config: Config,
    /// Which shaders compile before the title starts.
    #[arg(long, value_enum, value_name = "WHICH")]
    precompile: Option<Precompile>,
    /// A frame-rate run: the title takes itself from its menu along a fixed route, muted, with
    /// every shader compiled first, and closes when the route ends. Its settings lie under the
    /// other flags, which still change them.
    #[arg(long, value_enum, value_name = "ROUTE", conflicts_with = "scene")]
    bench: Option<Bench>,
    /// A scene run: the title takes itself from its menu into the world, runs the scene's steps (go to a
    /// place, set the clock and the weather, wait, take named shots) and closes after the last. SCENE is a
    /// file or built-in:downtown; config/scenes/downtown.txt has the grammar. The shots are written to
    /// the run's own folder beside its log, and the run fails unless every step ran.
    #[arg(long, value_name = "SCENE", value_parser = scene::parse)]
    scene: Option<pengvin_runtime::route::Text<pengvin_runtime::route::Scenes>>,
    /// Show the resolved config, where each value came from and the command, and run nothing.
    #[arg(long)]
    dry_run: bool,
    /// Events as one JSON object per line on stdout; the title's output goes to the log only.
    #[arg(long)]
    json: bool,
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "normal", help = "Record a profile. =full adds hardware counters and alternates stamped and bare frames; deep frames disturb timing.")]
    profiling: Option<Capture>,
    #[arg(long, help = "Keep 60 seconds of performance history. Shift+F3 captures another 30 seconds.")]
    light: bool,
    /// Arguments for the title, after `--`.
    #[arg(last = true)]
    title_args: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub struct TitleHandoff {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<crate::diagnostics::Handoff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruments: Option<pengvin_core::measurement::Instruments>,
    #[serde(default)]
    pub allocations: bool,
    #[serde(default)]
    pub study_gpu: bool,
    #[serde(default)]
    pub measurement: bool,
    #[serde(default)]
    pub trail: bool,
    #[serde(default)]
    pub compute: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lap: Option<pengvin_core::cuts::lap::Lap>,
    pub settings: Settings,
    pub decided: crate::settings::Decided,
    /// Where the in-game menu writes a change to a setting it shares with the config.
    pub written: crate::settings::Written,
    pub exe: PathBuf,
    #[serde(default)]
    pub profile: Option<String>,
    pub probes: Option<RawFd>,
    #[serde(default)]
    pub(crate) benchmark: Option<session::TitleBenchmark>,
}

pub(crate) fn refused(reporter: &Reporter, failures: &[Failure]) -> ExitCode {
    reporter.refused(failures);
    ExitCode::from(failures.first().map_or(1, Failure::code))
}

pub(crate) fn title_spec(plan: &Plan, resolved: &crate::settings::Resolved, title_args: &[String], probes: Option<RawFd>) -> Spec<TitleHandoff> {
    Spec {
        unit: plan.scope.then(|| Unit {
            name: format!("pengvin-title-{}", std::process::id()),
            memory_mib: plan.memory_max_mib,
            cpu_weight: pengvin_linux::cpu::title_weight(),
            swap: plan.settings.run.swap_max,
            stop_within_s: None,
        }),
        exe: plan.exe.clone(),
        command: "title",
        env: plan.title_env(),
        handoff: TitleHandoff {
            diagnostics: None,
            instruments: crate::benchmark::cli::instruments(false),
            allocations: false,
            study_gpu: false,
            measurement: false,
            trail: false,
            compute: vec![],
            lap: None,
            settings: plan.settings.clone(),
            decided: plan.decided.clone(),
            written: resolved.written(),
            exe: plan.game.exe(),
            profile: resolved.profile.clone(),
            probes,
            benchmark: None,
        },
        channel: true,
        inherit: probes.into_iter().collect(),
        tail: title_args.to_vec(),
    }
}

pub(crate) fn benchmark_profile(
    plan: &Plan,
    child: &mut TitleHandoff,
) -> Result<tempfile::TempDir, Failure> {
    let temp = tempfile::Builder::new()
        .prefix("pengvin-benchmark-")
        .tempdir()
        .at("benchmark saves")?;
    let game = plan.game.path();
    #[cfg(feature = "launcher")]
    let save = pengvin_experiments::BenchmarkSave::local();
    #[cfg(feature = "launcher")]
    let shared = save.as_ref().map(|save| save.blobs());
    #[cfg(not(feature = "launcher"))]
    let shared = None;
    let local;
    let story = match shared {
        Some(story) => story,
        None => {
            local = pengvin_hle::modules::benchmark_autosave(game, &plan.settings.paths.saves)
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        Failure::Config(
                            "Rush hour needs a story autosave or the benchmark save.".into(),
                        )
                    } else {
                        Failure::Config(format!("Could not read the story autosave: {e}"))
                    }
                })?;
            (local.0.as_slice(), local.1.as_slice())
        }
    };
    pengvin_hle::modules::install_experiment_profile(game, temp.path(), Some(story))
        .at("benchmark profile")?;
    child.settings.paths.saves = pengvin_core::paths::Place::new(temp.path());
    Ok(temp)
}

#[derive(Default)]
struct Wanted<'a> {
    evidence: bool,
    allocations: bool,
    study_gpu: bool,
    compute: Vec<u32>,
    title_args: &'a [String],
    profiling: bool,
    bench: Option<Bench>,
    scene: Option<pengvin_runtime::route::Text<pengvin_runtime::route::Scenes>>,
}

pub(crate) fn emit(event: pengvin_core::measurement::Event<&pengvin_gpu::light::Batch>) {
    println!("{}",serde_json::to_string(&event).expect("measurement event"));
}

pub(crate) fn measure(
    route: pengvin_core::measurement::Route,
    precompile: Precompile,
    allocations: bool,
    study_gpu: bool,
    compute: Vec<u32>,
) -> anyhow::Result<ExitCode> {
    use pengvin_core::measurement::Route;
    let (bench, scene) = match route {
        Route::Tour | Route::Visual => (None, Some(scene::measurement()?)),
        Route::RushHour => (Some(Bench::RushHour), None),
        Route::Downtown => (Some(Bench::Downtown), None),
        Route::Stability => (Some(Bench::Stability), None),
        Route::Spin => (Some(Bench::Spin), None),
        Route::Aim => (Some(Bench::Aim), None),
        Route::Flight => (Some(Bench::Flight), None),
    };
    let reporter = Reporter::new(true);
    let mut asked = Config::measurement()
        .asked(bench, Some(precompile))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if let Some(mute) = crate::benchmark::cli::instruments(false).and_then(|i| i.audio_mute) {
        let mut audio = SettingsLayer::default();
        audio.audio.mute = Some(mute);
        asked.flags.push(Flag::new("audio.mute", audio));
    }
    if let Some(scene) = &scene {
        asked.flags.insert(0, scene::flag(scene));
    }
    let mut layer = SettingsLayer::default();
    layer.run.performance_history = Some(true);
    layer.title.mods = Some(None);
    asked.flags.insert(0, Flag::new("measurement", layer));
    Ok(started(
        &asked,
        "pengvin measure",
        &Wanted {
            evidence: true,
            allocations,
            study_gpu,
            compute,
            title_args: &[],
            profiling: false,
            bench,
            scene,
        },
        &reporter,
    ))
}

pub fn run(args: Args) -> ExitCode {
    let reporter = Reporter::new(args.json);
    let mut asked = match args.config.asked(args.bench, args.precompile) {
        Ok(asked) => asked,
        Err(failure) => return refused(&reporter, &[failure]),
    };
    let layers = &args.config.layers;
    asked.profile = chosen(layers.profile.as_deref(), layers.config.is_some(), args.bench.is_some(), last_picked);
    if let Some(scene) = &args.scene {
        // First, so that --set and the rest still change what it sets.
        asked.flags.insert(0, scene::flag(scene));
    }
    if args.light {
        let mut layer = SettingsLayer::default();
        layer.run.performance_history = Some(true);
        asked.flags.insert(0, Flag::new("--light", layer));
    }
    let profiling = args.profiling.is_some();
    if matches!(args.profiling, Some(Capture::Full)) {
        let mut layer = SettingsLayer::default();
        layer.profiling.ops = Some(true);
        layer.profiling.stack_bytes = Some(crate::settings::StackBytes::new(32768).unwrap());
        layer.profiling.deep_every = Some(240);
        layer.profiling.bare_every = Some(60);
        asked.flags.insert(0, Flag::new("--profiling=full", layer));
    }
    if profiling && let Err(failure) = recording::probed() {
        return refused(&reporter, &[failure]);
    }
    if args.dry_run {
        return dry_run(&asked, &args.title_args, args.json, profiling);
    }
    let wanted = Wanted {
        evidence: false,
        allocations: false,
        study_gpu: false,
        compute: Vec::new(),
        title_args: &args.title_args,
        profiling,
        bench: args.bench,
        scene: args.scene.clone(),
    };
    started(&asked, "pengvin run", &wanted, &reporter)
}

/// The launcher's Play: its config file, profile and one-run flags, on the picked card.
pub fn play(mut asked: Asked, gpu: Option<(u32, u32)>, reporter: &Reporter) -> ExitCode {
    if let Some(card) = gpu {
        match gpu_flag(card) {
            Ok(flag) => asked.flags.push(flag),
            Err(failure) => return refused(reporter, &[failure]),
        }
    }
    started(&asked, "pengvin gui", &Wanted::default(), reporter)
}

pub(crate) fn gpu_flag((vendor, device): (u32, u32)) -> Result<Flag, Failure> {
    Flag::set(&format!("driver.gpu={vendor:04x}:{device:04x}"))
}

fn started(asked: &Asked, command: &str, wanted: &Wanted<'_>, reporter: &Reporter) -> ExitCode {
    let play = !wanted.evidence && wanted.bench.is_none() && wanted.scene.is_none();
    let mut step = pengvin_core::diagnostics::StartupStep::Settings;
    let opened = if wanted.evidence {
        Session::measurement(asked)
    } else {
        Session::opening(asked, command, session::Setup::Gameplay(reporter), &mut step)
    };
    let code = match opened {
        Ok(mut session) => {
            let mut launcher = restart::Launcher::default();
            loop {
                match played(&session, wanted, reporter, &mut launcher) {
                    Ok(After::End(code)) => break code,
                    Err(failure) => break refused(reporter, &[failure]),
                    Ok(After::Restart) => {}
                }
                session = match session.reopen(asked, command, reporter) {
                    Ok(session) => session,
                    Err(failures) => break refused(reporter, &failures),
                };
            }
        }
        Err(failures) => {
            if play && let Some(first) = failures.first() {
                crate::diagnostics::Recorder::refused(first, step);
            }
            refused(reporter, &failures)
        }
    };
    if play && command == "pengvin run" {
        crate::diagnostics::deliver_after_exit();
    }
    code
}

fn told<T>(recorder: &mut Option<crate::diagnostics::Recorder>, result: Result<T, Failure>) -> Result<T, Failure> {
    if let (Some(recorder), Err(failure)) = (recorder, &result) {
        recorder.failed(failure);
    }
    result
}

fn last_words(log: &std::path::Path) -> Option<String> {
    let text = std::fs::read(log).ok()?;
    let text = String::from_utf8_lossy(&text);
    let line = text.lines().rev().map(str::trim).find(|line| !line.is_empty() && !line.starts_with("PengVIn "))?;
    Some(line.to_owned())
}

fn played(
    session: &Session,
    wanted: &Wanted<'_>,
    reporter: &Reporter,
    launcher: &mut restart::Launcher,
) -> Result<After, Failure> {
    let (title_args, profiling) = (wanted.title_args, wanted.profiling);
    let plan = &session.plan;
    crate::benchmark::cli::configuration(&plan.settings, &plan.decided);
    let profile = session.resolved.profile.as_deref();
    let started = clock::now();
    let run = launcher.run_id(started);
    let logs = &plan.settings.paths.logs;
    let log_path = logs.join(format!("{run}.log"));
    let log = File::create(&log_path).at(log_path.display())?;
    if let Some(link) = plan.bus.as_ref().and_then(|bus| bus.link.as_ref()) {
        use std::io::Write;
        let _ = writeln!(&log, "pcie           {}", link.summary());
    }
    for note in &plan.notes {
        if let plan::Note::Files(_, text) = note {
            use std::io::Write;
            let _ = writeln!(&log, "{text}");
        }
    }
    record::link(&log_path, "last.log");
    reporter.event(Event::Started {
        run: run.clone(),
        profile: profile.map(str::to_owned),
        log: log_path.clone(),
    });
    reporter.log_build(&log);
    for note in &plan.notes {
        reporter.note(note.message());
    }
    if profiling {
        for note in recording::notes(plan, Sampling::Throughout) {
            reporter.note(&note);
        }
    }
    let mut diagnostics = if !wanted.evidence && wanted.bench.is_none() && wanted.scene.is_none() {
        crate::diagnostics::Recorder::start(session)
    } else {
        None
    };
    let _awake = record::keep_gpus_awake(&plan.gpus);
    let steps = plan.steps();
    let unit = format!("pengvin-shaders-{}", std::process::id());
    let preparing = diagnostics.as_ref().map(|_| std::time::Instant::now());
    let passed = precompile::pass(&steps, plan.settings.run.precompile, Some(&unit), reporter, Some(&log), true);
    if let (Some(recorder), Some(start)) = (&mut diagnostics, preparing) {
        recorder.shaders_done(start);
    }
    if told(&mut diagnostics, passed)? == Passed::Interrupted {
        return Ok(After::End(ExitCode::from(130)));
    }

    // Only ordinary play (including a scripted hold) can restart.
    let counts = wanted.bench.is_none() && wanted.scene.is_none();
    let instance = (counts && !wanted.evidence)
        .then(|| launcher.reserve(plan.game.path(), &plan.settings.paths.saves))
        .transpose();
    let instance = told(&mut diagnostics, instance)?;
    let dump_path = logs.join(format!("{run}.gpu.dump"));
    let mut dumps = record::GpuDumps::default();
    dumps.collect(&plan.gpus, &dump_path, true, |message| reporter.note(message));
    let recording = Recording::start(plan, &logs.join(format!("{run}.pvprof")), &run, profile, profiling.then_some(Sampling::Throughout), reporter);
    let mut spec = title_spec(plan, &session.resolved, title_args, recording.probes());
    spec.inherit.extend(instance);
    let _saves = (wanted.bench == Some(Bench::RushHour) && !wanted.evidence)
        .then(|| benchmark_profile(plan, &mut spec.handoff))
        .transpose()?;
    spec.handoff.allocations = wanted.allocations;
    spec.handoff.study_gpu = wanted.study_gpu;
    spec.handoff.measurement = wanted.evidence;
    spec.handoff.trail = counts && !wanted.evidence && hung::lately();
    spec.handoff.compute = wanted.compute.clone();
    let shots = wanted.scene.as_ref().map(|_| {
        let script = &mut spec.handoff.settings.dev.script;
        let root = script.shots.clone().map_or_else(|| logs.to_path_buf(), PathBuf::from);
        let shots = root.join(format!("{run}.shots"));
        script.shots = Some(pengvin_core::paths::Place::new(&shots));
        shots
    });
    // Only the PengVIn page and its landing shortcut can ask for a run in play.
    let in_game_benchmark = plan.settings.title.menu;
    let benchmark = match in_game_benchmark.then(|| session.interactive_benchmark(reporter)) {
        Some(Ok(benchmark)) => {
            benchmark.wire(&mut spec);
            Some(benchmark)
        }
        Some(Err(failure)) => {
            reporter.note(&format!("In-game benchmarking unavailable: {}", failure.message()));
            spec.handoff.settings.dev.script.benchmark_session = None;
            None
        }
        None => None,
    };
    if let Some(recorder) = &mut diagnostics {
        recorder.arm(&mut spec, plan);
    }
    let title_pid = std::sync::atomic::AtomicU32::new(0);
    let counting = std::sync::Mutex::new(None);
    let history = std::sync::Mutex::new(crate::light::History::new(&run, plan.settings.run.performance_history));
    let result = child::watched_with_messages(
        &spec,
        reporter,
        Some(&log),
        &|pid| {
            if let Ok(pid) = u32::try_from(pid) {
                title_pid.store(pid, std::sync::atomic::Ordering::Relaxed);
            }
            reporter.event(Event::Phase {
                phase: Phase::Title,
                state: Stage::Started,
                code: None,
            });
            if let Some(recorder) = &diagnostics {
                recorder.spawned(pid);
            }
            recording.watch(pid);
            if counts {
                *counting.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(crate::playtime::Counting::start(profile.map(str::to_owned)));
            }
        },
        &|message, lost| {
            if let Some(recorder) = &diagnostics {
                recorder.heard(message, &plan.gpus);
            }
            if let Message::RouteMarker { at_us } = message && wanted.evidence {
                emit(pengvin_core::measurement::Event::RouteMarker { at_us: *at_us });
            } else if let Message::View(view) = message && wanted.evidence {
                emit(pengvin_core::measurement::Event::View(*view));
            } else if let Message::RouteProgress { permille } = message && wanted.evidence {
                emit(pengvin_core::measurement::Event::RouteProgress { permille: *permille });
            } else if let Message::Dwell { entering, at_us } = message && wanted.evidence {
                emit(pengvin_core::measurement::Event::Dwell { entering: *entering, at_us: *at_us });
            } else if let Message::Dispatches { rows, paths } = message
                && wanted.evidence
            {
                emit(pengvin_core::measurement::Event::Dispatches {
                    rows: rows.clone(),
                    paths: paths.clone(),
                });
            } else if let Message::Performance { batch } = message {
                if wanted.evidence {
                    emit(pengvin_core::measurement::Event::Samples { batch });
                }
                history.lock().unwrap_or_else(|e| e.into_inner()).receive(batch, reporter);
            } else if let Some(benchmark) = &benchmark {
                benchmark.heard(message, lost);
            }
        },
    );
    drop(counting);
    if title_pid.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        if let Some(recorder) = &mut diagnostics {
            recorder.ended(result.as_ref().ok().and_then(Option::as_ref).map(|ran| ran.exit));
        }
        dumps.collect(&plan.gpus, &dump_path, false, |message| reporter.note(message));
    }
    history.into_inner().unwrap_or_else(|e| e.into_inner()).finish(reporter);
    if let Some(benchmark) = benchmark {
        benchmark.finish(&result);
    }
    let Some(ran) = told(&mut diagnostics, result)? else {
        return Ok(After::End(ExitCode::from(130)));
    };
    let exit = ran.exit;
    reporter.event(Event::Phase {
        phase: Phase::Title,
        state: Stage::Finished,
        code: Some(exit.code()),
    });

    let ended = clock::now();
    let dump = dumps.saved.first().map(PathBuf::as_path);
    let title_pid = match title_pid.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        pid => Some(pid),
    };
    let kernel = record::kernel_log(&clock::journal(started), &logs.join(format!("{run}.kernel.log")));
    let kernel_report = record::scan_kernel(kernel.as_deref(), title_pid, &plan.gpus);
    let lost = ran.said.iter().any(|message| matches!(message, Message::DeviceLost { .. }));
    let interrupted = diagnostics.as_ref()
        .and_then(|recorder| recorder.interrupted(exit))
        .unwrap_or_else(child::stopped);
    let outcome = record::outcome(exit, interrupted, lost, &kernel_report, dump);
    let profiled = recording.finish(exit.code(), outcome, reporter);
    let lost_why: Vec<&str> = ran
        .said
        .iter()
        .filter_map(|message| match message {
            Message::DeviceLost { why } => Some(why.as_str()),
            _ => None,
        })
        .collect();
    let rebar_off = plan.bus.as_ref().and_then(bus::Bus::rebar) == Some(false);
    let last_words = (ran.said.is_empty() && !matches!(exit, child::Exit::Code(0) | child::Exit::Signal(_)))
        .then(|| last_words(&log_path))
        .flatten();
    let why = ran.said.iter().find_map(|message| match message {
        Message::Failed { why } => Some(why.as_str()),
        _ => None,
    });
    let why = why.or(last_words.as_deref());
    let ended_for_memory = ran.said.iter().any(|message| matches!(message, Message::OutOfMemory { .. }));
    let cause = if ended_for_memory {
        Some(record::Cause::SystemMemory)
    } else if outcome == Outcome::Failed && ran.said.iter().any(|message| {
        matches!(message, Message::StartupError { step: pengvin_core::diagnostics::StartupStep::Display })
    }) {
        Some(record::Cause::Display(plan.settings.display.window_system))
    } else if matches!(outcome, Outcome::Failed | Outcome::Killed)
        && let Some((file, fault)) = ran.said.iter().rev().find_map(|message| match message {
            Message::FileFault { file, fault } => Some((file.clone(), *fault)),
            _ => None,
        })
    {
        Some(record::Cause::TitleFile { file, fault })
    } else if matches!(outcome, Outcome::Failed | Outcome::Killed)
        && let Some(most) = ran.said.iter().find_map(|message| match message {
            Message::MapLimit { most } => Some(*most),
            _ => None,
        })
    {
        Some(record::Cause::MapLimit { most })
    } else {
        record::cause(outcome, &kernel_report, &lost_why, rebar_off)
    };
    if outcome == Outcome::DeviceLost && cause.is_none() && !wanted.evidence {
        hung::lost();
    }
    if let Some(recorder) = diagnostics {
        recorder.finish(exit, outcome, why, &crate::diagnostics::gpu::Evidence {
            said: &ran.said,
            kernel_log: kernel.as_deref(),
            kernel: &kernel_report,
            dump: dump.as_deref(),
            title_pid,
            gpus: &plan.gpus,
            bus: plan.bus.as_ref(),
        });
    }
    let xids = kernel_report.xids;
    let benched = wanted.bench.map(|bench| Benched::new(bench, &ran.said));
    let scened = wanted.scene.as_ref().zip(shots.as_deref()).map(|(scene, shots)| Scened::new(scene, &ran.said, shots));
    let record_path = logs.join(format!("{run}.json"));
    let record = json!({
        "run": run,
        "profile": profile,
        "started": clock::iso(started),
        "ended": clock::iso(ended),
        "exit_code": exit.code(),
        "outcome": outcome,
        "cause": cause,
        "commit": crate::revision::SHORT,
        "exe": plan.exe,
        "game": plan.game,
        "driver": {
            "family": plan.driver.family,
            "reason": plan.driver.reason,
            "icd": plan.driver.icd,
        },
        "session_locked": record::session_locked(),
        "settings": plan.settings,
        "experiments": plan.decided,
        "said": ran.said,
        "log": log_path,
        "kernel_log": kernel,
        "xids": xids,
        "gpu_dump": dump,
        "gpu_dumps": dumps.saved,
        "previous_gpu_dumps": dumps.preserved,
        "gpu_dump_errors": dumps.errors,
        "profiling": profiled,
        "bench": benched,
        "scene": scened,
    });
    std::fs::write(&record_path, format!("{record:#}\n")).at(record_path.display())?;
    record::link(&record_path, "last.json");
    if let Some(benched) = &benched {
        reporter.event(Event::Bench(benched.clone()));
    }
    if let Some(scened) = &scened {
        if wanted.evidence && !wanted.allocations {
            scene::pictures(scened).map_err(|e| Failure::Tool(format!("scene captures: {e}")))?;
        }
        reporter.event(Event::Scene(scened.clone()));
    }
    reporter.event(Event::Ended {
        code: exit.code(),
        outcome,
        record: record_path,
        xids,
        cause,
    });

    let code = match (scened, benched) {
        (Some(scene), _) => scene.exit(exit),
        (_, Some(bench)) => bench.exit(exit),
        _ => exit.into(),
    };
    Ok(launcher.after(&ran.said, outcome, child::stopped(), code))
}

fn dry_run(asked: &Asked, title_args: &[String], json: bool, profiling: bool) -> ExitCode {
    let reporter = Reporter::new(json);
    let resolved = match asked.resolve() {
        Ok(resolved) => resolved,
        Err(failure) => return refused(&reporter, &[failure]),
    };
    let planned = Plan::new(&resolved);
    let entries = resolved.entries();
    let prepared = planned.as_ref().ok().map(|plan| title_spec(plan, &resolved, title_args, None).prepare());
    // A real run moves an old pause-menu ini's display settings into config.toml first: say what that changes.
    // An ini that cannot be read stops a real run, so it stops the dry run too.
    let ini_move = match crate::pengvin_menu::config::ini_move(&resolved) {
        Ok(planned) => planned.map(|planned| planned.note()),
        Err(failure) => return refused(&reporter, &[failure]),
    };
    let notes: Vec<String> = planned
        .as_ref()
        .map(|plan| {
            let mut notes = plan.notes.iter().map(|note| note.message().to_owned()).collect::<Vec<_>>();
            if profiling {
                notes.extend(recording::notes(plan, Sampling::Throughout));
            }
            notes
        })
        .unwrap_or_default()
        .into_iter()
        .chain(ini_move)
        .chain(prepared.as_ref().and_then(|r| r.as_ref().ok()?.note).map(str::to_owned))
        .collect();
    let command = match &prepared {
        Some(Ok(prepared)) => Some(&prepared.command),
        Some(Err(failure)) => return refused(&reporter, std::slice::from_ref(failure)),
        None => None,
    };
    let env: Vec<(String, Option<String>)> = command
        .map(|command| {
            command
                .get_envs()
                .map(|(key, value)| {
                    (
                        key.to_string_lossy().into_owned(),
                        value.map(|value| value.to_string_lossy().into_owned()),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let problems: &[Failure] = planned.as_ref().err().map_or(&[], Vec::as_slice);
    if json {
        let plan = planned.as_ref().ok();
        let value = json!({
            "config": {
                "file": resolved.file,
                "found": resolved.found,
                "profile": resolved.profile,
                "profiles": resolved.profiles,
                "entries": entries,
            },
            "driver": plan.map(|plan| json!({
                "family": plan.driver.family,
                "reason": plan.driver.reason,
                "icd": plan.driver.icd,
            })),
            "memory_max_mib": plan.map(|plan| plan.memory_max_mib),
            "experiments": plan.map(|plan| &plan.decided),
            "env": env.iter().filter_map(|(key, value)| Some((key.clone(), value.clone()?))).collect::<std::collections::BTreeMap<_, _>>(),
            "unset": env.iter().filter(|(_, value)| value.is_none()).map(|(key, _)| key).collect::<Vec<_>>(),
            "command": command.map(spec::shown),
            "problems": problems.iter().map(|problem| json!({"kind": problem.kind(), "code": problem.code(), "message": problem.message()})).collect::<Vec<_>>(),
            "notes": notes,
        });
        println!("{value}");
        return ExitCode::from(problems.first().map_or(0, Failure::code));
    }
    let found = if resolved.found { "" } else { " (not there: defaults)" };
    let profile = resolved.profile.as_deref().map_or_else(|| "no profile".to_owned(), |name| format!("profile {name}"));
    println!("config   {}{found}, {profile}", resolved.file.display());
    println!();
    let shown = |entry: &&pengvin_core::config::Entry| {
        !entry.key.starts_with("dev.") || entry.source != pengvin_core::config::Source::Default
    };
    let value = |entry: &pengvin_core::config::Entry| entry.value.as_ref().map_or_else(|| "unset".to_owned(), ToString::to_string);
    let width = entries
        .iter()
        .filter(shown)
        .map(|entry| entry.key.len() + value(entry).len() + 3)
        .max()
        .unwrap_or(0);
    let decided = planned.as_ref().ok().map(|plan| &plan.decided);
    for entry in entries.iter().filter(shown) {
        let pair = format!("{} = {}", entry.key, value(entry));
        let auto = entry.value.as_ref().and_then(toml::Value::as_str) == Some("auto");
        match decided.and_then(|decided| decided.of(&entry.key)).filter(|_| auto) {
            Some(decision) if decision.on.is_some() => println!("  {pair:<width$}  {}, {}: {}", entry.source, decision.shown(), decision.why),
            Some(decision) => println!("  {pair:<width$}  {}, {}", entry.source, decision.why),
            None if entry.key == "dev.discard_zero" => match decided.and_then(|d| d.discard_zero) {
                Some(mode) => println!("  {pair:<width$}  {}, {}: RDNA 3 falls back from need", entry.source, pengvin_core::config::name(&mode)),
                None => println!("  {pair:<width$}  {}", entry.source),
            },
            None => println!("  {pair:<width$}  {}", entry.source),
        }
    }
    println!();
    if let Ok(plan) = &planned {
        println!(
            "driver   {}: {}",
            pengvin_core::config::name(&plan.driver.family),
            plan.driver.reason
        );
        println!("memory   at most {} MiB", plan.memory_max_mib);
    }
    if !env.is_empty() {
        println!("env");
        for (key, value) in &env {
            match value {
                Some(value) => println!("  {key}={value}"),
                None => println!("  unset {key}"),
            }
        }
    }
    if let Some(command) = command {
        println!("command  {}", spec::shown(command));
    }
    for note in &notes {
        println!("note     {note}");
    }
    for problem in problems {
        println!("problem  {}", problem.message());
    }
    ExitCode::from(problems.first().map_or(0, Failure::code))
}

pub enum Shaders {
    Compile { first_uses: bool },
    Alone { which: String, spirv: Option<PathBuf> },
}

pub fn shaders(config: &Config, command: Shaders) -> ExitCode {
    let reporter = Reporter::new(false);
    let asked = match config.asked(None, None) {
        Ok(asked) => asked,
        Err(failure) => return refused(&reporter, &[failure]),
    };
    let session = match Session::open(&asked, "pengvin shaders", session::Setup::Skip) {
        Ok(session) => session,
        Err(failures) => return refused(&reporter, &failures),
    };
    let mut steps = session.plan.steps();
    if matches!(command, Shaders::Compile { .. }) {
        // No title runs beside this pass: NVIDIA's heavy compiles are admitted by RSS under this
        // budget, and under `run.keep_free` the largest ones had to wait for each other.
        steps.memory_mib = session.plan.compile_memory_max_mib;
    }
    let unit = format!("pengvin-shaders-{}", std::process::id());
    let done = match command {
        Shaders::Compile { first_uses } => {
            let wanted = if first_uses { Precompile::First } else { Precompile::All };
            precompile::pass(&steps, wanted, Some(&unit), &reporter, None, true).map(|passed| match passed {
                Passed::Done => ExitCode::SUCCESS,
                Passed::Failed => ExitCode::FAILURE,
                Passed::Interrupted => ExitCode::from(130),
            })
        }
        Shaders::Alone { which, spirv } => {
            let spirv = spirv.map(|spirv| std::path::absolute(&spirv).unwrap_or(spirv));
            reporter.note(&format!(
                "shaders: alone, in a scope of {} MiB without swap",
                steps.memory_mib
            ));
            let mut spec = precompile::step_spec(&steps, Some(unit), Work::Alone { which, spirv });
            if let Some(unit) = &mut spec.unit {
                unit.swap = crate::settings::Memory::from_mib(0);
            }
            child::run(&spec, &reporter, None).map(|ran| ran.map_or(ExitCode::from(130), |ran| ran.exit.into()))
        }
    };
    done.unwrap_or_else(|failure| refused(&reporter, &[failure]))
}

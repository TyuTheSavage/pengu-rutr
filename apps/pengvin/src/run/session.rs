use std::fs;
use std::io::Write;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pengvin_core::bench_stats::ShaderObjectCache;
use pengvin_core::diagnostics::StartupStep;
use pengvin_core::measurement::benchmark::{ResultsExport, export_name};
use pengvin_runtime::settings::SessionView;
use pengvin_core::paths::{self, Place};
use serde::{Deserialize, Serialize};

use crate::benchmark::{
    Clock, EventKind, Evidence, RouteHash, RunId, RunOutcome, Segment, Statistics, cli, export,
    provenance, stats,
};

use super::TitleHandoff;
use super::channel::Message;
use super::child::{self, Exit, Ran, Stop};
use super::clock;
use super::failure::{At, Failure};
use super::lock::{self, Holder, Lock};
use super::plan::{Note, Plan};
use super::report::{Event, Phase, Reporter, Stage};
use super::spec::{self, Spec};
use crate::settings::{self, Flag, Resolved};
use crate::setup::Step;
use crate::setup::mesa::{Installed, Mesa};

pub struct Asked {
    pub file: Option<PathBuf>,
    pub profile: Option<String>,
    pub flags: Vec<Flag>,
}

impl Asked {
    pub fn resolve(&self) -> Result<Resolved, Failure> {
        settings::resolve(self.file.as_deref(), self.profile.as_deref(), &self.flags)
    }
}

pub enum Setup<'a> {
    Skip,
    /// `play`: not a `--bench` or `--scene` run.
    Gameplay { reporter: &'a Reporter, play: bool },
    Benchmark(&'a Reporter),
    Tuning,
}

pub struct Session {
    pub resolved: Resolved,
    pub plan: Plan,
    _lock: Lock,
    _watch: child::Watch,
}

impl Session {
    pub fn measurement(asked: &Asked) -> Result<Self, Vec<Failure>> {
        let session = Self::open(asked, "pengvin measure", Setup::Skip)?;
        let settings = &session.plan.settings;
        for note in &session.plan.notes {
            match note {
                Note::Graphics(Step::Mesa, _) if matches!(Mesa::of(settings).installed(), Installed::Stale) => {}
                Note::Graphics(step, _) => return Err(vec![Failure::Config(step.missing(settings))]),
                _ => {}
            }
        }
        Ok(session)
    }

    pub fn open(asked: &Asked, command: &str, setup: Setup<'_>) -> Result<Self, Vec<Failure>> {
        Self::opening(asked, command, setup, &mut StartupStep::Settings)
    }

    pub(super) fn opening(asked: &Asked, command: &str, setup: Setup<'_>, step: &mut StartupStep) -> Result<Self, Vec<Failure>> {
        Self::prepare(asked, command, setup, None, step)
    }

    /// Keep both the run lock and any pending cancellation across the new launch.
    pub(super) fn reopen(self, asked: &Asked, command: &str, reporter: &Reporter, play: bool) -> Result<Self, Vec<Failure>> {
        Self::prepare(asked, command, Setup::Gameplay { reporter, play }, Some((self._lock, self._watch)), &mut StartupStep::Settings)
    }

    fn prepare(
        asked: &Asked,
        command: &str,
        setup: Setup<'_>,
        held: Option<(Lock, child::Watch)>,
        step: &mut StartupStep,
    ) -> Result<Self, Vec<Failure>> {
        let play = matches!(setup, Setup::Gameplay { play: true, .. });
        let resolve = |step: &mut StartupStep| {
            *step = StartupStep::Settings;
            let mut resolved = asked.resolve().map_err(|failure| vec![failure])?;
            // Only for play: a benchmark or a test keeps the settings it was given.
            let replaced = play.then(|| crate::setup::replace_refused_dlss(&mut resolved.settings)).flatten();
            *step = StartupStep::Requirements;
            let plan = Plan::new(&resolved)?;
            Ok::<_, Vec<Failure>>((resolved, plan, replaced))
        };
        let (mut resolved, mut plan, mut replaced) = resolve(step)?;
        let (lock, watch) = match held {
            Some(held) => held,
            None => {
                *step = StartupStep::RunLock;
                let lock = take_run_lock(
                    &pengvin_core::paths::state_home(),
                    command,
                    resolved.profile.as_deref(),
                )
                .map_err(|failure| vec![failure])?;
                (lock, child::watch())
            }
        };
        // Under the lock, so no running title's menu writes config.toml at the same time. An ini that cannot be
        // read stops the run, as a later menu save would replace it unread; a config.toml or saves folder that
        // cannot be written only leaves the move to the next run.
        *step = StartupStep::SettingsMigration;
        // Tuning uses a disposable config. Migrating here would remove settings
        // from the player's ini and discard them with the temporary profile.
        if !matches!(setup, Setup::Tuning)
            && let Some(planned) =
                crate::pengvin_menu::config::ini_move(&resolved).map_err(|failure| vec![failure])?
        {
            let ini = planned.ini.clone();
            let note = match crate::pengvin_menu::config::apply_ini_move(&resolved.file, planned) {
                Ok(made) => made.note(),
                // The failure may come after config.toml got some keys; the ini keeps them all either way.
                Err(failure) => format!(
                    "{}: moving its display settings into config.toml did not finish ({}); this run uses config.toml as it is, the ini keeps them, and the next run tries again",
                    ini.display(),
                    failure.message()
                ),
            };
            (resolved, plan, replaced) = resolve(step)?;
            plan.notes.push(Note::Settings(note));
        }
        if matches!(setup, Setup::Tuning) {
            prepare_tuning(&mut plan.settings, &mut plan.notes).map_err(|why| vec![why])?;
        } else if let Setup::Gameplay { reporter, .. } | Setup::Benchmark(reporter) = setup {
            use crate::setup::installing;

            let mut pending: Vec<_> = plan.notes.iter().filter_map(|note| match note {
                Note::Graphics(step, _) => Some(*step),
                _ => None,
            }).collect();
            let optional = matches!(setup, Setup::Gameplay { .. }) && pending.contains(&Step::RayRegeneration);
            if optional {
                pending.retain(|step| *step != Step::RayRegeneration);
            }
            if pending.contains(&Step::Mesa) {
                pending.retain(|step| *step != Step::Mesa);
                if let Err(failure) = installing(&resolved, &[Step::Mesa], command, reporter, step) {
                    let mesa = Mesa::of(&resolved.settings);
                    if child::stopped() || matches!(failure, Failure::Config(_) | Failure::Locked(_)) || !mesa.runs_this_version() {
                        return Err(vec![failure]);
                    }
                    let title = mesa.title();
                    tracing::warn!(reason = failure.message(), "{title} was not updated");
                    reporter.note(&format!("{title} could not be updated, so the title runs with the one already installed."));
                }
                let moved = plan.notes.extract_if(.., |note| matches!(note, Note::Settings(_))).collect::<Vec<_>>();
                (resolved, plan, replaced) = resolve(step)?;
                plan.notes.extend(moved);
            }
            if !pending.is_empty() {
                installing(&resolved, &pending, command, reporter, step).map_err(|failure| vec![failure])?;
            }
            if optional && let Err(failure) = installing(&resolved, &[Step::RayRegeneration], command, reporter, step) {
                if child::stopped() || matches!(failure, Failure::Config(_) | Failure::Locked(_)) {
                    return Err(vec![failure]);
                }
                tracing::warn!(reason = failure.message(), "AMD Ray Regeneration setup failed");
                reporter.note("AMD Ray Regeneration is unavailable, so the title will use its own noise filters.");
                plan.settings.display.ray_regeneration = false;
            }
            plan.notes.retain(|note| !matches!(note, Note::Graphics(..)));
        }
        plan.notes.extend(replaced.map(Note::Settings));
        *step = StartupStep::Directories;
        let paths = &plan.settings.paths;
        for dir in [
            paths.saves.to_path_buf(),
            paths.cache.to_path_buf(),
            paths.logs.to_path_buf(),
            plan.driver.cache(&plan.settings),
        ] {
            std::fs::create_dir_all(&dir)
                .at(dir.display())
                .map_err(|failure| vec![failure])?;
        }
        plan.driver.widen_cache(&plan.settings);
        Ok(Self {
            resolved,
            plan,
            _lock: lock,
            _watch: watch,
        })
    }
}

// A temporary test must not download or rebuild components. As in gameplay,
// missing optional ray regeneration can fall back to the title’s noise filters.
fn prepare_tuning(settings: &mut settings::Settings, notes: &mut [Note]) -> Result<(), Failure> {
    for note in notes {
        match note {
            // The plan also requests Mesa for stale or broken installs. The
            // usual missing-component message would mislabel NVK as RADV.
            Note::Graphics(Step::Mesa, _) => {
                return Err(Failure::Driver(format!(
                    "Rebuild {} in Graphics Components before testing.",
                    Mesa::of(settings).title()
                )));
            }
            Note::Graphics(Step::RayRegeneration, _) => {
                settings.display.ray_regeneration = false;
                *note = Note::Settings(
                    "The title will use its own noise filters for this test.".into(),
                );
            }
            Note::Graphics(step, _) => {
                return Err(Failure::Config(format!(
                    "{}. Run Setup before testing.",
                    step.missing(settings)
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn take_run_lock(
    state: &Path,
    command: &str,
    profile: Option<&str>,
) -> Result<Lock, Failure> {
    let holder = Holder {
        pid: std::process::id(),
        command: command.to_owned(),
        profile: profile.map(str::to_owned),
        started: clock::iso(clock::now()),
    };
    lock::acquire(&state.join("run.lock"), &holder, "run")
}

pub(crate) fn run_locked(state: &Path) -> bool {
    lock::held(&state.join("run.lock"))
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResultsPresentation {
    /// Show the full-screen results and wait for the player.
    #[default]
    Screen,
    /// Save the export and end the title without showing the results.
    Silent,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct TitleBenchmark {
    pub boot_limit: Option<Duration>,
    pub origin_ns: u64,
    pub ack_fd: RawFd,
    pub presentation: ResultsPresentation,
    pub interactive: bool,
}

fn hex(text: &str, len: usize) -> bool {
    text.len() == len
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(crate) fn valid_run_id(run_id: &str) -> bool {
    let Some((session_id, index)) = run_id.split_once('-') else {
        return false;
    };
    hex(session_id, 32)
        && index
            .parse::<u64>()
            .is_ok_and(|value| value != 0 && value.to_string() == index)
}

pub(crate) fn export_directory() -> PathBuf {
    paths::data_home().join("benchmarks")
}

#[derive(Clone, Copy)]
pub(crate) enum RouteSelection<'a> {
    BuiltIn,
    Manual(&'a Path),
}

#[derive(Serialize, Deserialize)]
struct SessionFile {
    session_id: String,
    route_path: PathBuf,
    system: crate::benchmark::Provenance,
    settings: provenance::LaunchSnapshot,
    runs: Vec<SessionRun>,
}

#[derive(Serialize, Deserialize)]
struct SessionRun {
    #[serde(skip)]
    terminal: Option<Box<Message>>,
    run_id: String,
    state: ResultsExport,
    path: Option<PathBuf>,
    summary: Option<Statistics>,
    shader_object_cache: Option<ShaderObjectCache>,
}

fn read_session() -> Result<SessionFile, String> {
    let path = pengvin_runtime::settings::settings().benchmark_session.as_deref().ok_or("no benchmark session")?;
    let json = fs::read(path).map_err(|why| format!("reading benchmark session: {why}"))?;
    serde_json::from_slice(&json).map_err(|why| format!("invalid benchmark session: {why}"))
}

pub(super) fn flight_session() -> Result<SessionView, String> {
    let session = read_session()?;
    let prefix = format!("{}-", session.session_id);
    let last_run = session.runs.iter().filter_map(|run| run.run_id.strip_prefix(&prefix)?.parse().ok()).max().unwrap_or(0);
    Ok(SessionView { session_id: session.session_id, route_path: session.route_path, last_run })
}

pub(crate) fn results_system(run_id: &str) -> Option<crate::benchmark::Provenance> {
    let mut session = read_session().ok()?;
    let run = session.runs.into_iter().find(|run| run.run_id == run_id)?;
    session.system.record_shader_object_cache(run.shader_object_cache);
    Some(session.system)
}

struct Attempt {
    launch: bool,
    messages: Vec<Message>,
}

struct HostState {
    file: SessionFile,
    attempt: Option<Attempt>,
    gpu_reported: bool,
    frame_generation: Option<bool>,
    startup_cache: Option<ShaderObjectCache>,
    device_lost: bool,
    protocol_errors: u64,
    transport_baseline: u64,
    outcome: Option<(u8, cli::Status)>,
}

impl SessionFile {
    fn evidence(&self) -> Evidence {
        let run_id = RunId(last_id(self));
        Evidence {
            launch_snapshot: Some(self.settings.for_run(run_id.clone())),
            run_id,
            route_hash: None,
            clock: Clock::Monotonic,
            provenance: self.system.clone(),
            events: Vec::new(),
        }
    }
}

impl HostState {
    fn push(&mut self, message: &Message) {
        self.attempt
            .as_mut()
            .expect("active benchmark attempt")
            .messages
            .push(message.clone());
    }
}

struct BenchmarkLink {
    path: PathBuf,
    origin_ns: u64,
    ack: UnixStream,
    child_ack: UnixStream,
}

impl BenchmarkLink {
    fn open(path: PathBuf) -> Result<Self, Failure> {
        let (ack, child_ack) = UnixStream::pair().at("benchmark acknowledgement socket")?;
        Ok(Self {
            path,
            origin_ns: cli::now_ns(),
            ack,
            child_ack,
        })
    }

    fn wire(&self, title: &mut Spec<TitleHandoff>, presentation: ResultsPresentation, interactive: bool) {
        let ack_fd = self.child_ack.as_raw_fd();
        title.inherit.push(ack_fd);
        title.handoff.benchmark = Some(TitleBenchmark {
            boot_limit: None,
            origin_ns: self.origin_ns,
            ack_fd,
            presentation,
            interactive,
        });
        title.handoff.settings.dev.script.benchmark_session = Some(Place::new(&self.path));
    }

    fn reply(&self, key: &str, reply: &str) -> std::io::Result<()> {
        writeln!(&self.ack, "{key} {reply}")
    }
}

pub(crate) struct InteractiveBenchmark<'a> {
    session: &'a Session,
    link: Arc<BenchmarkLink>,
    reporter: &'a Reporter,
    state: Mutex<InteractiveState<'a>>,
}

#[derive(Default)]
struct InteractiveState<'a> {
    host: Option<BenchmarkHost<'a>>,
    title: Option<Message>,
    gpu: Option<Message>,
    display: Option<Message>,
    frame_generation: Option<Message>,
}

impl InteractiveBenchmark<'_> {
    pub(crate) fn wire(&self, title: &mut Spec<TitleHandoff>) {
        self.link.wire(title, ResultsPresentation::Screen, true);
    }

    pub(crate) fn heard(&self, message: &Message, lost: u64) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(host) = &state.host {
            host.heard(message, lost);
            return;
        }
        match message {
            Message::BenchmarkTitle { .. } => state.title = Some(message.clone()),
            Message::BenchmarkGpu { .. } => state.gpu = Some(message.clone()),
            Message::BenchmarkDisplay { .. } => state.display = Some(message.clone()),
            Message::BenchmarkFrameGeneration { .. } => {
                state.frame_generation = Some(message.clone())
            }
            Message::BenchmarkPrepare { request } => {
                let result = cli::new_run_id().and_then(|id| {
                    self.session.arm_link(
                        id.0,
                        RouteSelection::BuiltIn,
                        None,
                        self.reporter,
                        Arc::clone(&self.link),
                    )
                });
                let reply = match result {
                    Ok(host) => {
                        for message in [
                            state.title.take(),
                            state.gpu.take(),
                            state.display.take(),
                            state.frame_generation.take(),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            host.heard(&message, 0);
                        }
                        state.host = Some(host);
                        "ready"
                    }
                    Err(failure) => {
                        self.reporter.note(failure.message());
                        "failed"
                    }
                };
                if let Err(error) = self.link.reply(&format!("prepare-{request}"), reply) {
                    self.reporter.note(&format!("benchmark preparation acknowledgement: {error}"));
                }
            }
            _ => {}
        }
    }

    pub(crate) fn finish(self, result: &Result<Option<Ran>, Failure>) {
        let state = self.state.into_inner().unwrap_or_else(|error| error.into_inner());
        if let Some(host) = state.host {
            host.finish(result, false, None);
        }
    }
}

pub(crate) struct BenchmarkHost<'a> {
    link: Arc<BenchmarkLink>,
    directory: PathBuf,
    destination: Option<&'a Path>,
    reporter: &'a Reporter,
    presentation: ResultsPresentation,
    pub(crate) stream_samples: bool,
    clock: Mutex<HostClock>,
    state: Mutex<HostState>,
}

/// Time since the current attempt began, falling back to the launch origin
/// before any restart has been recorded.
fn attempt_elapsed(origin_ns: u64, now_ns: u64, restart_ns: Option<u64>) -> Duration {
    Duration::from_nanos(now_ns.saturating_sub(restart_ns.unwrap_or(origin_ns)))
}

/// The phase and the attempt clocks, read together so a poll cannot see a cleared phase with a
/// stale attempt clock and call a fresh attempt a startup timeout.
pub(crate) struct HostClock {
    phase: Option<Segment>,
    /// Whether an attempt is timed. A fresh clock is armed so a title that hangs at boot, loading
    /// or shader compile still hits the startup window before its first flight; completing an
    /// attempt disarms it, and the next attempt arms it again.
    armed: bool,
    /// When the current attempt started. Set on every `BenchmarkStarted`.
    attempt_started: Option<u64>,
    /// When a restart started; the first attempt keeps the launch origin for its startup window.
    restart_started: Option<u64>,
}

impl Default for HostClock {
    fn default() -> Self {
        Self {
            phase: None,
            armed: true,
            attempt_started: None,
            restart_started: None,
        }
    }
}

/// What the stop poll reads from one `HostClock` snapshot.
pub(crate) struct StopTimes {
    pub(crate) phase: Option<Segment>,
    pub(crate) startup: Duration,
    pub(crate) attempt: Duration,
}

impl HostClock {
    /// Starts an attempt: stamp its clock before clearing the phase, in one critical section.
    fn begin_attempt(&mut self, now_ns: u64, first: bool) {
        self.armed = true;
        self.attempt_started = Some(now_ns);
        if !first {
            self.restart_started = Some(now_ns);
        }
        self.phase = None;
    }

    /// Stops timing: a completed attempt must not fire a deadline on the results screen.
    fn disarm(&mut self) {
        self.armed = false;
    }

    pub(crate) fn stop_times(&self, origin_ns: u64, now_ns: u64) -> StopTimes {
        if !self.armed {
            return StopTimes {
                phase: None,
                startup: Duration::ZERO,
                attempt: Duration::ZERO,
            };
        }
        StopTimes {
            phase: self.phase,
            startup: attempt_elapsed(origin_ns, now_ns, self.restart_started),
            attempt: attempt_elapsed(origin_ns, now_ns, self.attempt_started),
        }
    }
}

impl Session {
    fn benchmark_path(&self) -> PathBuf {
        self.plan
            .settings
            .dev
            .script
            .benchmark_session
            .as_deref()
            .map_or_else(
                || paths::state_home().join("benchmark-session.json"),
                Path::to_owned,
            )
    }

    pub(crate) fn interactive_benchmark<'a>(&'a self, reporter: &'a Reporter) -> Result<InteractiveBenchmark<'a>, Failure> {
        Ok(InteractiveBenchmark {
            session: self,
            link: Arc::new(BenchmarkLink::open(self.benchmark_path())?),
            reporter,
            state: Mutex::default(),
        })
    }

    pub(crate) fn arm<'a>(
        &'a self,
        session_id: String,
        route: RouteSelection<'_>,
        destination: Option<&'a Path>,
        reporter: &'a Reporter,
    ) -> Result<BenchmarkHost<'a>, Failure> {
        let link = Arc::new(BenchmarkLink::open(self.benchmark_path())?);
        self.arm_link(session_id, route, destination, reporter, link)
    }

    fn arm_link<'a>(
        &'a self,
        session_id: String,
        route: RouteSelection<'_>,
        destination: Option<&'a Path>,
        reporter: &'a Reporter,
        link: Arc<BenchmarkLink>,
    ) -> Result<BenchmarkHost<'a>, Failure> {
        crate::policy::ensure_outside_repo(&link.path).map_err(cli::tool_failure)?;
        let system = provenance::collect(&self.resolved);
        let settings = provenance::snapshot(
            RunId(session_id.clone()),
            &self.resolved,
            &self.plan.decided,
            &self.plan.title_env(),
            spec::driver_variable,
        );
        BenchmarkHost::open(
            session_id,
            link,
            export_directory(),
            route,
            destination,
            reporter,
            system,
            settings,
        )
    }
}

impl<'a> BenchmarkHost<'a> {
    /// Temporary tuning runs must not compete with regular runs in benchmark history.
    pub(crate) fn isolate(&mut self, scratch: &Path) {
        self.directory = scratch.join("reports");
    }

    fn open(
        session_id: String,
        link: Arc<BenchmarkLink>,
        directory: PathBuf,
        route: RouteSelection<'_>,
        destination: Option<&'a Path>,
        reporter: &'a Reporter,
        system: crate::benchmark::Provenance,
        settings: provenance::LaunchSnapshot,
    ) -> Result<Self, Failure> {
        let route_path = match route {
            RouteSelection::BuiltIn => PathBuf::new(),
            RouteSelection::Manual(path) => path.to_owned(),
        };
        let file = SessionFile {
            session_id,
            route_path,
            system,
            settings,
            runs: Vec::new(),
        };
        write_atomic_json(&link.path, &file)?;
        Ok(Self {
            link,
            directory,
            destination,
            reporter,
            presentation: ResultsPresentation::default(),
            stream_samples: false,
            clock: Mutex::default(),
            state: Mutex::new(HostState {
                file,
                attempt: None,
                gpu_reported: false,
                frame_generation: None,
                startup_cache: None,
                device_lost: false,
                protocol_errors: 0,
                transport_baseline: 0,
                outcome: None,
            }),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, HostState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    pub(crate) fn set_presentation(&mut self, presentation: ResultsPresentation) {
        self.presentation = presentation;
    }

    pub(crate) fn wire(&self, title: &mut Spec<TitleHandoff>) {
        self.link.wire(title, self.presentation, false);
    }

    fn clock(&self) -> std::sync::MutexGuard<'_, HostClock> {
        self.clock.lock().unwrap_or_else(|error| error.into_inner())
    }

    pub(crate) fn stop_times(&self, origin_ns: u64, now_ns: u64) -> StopTimes {
        self.clock().stop_times(origin_ns, now_ns)
    }

    fn set_phase(&self, phase: Option<Segment>) {
        self.clock().phase = phase;
    }

    pub(crate) fn heard(&self, message: &Message, transport_errors: u64) {
        let mut state = self.state();
        let (run_id, payload) = match message {
            Message::BenchmarkPrepare { request } => {
                self.reply(&mut state, &format!("prepare-{request}"), "ready");
                return;
            }
            Message::BenchmarkTitle { build_id } => {
                if state
                    .file
                    .system
                    .title_build_id
                    .replace(build_id.clone())
                    .is_some()
                {
                    state.protocol_errors += 1;
                }
                return;
            }
            Message::BenchmarkGpu { vendor, device, name } => {
                let report = provenance::DeviceReport {
                    vendor: *vendor,
                    device: *device,
                    name: name.clone(),
                };
                let gpu = provenance::reported_gpu(&report);
                if state.gpu_reported && state.file.system.gpu != gpu {
                    state.protocol_errors += 1;
                }
                state.gpu_reported = true;
                if state.file.system.gpu != gpu {
                    state.file.system.gpu = gpu;
                    self.update(&state.file);
                }
                return;
            }
            Message::BenchmarkDisplay {
                output,
                render,
                upscaler,
                frame_generation,
            } => {
                let active = state.frame_generation.unwrap_or(*frame_generation);
                state
                    .file
                    .system
                    .record_display(*output, *render, upscaler.clone(), active);
                self.update(&state.file);
                return;
            }
            Message::BenchmarkFrameGeneration { active } => {
                // The swapchain decides after boot whether AMD's generation can run at all.
                state.file.system.frame_generation = Some(*active);
                state.frame_generation = Some(*active);
                self.update(&state.file);
                return;
            }
            Message::BenchmarkCacheOpened { cache } => {
                if state.startup_cache.replace(cache.clone()).is_some() {
                    state.protocol_errors += 1;
                }
                if state.attempt.as_ref().is_some_and(|attempt| attempt.launch)
                    && let Some(run) = state.file.runs.last_mut()
                {
                    run.shader_object_cache = Some(cache.clone());
                    self.update(&state.file);
                }
                return;
            }
            Message::DeviceLost { .. } => {
                state.device_lost = true;
                return;
            }
            Message::BenchmarkRun { run_id, payload } => (run_id, payload.as_ref()),
            _ => return,
        };
        if let Message::BenchmarkStarted { hash, launch, shader_object_cache, .. } = payload {
            if state.attempt.is_some() || *run_id != next_id(&state.file) {
                state.protocol_errors += 1;
                return;
            }
            self.start(&mut state, hash.clone(), *launch, shader_object_cache.clone());
            return;
        }
        let current = state.attempt.is_some()
            && state.file.runs.last().is_some_and(|run| run.run_id == *run_id);
        if matches!(payload, Message::BenchmarkFlush { .. } | Message::BenchmarkAbandoned) {
            if current {
                if matches!(payload, Message::BenchmarkFlush { .. }) {
                    state.file.runs.last_mut().unwrap().terminal = Some(Box::new(payload.clone()));
                }
            } else if let Some(run) = state.file.runs.iter().find(|run| run.run_id == *run_id)
                && (matches!(payload, Message::BenchmarkAbandoned) || run.terminal.as_deref() == Some(payload))
            {
                let reply = run.state.reply().unwrap_or("failed");
                return self.reply(&mut state, run_id, reply);
            }
        }
        if matches!(payload, Message::BenchmarkAbandoned) {
            return self.abandon(&mut state, run_id, transport_errors);
        }
        if !current {
            state.protocol_errors += 1;
            if matches!(payload, Message::BenchmarkFlush { .. }) {
                self.reply(&mut state, run_id, "failed");
            }
            return;
        }
        if self.stream_samples
            && let Message::BenchmarkEvent { event } = payload
            && !matches!(event.kind, EventKind::RunEnded { .. } | EventKind::Flush { .. })
        {
            self.reporter.evidence(std::slice::from_ref(event));
        }
        match payload {
            Message::BenchmarkEvent { event } => {
                let (segment, lifecycle) = match event.kind {
                    EventKind::SegmentStarted { segment } => {
                        self.set_phase(Some(segment));
                        (Some(segment), Stage::Started)
                    }
                    EventKind::SegmentEnded { segment } => (Some(segment), Stage::Finished),
                    _ => (None, Stage::Finished),
                };
                if let Some(segment) = segment {
                    let phase = match segment {
                        Segment::Warmup => Phase::Warmup,
                        Segment::Measured => Phase::Measured,
                        Segment::Cooldown => Phase::Cooldown,
                    };
                    self.reporter.event(Event::Phase {
                        phase,
                        state: lifecycle,
                        code: None,
                    });
                }
                state.push(payload);
            }
            Message::BenchmarkStartupTimedOut | Message::BenchmarkMenu { .. } => {
                state.push(payload);
            }
            Message::BenchmarkFlush { at_ns, .. } => {
                state.push(payload);
                self.complete(&mut state, Exit::Code(0), None, at_ns.0, transport_errors);
                self.reply_saved(&mut state, run_id);
            }
            _ => state.protocol_errors += 1,
        }
    }

    fn reply_saved(&self, state: &mut HostState, run_id: &str) {
        let reply = state.file.runs.last().and_then(|run| run.state.reply()).unwrap_or("failed");
        self.reply(state, run_id, reply);
    }

    /// Ends a run the title lost before its flush, so the title's next run can start: an attempt in
    /// progress is published from what arrived, and a run whose start never arrived is kept as failed.
    fn abandon(&self, state: &mut HostState, run_id: &str, transport_errors: u64) {
        let current = state.file.runs.last().is_some_and(|run| run.run_id == run_id);
        if state.attempt.is_some() && current {
            let at_ns = cli::now_ns().saturating_sub(self.link.origin_ns);
            self.complete(state, Exit::Code(0), None, at_ns, transport_errors);
            return self.reply_saved(state, run_id);
        }
        if state.attempt.is_none() && run_id == next_id(&state.file) {
            state.file.runs.push(SessionRun {
                terminal: None,
                run_id: run_id.into(),
                state: ResultsExport::Failed,
                path: None,
                summary: None,
                shader_object_cache: None,
            });
            // The first run's startup window is still timing: the lost run must not end the title on its card,
            // so the clock stops before the session file is written.
            self.clock().disarm();
            state.outcome = Some((1, cli::Status::IncompleteEvidence));
            state.protocol_errors = 0;
            state.transport_baseline = transport_errors;
            self.update(&state.file);
            return self.reply(state, run_id, "failed");
        }
        state.protocol_errors += 1;
        self.reply(state, run_id, "refused");
    }

    fn reply(&self, state: &mut HostState, key: &str, reply: &str) {
        if let Err(error) = self.link.reply(key, reply) {
            self.reporter
                .note(&format!("benchmark acknowledgement: {error}"));
            state.outcome = Some((1, cli::Status::ExportFailed));
        }
    }

    fn start(
        &self,
        state: &mut HostState,
        hash: Option<RouteHash>,
        launch: bool,
        shader_object_cache: Option<ShaderObjectCache>,
    ) {
        let first = state.file.runs.is_empty();
        let run_id = next_id(&state.file);
        state.file.runs.push(SessionRun {
            terminal: None,
            run_id: run_id.clone(),
            state: ResultsExport::Saving,
            path: None,
            summary: None,
            shader_object_cache: if launch { state.startup_cache.clone() } else { shader_object_cache },
        });
        self.clock().begin_attempt(cli::now_ns(), first);
        state.attempt = Some(Attempt {
            launch,
            messages: hash
                .into_iter()
                .map(|hash| Message::BenchmarkRoute { hash })
                .collect(),
        });
        self.update(&state.file);
        self.reporter
            .event(Event::BenchmarkStarted { run: run_id.clone() });
    }

    pub(crate) fn finish(
        &self,
        result: &Result<Option<Ran>, Failure>,
        launch: bool,
        before_title: Option<cli::Status>,
    ) -> Option<(u8, cli::Status)> {
        let mut state = self.state();
        let elapsed = cli::now_ns().saturating_sub(self.link.origin_ns);
        let ran = result.as_ref().ok().and_then(Option::as_ref);
        let stop = ran.and_then(|ran| ran.stop);
        let exit = ran.map_or(Exit::Code(1), |ran| ran.exit);
        let lost = ran.map_or(0, |ran| ran.transport_errors);
        if state.attempt.is_none() && state.file.runs.is_empty() && launch {
            self.start(&mut state, None, true, None);
        }
        if state.attempt.is_some() {
            if let Some(status) = before_title {
                let mut evidence = state.file.evidence();
                if status == cli::Status::Cancelled {
                    cli::force_end(&mut evidence.events, elapsed, RunOutcome::Interrupted);
                }
                cli::incomplete_flush(&mut evidence.events, elapsed, 0);
                state.attempt = None;
                self.clock().disarm();
                self.publish(&mut state, evidence, status);
            } else {
                self.complete(&mut state, exit, stop, elapsed, lost);
            }
        }
        state.outcome
    }

    fn complete(
        &self,
        state: &mut HostState,
        exit: Exit,
        stop: Option<Stop>,
        elapsed: u64,
        lost: u64,
    ) {
        let attempt = state.attempt.take().expect("active benchmark attempt");
        self.clock().disarm();
        let mut evidence = state.file.evidence();
        let mut messages = attempt.messages;
        if let Some(build_id) = evidence.provenance.title_build_id.take() {
            messages.push(Message::BenchmarkTitle { build_id });
        }
        if state.device_lost {
            messages.push(Message::DeviceLost { why: String::new() });
        }
        let status = cli::collect(
            &mut evidence,
            Some(Ran {
                exit,
                stop,
                said: messages,
                transport_errors: lost
                    .saturating_sub(state.transport_baseline)
                    .saturating_add(state.protocol_errors),
            }),
            child::stopped(),
            elapsed,
        );
        let measured = stats::measured_window(&evidence);
        for event in &mut evidence.events {
            if let EventKind::FocusRun { losses } = &mut event.kind {
                losses.retain_mut(|loss| {
                    if let Some(clipped) = measured.and_then(|window| loss.clip(window)) {
                        *loss = clipped;
                        true
                    } else {
                        false
                    }
                });
            }
        }
        self.publish(state, evidence, status);
        state.protocol_errors = 0;
        state.transport_baseline = lost;
    }

    fn publish(&self, state: &mut HostState, mut evidence: Evidence, status: cli::Status) {
        let shader_object_cache = state.file.runs.last().and_then(|run| run.shader_object_cache.clone());
        evidence.provenance.record_shader_object_cache(shader_object_cache);
        let path = self.directory.join(export_name(&evidence.run_id.0));
        let report = cli::report(evidence);
        let run = state
            .file
            .runs
            .last_mut()
            .expect("active benchmark metadata");
        run.summary.clone_from(&report.statistics);
        self.update(&state.file);
        let written = fs::create_dir_all(&self.directory)
            .at(self.directory.display())
            .and_then(|()| export::write(&report, &path).map_err(cli::tool_failure));
        let run = state
            .file
            .runs
            .last_mut()
            .expect("active benchmark metadata");
        let (mut status, mut code) = match written {
            Ok(()) => {
                run.state = ResultsExport::Saved;
                run.path = Some(path);
                let mut code = cli::exit_code(status);
                if let Some(destination) = self.destination
                    && let Err(error) = export::write(&report, destination)
                {
                    let failure = cli::tool_failure(error);
                    code = failure.code();
                    self.reporter.refused(&[failure]);
                }
                if self.stream_samples {
                    for event in &report.evidence.events {
                        if matches!(event.kind, EventKind::RunEnded { .. } | EventKind::Flush { .. }) {
                            self.reporter.evidence(std::slice::from_ref(event));
                        }
                    }
                } else {
                    self.reporter.evidence(&report.evidence.events);
                }
                (status, code)
            }
            Err(failure) => {
                let code = failure.code();
                self.reporter.refused(&[failure]);
                run.state = ResultsExport::Failed;
                run.summary = None;
                (cli::Status::ExportFailed, code)
            }
        };
        if let Err(failure) = write_atomic_json(&self.link.path, &state.file) {
            code = failure.code();
            status = cli::Status::ExportFailed;
            let run = state
                .file
                .runs
                .last_mut()
                .expect("active benchmark metadata");
            run.state = ResultsExport::Failed;
            run.path = None;
            self.reporter.refused(&[failure]);
        }
        let run = state.file.runs.last().expect("active benchmark metadata");
        self.reporter.event(Event::BenchmarkEnded {
            run: run.run_id.clone(),
            code,
            status,
            path: run.path.clone(),
            measured: run.summary.is_some(),
        });
        state.outcome = Some((code, status));
    }

    fn update(&self, file: &SessionFile) {
        if let Err(failure) = write_atomic_json(&self.link.path, file) {
            self.reporter.refused(&[failure]);
        }
    }
}

fn next_id(file: &SessionFile) -> String {
    format!("{}-{}", file.session_id, file.runs.len() + 1)
}

fn last_id(file: &SessionFile) -> String {
    file.runs
        .last()
        .expect("active benchmark metadata")
        .run_id
        .clone()
}

fn write_atomic_json(path: &Path, file: &impl Serialize) -> Result<(), Failure> {
    let parent = path.parent().expect("absolute benchmark session path");
    fs::create_dir_all(parent).at(parent.display())?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent).at(parent.display())?;
    serde_json::to_writer(temporary.as_file_mut(), file).map_err(cli::tool_failure)?;
    temporary.as_file_mut().sync_all().at(path.display())?;
    temporary
        .persist(path)
        .map_err(|error| error.error)
        .at(path.display())?;
    Ok(())
}

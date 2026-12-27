use std::os::fd::RawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use pengvin_core::diagnostics::crash::{self as safe, Crash, Kind};
use pengvin_core::diagnostics::{
    Envelope, Environment, Mod, Outcome, Payload, PerformanceReport, SCHEMA, Stability, StartupStep, gpu::Title,
    perf::{Performance, Phase},
};
use serde::{Deserialize, Serialize};

use super::{Consent, Runtime, crash, environment, gpu, home, lost, marker, perf, storage};
use crate::run::{
    self, Session, TitleHandoff, channel::Message, child::Exit, driver::Gpu, failure::Failure,
    plan::Plan, spec::Spec,
};

const STOPPED_MS: u32 = 10_000;

#[derive(Serialize, Deserialize)]
pub struct Handoff {
    frames: Option<RawFd>,
    crash: Option<RawFd>,
    stability: bool,
}

fn device_fault(title: &Title) {
    if let Some(channel) = crate::CHANNEL.get() {
        channel.send(&Message::GpuFault {
            title: Box::new(title.clone()),
        });
    }
}

fn fault_note(note: String) {
    if let Some(channel) = crate::CHANNEL.get() {
        channel.send(&Message::Note { note });
    }
}

fn missing_import(name: &str) {
    fault_note(format!("{name} was called, and PengVIn doesn't have it"));
}

impl Handoff {
    pub fn install(self) {
        if let Some(fd) = self.frames
            && let Err(error) = perf::attach(fd)
        {
            tracing::warn!(%error,"Performance capture unavailable");
        }
        if self.stability || self.frames.is_some() {
            environment::install();
        }
        if self.stability {
            pengvin_gpu::d3d12x::on_device_fault(device_fault);
            pengvin_gpu::d3d12x::on_fault_note(fault_note);
            pengvin_loader::on_unresolved(missing_import);
        }
        if let Some(fd) = self.crash
            && let Err(error) = pengvin_linux::crash::external::install(fd)
        {
            tracing::warn!(%error, "Crash capture unavailable");
        }
    }
}

#[derive(Clone)]
struct Logs {
    performance: Option<String>,
    stability: Option<String>,
    environment: Arc<Mutex<Environment>>,
    pending: Arc<Mutex<Vec<marker::Mark>>>,
    mods: Vec<Mod>,
    started: Instant,
    elapsed: Option<Duration>,
    shaders_ms: Option<u32>,
}

fn elapsed_ms(start: Instant) -> u32 {
    start.elapsed().as_millis().min(u32::MAX as u128) as u32
}

fn envelope(environment: Environment, payload: Payload) -> Envelope {
    Envelope {
        schema: SCHEMA,
        environment: Some(environment),
        payload,
    }
}

fn stability(outcome: Outcome) -> Stability {
    Stability {
        duration_secs: 0,
        shaders_ms: None,
        startup_ms: None,
        startup_step: None,
        first_frame_ms: None,
        exit_code: None,
        signal: None,
        outcome,
        crash: None,
        gpu: None,
        mods: Vec::new(),
    }
}

impl Logs {
    fn snapshot(&self) -> Environment {
        self.environment
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn record(&self, id: &str, payload: Payload, complete: bool) {
        if let Err(error) = storage::checkpoint(id, &envelope(self.snapshot(), payload), complete) {
            tracing::warn!(%error,"Could not save diagnostics");
        }
    }

    fn save_marks(&self, collector: &perf::Collector, force: bool) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return;
        }
        let now = pengvin_core::diagnostics::perf::shared::now_ns();
        let cutoff = now.saturating_sub(5_000_000_000);
        let ready = pending
            .extract_if(.., |mark| force || mark.at_ns <= cutoff)
            .collect::<Vec<_>>();
        drop(pending);
        if ready.is_empty() {
            return;
        }
        let Some(clip) = collector.marked() else {
            return;
        };
        let dir = home().join("evidence");
        if super::private(&dir).is_err() {
            return;
        }
        for mark in ready {
            if mark.id.len() > 64
                || !mark.id.starts_with("mark-")
                || !mark
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b.is_ascii_lowercase() || b == b'-')
            {
                continue;
            }
            let save = || -> anyhow::Result<()> {
                let mut out = tempfile::NamedTempFile::new_in(&dir)?;
                serde_json::to_writer(
                    out.as_file_mut(),
                    &serde_json::json!({"mark":mark,"incident":clip}),
                )?;
                out.persist_noclobber(dir.join(format!("{}-frames.json", mark.id)))?;
                Ok(())
            };
            if let Err(error) = save() {
                tracing::warn!(%error,"Could not save marked frames");
            }
        }
    }

    fn performance(&self, current: Performance, complete: bool) {
        if let Some(id) = &self.performance {
            let previous = if complete {
                environment::previous(&self.snapshot(), &current)
            } else {
                None
            };
            self.record(
                id,
                Payload::Performance(PerformanceReport {
                    current,
                    previous,
                    complete,
                }),
                complete,
            );
        }
    }

    fn stability(&self, mut report: Stability, complete: bool) {
        if let Some(id) = &self.stability {
            report.duration_secs = self.elapsed.unwrap_or_else(|| self.started.elapsed()).as_secs() as u32;
            report.shaders_ms = self.shaders_ms;
            report.mods.clone_from(&self.mods);
            self.record(id, Payload::Stability(report), complete);
        }
    }

    fn update(&self, stats: &perf::Collector, report: &mut Stability) {
        report.startup_ms = stats.first_gameplay_ms();
        report.first_frame_ms = stats.first_frame_ms();
        if let Some(hz) = stats.refresh_hz() {
            self.environment
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .refresh_hz = Some(hz);
        }
    }
}

struct Worker {
    send: mpsc::Sender<i32>,
    join: JoinHandle<Option<perf::Collector>>,
}

pub struct Recorder {
    refusal: Option<Failure>,
    consent: Consent,
    logs: Logs,
    crash: Option<Arc<crash::Collector>>,
    worker: Option<Worker>,
    spawned: AtomicBool,
    frames: Option<Box<perf::Collector>>,
}

enum Save {
    Performance(Performance),
    Stability(Stability),
}

fn save(logs: &Logs, saves: &mpsc::Receiver<Save>) {
    while let Ok(first) = saves.recv() {
        let (mut performance, mut stability) = (None, None);
        for save in std::iter::once(first).chain(saves.try_iter()) {
            match save {
                Save::Performance(current) => performance = Some(current),
                Save::Stability(report) => stability = Some(report),
            }
        }
        if let Some(current) = performance {
            logs.performance(current, false);
        }
        if let Some(report) = stability {
            logs.stability(report, false);
        }
    }
}

fn supervise(
    rx: mpsc::Receiver<i32>,
    logs: Logs,
    mut frames: Option<perf::Collector>,
    faults: Option<Arc<crash::Collector>>,
) -> Option<perf::Collector> {
    let pid = rx.recv().ok()?;
    if pid <= 0 {
        return None;
    }
    if let Some(stats) = &mut frames {
        stats.watch(pid as u32);
    }
    let (send, saves) = mpsc::channel();
    let saver = logs.clone();
    let saver = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "diagnostic-saver",
        0,
        move || save(&saver, &saves),
    )
    .inspect_err(|error| tracing::warn!(%error,"Could not start diagnostic saver"));
    let mut last = Instant::now();
    let mut recorded = None;
    let mut stalled = false;
    let mut captured = false;
    let mut told: Option<(bool, u32, Instant)> = None;
    let cadence = Duration::from_millis(150);
    loop {
        let mut incident = false;
        if let Some(faults) = &faults {
            incident = faults.serve(cadence);
            if !matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                break;
            }
        } else if !matches!(
            rx.recv_timeout(cadence),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            break;
        }
        if let Some(stats) = &mut frames {
            let hang = if faults.as_ref().is_some_and(|collector| collector.exiting()) {
                stats.drain();
                None
            } else {
                stats.poll()
            };
            let stalling = stats.stall().is_some();
            incident |= hang.is_some() || stalled != stalling;
            stalled = stalling;
            if let Some(faults) = &faults {
                match stats.stall() {
                    Some(stall) if told.is_none() && stall.ms >= STOPPED_MS && !matches!(stall.phase, Phase::Loading | Phase::Startup) => {
                        let at = Instant::now();
                        told = Some((faults.stopped(stall), stall.ms, at));
                    }
                    Some(_) => {}
                    None => {
                        if let Some((true, ms, at)) = told.take() {
                            faults.resumed(Duration::from_millis(ms.into()) + at.elapsed());
                        }
                    }
                }
                if let Some(hang) = hang {
                    captured = faults.hang(hang.gpu);
                } else if captured && stats.stall().is_none() {
                    faults.recovered();
                    captured = false;
                }
            }
            if stats.marks() > 0 {
                logs.save_marks(stats, false);
            }
        }
        if let Some(faults) = &faults {
            let stall = frames.as_ref().and_then(perf::Collector::stall);
            faults.overdue(stall.map(|stall| stall.gpu));
        }
        let due = last.elapsed() >= Duration::from_secs(60);
        let progress = match &frames {
            Some(stats) => (stats.first_frame_ms(), stats.first_gameplay_ms()),
            None => (faults.as_ref().and_then(|c| c.first_frame_ms()), None),
        };
        let milestone = recorded != Some(progress) && progress != (None, None);
        if due || incident || milestone || recorded.is_none() {
            let mut report = stability(Outcome::Incomplete);
            if let Some(stats) = &mut frames {
                logs.update(stats, &mut report);
                if due || incident || milestone {
                    let _ = send.send(Save::Performance(stats.summary()));
                }
            } else {
                report.first_frame_ms = progress.0;
            }
            let _ = send.send(Save::Stability(report));
            recorded = Some(progress);
        }
        if due {
            last = Instant::now();
        }
    }
    drop(send);
    if let Ok(saver) = saver {
        let _ = saver.join();
    }
    frames
}

impl Recorder {
    pub fn refused(failure: &Failure, step: StartupStep) {
        if run::child::stopped() || matches!(failure, Failure::Locked(_)) {
            return;
        }
        let Ok(p) = storage::preferences() else {
            return;
        };
        if !p.recording().stability {
            return;
        }
        let mut report = stability(Outcome::StartupFailed);
        explain(&mut report, failure);
        report.startup_step = Some(step);
        let env = Environment {
            revision: crate::revision::COMMIT.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            dirty: crate::revision::DIRTY,
            ..Default::default()
        };
        let body = envelope(env, Payload::Stability(report));
        if let Ok(id) = storage::begin(&p, "stability", &body) {
            let _ = storage::checkpoint(&id, &body, true);
        }
    }

    pub fn start(session: &Session) -> Option<Self> {
        let prefs = storage::preferences().ok()?;
        let consent = prefs.recording();
        if consent == Consent::default() {
            return None;
        }
        let started = Instant::now();
        lost::settle();
        if let Ok(db) = storage::open() {
            let _ = storage::recover(&db);
        }
        let env = if consent.performance || consent.stability {
            environment::initial(session)
        } else {
            Environment::default()
        };
        let mods: Vec<Mod> = if consent.stability && consent.mods {
            let enabled = environment::mods(&session.plan.settings);
            enabled.iter().map(environment::shared).collect()
        } else {
            Vec::new()
        };
        let stability = if consent.stability {
            let mut report = stability(Outcome::Incomplete);
            report.mods.clone_from(&mods);
            storage::begin(
                &prefs,
                "stability",
                &envelope(env.clone(), Payload::Stability(report)),
            )
            .ok()
        } else {
            None
        };
        let logs = Logs {
            performance: None,
            stability,
            environment: Arc::new(Mutex::new(env)),
            pending: Arc::default(),
            mods,
            started,
            elapsed: None,
            shaders_ms: None,
        };
        Some(Self {
            refusal: None,
            consent,
            logs,
            crash: None,
            worker: None,
            spawned: AtomicBool::new(false),
            frames: None,
        })
    }

    pub fn failed(&mut self, failure: &Failure) {
        self.refusal = Some(failure.clone());
    }

    pub fn shaders_done(&mut self, started: Instant) {
        self.logs.shaders_ms = Some(elapsed_ms(started));
        self.logs.stability(stability(Outcome::Incomplete), false);
    }

    pub fn arm(&mut self, spec: &mut Spec<TitleHandoff>, plan: &Plan) {
        let Ok(prefs) = storage::preferences() else {
            return;
        };
        let current = prefs.recording();
        let stability = current.stability && self.logs.stability.is_some();
        let dumps = current.dumps && self.consent.dumps;
        if stability || dumps {
            use pengvin_gpu::{external::rr, vk::dlssg::{apex, xefg}};
            use pengvin_hle::modules::fidelityfx;

            let paths = &plan.settings.paths;
            let options = crash::Options {
                exe: plan.exe.clone(),
                title_dir: plan.game.path().to_owned(),
                providers: vec![
                    paths.fsr4().join(fidelityfx::DLL),
                    paths.fsr4().join(fidelityfx::FRAMEGEN_DLL),
                    paths.fsr4().join(fidelityfx::MFG_DLL),
                    paths.xess().join(fidelityfx::xess::DLL),
                    paths.xefg().join(xefg::DLL),
                    paths.ray_regeneration().join(rr::DLL),
                    paths.apex_nr().join(apex::DLL),
                ],
                mods: plan.settings.title.mods.as_ref().map(|m| m.to_path_buf()),
                mod_names: (current.mods && self.consent.mods).then(|| {
                    let enabled = environment::mods(&plan.settings);
                    let named = enabled.iter().map(|found| (found.id.clone(), environment::shared(found).name));
                    named.collect()
                }),
                dumps: dumps.then(|| home().join("evidence")),
                fast_simulation: plan.settings.title.fast_simulation,
            };
            self.crash = crash::Collector::prepare(options)
                .map(Arc::new)
                .map_err(|error| tracing::warn!(%error,"Crash capture unavailable"))
                .ok();
        }
        let frames = if current.performance && self.consent.performance {
            perf::Collector::create().ok().and_then(|frames| {
                let initial = PerformanceReport {
                    current: Performance::default(),
                    previous: None,
                    complete: false,
                };
                self.logs.performance = storage::begin(
                    &prefs,
                    "performance",
                    &envelope(self.logs.snapshot(), Payload::Performance(initial)),
                )
                .ok();
                self.logs.performance.as_ref().map(|_| frames)
            })
        } else {
            None
        };
        if stability
            && frames.is_none()
            && let Some(collector) = &self.crash
        {
            collector.observe_startup();
        }
        let handoff = Handoff {
            frames: frames.as_ref().map(|c| c.fd()),
            crash: self.crash.as_ref().map(|c| c.fd()),
            stability,
        };
        if handoff.frames.is_none() && handoff.crash.is_none() && !stability {
            return;
        }
        let (send, rx) = mpsc::channel();
        let logs = self.logs.clone();
        let faults = self.crash.clone();
        match pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Background,
            "diagnostic-recorder",
            0,
            move || supervise(rx, logs, frames, faults),
        ) {
            Ok(join) => {
                self.worker = Some(Worker { send, join });
                spec.inherit.extend(handoff.frames);
                spec.inherit.extend(handoff.crash);
                spec.handoff.diagnostics = Some(handoff);
            }
            Err(error) => tracing::warn!(%error,"Could not start diagnostic recorder"),
        }
    }

    pub fn spawned(&self, pid: i32) {
        self.spawned.store(true, Ordering::Relaxed);
        if let (Some(report), Ok(title)) = (&self.logs.stability, u32::try_from(pid)) {
            lost::began(report, title);
        }
        if let Some(faults) = &self.crash {
            faults.attach(pid);
        }
        if let Some(w) = &self.worker {
            let _ = w.send.send(pid);
        }
    }

    pub fn heard(&self, message: &Message, cards: &[Gpu]) {
        if self.logs.stability.is_some() {
            lost::heard(message);
        }
        if let Message::Diagnostic(Runtime::Mark(mark)) = message
            && self.logs.performance.is_some()
        {
            self.logs
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(mark.clone());
        } else if (self.logs.performance.is_some() || self.logs.stability.is_some())
            && matches!(message, Message::Diagnostic(_))
        {
            let mut env = self
                .logs
                .environment
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            environment::observe(&mut env, message, cards);
        }
    }

    fn stop(&mut self) -> Option<perf::Collector> {
        let worker = self.worker.take()?;
        drop(worker.send);
        worker.join.join().ok().flatten()
    }

    pub fn interrupted(&self, exit: Exit) -> Option<bool> {
        let Exit::Code(code) = exit else { return None };
        self.crash.as_ref()?.interrupted(code)
    }

    pub fn ended(&mut self, exit: Option<Exit>) {
        self.logs.elapsed = Some(self.logs.started.elapsed());
        let mut report = stability(Outcome::Incomplete);
        if let Some(exit) = exit {
            record_exit(&mut report, exit);
        }
        if let Some(mut stats) = self.stop() {
            stats.drain();
            if stats.stall().is_none() && let Some(collector) = &self.crash {
                collector.recovered();
            }
            self.logs.update(&stats, &mut report);
            self.frames = Some(Box::new(stats));
        } else if let Some(collector) = &self.crash {
            report.first_frame_ms = collector.first_frame_ms();
        }
        self.logs.stability(report, false);
        if let Some(stats) = &self.frames {
            self.logs.performance(stats.summary(), false);
        }
    }

    pub fn finish(mut self, exit: Exit, outcome: run::Outcome, why: Option<&str>, evidence: &gpu::Evidence<'_>) {
        let frames = self.frames.take();
        let gpu = if self.logs.stability.is_some() {
            gpu::collect(evidence)
        } else {
            gpu::Collected::default()
        };
        let outcome = match outcome {
            run::Outcome::Exited => Outcome::Exited,
            run::Outcome::Failed => Outcome::Failed,
            run::Outcome::Killed => Outcome::Killed,
            run::Outcome::Interrupted => Outcome::Interrupted,
            run::Outcome::DeviceLost => Outcome::DeviceLost,
        };
        let mut report = stability(outcome);
        record_exit(&mut report, exit);
        report.gpu = gpu.fault;
        let mut notes: Vec<String> = title_notes(evidence.said).chain(gpu.stood).collect();
        if let Some(collector) = self.crash.take() {
            notes.extend(collector.stops());
            if frames.is_none() {
                report.first_frame_ms = collector.first_frame_ms();
            }
            let details = collector.finish(&crash::Ended {
                code: report.exit_code,
                signal: report.signal,
                requested: outcome == Outcome::Interrupted,
                gpu: outcome == Outcome::DeviceLost,
                oom: gpu.title_oom_killed
                    || evidence
                        .said
                        .iter()
                        .any(|message| matches!(message, Message::OutOfMemory { .. })),
            });
            if let Some(path) = details.minidump.as_ref() {
                tracing::info!(kind=?details.kind,"Captured a local crash dump");
                if super::dumps_allowed() {
                    let save = || -> std::io::Result<()> {
                        use std::io::Write;
                        let mut out = tempfile::NamedTempFile::new_in(home().join("evidence"))?;
                        out.write_all(details.detail.as_bytes())?;
                        out.persist_noclobber(path.with_extension("txt"))?;
                        Ok(())
                    };
                    if let Err(error) = save() {
                        tracing::warn!(%error,"Could not save the crash details");
                    }
                } else {
                    let _ = std::fs::remove_file(path);
                }
            }
            report.crash = details.crash;
        }
        if outcome == Outcome::Failed
            && report.signal.is_none()
            && report.gpu.is_none()
            && report.crash.as_ref().is_none_or(|c| c.kind == Kind::Interrupted)
        {
            let step = evidence.said.iter().find_map(|message| match message {
                Message::StartupError { step } => Some(*step),
                _ => None,
            });
            let shown = frames.as_ref().and_then(|frames| frames.first_frame_ms()).or(report.first_frame_ms);
            if step.is_some() || (why.is_some() && shown.is_none()) {
                report.outcome = Outcome::StartupFailed;
                report.startup_step = step;
            }
            if let Some(why) = why {
                give_reason(&mut report, why);
            }
        }
        if let Some(frames) = frames {
            self.logs.update(&frames, &mut report);
            self.logs.save_marks(&frames, true);
            let abnormal = report.crash.is_some()
                || report.gpu.is_some()
                || !matches!(outcome, Outcome::Exited | Outcome::Interrupted);
            self.logs.performance(frames.finish(abnormal), true);
        }
        add_notes(&mut report, notes);
        crate::run::driver::hud_ended(report.crash.as_ref().is_some_and(by_hud));
        self.logs.stability(report, true);
    }
}

fn by_hud(crash: &Crash) -> bool {
    let crashed = crash.threads.iter().find(|thread| thread.crashed);
    crashed
        .and_then(|thread| safe::significant(&thread.frames).find(|frame| !frame.module.starts_with("libc.")))
        .is_some_and(|frame| frame.module.contains("MangoHud"))
}

fn title_notes(said: &[Message]) -> impl Iterator<Item = String> + '_ {
    said.iter().filter_map(|message| match message {
        Message::Note { note } => Some(note.clone()),
        _ => None,
    })
}

pub(super) fn add_notes(report: &mut Stability, notes: Vec<String>) {
    if notes.is_empty() {
        return;
    }
    let kind = match report.outcome {
        Outcome::Exited | Outcome::Interrupted => Kind::Requested,
        _ => Kind::Interrupted,
    };
    let crash = report.crash.get_or_insert_with(|| Crash {
        kind,
        signature: safe::signature(kind, "", &[]),
        ..Crash::default()
    });
    crash.related.extend(notes);
}

fn give_reason(report: &mut Stability, why: &str) {
    let why = safe::reason(why);
    if !why.is_empty() {
        let crash = report.crash.get_or_insert_with(|| Crash {
            kind: Kind::Interrupted,
            ..Crash::default()
        });
        crash.related.push(why);
    }
}

fn explain(report: &mut Stability, failure: &Failure) {
    report.exit_code = Some(i32::from(failure.code()));
    give_reason(report, failure.message());
}

fn record_exit(report: &mut Stability, exit: Exit) {
    match exit {
        Exit::Code(code) => report.exit_code = Some(code),
        Exit::Signal(signal) => report.signal = Some(signal),
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        lost::ended();
        if self.logs.elapsed.is_some() {
            return;
        }
        if self.spawned.load(Ordering::Relaxed) {
            self.ended(None);
        } else {
            self.stop();
            let outcome = if run::child::stopped() {
                Outcome::Interrupted
            } else {
                Outcome::StartupFailed
            };
            let mut report = stability(outcome);
            if outcome == Outcome::StartupFailed && let Some(failure) = &self.refusal {
                explain(&mut report, failure);
            }
            match (&self.refusal, &self.logs.stability) {
                (Some(Failure::Locked(_)), Some(id)) => {
                    let _ = storage::erase(Some(id));
                }
                _ => self.logs.stability(report, true),
            }
            if let Some(id) = &self.logs.performance {
                let _ = storage::erase(Some(id));
            }
        }
    }
}

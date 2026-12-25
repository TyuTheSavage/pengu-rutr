use super::{App, Page, post, s, said, view, worded};
use crate::frame_work;
use anyhow::{Context, Result, ensure};
use pengvin_core::measurement::rush_hour::SCENES;
use pengvin_gpu::d3d12x::work::{Frame, replay};
use pengvin_gpu::settings::Card;
use pengvin_gui::locale::en;
use pengvin_gui::slint::{ComponentHandle, ModelRc};
use pengvin_gui::{Replay, ReplayArg, ReplayFigure, ReplayMetric, ReplayScene};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

type Counts = BTreeMap<String, u64>;

#[derive(Clone)]
struct Sample {
    path: PathBuf,
    frame: u64,
    recording: String,
    elapsed_ns: u64,
    captured: Counts,
    replayed: Counts,
    checked: u64,
    difference: Option<String>,
    complete: bool,
    layers: bool,
    verified: bool,
}

impl Sample {
    fn read(path: PathBuf) -> Result<Self> {
        let (frame, recording) = Frame::read(&path)?;
        let report = replay(&frame, &recording);
        let complete = frame_work::check_packets(&report).is_ok();
        Ok(Self {
            layers: path.with_extension("pvplanes").is_file(),
            path,
            frame: report.frame,
            recording,
            elapsed_ns: report.elapsed_ns,
            captured: report.captured,
            replayed: report.replayed,
            checked: report.checked,
            difference: report.first_mismatch,
            complete,
            verified: false,
        })
    }

    fn scene(&self) -> usize {
        SCENES.partition_point(|&(_, t)| u64::from(t) * 1_000_000_000 <= self.elapsed_ns) - 1
    }

    fn profile(&mut self) -> Result<()> {
        if self.replayed.contains_key("cpu_instructions") {
            return Ok(());
        }
        let mut report = frame_work::profile(&self.path)?;
        let instructions = report
            .replayed
            .remove("cpu_instructions")
            .context(en("Missing instruction count"))?;
        ensure!(
            report.recording == self.recording
                && report.replayed == self.replayed
                && report.first_mismatch == self.difference,
            en("The profiled replay differs from the selected frame.")
        );
        self.replayed
            .insert("cpu_instructions".into(), instructions);
        Ok(())
    }

    fn check_image(&mut self, env: &BTreeMap<String, String>, card: Option<Card>) -> Result<()> {
        if self.verified {
            return Ok(());
        }
        let mut cmd = Command::new(std::env::current_exe()?);
        for key in std::env::vars_os().map(|(k, _)| k) {
            if key.to_str().is_some_and(crate::run::spec::driver_variable) {
                cmd.env_remove(key);
            }
        }
        cmd.envs(env)
            .args(["frame-work", "present"])
            .arg(&self.path);
        if let Some(card) = card {
            cmd.arg("--gpu").arg(String::from(card));
        }
        let output = cmd.output()?;
        if !output.status.success() {
            let errors = String::from_utf8_lossy(&output.stderr);
            if let Some(error) = errors
                .lines()
                .rev()
                .find_map(|line| line.strip_prefix("pengvin: "))
            {
                anyhow::bail!("{error}");
            }
            return Err(anyhow::anyhow!("{}", output.status).context(en("Composition check failed")));
        }
        ensure!(
            Frame::read(&self.path)?.1 == self.recording,
            en("The recording changed during verification.")
        );
        self.verified = true;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Reference {
    build: String,
    frames: BTreeMap<String, Counts>,
}

#[derive(Default)]
pub(super) struct Session {
    folder: PathBuf,
    frames: Vec<Sample>,
    choices: Vec<(String, Range<usize>)>,
    reference: Option<Reference>,
    cancel: Arc<AtomicBool>,
}

impl Session {
    /// `translate` puts English text in the window's language, as the picker shows its choices as they are.
    fn choose(&mut self, rush_hour: bool, translate: impl Fn(&str, &str, &str) -> String) {
        let total = self.frames.len();
        let named = |frame: &Sample| translate(en("Frame {frame}"), "frame", &frame.frame.to_string());
        if let [only] = &self.frames[..] {
            self.choices = vec![(named(only), 0..1)];
            return;
        }
        self.choices = vec![(translate(en("All {count} frames"), "count", &total.to_string()), 0..total)];
        if rush_hour {
            for (index, &(name, _)) in SCENES.iter().enumerate() {
                let start = self.frames.partition_point(|f| f.scene() < index);
                let end = self.frames.partition_point(|f| f.scene() <= index);
                if start < end {
                    self.choices.push((name.into(), start..end));
                }
            }
        }
        for (i, frame) in self.frames.iter().enumerate() {
            let label = if rush_hour {
                format!("{}   {}", SCENES[frame.scene()].0, named(frame))
            } else {
                named(frame)
            };
            self.choices.push((label, i..i + 1));

        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut build = crate::revision::SHORT.to_string();
        if crate::revision::DIRTY == Some(true) {
            build.push_str(" (local changes)");
        }
        let current = Reference {
            build,
            frames: self
                .frames
                .iter()
                .map(|f| (f.recording.clone(), f.replayed.clone()))
                .collect(),
        };
        let mut file =
            tempfile::NamedTempFile::new_in(path.parent().context(en("Invalid destination"))?)?;
        serde_json::to_writer(&mut file, &current)?;
        file.persist_noclobber(path)
            .map_err(|e| match e.error.kind() {
                std::io::ErrorKind::AlreadyExists => {
                    anyhow::anyhow!(en("A file with this name already exists."))
                }
                _ => e.error.into(),
            })?;
        Ok(())
    }

    fn compare(&mut self, path: &Path) -> Result<()> {
        use std::io::Read;
        let file = std::fs::File::open(path)?;
        ensure!(file.metadata()?.is_file(), en("Choose a saved replay."));
        let mut bytes = Vec::new();
        file.take(2_000_001).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 2_000_000, en("Choose a saved replay."));
        let saved: Reference =
            serde_json::from_slice(&bytes).context(en("Choose a .pvreplay results file."))?;
        ensure!(
            !saved.build.trim().is_empty()
                && saved.build.len() <= 100
                && !saved.build.chars().any(char::is_control),
            en("The saved build name is invalid.")
        );
        ensure!(
            saved.frames.len() == self.frames.len()
                && self
                    .frames
                    .iter()
                    .all(|frame| saved.frames.contains_key(&frame.recording)),
            en("These results are from a different recording.")
        );
        self.reference = Some(saved);
        Ok(())
    }
}

enum Job {
    Replay,
    Instructions,
    Images {
        env: BTreeMap<String, String>,
        card: Option<Card>,
    },
}

/// The frame a job stopped at.
#[derive(Debug)]
struct AtFrame(u64);

impl std::fmt::Display for AtFrame {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "Frame {}", self.0)
    }
}

/// Why a job failed, from the outermost cause in, in the language the windows speak.
fn why(error: &anyhow::Error) -> String {
    let at = error.downcast_ref::<AtFrame>().map(|at| said(en("Frame {frame}"), &[("frame", &at.0.to_string())]));
    let causes = error.chain().skip(usize::from(at.is_some())).map(|cause| said(&cause.to_string(), &[]));
    at.iter().cloned().chain(causes).collect::<Vec<_>>().join(": ")
}

impl Job {
    fn label(&self) -> &'static str {
        match self {
            Self::Replay => en("Replaying frames"),
            Self::Instructions => en("Counting CPU instructions"),
            Self::Images { .. } => en("Checking composition"),
        }
    }

    fn run(
        self,
        folder: &Path,
        mut frames: Vec<Sample>,
        range: Range<usize>,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<Sample>> {
        if matches!(self, Self::Replay) {
            let files = frame_work::files(folder, "pvwork").map_err(|e| {
                match e.downcast_ref::<std::io::Error>() {
                    Some(error) => anyhow::anyhow!("{error}").context(en("Couldn’t open the recording")),
                    None => anyhow::anyhow!(en("No .pvwork frames in this folder.")),
                }
            })?;
            ensure!(
                files.len() <= 256,
                en("Recordings can contain up to 256 frames.")
            );
            for (i, name) in files.iter().enumerate() {
                progress(i, files.len())?;
                frames.push(
                    Sample::read(folder.join(name)).with_context(|| name.display().to_string())?,
                );
            }
            frames.sort_by_key(|f| f.frame);
            ensure!(
                frames
                    .windows(2)
                    .all(|w| w[0].frame != w[1].frame && w[0].elapsed_ns <= w[1].elapsed_ns),
                en("Choose frames from a single run.")
            );
        } else {
            let total = range.len();
            for (i, frame) in frames[range].iter_mut().enumerate() {
                progress(i, total)?;
                let result = match &self {
                    Self::Images { env, card } => frame.check_image(env, *card),
                    Self::Instructions => frame.profile(),
                    Self::Replay => unreachable!(),
                };
                result.context(AtFrame(frame.frame))?;
            }
        }
        Ok(frames)
    }
}

impl App {
    fn replay_ui(&self) -> Replay<'_> {
        self.ui.global::<Replay>()
    }

    pub(super) fn reset_replay(&self) {
        self.replay.take().cancel.store(true, Ordering::Relaxed);
        let ui = self.replay_ui();
        ui.set_folder(s(""));
        ui.set_shown(false);
        ui.set_busy(false);
        ui.set_selection(0);
        ui.set_choices(Default::default());
        ui.set_figures(Default::default());
        ui.set_observed(Default::default());
        ui.set_translated(Default::default());
        ui.set_scenes(Default::default());
        ui.set_comparison(s(""));
        ui.set_error(s(""));
        ui.set_difference(s(""));
    }

    pub(super) fn open_replay(&self, folder: PathBuf, offscreen: bool) {
        let ui = self.replay_ui();
        ui.set_folder(s(folder.to_string_lossy()));
        ui.set_shown(true);
        self.replay.borrow_mut().folder = folder;
        self.run_replay(Job::Replay, offscreen);
    }

    fn run_replay(&self, job: Job, offscreen: bool) {
        let ui = self.replay_ui();
        if ui.get_busy() {
            return;
        }
        let mut session = self.replay.borrow_mut();
        let range = session
            .choices
            .get(ui.get_selection() as usize)
            .map_or(0..0, |(_, range)| range.clone());
        let folder = session.folder.clone();
        let frames = session.frames.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        session.cancel = cancel.clone();
        drop(session);
        ui.set_error(s(""));
        ui.set_busy(true);
        let label = job.label();
        ui.set_progress(s(label));
        ui.set_progress_done(0);
        ui.set_progress_total(0);
        if offscreen {
            self.replay_finished(job.run(&folder, frames, range, |_, _| Ok(())));
            return;
        }
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(|| {
                job.run(&folder, frames, range, |i, n| {
                    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                    let token = cancel.clone();
                    post(move |app| {
                        if Arc::ptr_eq(&app.replay.borrow().cancel, &token) {
                            app.replay_ui().set_progress_done(i as i32 + 1);
                            app.replay_ui().set_progress_total(n as i32);
                        }
                    });
                    Ok(())
                })
            })
            .unwrap_or_else(|_| Err(anyhow::anyhow!(en("Couldn’t replay this recording."))));
            post(move |app| {
                if Arc::ptr_eq(&app.replay.borrow().cancel, &cancel) {
                    if cancel.load(Ordering::Relaxed) {
                        app.replay_ui().set_busy(false);
                        let job = worded(&app.ui, label, &[]);
                        app.replay_ui().set_error(s(worded(&app.ui, en("{job} cancelled."), &[("job", &job)])));
                    } else {
                        app.replay_finished(result);
                    }
                }
            });
        });
    }

    fn replay_finished(&self, result: Result<Vec<Sample>>) {
        let ui = self.replay_ui();
        ui.set_busy(false);
        match result {
            Err(error) => ui.set_error(s(why(&error))),
            Ok(frames) => {
                let mut session = self.replay.borrow_mut();
                session.frames = frames;
                if session.choices.is_empty() {
                    session.choose(!self.app().get_benchmark_detail_id().is_empty(), |text, name, value| worded(&self.ui, text, &[(name, value)]));
                    ui.set_choices(view::strings(
                        session.choices.iter().map(|(label, _)| label),
                    ));
                }
                drop(session);
                self.select_replay(ui.get_selection());
            }
        }
    }

    pub(super) fn connect_replay(self: &Rc<Self>) {
        let ui = self.replay_ui();
        let me = self.clone();
        ui.on_open(move || {
            if let Some(folder) = pengvin_gui::pick_folder(&worded(&me.ui, en("Open a folder of .pvwork frames"), &[])) {
                me.reset_replay();
                me.app().set_benchmark_detail_id(s(""));
                me.app().set_page(Page::Details);
                me.open_replay(folder, false);
            }
        });
        let me = self.clone();
        ui.on_select(move |index| me.select_replay(index));
        let me = self.clone();
        ui.on_retry(move || me.run_replay(Job::Replay, false));
        let me = self.clone();
        ui.on_profile(move || me.run_replay(Job::Instructions, false));
        let me = self.clone();
        ui.on_verify_images(move || {
            let state = me.state.borrow();
            let Some(loaded) = state.snapshot.as_ref().and_then(|s| s.loaded.as_ref().ok()) else {
                me.replay_ui()
                    .set_error(s(en("Couldn’t read the Vulkan settings.")));
                return;
            };
            let settings = &loaded.resolved.settings;
            if let Some(problem) = loaded.driver.problem(settings) {
                me.replay_ui().set_error(s(problem));
                return;
            }
            let job = Job::Images {
                env: loaded.driver.env(settings),
                card: settings.driver.gpu,
            };
            drop(state);
            me.run_replay(job, false);
        });
        let me = self.clone();
        ui.on_cancel(move || me.replay.borrow().cancel.store(true, Ordering::Relaxed));
        let me = self.clone();
        ui.on_save(move || {
            let name = format!("replay-{}.pvreplay", crate::revision::SHORT);
            if let Some(path) = pengvin_gui::pick_save_file(&worded(&me.ui, en("Save replay results"), &[]), &name) {
                match me.replay.borrow().save(&path) {
                    Ok(()) => {
                        me.replay_ui().set_error(s(""));
                        me.success(en("Replay results saved.").into());
                    }
                    Err(error) => me
                        .replay_ui()
                        .set_error(s(worded(&me.ui, en("Couldn’t save results: {error}"), &[("error", &error.to_string())]))),
                }
            }
        });
        let me = self.clone();
        ui.on_compare(move || {
            if let Some(path) = pengvin_gui::pick_file(&worded(&me.ui, en("Compare with saved replay results"), &[])) {
                let result = me.replay.borrow_mut().compare(&path);
                match result {
                    Ok(()) => me.select_replay(me.replay_ui().get_selection()),
                    Err(error) => me.replay_ui().set_error(s(error.to_string())),
                }
            }
        });
        let me = self.clone();
        ui.on_clear_comparison(move || {
            me.replay.borrow_mut().reference = None;
            me.select_replay(me.replay_ui().get_selection());
        });
    }
}

pub(super) fn number(n: u64) -> String {
    let mut text = n.to_string();
    for i in (1..text.len()).rev().skip(2).step_by(3) {
        text.insert(i, ',');
    }
    text
}

fn bytes(n: u64) -> String {
    if n < 1024 {
        return format!("{n} B");
    }
    if n < 1 << 20 {
        return format!("{:.1} KiB", n as f64 / 1024.0);
    }
    format!("{:.2} MiB", n as f64 / 1_048_576.0)
}

fn total(input: impl Iterator<Item = u64>) -> u64 {
    input.fold(0, u64::saturating_add)
}

fn observed(frames: &[Sample], key: &str) -> u64 {
    total(frames.iter().filter_map(|f| f.captured.get(key).copied()))
}

/// The values of a text, each with the placeholder it goes in place of.
type Args = Vec<(&'static str, String)>;

fn args(values: Args) -> ModelRc<ReplayArg> {
    view::model(values.into_iter().map(|(name, value)| ReplayArg { name: s(name), value: s(value) }).collect())
}

/// The share of calls replayed, and its detail: English, with the counts in place of its placeholders.
fn coverage(frames: &[Sample]) -> (String, &'static str, Args, f32) {
    let calls = observed(frames, "vulkan_calls");
    let covered = observed(frames, "replayable_vulkan_calls");
    if calls == 0 {
        return ("—".into(), en("No Vulkan calls"), Vec::new(), -1.0);
    }
    let part = covered as f64 / calls as f64;
    (
        format!("{:.2}%", part * 100.0),
        en("{covered} of {count} calls"),
        vec![("covered", number(covered)), ("count", number(calls))],
        part as f32,
    )
}

fn packets(frames: &[Sample]) -> String {
    if frames.iter().all(|f| f.complete) {
        number(observed(frames, "pm4_packets"))
    } else if observed(frames, "pm4_packets") > 0 {
        en("Partial").into()
    } else {
        en("Not recorded").into()
    }
}

fn matched(frames: &[Sample]) -> usize {
    frames.iter().filter(|f| f.difference.is_none()).count()
}

fn figures(frames: &[Sample]) -> Vec<ReplayFigure> {
    let figure = |label: &str, (value, value_args): (String, Args), (detail, detail_args): (&str, Args), warning, fraction| ReplayFigure {
        label: s(label),
        value: s(value),
        value_args: args(value_args),
        detail: s(detail),
        detail_args: args(detail_args),
        warning,
        fraction,
    };
    let checks = number(total(frames.iter().map(|f| f.checked)));
    let n = frames.len();
    let matches = matched(frames);
    let draws = observed(frames, "draws");
    let (share, calls, calls_args, fraction) = coverage(frames);
    let buffers =
        observed(frames, "executed_buffers").saturating_sub(observed(frames, "unmeasured_buffers"));
    let submitted = observed(frames, "submitted_buffers");
    let partial = frames.iter().any(|f| !f.complete);
    let detail = if !partial {
        (en("{count} buffers read"), vec![("count", number(buffers))])
    } else if observed(frames, "unparsed_bytes") > 0 {
        (en("{count} unread bytes"), vec![("count", number(observed(frames, "unparsed_bytes")))])
    } else {
        (en("{read} of {count} buffers read"), vec![("read", number(buffers)), ("count", number(submitted))])
    };
    vec![
        figure(
            en("Frames matched"),
            (en("{matched} of {count}").into(), vec![("matched", matches.to_string()), ("count", n.to_string())]),
            (en("{count} checks"), vec![("count", checks)]),
            matches != n,
            matches as f32 / n as f32,
        ),
        figure(
            en("Draw calls"),
            (number(draws), Vec::new()),
            if n > 1 {
                (en("{count} per frame"), vec![("count", number(draws.saturating_add(n as u64 / 2) / n as u64))])
            } else {
                (en("{seconds} s into the run"), vec![("seconds", format!("{:.2}", frames[0].elapsed_ns as f64 * 1e-9))])
            },
            false,
            -1.,
        ),
        figure(en("Vulkan coverage"), (share, Vec::new()), (calls, calls_args), false, fraction),
        figure(
            en("RADV packets"),
            (packets(frames), Vec::new()),
            detail,
            partial && buffers > 0,
            -1.,
        ),
    ]
}

fn recorded(frames: &[Sample]) -> Vec<ReplayMetric> {
    let complete = frames.iter().all(|f| f.complete);
    [
        ("vulkan_calls", en("Vulkan calls")),
        ("vulkan_barriers", en("Pipeline barriers")),
        ("title_submits", en("Queue submissions")),
        ("semaphore_waits", en("Semaphore waits")),
        ("cross_lane_waits", en("Cross-queue waits")),
        ("buffer_copy_bytes", en("Buffer copies")),
        ("retile_source_bytes", en("Retile input")),
        ("radv_bytes", en("RADV commands")),
    ]
    .into_iter()
    .map(|(key, label)| {
        let count = observed(frames, key);
        let value = if key == "radv_bytes" && !complete {
            packets(frames)
        } else if key.ends_with("bytes") {
            bytes(count)
        } else {
            number(count)
        };
        ReplayMetric {
            label: s(label),
            value: s(value),
            warning: key == "radv_bytes" && !complete && count > 0,
            ..Default::default()
        }
    })
    .collect()
}

fn translated(frames: &[Sample], reference: Option<&Reference>) -> Vec<ReplayMetric> {
    [
        ("cpu_instructions", en("CPU instructions")),
        ("vulkan_calls", en("Vulkan calls emitted")),
        ("shader_stages_bound", en("Shader stages bound")),
        ("push_updates", en("Push updates")),
        ("push_bytes", en("Push data")),
        ("mesh_workgroups", en("Mesh workgroups")),
        ("record_workgroups", en("Mesh prep groups")),
        ("translated_barrier_scopes", en("Barrier scopes")),
    ]
    .into_iter()
    .map(|(key, label)| {
        let sum = |saved: Option<&Reference>| {
            let mut value = 0u64;
            for f in frames {
                let counts = saved.map_or(&f.replayed, |r| &r.frames[&f.recording]);
                if key == "cpu_instructions" && !counts.contains_key(key) {
                    return None;
                }
                value = value.saturating_add(counts.get(key).copied().unwrap_or_default());
            }
            Some(value)
        };
        let now = sum(None);
        let before = reference.and_then(|r| sum(Some(r)));
        let change = match (before, now) {
            (Some(a), Some(b)) if a == b => "0%".to_string(),
            (Some(0), Some(_)) => en("New").to_string(),
            (Some(a), Some(b)) => {
                let pct = (i128::from(b) - i128::from(a)) as f64 * 100. / a as f64;
                if pct.abs() < 0.005 {
                    format!("{pct:+.5}%")
                } else {
                    format!("{pct:+.2}%")
                }
            }
            _ => "—".to_string(),
        };
        let format = |n| {
            if key.ends_with("bytes") {
                bytes(n)
            } else {
                number(n)
            }
        };
        ReplayMetric {
            label: s(label),
            value: s(now.map_or_else(|| en("Not counted").into(), format)),
            reference: s(before.map_or_else(|| "—".into(), format)),
            change: s(change),
            warning: false,
        }
    })
    .collect()
}

impl App {
    fn select_replay(&self, index: i32) {
        let ui = self.replay_ui();
        let data = self.replay.borrow();
        let Some((_, range)) = data.choices.get(index as usize) else {
            return;
        };
        let frames = &data.frames[range.clone()];
        ui.set_selection(index);
        ui.set_error(s(""));
        ui.set_images(frames.iter().all(|f| f.layers));
        ui.set_checked_images(s(if frames.iter().all(|f| f.verified) {
            en("Composition matched")
        } else {
            ""
        }));
        ui.set_cpu(
            frames
                .iter()
                .all(|f| f.replayed.contains_key("cpu_instructions")),
        );
        let differs = frames.iter().find_map(|f| f.difference.as_ref().map(|d| vec![("frame", f.frame.to_string()), ("place", d.to_string())]));
        ui.set_difference(s(if differs.is_some() { en("Frame {frame} differs at {place}") } else { "" }));
        ui.set_difference_args(args(differs.unwrap_or_default()));
        ui.set_comparison(s(if data.reference.is_some() { en("Compared with {build}") } else { "" }));
        ui.set_comparison_args(args(data.reference.iter().map(|r| ("build", r.build.clone())).collect()));
        ui.set_figures(view::model(figures(frames)));
        ui.set_observed(view::model(recorded(frames)));
        ui.set_translated(view::model(translated(frames, data.reference.as_ref())));
        if index == 0 && frames.len() > 1 && !self.app().get_benchmark_detail_id().is_empty() {
            let scenes = data
                .choices
                .iter()
                .skip(1)
                .take_while(|(name, _)| SCENES.iter().any(|&(scene, _)| scene == name))
                .map(|(name, range)| {
                    let frames = &data.frames[range.clone()];
                    let matches = matched(frames);
                    ReplayScene {
                        name: s(name),
                        frames: s(en("{matched} of {count}")),
                        frames_args: args(vec![("matched", matches.to_string()), ("count", frames.len().to_string())]),

                        draws: s(number(observed(frames, "draws"))),
                        calls: s(number(observed(frames, "vulkan_calls"))),
                        coverage: s(coverage(frames).0),
                        packets: s(packets(frames)),
                        changed: matches != frames.len(),
                    }
                })
                .collect();
            ui.set_scenes(view::model(scenes));
        }
    }
}

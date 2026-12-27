use crate::{
    cache::Store,
    evidence::{Capture, End, Probe, ReportIssue, Trace},
    model::{
        self, Delta, Effective, Execution, Experiment, Failure, Measurement, Mode, Outcome,
        Preparation, Stage,
    },
    model::{Collector, Policy, Scenario},
    sandbox::{self, Phase, Profile},
    source::{self, Base},
    storage,
    study::{self, Phase as Scope, Precompile},
};
use anyhow::{Context, Result, ensure};
use pengvin_core::measurement::{Event, Progress as Shaders, Readings};
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    sync::watch,
};

#[derive(Debug)]
struct SourceIssue(&'static str);

impl std::fmt::Display for SourceIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

const CACHE_BYTES: u64 = 2 << 30;
const BINARY_BYTES: u64 = 512 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tasks {
    Build(u64),
    Shaders(Shaders),
    Benchmark {
        frames: u64,
        expected: u64,
        route: Option<u32>,
    },
}
pub trait Source: Sync {
    fn fetch(&self, payload: &str) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;
}
impl Source for Path {
    async fn fetch(&self, payload: &str) -> Result<Vec<u8>> {
        Ok(fs::read(self.join(payload))?)
    }
}
pub struct Work<'a, S: ?Sized> {
    pub experiment: &'a Experiment,
    pub deltas: &'a [Delta],
    pub source: &'a S,
}
pub struct Executor {
    pub services: crate::Services,
    pub profile: Profile,
    pub bases: Vec<Base>,
    pub toolchain: String,
    device: String,
    pub hardware: model::Hardware,
    pub checkpoint: Option<Checkpoint>,
}

pub struct Checkpoint(PathBuf);
impl Checkpoint {
    pub fn new(
        host: &str,
        id: i64,
        experiment: &Experiment,
        hardware: &model::Hardware,
        worker: &Executor,
    ) -> Result<Self> {
        let profile = &worker.profile;
        let game = &profile.game;
        let modified = |path: &Path| {
            fs::metadata(path)
                .ok()
                .map(|m| (m.len(), m.modified().ok()))
        };
        let stamp = [
            modified(&game.join("game_scarlett_master.exe")),
            modified(&game.join("shaders.rpf")),
        ];
        let id = model::digest(&serde_json::to_vec(&(
            host,
            id,
            experiment,
            (
                &hardware.gpu,
                &hardware.cpu,
                hardware.device,
                &hardware.driver,
                hardware.output,
            ),
            &worker.toolchain,
            profile.benchmark_config(experiment, &Default::default())?,
            experiment
                .settings
                .launches_title()
                .then_some("isolated-profile-v1"),
            game,
            stamp,
        ))?);
        Ok(Self(storage::cache().join("checkpoints").join(id)))
    }
    pub fn clear(&self) {
        let _ = fs::remove_dir_all(&self.0);
    }
    fn seed(&self) -> PathBuf {
        self.0.join("seed")
    }
    fn unseeded(&self, exp: &model::Experiment) -> bool {
        exp.settings.cache == Policy::Incremental && !self.seed().is_dir()
    }
    pub fn completed(&self, exp: &model::Experiment) -> usize {
        if self.unseeded(exp) {
            return 0;
        }
        let mut count = [0];
        File::open(self.0.join("completed"))
            .and_then(|mut f| f.read_exact(&mut count))
            .ok()
            .map_or(0, |_| usize::from(count[0]).min(exp.plan.order.len()))
    }
    fn restore(&self, exp: &model::Experiment, result: &mut Execution) -> Result<usize> {
        let path = self.0.join("completed");
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(e.into()),
        };
        let (&n, data) = bytes.split_first().context("Empty checkpoint")?;
        let passes = usize::from(n);
        let prior: Execution =
            serde_json::from_slice(&zstd::bulk::decompress(data, crate::wire::RECORD_LIMIT)?)?;
        prior.validate(exp)?;
        if prior.issue(exp).is_some() {
            return Ok(0);
        }
        ensure!(
            passes <= exp.plan.order.len()
                && passes
                    == if exp.settings.launches_title() {
                        prior.measurements.len()
                    } else {
                        prior.preparations.len()
                    },
            "Incomplete checkpoint"
        );
        if self.unseeded(exp) {
            return Ok(0);
        }
        *result = prior;
        Ok(passes)
    }
    fn save(&self, passes: usize, result: &Execution) -> Result<()> {
        use std::io::Write;
        storage::folder(&self.0)?;
        let mut file = tempfile::NamedTempFile::new_in(&self.0)?;
        file.write_all(&[u8::try_from(passes)?])?;
        file.write_all(&zstd::bulk::compress(&serde_json::to_vec(result)?, 1)?)?;
        file.as_file().sync_all()?;
        file.persist(self.0.join("completed"))?;
        File::open(&self.0)?.sync_all()?;
        Ok(())
    }
}
pub(super) struct Build {
    pub(super) mesa: Option<crate::mesa::Artifact>,
    pub(super) binary: PathBuf,
    hash: String,
    revision: String,
}
impl Build {
    fn read(path: &Path) -> Result<Self> {
        let binary = path.join("pengvin");
        let hash = elf_digest(&binary, BINARY_BYTES, "invalid executable")?;
        let mut revision = String::new();
        regular(&path.join("revision"), 40)?.read_to_string(&mut revision)?;
        ensure!(model::hex(&revision, 40), "invalid local build revision");
        Ok(Self {
            mesa: None,
            binary,
            hash,
            revision,
        })
    }
}
impl Trace {
    fn report_error(&mut self, issue: ReportIssue) -> anyhow::Error {
        self.diagnosis.report_issue = Some(issue);
        if self.end == End::Completed {
            self.end = if matches!(issue, ReportIssue::Missing) {
                End::MissingReport
            } else {
                End::IncompleteEvidence
            };
        }
        anyhow::anyhow!(issue.label())
    }

    fn read_report(
        &mut self,
        services: &crate::Services,
        folder: &Path,
        revision: &str,
    ) -> Result<Report> {
        let file = regular(&folder.join("out/report.json"), 32 << 20).map_err(|error| {
            let missing = error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound);
            self.report_error(if missing {
                ReportIssue::Missing
            } else {
                ReportIssue::Unreadable
            })
        })?;
        (services.report)(file, revision).map_err(|issue| self.report_error(issue))
    }

    fn failure_reason(&self) -> Option<String> {
        if self.route_reason.is_some() || self.end != End::IncompleteEvidence {
            return self.route_reason.clone();
        }
        self.diagnosis.report_issue.map(|issue| issue.label().to_owned())
    }
}

fn check_pass(result: &mut Execution, exp: &Experiment, pass: usize) -> Result<()> {
    if let Some(reason) = result.pass_issue(exp, pass) {
        result.failure = Some(Failure::Incomplete);
        if let Some(trace) = result.traces.last_mut()
            && trace.end == End::Completed
        {
            trace.end = End::IncompleteEvidence;
            trace.route_reason = crate::evidence::route_reason(&reason);
        }
        anyhow::bail!(reason);
    }
    Ok(())
}

pub(crate) fn regular(path: &Path, limit: u64) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let m = file.metadata()?;
    ensure!(
        m.is_file() && m.nlink() == 1 && m.len() <= limit,
        "invalid output file"
    );
    Ok(file)
}

pub(crate) fn elf_digest(path: &Path, limit: u64, invalid: &'static str) -> Result<String> {
    let mut file = regular(path, limit)?;
    let mut magic = [0; 4];
    file.read_exact(&mut magic)?;
    ensure!(&magic == b"\x7fELF", invalid);
    Ok(blake3::Hasher::new()
        .update(&magic)
        .update_reader(file)?
        .finalize()
        .to_hex()
        .to_string())
}

async fn cancellable<T>(
    cancel: &mut watch::Receiver<bool>,
    future: impl std::future::Future<Output = T>,
) -> Result<T> {
    tokio::select! { biased;
        _ = cancel.wait_for(|v| *v) => anyhow::bail!("experiment interrupted"),
        value = future => Ok(value),
    }
}

fn build_size(root: &Path) -> Result<()> {
    fn scan(dir: File, budget: &mut u64, entries: &mut usize, depth: usize) -> Result<()> {
        ensure!(depth < 96, "build directory too deep");
        let path = format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(&dir));
        for item in fs::read_dir(path)? {
            let item = item?;
            let md = match item.metadata() {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            *entries = entries.checked_sub(1).context("too many build files")?;
            *budget = budget
                .checked_sub(md.blocks().saturating_mul(512))
                .context("build exceeded 16 GiB")?;
            if md.is_dir() {
                match File::options()
                    .read(true)
                    .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                    .open(item.path())
                {
                    Ok(child) => scan(child, budget, entries, depth + 1)?,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }
    scan(File::open(root)?, &mut (16 << 30), &mut 500_000, 0)
}

async fn disk_limit(root: Option<&Path>) -> Result<()> {
    let Some(path) = root else {
        return std::future::pending().await;
    };
    let mut tick = tokio::time::interval(Duration::from_secs(3));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        let path = path.to_owned();
        tokio::task::spawn_blocking(move || build_size(&path)).await??;
    }
}

pub(crate) async fn supervised<T>(
    child: &mut tokio::process::Child,
    cancel: &mut watch::Receiver<bool>,
    timeout: Duration,
    work: Option<&Path>,
    before_exit: impl std::future::Future<Output = Result<T>>,
) -> Result<()> {
    let run = async {
        before_exit.await?;
        let status = child.wait().await?;
        if !status.success() {
            return Err(anyhow::anyhow!("process failed").context(status));
        }
        Ok(())
    };
    let result = tokio::select! {
        biased;
        _=cancel.wait_for(|v|*v)=>Err(anyhow::anyhow!("experiment interrupted")),
        result=tokio::time::timeout(timeout,run)=>result.context("experiment timed out").and_then(std::convert::identity),
        limit=disk_limit(work)=>limit,
    };
    if let Err(error) = result {
        let _ = child.kill().await;
        return Err(error);
    }
    if let Some(work) = work {
        build_size(work)?;
    }
    Ok(())
}

impl Executor {
    pub fn new(
        services: crate::Services,
        profile: Profile,
        bases: Vec<Base>,
        toolchain: String,
    ) -> Result<Self> {
        storage::folder(&storage::cache())?;
        let hw = crate::hardware::detect(profile.gpu)?;
        let device = format!("{:?}:{}:{}", hw.vendor, hw.device, hw.driver);
        Ok(Self {
            device,
            hardware: hw,
            checkpoint: None,
            services,
            profile,
            bases,
            toolchain,
        })
    }
    pub fn hints(&self, exp: &Experiment) -> Result<Vec<String>> {
        (0..exp.plan.variants.len())
            .map(|i| {
                let settings = exp.config(i);
                let config = self.profile.benchmark_config(exp, &settings)?;
                let driver = exp
                    .settings
                    .mesa
                    .as_ref()
                    .map_or_else(String::new, |r| r.build_key(i));
                Ok(model::digest(&serde_json::to_vec(&(
                    &self.device,
                    driver,
                    config,
                    settings.precompile,
                    settings.parameters,
                    exp.settings.mode(),
                ))?))
            })
            .collect()
    }
    fn folder(&self) -> PathBuf {
        storage::cache().join("builds").join(&self.toolchain)
    }
    pub fn cached(&self) -> Vec<String> {
        fs::read_dir(self.folder())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|p| {
                let name = p.file_name().into_string().ok()?;
                (model::hex(&name, 40) && p.path().join("checksum").is_file()).then_some(name)
            })
            .take(32)
            .collect()
    }
    fn prune(&self, protected: &[&str]) {
        let mut entries: Vec<_> = fs::read_dir(storage::cache().join("builds"))
            .into_iter()
            .flatten()
            .flatten()
            .flat_map(|toolchain| {
                fs::read_dir(toolchain.path())
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(move |e| (toolchain.path(), e.path()))
            })
            .filter_map(|(toolchain, path)| {
                let meta = path.join("pengvin").metadata().ok()?;
                Some((
                    meta.modified().ok()?,
                    meta.len(),
                    toolchain == self.folder() && protected.iter().any(|n| path.ends_with(n)),
                    path,
                ))
            })
            .collect();
        entries.sort_by_key(|item| item.0);
        let mut bytes = entries.iter().map(|entry| entry.1).sum::<u64>();
        for (_, len, keep, path) in entries {
            if bytes <= CACHE_BYTES {
                break;
            }
            if !keep && fs::remove_dir_all(path).is_ok() {
                bytes -= len;
            }
        }
    }
    async fn build(
        &self,
        input: &Work<'_, impl Source + ?Sized>,
        which: usize,
        failure: &mut Option<Failure>,
        times: &mut crate::cache::Times,
        cancel: &mut watch::Receiver<bool>,
        progress: &mut impl FnMut(Stage, usize, usize, Option<Tasks>),
    ) -> Result<Build> {
        let builds = input.experiment.plan.builds();
        let content = &builds[which].content;
        let delta = &input.deltas[which];
        let folder = self.folder();
        storage::folder(&folder)?;
        let cached = folder.join(content);
        *failure = Some(Failure::Build);
        let driver = input.experiment.settings.mesa.as_ref();
        let mut mesa = driver.and_then(|p| p.cached(which));
        let mut existing = Build::read(&cached).ok().filter(|build| {
            build.revision == *content
                && fs::read_to_string(cached.join("checksum")).is_ok_and(|text| text == build.hash)
        });
        if let Some(build) = &existing {
            let _ = File::open(&build.binary)
                .and_then(|f| f.set_modified(std::time::SystemTime::now()));
        }
        if (driver.is_none() || mesa.is_some())
            && let Some(mut build) = existing.take()
        {
            build.mesa = mesa;
            return Ok(build);
        }
        *failure = Some(Failure::Source);
        progress(Stage::Downloading, which + 1, builds.len(), None);
        let bytes = cancellable(cancel, input.source.fetch(&delta.payload))
            .await?
            .context(SourceIssue("Could not download the source changes"))?;
        let base = self
            .bases
            .iter()
            .find(|b| b.id == delta.base)
            .context(SourceIssue("The installed source is no longer available"))?;
        let scratch = tempfile::tempdir_in(storage::cache())
            .context(SourceIssue("Could not create a temporary build folder"))?;
        let work = scratch.path();
        source::unpack(work, base, delta, &bytes, input.experiment.min_protocol)
            .context(SourceIssue("Could not unpack the source changes"))?;
        let extract = sandbox::extract(work, self.profile.compile_keep_free)
            .context(SourceIssue("Could not prepare the source sandbox"))?;
        crate::compiler::run(extract, work, cancel, Duration::from_secs(120), None::<fn(u64)>)
            .await
            .context(SourceIssue("Could not apply the source changes"))?;
        source::verify(&work.join("src"), content).context(SourceIssue(
            "The extracted source did not pass verification",
        ))?;
        if let Some(plan) = driver
            && mesa.is_none()
        {
            *failure = Some(Failure::Driver);
            progress(Stage::BuildingDriver, which + 1, builds.len(), None);
            let started = Instant::now();
            mesa = Some(
                plan.build(which, &self.profile, &work.join("src"), cancel)
                    .await?,
            );
            times.record("driver", millis(started));
        }
        if let Some(mut build) = existing {
            build.mesa = mesa;
            scratch.close()?;
            return Ok(build);
        }
        *failure = Some(Failure::Build);
        progress(Stage::Building, which + 1, builds.len(), None);
        if cached.exists() {
            fs::remove_dir_all(&cached)?;
        }
        let started = Instant::now();
        crate::compiler::run(
            sandbox::compile(work, content, self.profile.compile_keep_free)?,
            work,
            cancel,
            Duration::from_secs(1800),
            Some(|done| {
                progress(
                    Stage::Building,
                    which + 1,
                    builds.len(),
                    Some(Tasks::Build(done)),
                )
            }),
        )
        .await?;
        let output = work.join("output");
        ensure!(
            output.symlink_metadata()?.is_dir(),
            "invalid build directory"
        );
        let build = Build::read(&output)?;
        ensure!(build.revision == *content, "snapshot identity mismatch");
        let staged = tempfile::tempdir_in(&folder)?;
        fs::copy(&build.binary, staged.path().join("pengvin"))?;
        fs::set_permissions(
            staged.path().join("pengvin"),
            fs::Permissions::from_mode(0o500),
        )?;
        fs::write(staged.path().join("revision"), build.revision)?;
        fs::write(staged.path().join("checksum"), build.hash)?;
        fs::rename(staged.path(), &cached)?;
        scratch.close()?;
        times.record("build", millis(started));
        let mut build = Build::read(&cached)?;
        build.mesa = mesa;
        Ok(build)
    }
    pub async fn execute(
        &self,
        input: &Work<'_, impl Source + ?Sized>,
        mut cancel: watch::Receiver<bool>,
        mut progress: impl FnMut(Stage, usize, usize, Option<Tasks>),
    ) -> Execution {
        let mut result = Execution::failed(Failure::Source, None);
        let mut last = None;
        let mut report = |stage, step, total, tasks| {
            last = Some((stage, step));
            progress(stage, step, total, tasks);
        };
        let mut issue = None;
        let mut exit_code = None;
        match self
            .execute_inner(input, &mut report, &mut result, &mut cancel)
            .await
        {
            Ok(()) => {
                result.outcome = Outcome::Completed;
                result.failure = None;
            }
            Err(_) if *cancel.borrow() => {
                result.outcome = Outcome::Cancelled;
                result.failure = Some(Failure::Interrupted);
            }
            Err(error) => {
                exit_code = error.downcast_ref::<std::process::ExitStatus>().and_then(|s| s.code());
                issue = crate::evidence::route_reason(&error.to_string());
                if last.is_some_and(|(stage, _)| stage.is_build()) {
                    if let Ok(failure) = error.downcast::<crate::compiler::Failed>() {
                        result.build_log = Some(failure.log);
                    }
                } else if let Some(message) = error.downcast_ref::<SourceIssue>() {
                    issue = if let Some(failure) = error.downcast_ref::<crate::compiler::Failed>() {
                        crate::evidence::route_reason(&format!("{message}: {failure}"))
                    } else if let Some(reason) = crate::wire::download_reason(&error) {
                        Some(reason)
                    } else if let Some(reason) = error.downcast_ref::<std::io::Error>() {
                        crate::evidence::route_reason(&format!("{message}: {reason}"))
                    } else {
                        Some(message.0.to_owned())
                    };
                }
            }
        }
        let exp = input.experiment;
        if result.outcome != Outcome::Completed
            && let Some((stage, step)) = last
        {
            let mut stopped = model::Stopped::at(exp, stage, step);
            let trace = result
                .traces
                .get((step - 1) * exp.settings.traces_per_pass()..)
                .and_then(|traces| traces.last())
                .filter(|t| stage == Stage::Benchmarking && t.variant == stopped.variant);
            stopped.end = trace.map(|t| t.end);
            stopped.diagnosis = trace.map(|t| t.diagnosis.clone());
            stopped.reason = trace.and_then(Trace::failure_reason).or(issue);
            stopped.exit_code = trace.and_then(|t| t.exit_code).or(exit_code);
            stopped.diagnostic = trace.is_some_and(|t| t.diagnostic);
            result.stopped = Some(stopped);
        }
        result
    }
    async fn execute_inner(
        &self,
        input: &Work<'_, impl Source + ?Sized>,
        progress: &mut impl FnMut(Stage, usize, usize, Option<Tasks>),
        result: &mut Execution,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<()> {
        let exp = input.experiment;
        exp.validate()?;
        let snapshots = exp.plan.builds();
        ensure!(
            snapshots.len() == input.deltas.len()
                && snapshots
                    .iter()
                    .zip(input.deltas)
                    .all(|(s, d)| s.deltas.contains(d)),
            "source offer did not match"
        );
        let root = storage::cache();
        storage::folder(&storage::state())?;
        let _gpu = storage::lock(&storage::state().join("run.lock"))?
            .context("the title is already running")?;
        let _active = storage::lock(&root.join("execute.lock"))?
            .context("an experiment is already running")?;
        let resume = match &self.checkpoint {
            Some(c) => match c.restore(exp, result) {
                Ok(n) => n,
                Err(error) => {
                    eprintln!("Could not resume the saved passes: {error}");
                    c.clear();
                    0
                }
            },
            None => 0,
        };
        let save = |passes, result: &Execution| match &self.checkpoint {
            Some(c) => c.save(passes, result),
            None => Ok(()),
        };
        if resume == exp.plan.order.len() {
            return Ok(());
        }
        let story = if let Some(payload) = &exp.save {
            result.failure = Some(Failure::Source);
            progress(Stage::Downloading, 1, snapshots.len(), None);
            let save = match crate::save::Save::cached() {
                Some(save) => save,
                None => {
                    let bytes = cancellable(cancel, input.source.fetch(payload))
                        .await?
                        .context(SourceIssue("Could not download the benchmark save"))?;
                    crate::save::Save::cache(bytes)
                        .context(SourceIssue("Could not verify or store the benchmark save"))?
                }
            };
            Some(save)
        } else {
            None
        };
        let view = tempfile::tempdir_in(root)?;
        let view = view.path();
        result.failure = Some(Failure::Build);
        let mut times = crate::cache::Times::read(&self.hardware);
        let remaining = &exp.plan.order[resume..];
        let mut builds = std::collections::HashMap::new();
        for &index in remaining {
            if builds.contains_key(&index) {
                continue;
            }
            let build = self
                .build(
                    input,
                    index,
                    &mut result.failure,
                    &mut times,
                    cancel,
                    progress,
                )
                .await?;
            builds.insert(index, build);
        }
        if let Some(plan) = &exp.settings.mesa {
            crate::mesa::prune(plan);
        }
        self.prune(
            &snapshots
                .iter()
                .map(|s| s.content.as_str())
                .collect::<Vec<_>>(),
        );
        let mode = exp.settings.mode();
        let study = &exp.settings;
        let order = &exp.plan.order;
        let configs = exp
            .configs()
            .iter()
            .map(|config| self.profile.benchmark_config(exp, config))
            .collect::<Result<Vec<_>>>()?;
        let runner = |v: usize| Runner {
            view,
            profile: &self.profile,
            config: &configs[v],
            exp,
            variant: v,
            first: match exp.plan.variants[v].config.precompile {
                Some(Precompile::First) => true,
                Some(Precompile::All | Precompile::Off) => false,
                None => {
                    mode == Mode::FirstUse
                        || (mode == Mode::Performance && self.hardware.vendor == model::Vendor::Nvidia)
                }
            },
            timeout: study.timeout,
        };
        if study.probe() {
            for (pass, &variant) in order.iter().enumerate().skip(resume) {
                result.failure = Some(Failure::Shaders);
                let run = runner(variant);
                progress(Stage::PreparingShaders, pass + 1, order.len(), None);
                let started = Instant::now();
                let mut prep = run.preparation(&builds[&variant]);
                let indices: Vec<_> = if study.scenario == Scenario::Device {
                    vec![None]
                } else {
                    study.shaders.iter().copied().map(Some).collect()
                };
                let mut incomplete = None;
                for index in indices {
                    let work = run.folder()?;
                    let start = Instant::now();
                    let mut sample = Probe {
                        index,
                        ..Default::default()
                    };
                    let mut readings = Readings::default();
                    let outcome = run
                        .invoke(
                            &builds[&variant],
                            work.path(),
                            Phase::Probe(index),
                            cancel,
                            &mut readings,
                            |e| {
                                sample.read(e);
                                Ok(())
                            },
                        )
                        .await;
                    exp.compact_readings(&mut readings, Scope::Probe, None);
                    if prep.probes.is_empty() {
                        prep.readings.configuration = std::mem::take(&mut readings.configuration);
                    } else if readings.configuration == prep.readings.configuration {
                        readings.configuration.clear();
                    }
                    sample.readings = readings;
                    sample.elapsed_ms = millis(start);
                    sample.finished = outcome.is_ok()
                        && sample.micros.is_some()
                        && (index.is_none() || sample.hash.is_some());
                    prep.peak_ram = prep.peak_ram.max(sample.peak_ram);
                    if !sample.finished {
                        prep.failed += 1;
                        incomplete = Some(outcome.err().unwrap_or_else(|| anyhow::anyhow!("The probe ended without reporting a measurement")));

                    } else if sample.cached {
                        prep.cached += 1;
                    } else if index.is_some() {
                        prep.compiled += 1;
                    }
                    if sample.finished {
                        times.record(
                            &index.map_or_else(|| "device".into(), |i| format!("shader:{i}")),
                            sample.elapsed_ms,
                        );
                    }
                    prep.probes.push(sample);
                    if incomplete.is_some() || *cancel.borrow() {
                        break;
                    }
                }
                prep.millis = millis(started);
                prep.ready = prep.failed == 0;
                result.preparations.push(prep);
                ensure!(!*cancel.borrow(), "interrupted");
                if let Some(error) = incomplete {
                    return Err(error);
                }
                if result.preparations.iter().all(|p| p.ready) {
                    save(pass + 1, result)?;
                }
            }
            ensure!(result.preparations.iter().all(|p| p.ready), "probe failed");
            return Ok(());
        }
        let mut caches = std::collections::HashMap::<usize, PathBuf>::new();

        result.failure = Some(Failure::Shaders);
        let store = Store::open()?;
        if study.warm() {
            let hints = self.hints(exp)?;
            for v in 0..snapshots.len() {
                let Some(build) = builds.get(&v) else {
                    continue;
                };
                let mut report =
                    |tasks| progress(Stage::PreparingShaders, v + 1, snapshots.len(), tasks);
                report(None);
                let run = runner(v);
                let key = run.identify(build, cancel).await?;
                let seed = (0..v)
                    .rev()
                    .filter(|&i| hints[i] == hints[v])
                    .find_map(|i| caches.get(&i))
                    .map(|path| path.join("PengVIn"))
                    .or_else(|| build.mesa.is_none().then(|| self.profile.shader_cache.clone()));
                let cache = store
                    .select(&key, &build.revision, seed, self.profile.mesa.is_none(), cancel)
                    .await?;
                let phase = if !exp.config(v).precompile_off()
                    && caches.values().any(|p| p == &cache)
                {
                    Phase::Verify(&cache)
                } else {
                    Phase::Prepare(&cache)
                };
                let (prep, status) = run.prepare(build, phase, cancel, report).await?;
                let ready = prep.ready;
                if ready {
                    times.record(study.prep_key(prep.reused, false), prep.millis);
                }
                if result.preparations.len() == v {
                    result.preparations.push(prep);
                }
                status?;
                store.remember(&cache, &hints[v])?;
                caches.insert(v, cache);
            }
        }
        let seed = match &self.checkpoint {
            Some(c) if study.cache == Policy::Incremental => c.seed(),
            _ => view.join("seed"),
        };
        if study.cache == Policy::Incremental && resume == 0 {
            if seed.exists() {
                fs::remove_dir_all(&seed)?;
            }
            storage::folder(&seed)?;
        }
        let runs = study.traces_per_pass();
        let budget = 11_000_000 / order.len() / runs;
        let interval_limit = exp.plan.frame_limit();
        for (pass, &variant) in order.iter().enumerate().skip(resume) {
            let compiled = &builds[&variant];
            let run = runner(variant);
            let cold;
            let cache = if study.warm() {
                &caches[&variant]
            } else {
                result.failure = Some(Failure::Shaders);
                cold = tempfile::tempdir_in(view)?;
                let mut report =
                    |tasks| progress(Stage::PreparingShaders, pass + 1, order.len(), tasks);
                report(None);
                let phase = if study.cache == Policy::Incremental {
                    if pass == 0 {
                        Phase::Prepare(&seed)
                    } else {
                        Phase::Update(&seed)
                    }
                } else {
                    Phase::Prepare(cold.path())
                };
                let (prep, status) = run.prepare(compiled, phase, cancel, report).await?;
                let ready = (!prep.reused || study.cache == Policy::Incremental) && prep.ready;
                if ready {
                    times.record(
                        study.prep_key(false, study.cache == Policy::Incremental && pass > 0),
                        prep.millis,
                    );
                }
                result.preparations.push(prep);
                status?;
                ensure!(ready, "A cold run reused a previous shader cache");
                if mode == Mode::Compilation {
                    save(pass + 1, result)?;
                    continue;
                }
                cold.path()
            };
            result.failure = Some(Failure::Benchmark);
            for diag in [false, true].into_iter().take(runs) {
                let mut report = |frames, expected, route| {
                    progress(
                        Stage::Benchmarking,
                        pass + 1,
                        order.len(),
                        Some(Tasks::Benchmark {
                            frames,
                            expected,
                            route,
                        }),
                    );
                };
                let mut expected = times.pass_seconds(exp, variant, diag);
                report(0, expected, None);
                let mut route = None;
                let mut route_start = None;
                let folder = run.folder()?;
                (self.profile.install_profile)(
                    &self.profile.game,
                    &folder.path().join("data/saves"),
                    story.as_ref().map(crate::save::Save::blobs),
                )
                .context("Could not prepare the isolated benchmark profile")?;
                let started = Instant::now();
                let mut startup_ms = 0;
                let mut capture = Capture::new(study, variant, budget, diag);
                let mut remaining = exp.plan.pixel_budget();
                let mut reported = 0;
                let mut frames = 0;
                let phase = if study.native() {
                    Phase::Native(
                        cache,
                        study.scenario,
                        diag,
                        study.collect.contains(&Collector::Gpu),
                        &study.shaders,
                    )
                } else if diag {
                    Phase::Diagnostics(cache)
                } else {
                    Phase::Measure(cache)
                };
                let mut readings = Readings::default();
                let status = run
                    .invoke(compiled, folder.path(), phase, cancel, &mut readings, |event| {
                        if matches!(&event,Event::Phase{phase,state} if state=="started" && phase=="warmup")
                            && startup_ms == 0
                        {
                            startup_ms = millis(started);
                        }
                        if let Event::Picture {source} = event {
                            use base64::Engine;
                            ensure!(!diag && source.iter().all(crate::evidence::side), "unexpected capture");
                            let index = capture.data.pictures.len();
                            let shot = study.shots.get(index).context("unexpected capture")?;
                            let mut picture = crate::evidence::Picture {source,area: shot.region(source),rgb:None};
                            let count = picture.pixels();
                            if count > 0 && count <= remaining {
                                let bytes = count * 3;
                                let mut buf = Vec::with_capacity(bytes);
                                let path = folder.path().join(format!("out/frame{index:02}.rgb"));
                                regular(&path,bytes as u64)?.take(bytes as u64).read_to_end(&mut buf)?;
                                ensure!(buf.len()==bytes, "incomplete image");
                                picture.rgb = Some(base64::engine::general_purpose::STANDARD.encode(buf));
                                remaining -= count;
                            }
                            capture.data.pictures.push(picture);
                            return Ok(());
                        }
                        let previous = route;
                        if let Event::RouteProgress { permille } = event
                            && permille <= 1000 && route.is_none_or(|p| permille > p)
                        {
                            let now = started.elapsed();
                            let start = *route_start.get_or_insert(now);
                            route = Some(permille);
                            if permille >= 50 {
                                let lap = (now - start).as_millis() as u64;
                                expected = (start.as_secs() + lap.div_ceil(u64::from(permille))).clamp(1, study.timeout);
                            }
                        }
                        capture.event(event)?;
                        let elapsed = started.elapsed().as_secs();
                        if route != previous || (capture.frames_seen > frames && (frames == 0 || elapsed > reported)) {
                            reported = elapsed;
                            frames = capture.frames_seen;
                            report(frames, expected, route);
                        }
                        Ok(())
                    })
                    .await;
                let trace = &mut capture.data;
                exp.compact_readings(
                    &mut readings,
                    if diag { Scope::Diagnostic } else { Scope::Run },
                    trace.measured(),
                );
                trace.readings = readings;
                if let Some(exit) = status
                    .as_ref()
                    .err()
                    .and_then(|e| e.downcast_ref::<std::process::ExitStatus>())
                {
                    trace.exit_code = trace.exit_code.or_else(|| exit.code());
                }
                if let Err(error) = &status
                    && trace.route_reason.is_none()
                    && matches!(trace.end, End::Unknown | End::Failed)
                {
                    trace.route_reason = crate::evidence::route_reason(&error.to_string());
                }
                if trace.end == End::Unknown {
                    trace.end = if *cancel.borrow() {
                        End::Interrupted
                    } else if status.is_ok() && study.native() && !trace.route_completed {
                        End::RouteLost
                    } else if status.is_ok() || (!study.native() && trace.route_completed) {
                        End::Completed
                    } else if started.elapsed().as_secs() >= study.timeout {
                        End::Timeout
                    } else {
                        End::Failed
                    };
                }
                let seconds = started.elapsed().as_secs();
                trace.diagnosis.elapsed_ms = millis(started);
                trace.diagnosis.frames = capture.frames_seen;
                trace.diagnosis.rejected = trace.rejected;
                trace.diagnosis.lost = trace.lost;
                trace.driver_writes_bytes =
                    crate::cache::driver_bytes(&folder.path().join("writes"));
                let completed = trace.route_completed && trace.end == End::Completed;
                let visual = if study.shots.is_empty() {
                    trace.rgb_320x180.is_some()
                } else {
                    trace.pictures.len() == study.shots.len()
                };
                trace.compact(interval_limit);
                result.traces.push(capture.data);
                let trace = result.traces.last_mut().unwrap();
                if diag {
                    if !study.native() && trace.end != End::Completed {
                        trace.read_report(&self.services, folder.path(), &compiled.revision)?;
                    }
                    if !completed {
                        status?;
                    }
                    ensure!(
                        trace.end == End::Completed && (!study.native() || completed),
                        "incomplete diagnostic route"
                    );
                    check_pass(result, exp, pass)?;
                    times.record_pass(exp, variant, true, millis(started));
                    continue;
                }
                let mut output = if study.native() {
                    let effective = trace.observed.clone().unwrap_or_default();
                    startup_ms = trace.start_us.unwrap_or_default() / 1000;
                    Report {
                        valid: completed,
                        settings: effective,
                        measured_ms: trace
                            .end_us
                            .unwrap_or_default()
                            .saturating_sub(trace.start_us.unwrap_or_default())
                            / 1000,
                        intervals_ns: capture.intervals,
                        peak_vram: trace
                            .memory
                            .iter()
                            .filter_map(|r| r[2])
                            .max()
                            .unwrap_or_default(),
                        peak_ram: trace
                            .memory
                            .iter()
                            .filter_map(|r| r[1])
                            .max()
                            .unwrap_or_default(),
                    }
                } else {
                    trace.read_report(&self.services, folder.path(), &compiled.revision)?
                };
                if !study.collect.contains(&Collector::Frames) {
                    output.intervals_ns.clear();
                }
                if !study.collect.contains(&Collector::Memory) {
                    output.peak_ram = 0;
                    output.peak_vram = 0;
                }
                let overflow =
                    capture.overflow || output.intervals_ns.len() > crate::evidence::MAX_FRAMES;
                if overflow {
                    output.intervals_ns.clear();
                }
                let mut settings = output.settings;
                if let Some(preset) = trace.readings.configuration.get("graphics.preset") {
                    settings.preset = Some(preset.clone());
                }
                settings.profile_hash = model::digest(configs[variant].as_bytes());
                if !settings.labels_ok() {
                    return Err(trace.report_error(ReportIssue::InvalidSettings));
                }
                let missing = if overflow {
                    Some("The recording exceeded the frame limit")
                } else if !output.valid {
                    Some("The benchmark did not finish recording the measurement")
                } else if mode == Mode::FirstUse && startup_ms == 0 {
                    Some("The title did not report its startup time")
                } else if study.scenario == Scenario::Visual && !visual {
                    Some("The benchmark did not capture all requested images")
                } else {
                    None
                };
                let valid = missing.is_none();
                if let Some(reason) = missing
                    && matches!(trace.end, End::Completed | End::IncompleteEvidence)
                {
                    trace.end = End::IncompleteEvidence;
                    trace.route_reason.get_or_insert_with(|| reason.into());
                }
                let mut measurement = Measurement {
                    full: None,
                    startup_ms,
                    measured_ms: output.measured_ms,
                    variant,
                    snapshot: snapshots[variant].content.clone(),
                    settings,
                    valid,
                    intervals_ns: output.intervals_ns,
                    peak_vram: output.peak_vram,
                    peak_ram: output.peak_ram,
                    seconds,
                };
                measurement.compact(interval_limit);
                result.measurements.push(measurement);
                if !valid {
                    result.failure = Some(Failure::Incomplete);
                }
                ensure!(valid, "incomplete route");
                if status.is_err() && !completed {
                    status?;
                }
                check_pass(result, exp, pass)?;
                times.record_pass(exp, variant, false, millis(started));
            }
            save(pass + 1, result)?;
        }
        Ok(())
    }
}

pub struct Report {
    pub measured_ms: u64,
    pub settings: Effective,
    pub valid: bool,
    pub intervals_ns: Vec<u64>,
    pub peak_vram: u64,
    pub peak_ram: u64,
}

fn millis(started: Instant) -> u64 {
    (started.elapsed().as_millis() as u64).max(1)
}

struct Runner<'a> {
    exp: &'a Experiment,
    variant: usize,
    view: &'a Path,
    config: &'a str,
    profile: &'a Profile,
    first: bool,
    timeout: u64,
}

impl<'a> Runner<'a> {
    fn setup(&self) -> &'a model::Config {
        &self.exp.plan.variants[self.variant].config
    }
    fn preparation(&self, build: &Build) -> Preparation {
        Preparation {
            variant: self.variant,
            snapshot: self.exp.plan.variants[self.variant].build.content.clone(),
            driver_binary: build.mesa.as_ref().map(|r| r.digest.clone()),
            ..Default::default()
        }
    }
    fn folder(&self) -> Result<tempfile::TempDir> {
        let folder = tempfile::tempdir_in(self.view)?;
        fs::create_dir(folder.path().join("out"))?;
        fs::write(folder.path().join("config.toml"), self.config)?;
        Ok(folder)
    }
    async fn invoke(
        &self,
        build: &Build,
        work: &Path,
        phase: Phase<'_>,
        cancel: &mut watch::Receiver<bool>,
        readings: &mut Readings,
        mut event: impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        let seconds = match phase {
            Phase::Identify | Phase::Verify(_) => 120,
            Phase::Prepare(_) | Phase::Update(_) => 16 * 3600,
            Phase::Measure(_) | Phase::Diagnostics(_) | Phase::Native(..) | Phase::Probe(_) => {
                self.timeout
            }
        };
        let config = self.setup();
        let settings = &self.exp.settings;
        let scope = match phase {
            Phase::Identify => settings.configuration.then_some(Scope::Prepare),
            Phase::Probe(_) => Some(Scope::Probe),
            Phase::Update(_) | Phase::Prepare(_) | Phase::Verify(_) => Some(Scope::Prepare),
            Phase::Diagnostics(_) | Phase::Native(_, _, true, ..) => Some(Scope::Diagnostic),
            Phase::Measure(_) | Phase::Native(_, _, false, ..) => Some(Scope::Run),
        };
        let instruments =
            scope.and_then(|s| settings.instruments(s, config, self.exp.plan.pixel_budget()));
        let count = instruments.as_ref().map_or(0, |i| i.metrics.len());
        let display = crate::display::Display::open()?;
        let mut child = sandbox::benchmark(
            work,
            build,
            self.profile,
            phase,
            self.first,
            instruments,
            &display,
        )?
        .spawn()?;
        let pipe = child
            .stdout
            .take()
            .context("benchmark events unavailable")?;
        let stderr = child.stderr.take().context("benchmark errors unavailable")?;
        let mut errors = String::new();
        let mut refusal = None;
        let mut header_received = false;
        let events = async {
                use tokio::io::AsyncReadExt;
                let mut reader = BufReader::new(pipe);
                let mut line = Vec::new();
                use pengvin_core::measurement::{Header, VERSION};
                (&mut reader)
                    .take(1024)
                    .read_until(b'\n', &mut line)
                    .await?;
                if line.is_empty() {
                    return Ok(());
                }
                header_received = true;
                let header: Header = serde_json::from_slice(&line).context("Invalid measurement header")?;
                ensure!(
                    header.version == VERSION && header.revision == build.revision,
                    "unexpected measurement runtime"
                );
                loop {
                    line.clear();
                    if (&mut reader)
                        .take(1 << 20)
                        .read_until(b'\n', &mut line)
                        .await?
                        == 0
                    {
                        break;
                    }
                    ensure!(line.ends_with(b"\n"), "incomplete measurement event");
                    match serde_json::from_slice(&line)? {
                        Event::Readings { data } => {
                            study::receive(readings, data, count, settings.configuration)?
                        }
                        Event::Refused { kind, code, message } => {
                            refusal.get_or_insert_with(|| format!("{kind} ({code}): {message}"));
                        }
                        other => event(other)?,
                    }
                }
                Ok::<(), anyhow::Error>(())
        };
        let capture = async {
            tokio::try_join!(events, crate::compiler::drain(stderr, &mut errors, |line| {
                let text = String::from_utf8_lossy(line);
                let line = text.trim_start();
                (line.starts_with("pengvin:") || line.starts_with("bwrap:") || line.starts_with("error:") || line.starts_with("Error:") || line.contains("panicked at") || line.contains("assertion failed") || line.starts_with("Failed to ") || line.contains("VK_ERROR_")).then(|| text.into_owned())
            }))
        };
        let result = supervised(&mut child, cancel, Duration::from_secs(seconds), None, capture).await;
        let scratch = work.join("scratch/work");
        if scratch.is_dir() {
            fs::set_permissions(scratch, fs::Permissions::from_mode(0o700))?;
        }
        if let Some(message) = refusal {
            return Err(result.err().unwrap_or_else(|| anyhow::anyhow!("refused")).context(message));
        }
        result.map_err(|error| {
            if error.downcast_ref::<std::process::ExitStatus>().is_some() {
                let detail = errors.lines().rev().find_map(crate::evidence::route_reason);
                let message = match detail {
                    Some(detail) => format!("{detail} ({error})"),
                    None => format!("The process ended with {error}"),
                };
                error.context(message)
            } else { error }
        })?;
        ensure!(header_received, "The process ended before starting the measurement");
        Ok(())
    }
    async fn identify(&self, build: &Build, cancel: &mut watch::Receiver<bool>) -> Result<String> {
        let work = self.folder()?;
        let mut key = None;
        self.invoke(
            build,
            work.path(),
            Phase::Identify,
            cancel,
            &mut Readings::default(),
            |e| {
                if let Event::ShaderKey { digest } = e
                    && model::hex(&digest, 64)
                {
                    let config = self.setup();
                    let mut id = format!("{}:{digest}", self.first);
                    if let Some(driver) = &build.mesa {
                        id.push_str(&driver.digest);
                    }
                    if config.precompile_off() {
                        id.push_str(":off");
                    }
                    if !config.parameters.is_empty() {
                        id.push_str(&model::digest(&serde_json::to_vec(&config.parameters)?));
                    }
                    key = Some(id);
                }
                Ok(())
            },
        )
        .await?;
        key.context("missing shader identity")
    }
    async fn prepare(
        &self,
        build: &Build,
        phase: Phase<'_>,
        cancel: &mut watch::Receiver<bool>,
        mut progress: impl FnMut(Option<Tasks>),
    ) -> Result<(Preparation, Result<()>)> {
        let work = self.folder()?;
        let base = match phase {
            Phase::Prepare(path) | Phase::Verify(path) | Phase::Update(path) => path,
            _ => anyhow::bail!("invalid preparation phase"),
        };
        let mut prep = Preparation {
            driver_base_bytes: crate::cache::driver_bytes(base),
            overlay: !matches!(phase, Phase::Prepare(_)),
            ..self.preparation(build)
        };
        let started = Instant::now();
        let mut finished = false;
        let mut last = None;
        let mut at_end = false;
        let verify = matches!(phase, Phase::Verify(_));
        let status = self
            .invoke(
                build,
                work.path(),
                phase,
                cancel,
                &mut prep.readings,
                |value| {
                    match value {
                        Event::Phase { phase, state }
                            if phase == "shaders" && state == "started" =>
                        {
                            ensure!(!verify, "shader cache changed between versions");
                        }
                        Event::Shaders(shaders) => {
                            let Shaders { done, total, .. } = shaders;
                            if total == 0 || done > total || total > 100_000_000 {
                                return Ok(());
                            }
                            ensure!(
                                shaders.seconds <= 86400
                                    && shaders.work_total <= u64::MAX / 86400
                                    && shaders.work_done <= shaders.work_total
                                    && [shaders.compiled, shaders.failed, shaders.cached]
                                        .into_iter()
                                        .all(|n| n <= 100_000_000),
                                "invalid progress"
                            );
                            prep.compiled = shaders.compiled;
                            prep.cached = shaders.cached;
                            prep.failed = shaders.failed;
                            if last.is_none_or(|when: Instant| {
                                when.elapsed() >= Duration::from_millis(200)
                            }) || (done == total && !at_end)
                            {
                                at_end = done == total;
                                progress(Some(Tasks::Shaders(shaders)));
                                last = Some(Instant::now());
                            }
                        }
                        Event::Prepared {
                            ready,
                            reused,
                            peak_ram,
                        } => {
                            prep.ready = ready;
                            prep.reused = reused;
                            prep.peak_ram = peak_ram;
                            finished = true;
                        }
                        _ => (),
                    }
                    Ok(())
                },
            )
            .await;
        self.exp
            .compact_readings(&mut prep.readings, Scope::Prepare, None);
        prep.millis = millis(started);
        prep.driver_result_bytes = if prep.overlay {
            crate::cache::driver_bytes(&work.path().join("writes"))
        } else {
            crate::cache::driver_bytes(base)
        };
        let status = status.and_then(|()| {
            ensure!(finished, "The shader process ended without a preparation report");
            ensure!(prep.failed == 0, "{} shaders failed to compile", prep.failed);
            ensure!(prep.ready, "The shader cache was not ready after preparing {} shaders", prep.compiled + prep.cached);
            ensure!(!verify || prep.reused, "The shader cache changed between setups");
            Ok(())
        });
        prep.ready = status.is_ok();
        Ok((prep, status))
    }
}

use crate::{
    model::{self, Estimate, Experiment, Mode, Offer, Scenario},
    storage,
};
use anyhow::{Context, Result};
use std::{
    collections::HashSet,
    fs::{self, File},
    path::{Path, PathBuf},
    time::SystemTime,
};

const QUOTA: u64 = 24 << 30;
const MAX_SETS: usize = 24;

fn root() -> PathBuf {
    storage::cache().join("shader-sets")
}

fn sets() -> impl Iterator<Item = PathBuf> {
    fs::read_dir(root())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            (e.file_type().ok()?.is_dir() && model::hex(e.file_name().to_str()?, 64))
                .then(|| e.path())
        })
}

fn directory(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
}

fn bytes(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let mut pending = vec![path.to_path_buf()];
    let mut size = 0u64;
    while let Some(dir) = pending.pop() {
        for item in fs::read_dir(dir).into_iter().flatten().flatten() {
            let Ok(m) = item.metadata() else { continue };
            size = size.saturating_add(m.blocks().saturating_mul(512));
            if m.is_dir() {
                pending.push(item.path());
            }
        }
    }
    size
}

fn disposable() -> Result<Vec<PathBuf>> {
    let root = storage::cache();
    if !root.try_exists()? { return Ok(Vec::new()); }
    let mut dirs = Vec::new();
    for item in fs::read_dir(root)? {
        let item = item?;
        if !item.file_type()?.is_dir() { continue; }
        let name = item.file_name();
        let Some(name) = name.to_str() else { continue; };
        let path = item.path();
        if matches!(name, "builds" | "shader-sets" | "radv" | "nvk")
            || (name.strip_prefix(".tmp").is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_alphanumeric()))
                && path.join("base.tar").is_file() && path.join("source.diff").is_file())
        {
            dirs.push(path);
        }
    }
    Ok(dirs)
}

pub fn cache_size() -> Result<u64> {
    Ok(disposable()?.iter().map(|path| bytes(path)).sum())
}

pub fn clear_cache() -> Result<()> {
    let root = storage::cache();
    if !root.try_exists()? { return Ok(()); }
    let _lock = storage::lock(&root.join("execute.lock"))?.context("An experiment is using the cache.")?;
    for dir in disposable()? {
        fs::remove_dir_all(dir).context("Could not clear the experiment cache.")?;
    }
    Ok(())
}

pub fn driver_bytes(path: &Path) -> Option<u64> {
    let mut size = None;
    for name in [
        "nvidia",
        "mesa_shader_cache",
        "mesa_shader_cache_db",
        "mesa_shader_cache_sf",
        "AMD",
        "PengVIn/nvidia",
        "PengVIn/mesa",
    ] {
        let dir = path.join(name);
        if directory(&dir) {
            size = Some(size.unwrap_or(0u64).saturating_add(bytes(&dir)));
        }
    }
    size
}

fn evict() {
    let mut entries: Vec<_> = sets()
        .map(|dir| {
            let used = dir
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (used, dir)
        })
        .collect();
    entries.sort_unstable_by_key(|(at, _)| std::cmp::Reverse(*at));
    let mut remaining = QUOTA;
    for (n, (_, dir)) in entries.into_iter().enumerate() {
        let size = bytes(&dir);
        if n >= MAX_SETS || size > remaining {
            let _ = fs::remove_dir_all(dir);
        } else {
            remaining -= size;
        }
    }
}

fn stamps(source: &Path) -> Vec<(&'static str, [u8; 33])> {
    use std::io::Read;
    let dir = source.join("shader-objects");
    if !directory(&dir) {
        return Vec::new();
    }
    ["first-uses.stamp", "precompile-complete.stamp"]
        .into_iter()
        .filter_map(|name| {
            let mut file = crate::executor::regular(&dir.join(name), 33).ok()?;
            let mut bytes = [0; 33];
            file.read_exact(&mut bytes).ok()?;
            (bytes[32] <= 1).then_some((name, bytes))
        })
        .collect()
}

fn import(
    source: &Path,
    destination: &Path,
    nvidia: bool,
    cancel: &tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let title = destination.join("PengVIn");
    let markers = stamps(source);
    let mut complete = !markers.is_empty();
    let mut binaries = false;
    let mut pending = vec![PathBuf::from("shader-objects"), PathBuf::from("shaders")];
    if nvidia {
        pending.push(PathBuf::from("nvidia"));
    }
    let mut budget = QUOTA / 2;
    let mut remaining = 500_000usize;
    while let Some(relative) = pending.pop() {
        let dir = source.join(&relative);
        if !directory(&dir) {
            complete = false;
            continue;
        }
        let driver = relative.starts_with("nvidia");
        let objects = relative.starts_with("shader-objects");
        let depth = relative.components().count();
        let out = title.join(&relative);
        let mut created = false;
        for entry in fs::read_dir(dir)? {
            if *cancel.borrow() {
                anyhow::bail!("shader import stopped");
            }
            if remaining == 0 || budget == 0 {
                return Ok(());
            }
            remaining -= 1;
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let kind = entry.file_type()?;
            if kind.is_dir() {
                if (driver && depth < 5)
                    || (objects
                        && match depth {
                            1 => name
                                .strip_prefix("v2-")
                                .or_else(|| name.strip_prefix("spirv-v1-"))
                                .is_some_and(|id| model::hex(id.trim_end_matches("-merged"), 16)),
                            2 => model::hex(name, 2),
                            _ => false,
                        })
                {
                    pending.push(relative.join(name));
                }
                continue;
            }
            if !kind.is_file() {
                complete = false;
                continue;
            }
            let wanted = if driver {
                name.ends_with(".bin")
                    || name.ends_with(".toc")
                    || model::hex(name, 32)
                    || model::hex(name, 40)
            } else if objects {
                (depth == 1 && name == "literal-generation")
                    || name.strip_suffix(".sobj").is_some_and(|id| model::hex(id, 64))
            } else {
                matches!(name, "literal-samplers.bin" | "literal-samplers.backup")
                    || (!markers.is_empty()
                        && matches!(
                            name,
                            "first-use.bin"
                                | "first-use-masked.bin"
                                | "native-roots.bin"
                                | "origins.bin"
                        ))
            };
            if !wanted {
                continue;
            }
            let Ok(file) = File::options()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(entry.path())
            else {
                complete = false;
                continue;
            };
            let metadata = file.metadata()?;
            if !metadata.is_file() || metadata.len() > budget {
                complete = false;
                continue;
            }
            if !created {
                storage::folder(&out)?;
                created = true;
            }
            let mut target = File::create_new(out.join(name))?;
            let copied = std::io::copy(&mut file.take(metadata.len()), &mut target)?;
            anyhow::ensure!(
                copied == metadata.len(),
                "shader cache changed during import"
            );
            budget -= copied;
            binaries |= copied > 0 && (objects || (driver && !name.ends_with(".toc")));
        }
    }
    if complete
        && binaries
        && title.join("shaders/first-use.bin").is_file()
        && markers == stamps(source)
    {
        let dir = title.join("shader-objects");
        storage::folder(&dir)?;
        for (name, bytes) in markers {
            fs::write(dir.join(name), bytes)?;
        }
    }
    Ok(())
}

pub struct Store;
impl Store {
    pub fn open() -> Result<Self> {
        storage::folder(&root())?;
        Ok(Self)
    }
    pub async fn select(
        &self,
        key: &str,
        revision: &str,
        source: Option<PathBuf>,
        nvidia: bool,
        cancel: &tokio::sync::watch::Receiver<bool>,
    ) -> Result<PathBuf> {
        let dir = root().join(model::digest(key.as_bytes()));
        let cache = dir.join("cache");
        if !dir.try_exists()? {
            let old_key = format!("{revision}:{key}");
            let old = root().join(model::digest(old_key.as_bytes()));
            if old.join("cache").is_dir() {
                fs::rename(old, &dir)?;
            }
        }
        storage::folder(&dir)?;
        if !cache.exists() && let Some(source) = source {
            let stop = cancel.clone();
            let dest = cache.clone();
            tokio::task::spawn_blocking(move || -> Result<()> {
                let staged = tempfile::tempdir_in(dest.parent().unwrap())?;
                if import(&source, staged.path(), nvidia, &stop).is_ok() {
                    fs::rename(staged.path(), dest)?;
                }
                Ok(())
            })
            .await??;
            anyhow::ensure!(!*cancel.borrow(), "experiment interrupted");
        }
        storage::folder(&cache)?;
        File::open(&dir)?.set_modified(SystemTime::now())?;
        Ok(cache)
    }
    pub fn remember(&self, path: &Path, hint: &str) -> Result<()> {
        let dir = path.parent().unwrap();
        let file = dir.join("ready");
        let mut hints = fs::read_to_string(&file)
            .unwrap_or_default()
            .lines()
            .filter(|s| s != &hint)
            .take(63)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        hints.insert(0, hint.to_owned());
        fs::write(file, hints.join("\n"))?;
        Ok(())
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        evict();
    }
}

pub struct Times {
    path: PathBuf,
    samples: std::collections::BTreeMap<String, Vec<u64>>,
}
impl Times {
    pub fn read(hw: &model::Hardware) -> Self {
        let id = model::digest(
            format!(
                "{:?}:{}:{}:{}:{}",
                hw.vendor, hw.device, hw.driver, hw.cpu, hw.threads
            )
            .as_bytes(),
        );
        let path = storage::cache().join(format!("times-{id}"));
        let samples = fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        Self { path, samples }
    }
    pub fn record(&mut self, key: &str, ms: u64) {
        self.remember(key, ms);
        self.persist();
    }
    fn remember(&mut self, key: &str, ms: u64) {
        let v = self.samples.entry(key.to_owned()).or_default();
        v.insert(0, ms.max(1));
        v.truncate(15);
    }
    fn persist(&self) {
        if let Ok(mut file) = tempfile::NamedTempFile::new_in(storage::cache())
            && serde_json::to_writer(&mut file, &self.samples).is_ok()
        {
            let _ = file.persist(&self.path);
        }
    }
    fn seconds(&self, key: &str, fallback: u64) -> u64 {
        let Some(v) = self.samples.get(key).filter(|v| !v.is_empty()) else {
            return fallback;
        };
        let mut sorted = v.clone();
        sorted.sort_unstable();
        sorted[(sorted.len() * 3 / 4).min(sorted.len() - 1)]
            .div_ceil(1000)
            .clamp(1, 86400)
    }
    pub fn record_pass(&mut self, exp: &Experiment, variant: usize, diagnostic: bool, ms: u64) {
        self.remember(&exp.settings.route_key(diagnostic), ms);
        self.record(&exp.pass_key(variant, diagnostic), ms);
    }
    pub fn pass_seconds(&self, exp: &Experiment, variant: usize, diagnostic: bool) -> u64 {
        let study = &exp.settings;
        let default = match study.scenario {
            Scenario::Downtown | Scenario::ShaderReplay => 430,
            Scenario::Stability => 1300,
            Scenario::RushHour => {
                100 + u64::from(pengvin_core::measurement::rush_hour::RUN_SECONDS)
            }
            Scenario::Spin => 160,
            Scenario::Streaming => 400,
            Scenario::Tour | Scenario::Visual => {
                100 + study
                    .points
                    .iter()
                    .chain(&study.shots)
                    .map(|p| u64::from(p.wait_ms).div_ceil(1000))
                    .sum::<u64>()
            }
            _ => 210,
        };
        let fallback = if diagnostic {
            self.pass_seconds(exp, variant, false)
        } else {
            default
        };
        let route = self.seconds(&study.route_key(diagnostic), fallback);
        self.seconds(&exp.pass_key(variant, diagnostic), route)
            .min(study.timeout)
    }
}
impl Experiment {
    fn pass_key(&self, variant: usize, diagnostic: bool) -> String {
        let setup = serde_json::to_vec(&(self.config(variant), &self.save, self.settings.cache))
            .unwrap_or_default();
        format!(
            "{}:{}",
            self.settings.route_key(diagnostic),
            model::digest(&setup)
        )
    }
}
impl model::Settings {
    pub fn route_key(&self, diagnostic: bool) -> String {
        let mut key = format!("route:{:?}:{}:{diagnostic}", self.scenario, self.version);
        if self.scenario == Scenario::RushHour {
            key.push_str(&format!(
                ":{}",
                pengvin_core::measurement::rush_hour::RUN_SECONDS
            ));
        }
        if !self.points.is_empty() || !self.shots.is_empty() {
            let plan = serde_json::to_vec(&(&self.points, &self.shots)).unwrap_or_default();
            key.push_str(&model::digest(&plan));
        }
        key
    }
    pub fn prep_key(&self, warm: bool, update: bool) -> &'static str {
        if update {
            "incremental"
        } else if warm {
            "reuse"
        } else if self.mode() == Mode::Compilation {
            "compile"
        } else if self.mode() == Mode::FirstUse {
            "first"
        } else {
            "prepare"
        }
    }
}
pub struct Locality {
    ready: HashSet<String>,
    times: Times,
}
impl Locality {
    pub fn read(hw: &model::Hardware) -> Self {
        let ready = sets()
            .filter(|dir| dir.join("cache").is_dir())
            .filter_map(|dir| fs::read_to_string(dir.join("ready")).ok())
            .flat_map(|s| s.lines().map(str::to_owned).collect::<Vec<_>>())
            .collect();
        Self {
            ready,
            times: Times::read(hw),
        }
    }
    pub fn estimate(
        &self,
        offer: &Offer,
        hints: &[String],
        cached: &[String],
        nvidia: bool,
        completed: usize,
    ) -> Estimate {
        use crate::model::Policy;
        let study = &offer.experiment.settings;
        let plan = &offer.experiment.plan;
        let remaining = &plan.order[completed..];
        let snapshots = plan.builds();
        let variants = remaining.iter().copied().collect::<HashSet<_>>();
        let builds = variants
            .iter()
            .map(|&i| &snapshots[i].content)
            .filter(|b| !cached.contains(b))
            .collect::<HashSet<_>>()
            .len();
        let cold = if study.warm() {
            variants
                .iter()
                .map(|&i| &hints[i])
                .collect::<HashSet<_>>()
                .into_iter()
                .filter(|h| !self.ready.contains(*h))
                .count()
        } else {
            variants.len()
        };
        let passes = remaining.len() as u64;
        let fallback = match (study.mode(), nvidia) {
            (Mode::Compilation, true) => 6000,
            (_, true) => 1100,
            (Mode::FirstUse, false) => 45,
            _ => 300,
        };
        let t = &self.times;
        let prep = t.seconds(study.prep_key(false, false), fallback);
        let preparations = if study.warm() {
            cold as u64 * prep + (variants.len() - cold) as u64 * t.seconds("reuse", 5)
        } else if study.cache == Policy::Incremental {
            let first = u64::from(completed == 0);
            first * prep + (passes - first) * t.seconds("incremental", prep)
        } else {
            passes * prep
        };
        let drivers = study.mesa.as_ref().map_or(0, |r| {
            variants
                .iter()
                .map(|&i| r.key(i))
                .collect::<HashSet<_>>()
                .len() as u64
        });
        let seconds = builds as u64 * t.seconds("build", 120)
            + drivers * t.seconds("driver", 600)
            + match study.scenario {
                Scenario::Device => passes * t.seconds("device", 20),
                Scenario::ShaderReplay if !study.timed() => {
                    passes
                        * study
                            .shaders
                            .iter()
                            .map(|i| {
                                t.seconds(&format!("shader:{i}"), if nvidia { 90 } else { 15 })
                            })
                            .sum::<u64>()
                }
                Scenario::Compilation => preparations,
                _ => {
                    let diagnostic = study.diagnostic();
                    preparations
                        + remaining
                            .iter()
                            .map(|&variant| {
                                let duration = t.pass_seconds(&offer.experiment, variant, false);
                                if diagnostic {
                                    duration + t.pass_seconds(&offer.experiment, variant, true)
                                } else {
                                    duration
                                }
                            })
                            .sum::<u64>()
                }
            };
        Estimate {
            id: offer.id,
            builds,
            cold,
            seconds: seconds.clamp(1, 345600),
        }
    }
}

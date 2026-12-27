use pengvin_core::bench_stats;
use pengvin_core::mesa::{Driver, part_for};
mod cache;
mod compiler;
mod confinement;
mod display;
mod evidence;
mod executor;
mod filter;
mod hardware;
mod host;
mod mesa;
mod model;
mod quality;
mod sandbox;
mod save;
pub use save::{Save as BenchmarkSave, confirm_profile, profile_confirmed};
pub mod session;
mod signing;
mod source;
mod storage;
pub mod studio;
mod study;
mod wire;

use crate::model::{
    Architecture, Collector, Experiment, Plan, Preset, Sample, Settings, Target, Vendor,
};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand, ValueEnum};
use pengvin_link::{hosts, official};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub use cache::{cache_size, clear_cache};
pub use evidence::{Diagnosis, ReportIssue};
pub use executor::Report;
pub use model::{Config, Effective};
pub use sandbox::Profile;
pub use study::{Precompile, Scalar};
type ProfileLoader = dyn Fn(Option<&str>) -> Result<Profile> + Send + Sync;

#[derive(Clone)]
pub struct Services {
    pub profile: std::sync::Arc<ProfileLoader>,
    pub validate: fn(&Config) -> Result<()>,
    pub controls: fn() -> serde_json::Value,
    pub report: fn(std::fs::File, &str) -> Result<Report, ReportIssue>,
    /// Called after each run that ends: when runs take turns on several graphics cards, the next one starts on the next card.
    pub next_card: std::sync::Arc<dyn Fn() + Send + Sync>,
}
#[derive(Args)]
pub struct Cli {
    #[arg(long, global = true)]
    state_dir: Option<PathBuf>,
    #[arg(long, global = true)]
    checkout: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Host {
        #[arg(long)]
        key_file: Option<PathBuf>,
        #[arg(long, value_name = "RECEIVER_ID")]
        diagnostics: Option<iroh::EndpointId>,
        #[arg(long, default_value_t = 0, help = "UDP port to listen on, for a router that forwards it")]
        port: u16,
    },
    Run {
        source: String,
        #[command(flatten)]
        options: Options,
    },
    Ab {
        baseline: String,
        candidate: String,
        #[command(flatten)]
        options: Options,
    },
    Pr {
        number: u32,
        #[arg(long, default_value = "origin/main")]
        baseline: String,
        #[command(flatten)]
        options: Options,
    },
    Repeat {
        id: i64,
        #[arg(long)]
        abba: bool,
    },
    Protocol,
    Controls,
    Plan {
        id: i64,
    },
    Queue,
    Machines {
        #[arg(long, help = "Show each online machine's details as JSON")]
        full: bool,
    },
    Results {
        id: Option<i64>,
        #[arg(long)]
        participant: Option<String>,
        #[arg(long)]
        detailed: bool,
        #[arg(long, value_name = "DIRECTORY")]
        images: Option<PathBuf>,
    },
    Priority {
        id: i64,
        priority: Priority,
    },
    Move {
        id: i64,
        #[arg(long)]
        before: i64,
    },
    Close {
        id: i64,
    },
}
#[derive(Clone, Copy, ValueEnum)]
enum Priority {
    Low,
    Normal,
    High,
}
#[derive(Clone, Copy, ValueEnum)]
enum Gpu {
    Amd,
    Nvidia,
    Intel,
    Rdna2,
    Rdna3,
    Rdna4,
    Turing,
    Ampere,
    Ada,
    Blackwell,
}
#[derive(Args, Default)]
struct Options {
    #[arg(
        long,
        help = "Build RADV from each setup's Mesa patch even when the patches match"
    )]
    build_radv: bool,
    #[arg(
        long,
        value_name = "REV",
        help = "Use only this revision's Mesa patch on the second setup"
    )]
    candidate_mesa: Option<String>,
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    #[arg(
        long,
        value_name = "KEY=A,B,...",
        help = "Combine values across settings and sources, up to eight setups"
    )]
    sweep: Vec<String>,
    #[arg(long, value_name = "NAME=1,2,...")]
    sweep_param: Vec<String>,
    #[arg(long, value_name = "FILE")]
    candidate_patch: Option<PathBuf>,
    #[arg(long, value_name = "NAME=INTEGER")]
    param: Vec<String>,
    #[arg(long, value_name = "NAME=INTEGER")]
    candidate_param: Vec<String>,
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "0,1,...",
        help = "Setup indices in run order, starting at zero"
    )]
    order: Vec<usize>,
    #[arg(long, value_name = "SECONDS")]
    timeout: Option<u64>,
    #[arg(
        long,
        value_name = "KEY=VALUE",
        help = "Override a setting only on the second setup"
    )]
    candidate_set: Vec<String>,
    #[arg(long, value_name = "NAME:UNIT[:PHASE[:REDUCE[:WINDOW]]]", value_parser = metric)]
    metric: Vec<study::Metric>,
    #[arg(long, value_delimiter = ',')]
    measure: Vec<study::Group>,
    #[arg(long)]
    dispatch_samples: Option<u32>,
    #[arg(long, requires = "dispatch_samples")]
    dispatch_stride: Option<u32>,
    #[arg(
        long,
        help = "Start from default display and graphics settings instead of the player's profile"
    )]
    defaults: bool,
    #[arg(long, help = "Apply this revision or .patch file to every setup")]
    instrument: Option<String>,
    #[arg(long)]
    min_protocol: Option<u16>,
    #[arg(long)]
    scenario: Option<model::Scenario>,
    #[arg(long, value_delimiter = ',')]
    collect: Vec<Collector>,
    #[arg(long, value_name="X,Y,WIDTH,HEIGHT", value_parser=crop, help="Capture this region at native size in the downtown scene")]
    crop: Option<[u32; 4]>,
    #[arg(long)]
    cache: Option<model::Policy>,
    #[arg(long, value_delimiter = ',')]
    shaders: Vec<u32>,
    #[arg(long)]
    repetitions: Option<usize>,
    #[arg(long)]
    min_vram_gb: Option<u64>,
    #[arg(long)]
    min_ram_gb: Option<u64>,
    #[arg(long)]
    preview: bool,
    #[arg(long, value_name = "DIRECTORY", requires = "local")]
    images: Option<PathBuf>,
    #[arg(long)]
    title: Option<String>,
    #[arg(long)]
    gpu: Option<Gpu>,
    #[arg(long, value_name = "TEXT")]
    gpu_model: Option<String>,
    #[arg(long, value_name = "TEXT")]
    cpu: Option<String>,
    #[arg(long, value_name = "TEXT")]
    driver: Option<String>,
    #[arg(long, value_name = "ID", value_delimiter = ',')]
    machine: Vec<String>,
    #[arg(long)]
    machines: Option<u32>,
    #[arg(long)]
    per_gpu: Option<u32>,
    #[arg(long)]
    preset: Option<Preset>,
    #[arg(long,value_parser=resolution)]
    resolution: Option<[u32; 2]>,
    #[arg(long)]
    no_fg: bool,
    #[arg(long)]
    local: bool,
    #[arg(long, requires = "local", help = "Confirm you have read the title’s privacy policy and accepted its terms of service")]
    confirm_title_terms: bool,
    #[arg(long, requires = "local")]
    profile: Option<String>,
}
fn metric(raw: &str) -> Result<study::Metric> {
    let mut fields = raw.split(':');
    let name = fields.next().unwrap_or_default();
    let unit = fields
        .next()
        .context("expected NAME:UNIT[:PHASE[:REDUCE[:WINDOW]]]")?;
    let phase = fields.next().unwrap_or("run");
    let reduce = fields.next().unwrap_or("median");
    let window = fields.next().unwrap_or("full");
    ensure!(
        fields.next().is_none(),
        "expected NAME:UNIT[:PHASE[:REDUCE[:WINDOW]]]"
    );
    Ok(serde_json::from_value(
        serde_json::json!({"name":name,"unit":unit,"phase":phase,"reduce":reduce,"window":window}),
    )?)
}
fn assign(config: &mut Config, parameter: bool, key: &str, value: &str) -> Result<()> {
    if parameter {
        config.parameters.insert(key.to_owned(), value.parse()?);
    } else {
        config
            .set
            .insert(key.to_owned(), Scalar::Text(value.to_owned()));
    }
    Ok(())
}
fn apply(config: &mut Config, args: &[String], parameter: bool) -> Result<()> {
    for raw in args {
        let (key, value) = raw.split_once('=').context(if parameter {
            "expected NAME=INTEGER"
        } else {
            "expected KEY=VALUE"
        })?;
        assign(config, parameter, key, value)?;
    }
    Ok(())
}
fn crop(s: &str) -> Result<[u32; 4]> {
    s.split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|values: Vec<u32>| {
            anyhow::anyhow!("expected X,Y,WIDTH,HEIGHT, got {} fields", values.len())
        })
}
fn resolution(s: &str) -> Result<[u32; 2]> {
    let (w, h) = s.split_once('x').context("expected WIDTHxHEIGHT")?;
    Ok([w.parse()?, h.parse()?])
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    #[serde(skip)]
    pr: Option<u32>,
    instrument: Option<String>,
    #[serde(default)]
    build_radv: bool,
    min_protocol: Option<u16>,
    title: String,
    #[serde(default)]
    target: Target,
    #[serde(default)]
    variants: Vec<VariantSpec>,
    #[serde(default)]
    order: Vec<usize>,
    #[serde(default)]
    repetitions: Option<usize>,
    #[serde(default)]
    settings: Requested,
    #[serde(default)]
    sample: Sample,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct VariantSpec {
    name: Option<String>,
    source: String,
    merge: Option<String>,
    mesa: Option<String>,
    patch: Option<PathBuf>,
    #[serde(default)]
    config: model::Config,
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Requested {
    #[serde(default)]
    metrics: Vec<study::Metric>,
    #[serde(default)]
    shots: Vec<pengvin_core::measurement::scene::Shot>,
    #[serde(default)]
    points: Vec<pengvin_core::measurement::scene::Shot>,
    dispatch: Option<study::DispatchPlan>,
    #[serde(default)]
    scenario: model::Scenario,
    #[serde(default)]
    collect: Vec<Collector>,
    cache: Option<model::Policy>,
    #[serde(default)]
    shaders: Vec<u32>,
    timeout: Option<u64>,
    preset: Option<Preset>,
    resolution: Option<[u32; 2]>,
}
fn read_patch(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let input = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    ensure!(input.metadata()?.is_file(), "expected a local patch file");
    let mut patch = Vec::new();
    input
        .take(model::EXPANDED_LIMIT as u64 + 1)
        .read_to_end(&mut patch)?;
    ensure!(
        (1..=model::EXPANDED_LIMIT).contains(&patch.len()),
        "invalid patch size"
    );
    Ok(patch)
}

const RUSH_HOUR_FILES: [&str; 5] = [
    "crates/pengvin-runtime/src/route/rush_hour.rs",
    "crates/pengvin-runtime/src/route/rush_hour/pursuit.rs",
    "crates/pengvin-runtime/src/route/rush_hour/gear.rs",
    "crates/pengvin-runtime/src/route/rush_hour/lane.rs",
    "crates/pengvin-core/src/measurement/rush_hour.rs",
];

fn rush_hour_digest(file: impl Fn(&str) -> Result<Vec<u8>>) -> Result<String> {
    let mut route_hash = blake3::Hasher::new();
    for path in RUSH_HOUR_FILES {
        let bytes = file(path)
            .context("This build does not have Rush hour. Apply a compatible --instrument revision to every setup.")?;
        route_hash.update(blake3::hash(&bytes).as_bytes());
    }
    Ok(route_hash.finalize().to_hex().to_string())
}

/// The drivers whose part of `patches/mesa.patch` is not the same in every setup.
struct Differing {
    radv: bool,
    nvk: bool,
}

impl Differing {
    fn between(patches: &[Vec<u8>]) -> Self {
        let differs = |driver| {
            let first = part_for(driver, &patches[0]);
            patches.iter().any(|patch| part_for(driver, patch) != first)
        };
        Self {
            radv: differs(Driver::Radv),
            nvk: differs(Driver::Nvk),
        }
    }

    /// The driver to build for every setup, if they need one each. `radv` and `named` are the author's: build RADV even
    /// from equal patches, and take a setup's patch from a revision.
    fn driver(&self, target: &Target, radv: bool, named: bool) -> Result<Option<Driver>> {
        let vendor = target.only();
        let runs = |driver| vendor.is_none_or(|only| only == Vendor::of(driver));
        Ok(match (self.radv && runs(Driver::Radv), self.nvk && runs(Driver::Nvk)) {
            _ if radv => Some(Driver::Radv),
            (true, true) => bail!(
                "The setups differ in a part of patches/mesa.patch that both drivers use. \
                 Pick one with --gpu amd for RADV or --gpu nvidia for NVK."
            ),
            (true, false) => Some(Driver::Radv),
            (false, true) => Some(Driver::Nvk),
            (false, false) if named && !self.radv && !self.nvk => {
                Some(if vendor == Some(Vendor::Nvidia) { Driver::Nvk } else { Driver::Radv })
            }
            (false, false) if vendor == Some(Vendor::Nvidia) && target.driver.to_ascii_lowercase().contains("nouveau") => {
                Some(Driver::Nvk)
            }
            (false, false) => None,
        })
    }
}

/// Stops at two setups that are the same on `target`'s cards, because only a part of the patch they don't use differs.
/// Cards that are neither AMD's nor NVIDIA's use no part of it.
fn distinct(sources: &source::Composer, target: &Target, plan: &Plan, trees: &[String], patches: &[Vec<u8>]) -> Result<()> {
    let driver = match target.only() {
        Some(Vendor::Amd) => Some(Driver::Radv),
        Some(Vendor::Nvidia) => Some(Driver::Nvk),
        Some(Vendor::Intel | Vendor::Other) => None,
        None => return Ok(()),
    };
    for b in 1..trees.len() {
        for a in 0..b {
            let same = patches[a] != patches[b]
                && driver.is_none_or(|driver| part_for(driver, &patches[a]) == part_for(driver, &patches[b]))
                && plan.variants[a].config == plan.variants[b].config
                && sources.changed(&trees[a], &trees[b])?.iter().all(|path| path == "patches/mesa.patch");
            ensure!(
                !same,
                "Setups {} and {} only differ in a part of patches/mesa.patch that these graphics cards don't use",
                a,
                b
            );
        }
    }
    Ok(())
}

impl Spec {
    fn sweep(&mut self, settings: &[String], params: &[String]) -> Result<()> {
        if settings.is_empty() && params.is_empty() {
            return Ok(());
        }
        ensure!(
            self.order.is_empty() && !self.variants.is_empty(),
            "use --order to order an expanded sweep"
        );
        let plain = self.variants.len() == 1 && settings.len() + params.len() == 1;
        let mut axes = std::collections::BTreeSet::new();
        for (axis, parameter) in settings
            .iter()
            .map(|v| (v, false))
            .chain(params.iter().map(|v| (v, true)))
        {
            let (key, values) = axis.split_once('=').context("expected KEY=A,B,...")?;
            let values = values.split(',').map(str::trim).collect::<Vec<_>>();
            ensure!(axes.insert((parameter, key)), "duplicate sweep: {key}");
            ensure!(
                values.len() >= 2 && values.len() * self.variants.len() <= 8,
                "a sweep needs at least two values and at most eight setups in total"
            );
            let mut expanded = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for value in values {
                ensure!(
                    !value.is_empty() && seen.insert(value),
                    "empty or duplicated value for {key}"
                );
                for mut setup in self.variants.iter().cloned() {
                    setup.name = if plain {
                        Some(value.to_owned())
                    } else {
                        setup.name.map(|n| format!("{n} {value}"))
                    };
                    let fixed = if parameter {
                        setup.config.parameters.contains_key(key)
                    } else {
                        setup.config.set.contains_key(key)
                    };
                    ensure!(!fixed, "{key} already has a fixed value");
                    assign(&mut setup.config, parameter, key, value)?;
                    expanded.push(setup);
                }
            }
            self.variants = expanded;
        }
        Ok(())
    }
    fn options(baseline: String, candidate: Option<String>, o: &Options) -> Self {
        let mode = Settings {
            scenario: o.scenario.unwrap_or_default(),
            ..Default::default()
        }
        .mode();
        let label = match (mode, candidate.is_some()) {
            (model::Mode::Performance, false) => "Performance benchmark",
            (model::Mode::Performance, true) => "Performance comparison",
            (model::Mode::Compilation, false) => "Shader compilation",
            (model::Mode::Compilation, true) => "Shader compilation comparison",
            (model::Mode::FirstUse, false) => "First launch",
            (model::Mode::FirstUse, true) => "First launch comparison",
        };
        let variants = std::iter::once(baseline)
            .chain(candidate)
            .map(|source| VariantSpec {
                name: None,
                source,
                merge: None,
                mesa: None,
                patch: None,
                config: Default::default(),
            })
            .collect();
        Self {
            pr: None,
            instrument: None,
            build_radv: false,
            min_protocol: None,
            title: match o.scenario {
                Some(model::Scenario::Device) => "Vulkan device initialization",
                Some(model::Scenario::ShaderReplay) => "Selected compute pipelines",
                Some(model::Scenario::Visual) => "Downtown scene captures",
                None if o.crop.is_some() => "Downtown scene captures",
                _ => label,
            }
            .into(),
            target: Target::default(),
            variants,
            order: vec![],
            repetitions: None,
            settings: Requested::default(),
            sample: Sample::default(),
        }
    }
    fn prepare(
        self,
        repo: &Path,
        bases: &[source::Base],
        blobs: &Path,
    ) -> Result<(Experiment, Vec<serde_json::Value>)> {
        let variants = self.variants;
        let sequence = if self.order.is_empty() {
            (0..variants.len()).collect()
        } else {
            self.order
        };
        Plan::validate_order(variants.len(), &sequence)?;
        let repetitions = self.repetitions.unwrap_or(1);
        ensure!(
            (1..=32 / sequence.len()).contains(&repetitions),
            "{} passes repeated {repetitions} times: expected one to 32 passes in total",
            sequence.len()
        );
        let mut sources = source::Composer::new(repo, bases)?;
        if let Some(number) = self.pr {
            sources.fetch_pr(number, &variants[0].source)?;
        }
        let (instrument, overlay) = match self.instrument.as_deref() {
            Some(name) if name.ends_with(".patch") || name.ends_with(".diff") => {
                (None, Some(read_patch(Path::new(name))?))
            }
            Some(name) => (Some(sources.pin(name)?), None),
            None => (None, None),
        };
        let overlay_id = overlay.as_deref().map(model::digest);
        let mut patches = std::collections::BTreeMap::new();
        let mut prepared = std::collections::HashMap::new();
        let mut builds = Vec::new();
        let mut inputs = Vec::new();
        let mut reference = None;
        let mut route = None;
        let mut mesa_patches = Vec::new();
        let mut mesa_named = false;
        let mut trees = Vec::new();
        for v in variants {
            let source = sources.pin(&v.source)?;
            let merge = v.merge.as_deref().map(|r| sources.pin(r)).transpose()?;
            let mut tree = sources.compose(&source, instrument.as_deref(), merge.as_deref())?;
            if let Some(common) = &overlay {
                tree = sources
                    .patched(&tree, common)
                    .context("cannot apply common instrumentation")?;
            }
            let patch_id = if let Some(path) = v.patch {
                if !patches.contains_key(&path) {
                    patches.insert(path.clone(), read_patch(&path)?);
                }
                let patch = &patches[&path];
                tree = sources
                    .patched(&tree, patch)
                    .with_context(|| format!("cannot apply {}", path.display()))?;
                Some(model::digest(patch))
            } else {
                None
            };
            let mesa = v.mesa.as_deref().map(|r| sources.pin(r)).transpose()?;
            let tree = match &mesa {
                Some(from) => {
                    mesa_named = true;
                    sources.with_mesa(&tree, from)?
                }
                None => tree,
            };
            if self.settings.scenario == model::Scenario::RushHour {
                let digest = rush_hour_digest(|path| sources.file(&tree, path))?;
                ensure!(
                    route.get_or_insert_with(|| digest.clone()) == &digest,
                    "Rush hour differs between setups"
                );
            }
            let base = reference.get_or_insert_with(|| tree.clone());
            let changed = sources.changed(base, &tree)?;
            let mesa_patch = sources.file(&tree, "patches/mesa.patch").ok();
            let patch = mesa_patch.as_deref().map(model::digest);
            mesa_patches.push(mesa_patch.unwrap_or_default());
            ensure!(
                self.pr.is_none() || merge.is_none() || !changed.is_empty(),
                "the PR makes no change to the selected build inputs"
            );
            if !prepared.contains_key(&tree) {
                prepared.insert(tree.clone(), sources.prepare(&tree, bases, blobs)?);
            }
            let build = prepared[&tree].clone();
            trees.push(tree.clone());
            let has = |path| sources.file(&tree, path).is_ok();
            let runtime = has("crates/pengvin-core/src/measurement.rs");
            let instruments = has("crates/pengvin-core/src/measurement/instruments.rs");
            let views = has("crates/pengvin-core/src/measurement/view.rs");
            inputs.push(serde_json::json!({"view_checks":views,"pr":self.pr.filter(|_| merge.is_some()),"patch":patch_id,"instrument_patch":overlay_id,"mesa_from":mesa,"mesa_patch":patch,"instruments":instruments,"source":source,"merge":merge,"instrument":instrument,"snapshot":build.content,"changed":changed,"measurement_runtime":runtime}));
            builds.push(model::Variant {
                name: v.name,
                build,
                config: v.config,
            });
        }
        let plan = Plan {
            variants: builds,
            order: sequence.repeat(repetitions),
        };
        let request = self.settings;
        let mut settings = Settings {
            configuration: every(&inputs, "instruments"),
            metrics: request.metrics,
            shots: request.shots,
            points: request.points,
            dispatch: request.dispatch,
            scenario: request.scenario,
            preset: request.preset,
            resolution: request.resolution,
            shaders: request.shaders,
            ..Default::default()
        };
        if let Some(seconds) = request.timeout {
            settings.timeout = seconds;
        }
        if settings.scenario == model::Scenario::Visual
            && settings.shots.is_empty()
            && settings.configuration
        {
            settings
                .shots
                .push(pengvin_core::measurement::scene::Shot::downtown(None));
        }
        settings.defaults(request.cache, request.collect);
        if settings.configuration && settings.timed() && settings.dispatch.is_none() {
            let per_pass = 32768 / plan.order.len() / settings.shaders.len();
            settings.dispatch = Some(study::DispatchPlan {
                samples: per_pass.min(64) as u32,
                stride: 1,
            });
        }
        let mut target = self.target;
        let differing = Differing::between(&mesa_patches);
        let driver = differing.driver(&target, self.build_radv, mesa_named)?;
        if let Some(driver) = driver {
            let vendor = Vendor::of(driver);
            ensure!(
                target.vendor.is_none_or(|v| v == vendor)
                    && target.architectures.iter().all(|a| a.vendor() == vendor),
                "a comparison of {} builds requires {}",
                driver.name(),
                match driver {
                    Driver::Radv => "AMD GPUs",
                    Driver::Nvk => "NVIDIA GPUs",
                }
            );
            target.vendor = Some(vendor);
        }
        if !self.build_radv {
            distinct(&sources, &target, &plan, &trees, &mesa_patches)?;
        }
        if let Some(driver) = driver {
            ensure!(mesa_patches.iter().all(|patch| !patch.is_empty()), "a setup lacks patches/mesa.patch");
            settings.mesa = Some(mesa::Plan::new(driver, mesa_patches));
        }
        let gameplay = settings.launches_title();
        ensure!(!settings.native() || every(&inputs, "view_checks") && every(&inputs, "instruments"),
            "A build cannot verify the camera. Apply a compatible --instrument revision to every setup.");
        let minimum = model::UDEV_SOURCES.max(settings.mesa.as_ref().map_or(1, mesa::Plan::protocol));
        let min_protocol = self.min_protocol.unwrap_or(minimum);
        ensure!(min_protocol >= minimum, "This route requires protocol {minimum}");
        let exp = Experiment {
            seal: None,
            min_protocol,
            save: gameplay.then(|| save::ID.to_owned()),
            title: self.title,
            target,
            plan,
            settings,
            sample: self.sample,
        };
        exp.validate()?;
        if !exp.settings.shots.is_empty() {
            let budget = exp.plan.pixel_budget();
            for i in 0..exp.plan.variants.len() {
                let Some(output @ [width, height]) = exp.config(i).resolution else { continue };
                let mut pixels = 0;
                for (j, shot) in exp.settings.shots.iter().enumerate() {
                    let [_, _, w, h] = shot.region(output).with_context(|| {
                        format!("Setup {i}: capture {} falls outside {width}×{height}", j + 1)
                    })?;
                    pixels += w as usize * h as usize;
                }
                ensure!(
                    pixels <= budget,
                    "Setup {i} needs {pixels} pixels per pass, but each pass allows {budget}"
                );
            }
        }
        let needs_instruments = !exp.settings.metrics.is_empty()
            || exp.settings.dispatch.is_some()
            || exp.plan.variants.iter().any(|v| {
                !v.config.parameters.is_empty()
                    || v.config.precompile_off()
                    || v.config.set.contains_key("audio.mute")
                    || v.config.set.contains_key("display.depth_of_field")
            });
        ensure!(
            !needs_instruments || exp.settings.configuration,
            "a selected build lacks experimental instruments; apply a compatible --instrument revision to every setup"
        );
        Ok((exp, inputs))
    }
}
fn export(value: &impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}
fn describe(exp: &Experiment, inputs: &[serde_json::Value]) -> serde_json::Value {
    serde_json::json!({
        "title": exp.title,
        "min_protocol": exp.min_protocol,
        "save": exp.save,
        "inputs": inputs,
        "names": exp.plan.names(),
        "configs": exp.configs(),
        "target": exp.target,
        "sample": exp.sample,
        "settings": exp.settings,
        "order": exp.plan.order,
    })
}
fn every(inputs: &[serde_json::Value], key: &str) -> bool {
    inputs.iter().all(|i| i[key] == true)
}
fn studio_authorized(path: &Path) -> Result<()> {
    let identity: iroh::EndpointId = std::fs::read_to_string(path.join("host-id"))?
        .trim()
        .parse()?;
    ensure!(
        hosts().any(|host| host == identity),
        "Studio is only available on the official host"
    );
    Ok(())
}
fn require_runtime(inputs: &[serde_json::Value]) -> Result<()> {
    ensure!(
        every(inputs, "measurement_runtime"),
        "a selected build lacks the measurement runtime; use --instrument with a compatible revision"
    );
    Ok(())
}
async fn create(
    path: &Path,
    repo: &Path,
    services: Services,
    mut spec: Spec,
    op: Options,
) -> Result<()> {
    if let Some(title) = op.title {
        spec.title = title;
    }
    if let Some(n) = op.machines {
        spec.sample.machines = n;
    }
    spec.sample.max_per_gpu = op.per_gpu.or(spec.sample.max_per_gpu);
    let target = &mut spec.target;
    if let Some(gpu) = op.gpu {
        target.vendor = None;
        target.architectures.clear();
        match gpu {
            Gpu::Amd => target.vendor = Some(Vendor::Amd),
            Gpu::Nvidia => target.vendor = Some(Vendor::Nvidia),
            Gpu::Intel => target.vendor = Some(Vendor::Intel),
            Gpu::Rdna2 => target.architectures.push(Architecture::Rdna2),
            Gpu::Rdna3 => target.architectures.push(Architecture::Rdna3),
            Gpu::Rdna4 => target.architectures.push(Architecture::Rdna4),
            Gpu::Turing => target.architectures.push(Architecture::Turing),
            Gpu::Ampere => target.architectures.push(Architecture::Ampere),
            Gpu::Ada => target.architectures.push(Architecture::Ada),
            Gpu::Blackwell => target.architectures.push(Architecture::Blackwell),
        }
    }
    if let Some(text) = op.gpu_model {
        target.gpu_model = text;
    }
    if let Some(text) = op.cpu {
        target.cpu = text;
    }
    if let Some(text) = op.driver {
        target.driver = text;
    }
    if !op.machine.is_empty() {
        target.machines = op.machine;
    }
    if let Some(n) = op.min_vram_gb {
        target.min_vram_gb = n;
    }
    if let Some(n) = op.min_ram_gb {
        target.min_ram_gb = n;
    }
    spec.instrument = op.instrument.or(spec.instrument);
    spec.build_radv |= op.build_radv;
    spec.settings.metrics.extend(op.metric);
    if let Some(samples) = op.dispatch_samples {
        spec.settings.dispatch = Some(study::DispatchPlan {
            samples,
            stride: op.dispatch_stride.unwrap_or(1),
        });
    }
    for variant in &mut spec.variants {
        apply(&mut variant.config, &op.set, false)?;
        apply(&mut variant.config, &op.param, true)?;
        variant.config.defaults |= op.defaults;
    }
    if !op.candidate_set.is_empty()
        || !op.candidate_param.is_empty()
        || op.candidate_mesa.is_some()
        || op.candidate_patch.is_some()
    {
        if spec.variants.len() == 1 && spec.order.is_empty() {
            let mut candidate = spec.variants[0].clone();
            candidate.name = None;
            spec.variants.push(candidate);
        }
        ensure!(
            spec.variants.len() == 2,
            "candidate options require two setups"
        );
        if let Some(patch) = op.candidate_patch {
            spec.variants[1].patch = Some(patch);
        }
        if let Some(mesa) = op.candidate_mesa {
            spec.variants[1].mesa = Some(mesa);
        }
        apply(&mut spec.variants[1].config, &op.candidate_set, false)?;
        apply(&mut spec.variants[1].config, &op.candidate_param, true)?;
    }
    spec.sweep(&op.sweep, &op.sweep_param)?;
    if !op.order.is_empty() {
        spec.order = op.order;
    }
    spec.settings.timeout = op.timeout.or(spec.settings.timeout);
    for variant in &mut spec.variants {
        variant.config.normalize()?;
    }
    spec.min_protocol = op.min_protocol.or(spec.min_protocol);
    if let Some(v) = op.scenario {
        spec.settings.scenario = v;
    }
    if let Some(area) = op.crop {
        ensure!(
            spec.settings.shots.is_empty()
                && op.scenario.is_none_or(|s| s == model::Scenario::Visual),
            "--crop is only for the default visual scene"
        );
        spec.settings.scenario = model::Scenario::Visual;
        spec.settings
            .shots
            .push(pengvin_core::measurement::scene::Shot::downtown(Some(area)));
    }
    if !op.collect.is_empty() {
        spec.settings.collect = op.collect;
    }
    let probe = matches!(spec.settings.scenario, model::Scenario::Device)
        || (spec.settings.scenario == model::Scenario::ShaderReplay
            && !spec.settings.collect.contains(&Collector::Gpu));
    for group in op.measure {
        if group == study::Group::Arena && !spec.settings.collect.contains(&Collector::Allocations)
        {
            if spec.settings.collect.is_empty() {
                let mut defaults = Settings {
                    scenario: spec.settings.scenario,
                    ..Default::default()
                };
                defaults.defaults(spec.settings.cache, Vec::new());
                spec.settings.collect = defaults.collect;
            }
            spec.settings.collect.push(Collector::Allocations);
        }
        spec.settings.metrics.extend(group.metrics(probe));
    }
    if let Some(v) = op.cache {
        spec.settings.cache = Some(v);
    }
    if !op.shaders.is_empty() {
        spec.settings.shaders = op.shaders;
    }
    spec.repetitions = op.repetitions.or(spec.repetitions);
    spec.settings.preset = op.preset.or(spec.settings.preset);
    spec.settings.resolution = op.resolution.or(spec.settings.resolution);
    if op.no_fg {
        for v in &mut spec.variants {
            ensure!(
                v.config.fg.as_deref().is_none_or(|v| v == "off"),
                "--no-fg conflicts with the selected frame generation mode"
            );
            v.config.fg = Some("off".into());
        }
    }
    for v in &spec.variants {
        let mut config = v.config.clone();
        config.preset = config.preset.or(spec.settings.preset);
        config.resolution = config.resolution.or(spec.settings.resolution);
        (services.validate)(&config)?;
    }
    let bases = source::Sources::open(repo, false).await.bases();
    if op.preview {
        let tmp = tempfile::tempdir()?;
        let (exp, inputs) = spec.prepare(repo, &bases, tmp.path())?;
        let available = every(&inputs, "measurement_runtime");
        let matches = host::Host::open(path)?
            .machines()?
            .into_iter()
            .filter(|m| {
                available
                    && m.capabilities.supports(&exp)
                    && exp.target.allows(&m.id)
                    && exp
                        .plan
                        .builds()
                        .iter()
                        .all(|b| b.best(&m.capabilities.bases).is_some())
            })
            .collect::<Vec<_>>();
        let mut plan = describe(&exp, &inputs);
        plan["measurement_runtime"] = available.into();
        plan["matching"] = matches.len().into();
        plan["machines"] = serde_json::to_value(&matches)?;
        return export(&plan);
    }
    if op.local {
        let blobs = tempfile::tempdir()?;
        let (exp, inputs) = spec.prepare(repo, &bases, blobs.path())?;
        require_runtime(&inputs)?;
        if exp.settings.launches_title() && !save::profile_confirmed() {
            ensure!(op.confirm_title_terms, "If you have read the title’s privacy policy and accepted its terms of service, run again with --confirm-title-terms.");
            save::confirm_profile()?;
        }
        if exp.save.is_some() {
            save::Save::stage(blobs.path())?;
        }
        let profile = (services.profile)(op.profile.as_deref())?;
        profile.check(&exp)?;
        let worker = executor::Executor::new(services, profile, bases, sandbox::ready().await?)?;
        ensure!(
            exp.target.matches(&worker.hardware),
            "hardware does not match the experiment"
        );
        let installed = worker
            .bases
            .iter()
            .map(|b| b.id.clone())
            .collect::<Vec<_>>();
        let deltas = exp
            .plan
            .builds()
            .iter()
            .map(|s| s.best(&installed).unwrap().clone())
            .collect::<Vec<_>>();
        let (cancel, watch) = tokio::sync::watch::channel(false);
        let started = Instant::now();
        let input = executor::Work {
            experiment: &exp,
            deltas: &deltas,
            source: blobs.path(),
        };
        let run = worker.execute(&input, watch, |stage, pass, total, tasks| {
            if !matches!(tasks, None | Some(executor::Tasks::Benchmark { frames: 0, route: None, .. })) {
                return;
            }
            eprintln!(
                "{} {pass}/{total} ({} s)",
                stage.label(),
                started.elapsed().as_secs()
            )
        });
        tokio::pin!(run);
        let result = tokio::select! { r=&mut run=>r, _=tokio::signal::ctrl_c()=>{let _=cancel.send(true);run.await} };
        let mode = exp.settings.mode();
        result.validate(&exp)?;
        if let Some(dir) = op.images {
            result.images(&dir, "local")?;
        }
        let metrics = result.metrics(&exp, model::Passes::All);
        export(
            &serde_json::json!({"columns":evidence::columns(),"settings":exp.settings,"configs":exp.configs(),"order":exp.plan.order,"names":exp.plan.names(),"inputs":inputs,"instruments":result.samples(&exp.settings),"mode":mode,"execution":result,"observations":result.observations(),"outcome":result.outcome,"failure":result.failure_message(),"metrics":metrics}),
        )?;
        ensure!(
            result.outcome == model::Outcome::Completed,
            "{}", result.failure_message().unwrap_or("benchmark did not complete")
        );
    } else {
        let host = host::Host::open(path)?;
        let (exp, inputs) = spec.prepare(repo, &bases, &host.blobs)?;
        require_runtime(&inputs)?;
        println!("{}", host.create(&exp, &inputs)?);
    }
    Ok(())
}
pub fn run(cli: Cli, services: Services) -> Result<()> {
    let path = cli
        .state_dir
        .unwrap_or_else(|| storage::root().join("host"));
    let runtime = || {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
    };
    if let Command::Host {
        key_file,
        diagnostics,
        port,
    } = cli.command
    {
        pengvin_link::Access::check()?;
        storage::folder(&path)?;
        let key: iroh::SecretKey = match key_file {
            Some(file) => std::fs::read_to_string(file)?.trim().parse()?,
            None => storage::key(&path.join("identity"))?,
        };
        ensure!(
            !signing::authorities().any(|signer| signer == key.public()),
            "Use a separate network key"
        );
        if let Some(id) = diagnostics {
            ensure!(
                id != key.public()
                    && !hosts().any(|host| host == id)
                    && !signing::authorities().any(|signer| signer == id),
                "Use a separate diagnostics key"
            );
        }
        confinement::restrict(&path)?;
        return runtime()?.block_on(host::serve(path, key, diagnostics, port));
    }
    let repo = cli.checkout.unwrap_or(std::env::current_dir()?);
    runtime()?.block_on(dispatch(cli.command, path, repo, services))
}
async fn dispatch(
    command: Command,
    path: PathBuf,
    repo: PathBuf,
    services: Services,
) -> Result<()> {
    match command {
        Command::Host { .. } => unreachable!(),
        Command::Run { source, options } => {
            let spec = if source.ends_with(".toml") {
                toml::from_str(&std::fs::read_to_string(source)?)?
            } else {
                Spec::options(source, None, &options)
            };
            create(&path, &repo, services, spec, options).await
        }
        Command::Ab {
            baseline,
            candidate,
            options,
        } => {
            let spec = Spec::options(baseline, Some(candidate), &options);
            create(&path, &repo, services, spec, options).await
        }
        Command::Pr {
            number,
            baseline,
            options,
        } => {
            let mut spec = Spec::options(baseline.clone(), Some(baseline), &options);
            spec.pr = Some(number);
            spec.variants[1].merge = Some(format!("refs/pull/{number}/head"));
            create(&path, &repo, services, spec, options).await
        }
        Command::Repeat { id, abba } => {
            let host = host::Host::open(&path)?;
            let mut spec = host.experiment(id)?;
            spec.authenticate(id, false)?;
            if spec.settings.scenario == model::Scenario::RushHour {
                spec.min_protocol = spec.min_protocol.max(model::FULL_RUSH_HOUR);
            }
            if abba {
                ensure!(spec.plan.variants.len() == 2, "ABBA requires two variants");
                spec.plan.order = vec![0, 1, 1, 0];
            }
            println!("{}", host.create(&spec, &host.inputs(id)?)?);
            Ok(())
        }
        Command::Plan { id } => {
            let host = host::Host::open(&path)?;
            let mut plan = describe(&host.experiment(id)?, &host.inputs(id)?);
            plan["id"] = id.into();
            export(&plan)
        }
        Command::Controls => export(&(services.controls)()),
        Command::Protocol => export(&model::PROTOCOL),
        Command::Queue => export(&host::Host::open(&path)?.queue()?),
        Command::Machines { full } => {
            let machines = host::Host::open(&path)?.machines()?;
            if full {
                return export(&machines);
            }
            let mut counts = std::collections::BTreeMap::new();
            for machine in &machines {
                let arch = machine.capabilities.hardware.architecture;
                *counts.entry(arch).or_insert(0usize) += 1;
            }
            println!("total: {}", machines.len());
            for (arch, count) in counts.into_iter().rev() {
                let name = arch.and_then(|a| a.to_possible_value());
                println!(
                    "{}: {count}",
                    name.as_ref().map_or("unknown", |v| v.get_name())
                );
            }
            Ok(())
        }
        Command::Results {
            id,
            participant,
            detailed,
            images,
        } => host::Host::open(&path)?.export_results(
            id,
            participant.as_deref(),
            detailed,
            images.as_deref(),
        ),
        Command::Priority { id, priority } => host::Host::open(&path)?.priority(
            id,
            match priority {
                Priority::Low => -1,
                Priority::Normal => 0,
                Priority::High => 1,
            },
        ),
        Command::Move { id, before } => host::Host::open(&path)?.move_before(id, before),
        Command::Close { id } => host::Host::open(&path)?.close(id),
    }
}

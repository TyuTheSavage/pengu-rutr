pub mod dlssnr;
pub mod mesa;
mod kernels;
mod mfg;
pub mod nouveau;
mod nvidia;
mod rr;
mod sdk;
pub mod tool;

use pengvin_core::config::en;
use pengvin_core::diagnostics::StartupStep;
use pengvin_game::resolution::Upscaler;
use pengvin_gpu::external::dlss;
use sdk::Sdk;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::run::Reporter;
use crate::run::clock;
use crate::run::driver::{self, Driver, FrameGenerationKernels};
use crate::run::failure::{At, Failure};
use crate::run::lock::{self, Holder};
use crate::settings::{Family, FrameGeneration, Resolved, Settings};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Step {
    Mesa,
    Nouveau,
    Fsr4,
    FsrMfg,
    RayRegeneration,
    Dlssnr,
    Dlss,
    Dlssg,
    Xess,
    Xefg,
    ApexNr,
}

impl Step {
    pub const ALL: [Self; 11] = [Self::Mesa, Self::Nouveau, Self::Fsr4, Self::FsrMfg, Self::RayRegeneration, Self::Dlssnr, Self::Dlss, Self::Dlssg, Self::Xess, Self::Xefg, Self::ApexNr];

    pub fn name(self) -> &'static str {
        match self {
            Self::Mesa => "mesa",
            Self::Nouveau => "nouveau",
            Self::Fsr4 => "fsr4",
            Self::FsrMfg => "fsr-mfg",
            Self::RayRegeneration => "ray-regeneration",
            Self::Dlssnr => "dlssnr",
            Self::Dlss => "dlss",
            Self::Dlssg => "dlssg",
            Self::Xess => "xess",
            Self::Xefg => "xefg",
            Self::ApexNr => "apex-nr",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Mesa => pengvin_core::mesa::Driver::Radv.title(),
            Self::Nouveau => en("Nouveau module"),
            Self::Fsr4 => "AMD FSR",
            Self::FsrMfg => "FSR Multi-Frame Generation",
            Self::RayRegeneration => "AMD Ray Regeneration",
            Self::Dlssnr => en("Neural rendering (DLSSNR-AMD)"),
            Self::Dlss => "DLSS",
            Self::Dlssg => "DLSS Frame Generation",
            Self::Xess => "Intel XeSS",
            Self::Xefg => "Intel XeFG",
            Self::ApexNr => "Apex NR FG Beta",
        }
    }

    fn wanted(self, settings: &Settings) -> bool {
        let display = &settings.display;
        let upscaler = display.upscaler;
        match self {
            Self::Mesa | Self::Nouveau | Self::Dlssnr => false,
            Self::Fsr4 => {
                display.frame_generation == FrameGeneration::Fsr
                    || (display.fidelityfx().preset().is_some()
                        && (upscaler != Upscaler::Xess || settings.live_upscaling()))
            }
            Self::RayRegeneration => settings.amd_ray_regeneration(),
            Self::FsrMfg => display.frame_generation == FrameGeneration::Fsr && display.frame_generation_frames.get() >= 3,
            Self::Dlss => upscaler == Upscaler::Dlss,
            Self::Xefg => display.frame_generation == FrameGeneration::Xefg,
            Self::ApexNr => display.frame_generation == FrameGeneration::ApexNr,
            Self::Xess => upscaler == Upscaler::Xess,
            Self::Dlssg => display.frame_generation.dlssg() != pengvin_gpu::vk::dlssg::Mode::Off,
        }
    }

    pub fn missing(self, settings: &Settings) -> String {
        if self == Self::Dlss {
            let preset = settings.display.ray_reconstruction.active().unwrap_or_else(|| settings.display.dlss_preset.active());
            format!("{} is not installed", preset.name())
        } else {
            format!("{} is not installed", self.title())
        }
    }

    pub fn installed(self, settings: &Settings) -> bool {
        match self {
            Self::Mesa => matches!(mesa::Mesa::of(settings).installed(), mesa::Installed::Current),
            Self::Nouveau => nouveau::Module::of(settings).current(),
            Self::Fsr4 => Sdk::fsr4(settings).installed(),
            Self::RayRegeneration => rr::installed(&settings.paths.ray_regeneration()),
            Self::Dlssnr => neural(settings) == State::Current,
            Self::FsrMfg => mfg::installed(&settings.paths.fsr4()),
            Self::Xess => Sdk::xess(settings).installed(),
            Self::Xefg => Sdk::xefg(settings).installed(),
            Self::ApexNr => sdk::apex_installed(settings),
            Self::Dlss => nvidia::dlss_ready(&dlss_files(settings)),
            Self::Dlssg => nvidia::dlssg_ready(&settings.paths.dlssg(), dlssg_kernels(settings)),
        }
    }

    pub fn removable(self, settings: &Settings) -> bool {
        match self {
            Self::Mesa => mesa::Mesa::of(settings).removable(settings),
            _ => !self.remove_paths(settings).is_empty(),
        }
    }

    fn remove_paths(self, settings: &Settings) -> Vec<PathBuf> {
        let mut paths = match self {
            Self::Mesa => mesa::Mesa::of(settings).removal_plan(settings).0,
            Self::Nouveau => vec![nouveau::root(settings)],
            Self::Fsr4 => vec![settings.paths.fsr4()],
            Self::FsrMfg => mfg::files(&settings.paths.fsr4()).to_vec(),
            Self::RayRegeneration => vec![settings.paths.ray_regeneration()],
            Self::Dlssnr => vec![settings.paths.dlssnr()],
            Self::Dlss => vec![settings.paths.dlss()],
            Self::Dlssg => vec![settings.paths.dlssg()],
            Self::Xess => vec![settings.paths.xess()],
            Self::Xefg => vec![settings.paths.xefg()],
            Self::ApexNr => vec![apex_root(settings)],
        };
        paths.retain(|path| path_present(path));
        paths
    }

    pub fn remove_plan(self, settings: &Settings) -> String {
        let (paths, kept) = match self {
            Self::Mesa => mesa::Mesa::of(settings).removal_plan(settings),
            _ => (self.remove_paths(settings), None),
        };
        if paths.is_empty() {
            return match kept {
                Some(source) => format!("not installed (keeping {}: not managed by PengVIn or has local changes)", source.display()),
                None => "not installed".into(),
            };
        }
        let list = paths
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        match kept {
            Some(source) => format!("would remove {list} (keeping {}: not managed by PengVIn or has local changes)", source.display()),
            None => format!("would remove {list}"),
        }
    }
}

fn apex_root(settings: &Settings) -> PathBuf {
    settings.paths.deps.join("apex-nr")
}

fn path_present(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

pub(super) fn remove_path(path: &Path) -> Result<(), Failure> {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).at(path.display()),
        Ok(meta) if meta.file_type().is_dir() => std::fs::remove_dir_all(path).at(path.display()),
        Ok(_) => std::fs::remove_file(path).at(path.display()),
    }
}

pub fn dlss_files(settings: &Settings) -> dlss::Files {
    let gpus = driver::gpus();
    Driver::choose(settings, &gpus).dlss_files(settings, &gpus)
}

pub fn dlss_refusal(settings: &Settings) -> Option<&'static str> {
    let gpus = driver::gpus();
    let driver = Driver::choose(settings, &gpus);
    driver.dlss_refusal(settings, &driver.dlss_files(settings, &gpus), pengvin_gpu::vk::ngx::core_available())
}

pub fn replace_refused_dlss(settings: &mut Settings) -> Option<String> {
    let gpus = driver::gpus();
    let driver = Driver::choose(settings, &gpus);
    let files = driver.dlss_files(settings, &gpus);
    driver.replace_refused_dlss(settings, &files, pengvin_gpu::vk::ngx::core_available())
}

fn dlssg_kernels(settings: &Settings) -> FrameGenerationKernels {
    let gpus = driver::gpus();
    Driver::choose(settings, &gpus).frame_generation_kernels(settings, &gpus)
}

pub fn ngx(files: &dlss::Files) -> Option<pengvin_gpu::vk::ngx::Libraries> {
    nvidia::native_ready(files, sdk::verified)
}

pub fn dlss_models(settings: &Settings, native: bool) -> Vec<pengvin_gpu::external::dlss::Active> {
    nvidia::installed_models(&settings.dlss_files(native))
}

pub fn dlssg_cache(settings: &Settings) -> PathBuf {
    nvidia::cache(&settings.paths.dlssg())
}

pub fn pending(settings: &Settings) -> Vec<Step> {
    Step::ALL
        .into_iter()
        .filter(|s| s.wanted(settings) && !s.installed(settings))
        .collect()
}

fn expanded(settings: &Settings, steps: &[Step]) -> Vec<Step> {
    let fsr = steps.contains(&Step::Dlss)
        || (steps.contains(&Step::Xess) && (settings.title.menu || settings.display.frame_generation == FrameGeneration::Fsr));
    Step::ALL
        .into_iter()
        // The shim is built from AMD's frame generation DLL, which the FSR step fetches.
        .filter(|s| {
            steps.contains(s)
                || (*s == Step::Fsr4 && (fsr || steps.contains(&Step::FsrMfg)))
                // The module only serves the patched driver.
                || (*s == Step::Mesa && steps.contains(&Step::Nouveau))
        })
        .collect()
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    layers: crate::run::Layers,
    #[arg(
        value_enum,
        value_name = "STEP",
        help = "Defaults to the driver and graphics settings for this profile."
    )]
    steps: Vec<Step>,
    /// Show what each step would do, and change nothing.
    #[arg(long)]
    dry_run: bool,
    /// Save what the steps download into DIR, every step when none is given, to set them up on a computer without
    /// internet.
    #[arg(long, value_name = "DIR")]
    save: Option<PathBuf>,
    /// Install DLSSNR-AMD from this nvngx_dlssnr.dll, or its ZIP, instead of downloading it.
    #[arg(long, value_name = "FILE", conflicts_with = "save")]
    dlssnr_model: Option<PathBuf>,
    /// Remove the named components instead of installing them.
    #[arg(long, conflicts_with_all = ["save", "dlssnr_model"])]
    remove: bool,
}

fn downloads(settings: &Settings, step: Step) -> Result<Vec<sdk::Download>, &'static str> {
    match step {
        Step::Mesa => Err("built from the Mesa Git repository"),
        Step::Nouveau => Ok(nouveau::downloads()),
        Step::Dlss => {
            let files = dlss_files(settings);
            if files.native_only() {
                Ok(nvidia::native_downloads(&files))
            } else {
                Err("its installer downloads the NVIDIA driver")
            }
        }
        Step::FsrMfg => Ok(Vec::new()),
        Step::Fsr4 => Ok(Sdk::fsr4(settings).downloads()),
        Step::Xess => Ok(Sdk::xess(settings).downloads()),
        Step::Xefg => Ok(Sdk::xefg(settings).downloads()),
        Step::RayRegeneration => Ok(rr::downloads()),
        Step::Dlssnr => Ok(dlssnr::downloads().into()),
        Step::ApexNr => Ok(vec![sdk::apex_download()]),
        Step::Dlssg => Ok(nvidia::dlssg_downloads(dlssg_kernels(settings))),
    }
}

fn save(settings: &Settings, steps: &[Step], dir: &Path, dry_run: bool, reporter: &Reporter) -> Result<(), Failure> {
    let nvidia = Driver::preferred(settings, &driver::gpus()).family == Family::Nvidia;
    let steps = if steps.is_empty() {
        Step::ALL.into_iter().filter(|step| *step != Step::Nouveau || nvidia).collect()
    } else {
        steps.to_vec()
    };
    sdk::look_in(settings);
    for step in expanded(settings, &steps) {
        let files = match downloads(settings, step) {
            Ok(files) => files,
            Err(why) => {
                println!("{:<16} needs the internet: {why}", step.name());
                continue;
            }
        };
        let folder = dir.join(step.name());
        for file in files {
            let to = folder.join(&file.name);
            if dry_run {
                println!("{:<16} {} from {}", step.name(), to.display(), file.url);
                continue;
            }
            if sdk::verified(&to, file.sha256) {
                continue;
            }
            std::fs::create_dir_all(&folder).at(folder.display())?;
            reporter.installing_named(en("Saving {name}…"), &file.name);
            sdk::fetch(&file.url, file.sha256, &to, reporter)?;
        }
    }
    if !dry_run {
        println!(
            "On the computer without internet, copy {} into {}.",
            dir.display(),
            sdk::saved(settings).display()
        );
    }
    Ok(())
}

fn used(settings: &Settings, driver: &Driver) -> Vec<Step> {
    let ours = driver.mesa(settings).is_some();
    Step::ALL
        .into_iter()
        .filter(|s| {
            s.wanted(settings)
                || match s {
                    Step::Mesa => ours,
                    Step::Fsr4 => driver.family == Family::Radv,
                    _ => false,
                }
        })
        .collect()
}

fn setup(args: &Args, reporter: &Reporter) -> Result<(), Failure> {
    let resolved = args.layers.asked(Vec::new())?.resolve()?;
    let settings = &resolved.settings;
    if let Some(dir) = &args.save {
        return save(settings, &args.steps, dir, args.dry_run, reporter);
    }
    if args.remove {
        if args.steps.is_empty() {
            return Err(Failure::Config("name at least one component to remove".into()));
        }
        if args.dry_run {
            println!("deps     {}", settings.paths.deps);
            for &step in &args.steps {
                println!("{:<8} {}", step.name(), step.remove_plan(settings));
            }
            return Ok(());
        }
        return remove(&resolved, &args.steps, "pengvin setup --remove", reporter);
    }
    let driver = Driver::preferred(settings, &driver::gpus());
    let model = args.dlssnr_model.as_deref();
    let mut steps = args.steps.clone();
    if model.is_some() {
        steps.push(Step::Dlssnr);
    } else if steps.is_empty() {
        steps = used(settings, &driver);
    }
    let chosen = format!("{}: {}", pengvin_core::config::name(&driver.family), driver.reason);
    let gpus = driver::gpus();
    if driver.family == Family::Nvidia && let Some(gpu) = driver.selected_gpu(settings, &gpus) {
        println!("NVK      {}", crate::run::nouveau::of(gpu).advice());
    }
    if steps.is_empty() {
        println!("nothing to set up for the driver chosen ({chosen})");
        return Ok(());
    }
    if args.dry_run {
        let mesa = mesa::Mesa::of(settings);
        println!("deps     {}", settings.paths.deps);
        println!("driver   {chosen}");
        for step in expanded(settings, &steps) {
            let plan = match step {
                Step::Mesa => mesa.plan()?,
                Step::Nouveau => nouveau::Module::of(settings).plan(),
                Step::Fsr4 => Sdk::fsr4(settings).plan(),
                Step::Xess => Sdk::xess(settings).plan(),
                Step::Xefg => Sdk::xefg(settings).plan(),
                Step::Dlss => {
                    let files = dlss_files(settings);
                    if let Some(why) = dlss_refusal(settings) {
                        why.into()
                    } else if nvidia::dlss_current(&files) {
                        "current".into()
                    } else {
                        let action = if files.native_only() { "fetch" } else { "build d4r and prepare" };
                        let models = files.requested().map(|p| p.name()).collect::<Vec<_>>().join(", ");
                        format!("would {action} {models} in {}", files.folder().display())
                    }
                }
                Step::Dlssnr => dlssnr::plan(&settings.paths.dlssnr(), model)?,
                _ if step.installed(settings) => "current".into(),
                Step::ApexNr => format!(
                    "would fetch Apex NR FG V.B20 from Apex Compute into {}",
                    settings.paths.apex_package().display()
                ),
                Step::RayRegeneration => format!("would fetch AMD Ray Regeneration and build its Vulkan bridge in {}", settings.paths.ray_regeneration().display()),
                Step::FsrMfg => format!("would build the multi-frame generation shim in {}", settings.paths.fsr4().display()),
                Step::Dlssg => {
                    let build = match dlssg_kernels(settings) {
                        FrameGenerationKernels::Driver => "",
                        FrameGenerationKernels::Compiled(_) => " and compile its kernels",
                        FrameGenerationKernels::Nvxrt => " and build nvxrt and its kernel cache",
                    };
                    format!("would fetch DLSS-G{build} in {}", settings.paths.dlssg().display())
                }
            };
            println!("{:<8} {}", step.name(), plan.replace('\n', "\n         "));
        }
        return Ok(());
    }
    install(&resolved, &steps, model, "pengvin setup", reporter)
}

pub fn install(resolved: &Resolved, steps: &[Step], model: Option<&Path>, command: &str, reporter: &Reporter) -> Result<(), Failure> {
    install_with_model(resolved, steps, command, reporter, &mut StartupStep::Setup, model)
}

pub fn remove(resolved: &Resolved, steps: &[Step], command: &str, reporter: &Reporter) -> Result<(), Failure> {
    remove_in_state(resolved, steps, &pengvin_core::paths::state_home(), command, reporter)
}

pub(crate) fn remove_in_state(
    resolved: &Resolved,
    steps: &[Step],
    state: &Path,
    command: &str,
    reporter: &Reporter,
) -> Result<(), Failure> {
    let settings = &resolved.settings;
    let deps = &settings.paths.deps;
    if unsafe { libc::geteuid() } == 0 && std::env::var_os("SUDO_UID").is_some() {
        return Err(Failure::Config(format!(
            "setup under sudo would leave {deps} owned by root: run it as yourself"
        )));
    }
    if !deps.is_dir() {
        return Ok(());
    }
    // Hold run.lock before setup.lock (same order as a title launch) so components cannot be removed while the title runs.
    let _run_lock = crate::run::session::take_run_lock(state, command, resolved.profile.as_deref())?;
    let holder = Holder {
        pid: std::process::id(),
        command: command.to_owned(),
        profile: resolved.profile.clone(),
        started: clock::iso(clock::now()),
    };
    let _lock = lock::acquire(&deps.join("setup.lock"), &holder, "setup")?;
    for &step in steps {
        reporter.installing_named(en("Removing {name}…"), step.title());
        match step {
            Step::Mesa => mesa::Mesa::of(settings).remove(settings, reporter)?,
            Step::Fsr4 => remove_path(&settings.paths.fsr4())?,
            Step::FsrMfg => {
                for path in mfg::files(&settings.paths.fsr4()) {
                    remove_path(&path)?;
                }
            }
            Step::Nouveau => remove_path(&nouveau::root(settings))?,
            Step::RayRegeneration => remove_path(&settings.paths.ray_regeneration())?,
            Step::Dlssnr => remove_path(&settings.paths.dlssnr())?,
            Step::Dlss => remove_path(&settings.paths.dlss())?,
            Step::Dlssg => remove_path(&settings.paths.dlssg())?,
            Step::Xess => remove_path(&settings.paths.xess())?,
            Step::Xefg => remove_path(&settings.paths.xefg())?,
            Step::ApexNr => remove_path(&apex_root(settings))?,
        }
        reporter.note(&format!("{}: removed", step.title()));
    }
    Ok(())
}

pub(crate) fn installing(
    resolved: &Resolved,
    steps: &[Step],
    command: &str,
    reporter: &Reporter,
    current: &mut StartupStep,
) -> Result<(), Failure> {
    install_with_model(resolved, steps, command, reporter, current, None)
}

fn install_with_model(
    resolved: &Resolved,
    steps: &[Step],
    command: &str,
    reporter: &Reporter,
    current: &mut StartupStep,
    model: Option<&Path>,
) -> Result<(), Failure> {
    *current = StartupStep::Setup;
    let settings = &resolved.settings;
    let deps = &settings.paths.deps;
    if unsafe { libc::geteuid() } == 0 && std::env::var_os("SUDO_UID").is_some() {
        return Err(Failure::Config(format!(
            "setup under sudo would leave {deps} owned by root: run it as yourself"
        )));
    }
    std::fs::create_dir_all(deps).at(deps)?;
    let holder = Holder {
        pid: std::process::id(),
        command: command.to_owned(),
        profile: resolved.profile.clone(),
        started: clock::iso(clock::now()),
    };
    let _lock = lock::acquire(&deps.join("setup.lock"), &holder, "setup")?;
    sdk::look_in(settings);
    for step in expanded(settings, steps) {
        if crate::run::child::stopped() {
            return Err(Failure::Tool("Installation cancelled".into()));
        }
        *current = match step {
            Step::Dlssnr => StartupStep::Setup,
            Step::Mesa | Step::Nouveau => StartupStep::Mesa,
            Step::Fsr4 => StartupStep::Fsr4,
            Step::FsrMfg => StartupStep::FsrMfg,
            Step::RayRegeneration => StartupStep::RayRegeneration,
            Step::Dlss => StartupStep::Dlss,
            Step::Dlssg => StartupStep::Dlssg,
            Step::Xess => StartupStep::Xess,
            Step::Xefg => StartupStep::Xefg,
            Step::ApexNr => StartupStep::ApexNr,
        };
        match step {
            Step::Mesa => mesa::Mesa::of(settings).run(reporter)?,
            Step::Nouveau => nouveau::Module::of(settings).build(reporter)?,
            Step::Fsr4 => Sdk::fsr4(settings).run(reporter)?,
            Step::RayRegeneration => rr::build(&settings.paths.ray_regeneration(), reporter)?,
            Step::Dlssnr => dlssnr::install(&settings.paths.dlssnr(), model, reporter)?,
            Step::FsrMfg => mfg::build(&settings.paths.fsr4(), reporter)?,
            Step::Xess => Sdk::xess(settings).run(reporter)?,
            Step::Xefg => Sdk::xefg(settings).run(reporter)?,
            Step::ApexNr => sdk::apex(settings, reporter)?,
            Step::Dlss => match dlss_refusal(settings) {
                Some(why) => return Err(Failure::Config(why.into())),
                None => nvidia::dlss(&dlss_files(settings), reporter)?,
            },
            Step::Dlssg => nvidia::dlssg(&settings.paths.dlssg(), dlssg_kernels(settings), reporter)?,
        }
        if step != Step::Mesa && !step.installed(settings) {
            return Err(Failure::Build(format!("{} verification failed", step.title())));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Current,
    Stale,
    Missing,
    Unused,
}

#[derive(Debug, Clone)]
pub struct Status {
    pub title: &'static str,
    pub step: Step,
    pub state: State,
    pub place: PathBuf,
    pub removable: bool,
}

fn neural(settings: &Settings) -> State {
    match pengvin_gpu::vk::dlssnr::inspect(&settings.paths.dlssnr()) {
        None => State::Unused,
        Some(install) if !install.adjustable || !install.complete => State::Stale,
        Some(_) => State::Current,
    }
}

pub fn status(settings: &Settings, driver: &Driver) -> Vec<Status> {
    let mesa = mesa::Mesa::of(settings);
    let kind = driver.mesa(settings);
    let state = match mesa.installed() {
        mesa::Installed::Current => State::Current,
        mesa::Installed::Stale | mesa::Installed::Broken { .. } => State::Stale,
        mesa::Installed::Missing if kind.is_some() => State::Missing,
        mesa::Installed::Missing => State::Unused,
    };
    let module = nouveau::Module::of(settings);
    let nouveau = (driver.family == Family::Nvidia).then(|| Status {
        title: Step::Nouveau.title(),
        step: Step::Nouveau,
        state: if module.current() {
            State::Current
        } else if module.present() {
            State::Stale
        } else {
            State::Unused
        },
        place: nouveau::root(settings),
        removable: Step::Nouveau.removable(settings),
    });
    let graphics = |step: Step, place| {
        let state = if step.installed(settings) {
            State::Current
        } else if step.wanted(settings) && (step != Step::Dlss || dlss_refusal(settings).is_none()) {
            State::Missing
        } else {
            State::Unused
        };
        Status { title: step.title(), step, state, place, removable: step.removable(settings) }
    };
    let mesa = Status {
        title: mesa.driver().title(),
        step: Step::Mesa,
        state,
        place: mesa.place().to_path_buf(),
        removable: mesa.removable(settings),
    };
    let steps = [
        graphics(Step::Fsr4, settings.paths.fsr4()),
        graphics(Step::FsrMfg, settings.paths.fsr4()),
        graphics(Step::RayRegeneration, settings.paths.ray_regeneration()),
        Status {
            title: Step::Dlssnr.title(),
            step: Step::Dlssnr,
            state: neural(settings),
            place: settings.paths.dlssnr(),
            removable: Step::Dlssnr.removable(settings),
        },
        graphics(Step::Dlss, settings.paths.dlss()),
        graphics(Step::Dlssg, settings.paths.dlssg()),
        graphics(Step::Xess, settings.paths.xess()),
        graphics(Step::Xefg, settings.paths.xefg()),
        graphics(Step::ApexNr, settings.paths.apex_nr()),
    ];
    std::iter::once(mesa).chain(nouveau).chain(steps).collect()
}

pub fn run(args: Args) -> ExitCode {
    match setup(&args, &Reporter::new(false)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("pengvin: {failure}");
            ExitCode::from(failure.code())
        }
    }
}

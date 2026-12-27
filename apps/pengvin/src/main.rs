mod arena;
mod benchmark;
mod census;
mod diagnostics;
mod fg_replay;
mod frame_trace;
#[cfg(feature = "frame-work")]
mod frame_work;
mod glass_scene;
mod graphics_ui;
#[cfg(feature = "launcher")]
mod gui;
mod heat_haze;
mod input;
mod inspect;
#[cfg(feature = "launcher")]
mod install;
mod light;
mod logging;
use pengvin_game::mips;
#[cfg(feature = "launcher")]
mod mod_browser;
#[cfg(feature = "launcher")]
mod mod_builds;
mod mods_folder;
mod openxbl;
mod pengvin_menu;
mod playtime;
mod policy;
#[cfg(feature = "launcher")]
mod priority;
#[cfg(feature = "profiling")]
mod profiling;
mod replay;
mod revision;
mod run;
mod settings;
mod setup;
mod shaders;
mod shared_memory;
mod slot2;
#[cfg(feature = "launcher")]
mod space;
mod stream_pager;
mod shadows;
mod frame_input;
mod title;
mod upscaler_replay;
mod tree_lod;
mod vignette;
mod world_markers;

use std::os::fd::RawFd;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "pengvin",
    version,
    about = "Run an Xbox Series title natively on Linux"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the title: shaders first, then the title, with its log and run record kept.
    #[command(after_help = "\
Settings come from ~/.config/PengVIn/config.toml, then its [profile.NAME], then the flags.
Exit codes: the title's own; 2 config, 10 a tool failed, 11 driver, 13 game files, 14 another run holds the lock, 15 the bench's route did not finish, 130 interrupted.")]
    Run(run::Args),
    #[command(about = "Review diagnostic permissions and manage reports.")]
    Diagnostics(diagnostics::Cli),
    /// Send a command to the title with dev.console_socket enabled, or read lines from stdin.
    Console(run::console::Args),
    /// Run the scripted benchmark and export its evidence.
    Benchmark(benchmark::cli::Cli),
    #[command(about = "Run a measurement request inside the isolated runtime.")]
    Measure { request: PathBuf },
    #[cfg(feature = "launcher")]
    #[command(about = "Run experiments or manage the experiment queue.")]
    Experiments(pengvin_experiments::Cli),
    #[command(
        about = "Install the graphics driver, upscalers and frame generation.",
        after_help = "\
Exit codes: 2 config, 10 a tool failed, 12 something to install first, 14 another setup holds the lock, 20 fetch, 30 the Mesa checkout, 40 build."
    )]
    Setup(setup::Args),
    /// Switch the NVIDIA card between Nouveau, for NVK, and NVIDIA's driver without a reboot.
    Driver(run::nouveau::Args),
    /// Open the launcher: play, the settings of each profile, the logs, setup and updates in a window.
    #[cfg(feature = "launcher")]
    Gui(gui::Args),
    /// Make this build the installed one: a copy under ~/.local/share/PengVIn/versions, the
    /// `current` link to it, and the application shortcut that starts `pengvin gui` from there.
    #[cfg(feature = "launcher")]
    Install(install::Args),
    #[command(about = "Build and install the latest signed source from Radicle.")]
    #[command(after_help = "\
Exit codes: 10 a tool failed, 12 missing requirement, 14 another update holds the lock, 20 fetch, 30 the source checkout, 40 build.")]
    #[cfg(feature = "launcher")]
    Update,
    /// What a run recorded with --profiling: with no command, the recordings there are.
    #[cfg(feature = "profiling")]
    Profiling(profiling::Cli),
    #[command(about = "Read a .pvlight capture, or list local captures.")]
    Light(light::Cli),
    /// Offline deterministic A/B replay of captured frame generation inputs across FG backends.
    FgReplay(fg_replay::Args),
    /// Offline deterministic A/B replay of captured pre-upscale HDR inputs across upscalers.
    UpscalerReplay(upscaler_replay::Args),
    #[cfg(feature = "frame-work")]
    #[command(about = "Replay frame work offline. Only presentation needs a GPU.")]
    FrameWork(frame_work::Args),
    /// Compile shaders without running the title, or look into them.
    Shaders {
        #[command(flatten)]
        config: run::Config,
        #[command(subcommand)]
        command: ShadersCommand,
    },
    /// Map and bind a title executable without running it.
    Bind {
        #[command(flatten)]
        config: run::Config,
        /// The config's game executable when left out.
        exe: Option<PathBuf>,
        /// List every import with who answers it: `hle`, `title`, the `pengvin-win32` slice and module, or `missing`.
        #[arg(long)]
        imports: bool,
    },
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths (the config's game when
    /// none is given) and show which ones our runtime covers.
    Census {
        #[command(flatten)]
        config: run::Config,
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
        /// Write one row per `dll!function` (class, `no-wine` slice, images using it) to this file.
        #[arg(long)]
        tsv: Option<PathBuf>,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// List the pads the runtime sees: evdev node, kind, bus, rumble, and the hidraw node that
    /// takes triggers and light bar (and whether this user may write it). Changes nothing.
    Input,
    #[command(hide = true)]
    #[cfg(feature = "launcher")]
    Ask(gui::ask::Args),
    #[command(hide = true)]
    #[cfg(feature = "launcher")]
    PickSave(gui::pick::Args),
    #[command(hide = true)]
    #[cfg(feature = "launcher")]
    ShadersProgress,
    #[command(hide = true)]
    #[cfg(feature = "launcher")]
    ProbeDlssnr { card: Option<String> },
    #[command(hide = true)]
    Title {
        #[arg(long)]
        handoff_fd: RawFd,
        #[arg(long)]
        channel_fd: RawFd,
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    #[command(hide = true)]
    Step {
        #[arg(long)]
        handoff_fd: RawFd,
        #[arg(long)]
        channel_fd: RawFd,
    },
}

#[derive(Subcommand)]
enum ShadersCommand {
    /// Compile every shader the title ships, as the run does once the title closes.
    Compile {
        /// Only the ones the title has used, as the run does before the title starts.
        #[arg(long)]
        first_uses: bool,
    },
    /// One compute pipeline of shaders.rpf and nothing beside it, with the step's memory
    /// before our translation, after it and after the driver's pipeline creation.
    Alone {
        /// compute:INDEX[:counted|:guess=G]
        which: String,
        /// Keep the module given to the driver in this file.
        #[arg(long)]
        spirv: Option<PathBuf>,
    },
    /// Every program of shaders.rpf, largest estimate first, as a TSV.
    Rank {
        /// Translate every compute program for this target too: native or nvidia.
        #[arg(long)]
        translate: Option<String>,
    },
    /// The near-identical compute programs a compile builds as one, translated for a target
    /// (native or nvidia) alone and merged, as a TSV: indices, their words, the merged words.
    Merges {
        #[arg(long, default_value = "nvidia")]
        translate: String,
    },
}

fn maps_the_title() -> bool {
    std::env::args_os()
        .nth(1)
        .is_some_and(|command| command == "title" || command == "bind")
}

#[global_allocator]
static REGIONS: pengvin_linux::region::Regions = pengvin_linux::region::Regions;

fn main() -> ExitCode {
    let helper = std::env::args_os().nth(1);
    if helper.as_ref().is_some_and(|command| command == pengvin_win32::steam_overlay::HELPER) {
        pengvin_win32::steam_overlay::serve();
    }
    if helper.as_ref().is_some_and(|command| command == pengvin_linux::host_sockets::HELPER) {
        pengvin_linux::host_sockets::serve();
    }
    if helper.is_some_and(|command| command == pengvin_linux::programs::HELPER) {
        let offline = std::env::args_os().nth(2);
        let offline = offline.is_some_and(|o| o == pengvin_linux::programs::OFFLINE);
        pengvin_linux::programs::serve(offline);
    }
    let window = maps_the_title().then(|| pengvin_linux::mem::hold(pengvin_linux::mem::SPACE));
    let _logging = crate::logging::init();
    #[cfg(feature = "launcher")]
    if window.is_some() {
        let prefs = gui::preferences::Preferences::load().ok();
        let code = prefs.as_ref().map_or("", |p| p.language());
        pengvin_core::hud::set_menu_zh_cn(pengvin_gui::locale::chosen(code).code == "zh_CN");
    }
    pengvin_linux::sys::register_exit_flush(crate::logging::flush);
    pengvin_linux::crash::register_log_pending(
        crate::logging::pending_flag(),
        crate::logging::pending_bytes(),
    );
    if let Some(Err(why)) = window {
        tracing::error!("{why}");
        eprintln!(
            "pengvin: the title's address space could not be held in this process; not running with memory the card driver could map over"
        );
        if let Command::Title { channel_fd, .. } = Cli::parse().command {
            let _ = CHANNEL.set(run::channel::Channel::adopt(channel_fd));
            refused(&why.to_string());
        }
        return ExitCode::FAILURE;
    }
    match dispatch(Cli::parse().command) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("pengvin: {error:#}");
            refused(&format!("{error:#}"));
            ExitCode::FAILURE
        }
    }
}

fn refused(why: &str) {
    if let Some(channel) = CHANNEL.get() {
        channel.send(&run::channel::Message::Failed { why: why.to_owned() });
    }
}

fn resolved(config: &run::Config) -> Result<settings::Resolved> {
    config
        .asked(None, None)
        .and_then(|asked| asked.resolve())
        .map_err(|failure| anyhow::anyhow!("{failure}"))
}

fn game(resolved: &settings::Resolved) -> Result<run::plan::GameDir> {
    run::plan::GameDir::check(&resolved.settings, &resolved.file).map_err(|failure| anyhow::anyhow!("{failure}"))
}

static CHANNEL: std::sync::OnceLock<run::channel::Channel> = std::sync::OnceLock::new();

pub(crate) fn tell(message: &run::channel::Message) {
    if let Some(channel) = CHANNEL.get() {
        channel.send(message);
    }
}

fn device_lost(why: &str) {
    pengvin_game::constant_heap::at_device_loss();
    if let Some(channel) = CHANNEL.get() {
        channel.send(&run::channel::Message::DeviceLost { why: why.to_owned() });
    }
}

fn card_stopped(at: String) {
    if let Some(channel) = CHANNEL.get() {
        channel.send(&run::channel::Message::CardStopped { at });
    }
}

fn lost_measured() {
    if let Some(channel) = CHANNEL.get() {
        channel.flush_instruments();
    }
}

fn route_ended(end: &pengvin_runtime::route::End) {
    use pengvin_runtime::route::End;
    #[cfg(feature = "frame-work")]
    let capture = pengvin_gpu::d3d12x::work::drain();
    if let Some(channel) = CHANNEL.get() {
        channel.flush_instruments();
        channel.send(&match end {
            #[cfg(feature = "frame-work")]
            End::Done if capture.is_err() => run::channel::Message::RouteLost { why: capture.unwrap_err() },
            End::Done => match pengvin_gpu::external::rr::shortfall() {
                Some(why) => run::channel::Message::RouteLost { why },
                None => run::channel::Message::RouteDone,
            },
            End::Lost(why) => run::channel::Message::RouteLost { why: why.clone() },
        });
    }
    if settings::get().dev.script.exit_at_end {
        pengvin_win32::psm::end_title("the route ended");
    }
}

#[cfg(feature = "launcher")]
fn installed(done: Result<(), run::failure::Failure>) -> ExitCode {
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("pengvin: {failure}");
            ExitCode::from(failure.code())
        }
    }
}

fn dispatch(command: Command) -> Result<ExitCode> {
    match &command {
        Command::Title { .. } | Command::Step { .. } | Command::FgReplay(_) => {}
        #[cfg(feature = "frame-work")]
        Command::FrameWork(_) => {}
        _ => { crate::logging::start_writer(); }
    }
    match command {
        #[cfg(feature = "launcher")]
        Command::Experiments(cli) => {
            pengvin_experiments::run(cli, benchmark::cli::services(None, Vec::new()))?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::Measure { request } => return benchmark::cli::measure(request),
        Command::Run(args) => return Ok(run::run(args)),
        Command::Diagnostics(cli) => { cli.run()?; return Ok(ExitCode::SUCCESS); }
        Command::Console(args) => return run::console::client(args),
        Command::FgReplay(args) => {
            fg_replay::run(args)?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::UpscalerReplay(args) => {
            upscaler_replay::run(args)?;
            return Ok(ExitCode::SUCCESS);
        }
        #[cfg(feature = "frame-work")]
        Command::FrameWork(args) => {
            frame_work::run(args)?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::Benchmark(cli) => return benchmark::cli::run(cli),
        Command::Setup(args) => return Ok(setup::run(args)),
        Command::Driver(args) => return Ok(run::nouveau::switch(args)),
        #[cfg(feature = "launcher")]
        Command::Gui(args) => return Ok(gui::run(args)),
        #[cfg(feature = "launcher")]
        Command::Ask(args) => return Ok(gui::ask::run(&args)),
        #[cfg(feature = "launcher")]
        Command::PickSave(args) => return Ok(gui::pick::run(&args)),
        #[cfg(feature = "launcher")]
        Command::ShadersProgress => return Ok(gui::shaders::window()),
        #[cfg(feature = "launcher")]
        Command::ProbeDlssnr { card } => {
            let mut settings = pengvin_gpu::settings::Settings::for_tools();
            settings.card = card.map(pengvin_gpu::settings::Card::try_from).transpose().map_err(anyhow::Error::msg)?;
            pengvin_gpu::settings::install(settings);
            let supported = pengvin_gpu::vk::VkContext::select()?.supports_dlssnr()?;
            return Ok(if supported { ExitCode::SUCCESS } else { ExitCode::FAILURE });
        }
        #[cfg(feature = "launcher")]
        Command::Install(args) => {
            let done = install::install(&args).map(|installed| {
                println!("installed commit {} as {}", installed.commit, install::current().join("pengvin").display());
                let config = pengvin_core::paths::config_file();
                match settings::aside::bring_back(&config) {
                    Ok(keys) if keys.len() == 1 => println!("setting {} back from {}", keys[0], settings::aside::file(&config).display()),
                    Ok(keys) if !keys.is_empty() => println!("{} settings back from {}", keys.len(), settings::aside::file(&config).display()),
                    Ok(_) => {}
                    Err(failure) => eprintln!("pengvin: {failure}"),
                }
            });
            return Ok(installed(done));
        }
        #[cfg(feature = "launcher")]
        Command::Update => {
            let updated = gui::preferences::Preferences::load()
                .and_then(|prefs| {
                    install::update(
                        &run::Reporter::new(false),
                        prefs.update_channel(),
                        prefs.update_source(),
                        None,
                        prefs.clean_builds(),
                    )
                })
                .map(|updated| match updated {
                    install::Updated::To(commit) => println!("update: commit {commit} is installed"),
                    install::Updated::Already(commit) => println!("update: commit {commit} is the newest, and it is installed"),
                });
            return Ok(installed(updated));
        }
        #[cfg(feature = "profiling")]
        Command::Profiling(cli) => return profiling::run(cli),
        Command::Light(cli) => light::read(cli)?,
        Command::Shaders { config, command } => {
            let command = match command {
                ShadersCommand::Compile { first_uses } => run::Shaders::Compile { first_uses },
                ShadersCommand::Alone { which, spirv } => run::Shaders::Alone { which, spirv },
                ShadersCommand::Rank { translate } => {
                    let resolved = resolved(&config)?;
                    let game = game(&resolved)?;
                    settings::install(&resolved.settings, &settings::Decided::outside_a_run(&resolved.settings.experiments));
                    shaders::rank(game.path(), translate.as_deref())?;
                    return Ok(ExitCode::SUCCESS);
                }
                ShadersCommand::Merges { translate } => {
                    let resolved = resolved(&config)?;
                    let game = game(&resolved)?;
                    settings::install(&resolved.settings, &settings::Decided::outside_a_run(&resolved.settings.experiments));
                    for line in pengvin_gpu::d3d12x::precompile::merges(game.path(), &translate, |n| eprintln!("{n}")).map_err(|why| anyhow::anyhow!(why))? {
                        println!("{line}");
                    }
                    return Ok(ExitCode::SUCCESS);
                }
            };
            return Ok(run::shaders(&config, command));
        }
        Command::Bind { config, exe, imports } => {
            let resolved = resolved(&config)?;
            let exe = match exe {
                Some(exe) => exe,
                None => game(&resolved)?.exe(),
            };
            settings::install(&resolved.settings, &settings::Decided::outside_a_run(&resolved.settings.experiments));
            title::run(&exe, title::Mode::Bind { imports })?;
        }
        Command::Inspect { file, imports, exports } => inspect::run(&file, imports, exports)?,
        Command::Census { config, paths, strict, missing, tsv } => {
            let paths = if paths.is_empty() {
                vec![game(&resolved(&config)?)?.path().to_path_buf()]
            } else {
                paths
            };
            census::run(paths, strict, missing, tsv)?;
        }
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list)?,
        Command::Input => input::run()?,
        Command::Title { handoff_fd, channel_fd, title_args } => {
            let handoff: run::TitleHandoff = run::channel::handoff(handoff_fd).map_err(anyhow::Error::msg)?;
            let _ = CHANNEL.set(run::channel::Channel::adopt(channel_fd));
            if let Some(diagnostics) = handoff.diagnostics {
                diagnostics.install();
            }
            if let Some(inputs) = handoff.instruments {
                if !inputs.points.is_empty() {
                    pengvin_runtime::route::scene::on_dwell(|entering| {
                        if let Some(channel) = CHANNEL.get() {
                            channel.send(&run::channel::Message::Dwell {
                                entering,
                                at_us: pengvin_gpu::light::at_us(),
                            });
                        }
                    });
                }
                if inputs.metrics.iter().any(|name| name == "lost.program") {
                    pengvin_gpu::vk::trail::ask();
                }
                let origin = handoff.benchmark.as_ref().map(|b| b.origin_ns);
                pengvin_core::measurement::instruments::install(inputs, move || match origin {
                    Some(ns) => benchmark::cli::now_ns().saturating_sub(ns) / 1000,
                    None => pengvin_gpu::light::at_us(),
                });
            }
            if let Some(round) = handoff.round {
                benchmark::round::title::install(round);
            }
            pengvin_gpu::d3d12x::on_device_lost(device_lost);
            pengvin_gpu::d3d12x::on_card_stopped(card_stopped);
            pengvin_gpu::d3d12x::on_lost_measured(lost_measured);
            pengvin_hle::modules::d3d12x::on_host_failure(refused);
            pengvin_loader::set_crash_supplement(pengvin_gpu::d3d12x::at_crash);
            pengvin_runtime::route::on_end(route_ended);
            if handoff.study_gpu {
                pengvin_gpu::light::enable_study_gpu();
            }
            if handoff.allocations {
                pengvin_gpu::light::enable_allocations();
            }
            if handoff.trail {
                pengvin_gpu::vk::trail::want();
                pengvin_core::cuts::leave_off(&["targets-dispatch-split", "groups-tiles"]);
            }
            if handoff.measurement && handoff.settings.run.performance_history {
                pengvin_runtime::route::on_view(|mut view| {
                    view.at_us = pengvin_gpu::light::at_us();
                    if let Some(channel) = CHANNEL.get() {
                        channel.send(&run::channel::Message::View(view));
                    }
                });
            }
            if handoff.settings.run.performance_history {
                pengvin_runtime::route::on_progress(|permille| {
                    pengvin_gpu::d3d12x::dispatch_time::progress(permille);
                    if let Some(channel) = CHANNEL.get() {
                        channel.send(&run::channel::Message::RouteProgress { permille });
                    }
                });
                pengvin_runtime::route::on_marker(|| {
                    pengvin_gpu::d3d12x::dispatch_time::start();
                    if let Some(channel) = CHANNEL.get() {
                        channel.send(&run::channel::Message::RouteMarker { at_us: pengvin_gpu::light::at_us() });
                    }
                });
            }
            settings::install_title(&handoff.settings, &handoff.decided, handoff.measurement);
            settings::install_written(handoff.written.clone());
            pengvin_gpu::d3d12x::dispatch_time::select_draw().map_err(anyhow::Error::msg)?;
            if !handoff.compute.is_empty() {
                let game = handoff.exe.parent().ok_or_else(|| anyhow::anyhow!("missing title path"))?;
                pengvin_gpu::d3d12x::dispatch_time::select(game, &handoff.compute).map_err(anyhow::Error::msg)?;
            }
            let play = handoff.benchmark.as_ref().is_none_or(|bench| bench.interactive);
            if play && !handoff.measurement && handoff.settings.dev.script.route.is_none() {
                diagnostics::enable_marking();
            }
            if let Some(benchmark) = handoff.benchmark {
                let installed = run::channel::install_benchmark(&benchmark, CHANNEL.get().expect("title channel"));
                if let Err(error) = installed {
                    if !benchmark.interactive {
                        return Err(error);
                    }
                    tracing::warn!(%error, "in-game benchmarking unavailable");
                }
            }
            #[cfg(feature = "profiling")]
            if let Some(fd) = handoff.probes {
                profiling::attach(fd)?;
                if let Some(lap) = handoff.lap {
                    pengvin_core::cuts::lap::plan(lap);
                }
            }
            pengvin_hle::runtime::set_title_args(title_args);
            if let Some(path) = &handoff.settings.dev.threads_log {
                pengvin_linux::thread::log_to(path);
            }
            pengvin_gpu::splash::set_commit(revision::SHORT.to_owned());
            // The title started straight away, without the launcher, also turns the Christmas theme on on December 25.
            #[cfg(feature = "launcher")]
            pengvin_gpu::splash::set_christmas(gui::preferences::Preferences::load().is_ok_and(|mut preferences| {
                if let Err(failure) = preferences.christmas_day(gui::local_date()) {
                    tracing::warn!(why = %failure.message(), "christmas theme not saved");
                }
                preferences.christmas_splash()
            }));
            pengvin_win32::achievements::set_active_profile(handoff.profile.as_deref());
            pengvin_win32::achievements::set_popups(handoff.settings.title.achievement_popups);
            pengvin_hle::modules::audio::sink::install_achievement_chime();
            shared_memory::SHARING_MIB.store(handoff.sharing_mib, std::sync::atomic::Ordering::Relaxed);
            if handoff.shaders_beside {
                pengvin_gpu::d3d12x::filled_beside();
            }
            let execution = title::run(&handoff.exe, title::Mode::Execute { play });
            if let Some(channel) = CHANNEL.get() {
                channel.flush_instruments();
            }
            execution?;
        }
        Command::Step {
            handoff_fd,
            channel_fd,
        } => {
            let mut handoff: run::precompile::StepHandoff =
                run::channel::handoff(handoff_fd).map_err(anyhow::Error::msg)?;
            if let Some(inputs) = handoff.instruments.take() {
                let start = std::time::Instant::now();
                pengvin_core::measurement::instruments::install(inputs, move || {
                    start.elapsed().as_micros() as u64
                });
            }
            let channel = run::channel::Channel::adopt(channel_fd);
            settings::install(&handoff.settings, &handoff.decided);
            pengvin_linux::net::isolate_loopback_only().map_err(anyhow::Error::msg)?;
            crate::logging::start_writer();
            let exit = shaders::step(handoff, &channel);
            channel.flush_instruments();
            return Ok(exit);
        }
    }
    Ok(ExitCode::SUCCESS)
}

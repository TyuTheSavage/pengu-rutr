mod ahead;
mod map_types;
mod mixer;
mod native_jobs;
pub(crate) use native_jobs::prepare::assets;
mod native_tables;
mod skins;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use pengvin_core::bench_stats::{Segment, Summary};
use pengvin_core::diagnostics::StartupStep;
use pengvin_core::hud::Level;
use pengvin_gpu::hud::{Report, Results, ResultsExport, ResultsSettings, SystemInfo};
use pengvin_game::{frame_rate, resolution::{self, Fsr4Preset, Scaling, Upscaler}};
use pengvin_game::graphics_settings::{Graphics, Quality};
use pengvin_runtime::script_hook::{BenchmarkResults, BenchmarkResultsHooks};

use crate::benchmark::provenance::MenuGraphics;
use crate::benchmark::{CacheState, measured_hud_levels, shader_object_cache_label};

struct ShownBenchmark {
    run_id: String,
    summary: Option<Summary>,
    hud_level: Option<Level>,
    graphics: MenuGraphics,
    generated: bool,
}

struct BenchmarkReports {
    shown: Option<ShownBenchmark>,
    /// By HUD level and whether frame generation ran.
    previous: BTreeMap<(Level, bool), (MenuGraphics, Summary)>,
}

static BENCHMARK_REPORTS: Mutex<BenchmarkReports> = Mutex::new(BenchmarkReports {
    shown: None,
    previous: BTreeMap::new(),
});

impl BenchmarkReports {
    fn finish(&mut self, run_id: &str, export: ResultsExport) {
        if let Some(shown) = self.shown.take_if(|shown| shown.run_id == run_id)
            && export == ResultsExport::Saved
            && let (Some(level), Some(summary)) = (shown.hud_level, shown.summary)
        {
            self.previous.insert((level, shown.generated), (shown.graphics, summary));
        }
    }

    fn comparable(&self, hud_level: Option<Level>, generated: bool, graphics: &MenuGraphics) -> Option<Summary> {
        let (prior, summary) = self.previous.get(&(hud_level?, generated))?;
        (graphics == prior).then(|| summary.clone())
    }
}

fn stable_hud_level(changes: &[(u64, Level)], start: u64, end: u64) -> Option<Level> {
    let levels = measured_hud_levels(changes, start, end);
    match levels.as_slice() {
        [level] => Some(level.level),
        _ => None,
    }
}

/// The level the HUD held through the measured window, from the history frozen with the run.
fn results_hud_level(results: &BenchmarkResults) -> Option<Level> {
    let window = results.windows.iter().find(|window| window.segment == Segment::Measured)?;
    stable_hud_level(&results.hud_changes, window.start_ns, window.end_ns)
}

fn show_benchmark_results(results: BenchmarkResults) -> Report {
    let mut system = SystemInfo::default();
    let mut settings = ResultsSettings::default();
    if let Some(source) = crate::run::session::results_system(&results.run_id) {
        let shader_object_cache = source.shader_object_cache.as_ref().map(shader_object_cache_label);
        system = SystemInfo {
            cpu: source.cpu,
            gpu: source.gpu,
            driver: source.driver,
            kernel: source.kernel_release,
        };
        settings = ResultsSettings {
            render_extent: source.render_extent_px,
            output_extent: source.output_extent_px,
            upscaler: source.upscaler,
            frame_generation: results.frame_generation,
            shown_fps: results.shown_fps,
            shader_object_cache,
            cache: source.cache.map(|state| match state {
                CacheState::Cold => "Cold".into(),
                CacheState::Warm => "Warm".into(),
            }),
        };
    }
    let mut reports = BENCHMARK_REPORTS.lock().unwrap_or_else(|e| e.into_inner());
    let hud_level = results_hud_level(&results);
    let graphics = MenuGraphics::current();
    let generated = results.frame_generation == Some(true);
    let report = Report::new(Results {
        run_id: results.run_id.clone(),
        rush_hour: results.rush_hour,
        origin: results.origin,
        samples: results.samples,
        windows: results.windows,
        previous: reports.comparable(hud_level, generated, &graphics),
        system,
        settings,
        timestamp: None,
    });
    reports.shown = Some(ShownBenchmark {
        run_id: results.run_id,
        summary: report.summary().cloned(),
        hud_level,
        graphics,
        generated,
    });
    report
}

fn update_benchmark_results_export(run_id: &str, export: ResultsExport) {
    BENCHMARK_REPORTS.lock().unwrap_or_else(|e| e.into_inner()).finish(run_id, export);
}

#[derive(Clone, Copy)]
pub enum Mode {
    Bind { imports: bool },
    Execute { play: bool },
}

fn check_cpu_features_with(has_avx2: bool) -> Result<()> {
    if has_avx2 {
        return Ok(());
    }
    anyhow::bail!("this CPU does not support AVX2, which Xbox Series titles require");
}

fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    check_cpu_features_with(has_avx2)
}

fn attach_fsr(preset: Option<Fsr4Preset>, menu: bool) -> Option<Fsr4Preset> {
    if preset.is_none() && !menu {
        return None;
    }
    let settings = crate::settings::get();
    pengvin_hle::modules::fidelityfx::set_prefer_fsr3(
        settings.display.upscaler == pengvin_game::resolution::Upscaler::Fsr3,
    );
    let dir = settings.paths.fsr4();
    if preset.is_none() {
        pengvin_hle::modules::fidelityfx::defer_attach();
    }
    match pengvin_hle::modules::fidelityfx::ask(&dir) {
        Ok(what) => {
            println!("fsr4: {what}{}", if preset.is_some() { "" } else { " (ready for the menu to switch to)" });
            preset
        }
        Err(why) => {
            if preset.is_some() {
                println!("fsr4: {why}: the title's own upscaler runs");
            }
            None
        }
    }
}

/// The display the benchmark reports: the output the patches applied (the title's own default when
/// they refused), its render extent and the upscaler that is really in place.
struct DisplayReport {
    output: [u32; 2],
    render: [u32; 2],
    upscaler: String,
}

fn display_report(
    applied_output: Option<(u32, u32)>,
    scaling: Scaling,
    display: &crate::settings::Display,
) -> DisplayReport {
    let output = applied_output.unwrap_or_else(resolution::default_output);
    DisplayReport {
        output: output.into(),
        render: scaling.extent(output).into(),
        upscaler: crate::benchmark::provenance::upscaler_name(display, scaling.external),
    }
}

static DEPTH_OF_FIELD_DISABLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();

pub fn depth_of_field_active() -> bool {
    DEPTH_OF_FIELD_DISABLED.get().is_none()
}

fn finish_play() {
    pengvin_linux::crash::external::stage(pengvin_linux::crash::external::Stage::Exiting);
    pengvin_runtime::mods::shutdown();
    pengvin_gpu::external::clear_pre_upscale_hooks();
    pengvin_gpu::light::flush();
    crate::pengvin_menu::config::flush_hud_press();
    let generated = pengvin_gpu::vk::dlssg::generated_frames();
    if generated > 0 || !matches!(crate::settings::get().display.frame_generation, crate::settings::FrameGeneration::Off | crate::settings::FrameGeneration::Fsr) {
        tracing::info!(generated, "Frame generation: generated frames accepted for presentation");
        crate::run::channel::play_frame_generation(generated > 0);
    }
}

/// Whether this is a downtown or flight route run, which loads no mods.
fn scene_run() -> bool {
    let settings = pengvin_runtime::settings::settings();
    settings.script.as_ref().is_some_and(|script| matches!(script.route, pengvin_runtime::route::Route::Scene(_)))
}

fn route_run() -> bool {
    matches!(
        pengvin_runtime::settings::settings().script.as_ref().map(|s| &s.route),
        Some(pengvin_runtime::route::Route::RushHour | pengvin_runtime::route::Route::Downtown | pengvin_runtime::route::Route::Flight(_))
    )
}

struct Discovery<'a> {
    exe: &'a Path,
    bytes: Vec<u8>,
    hash: String,
    selection: Option<pengvin_gpu::vk::context::Selection>,
    fsr_files: bool,
    route: bool,
    mode: Mode,
}

struct LaunchPlan<'a> {
    exe: &'a Path,
    hash: String,
    build: Option<pengvin_game::SupportedBuild>,
    display: DisplayPlan,
    graphics: GraphicsPlan,
    memory: MemoryPlan,
    patches: PatchPlan,
    services: ServicePlan,
}

struct DisplayPlan {
    scaling: Scaling,
    interval_ms: Option<f64>,
    output: Option<(u32, u32)>,
    menu: Option<crate::pengvin_menu::BootAppliedState>,
    shared: bool,
    xess: bool,
}

const MAIN_HEAP_ROOM_FROM_MIB: u64 = 16 * 1024;

struct GraphicsPlan {
    selection: Option<pengvin_gpu::vk::context::Selection>,
    settings: &'static Graphics,
    sun: crate::shadows::Preset,
}

struct MemoryPlan {
    local_vram_mib: Option<u64>,
    integrated: bool,
    heavy_graphics: bool,
    series_s: bool,
    series_s_heavy_graphics: bool,
    workers: Option<usize>,
    decoded_store_gib: Option<u64>,
}

struct PatchPlan {
    recording: pengvin_game::recording_threads::Plan,
    unlisted: bool,
    shadows: pengvin_gpu::d3d12x::pro_shadows::Passes,
    small_light_occlusion: bool,
}

struct ServicePlan {
    mode: Mode,
    saves: PathBuf,
    route: bool,
    rr_dir: Option<PathBuf>,
    require_rr: bool,
}

struct Prepared {
    graphics: pengvin_gpu::frame::Active,
    title: pengvin_loader::NativeTitle,
    services: ServicePlan,
}

fn other_driver(error: &pengvin_gpu::vk::VkError) {
    if matches!(error, pengvin_gpu::vk::VkError::OtherDriver(_))
        && let Some(channel) = crate::CHANNEL.get()
    {
        channel.send(&crate::run::channel::Message::OtherDriver);
    }
}

fn startup_error<E>(step: StartupStep) -> impl FnOnce(&E) {
    move |_| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&crate::run::channel::Message::StartupError { step });
        }
    }
}

pub fn run(exe: &Path, mode: Mode) -> Result<()> {
    let discovery = discover(exe, mode)?;
    let (plan, bytes) = resolve(discovery).inspect_err(startup_error(StartupStep::TitleSettings))?;
    match prepare(plan, bytes)? {
        Some(session) => play(session),
        None => Ok(()),
    }
}

fn discover(exe: &Path, mode: Mode) -> Result<Discovery<'_>> {
    let settings = crate::settings::get();
    let execute = matches!(mode, Mode::Execute { .. });
    let route = execute && route_run();
    let bytes = std::fs::read(exe).with_context(|| format!("reading {}", exe.display())).inspect_err(startup_error(StartupStep::Executable))?;
    let hash = blake3::hash(&bytes).to_hex().to_string();
    // A pool view's hole is allocated in the title's cgroup while dumped, and the OOM cuts the core.
    if !settings.dev.dump_shared
        && let Err(why) = pengvin_linux::crash::leave_shared_memory_out_of_cores()
    {
        tracing::warn!("core dumps keep shared memory: {why}");
    }
    if execute {
        check_cpu_features().inspect_err(startup_error(StartupStep::Cpu))?;
        pengvin_linux::wait::supported().map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::ThreadWait))?;
        // Before the network is cut, so programs started for mods can be given it.
        if let Some(folder) = settings.title.mods.as_deref()
            && !route
        {
            pengvin_runtime::mods::start_programs(folder);
        }
        pengvin_win32::steam_overlay::keep_sockets_on_host();
        // Must run before any thread starts.
        let network = pengvin_linux::net::isolate_loopback_only().map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Network))?;
        if network == pengvin_linux::net::NetworkIsolation::SocketsRefused {
            tracing::info!("this host keeps programs from a network of their own; the title's network sockets are refused instead");
        }
        // Timer slack and nice are set before any thread spawns so every thread inherits them.
        pengvin_hle::runtime::use_console_timers();
        if let Err(error) = pengvin_linux::thread::open_nursery() {
            tracing::warn!(%error, "threads started by background work keep its low priority");
        }
        if let Err(error) = pengvin_linux::priority::ask(settings.title.docked_power) {
            tracing::warn!(%error, "CPU priority was not asked for");
        }
        if scene_run() {
            pengvin_core::cuts::offer_takes();
        }
        if let Some(dir) = settings.dev.frame_work.as_ref() {
            let scene = scene_run();
            anyhow::ensure!(route || scene, "frame work recording requires a benchmark route or a scene");
            #[cfg(feature = "frame-work")]
            if scene {
                use pengvin_core::takes::{Take, offer};
                use pengvin_gpu::d3d12x::{pictures, witness, work};
                work::open(dir.as_ref(), settings.dev.frame_work_images).map_err(anyhow::Error::msg)?;
                witness::open(dir.as_ref()).map_err(anyhow::Error::msg)?;
                pictures::open(dir.as_ref()).map_err(anyhow::Error::msg)?;
                offer(Take { name: "work", start: work::ask, busy: work::busy });
                offer(Take { name: "pictures", start: pictures::ask, busy: pictures::busy });
                offer(Take { name: "witness", start: witness::ask, busy: witness::busy });
            } else {
                pengvin_gpu::d3d12x::work::start(dir.as_ref(), settings.dev.frame_work_at.as_deref().unwrap_or("60"), settings.dev.frame_work_images)
                    .map_err(anyhow::Error::msg)?;
            }
            #[cfg(not(feature = "frame-work"))]
            anyhow::bail!("recording frame work to {} needs the frame-work feature", dir.as_ref().display());
        }
        pengvin_gpu::d3d12x::draw_probe::start(settings.dev.draw_probe.clone().map(Into::into));
    }
    crate::logging::start_writer();
    if execute {
        pengvin_win32::window::connect_display().map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Display))?;
    }
    let fsr_files = execute && settings.paths.fsr4().join(pengvin_hle::modules::fidelityfx::DLL).is_file();
    let selection = execute.then(pengvin_gpu::vk::VkContext::select).transpose().inspect_err(startup_error(StartupStep::Adapter))?;
    Ok(Discovery { exe, bytes, hash, selection, fsr_files, route, mode })
}

fn resolve(discovery: Discovery<'_>) -> Result<(LaunchPlan<'_>, Vec<u8>)> {
    let Discovery { exe, bytes, hash, selection, fsr_files, route, mode } = discovery;
    let settings = crate::settings::get();
    let execute = matches!(mode, Mode::Execute { .. });
    let build = pengvin_game::identify(&hash);
    let display = &settings.display;
    let saves = settings.paths.saves.to_path_buf();
    let shared = execute && settings.live_upscaling() && fsr_files;
    let xess = execute && display.upscaler == Upscaler::Xess;
    let with_menu = execute && crate::pengvin_menu::enabled();
    let scaling = display.scaling(with_menu);
    let menu = with_menu.then(|| {
        let available = Scaling { external: scaling.external.filter(|_| fsr_files || xess), ..scaling };
        crate::pengvin_menu::resolve_output(&saves, fsr_files, shared, available)
    });
    let output = match menu {
        Some(st) => st.sized.then_some((st.rx, st.ry)),
        None if execute => resolution::asked_output(),
        None => None,
    };
    let graphics = &settings.graphics;
    let adapter = selection.as_ref().and_then(|s| s.adapter());
    let memory = MemoryPlan {
        local_vram_mib: adapter.as_ref().map(|a| a.local_vram_mib),
        integrated: adapter.is_some_and(|a| a.integrated),
        heavy_graphics: graphics.needs_larger_pools(),
        series_s: settings.title.console == pengvin_gpu::console::Console::SeriesS,
        series_s_heavy_graphics: graphics.exceeds_series_s(),
        workers: settings.dev.streaming_budget.map(|w| w.get() as usize),
        decoded_store_gib: settings.dev.decoded_store_gib.map(|g| u64::from(g.get())),
    };
    let patches = PatchPlan {
        recording: resolve_recording_plan(settings, crate::settings::decided(), execute),
        unlisted: build.is_some() && menu.is_none() && output.is_some_and(resolution::unlisted),
        shadows: settings.rt_shadow_passes(),
        small_light_occlusion: settings.dev.small_light_occlusion,
    };
    let rr_dir = (execute && settings.prepares_ray_regeneration()).then(|| settings.paths.ray_regeneration());
    let require_rr = execute && display.ray_regeneration && settings.dev.script.benchmark_flight.is_some();
    if require_rr && rr_dir.is_none() {
        anyhow::bail!("AMD Ray Regeneration unavailable for this benchmark");
    }
    let plan = LaunchPlan {
        exe, hash, build,
        display: DisplayPlan { output, menu, scaling, shared, xess, interval_ms: frame_rate::asked_interval_ms() },
        graphics: GraphicsPlan {
            selection,
            settings: graphics,
            sun: crate::shadows::Preset::from_graphics(graphics)
                .with_fast_lighting(settings.title.fast_lighting),
        },
        memory, patches,
        services: ServicePlan { mode, saves, route, rr_dir, require_rr },
    };
    Ok((plan, bytes))
}

fn resolve_recording_plan(
    settings: &crate::settings::Settings,
    decided: &crate::settings::Decided,
    execute: bool,
) -> pengvin_game::recording_threads::Plan {
    if decided.recording_stock_fallback {
        if execute {
            tracing::warn!("recording threads: unsupported title build, keeping stock 5 threads");
        }
        return pengvin_game::recording_threads::Plan::Stock;
    }
    if execute && decided.recording_wide {
        return pengvin_game::recording_threads::Plan::Wide;
    }
    let threads = decided
        .recording_threads_cap
        .map_or(settings.experiments.recording_threads.0 as usize, usize::from);
    pengvin_game::recording_threads::Plan::resolve(
        threads,
        settings.experiments.recording_async_compute,
        execute && decided.lighting_first.is_on(),
    )
}

fn prepare(plan: LaunchPlan<'_>, bytes: Vec<u8>) -> Result<Option<Prepared>> {
    let exe = plan.exe;
    let settings = crate::settings::get();
    let display = &settings.display;
    let execute = matches!(plan.services.mode, Mode::Execute { .. });
    let hash = &plan.hash;
    let label = plan.build.map_or("unknown", |build| build.label());
    println!("build          {label} ({hash})");
    let saves = &plan.services.saves;
    let data_subdir = |sub: String| -> Result<std::path::PathBuf> {
        let dir = saves.join(sub);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display())).inspect_err(startup_error(StartupStep::Storage))?;
        Ok(dir)
    };
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let title = pengvin_hle::runtime::Title::from_dir(title_dir);
    let storage = data_subdir(format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    pengvin_hle::modules::files::mount_at('G', title_dir);
    let temp = data_subdir(format!("{:08X}/temp", title.id))?;
    pengvin_hle::modules::files::mount_at('T', &temp);
    if execute {
        pengvin_loader::log_crashes_to(temp.with_file_name("crashes.log"))
            .map_err(anyhow::Error::msg)?;
        pengvin_win32::psm::hold_instance(&temp.with_file_name("instance.lock"))
            .map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Instance))?;
        pengvin_win32::psm::after_suspend(finish_play);
        pengvin_win32::psm::end_on_signals().map_err(anyhow::Error::msg)?;
        let run = &settings.run;
        let smart = run.precompile == crate::settings::Precompile::Smart && !plan.services.route;
        pengvin_gpu::d3d12x::warm_objects(run.warm_objects, title_dir, smart);
    }
    if execute && let Some(set) = &settings.dev.title_set {
        let shadow = settings.paths.cache.join(format!("{:08X}/title-set", title.id));
        pengvin_hle::modules::title_set::setup(set, &storage, &shadow);
    }
    pengvin_hle::runtime::set_title(pengvin_hle::runtime::Title { storage, ..title });
    if execute && let Some(path) = &settings.dev.audio_capture {
        pengvin_hle::modules::audio::capture::start(path.to_path_buf());
    }
    println!("console        {}", pengvin_hle::console::current().name());

    let DisplayPlan { xess, shared, .. } = plan.display;
    pengvin_hle::modules::fidelityfx::models::choose(display.fsr4_model);
    pengvin_hle::modules::fidelityfx::set_sharpness(display.fsr_sharpness);
    if plan.services.rr_dir.is_some() {
        pengvin_gpu::external::want_fp8();
    }
    if shared {
        pengvin_hle::modules::fidelityfx::enable_switching(
            display.upscaler, display.upscaler_quality,
            settings.dlss_files(pengvin_gpu::settings::settings().ngx.is_some()),
            settings.verified_xess().then(|| settings.paths.xess()),
        ).map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Upscaler))?;
    }
    if settings.raw_reflections() {
        pengvin_gpu::external::raw::offer();
        if settings.regenerates_raw_reflections() {
            pengvin_gpu::external::raw::allow_regeneration();
        }
    }
    if settings.sharpens_sun_shadows() && let Some(game) = exe.parent() {
        pengvin_gpu::d3d12x::sun_rays::configure(game, settings.reconstructs_rays());
    }
    if settings.smooths_reflection_shadows() {
        pengvin_shader::hit_sun::smoothen();
    }
    let fsr4 = if xess && !shared {
        pengvin_hle::modules::fidelityfx::xess::ask(&settings.paths.xess(), &settings.paths.fsr4(), display.upscaler_quality)
            .map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Upscaler))?;
        Some(display.upscaler_quality)
    } else if execute {
        attach_fsr(plan.display.scaling.external, plan.display.menu.is_some())
    } else {
        None
    };
    if let Some(selection) = plan.graphics.selection {
        if let Some(adapter) = selection.adapter() {
            crate::shared_memory::start(&adapter);
        }
        selection.activate();
        pengvin_gpu::vk::VkContext::global().inspect_err(other_driver).inspect_err(startup_error(StartupStep::Adapter))?;
        if pengvin_hle::modules::bvh_builder::enable_if_supported() {
            println!("ray tracing    host acceleration structures (XboxBvhBuilder.dll replaced)");
        } else {
            println!("ray tracing    the console's BVH, built by the title's XboxBvhBuilder.dll");
        }
        crate::shared_memory::settle_limit();
    }
    let title = bind(exe, bytes, plan.services.mode).inspect_err(startup_error(StartupStep::TitleLoad))?;
    if !execute {
        return Ok(None);
    }
    let base = title.main.image_base as usize;
    let size = title.main.info.size_of_image as usize;
    let mapped = Mapped { base, size };
    let verified = plan.build.map(|build| build.verify(&mapped)).transpose()
        .map_err(|refused| anyhow::anyhow!("the hook table does not fit the mapped image: {refused}"))?;
    let hooks = verified.map(pengvin_game::hooks::VerifiedHooks::get);
    let gate_hooks = if let Some(hooks) = hooks {
        if let Some(beat) = hooks.frame_heartbeat {
            let heartbeat = unsafe { std::mem::transmute::<usize, extern "win64" fn()>(base + beat.rva) };
            pengvin_gpu::d3d12x::on_urgent_compile(heartbeat);
            pengvin_game::watchdog::beat_through_waits(heartbeat);
        }
        Some((
            hooks,
            hooks
                .gate_store
                .ok_or_else(|| anyhow::anyhow!("the hook table of this build holds no gate store"))?,
            hooks
                .bvh
                .ok_or_else(|| anyhow::anyhow!("the hook table of this build holds no structure arena"))?,
        ))
    } else {
        None
    };
    unsafe { plan.patches.recording.install(verified, base, size) }.map_err(anyhow::Error::msg)?;
    let dev = &settings.dev;
    let decided = crate::settings::decided();
    pengvin_hle::modules::dstorage::on_file_fault(|file, fault| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&crate::run::channel::Message::FileFault { file: file.to_owned(), fault });
        }
    });
    pengvin_hle::modules::dstorage::on_file_note(|note| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&crate::run::channel::Message::Note { note });
        }
    });
    pengvin_win32::fs::on_failed_read(pengvin_hle::modules::dstorage::read_failed);
    pengvin_hle::modules::on_map_limit(|most| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&crate::run::channel::Message::MapLimit { most });
        }
    });
    if let Some(workers) = plan.memory.workers {
        pengvin_hle::modules::dstorage::set_budget(workers);
        println!("streaming      at most {workers} workers unpack while the title simulates (dev.streaming_budget)");
    }
    if dev.fast_bcpack {
        pengvin_hle::modules::dstorage::use_fast_bcpack(true);
        println!("streaming      BCPack unpacked with fast-bcpack (dev.fast_bcpack)");
    }
    if decided.shadow_batch.is_on() {
        pengvin_gpu::d3d12x::enable_shadow_batch();
    }
    if let Some(gib) = plan.memory.decoded_store_gib {
        let dir = settings.paths.cache.join("decoded");
        pengvin_hle::modules::dstorage::open_decoded_store(dir.clone(), u64::from(gib) << 30);
        println!("streaming      unpacked textures kept in {} up to {gib} GiB (dev.decoded_store_gib)", dir.display());
    }
    if verified.is_some() {
        pengvin_loader::explain_breakpoints(|module, offset, gpr| {
            let refused = pengvin_game::resource_pointers::refused(module, offset, gpr)?;
            pengvin_hle::modules::dstorage::explain_refused(refused.map, refused.pointer)
        });
    }
    if let Some(checked) = verified {
        unsafe { crate::stream_pager::startup::install(checked, &mapped, base, dev.pager_drift, plan.memory.integrated) }?;
    } else if dev.pager_drift != crate::settings::PagerDrift::Off {
        return Err(pengvin_game::hooks::HookError::UnknownBuild { blake3: plan.hash }.into());
    }
    if let Some(hooks) = hooks {
        // SAFETY: the original executable is the retail build these offsets were checked
        // on; the image is bound and no title thread runs yet.
        match unsafe {
            pengvin_game::prompts::hook::install(
                &pengvin_game::rico_image(base, &title.main.info),
                hooks.key_prompts,
            )
        } {
            Ok(()) => println!("prompts        RICO key caps: hook placed"),
            Err(refused) => println!("prompts        controller pictures: {refused}"),
        }
    } else {
        println!("prompts        controller pictures: RICO's key caps need the retail build");
    }
    pengvin_hle::require_unified_memory().map_err(anyhow::Error::msg).inspect_err(startup_error(StartupStep::Adapter))?;
    match hooks.and_then(|h| h.mips.as_ref()) {
        // SAFETY: the supported image is mapped, `for_build` found the table's bytes in it
        // (after `finish`'s and the prompts hook's writes, which touch none of them), and no
        // title thread has run yet.
        Some(m) => match unsafe { crate::mips::install(base, m, pengvin_gpu::streamed::start, || {
            use crate::pengvin_menu::config;
            (!config::picked_lod_scale()).then(config::lod_scale)
        }, pengvin_gpu::d3d12x::tree_mip_bias, pengvin_gpu::pacing::render_room) } {
            Ok(sites) => println!("streamed       the mips group placed: {sites} sites"),
            Err(crate::mips::NotPlaced::Refused(why)) => {
                println!("streamed       the mips group is not placed: {why}")
            }
            Err(crate::mips::NotPlaced::LeftIn(why)) => {
                anyhow::bail!("the mips group is left in part in the title's code: {why}")
            }
        },
        None => println!("streamed       the mips group is not placed: the hook table of this build holds none (the retail build has it)"),
    }
    let interval = plan.display.interval_ms;
    let rate = interval.map(frame_rate::title_rate);
    let done = unsafe { frame_rate::apply(base, size, rate, &frame_rate::SITES) };
    if let (Some(ms), Some(rate)) = (interval, rate) {
        let patched = done
            .iter()
            .filter(|d| **d == frame_rate::Patched::Done)
            .count();
        println!(
            "frame rate: our clock {ms} ms; the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
            done.len(),
            frame_rate::title_interval_us(rate, false)
        );
    }
    if hooks.is_some() {
        // SAFETY: the supported image is mapped and its entry point has not run.
        unsafe { pengvin_game::pad_effects::install_asked(base, size) };
        unsafe { pengvin_game::haptics::install_asked(base, size) };
        // SAFETY: as above.
        if let Err(left) = unsafe { pengvin_game::first_person::apply_asked(base, size) } {
            anyhow::bail!("first person: a failed write left the title's code patched or writable: {left}");
        }
        if settings.display.hdr {
            // SAFETY: as above.
            if let Err(left) = unsafe { pengvin_game::hdr_calibration::install(base, size) } {
                anyhow::bail!("HDR calibration: a failed write left the title's code patched or writable: {left}");
            }
        }
        // SAFETY: as above.
        unsafe { pengvin_game::phone_exposure::install(base, size) };
        if let Err(left) = unsafe { pengvin_game::first_person::apply_view_key(base, size) } {
            anyhow::bail!("camera key: a failed write left the title's code patched or writable: {left}");
        }
    }
    let output = plan.display.output;
    let minimum = plan.memory.heavy_graphics.then(pengvin_game::pool_sizes::high_graphics_minimum);
    unsafe { pengvin_game::transient_pages::install(base, size) }?;
    let applied = match (plan.display.menu, output) {
        (Some(st), Some((w, h))) if st.use_vi_ultrawide => pengvin_game::ultrawide::apply_boot_patches(
            base, w, h, st.aspect_override, f64::from(st.hud_scale), st.native_pool, minimum,
        ),
        (None, Some((w, h))) if plan.patches.unlisted => {
            let native = fsr4.is_none_or(|preset| preset == Fsr4Preset::NativeAA);
            pengvin_game::ultrawide::apply_boot_patches(base, w, h, None, 1.0, native, minimum)
        }
        _ => None,
    }.unwrap_or_else(|| unsafe { resolution::apply_asked(base, size, output, plan.memory.series_s) });
    let ultrawide = applied.ultrawide();
    let applied_output = applied.size;
    unsafe { pengvin_game::resolution::apply_even_render_size(base, size, applied_output) };
    let prepare_fsr = shared || (!xess && pengvin_hle::modules::fidelityfx::serving());
    let selected = unsafe { resolution::apply_upscaler(base, size, fsr4, display.upscaler, prepare_fsr) };
    let fsr4_applied = selected && fsr4.is_some();
    if xess && !fsr4_applied {
        anyhow::bail!("XeSS: could not enable the title upscaler interface");
    }
    let own_scale = plan.display.scaling.own.filter(|&scale| unsafe {
        resolution::apply_scale(base, size, scale, plan.display.menu.is_some())
    });
    let scaling = Scaling { external: fsr4.filter(|_| fsr4_applied), own: own_scale };
    let report = display_report(applied_output, scaling, &settings.display);
    let output = (report.output[0], report.output[1]);
    let renderer = crate::frame_input::session(
        pengvin_gpu::frame::DisplayState { output: Some(output), listed_wide: applied.listed_wide, interval_ms: interval },
        scaling, display.upscaler, output,
    ).begin().context("a renderer is already active").inspect_err(startup_error(StartupStep::Renderer))?;
    let boot_render = scaling.reserve(output, plan.display.menu.is_some());
    let render = if shared && fsr4_applied {
        Some(output)
    } else {
        boot_render
    };
    let MemoryPlan { local_vram_mib, integrated, heavy_graphics, series_s, series_s_heavy_graphics, .. } = plan.memory;
    let slot2_hooks = hooks.and_then(|h| h.slot2.as_ref());
    let pools = (!ultrawide).then(|| pengvin_game::pool_sizes::BootSizing {
        output, render, boot_render, heavy_graphics, series_s_heavy_graphics, series_s,
    }.plan());
    let needs_64bit_pool2 = pools.as_ref().is_some_and(|p| p.requires_demand());
    let (use_slot2, slot2_reason) = if needs_64bit_pool2 && decided.slot2_demand.on.is_none() && slot2_hooks.is_some() {
        (true, "auto: pool 2 needs >4 GiB (64-bit demand heap)")
    } else {
        crate::settings::slot2_demand(
            &decided.slot2_demand,
            local_vram_mib,
            integrated,
            slot2_hooks.is_some(),
        )
    };
    let slot2_active = use_slot2 && slot2_hooks.is_some();
    let capacity = pools.map(|p| unsafe { p.apply(base, size, slot2_active) }).transpose()?;
    if slot2_active {
        unsafe { pengvin_game::pool_sizes::add_slot2_room(base, size) };
    }
    if !integrated && crate::run::plan::available_ram_mib() >= MAIN_HEAP_ROOM_FROM_MIB {
        unsafe { pengvin_game::main_heap::grow(base, size) }?;
    }
    if let Some(menu) = plan.display.menu {
        crate::pengvin_menu::install(base, menu, applied, scaling, capacity);
    } else {
        crate::pengvin_menu::install_graphics(base);
    }
    // PengVIn's own pause menu adds its Exit Game row; the title's is shown only without it.
    let native_exit = plan.display.menu.is_none();
    // SAFETY: the image is mapped and relocated, and nothing of it has run yet.
    match unsafe { pengvin_game::native_pause::install(base, size, native_exit, exit_game) } {
        pengvin_game::native_pause::Outcome::Placed if native_exit => println!("pause menu     Exit Game ends the title"),
        pengvin_game::native_pause::Outcome::Placed => {}
        refused => tracing::warn!(?refused, "pause menu: the title's Exit Game is left as it is"),
    }
    let graphics = plan.graphics.settings;
    unsafe {
        pengvin_game::archives::install(base, size, pengvin_hle::modules::dstorage::ARCHIVES);
        pengvin_game::job_workers::install(base, size);
        pengvin_game::async_job_pool::install(base, size);
        pengvin_game::event_pool::install(base, size);
        pengvin_game::vehicle_lod_distances::install(base, size);
        pengvin_game::x3d_fixes::install(base, size);
        pengvin_game::task_delete_sync::install(base, size);
        pengvin_game::world_clear_sync::install(base, size);
        pengvin_game::script_shutdown_gc::install(base, size);
        pengvin_game::page_transitions::install(base, size);
        pengvin_game::watchdog::apply_asked(base, size);
        pengvin_game::photo_flash::apply(base, size);
        pengvin_game::fast_turn::apply(base, size);
        pengvin_game::weather::apply(base, size);
        pengvin_game::cull_area::apply(base, size);
        pengvin_game::ray_instances::install(base, size, pengvin_gpu::host_rt::told_instances);
        let full = crate::settings::get().full_reflections();
        pengvin_game::raw_reflections::install(base, size, full, pengvin_gpu::external::raw::begin);
        pengvin_game::scene_pool::apply(base, size)?;
        pengvin_game::entity_components::install(base, size);
        pengvin_game::entity_lookup::install(base, size);
        pengvin_game::leg_ik_bound::install(base, size);
        pengvin_game::secmo_colliders::install(base, size);
        pengvin_game::ccd_pair_lookup::install(base, size);
        pengvin_game::skeleton_bone_lookup::install(base, size);
        pengvin_game::console_preset::apply(base, size, graphics.preset.key());
    }
    let sun = plan.graphics.sun;
    let preset = Graphics::preset_values(graphics.preset);
    let mut launch = graphics.over_the_console_preset();
    launch.sharpen_enabled = graphics.sharpen_enabled.or(preset.sharpen_enabled);
    if display.title_gi_off() {
        let own = graphics
            .global_illumination_quality
            .or(preset.global_illumination_quality)
            .unwrap_or(Quality::Medium);
        crate::pengvin_menu::engine::launch_without_gi(own as u32);
        launch.global_illumination_quality = Some(Quality::Low);
    }
    if !display.traces_shadows() {
        launch.rt_directional_shadows = Some(Quality::Low);
        launch.rt_local_shadows = Some(Quality::Low);
        launch.rt_lod_light_shadows = Some(false);
    }
    let mut fields = launch.fields();
    // Let the first render targets use the requested AA. A later change in SettingsManager::set
    // rebuilds them while the first set can still be resident. Keep the menu's live check as fallback.
    if display.anti_aliasing.is_some() {
        fields.push(pengvin_game::graphics_settings::taa(crate::pengvin_menu::config::title_taa_mode()));
    }
    if let Some(sites) = hooks.and_then(|h| h.shadows) {
        if sun.needs_hooks() {
            // SAFETY: all retail sites were verified before starting title threads.
            unsafe { crate::shadows::place(base, sites, sun) }
                .map_err(|why| anyhow::anyhow!("could not install directional shadows: {why}"))?;
        }
        sun.map_fields(&mut fields);
        if crate::settings::get().sharpens_reflection_shadows() {
            // SAFETY: as above.
            unsafe { crate::shadows::sharpen_reflected(base) }
                .map_err(|why| anyhow::anyhow!("could not install shadows in reflections: {why}"))?;
        }
        tracing::info!(?sun, "directional shadows at startup");
    } else if sun.needs_hooks() {
        tracing::warn!("enhanced directional shadows require the verified retail build");
    }
    let text = match graphics.fields().len() {
        0 => format!("graphics: {:?} preset", graphics.preset),
        n => format!("graphics: {:?} preset, custom ({n} settings set over it)", graphics.preset),
    };
    tracing::info!("{text}");
    println!("{text}");
    // SAFETY: the image stays mapped and nothing of it has run yet.
    unsafe { pengvin_game::graphics_settings::apply(base, size, fields) };
    if plan.patches.small_light_occlusion {
        unsafe { crate::shadows::small_light_occlusion(base, size)? };
    }
    let shadows = plan.patches.shadows;
    shadows.configure();
    if shadows.local {
        // SAFETY: as above.
        unsafe { pengvin_game::rt_local_shadows::apply(base, size, pengvin_gpu::rt_shadow_unpack::record_for_hook, shadows.hair()) };
    }
    // SAFETY: the image stays mapped for the process.
    unsafe {
        pengvin_game::script_heap::explain_faults(
            base,
            size,
            pengvin_gpu::um::tell_now,
            pengvin_gpu::title_memory_off_limits,
        );
        pengvin_game::model_lists::explain_faults(
            base,
            size,
            pengvin_gpu::um::tell_now,
            pengvin_hle::modules::title_memory,
            pengvin_gpu::title_memory_off_limits,
        );
        pengvin_game::vehicle_pool::watch(base, size, pengvin_gpu::title_memory_off_limits);
        pengvin_game::at_pool::watch(base, size);
        pengvin_game::main_heap::watch(base, size);
    }
    if pengvin_runtime::settings::settings()
        .benchmark_session
        .is_some()
    {
        pengvin_runtime::script_hook::install_benchmark_results_hooks(BenchmarkResultsHooks {
            show: show_benchmark_results,
            update_export: update_benchmark_results_export,
            before_exit: crate::run::channel::await_benchmark_exports,
        })
        .map_err(|_installed| anyhow::anyhow!("benchmark results hooks already installed"))?;
    }
    unsafe {
        pengvin_runtime::script_hook::install_asked(base, &title.main.info, pengvin_gpu::presents)
    };
    // Frame generation rides on the FSR 4 patch: a requested preset that did not apply never
    // generates frames, whatever the settings and the DLL say.
    let frame_generation =
        fsr4_applied && crate::benchmark::provenance::frame_generation(crate::settings::get());
    crate::diagnostics::display(report.output, report.render, &report.upscaler, frame_generation);
    crate::run::channel::benchmark_display(
        report.output,
        report.render,
        report.upscaler,
        frame_generation,
    );
    // SAFETY: the image stays mapped and nothing of it has run yet.
    unsafe { pengvin_game::constant_heap::install(base, size) };
    pengvin_game::constant_heap::watch();
    pengvin_gpu::set_table_drain(
        pengvin_game::table_copies::drain_now,
        pengvin_game::table_copies::issued,
    );
    pengvin_gpu::set_pool_table_scan(
        pengvin_game::table_copies::scan_pool_writes,
        pengvin_game::table_copies::scan_pool_writes_ahead,
    );
    pengvin_game::table_copies::set_scan_ahead(pengvin_gpu::scan_table_writes_ahead);
    pengvin_gpu::set_table_copy_hold(
        pengvin_game::table_copies::try_rewrite,
        pengvin_game::table_copies::with_rewrite_batch,
    );
    pengvin_gpu::start_slot_map();
    pengvin_game::table_copies::set_plain_by_sign(pengvin_gpu::plain_descriptors_by_sign);
    pengvin_game::table_copies::set_worker_pin(pengvin_gpu::topology::pin_background_worker);
    let tables_seen = unsafe {
        pengvin_game::table_copies::watch(
            base,
            size,
            pengvin_gpu::table_copies_compact,
            pengvin_gpu::begin_table_drain,
        )
    }
    .map_err(anyhow::Error::msg)?;
    let frees_seen = unsafe { pengvin_game::title_frees::watch(base, size, pengvin_gpu::title_freed) };
    unsafe { pengvin_game::fence_polls::install(base, size, pengvin_gpu::title_fence_polled) };
    pengvin_gpu::slot_sources_seen(frees_seen, tables_seen);
    let retail = hooks.is_some_and(|hooks| hooks.blake3 == pengvin_game::RETAIL_BLAKE3);
    if tables_seen && retail {
        unsafe { native_tables::install(base) };
    }
    if retail {
        unsafe { map_types::install(base) }?;
        unsafe { mixer::install(base) };
        unsafe { mixer::chains::install(base) }?;
        if pengvin_gpu::um::arena::offered() {
            pengvin_game::scene_tables::install(base);
            pengvin_gpu::um::arena::set_live(pengvin_game::scene_tables::live);
            unsafe { skins::install(base) }?;
        }
    }
    match gate_hooks {
        Some((hooks, gates, arena)) => {
            let code = |f: pengvin_game::hooks::Function| pengvin_game::gate_store::Code {
                rva: f.rva,
                bytes: f.entry,
                rip_relative: f.rip_relative,
            };
            // SAFETY: the supported image is mapped and no title code has run; `for_build`
            // found the table's bytes in it before any patcher touched the image.
            let placed = unsafe {
                pengvin_game::gate_store::install(
                    base,
                    size,
                    code(gates.store),
                    code(gates.init),
                    gates.pointer,
                    gates.counter,
                    pengvin_gpu::title_stored,
                )
            };
            if !placed {
                anyhow::bail!("the title's stores to its memory-gate word could not be hooked");
            }
            // SAFETY: as above: `for_build` found the table's bytes in the mapped image, and no
            // title thread runs yet.
            unsafe { crate::arena::place(base, &arena) }
                .map_err(|refused| anyhow::anyhow!("the title's structure arena could not be hooked: {refused}"))?;
            unsafe { native_jobs::install(base, hooks, crate::settings::get().title.fast_simulation) }?;
            if let Some(plan) = &crate::settings::get().dev.cuts {
                pengvin_core::cuts::announce();
                if let Err(error) = pengvin_core::cuts::arrange(plan) {
                    tracing::warn!(error, "cuts");
                }
            }
        }
        None => tracing::warn!(
            %hash,
            "this build is not the retail one: the title's own stores to its memory-gate word are not hooked and nothing else watches them, so a wait on memory that only the title's CPU releases can stand forever"
        ),
    }
    unsafe {
        pengvin_game::spin_fixes::install(base, size);
        pengvin_game::tupdate::install(base, size);
        if hooks.is_some() {
            pengvin_game::water_order::install(base);
        }
    }
    if retail {
        ahead::install(base);
        // SAFETY: the hash names the retail image mapped at `base`, and no title thread runs yet.
        unsafe {
            pengvin_game::rain::install(base, size);
            pengvin_game::rainrange::install(base, size);
        }
    }
    // SAFETY: `for_build` found the table's bytes in the mapped image, and no title thread runs yet.
    match hooks.and_then(|h| h.frame_trace).map(|trace| unsafe { crate::frame_trace::place(base, &trace) }) {
        Some(Ok(())) => println!("frames         the title's frame beginnings are paced at its pace wait"),
        Some(Err(refused)) => println!("frames         the title's pace wait is not hooked, its presents are paced: {refused}"),
        None => println!("frames         its presents are paced: pacing the title's frame beginnings needs the retail build"),
    }
    // SAFETY: the retail hook table was checked above, before starting title threads.
    match hooks.and_then(|h| h.tree_lod).map(|site| unsafe { crate::tree_lod::place(base, site) }) {
        Some(Ok(())) => println!("tree LOD       tree transition distance control available"),
        Some(Err(refused)) => println!("tree LOD       control unavailable: {refused}"),
        None => println!("tree LOD       control needs the retail build"),
    }
    let display = &settings.display;
    crate::vignette::set(display.vignette);
    pengvin_gpu::vk::compose::grade::set(display.colour_filter);
    pengvin_gpu::external::rr::edit_glass(|glass| {
        (glass.on, glass.strength, glass.meters) = (display.window_glass, display.window_glass_strength.get(), display.window_glass_distance.get());
    });
    pengvin_gpu::external::rr::edit_paint(|paint| (paint.on, paint.strength) = (display.car_paint, display.car_paint_strength.get()));
    pengvin_gpu::external::water::set(display.water_filter);
    display.fog_smoothing.apply();
    display.menu_frame_rate.apply();
    if display.colour_filter {
        println!("colour filter  on");
    }
    match hooks.and_then(|h| h.vignette).map(|hook| unsafe { crate::vignette::place(base, hook) }) {
        Some(Ok(())) if !display.vignette => println!("vignette       off"),
        Some(Ok(())) => {}
        Some(Err(refused)) => println!("vignette       stays on: {refused}"),
        None => println!("vignette       stays on: turning it off needs the retail build"),
    }
    // SAFETY: the retail hook table, both spotmeter guards included, was checked above.
    match hooks.and_then(|h| h.aim_vignette).map(|guards| unsafe { crate::vignette::spotmeter::place(base, guards) }) {
        Some(Ok(())) if !crate::vignette::spotmeter::drawn() => println!("aim vignette   off (aiming and high speed)"),
        Some(Ok(())) => {}
        Some(Err(refused)) => println!("aim vignette   stays on: {refused}"),
        None => println!("aim vignette   stays on: turning it off needs the retail build"),
    }
    // SAFETY: the retail hook table was checked above, before starting title threads.
    match hooks.and_then(|h| h.heat_haze).map(|hook| unsafe { crate::heat_haze::place(base, hook) }) {
        Some(Ok(())) => {
            crate::heat_haze::set(display.heat_haze);
            if !display.heat_haze {
                println!("heat haze      off");
            }
        }
        Some(Err(refused)) => println!("heat haze      toggle unavailable: {refused}"),
        None => println!("heat haze      toggle needs the retail build"),
    }
    // SAFETY: the retail hook table was checked above, before starting title threads.
    if let Some(hook) = hooks.and_then(|h| h.world_markers)
        && let Err(refused) = unsafe { crate::world_markers::place(base, hook) }
    {
        println!("world markers  interpolation unavailable: {refused}");
    }
    if !display.depth_of_field {
        const NO_STORE: [u8; 6] = [0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00];
        let left_out = hooks.and_then(|h| h.depth_of_field).map(|hook| unsafe {
            pengvin_loader::detour::patch(base + hook.mode_store, hook.mode_store_code, &NO_STORE)
        });
        match left_out {
            Some(Ok(())) => {
                let _ = DEPTH_OF_FIELD_DISABLED.set(());
                println!("depth of field off");
            }
            Some(Err(refused)) => println!("depth of field stays on: {refused}"),
            None => println!("depth of field stays on: turning it off needs the retail build"),
        }
    }
    // SAFETY: the retail hook table was checked above, before starting title threads.
    match hooks.and_then(|h| h.glass_scene).map(|hook| unsafe { crate::glass_scene::place(base, hook) }) {
        Some(Ok(())) => println!("glass          under water it keeps the scene copy the title makes for it"),
        Some(Err(refused)) => println!("glass          under water it gets the title's black: {refused}"),
        None => println!("glass          under water it gets the title's black: keeping the scene copy needs the retail build"),
    }
    if use_slot2 {
        match slot2_hooks {
            Some(s) => {
                // SAFETY: `for_build` found the table's bytes in the mapped image, which no write
                // above touches, and no title thread runs yet.
                unsafe { crate::slot2::place(base, s) }
                    .map_err(|refused| anyhow::anyhow!("slot 2 on demand could not be hooked: {refused}"))?;
                println!(
                    "slot2          on demand: the heap's 5 allocator functions and 2 calls placed ({slot2_reason}, local_vram_mib={local_vram_mib:?})"
                );
            }
            None => println!("slot2          experiments.slot2_demand needs the retail build: left as it is"),
        }
    } else {
        println!("slot2          full heap ({slot2_reason}, local_vram_mib={local_vram_mib:?})");
    }
    if dev.marks || crate::benchmark::round::title::asked() {
        match hooks.and_then(|h| h.render_phases) {
            Some(phases) => {
                let mapped = Mapped { base, size };
                if let Err(why) = phases.verify(&mapped) {
                    tracing::warn!(%why, "render phases: prologue mismatch; marks will report phase=\"none\"");
                } else {
                    // SAFETY: the retail image is mapped, `phases.verify` matched `phases.invoke`
                    // bytes above, phase records passed to `frame_render_phase_invoke` are
                    // readable through `phases.id + 4`, and no title thread runs yet.
                    match unsafe {
                        pengvin_game::render_phases::install(
                            base,
                            phases.invoke.rva,
                            phases.invoke.entry,
                            phases.invoke.rip_relative,
                            phases.id,
                            phases.names,
                        )
                    } {
                        Ok(()) => println!("render phases  hooked ({} labels)", phases.names.len()),
                        Err(why @ pengvin_game::render_phases::InstallError::WrittenButUnprotected(_)) => {
                            tracing::warn!(%why, "render phases: detour is active and the title's code page stays writable for this run; phase tracking stays enabled");
                        }
                        Err(why) => tracing::warn!(%why, "render phases: detour refused; marks will report phase=\"none\""),
                    }
                }
            }
            None => tracing::warn!(%hash, "render phases: no hook table for this build; marks will report phase=\"none\""),
        }
    }
    let mut line = format!("\"{}\"", exe.file_name().unwrap_or_default().to_string_lossy());
    for arg in pengvin_hle::runtime::title_args() {
        line.push(' ');
        line.push_str(arg);
    }
    pengvin_win32::crt::set_command_line(&line);
    let route_run = plan.services.route;
    let mods = settings.title.mods.as_deref();
    pengvin_runtime::phone::ask_with(|heading, description, default, max| {
        let asked = pengvin_hle::settings::TextEntry {
            heading: heading.to_owned(),
            description: description.to_owned(),
            default: default.to_owned(),
            max,
        };
        (pengvin_hle::settings::settings().text_entry)(&asked)
    });
    if let Some(mods_root) = mods {
        let prefs = crate::settings::written()
            .map(|w| crate::settings::legacy_mod_prefs(&w.file, w.profile.as_deref()))
            .unwrap_or_default();
        crate::mods_folder::migrate_legacy_setup(
            mods_root,
            &pengvin_core::paths::mods(),
            &settings.paths.saves,
            settings.game.is_some(),
            &prefs,
        );
        if route_run {
            if crate::mods_folder::has_enabled_mods(mods) {
                tracing::info!(folder = %mods_root.display(), "mods: skipped on downtown/flight route run");
            }
        } else {
            // SAFETY: all built-in patches are in place and no title thread has started.
            if let Err(why) = unsafe {
                pengvin_runtime::mods::load(
                    mods_root,
                    exe,
                    base,
                    &title.main.info,
                    pengvin_runtime::mods::HostServices {
                        play_clip: pengvin_hle::modules::audio::sink::play_mod_clip,
                        open_stream: pengvin_hle::modules::audio::sink::open_mod_stream,
                        register_pcm_tap: pengvin_hle::modules::apu::register_mod_pcm_tap,
                        unregister_pcm_tap: pengvin_hle::modules::apu::unregister_mod_pcm_tap,
                        clear_pcm_taps: pengvin_hle::modules::apu::clear_mod_pcm_taps,
                        register_vfs_override: pengvin_hle::modules::dstorage::register_mod_override,
                        unregister_vfs_override: pengvin_hle::modules::dstorage::unregister_mod_override,
                        clear_vfs_overrides: pengvin_hle::modules::dstorage::clear_mod_overrides,
                        register_pre_upscale: pengvin_gpu::external::register_pre_upscale_hook,
                        unregister_pre_upscale: pengvin_gpu::external::unregister_pre_upscale_hook,
                        clear_pre_upscale: pengvin_gpu::external::clear_pre_upscale_hooks,
                        notify_vram_write: crate::stream_pager::vram::written,
                        exit_game: Some(crate::pengvin_menu::menu::exit_game),
                        graphics: true,
                    },
                )
            } {
                tracing::error!(
                    folder = %mods_root.display(),
                    %why,
                    "mods: failed to load; continuing without mods"
                );
            }
        }
    }
    Ok(Some(Prepared { title, graphics: renderer, services: plan.services }))
}

fn bind(exe: &Path, bytes: Vec<u8>, mode: Mode) -> Result<pengvin_loader::NativeTitle> {
    use pengvin_hle::{HleResolver, HostPolicy};
    let (execute, imports) = match mode {
        Mode::Bind { imports } => (false, imports),
        Mode::Execute { .. } => (true, false),
    };
    let resolver = HleResolver::new(HostPolicy::none());
    fn wanted(dll: &str) -> bool {
        HostPolicy::default().allows(dll) || !pengvin_hle::registry().iter().any(|m| m.serves(dll))
    }
    // SAFETY: nothing else maps at the images' ranges; they stay mapped for the process.
    let title = unsafe { pengvin_loader::map_native_title(exe, &bytes, &wanted)? };
    drop(bytes);
    crate::run::channel::benchmark_title_loaded(&title.main.info)?;
    let base = title.main.image_base as usize;
    pengvin_hle::runtime::set_main_image(base);
    pengvin_hle::runtime::set_image_path(base, exe);
    println!(
        "mapped at      {base:#x} (preferred {:#x})",
        title.main.info.image_base
    );
    rico::keyboard_events::start(base);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    for dll in &title.dlls {
        println!("title dll      {} at {:#x}", dll.name, dll.image_base as usize);
        pengvin_hle::runtime::set_image_path(dll.image_base as usize, &title_dir.join(&dll.name));
    }
    let with_dlls = pengvin_loader::NativeTitleDlls {
        inner: &resolver,
        dlls: &title.dlls,
    };
    let with_dlls = pengvin_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let reports = title.bind(&with_dlls)?;
    let mut missing: Vec<&str> = Vec::new();
    for (name, bound) in &reports {
        println!(
            "bound          {name}: {} hle/title, {} win32, {} missing",
            bound.hle,
            bound.win32,
            bound.missing.len()
        );
        for m in &bound.missing {
            println!("  missing      {m}");
            missing.push(m);
        }
        if imports {
            for (import, by) in &bound.bound {
                println!("  import       {name}\t{import}\t{by}");
            }
        }
    }
    let imported: Vec<&str> = title.main.info.imports.iter().map(|m| m.dll.as_str()).collect();
    let mapped: Vec<&str> = title.dlls.iter().map(|d| d.name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &missing);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and PengVIn does not provide {}: the package is incomplete; copy \
             every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        if execute {
            anyhow::bail!("the title's own DLLs are missing: {message}");
        }
    }
    // SAFETY: bound above; no title code has run.
    unsafe { title.finish()? };
    // SAFETY: the title, mapped, its TLS set up by `finish`.
    unsafe { pengvin_loader::remember_title_tls(base, &title.main.info) };
    // Keep IMAGE_PATHS in step when the loader forgets a module path (unload),
    // so a reused base never resolves to the previous module's path.
    pengvin_win32::loader::set_forget_hook(pengvin_hle::runtime::forget_image);
    let late_dir = title_dir.to_path_buf();
    pengvin_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        if !wanted(file) {
            return Ok(None);
        }
        let resolver = HleResolver::new(HostPolicy::none());
        let chain = pengvin_hle::modules::bink::SkipMovies { inner: &resolver };
        // SAFETY: the title calls `LoadLibrary` on a thread with a TEB, after `finish`.
        let loaded = unsafe { pengvin_loader::load_late(file, &late_dir, &wanted, &chain, false) }
            .map_err(|e| format!("{e:#}"))?;
        Ok(loaded.map(|(base, new)| {
            for dll in new {
                println!("title dll      {} at {:#x} (loaded by the title)", dll.name, dll.base);
                println!(
                    "bound          {}: {} hle/title, {} win32, {} missing",
                    dll.name,
                    dll.bound.hle,
                    dll.bound.win32,
                    dll.bound.missing.len()
                );
                for m in &dll.bound.missing {
                    println!("  missing      {m}");
                }
                pengvin_hle::runtime::set_image_path(dll.base, &late_dir.join(&dll.name));
            }
            base
        }))
    }));
    let (tls_images, callbacks) = pengvin_loader::tls_summary();
    println!("tls            {tls_images} images with static TLS, {callbacks} TLS callbacks");
    Ok(title)
}

fn play(Prepared { title, graphics: _graphics, services }: Prepared) -> Result<()> {
    title.main.promote_code_pages();
    for dll in &title.dlls {
        dll.promote_code_pages();
    }
    let base = title.main.image_base as usize;
    if crate::run::console::enabled() {
        anyhow::ensure!(crate::pengvin_menu::engine::installed(), "The console needs the settings hook");
        crate::run::console::start(crate::pengvin_menu::console::registry())?;
    }
    let entry = base + title.main.info.entry_rva as usize;
    let stack = usize::try_from(title.main.info.stack_reserve).unwrap_or(usize::MAX).max(8 << 20);
    let dlls: Vec<(String, usize, u32)> = title
        .dlls
        .iter()
        .map(|d| (d.name.clone(), d.image_base as usize, d.info.entry_rva))
        .collect();
    let accounts = pengvin_gpu::start_memory_accounts()
        .inspect_err(|why| tracing::warn!(%why, "card memory: could not start the reporting thread"))
        .ok();
    let marks = pengvin_gpu::start_marks();
    if matches!(services.mode, Mode::Execute { play: true }) || pengvin_gpu::light::allocations_enabled() {
        crate::light::install(crate::settings::get().run.performance_history);
    }
    let ServicePlan { rr_dir, require_rr, .. } = services;
    let main = std::thread::Builder::new()
        .name("title main".into())
        .stack_size(stack)
        .spawn(move || -> Result<Result<u32, u32>> {
            let _registered = pengvin_linux::thread::register_current(
                pengvin_linux::thread::Class::Title { priority: 0 },
                "title main",
            )
            .map_err(anyhow::Error::msg)?;
            pengvin_linux::thread::prefer_latency();
            let (low, high) = stack_bounds();
            let teb = pengvin_loader::TebPeb::enter(low, high)?;
            let ran = pengvin_win32::thread::run_catching_exit(|| -> Result<u32> {
                for (name, dll_base, entry_rva) in &dlls {
                    pengvin_loader::run_module_tls_callbacks(*dll_base, pengvin_loader::DLL_PROCESS_ATTACH);
                    if *entry_rva == 0 {
                        pengvin_loader::module_attached(*dll_base);
                        continue;
                    }
                    // SAFETY: the DLL's entry point, its imports bound; `reserved` non-null as for a
                    // DLL loaded with the executable.
                    let dll_main: extern "win64" fn(usize, u32, usize) -> i32 =
                        unsafe { std::mem::transmute(dll_base + *entry_rva as usize) };
                    if dll_main(*dll_base, pengvin_loader::DLL_PROCESS_ATTACH, 1) == 0 {
                        anyhow::bail!("{name}'s DllMain refused DLL_PROCESS_ATTACH");
                    }
                    pengvin_loader::module_attached(*dll_base);
                    println!("attached       {name}");
                }
                if let Some(rr_dir) = rr_dir {
                    pengvin_gpu::external::rr::filter_scale(crate::settings::get().display.regeneration_quality.scale());
                    if let Err(why) = pengvin_hle::modules::fidelityfx::rr::attach(&rr_dir) {
                        if require_rr {
                            anyhow::bail!("AMD Ray Regeneration unavailable: {why}");
                        }
                        tracing::warn!(%why, "AMD Ray Regeneration unavailable");
                        pengvin_gpu::external::rr::unavailable();
                    } else {
                        pengvin_gpu::external::rr::switch(crate::settings::get().amd_ray_regeneration());
                    }
                }
                if let Some(what) = pengvin_hle::modules::fidelityfx::attach().map_err(|why| anyhow::anyhow!("upscaler: {why}"))? {
                    println!("upscaler: {what}");
                }
                pengvin_loader::run_module_tls_callbacks(base, pengvin_loader::DLL_PROCESS_ATTACH);
                pengvin_loader::module_attached(base);
                println!(
                    "entry          {entry:#x} on a thread with TEB {:#x}, stack {} MiB",
                    teb.teb_base() as usize,
                    stack >> 20
                );
                pengvin_linux::crash::external::stage(pengvin_linux::crash::external::Stage::Running);
                // SAFETY: the image's entry point, its imports bound; it is title code from here.
                let start: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(entry) };
                Ok(start())
            });
            let ended = match ran {
                Ok(returned) => Ok(returned?),
                Err(code) => {
                    pengvin_win32::thread::retire_current_thread(code);
                    Err(code)
                }
            };
            drop(teb);
            Ok(ended)
        })?;
    let code = match main
        .join()
        .ok()
        .ok_or_else(|| anyhow::anyhow!("title main thread panicked"))??
    {
        Ok(code) => code,
        Err(code) => {
            println!("title main thread ended with ExitThread({code}); the title runs on");
            loop {
                std::thread::park();
            }
        }
    };
    finish_play();
    crate::stream_pager::startup::seal_for_exit();
    drop(marks);
    drop(accounts);
    drop(title);
    println!("title exited with {code}");
    println!("{}", pengvin_gpu::um::virtual_alloc_report());
    Ok(())
}

struct Mapped {
    base: usize,
    size: usize,
}

impl pengvin_game::hooks::Image for Mapped {
    fn bytes_at(&self, rva: usize, len: usize) -> Option<&[u8]> {
        if rva.checked_add(len)? > self.size {
            return None;
        }
        // SAFETY: the image of `size` bytes stays mapped for the process.
        Some(unsafe { std::slice::from_raw_parts((self.base + rva) as *const u8, len) })
    }
}

fn package_dll(dll: &str) -> bool {
    let lower = dll.to_ascii_lowercase();
    let runtime = lower.starts_with("vcruntime140") || lower.starts_with("msvcp140");
    let system = lower == "combase.dll"
        || pengvin_win32::claims(dll)
        || (pengvin_hle::HostPolicy::default().allows(dll) && !runtime);
    !system && !pengvin_hle::registry().iter().any(|m| m.serves(dll))
}

fn absent_title_dlls(imported: &[&str], mapped: &[&str], missing: &[&str]) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let unbound = missing.iter().any(|m| {
            m.split_once('!').is_some_and(|(from, _)| from.eq_ignore_ascii_case(dll))
        });
        if unbound
            && package_dll(dll)
            && !mapped.iter().any(|m| m.eq_ignore_ascii_case(dll))
            && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll))
        {
            absent.push(dll.to_owned());
        }
    }
    absent
}

fn stack_bounds() -> (usize, usize) {
    // SAFETY: reads this thread's own attributes into a zeroed struct, then frees them.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return (0, 0);
        }
        let (mut addr, mut size) = (std::ptr::null_mut(), 0);
        libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        (addr as usize, addr as usize + size)
    }
}

/// The title's own pause menu Exit Game: the clean shutdown its window's close button takes.
fn exit_game() {
    pengvin_win32::psm::end_title("Exit Game in the pause menu");
}

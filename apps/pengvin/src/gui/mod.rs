pub mod ask;
pub mod pick;
mod bindings;
mod captures;
mod controls;
mod benchmark;
mod details;
mod experiments;
mod logs;
mod mods;
pub(crate) use mods::keep_one_kerosene;
#[cfg(test)]
pub(crate) use mods::kerosene_test_library;
mod neural;
mod notices;
mod optimizer;
mod photos;
mod preview;
mod priority;
mod privacy;
mod reports;
mod replay;
mod transfer;
pub(crate) mod preferences;
pub(crate) mod shaders;
mod space;
mod updates;
mod view;
mod welcome;

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use pengvin_core::config::Source;
use pengvin_gpu::console::Console;
use pengvin_gui::slint::winit_030::{EventResult, WinitWindowAccessor, winit};
use pengvin_gui::slint::{self, CloseRequestResponse, ComponentHandle, Model, ModelRc, VecModel};
use pengvin_gui::{
    Activity as Shown, App as Ui, AppWindow, BenchmarkRunItem, BenchmarkSummary, Component, FrameBand, Ink, LogItem, Page, PreviewStage, RunFact,
    RunScene, RunStat, SettingItem, StepState, Theme, locale::{self, en}, Locale,
};

use crate::benchmark::cli::Mode as BenchmarkMode;
use crate::graphics_ui;
use crate::graphics_ui::suggested::Suggested;
use crate::install::{self, Channel, Updated};
use crate::pengvin_menu::shared;
use crate::run::failure::Failure;
use crate::run::{self, Asked, Event, Phase, Reporter, Said, Stage, child, driver};
use crate::settings;
use crate::setup::{self, Step};
use logs::Output;
use notices::{Check, CheckMode, Notices};
use pengvin_game::graphics_settings::Preset;
use preferences::Preferences;
use pengvin_gpu::vk::context::{Adapter, parse_gpu};
use pengvin_gpu::vk::cuda::Architecture;
use view::{Snapshot, s, short, strings};

const FLUXER_URL: &str = "https://fluxer.gg/eP3RLDyP";

#[derive(clap::Args)]
pub struct Args {
    /// Open on this [profile.NAME] of the config file.
    #[arg(short, long, value_name = "NAME")]
    profile: Option<String>,
    /// Read and write another config file than ~/.config/PengVIn/config.toml, for play and setup too.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    #[arg(long, hide = true, value_name = "DIR")]
    screenshot: Option<PathBuf>,
    #[arg(long, hide = true, value_name = "NAME")]
    group: Option<String>,
    #[arg(long, hide = true)]
    report_opened: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activity {
    Idle,
    Playing,
    SettingUp(Step),
    Removing(Step),
    Updating,
    Benchmarking(BenchmarkMode),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Opened {
    None,
    Live,
    File(PathBuf),
}

enum Done {
    Played,
    SetUp(Step, Result<(), Failure>),
    Removed(Step, Result<(), Failure>),
    Updated {
        result: Result<Updated, Failure>,
        restoring: bool,
        channel: Channel,
        source: install::UpdateSource,
        offered: Option<String>,
    },
    Benchmarked(Result<ExitCode, String>),
    Tuned(Box<optimizer::Outcome>),
    Panicked,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FailedAction {
    Setup,
    Remove,
}

enum Confirmation {
    Preset(Option<String>, Vec<(&'static str, toml::Value)>),
    Discard(u64),
    DeleteBenchmark(PathBuf, String),
}

struct State {
    /// The graphics card warning closed for this session only.
    card_hidden: Option<String>,
    /// The player asked for the NVIDIA preview, and what it needs is being built.
    previewing: bool,
    /// The config file the window reads and writes; None is the usual one.
    config: Option<PathBuf>,
    profile: Option<String>,
    snapshot: Option<Snapshot>,
    reading: u64,
    activity: Activity,
    /// The step the job is at, in English for its error report: the window shows it translated.
    stage: String,
    watch: Option<child::Watch>,
    job_id: u64,
    /// The monitors plugged in, each with its refresh rate in Hz.
    monitors: Vec<(String, Option<u32>)>,
    /// Each monitor's size in pixels, in the order of `monitors`.
    monitor_sizes: Vec<Option<(u32, u32)>>,
    /// The first run's picks, held until Finish.
    welcome: Option<welcome::Welcome>,
    /// True only on the very first startup; false after `welcome_if_new()` runs once (or is skipped).
    first_run: bool,
    /// Friendly EDID display names keyed by connector port (`DP-1` -> `AW3423DWF`).
    monitor_names: std::collections::HashMap<String, String>,
    /// Quick-settings edits buffered in memory until 5 seconds after the last click (or launch/exit).
    pending_quick: std::collections::BTreeMap<&'static str, Option<toml::Value>>,
    quick_write_token: u64,
    /// Counts settings writes, so a burst of them reads the file back once, after the last.
    settle_token: u64,
    history_loading: bool,
    history_pending: bool,
    benchmark_report: Option<String>,
    /// Whether that report has FPS results.
    benchmark_measured: bool,
    output: Output,
    progress: f32,
    shaders: shaders::Preparation,
    failed: Option<(Step, FailedAction, Failure)>,
    group: String,
    diagnostics: bool,
    /// The Settings search; while it holds a word, Settings lists the matching rows of every group.
    query: String,
    /// The layer (the file or a profile) whose rows the Settings model holds.
    listed: Option<Source>,
    /// Incremented on write error so SettingRow clears its flipped/pick state.
    settings_reset: u64,
    files: Vec<logs::File>,
    opened: Opened,
    log_search: Arc<AtomicBool>,
    level: usize,
    /// The log, search and level the Logs page last showed: new text for the same three is that log growing.
    log_view: Option<(Opened, String, usize)>,
    notices: Notices,
    preferences: Preferences,
    neural: Option<Arc<neural::Check>>,
    /// The cards Play can run on, best first, and the one picked.
    gpus: Vec<Adapter>,
    gpu: usize,
    closing: bool,
    confirming: Option<Confirmation>,
    achievements_filter: i32,
    revealed_achievements: std::collections::HashSet<String>,
    /// Achievement icons by file, decoded once off the window's thread; None for a file that would not decode.
    achievement_icons: std::collections::HashMap<String, Option<slint::Image>>,
    photos: photos::Photos,
    /// Icons are being decoded: the list fills in as they arrive.
    icons_loading: bool,
    space: space::Space,
}

#[derive(Default)]
struct Feed {
    said: Mutex<Vec<Said>>,
    pending: AtomicBool,
}

struct App {
    ui: AppWindow,
    state: RefCell<State>,
    feed: Arc<Feed>,
    update_timer: slint::Timer,
    experiment_timer: slint::Timer,
    popup_timer: slint::Timer,
    christmas_timer: slint::Timer,
    experiment_shaders: std::cell::RefCell<shaders::Preparation>,
    experiments: RefCell<Option<Arc<experiments::Session>>>,
    studio_data: RefCell<experiments::Studio>,
    settings: Rc<VecModel<SettingItem>>,
    bindings: RefCell<Option<bindings::Editor>>,
    capture: RefCell<Option<Arc<crate::light::Capture>>>,
    replay: RefCell<replay::Session>,
    mods: RefCell<mods::Shelf>,
    transfer: RefCell<transfer::TransferState>,
    optimizer: RefCell<Option<optimizer::Dialog>>,
    desk: RefCell<reports::Desk>,
}

thread_local! {
    static APP: RefCell<Option<Rc<App>>> = const { RefCell::new(None) };
}

/// A card as the picker names it: the model without its maker or driver. An integrated card's Vulkan name is often
/// the processor's, so it takes the PCI database's name for it instead ("Radeon 610M"), else "Integrated graphics".

/// Updates the rows in place: a row whose key stays keeps its element, others are dropped or inserted where they
/// belong.
fn patch_rows(model: &VecModel<SettingItem>, items: Vec<SettingItem>) {
    let keys: std::collections::HashSet<slint::SharedString> = items.iter().map(|item| item.key.clone()).collect();
    let mut row = 0;
    for item in items {
        while model.row_data(row).is_some_and(|old| !keys.contains(&old.key)) {
            model.remove(row);
        }
        if model.row_data(row).is_some_and(|old| old.key == item.key) {
            model.set_row_data(row, item);
        } else {
            model.insert(row, item);
        }
        row += 1;
    }
    while model.row_count() > row {
        model.remove(row);
    }
}

fn gpu_label(card: &Adapter, pci_ids: Option<&str>) -> String {
    if card.integrated {
        return pci_ids
            .and_then(|ids| pci_name(ids, card.vendor, card.device))
            .unwrap_or_else(|| en("Integrated graphics").to_owned());
    }
    let name = card.name.split(" (").next().unwrap_or(&card.name);
    ["AMD Radeon ", "NVIDIA GeForce ", "NVIDIA ", "AMD ", "Intel(R) ", "Intel "]
        .iter()
        .find_map(|maker| name.strip_prefix(maker))
        .unwrap_or(name)
        .to_owned()
}

/// The cards to pick from: those Vulkan shows, best first, and before integrated graphics the NVIDIA cards it misses
/// because NVK isn't set up yet.
fn cards(mut shown: Vec<Adapter>, gpus: &[driver::Gpu]) -> Vec<Adapter> {
    let pci_ids = pengvin_core::gpu::pci_table();
    for gpu in gpus.iter().filter(|gpu| gpu.vendor == driver::NVIDIA && driver::runnable(gpu)) {
        let Some(device) = gpu.device_id().filter(|&device| Architecture::of_device(device).is_some()) else { continue };
        if shown.iter().any(|card| (card.vendor, card.device) == (gpu.vendor, device)) {
            continue;
        }
        let name = pci_ids.as_deref().and_then(|ids| pci_name(ids, gpu.vendor, device));
        let place = shown.iter().position(|card| card.integrated).unwrap_or(shown.len());
        shown.insert(place, Adapter {
            vendor: gpu.vendor,
            device,
            name: name.unwrap_or_else(|| format!("NVIDIA {device:04x}")),
            integrated: false,
            local_vram_mib: gpu.memory >> 20,
            preference: 0,
        });
    }
    shown
}

/// A device's name in pci.ids: its marketing name in brackets when there is one ("Granite Ridge [Radeon 610M]").
fn pci_name(ids: &str, vendor: u32, device: u32) -> Option<String> {
    let (vendor, device) = (format!("{vendor:04x} "), format!("\t{device:04x} "));
    let mut lines = ids.lines().skip_while(|line| !line.starts_with(&vendor)).skip(1);
    let line = lines.by_ref().take_while(|line| line.starts_with('\t') || line.starts_with('#')).find(|line| line.starts_with(&device))?;
    let name = line[device.len()..].trim();
    let name = name.split_once('[').and_then(|(_, rest)| rest.split_once(']')).map_or(name, |(inside, _)| inside);
    Some(name.to_owned()).filter(|name| !name.is_empty())
}

/// Decodes achievement icons on a thread, a batch at a time, so the window opens at once and the icons fill in.
fn load_icons(paths: Vec<String>) {
    std::thread::spawn(move || {
        for batch in paths.chunks(12) {
            let decoded: Vec<(String, Option<slint::SharedPixelBuffer<slint::Rgba8Pixel>>)> = batch
                .iter()
                .map(|path| {
                    let pixels = image::open(path).ok().map(|img| {
                        let img = img.thumbnail(128, 128).into_rgba8();
                        slint::SharedPixelBuffer::clone_from_slice(img.as_raw(), img.width(), img.height())
                    });
                    (path.clone(), pixels)
                })
                .collect();
            post(move |app| {
                app.state
                    .borrow_mut()
                    .achievement_icons
                    .extend(decoded.into_iter().map(|(path, pixels)| (path, pixels.map(slint::Image::from_rgba8))));
                app.fill_achievements();
            });
        }
        // Icons the list gained while these loaded start loading now.
        post(|app| {
            app.state.borrow_mut().icons_loading = false;
            app.fill_achievements();
        });
    });
}

fn post(work: impl FnOnce(&App) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(app) = APP.with(|app| app.borrow().clone()) {
            work(&app);
        }
    });
}

fn work(job: impl FnOnce() -> Done + Send + 'static) {
    std::thread::spawn(move || {
        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).unwrap_or(Done::Panicked);
        let (stopped, signalled) = (child::stopped(), child::signalled());
        post(move |app| app.finished(done, stopped, signalled));
    });
}

fn reporter(feed: &Arc<Feed>) -> Reporter {
    let feed = feed.clone();
    Reporter::to(move |said| {
        feed.said.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(said);
        if !feed.pending.swap(true, Ordering::SeqCst) {
            post(App::drain);
        }
    })
}

fn open(path: &str) {
    let _ = std::process::Command::new("xdg-open")
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// The in-game screen's one-decimal frame rate, or the page's placeholder.
fn fps_value(value: Option<f64>) -> String {
    value.map_or_else(|| details::NOT_RECORDED.into(), |value| format!("{value:.1}"))
}

fn frame_value(value: Option<f64>) -> String {
    value.map_or_else(|| details::NOT_RECORDED.into(), |value| format!("{value:.1} ms"))
}

impl State {
    fn editable(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref().filter(|snapshot| self.activity == Activity::Idle && snapshot.profile == self.profile)
    }

    fn monitor(&self) -> Option<&str> {
        let loaded = self.snapshot.as_ref()?.loaded.as_ref().ok()?;
        match self.pending_quick.get("display.monitor") {
            Some(Some(value)) => value.as_str(),
            Some(None) => loaded.inherited_monitor.as_deref(),
            None => loaded.resolved.settings.display.monitor.as_ref().map(|m| m.as_str()),
        }
    }

    fn console(&self) -> Console {
        self.pending_quick.get("title.console")
            .and_then(|v| v.as_ref()?.clone().try_into::<Console>().ok())
            .or_else(|| Some(self.snapshot.as_ref()?.loaded.as_ref().ok()?.resolved.settings.title.console))
            .unwrap_or_default()
    }

    fn output_size(&self) -> (u32, u32) {
        use pengvin_game::resolution::Output;
        let set = self.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()?.resolved.settings.display.output);
        if let Some(Output::Size(width, height)) = set {
            return (width, height);
        }
        let screen = self.monitor().and_then(|name| self.monitors.iter().position(|(m, _)| m.eq_ignore_ascii_case(name)));
        self.monitor_sizes.get(screen.unwrap_or(0)).copied().flatten().unwrap_or_default()
    }

    fn suggested(&self) -> Option<(Suggested, String)> {
        let card = self.gpus.get(self.gpu)?;
        let loaded = self.snapshot.as_ref()?.loaded.as_ref().ok()?;
        let chosen = if matches!(loaded.resolved.settings.graphics.preset, Preset::Handheld | Preset::SeriesS) { Console::SeriesS } else { Console::SeriesX };
        Some((Suggested::of(card, self.output_size(), loaded.native_dlss, Some(chosen))?, gpu_label(card, None)))
    }

    fn quick_edits(&self) -> Vec<(&'static str, Option<&toml::Value>)> {
        self.pending_quick.iter().map(|(&key, value)| (key, value.as_ref())).collect()
    }
}

fn setup_asked(file: Option<PathBuf>, profile: Option<String>, gpu: Option<(u32, u32)>) -> Result<Asked, Failure> {
    let flags = gpu.into_iter().map(run::gpu_flag).collect::<Result<Vec<_>, _>>()?;
    Ok(Asked { file, profile, flags })
}

impl App {
    fn app(&self) -> Ui<'_> {
        self.ui.global::<Ui>()
    }

    /// The card notice on screen as one English sentence, as a dismissal remembers it.
    fn card_said(&self) -> String {
        let app = self.app();
        locale::fill(&locale::fill(&app.get_card_warning(), "lanes", &app.get_card_lanes()), "max", &app.get_card_lanes_max())
    }

    fn picked_gpu(state: &State) -> Option<(u32, u32)> {
        let index = state.welcome.as_ref().map_or(state.gpu, |welcome| welcome.gpu);
        state.gpus.get(index).map(|card| (card.vendor, card.device))
    }

    fn refresh(&self) {
        let (id, config, profile, gpu) = {
            let mut state = self.state.borrow_mut();
            state.reading += 1;
            if state.snapshot.as_ref().is_some_and(|snapshot| snapshot.profile != state.profile) {
                state.failed = None;
                self.app().set_switching_profile(true);
            }
            (state.reading, state.config.clone(), state.profile.clone(), Self::picked_gpu(&state))
        };
        std::thread::spawn(move || {
            let snapshot = Snapshot::read_for(config.as_deref(), profile, gpu);
            post(move |app| app.loaded(id, snapshot));
        });
        self.read_monitors();
        self.read_priority();
    }

    /// Asks the event loop for the monitors. The window's own list is wrong on Wayland: it holds every monitor
    /// plugged in at the start twice, and keeps one of the two after the monitor is unplugged.
    fn read_monitors(&self) {
        let _ = slint::winit_030::invoke_from_active_event_loop(|event_loop| {
            let (monitors, sizes): (Vec<_>, Vec<_>) = event_loop
                .available_monitors()
                .filter_map(|monitor| {
                    let name = monitor.name().filter(|name| !name.is_empty())?;
                    let hz = monitor.refresh_rate_millihertz().map(|mhz| (mhz + 500) / 1000).filter(|&hz| hz > 0);
                    let size = monitor.size();
                    Some(((name, hz), Some((size.width, size.height)).filter(|&(width, height)| width > 0 && height > 0)))
                })
                .unzip();
            if let Some(app) = APP.with(|app| app.borrow().clone()) {
                app.state.borrow_mut().monitor_sizes = sizes;
                app.show_monitors(monitors, pengvin_linux::drm::connector_display_names);
            }
        });
    }

    fn show_monitors(
        &self,
        monitors: Vec<(String, Option<u32>)>,
        names: impl FnOnce() -> std::collections::HashMap<String, String>,
    ) {
        if self.state.borrow().monitors == monitors {
            // Still refresh welcome if it's active, since monitor list affects its resolution options.
            if self.state.borrow().welcome.is_some() {
                self.fill_welcome();
            }
            return;
        }
        let names = names();
        {
            let mut state = self.state.borrow_mut();
            state.monitors = monitors;
            state.monitor_names = names;
        }
        self.fill_quick_monitors();
        self.fill_settings();
        if self.state.borrow().welcome.is_some() {
            self.fill_welcome();
        }
    }

    fn monitor_labels(monitors: &[(String, Option<u32>)], names: &std::collections::HashMap<String, String>) -> Vec<String> {
        let mut counts = std::collections::HashMap::<&str, usize>::new();
        let raw: Vec<&str> = monitors
            .iter()
            .map(|(port, _)| names.get(port).map_or(port.as_str(), String::as_str))
            .collect();
        for name in &raw {
            *counts.entry(name).or_insert(0) += 1;
        }
        monitors
            .iter()
            .zip(raw)
            .map(|((port, _), name)| {
                if counts.get(name).copied().unwrap_or(0) > 1 && name != port {
                    format!("{name} ({port})")
                } else {
                    name.to_owned()
                }
            })
            .collect()
    }

    fn fill_quick_monitors(&self) {
        let state = self.state.borrow();
        let selected = state.monitor();
        let labels = Self::monitor_labels(&state.monitors, &state.monitor_names);
        let mut names: Vec<String> = std::iter::once(en("Automatic").to_owned())
            .chain(labels)
            .collect();
        let index = match selected {
            None => 0,
            Some(chosen) => {
                if let Some(pos) = state.monitors.iter().position(|(name, _)| name == chosen) {
                    pos + 1
                } else {
                    let display = state.monitor_names.get(chosen).map_or(chosen, String::as_str);
                    names.push(display.to_owned());
                    names.len() - 1
                }
            }
        };
        let app = self.app();
        app.set_monitors(strings(names));
        app.set_monitor(i32::try_from(index).unwrap_or(0));
    }

    fn fill_console_suggestion(&self) {
        let state = self.state.borrow();
        let note = state.suggested().and_then(|(suggested, card)| {
            let mut entry = state.snapshot.as_ref()?.entry("title.console")?.clone();
            entry.value = pengvin_core::config::shown(&state.console());
            suggested.note(&card, &entry, &said)
        });
        self.app().set_console_suggestion(s(note.unwrap_or_default()));
    }

    fn loaded(&self, id: u64, snapshot: Snapshot) {
        {
            let mut state = self.state.borrow_mut();
            if id != state.reading {
                return;
            }
            state.snapshot = Some(snapshot);
        }
        self.fill();
        self.fill_mods(None);
        self.fill_photos(false);
        self.show_draft();
        self.welcome_if_new();
        self.go_on_with_preview();
    }

    fn fill(&self) {
        let app = self.app();
        // The notice and Requirements judge the card Play will use, which Home's picker can change from the one the
        // settings name.
        let picked = { let state = self.state.borrow(); state.gpus.get(state.gpu).map(|card| (card.vendor, card.device)) };
        if let Some(card) = picked {
            let bus = crate::run::bus::Bus::chosen(&crate::run::driver::gpus(), Some(card));
            if let Some(loaded) = self.state.borrow_mut().snapshot.as_mut().and_then(|snapshot| snapshot.loaded.as_mut().ok()) {
                loaded.bus = bus;
            }
        }
        {
            let state = self.state.borrow();
            let Some(snapshot) = &state.snapshot else { return };
            let profile = snapshot.profile.as_deref();
            app.set_profile(s(profile.unwrap_or("default")));
            app.set_switching_profile(false);
            app.set_default_profile(profile.is_none());
            app.set_config_shown(s(short(&snapshot.file())));
            app.set_config_path(s(snapshot.file().to_string_lossy()));
            app.set_config_exists(snapshot.file().is_file());
            let error = snapshot.loaded.as_ref().err().map_or("", Failure::message);
            let detail = error.strip_prefix(&format!("{}: ", snapshot.file().display())).unwrap_or(error);
            app.set_config_error(s(detail));
            app.set_repair_key(s(snapshot.repair.as_ref().map_or("", |(key, _)| key)));
            app.set_profiles(view::model(view::profiles(snapshot)));
            let check_items = view::checks(snapshot);
            let is_ready = snapshot.loaded.as_ref().is_ok_and(|loaded| loaded.plan.is_ok());
            app.set_checks_mark(view::checks_mark(&check_items, is_ready));
            app.set_checks(view::model(check_items));
            app.set_performance_history(snapshot.loaded.as_ref().is_ok_and(|l| l.resolved.settings.run.performance_history));
            app.set_benchmark_frame_generation(snapshot.loaded.as_ref().is_ok_and(|l| l.resolved.settings.dev.benchmark_allow_fg));
            app.set_frame_generation(snapshot.loaded.as_ref().is_ok_and(|l| l.resolved.settings.display.frame_generation != crate::settings::FrameGeneration::Off));
            pengvin_linux::input::icons::set(snapshot.loaded.as_ref().map_or(Default::default(), |l| {
                l.resolved.settings.input.controller_icons.icons()
            }));
            pengvin_linux::input::set_switch_labels(snapshot.loaded.as_ref().map_or(true, |l| l.resolved.settings.input.nintendo_by_label));
            app.set_ready(is_ready);
            app.set_console_mode(i32::from(state.console() == Console::SeriesX));
            app.set_headline(s(view::headline(snapshot)));
            let notice = view::card_warning(snapshot);
            let lanes = snapshot.loaded.as_ref().ok().and_then(|loaded| loaded.bus.as_ref()).map(view::card_lanes).unwrap_or_default();
            app.set_card_link(s(lanes.link));
            app.set_card_cause(s(lanes.cause));
            app.set_card_cause_value(s(lanes.cause_value));
            app.set_card_plenty(lanes.plenty);
            let said = notice.said();
            let shown = state.preferences.card_dismissed() != Some(said.as_str()) && state.card_hidden.as_deref() != Some(said.as_str());
            app.set_card_warning(s(if shown { notice.warning } else { "" }));
            app.set_card_lanes(s(notice.lanes));
            app.set_card_lanes_max(s(notice.max));
            app.set_card_fix(s(notice.fix));
            self.show_preview(snapshot);
            app.set_caption(s(view::caption(snapshot)));
            let last = snapshot.loaded.as_ref().ok().and_then(|loaded| loaded.last.as_ref());
            app.set_has_last(last.is_some());
            if let Some(last) = last {
                let last = view::last(last);
                app.set_last_started(s(last.started));
                app.set_last_detail(s(last.outcome));
                app.set_last_detail_value(s(last.outcome_value));
                app.set_last_profile(s(last.profile));
                app.set_last_bad(last.bad);
            }
            let (played, count) = view::played(snapshot.played.seconds);
            app.set_play_time(s(played));
            app.set_play_time_value(s(count));
            app.set_last_played(s(view::played_last(snapshot.played.last, crate::run::clock::now(), crate::run::clock::date)));
            app.set_places(view::model(view::places(snapshot)));
            app.set_overrides(view::model(view::overrides(snapshot)));
            app.set_settings_place(s(view::settings_place(snapshot)));
            app.set_has_install(snapshot.installed.is_some());
            app.set_has_shortcut(install::has_shortcut());
            app.set_installed(s(snapshot.installed.as_ref().map_or("", |installed| installed.commit.as_str())));
            app.set_on_unstable(snapshot.installed.as_ref().is_some_and(|installed| installed.channel == Channel::Unstable));
            app.set_running(s(en("Running build {build}")));
            app.set_running_value(s(view::running()));
            app.set_restart_offered(snapshot.installed.is_some() && !snapshot.runs_installed);
        }
        self.fill_quick_monitors();
        self.fill_console_suggestion();
        self.fill_steps();
        self.fill_welcome();
        self.fill_settings();
        self.fill_logs();
        self.fill_benchmarks();
        self.fill_notices();
        self.fill_achievements();
    }

    fn reload_achievements(&self) {
        let profile = self.state.borrow().profile.clone();
        let fresh = pengvin_win32::achievements::list_for_profile(profile.as_deref());
        if let Some(snapshot) = self.state.borrow_mut().snapshot.as_mut() {
            snapshot.achievements = fresh;
        }
        self.fill_achievements();
    }

    fn fill_achievements(&self) {
        let state = self.state.borrow();
        let items = state
            .snapshot
            .as_ref()
            .map(|snap| snap.achievements.as_slice())
            .unwrap_or(&[]);
        let summary = pengvin_win32::achievements::summary_of(items);
        let pct = summary.percent();
        let ratio = if summary.total == 0 {
            0.0
        } else {
            summary.unlocked as f32 / summary.total as f32
        };
        let app = self.app();
        app.set_achievements_populated(pengvin_win32::achievements::is_catalog_populated());
        app.set_achievements_count(s(format!("{} / {}", summary.unlocked, summary.total)));
        let detail = worded(
            &self.ui,
            en("{unlocked} of {total} unlocked · {score} / {max} G ({percent}%)"),
            &[
                ("unlocked", &summary.unlocked.to_string()),
                ("total", &summary.total.to_string()),
                ("score", &summary.gamerscore_unlocked.to_string()),
                ("max", &summary.gamerscore_total.to_string()),
                ("percent", &pct.to_string()),
            ],
        );
        app.set_achievements_detail(s(detail));
        app.set_achievements_ratio(ratio);
        app.set_achievements_filter(state.achievements_filter);

        let filter = state.achievements_filter;
        let mut platinum: Option<pengvin_gui::AchievementItem> = None;
        let mut unlocked_rows = Vec::new();
        let mut locked_rows = Vec::new();
        let mut hidden_rows = Vec::new();
        for a in items {
            let matches_filter = match filter {
                1 => a.unlocked,
                2 => !a.unlocked,
                _ => true,
            };
            if !matches_filter {
                continue;
            }
            let (has_icon, icon) = a
                .icon
                .as_deref()
                .and_then(|p| state.achievement_icons.get(p).cloned().flatten())
                .map_or_else(|| (false, slint::Image::default()), |img| (true, img));
            let revealed = state.revealed_achievements.contains(&a.id);
            let item = pengvin_gui::AchievementItem {
                id: s(&a.id),
                name: s(&a.name),
                description: s(if a.unlocked || !a.hidden || revealed {
                    &a.description
                } else {
                    &a.locked_description
                }),
                gamerscore: a.gamerscore as i32,
                unlocked: a.unlocked,
                unlocked_at: s(pengvin_win32::achievements::format_timestamp(a.unlocked_at)),
                progress: a.progress as i32,
                hidden: a.hidden,
                revealed,
                has_icon,
                icon,
            };
            if a.gamerscore == 0 && platinum.is_none() {
                platinum = Some(item);
            } else if a.unlocked {
                unlocked_rows.push(item);
            } else if a.hidden {
                hidden_rows.push(item);
            } else {
                locked_rows.push(item);
            }
        }
        match platinum {
            Some(item) => {
                app.set_has_platinum(true);
                app.set_platinum_achievement(item);
            }
            None => {
                app.set_has_platinum(false);
                app.set_platinum_achievement(pengvin_gui::AchievementItem::default());
            }
        }
        app.set_unlocked_achievements(view::model(unlocked_rows));
        app.set_locked_achievements(view::model(locked_rows));
        app.set_hidden_achievements(view::model(hidden_rows));
        let missing: Vec<String> = items
            .iter()
            .filter_map(|a| a.icon.clone())
            .filter(|path| !state.achievement_icons.contains_key(path))
            .collect();
        drop(state);
        if !missing.is_empty() && !self.state.borrow().icons_loading {
            self.state.borrow_mut().icons_loading = true;
            load_icons(missing);
        }
    }

    fn fill_steps(&self) {
        let state = self.state.borrow();
        let Some(Ok(loaded)) = state.snapshot.as_ref().map(|snapshot| &snapshot.loaded) else {
            self.app().set_steps_installed(0);
            return self.app().set_steps(view::model(Vec::new()));
        };
        let show_neural = loaded.neural_installed || neural::candidate(loaded, state.gpus.get(state.gpu));
        let mut steps = Vec::new();
        for status in loaded.components.iter().filter(|status| status.step != Step::Dlssnr || show_neural) {
            let mut step = view::step(status);
            if state.activity == Activity::SettingUp(status.step) || state.activity == Activity::Removing(status.step) {
                step.state = StepState::Running;
                let (words, size, rate) = view::step_job(&self.app().get_job());
                step.meta = s(&words);
                step.size = s(&size);
                step.rate = s(&rate);
                step.progress = state.progress;
            } else if let Some((_, action, why)) = state.failed.as_ref().filter(|(failed, _, _)| *failed == status.step) {
                match action {
                    FailedAction::Setup => view::setup_failure(&mut step, why),
                    FailedAction::Remove => view::remove_failure(&mut step, why),
                }
            }
            steps.push(step);
        }
        let installed = steps.iter().filter(|step| step.state == StepState::Done).count();
        self.app().set_steps_installed(installed as i32);
        self.app().set_steps(view::model(steps));
    }

    fn fill_settings(&self) {
        let app = self.app();
        let mut state = self.state.borrow_mut();
        let state = &mut *state;
        let suggested = state.suggested();
        let Some(snapshot) = &state.snapshot else { return };
        let groups = snapshot.groups(state.diagnostics);
        let group = if groups.contains(&state.group.as_str()) {
            state.group.clone()
        } else {
            groups.first().copied().unwrap_or_default().to_owned()
        };
        let own = snapshot.own();
        // Offered only where it changes a value; it still removes every key the group sets.
        app.set_group_reset(snapshot.loaded.as_ref().is_ok_and(|loaded| {
            snapshot.reset(&group).iter().any(|key| loaded.resettable.contains(key))
        }));
        let diagnostics = state.diagnostics;
        let (neural_visible, neural_issue) = snapshot.loaded.as_ref().map_or((false, None), |loaded| {
            neural::Check::status(&mut state.neural, loaded, state.gpus.get(state.gpu))
        });
        let entries = snapshot.loaded.iter().flat_map(|loaded| {
            let show_neural = neural_visible || loaded.resolved.settings.display.neural_rendering
                || loaded.resettable.contains(shared::NEURAL_RENDERING);
            loaded.entries.iter().filter(move |entry| match entry.key.as_str() {
                shared::NEURAL_RENDERING => show_neural,
                key if key.starts_with("display.neural_") => neural_visible && neural_issue.is_none(),
                _ => true,
            })
        }).filter(|entry| diagnostics || !entry.diagnostic);
        let monitors = state.monitors.clone();
        let current_monitor = self.ui.window().with_winit_window(|window| {
            window.current_monitor().and_then(|monitor| monitor.name()).filter(|name| !name.is_empty())
        }).flatten();
        let selected_monitor = state.monitor();
        let vsync_advice = shared::VsyncAdvice::from_context(shared::launcher_vsync_context(
            snapshot.wayland_mailbox,
            selected_monitor,
            current_monitor.as_deref(),
            &snapshot.connectors,
            |name| {
                monitors
                    .iter()
                    .find(|(m, _)| m.eq_ignore_ascii_case(name))
                    .and_then(|(_, hz)| *hz)
            },
        ));
        let items: Vec<SettingItem> = view::rows(entries, &groups, &group, &state.query).into_iter().map(|(entry, section)| {
            let mut item = view::setting(entry, &section, &own);
            if let Ok(loaded) = &snapshot.loaded {
                item.resettable = loaded.resettable.contains(&entry.key);
                if let Some(row) = loaded.graphics.iter().find(|row| row.entry.key == entry.key) {
                    view::graphics(&mut item, row);
                }
                let display = &loaded.resolved.settings.display;
                item.unavailable = match entry.key.as_str() {
                    "input.trigger_strength" => !loaded.resolved.settings.input.adaptive_triggers,
                    "input.light_bar_brightness" => loaded.resolved.settings.input.light_bar_level
                        != pengvin_game::pad_effects::LightBarLevel::Custom,
                    "input.mouse_tune" | "input.mouse_sensitivity" | "input.mouse_aim_sensitivity" | "input.mouse_invert_y" => !loaded.resolved.settings.input.keyboard_mouse,
                    shared::NEURAL_RENDERING => {
                        if let Some(reason) = neural_issue {
                            item.help = s(reason);
                        }
                        !display.neural_rendering && neural_issue.is_some()
                    }
                    "display.frame_generation" => display.fidelityfx().preset().is_none()
                        && display.frame_generation == crate::settings::FrameGeneration::Off,
                    "display.render_scale" => display.upscaler != pengvin_game::resolution::Upscaler::Title,
                    "display.hdr_peak" | "display.hdr_ui_white" => !display.hdr,
                    "display.perf_hud_scale" | "display.perf_hud_alpha" | "display.perf_hud_corner" => {
                        display.perf_hud == pengvin_core::hud::Level::Off
                    }
                    // Mini has no panel behind its line.
                    "display.perf_hud_background" => {
                        matches!(display.perf_hud, pengvin_core::hud::Level::Off | pengvin_core::hud::Level::Mini)
                    }
                    "display.hud_config" => !display.hud,
                    "display.full_reflections" | "display.smooth_reflection_shadows" => !display.traces_reflections(),
                    "display.sharp_reflection_shadows" => !loaded.resolved.settings.can_sharpen_reflection_shadows(),
                    "display.car_paint" => !(display.ray_regeneration && display.traces_reflections()),
                    "display.car_paint_strength" => !(display.ray_regeneration && display.traces_reflections() && display.car_paint),
                    "display.regeneration_quality" => {
                        !(display.ray_regeneration
                            && (display.traces_full_reflections() || loaded.resolved.settings.traces_ultra_lighting()))
                    }
                    "display.window_glass" => !(display.ray_regeneration && display.traces_reflections()),
                    "display.window_glass_strength" | "display.window_glass_distance" => {
                        !(display.ray_regeneration && display.traces_reflections() && display.window_glass)
                    }
                    "display.sharp_sun_shadows" => !display.traces_shadows()
                        || loaded.resolved.settings.graphics.rt_directional_shadows
                            == Some(pengvin_game::graphics_settings::Quality::Low),
                    "display.radiance_cache" => display.ray_tracing == crate::settings::RayTracing::Minimal
                        || (display.ray_tracing == crate::settings::RayTracing::Custom && !display.ray_traced_lighting),
                    key @ ("display.ray_traced_reflections" | "display.ray_traced_lighting" | "display.ray_traced_shadows") => {
                        view::ray_tracing_unavailable(key, display.ray_tracing)
                    }
                    "display.upscaler_quality" => match display.upscaler {
                        pengvin_game::resolution::Upscaler::Off => true,
                        pengvin_game::resolution::Upscaler::Title => display.render_scale.is_some() || !loaded.resolved.settings.title.menu,
                        _ => false,
                    },
                    _ => false,
                };
            }
            if item.unavailable && entry.key == "display.upscaler_quality" {
                item.shown = s(en("Inactive"));
            }
            if entry.key == "input.key_binds" {
                item.open = false;
                item.unavailable = !entry.help.is_empty();
                item.kind = pengvin_gui::SettingKind::Bindings;
                if item.chosen < 0 && !item.unavailable {
                    item.help = s(en("Custom bindings"));
                }
            }
            if entry.key == shared::VSYNC
                && let Some(advice) = vsync_advice
            {
                item.help = s(advice.description());
                item.warn = item.on;
            }
            let reconstructs = || snapshot.loaded.as_ref().is_ok_and(|loaded| loaded.resolved.settings.display.ray_reconstruction.active().is_some());
            if let Some(note) = suggested.as_ref().and_then(|(suggested, card)| suggested.note(card, entry, &said))
                && !(entry.key == "display.dlss_preset" && reconstructs())
            {
                item.help = s(if item.help.is_empty() { note } else { format!("{}\n{note}", said(&item.help, &[])) });
            }
            if let Some((from, to)) = settings::button_pair(&entry.key, entry.value.as_ref())
                && from != to
            {
                item.help = s(settings::button_line(&entry.title, to, &item.shown));
            }
            if entry.key == "display.monitor" {
                item.kind = pengvin_gui::SettingKind::Choice;
                item.open = monitors.is_empty() || (!item.text.is_empty() && !monitors.iter().any(|(m, _)| m == item.text.as_str()));
                item.help = s("");
                let labels = Self::monitor_labels(&monitors, &state.monitor_names);
                item.choices = strings(std::iter::once(en("Automatic")).chain(labels.iter().map(String::as_str)));
                item.chosen = if item.text.is_empty() {
                    item.shown = s(en("Automatic"));
                    0
                } else if let Some(i) = monitors.iter().position(|(name, _)| name == item.text.as_str()) {
                    // The closed row says what the open list says: the monitor's name, not its port.
                    item.shown = s(&labels[i]);
                    i as i32 + 1
                } else {
                    -1
                };
            }
            if item.open {
                item.choices = view::model(item.choices.iter().chain([s(en("Custom…"))]).collect());
            }
            item
        }).filter(|item| !item.unavailable || item.here || item.key == app.get_focus_key()
            || matches!(item.key.as_str(), shared::NEURAL_RENDERING | "display.frame_generation" | "input.key_binds" | "display.upscaler_quality")).collect();
        // The same rows of the same layer change in place, so a row being edited keeps its place and focus. Rows of
        // another layer are new rows: a value typed for one profile and not applied goes with that profile's rows
        // instead of staying in an editor that would write it to the next one.
        // A switch that shows or hides another row only adds or drops that row, so the page around it stays put.
        if state.listed.as_ref() == Some(&own) {
            patch_rows(&self.settings, items);
        } else {
            self.settings.set_vec(items);
        }
        app.set_group_index(groups.iter().position(|name| *name == group).and_then(|at| i32::try_from(at).ok()).unwrap_or(-1));
        // The title's own groups come first; the developer ones after them have a section of their own.
        app.set_title_groups(i32::try_from(groups.iter().filter(|name| crate::settings::layout::GROUPS.contains(name)).count()).unwrap_or(0));
        app.set_groups(strings(groups));
        if app.get_controls().row_count() == 0 {
            app.set_controls(view::model(controls::layouts()));
        }
        if let Ok(keys) = snapshot.loaded.as_ref().map_err(|_| String::new()).and_then(|loaded| bindings::key_binds(&loaded.resolved.settings.input.key_binds)) {
            let actions = controls::actions(&keys, &bindings::COMMON);
            app.set_key_caps(view::model(controls::keycaps(&keys, bindings::KEYS, &actions, bindings::readable)));
            app.set_key_actions(strings(std::iter::once(en("None").to_owned()).chain(actions.iter().map(|a| bindings::readable(a)))));
        }
        app.set_group(s(&group));
        app.set_show_diagnostics(state.diagnostics);
        app.set_settings_query(s(&state.query));
        app.set_settings_searching(view::searching(&state.query));
        state.group = group;
        state.listed = Some(own);
    }

    fn fill_logs(&self) {
        let app = self.app();
        {
            let mut state = self.state.borrow_mut();
            let folder = state
                .snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.loaded.as_ref().ok())
                .map(|loaded| loaded.resolved.settings.paths.logs.to_path_buf());
            state.files = folder.as_deref().map(logs::list).unwrap_or_default();
            let playing = state.activity == Activity::Playing;
            let valid = match &state.opened {
                Opened::None => false,
                Opened::Live => playing,
                Opened::File(path) => state.files.iter().any(|file| file.path == *path),
            };
            if !valid {
                let logs = state.files.iter().find(|file| file.path.extension().is_some_and(|kind| kind == "log"));
                state.opened = logs.or(state.files.first()).map_or(Opened::None, |file| Opened::File(file.path.clone()));
            }
            let live = playing.then(view::live_item);
            let items: Vec<LogItem> = live.into_iter().chain(state.files.iter().map(view::log_item)).collect();
            app.set_logs(view::model(items));
            app.set_logs_folder(s(folder.filter(|dir| dir.is_dir()).map(|folder| folder.to_string_lossy().into_owned()).unwrap_or_default()));
        }
        self.show_log();
    }

    /// Logs, on the last run's own log while the folder still holds it.
    fn open_run_log(&self) {
        self.app().set_page(Page::Logs);
        self.fill_logs();
        {
            let mut state = self.state.borrow_mut();
            let log = state
                .snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.loaded.as_ref().ok())
                .and_then(|loaded| loaded.last.as_ref())
                .map(|last| last.log.clone());
            let Some(log) = log else { return };
            let shown = match &state.opened {
                Opened::File(path) => Some(path.as_path()),
                Opened::None | Opened::Live => None,
            };
            let picked = logs::run_log(shown, &log, &state.files).filter(|picked| Some(*picked) != shown).map(Path::to_path_buf);
            if let Some(path) = picked {
                state.opened = Opened::File(path);
            }
        }
        self.show_log();
    }

    fn show_log(&self) {
        let app = self.app();
        let mut state = self.state.borrow_mut();
        state.log_search.store(true, Ordering::Relaxed);
        app.set_log_status(s(""));
        let query = app.get_log_query().to_string();
        let view = Some((state.opened.clone(), query.clone(), state.level));
        let changed = state.log_view != view;
        if changed {
            // Another log, search or level: the pane drops a selection made in the old text.
            app.set_log_source(app.get_log_source().wrapping_add(1));
            state.log_view = view;
        }
        let level = logs::LEVELS[state.level].1;
        let (item, text) = match &state.opened {
            Opened::None => (LogItem::default(), Some(String::new())),
            Opened::Live => (view::live_item(), Some(logs::shown(state.output.lines(), &query, level))),
            Opened::File(path) => {
                let item = state.files.iter().find(|file| file.path == *path).map(view::log_item);
                if app.get_page() == Page::Logs {
                    let path = path.clone();
                    let flag = Arc::new(AtomicBool::new(false));
                    state.log_search = flag.clone();
                    let filtering = !query.is_empty() || level.is_some();
                    app.set_log_status(s(if filtering { en("Searching log…") } else { en("Reading log…") }));
                    let delay = if filtering { 180 } else { 0 };
                    slint::Timer::single_shot(std::time::Duration::from_millis(delay), move || {
                        if flag.load(Ordering::Relaxed) { return; }
                        std::thread::spawn(move || {
                            let result = logs::search(&path, &query, level, &flag);
                            post(move |app| {
                                if flag.load(Ordering::Relaxed) { return; }
                                let ui = app.app();
                                match result {
                                    Ok((lines, count)) => {
                                        let status = match count {
                                            0 if filtering => en("No matches").to_owned(),
                                            n if filtering && n > lines.len() => worded(
                                                &app.ui,
                                                en("Last {shown} of {count} matches"),
                                                &[("shown", &lines.len().to_string()), ("count", &n.to_string())],
                                            ),
                                            1 if filtering => en("1 match").to_owned(),
                                            n if filtering => worded(&app.ui, en("{count} matches"), &[("count", &n.to_string())]),
                                            _ => String::new(),
                                        };
                                        ui.set_log_text(s(lines.join("\n")));
                                        ui.set_log_status(s(status));
                                    }
                                    Err(error) => {
                                        ui.set_log_text(s(""));
                                        ui.set_log_status(s(worded(&app.ui, en("Couldn’t read log: {error}"), &[("error", &error.to_string())])));
                                    }
                                }
                            });
                        });
                    });
                }
                // Read again, the same view keeps its text until the lines arrive, and with it the pane's scroll.
                (item.unwrap_or_default(), changed.then(String::new))
            }
        };
        app.set_log(item);
        app.set_log_level(state.level as i32);
        if let Some(text) = text {
            app.set_log_text(s(text));
        }
    }

    fn show_output(&self) {
        let app = self.app();
        let page = app.get_page();
        if app.get_setup_open()
            || matches!(page, Page::Setup | Page::Updates | Page::Benchmark)
            || matches!(self.state.borrow().activity, Activity::Benchmarking(BenchmarkMode::Tuning { .. }))
        {
            let state = self.state.borrow();
            app.set_output(s(logs::shown(state.output.lines(), "", None)));
        }
        if page == Page::Logs && self.state.borrow().opened == Opened::Live {
            self.show_log();
        }
    }

    fn fill_benchmarks(&self) {
        if self.app().get_page() != Page::Benchmark { return; }
        let mut state = self.state.borrow_mut();
        if state.history_loading {
            state.history_pending = true;
            return;
        }
        state.history_loading = true;
        self.app().set_reading_history(true);
        std::thread::spawn(|| {
            let rows = benchmark::history(&benchmark::folder());
            post(move |app| {
                let pending = {
                    let mut state = app.state.borrow_mut();
                    state.history_loading = false;
                    std::mem::take(&mut state.history_pending)
                };
                app.show_history(rows);
                if pending { app.fill_benchmarks(); }
            });
        });
    }

    fn show_history(&self, rows: Vec<benchmark::Row>) {
        let app = self.app();
        let dir = benchmark::folder();
        let summary = benchmark::summary(&rows);
        app.set_benchmark_summary(summary.map_or_else(BenchmarkSummary::default, |((fps, low, when, setup), (best, best_when))| BenchmarkSummary {
            shown: true,
            fps: s(format!("{fps:.1}")),
            low: s(low.map_or_else(String::new, |low| format!("{low:.1}"))),
            when: s(when),
            setup: s(setup),
            best: s(format!("{best:.1}")),
            best_when: s(best_when),
        }));
        let runs = rows.into_iter().map(|row| BenchmarkRunItem {
            preset: s(row.setup()),
            id: s(row.id),
            name: s(row.name),
            when: s(row.when),
            output: s(row.output),
            fps: s(row.fps.map_or_else(String::new, |fps| format!("{fps:.1}"))),
            low: s(row.low.map_or_else(String::new, |low| format!("{low:.1}"))),
            shown: s(row.shown.map_or_else(String::new, |shown| format!("{shown:.1}"))),
            delta: s(row.delta.map_or_else(String::new, |delta| format!("{delta:+.1}%"))),
            baseline: s(row.baseline),
            problem: s(row.problem),
            instrumented: row.instrumented,
            replay: row.replay,
        }).collect();
        app.set_reading_history(false);
        app.set_benchmark_folder(if dir.is_dir() { s(dir.to_string_lossy()) } else { s("") });
        app.set_benchmark_runs(view::model(runs));
    }

    /// Opens one export on the details page. A file that cannot be read is reported on the page.
    fn show_details(&self, run_id: &str, offscreen: bool) {
        self.reset_replay();
        let app = self.app();
        app.set_page(Page::Details);
        app.set_benchmark_detail_id(s(run_id));
        app.set_benchmark_detail_error(s(""));
        app.set_benchmark_detail_name(s(benchmark::names(&benchmark::folder()).remove(run_id).unwrap_or_default()));
        let path = benchmark::export_path(&benchmark::folder(), run_id);
        let meta = std::fs::metadata(&path).and_then(|data| data.modified()).map(benchmark::when).unwrap_or_default();
        app.set_benchmark_detail_meta(s(meta));
        app.set_benchmark_detail_scenes(view::model(Vec::new()));
        app.set_benchmark_detail_work(Default::default());
        let mut report = match details::read(&path) {
            Ok(report) => report,
            Err(error) => {
                app.set_benchmark_detail_fps(view::model(Vec::new()));
                app.set_benchmark_detail_frames(view::model(Vec::new()));
                app.set_benchmark_detail_bands(view::model(Vec::new()));
                app.set_benchmark_detail_graph_note(s(""));
                app.set_benchmark_detail_graph_max(s(""));
                app.set_benchmark_detail_system(view::model(Vec::new()));
                app.set_benchmark_detail_settings(view::model(Vec::new()));
                app.set_benchmark_detail_error(s(error));
                return;
            }
        };
        let fps = |label: &str, value: Option<f64>, hero: bool| RunStat {
            label: s(label),
            value: s(fps_value(value)),
            hero,
        };
        let frame = |label: &str, value: Option<f64>| RunFact {
            label: s(label),
            value: s(frame_value(value)),
        };
        let measurements = report.measurements;
        let rush = report.rush_hour.as_ref();
        let median = rush.and_then(|r| r.total.median_fps);
        app.set_benchmark_detail_fps(view::model(vec![
            fps(en("Median FPS"), median, true),
            fps(en("Average FPS"), measurements.mean_fps, median.is_none()),
            fps(en("With frame gen"), report.shown_fps, false),
            fps(en("1% low FPS"), measurements.low_1_percent_fps, false),
            fps(en("Fastest 1% FPS"), measurements.fastest_1_percent_fps.filter(|_| rush.is_none()), false),
            fps(en("0.1% low FPS"), measurements.low_0_1_percent_fps, false),
            fps(en("Min FPS"), measurements.min_fps, false),
        ].into_iter().filter(|stat| stat.value != details::NOT_RECORDED).collect()));
        let mut times = vec![
            frame(en("P5 frame time"), measurements.p5_frame_ms),
            frame(en("P50 frame time"), measurements.p50_frame_ms),
            frame(en("P95 frame time"), measurements.p95_frame_ms),
            frame(en("P99 frame time"), measurements.p99_frame_ms),
            frame(en("Max frame time"), measurements.max_frame_ms),
        ];
        if let Some(rush) = rush {
            let scene = |item: &pengvin_core::measurement::rush_hour::Slice| RunScene {
                name: s(&item.name),
                time: s(format!("{}–{}", item.start_s, item.end_s)),
                median: s(fps_value(item.median_fps)),
                low: s(fps_value(item.low_1_percent_fps)),
                peak: s(frame_value(item.worst_frame_ms)),
                stalls: s(item.over_50_ms.to_string()),
            };
            app.set_benchmark_detail_scenes(view::model(rush.scenes.iter().map(scene).collect()));
            times.push(frame(en("Sim to present"), rush.total.sim_to_present_p50_ms));
            for (key, count) in [(en("Over 50 ms"), rush.total.over_50_ms), (en("Over 100 ms"), rush.total.over_100_ms)] {
                times.push(RunFact { label: s(key), value: s(count.to_string()) });
            }
            if let Some(bytes) = rush.peak_vram_bytes {
                report.system.push(details::Fact { label: en("Peak VRAM"), value: format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64) });
            }
        }
        app.set_benchmark_detail_frames(view::model(times.into_iter().filter(|fact| fact.value != details::NOT_RECORDED).collect()));
        app.set_benchmark_detail_bands(view::model(
            report
                .graph
                .bands
                .iter()
                .map(|band| FrameBand {
                    x: band.x as f32,
                    mean: band.mean as f32,
                    low: band.low as f32,
                    high: band.high as f32,
                    peak: band.peak as f32,
                })
                .collect(),
        ));
        app.set_benchmark_detail_graph_note(s(report.graph.duration_s.map_or_else(String::new, |seconds| format!("{seconds:.1} s"))));
        app.set_benchmark_detail_peak(s(frame_value(measurements.max_frame_ms)));
        app.set_benchmark_detail_graph_max(s(if report.graph.bands.is_empty() {
            String::new()
        } else {
            format!("{:.1} ms", report.graph.max_ms)
        }));
        let facts = |facts: Vec<details::Fact>| {
            view::model(
                facts
                    .into_iter()
                    .filter(|fact| fact.value != details::NOT_RECORDED)
                    .map(|fact| RunFact {
                        label: s(fact.label),
                        value: s(fact.value),
                    })
                    .collect(),
            )
        };
        app.set_benchmark_detail_work(facts(report.work));
        app.set_benchmark_detail_system(facts(report.system));
        app.set_benchmark_detail_settings(facts(report.settings));
        let folder = crate::frame_work::folder(run_id);
        if folder.is_dir() {
            self.open_replay(folder, offscreen);
        }
    }

    fn export_benchmark(&self, run_id: &str) {
        let source = benchmark::export_path(&benchmark::folder(), run_id);
        let Some(destination) = pengvin_gui::pick_save_file(
            &worded(&self.ui, en("Export JSON"), &[]),
            &format!("{run_id}.json"),
        ) else {
            return;
        };
        match benchmark::copy_export(&source, &destination) {
            Ok(()) => self.success(worded(&self.ui, en("Report saved to {path}"), &[("path", &short(&destination))])),
            Err(error) => self.app().set_message(s(worded(&self.ui, en("Couldn't export report: {error}"), &[("error", &error.to_string())]))),
        }
    }

    /// Names the run the details page shows. The field takes back what was kept, so it shows the name as it reads in
    /// the list, or the one it had before when the name could not be saved.
    fn rename_benchmark(&self, run_id: &str, text: &str) {
        let app = self.app();
        match benchmark::name_run(&benchmark::folder(), run_id, text) {
            Ok(name) => {
                if app.get_benchmark_detail_id() == run_id {
                    app.set_benchmark_detail_name(s(name.unwrap_or_default()));
                }
                // The row changes where it is, so a draft open on another row survives.
                let runs = app.get_benchmark_runs();
                for at in 0..runs.row_count() {
                    if let Some(mut row) = runs.row_data(at).filter(|row| row.id == run_id) {
                        row.name = s(benchmark::names(&benchmark::folder()).remove(run_id).unwrap_or_default());
                        runs.set_row_data(at, row);
                    }
                }
            }
            Err(error) => {
                tracing::warn!(%error, run_id, "the run name was not saved");
                app.set_message(s(en("Couldn't save the name")));
            }
        }
    }

    /// Deleting a run asks first on the confirm banner, since the removed export cannot be recovered.
    fn ask_delete_benchmark(&self, run_id: &str) {
        self.ask_delete_benchmark_in(&benchmark::folder(), run_id);
    }

    fn ask_delete_benchmark_in(&self, dir: &Path, run_id: &str) {
        if !benchmark::run_id_shaped(run_id) {
            return;
        }
        let name = benchmark::names(dir).remove(run_id);
        let question = if let Some(name) = name.filter(|name| !name.is_empty()) {
            worded(&self.ui, en("Delete “{name}” permanently?"), &[("name", &name)])
        } else {
            let path = benchmark::export_path(dir, run_id);
            let when = std::fs::metadata(&path)
                .and_then(|data| data.modified())
                .map(benchmark::when)
                .unwrap_or_default();
            if when.is_empty() {
                en("Delete this benchmark run permanently?").to_owned()
            } else {
                worded(&self.ui, en("Delete the benchmark run from {date} permanently?"), &[("date", &when)])
            }
        };
        self.state.borrow_mut().confirming =
            Some(Confirmation::DeleteBenchmark(dir.to_path_buf(), run_id.to_owned()));
        self.app().set_confirm_action(s(en("Delete")));
        self.app().set_confirm(s(question));
    }

    fn delete_benchmark_in(&self, dir: &Path, run_id: &str) {
        let app = self.app();
        let viewing = app.get_page() == Page::Details && app.get_benchmark_detail_id().as_str() == run_id;
        if viewing {
            self.reset_replay();
        }
        match benchmark::delete_export(dir, run_id) {
            Ok(()) => {
                if viewing {
                    app.set_page(Page::Benchmark);
                }
                self.success(en("Benchmark run deleted").into());
            }
            Err(error) => {
                if viewing && !benchmark::export_path(dir, run_id).exists() {
                    app.set_page(Page::Benchmark);
                }
                app.set_message(s(worded(&self.ui, en("Couldn’t delete the run: {error}"), &[("error", &error.to_string())])));
            }
        }
        self.fill_benchmarks();
    }

    fn back_to_benchmark(&self) {
        self.reset_replay();
        self.app().set_page(Page::Benchmark);
        self.fill_benchmarks();
    }

    fn fill_notices(&self) {
        let app = self.app();
        let state = self.state.borrow();
        app.set_notify_updates(state.notices.enabled);
        app.set_auto_update(state.preferences.auto_update());
        app.set_unstable_updates(state.notices.channel == Channel::Unstable);
        let (commit, notes) = match &state.notices.check {
            Check::Available(offer) if !app.get_restart_offered() && state.activity != Activity::Updating => {
                (offer.commit.as_str(), offer.notes.as_str())
            }
            _ => ("", ""),
        };
        app.set_update_offer(s(commit));
        app.set_update_notes(s(notes));
        app.set_checking(state.notices.check == Check::Checking);
        app.set_up_to_date(state.notices.check == Check::Current);
        app.set_check_error(s(match &state.notices.check {
            Check::Failed(why) => why,
            _ => "",
        }));
    }

    fn show_activity(&self) {
        let app = self.app();
        let activity = self.state.borrow().activity;
        self.state.borrow_mut().shaders.reset(&app, false);
        let (shown, job, name) = match activity {
            Activity::Idle => (Shown::Idle, "", app.get_output_name().to_string()),
            Activity::Playing => (Shown::Playing, en("Starting…"), "pengvin run".to_owned()),
            Activity::SettingUp(step) => (Shown::SettingUp, en("Installing…"), format!("pengvin setup {}", step.name())),
            Activity::Removing(step) => (Shown::SettingUp, en("Removing…"), format!("pengvin setup --remove {}", step.name())),
            Activity::Updating => (Shown::Updating, en("Syncing with Radicle"), "pengvin update".to_owned()),
            Activity::Benchmarking(_) => (Shown::Benchmarking, en("Starting benchmark…"), "pengvin benchmark".to_owned()),
        };
        app.set_stopping(false);
        app.set_force_available(false);
        app.set_activity(shown);
        app.set_job(s(job));
        self.state.borrow_mut().stage = job.to_owned();
        app.set_job_progress(0.0);
        app.set_output_name(s(name));
    }

    fn check_updates(&self, mode: CheckMode) {
        let (channel, source, check_id) = {
            let mut state = self.state.borrow_mut();
            if (mode == CheckMode::Notify && !state.notices.enabled)
                || state.activity == Activity::Updating
                || state.notices.check == Check::Checking
                || !install::runs_installed()
            {
                return;
            }
            state.notices.check = Check::Checking;
            self.app().set_previous_builds(Default::default());
            self.app().set_installed_notes(s(""));
            self.app().set_update_message(s(""));
            self.app().set_update_error(s(""));
            state.notices.check_id += 1;
            (state.notices.channel, state.preferences.update_source().clone(), state.notices.check_id)
        };
        self.fill_notices();
        std::thread::spawn(move || {
            let (found, refreshed, fallback_error) =
                check_available(mode, |refresh| install::available(channel, &source, refresh));
            if let Some(failure) = fallback_error {
                eprintln!("pengvin: {failure}");
            }
            post(move |app| {
                let mut state = app.state.borrow_mut();
                if state.notices.check != Check::Checking || state.notices.check_id != check_id {
                    return;
                }
                state.notices.check = match found {
                    Ok(releases) => {
                        let builds = releases
                            .previous
                            .into_iter()
                            .map(|build| pengvin_gui::PreviousBuild {
                                id: s(&build.commit),
                                short: s(install::short(&build.commit)),
                                date: s(build.date),
                                subject: s(build.subject),
                                notes: s(build.notes),
                            })
                            .collect();
                        app.app().set_previous_builds(view::model(builds));
                        app.app().set_installed_notes(s(releases.installed_notes));
                        releases.offer.map_or(Check::Current, Check::Available)
                    }
                    Err(failure) => {
                        eprintln!("pengvin: {failure}");
                        let reason = failure.message().lines().next_back().unwrap_or(en("No release information received."));
                        Check::Failed(crate::logging::line(reason).text)
                    }
                };
                drop(state);
                app.fill_notices();
                if refreshed
                    && app.auto_update_ready(mode)
                    && install::runs_installed()
                {
                    app.start(Activity::Updating);
                }
            });
        });
    }

    fn auto_update_ready(&self, mode: CheckMode) -> bool {
        let state = self.state.borrow();
        let app = self.app();
        let Check::Available(offer) = &state.notices.check else {
            return false;
        };
        mode == CheckMode::AutoUpdate
            && offer.installed_in_history
            && !state.closing
            && state.pending_quick.is_empty()
            && state.confirming.is_none()
            && app.get_free()
            && !app.get_restart_offered()
            && !app.get_bindings_dirty()
            && app.get_confirm().is_empty()
            && !app.get_achievements_reset_confirm()
            && !app.get_adding_to_steam()
            && !app.get_priority_asking()
            && !app.get_driver_asking()
            && !self.ui.get_modal_open()
            && state.preferences.still_auto_updating(state.notices.channel, &state.notices.source, &offer.commit)
            && !run::session::run_locked(&pengvin_core::paths::state_home())
    }

    fn record_restart_failure(&self, channel: Channel, source: &install::UpdateSource, commit: String) {
        let mut state = self.state.borrow_mut();
        if state.preferences.auto_update()
            && let Err(failure) = state.preferences.record_auto_update_failure(channel, source, commit)
        {
            tracing::warn!(why = %failure.message(), "auto-update failure state not saved");
        }
    }

    fn start(&self, activity: Activity) {
        self.start_job(activity, None, Vec::new(), None);
    }

    fn start_job(&self, activity: Activity, restore: Option<String>, flags: Vec<settings::Flag>, model: Option<PathBuf>) {
        if !self.flush_quick(false) { return; }
        let (profile, gpu, config, offered) = {
            let mut state = self.state.borrow_mut();
            if !self.app().get_free() || state.activity != Activity::Idle || self.app().get_restart_offered() && activity == Activity::Updating {
                return;
            }
            state.activity = activity;
            let offered = if activity == Activity::Updating {
                let offered = match &state.notices.check {
                    Check::Available(offer) if restore.is_none() => Some(offer.commit.clone()),
                    _ => None,
                };
                state.notices.check = Check::Idle;
                offered
            } else {
                None
            };
            state.job_id += 1;
            // Watch from the UI thread before the Cancel affordance appears, so a click that lands
            // before the work starts is still one this activity honours. Nested watches (the
            // worker's, and the one a session takes) keep it pending.
            state.watch = Some(child::watch());
            state.benchmark_report = None;
            state.benchmark_measured = false;
            state.output.clear();
            state.progress = 0.0;
            state.failed = None;
            if activity == Activity::Playing {
                state.opened = Opened::Live;
            }
            (state.profile.clone(), Self::picked_gpu(&state), state.config.clone(), offered)
        };
        let experiments = self.experiments.borrow().clone();
        if activity == Activity::Playing
            && let Some((vendor, device)) = gpu
            && let Err(error) = self.state.borrow_mut().preferences.set_gpu(format!("{vendor:04x}:{device:04x}"))
        {
            self.app().set_message(s(error.message()));
        }
        let app = self.app();
        app.set_message(s(""));
        if activity == Activity::Updating {
            app.set_previous_builds(Default::default());
            app.set_installed_notes(s(""));
            self.start_update(restore.as_deref());
        }
        app.set_output(s(""));
        // A new job's output: the panes drop a selection made in the last one's.
        app.set_output_source(app.get_output_source().wrapping_add(1));
        self.show_activity();
        self.fill_notices();
        self.fill_quick_monitors();
        self.fill_steps();
        self.fill_logs();
        let reporter = reporter(&self.feed);
        match activity {
            Activity::Idle => {}
            Activity::Playing => work(move || {
                if let Some(session) = &experiments { session.stop_for_play(); }
                let _ = run::play(Asked { file: config, profile, flags }, gpu, &reporter);
                if let Some(session) = &experiments { session.resume(); }
                Done::Played
            }),
            Activity::SettingUp(step) => {
                app.set_checks_open(false);
                app.set_setup_open(true);
                work(move || {
                    let _watch = child::watch();
                    let result = setup_asked(config, profile, gpu)
                        .and_then(|asked| asked.resolve())
                        .and_then(|resolved| setup::install(&resolved, &[step], model.as_deref(), "pengvin gui", &reporter));
                    Done::SetUp(step, result)
                });
            }
            Activity::Removing(step) => {
                app.set_checks_open(false);
                app.set_setup_open(true);
                work(move || {
                    let _watch = child::watch();
                    let result = setup_asked(config, profile, gpu)
                        .and_then(|asked| asked.resolve())
                        .and_then(|resolved| setup::remove(&resolved, &[step], "pengvin gui", &reporter));
                    Done::Removed(step, result)
                });
            }
            Activity::Updating => {
                app.set_page(Page::Updates);
                let (channel, source, clean_builds) = {
                    let state = self.state.borrow();
                    (state.notices.channel, state.preferences.update_source().clone(), state.preferences.clean_builds())
                };
                work(move || {
                    let _watch = child::watch();
                    Done::Updated {
                        result: install::update(&reporter, channel, &source, restore.as_deref(), clean_builds),
                        restoring: restore.is_some(),
                        channel,
                        source,
                        offered,
                    }
                });
            }
            Activity::Benchmarking(mode) => {
                app.set_benchmark_status(s(en("Starting benchmark…")));
                let allow_fg = app.get_benchmark_frame_generation();
                let tuning = match mode {
                    BenchmarkMode::Tuning { full, automatic } => {
                        Some(self.tuning_job(full, automatic))
                    }
                    _ => {
                        app.set_page(Page::Benchmark);
                        None
                    }
                };
                work(move || {
                    if let Some(session) = &experiments { session.stop_for_play(); }
                    let done = match tuning {
                        Some(job) => Done::Tuned(Box::new(job.run(&reporter))),
                        None => Done::Benchmarked(benchmark::run(
                            config.as_deref(),
                            profile.as_deref(),
                            mode,
                            allow_fg,
                            &reporter,
                        )),
                    };
                    if let Some(session) = &experiments { session.resume(); }
                    done
                });
            }
        }
    }

    fn drain(&self) {
        self.feed.pending.store(false, Ordering::SeqCst);
        let said = std::mem::take(&mut *self.feed.said.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        if said.is_empty() {
            return;
        }
        let mut stepped = false;
        {
            let app = self.app();
            let mut state = self.state.borrow_mut();
            for said in said {
                match said {
                    Said::Output(bytes) if state.activity == Activity::Updating => {
                        state.output.filtered(&bytes, |line| updates::keep_line(&app, line));
                    }
                    Said::Output(bytes) => state.output.bytes(&bytes),
                    Said::Progress { stage, name, rest } => {
                        app.set_job(s(worded(&self.ui, &stage, &[("name", &name)]) + &rest));
                        state.stage = stage.replacen("{name}", &name, 1) + &rest;
                        stepped = true;
                    }
                    Said::Installing { stage, name } => {
                        let line = stage.replacen("{name}", &name, 1);
                        state.output.line(&line);
                        state.stage = line;
                        let shown = worded(&self.ui, &stage, &[("name", &name)]);
                        app.set_job(s(&shown));
                        if matches!(state.activity, Activity::Playing | Activity::Benchmarking(_)) {
                            app.set_shader_stage(s(shown));
                        }
                        stepped = true;
                    }
                    Said::Event(Event::Started { run, log, .. }) => {
                        state.output.line(&format!("run {run}, log {}", short(&log)));
                    }
                    Said::Event(Event::SessionStarted { session_id, log, .. }) => {
                        state.output.line(&format!("benchmark session {session_id}, log {}", short(&log)));
                        app.set_benchmark_status(s(en("Starting benchmark…")));
                    }
                    Said::Event(Event::BenchmarkStarted { run }) => {
                        state.output.line(&format!("benchmark {run} started"));
                        app.set_benchmark_status(s(match state.activity {
                            Activity::Benchmarking(BenchmarkMode::Record { .. }) => en("Recording Rush hour…"),
                            _ => en("Benchmark running"),
                        }));
                    }
                    Said::Event(Event::BenchmarkEnded {
                        run, status, path, measured, ..
                    }) => {
                        if matches!(
                            state.activity,
                            Activity::Benchmarking(BenchmarkMode::Tuning { .. })
                        ) {
                            state.output.line(&format!("Graphics test {run}: {status}"));
                            continue;
                        }
                        let export = path
                            .as_ref()
                            .map_or_else(String::new, |path| format!(", export {}", short(path)));
                        state.output.line(&format!("benchmark {run}: {status}{export}"));
                        state.benchmark_report = path.map(|_| run);
                        state.benchmark_measured = measured;
                        if state.benchmark_report.is_some() {
                            app.set_benchmark_status(s(report_saved(measured)));
                        }
                    }
                    Said::Event(Event::Note { text }) => state.output.line(&text),
                    Said::Event(Event::Phase { phase, state: stage, code }) => {
                        if (phase, stage) == (Phase::Title, Stage::Started) {
                            pengvin_gui::controller::title_running(true);
                        }
                        if (phase, stage) == (Phase::Shaders, Stage::Finished) && !app.get_stopping() {
                            state.shaders.finish(&app, code.is_some_and(|c| c != 0));
                        }
                        state.shaders.reset(&app, (phase, stage) == (Phase::Shaders, Stage::Started));
                        let message = match (phase, stage) {
                            (Phase::Shaders, Stage::Started) => en("Checking shader cache…"),
                            (Phase::Shaders, Stage::Finished) => en("Launching…"),
                            (Phase::Title, Stage::Started) => en("Playing"),
                            (Phase::Warmup, Stage::Started) => en("Warming up…"),
                            (Phase::Measured, Stage::Started) => en("Measuring…"),
                            (Phase::Cooldown, Stage::Started) => en("Cooling down…"),
                            (_, Stage::Finished) => en("Finishing…"),
                        };
                        app.set_job(s(message));
                        if matches!(state.activity, Activity::Benchmarking(_)) {
                            app.set_benchmark_status(s(message));
                        }
                        app.set_job_progress(0.0);
                    }
                    Said::Event(Event::Shaders(progress)) => {
                        state.shaders.show(&app, progress);
                    }
                    Said::Event(Event::Building { done, total, .. }) => {
                        state.progress = done as f32 / total.max(1) as f32;
                        app.set_job_progress(state.progress);
                        stepped = true;
                    }
                    Said::Event(Event::Bench(benched)) => state.output.line(&benched.to_string()),
                    Said::Event(Event::Scene(scened)) => state.output.line(&scened.to_string()),
                    Said::Event(Event::Ended { code, outcome, record, cause, .. }) => {
                        let outcome = pengvin_core::config::name(&outcome);
                        state.output.line(&format!("ended: {outcome} (exit {code}), record {}", short(&record)));
                        if let Some(cause) = cause {
                            state.output.line(&cause.said());
                            if let crate::run::record::Cause::Display(_)
                                | crate::run::record::Cause::TitleFile { .. }
                                | crate::run::record::Cause::MapLimit { .. }
                                | crate::run::record::Cause::NeedsRestart = cause
                            {
                                app.set_message(s(cause.message()));
                            }
                        }
                    }
                    Said::Event(Event::Refused { kind, message, .. }) => {
                        state.output.line(&format!("pengvin: {message}"));
                        let loaded = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok());
                        let rebuild = loaded.and_then(|loaded| view::rebuild_refusal(loaded, kind, &message));
                        app.set_message(s(match kind {
                            "game" => en("Title files missing"),
                            "driver" => loaded.and_then(view::driver_refusal).unwrap_or(en("Vulkan driver unavailable")),
                            "requirement" => message.lines().next().unwrap_or(&message),
                            "build" => rebuild.as_deref().unwrap_or(en("Build failed")),
                            "fetch" => rebuild.as_deref().unwrap_or(en("Download failed")),
                            _ => &message,
                        }));
                    }
                }
            }
        }
        if stepped {
            self.fill_quick_monitors();
            self.fill_steps();
        }
        self.show_output();
    }

    fn finished(&self, done: Done, stopped: bool, signalled: bool) {
        self.drain();
        let app = self.app();
        let replay = {
            let state = self.state.borrow();
            (matches!(state.activity, Activity::Benchmarking(BenchmarkMode::Record { .. }))
                && matches!(&done, Done::Benchmarked(Ok(code)) if *code == ExitCode::SUCCESS)
                && !stopped && !state.closing && app.get_page() == Page::Benchmark)
                .then(|| state.benchmark_report.clone()).flatten()
        };
        let mut restart = matches!(&done, Done::Updated { result: Ok(Updated::To(_)), .. }) && !stopped;
        let recorded = matches!(&done, Done::Played | Done::Benchmarked(_))
            || matches!(&done, Done::Panicked) && self.state.borrow().activity == Activity::Playing;
        let closing = {
            let mut state = self.state.borrow_mut();
            self.update_timer.stop();
            // Cancellation and failures can skip the title's Finished event.
            if matches!(state.activity, Activity::Playing | Activity::Benchmarking(_)) {
                pengvin_gui::controller::title_running(false);
            }
            state.activity = Activity::Idle;
            state.watch = None;
            state.progress = 0.0;
            match done {
                Done::Played => {}
                Done::SetUp(step, Ok(())) => {
                    state.neural = None;
                    self.desk.borrow_mut().mended(Some(step));
                }
                Done::Removed(step, Ok(())) => {
                    if step == Step::Dlssnr {
                        state.neural = None;
                    }
                    self.desk.borrow_mut().mended(Some(step));
                    if state.failed.as_ref().is_some_and(|(failed, _, _)| *failed == step) {
                        state.failed = None;
                    }
                }
                Done::Removed(step, Err(failure)) => {
                    state.output.line(&format!("pengvin: {failure}"));
                    state.failed = Some((step, FailedAction::Remove, failure));
                }
                Done::SetUp(_, Err(_)) if stopped => state.output.line("cancelled"),
                Done::SetUp(step, Err(failure)) => {
                    let trouble = reports::Trouble::new(
                        Some(step),
                        &state.stage,
                        "",
                        &failure,
                        &state.output,
                    );
                    self.desk.borrow_mut().failed(trouble);
                    state.output.line(&format!("pengvin: {failure}"));
                    state.failed = Some((step, FailedAction::Setup, failure));
                }
                Done::Updated { result: Ok(updated), restoring, .. } => {
                    self.desk.borrow_mut().mended(None);
                    state.notices.check = Check::Current;
                    app.set_has_install(true);
                    app.set_has_shortcut(install::has_shortcut());
                    app.set_restart_offered(!install::runs_installed());
                    // Also when the build stayed: a switch onto the build already installed changes its channel.
                    app.set_on_unstable(install::installed().is_some_and(|installed| installed.channel == Channel::Unstable));
                    if let Updated::To(commit) = updated {
                        app.set_installed(s(commit));
                        app.set_update_message(s(en("Update installed")));
                    }
                    // Keep the next launch from immediately undoing the rollback.
                    if restoring && state.preferences.auto_update() {
                        if let Err(failure) = state.preferences.set_auto_update(false) {
                            restart = false;
                            app.set_update_error(s(failure.message()));
                        }
                    } else if !restoring
                        && let Err(failure) = state.preferences.clear_auto_update_failure()
                    {
                        tracing::warn!(why = %failure.message(), "auto-update failure state not cleared");
                    }
                }
                Done::Updated { result: Err(_), .. } if stopped => app.set_update_message(s(en("Update cancelled"))),
                Done::Updated { result: Err(failure), restoring, channel, source, offered } => {
                    if !restoring
                        && !matches!(failure, Failure::Locked(_))
                        && state.preferences.auto_update()
                        && let Some(commit) = offered
                        && let Err(save_error) = state.preferences.record_auto_update_failure(channel, &source, commit)
                    {
                        tracing::warn!(why = %save_error.message(), "auto-update failure state not saved");
                    }
                    let target = app.get_update_progress().target;
                    let trouble = reports::Trouble::new(
                        None,
                        &app.get_job(),
                        &target,
                        &failure,
                        &state.output,
                    );
                    self.desk.borrow_mut().failed(trouble);
                    updates::failure(&app, &state.output, &failure);
                    state.output.line(&format!("pengvin: {failure}"));
                }
                Done::Tuned(outcome) => self.finish_tuning(*outcome, stopped),
                Done::Benchmarked(Ok(code)) => {
                    app.set_benchmark_status(s(if code == ExitCode::from(130) {
                        en("Benchmark cancelled")
                    } else if state.benchmark_report.is_some() {
                        report_saved(state.benchmark_measured)
                    } else if code == ExitCode::SUCCESS {
                        en("Benchmark finished")
                    } else {
                        en("No report saved")
                    }));
                }
                Done::Benchmarked(Err(error)) => {
                    state.output.line(&format!("pengvin: {error}"));
                    app.set_benchmark_status(s(error));
                }
                Done::Panicked => app.set_message(s(en("An unexpected error occurred."))),
            }
            state.closing || signalled
        };
        let saved = self.flush_quick(false);
        self.show_activity();
        self.fill_notices();
        self.show_output();
        self.fill_quick_monitors();
        self.fill_steps();
        if let Some(id) = replay { self.show_details(&id, false); } else { self.fill_benchmarks(); }
        self.show_draft();
        if app.get_page() == Page::Captures && !closing { self.fill_captures(false); }
        if closing && (saved || signalled) {
            if recorded {
                crate::diagnostics::deliver_after_exit();
            }
            let _ = slint::quit_event_loop();
            return;
        }
        if closing {
            self.state.borrow_mut().closing = false;
            self.ask_discard();
            let _ = self.ui.show();
        } else {
            if saved && restart && app.get_restart_offered() {
                self.restart();
            }
            self.refresh();
        }
        if recorded {
            self.read_diagnostics(true);
        }
    }

    fn window_event(&self, event: &winit::event::WindowEvent) {
        if matches!(event, winit::event::WindowEvent::Focused(true)) && self.state.borrow().pending_quick.is_empty() {
            self.refresh();
        }
    }

    /// The `title.console` value the settings spell `wanted` with.
    fn console_value(snapshot: &Snapshot, wanted: &str) -> Option<toml::Value> {
        snapshot.entry("title.console").and_then(|entry| match &entry.shape {
            pengvin_core::config::Shape::Choice { options, .. } => options
                .iter()
                .find(|option| option.value.as_str().is_some_and(|v| v.eq_ignore_ascii_case(wanted)))
                .map(|option| option.value.clone()),
            _ => None,
        })
    }

    fn queue_quick_write(self: &Rc<Self>, key: &'static str, value: Option<toml::Value>) {
        if self.state.borrow().editable().is_none() { return; }
        self.cancel_confirm();
        let token = {
            let mut state = self.state.borrow_mut();
            state.pending_quick.insert(key, value);
            state.quick_write_token += 1;
            state.quick_write_token
        };
        let weak = Rc::downgrade(self);
        slint::Timer::single_shot(std::time::Duration::from_secs(5), move || {
            if let Some(app) = weak.upgrade() && app.state.borrow().quick_write_token == token {
                app.flush_quick(true);
            }
        });
    }

    fn flush_quick(&self, refresh_after: bool) -> bool {
        if let Err(failure) = self.write_quick(refresh_after) {
            self.app().set_message(s(failure.message()));
            return false;
        }
        self.state.borrow().pending_quick.is_empty()
    }

    fn save(&self, file: &Path, changes: &[(&str, Option<&toml::Value>)]) -> Result<(), Failure> {
        let mut state = self.state.borrow_mut();
        if state.pending_quick.is_empty() {
            return settings::write_all(file, state.profile.as_deref(), changes);
        }
        let mut edits = state.quick_edits();
        edits.extend_from_slice(changes);
        settings::write_all(file, state.profile.as_deref(), &edits)?;
        state.quick_write_token += 1;
        state.pending_quick.clear();
        if matches!(state.confirming, Some(Confirmation::Discard(_))) {
            drop(state);
            self.cancel_confirm();
        }
        Ok(())
    }

    fn write_quick(&self, refresh_after: bool) -> Result<(), Failure> {
        let file = {
            let state = self.state.borrow();
            if state.pending_quick.is_empty() { return Ok(()); }
            let Some(snapshot) = state.editable() else { return Ok(()) };
            snapshot.file()
        };
        self.save(&file, &[])?;
        self.app().set_message(s(""));
        if refresh_after {
            self.refresh_experiments();
            self.refresh();
        }
        Ok(())
    }

    fn write(&self, key: &str, value: Option<&toml::Value>) {
        let file = self.state.borrow().editable().map(Snapshot::file);
        let Some(file) = file else {
            self.bump_settings_reset();
            return;
        };
        self.wrote(self.save(&file, &[(key, value)]));
    }

    /// Whether `key` is the only ray-traced part still on.
    fn last_ray_traced_part(&self, key: &str) -> bool {
        let state = self.state.borrow();
        let Some(loaded) = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()) else { return false };
        let display = &loaded.resolved.settings.display;
        let parts = [
            ("display.ray_traced_reflections", display.ray_traced_reflections),
            ("display.ray_traced_lighting", display.ray_traced_lighting),
            ("display.ray_traced_shadows", display.ray_traced_shadows),
        ];
        parts.iter().any(|(part, _)| *part == key) && !parts.iter().any(|(part, on)| *part != key && *on)
    }

    /// A preset pick sets every graphics setting: it waits for Apply under a question naming that.
    fn ask_preset(&self, preset: Preset) {
        let label = graphics_ui::preset_label(preset);
        let fill = graphics_ui::preset_fill(preset);
        let language = self.ui.global::<Locale>().get_language();
        let question = worded(
            &self.ui,
            en("Replace all {count} graphics settings with the {preset} preset?"),
            &[("count", &(fill.len() - 1).to_string()), ("preset", &locale::lookup(&language, &label))],
        );
        let profile = self.state.borrow().profile.clone();
        self.state.borrow_mut().confirming = Some(Confirmation::Preset(profile, fill));
        self.app().set_confirm_action(s(en("Apply")));
        self.app().set_confirm(s(question));
    }

    fn ask_discard(&self) {
        let token = self.state.borrow().quick_write_token;
        self.state.borrow_mut().confirming = Some(Confirmation::Discard(token));
        self.app().set_message(s(""));
        self.app().set_confirm_action(s(en("Close without saving")));
        self.app().set_confirm(s(en("Quick settings couldn’t be saved.")));
    }

    fn accept_confirm(&self) {
        let fill = self.state.borrow_mut().confirming.take();
        self.app().set_confirm(s(""));
        let (profile, fill) = match fill {
            None => return,
            Some(Confirmation::Preset(profile, fill)) => (profile, fill),
            Some(Confirmation::Discard(token)) => {
                let mut state = self.state.borrow_mut();
                if state.quick_write_token == token && state.activity == Activity::Idle {
                    state.pending_quick.clear();
                    drop(state);
                    self.close_experiments();
                    self.close_browser();
                    let _ = slint::quit_event_loop();
                }
                return;
            }
            Some(Confirmation::DeleteBenchmark(dir, run_id)) => {
                self.delete_benchmark_in(&dir, &run_id);
                return;
            }
        };
        let file = {
            let state = self.state.borrow();
            let Some(snapshot) = state.editable().filter(|s| s.profile == profile) else {
                drop(state);
                self.app().set_message(s(en("Preset not applied. Reopen the profile and try again.")));
                // No write occurred: bump settings_reset so SettingRow clears its optimistic state.
                self.bump_settings_reset();
                return;
            };
            snapshot.file()
        };
        let changes: Vec<(&str, Option<&toml::Value>)> = fill.iter().map(|(key, value)| (*key, Some(value))).collect();
        self.wrote(self.save(&file, &changes));
    }

    /// The open profile as config.toml holds it now, with the quick settings picked a moment ago, the ones a busy
    /// launcher has not written yet too.
    fn profile_now(&self) -> Result<settings::Resolved, Failure> {
        self.write_quick(true)?;
        let state = self.state.borrow();
        settings::preview(state.config.as_deref(), state.profile.as_deref(), &state.quick_edits())
    }

    fn cancel_confirm(&self) {
        self.state.borrow_mut().confirming = None;
        self.app().set_confirm(s(""));
        // Bump settings_reset so SettingRow clears its flipped/pick state (no write occurred).
        self.bump_settings_reset();
    }

    /// Bump the settings_reset counter so SettingRow clears its optimistic flipped/pick state.
    fn bump_settings_reset(&self) {
        let reset = {
            let mut state = self.state.borrow_mut();
            state.settings_reset += 1;
            state.settings_reset
        };
        self.app().set_settings_reset(reset as i32);
    }

    fn reset_group(&self) {
        let (file, keys) = {
            let state = self.state.borrow();
            let Some(snapshot) = state.editable() else { return };
            (snapshot.file(), snapshot.reset(&state.group))
        };
        let changes: Vec<(&str, Option<&toml::Value>)> = keys.iter().map(|key| (key.as_str(), None)).collect();
        self.wrote(self.save(&file, &changes));
    }

    fn wrote(&self, result: Result<(), Failure>) {
        match result {
            Ok(()) => {
                self.app().set_message(s(""));
                // Refresh the snapshot immediately so the UI reflects the write. Debounce only the experiments
                // check (which restarts the hardware probe) to avoid stuttering.
                self.refresh();
                let token = {
                    let mut state = self.state.borrow_mut();
                    state.settle_token += 1;
                    state.settle_token
                };
                slint::Timer::single_shot(std::time::Duration::from_secs(3), move || {
                    if let Some(app) = APP.with(|app| app.borrow().clone()) && app.state.borrow().settle_token == token {
                        app.refresh_experiments();
                    }
                });
            }
            Err(failure) => {
                self.app().set_message(s(failure.message()));
                // The write failed, so the file is unchanged. Re-read to reset any flipped/pick in the UI
                // to the actual saved values, and bump settings_reset so SettingRow clears its flipped/pick.
                self.refresh();
                self.bump_settings_reset();
            }
        }
    }

    fn set_text(&self, key: &str, raw: &str) {
        let raw = raw.trim();
        if key == crate::pengvin_menu::shared::FRAME_INTERVAL {
            return match view::frame_interval(raw) {
                Ok(value) => self.write(key, Some(&value)),
                Err(why) => self.app().set_message(s(why)),
            };
        }
        if raw.is_empty() {
            return self.write(key, None);
        }
        if matches!(key, "discord.custom_icon" | "discord.custom_small_icon") {
            if !raw.starts_with("https://") && !raw.starts_with("http://") {
                return self.app().set_message(s(en("Enter a direct http:// or https:// image link.")));
            }
            return self.write(key, Some(&toml::Value::String(raw.to_owned())));
        }
        if key == "input.key_binds" {
            let path = pengvin_core::paths::Place::new(raw);
            if let Err(why) = settings::binding_file(&path)
                .and_then(|text| rico::keyboard_events::bindings(&text).map(|_| ()))
            {
                return self.app().set_message(s(why));
            }
            return self.write(key, Some(&toml::Value::String(raw.to_owned())));
        }
        if key == "paths.saves"
            && let Some(folder) = settings::saves_folder(&pengvin_core::paths::Place::new(raw))
        {
            return self.write(key, Some(&toml::Value::String(folder.display().to_string())));
        }
        if matches!(key, "input.mouse_tune" | "display.hud_config") {
            let path = pengvin_core::paths::Place::new(raw);
            let file = path.metadata().ok().filter(|m| m.is_file() && m.len() <= 1_048_576)
                .and_then(|_| std::fs::read_to_string(&path).ok());
            let Some(text) = file else {
                return self.app().set_message(s(en("Choose a readable text file up to 1 MB.")));
            };
            if key == "input.mouse_tune" && !rico::mouse_tune::valid(&text) {
                return self.app().set_message(s(en("Invalid mouse tuning file.")));
            }
        }
        match settings::parsed(key, raw) {
            // A graphics number is an f32: written at that width, not as its f64 widening.
            Ok(value) if key.starts_with("graphics.") => self.write(key, Some(&graphics_ui::shortest(&value))),
            Ok(value) => self.write(key, Some(&value)),
            Err(why) => self.app().set_message(s(format!("{key}: {why}"))),
        }
    }

    fn choose(&self, key: &str, index: usize) {
        let graphics = {
            let state = self.state.borrow();
            let loaded = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok());
            loaded.and_then(|loaded| loaded.graphics.iter().find(|row| row.entry.key == key)).map(|row| row.options().0)
        };
        if let Some(picks) = graphics {
            let Some(pick) = picks.get(index) else { return };
            let preset = (key == "graphics.preset").then(|| pick.value.clone()?.try_into::<Preset>().ok()).flatten();
            match preset {
                Some(preset) => self.ask_preset(preset),
                None => self.write(key, pick.value.as_ref()),
            }
            return;
        }
        if key == "display.monitor" {
            let selected = index.checked_sub(1).and_then(|i| self.state.borrow().monitors.get(i).map(|(name, _)| name.clone()));
            if index == 0 || selected.is_some() {
                self.write(key, selected.map(toml::Value::String).as_ref());
            }
            return;
        }
        if view::unset_choice(key).is_some() {
            let selected = index.checked_sub(1).and_then(|i| {
                let state = self.state.borrow();
                let entry = state.snapshot.as_ref().and_then(|snapshot| snapshot.entry(key))?;
                match &entry.shape {
                    pengvin_core::config::Shape::Choice { options, .. } => options.get(i).map(|option| option.value.clone()),
                    _ => None,
                }
            });
            if index == 0 || selected.is_some() {
                self.write(key, selected.as_ref());
            }
            return;
        }
        let value = {
            let state = self.state.borrow();
            let entry = state.snapshot.as_ref().and_then(|snapshot| snapshot.entry(key));
            entry.and_then(|entry| match &entry.shape {
                pengvin_core::config::Shape::Choice { options, .. } => options.get(index).map(|option| option.value.clone()),
                _ => None,
            })
        };
        if let Some(value) = value {
            self.write(key, Some(&value));
        }
    }

    fn pick(&self, key: &str, title: &str) {
        if self.state.borrow().activity != Activity::Idle {
            return;
        }
        let picked = match key {
            "display.hud_config" => pengvin_gui::pick_file(&worded(&self.ui, en("Choose MangoHud config"), &[])),
            "input.mouse_tune" => pengvin_gui::pick_file(&worded(&self.ui, en("Choose mouse tuning file"), &[])),
            "input.key_binds" => pengvin_gui::pick_file(&worded(&self.ui, en("Import key bindings"), &[])),
            _ => pengvin_gui::pick_folder(&worded(&self.ui, title, &[])),
        };
        if let Some(path) = picked {
            self.set_text(key, &path.to_string_lossy());
        }
    }

    /// Settings, on the group that holds `key`, with its row picked out. A diagnostic key turns the diagnostic
    /// groups on so its row is there.
    fn edit_setting(&self, key: &str) {
        {
            let mut state = self.state.borrow_mut();
            let Some(entries) = state.snapshot.as_ref().and_then(|snapshot| snapshot.loaded.as_ref().ok()).map(|loaded| &loaded.entries) else {
                return;
            };
            let Some((group, diagnostic)) = view::group_of(entries, key) else { return };
            let group = group.to_owned();
            state.group = group;
            state.diagnostics |= diagnostic;
            state.query.clear();
        }
        let app = self.app();
        app.set_focus_key(s(key));
        app.set_settings_section(0);
        app.set_page(Page::Settings);
        self.fill_settings();
    }

    /// The cards found, best first; the one Play last ran on is picked if it is still here, else the best.
    fn show_gpus(&self, gpus: Vec<Adapter>) {
        let mut state = self.state.borrow_mut();
        let last = state.preferences.gpu().as_deref().and_then(parse_gpu);
        state.gpu = last.and_then(|ids| gpus.iter().position(|card| (card.vendor, card.device) == ids)).unwrap_or(0);
        let app = self.app();
        let pci_ids = pengvin_core::gpu::pci_table();
        let labels: Vec<String> = gpus.iter().map(|card| gpu_label(card, pci_ids.as_deref())).collect();
        app.set_gpus(strings(labels.iter().cloned()));
        app.set_gpu(i32::try_from(state.gpu).unwrap_or(0));
        state.gpus = gpus;
        drop(state);
        self.show_lab_cards(&labels);
        self.follow_picked_card();
        self.fill();
    }

    fn remember_profile(&self) {
        self.cancel_confirm();
        let mut state = self.state.borrow_mut();
        let profile = state.profile.clone();
        if let Err(error) = state.preferences.set_profile(profile) {
            self.app().set_message(s(error.message()));
        }
        drop(state);
        self.refresh_experiments();
    }

    fn refresh_experiments(&self) {
        if self.experiments.borrow().is_some() && (self.lab().get_ready() || self.lab().get_checking() || self.lab().get_session().automatic) {
            self.lab().set_ready(false);
            self.lab().set_gpu(s(""));
            self.lab().set_experiments(ModelRc::default());
            self.dismiss_experiment_detail();
            self.experiment_command("refresh", "");
        }
    }

    fn repaired(&self) {
        let result = {
            let state = self.state.borrow();
            let Some(snapshot) = state.snapshot.as_ref().filter(|_| state.activity == Activity::Idle) else { return };
            let Some((_, text)) = &snapshot.repair else { return };
            settings::repair(&snapshot.file(), text)
        };
        match result {
            Ok(path) => self.success(worded(&self.ui, en("Setting reset. Backup: {path}"), &[("path", &short(&path))])),
            Err(error) => self.app().set_message(s(error.message())),
        }
        self.refresh();
    }

    fn success(&self, message: String) {
        let app = self.app();
        app.set_message(s(""));
        app.set_success(s(&message));
        let weak = self.ui.as_weak();
        slint::Timer::single_shot(std::time::Duration::from_secs(5), move || {
            if let Some(window) = weak.upgrade() {
                let app = window.global::<Ui>();
                if app.get_success().as_str() == message {
                    app.set_success(s(""));
                }
            }
        });
    }

    fn select_profile(&self, index: usize) {
        if !self.flush_quick(false) { return; }
        {
            let mut state = self.state.borrow_mut();
            if state.activity != Activity::Idle {
                return;
            }
            let Some(snapshot) = &state.snapshot else { return };
            let chosen = index.checked_sub(1).map(|named| snapshot.profiles().get(named).cloned());
            state.profile = match chosen {
                None => None,
                Some(Some(name)) => Some(name),
                Some(None) => return,
            };
            state.revealed_achievements.clear();
            state.opened = Opened::None;
        }
        self.remember_profile();
        self.refresh();
    }

    fn create_profile(&self, name: &str) {
        if !self.flush_quick(false) { return; }
        let file = {
            let state = self.state.borrow();
            let Some(snapshot) = state.snapshot.as_ref().filter(|_| state.activity == Activity::Idle) else {
                return;
            };
            snapshot.file()
        };
        let name = name.trim();
        let saves = self.app().get_new_profile_own_saves().then(|| settings::profile_saves(name));
        match settings::add_profile(&file, name, saves.as_deref()) {
            Ok(()) => {
                self.state.borrow_mut().profile = Some(name.to_owned());
                self.remember_profile();
                self.app().set_new_profile_name(s(""));
                self.app().set_new_profile_own_saves(true);
                self.app().set_message(s(""));
                self.refresh();
            }
            Err(failure) => self.app().set_message(s(failure.message())),
        }
    }

    /// Deletes the profile picked on Profiles, by the name its confirmation showed.
    fn delete_profile(&self, name: &str) {
        if !self.flush_quick(false) { return; }
        let file = {
            let state = self.state.borrow();
            let Some(snapshot) = state.snapshot.as_ref().filter(|_| state.activity == Activity::Idle) else {
                return;
            };
            if state.profile.as_deref() != Some(name) {
                return;
            }
            snapshot.file()
        };
        // A title started outside this window would write its profile back.
        let _lock = match crate::run::session::take_run_lock(&pengvin_core::paths::state_home(), "pengvin gui", None) {
            Ok(lock) => lock,
            Err(why) => return self.app().set_message(s(why.message())),
        };
        self.app().set_deleting_profile(s(""));
        match settings::remove_profile(&file, name) {
            Ok(backup) => {
                {
                    let mut state = self.state.borrow_mut();
                    state.profile = None;
                    state.revealed_achievements.clear();
                    state.opened = Opened::None;
                }
                self.remember_profile();
                self.success(worded(&self.ui, en("Deleted {name}. Backup: {path}"), &[("name", name), ("path", &short(&backup))]));
            }
            Err(failure) => self.app().set_message(s(failure.message())),
        }
        self.refresh();
    }

    fn restart(&self) {
        if !self.flush_quick(false) { return; }
        let state = self.state.borrow();
        if state.activity != Activity::Idle {
            return;
        }
        let Some(target) = install::installed() else {
            self.app().set_update_error(s(en("The installed build is missing.")));
            return;
        };
        let channel = state.notices.channel;
        let source = state.preferences.update_source().clone();
        let mut next = std::process::Command::new(&target.exe);
        next.arg("gui");
        if let Some(profile) = &state.profile {
            next.arg(format!("--profile={profile}"));
        }
        if let Some(config) = &state.config {
            next.arg("--config").arg(config);
        }
        drop(state);
        self.close_experiments();
        pengvin_gui::controller::window_hidden();
        let _ = self.ui.hide();
        std::thread::spawn(move || {
            let result = open_next(next, &target.exe);
            let restored = result.is_err() && install::roll_back(&target.exe);
            post(move |app| match result {
                Ok(()) => {
                    app.close_browser();
                    let _ = slint::quit_event_loop();
                }
                Err(why) => {
                    app.record_restart_failure(channel, &source, target.commit);
                    let _ = app.ui.show();
                    app.refresh();
                    app.app().set_update_message(s(en("Couldn’t open the new build")));
                    app.app().set_update_error(s(if restored { en("The previous build is active again.").into() } else { why.to_string() }));
                }
            });
        });
    }

    fn christmas_check(&self) {
        self.christmas_on(local_date());
    }

    /// On December 25 the theme turns Christmas in a slow fade. The fade starts before the choice is saved, so the
    /// save never holds it up; with the Christmas theme already on, nothing changes on screen.
    fn christmas_on(&self, date: (i32, u32, u32)) {
        let shown = self.state.borrow().preferences.christmas_due(date);
        if shown {
            show_theme(&self.ui, Theme::Christmas, CHRISTMAS_FADE);
        }
        let switched = self.state.borrow_mut().preferences.christmas_day(date);
        if let Err(failure) = &switched {
            tracing::warn!(why = %failure.message(), "christmas theme not saved");
        }
        // Another window may have turned it on, and the player off again, first: then the saved theme comes back.
        if switched.as_ref().is_ok_and(|&on| on) || shown {
            self.take_preferences();
        }
    }

    fn set_snow(&self, on: bool) {
        let saved = self.state.borrow_mut().preferences.set_snow(on);
        self.preference_saved(saved);
    }

    fn set_christmas_splash(&self, on: bool) {
        let saved = self.state.borrow_mut().preferences.set_christmas_splash(on);
        self.preference_saved(saved);
    }

    /// The language menu's pick: the first choice follows the desktop, the others are the languages in order.
    fn set_language(&self, index: i32) {
        let code = usize::try_from(index - 1).ok().and_then(|index| locale::languages().get(index)).map_or("", |language| language.code);
        let saved = self.state.borrow_mut().preferences.set_language(code);
        self.preference_saved(saved);
    }

    /// The theme changes on screen only once it is saved.
    fn set_theme(&self, theme: Theme) {
        let saved = self.state.borrow_mut().preferences.set_theme(theme);
        self.preference_saved(saved);
    }

    fn preference_saved(&self, saved: Result<(), Failure>) {
        match saved {
            Ok(()) => self.take_preferences(),
            Err(failure) => self.app().set_message(s(failure.message())),
        }
    }

    /// Shows what was just saved, which also holds any change another launcher window made.
    fn take_preferences(&self) {
        let (theme, enabled, channel, source) = {
            let state = self.state.borrow();
            let p = &state.preferences;
            (p.theme(), p.notify_updates(), p.update_channel(), p.update_source().clone())
        };
        show_theme(&self.ui, theme, THEME_FADE);
        let spoken = self.ui.global::<Locale>().get_language();
        show_language(&self.ui, self.state.borrow().preferences.language());
        // The welcome's lists, the pages and the notices about reports hold words filled in Rust: a new language fills
        // them again. Experiments' lists take it when they are next read.
        if self.ui.global::<Locale>().get_language() != spoken {
            self.fill_welcome();
            self.fill();
            self.show_reports();
        }
        self.ui.global::<Ink>().set_snow(self.state.borrow().preferences.snow());
        self.ui.global::<Ink>().set_christmas_splash(self.state.borrow().preferences.christmas_splash());
        show_update_source(&self.ui, &source);
        let mut state = self.state.borrow_mut();
        // A new source clears the last check without starting one: its address is typed a key at a time.
        let moved = state.notices.source != source;
        let switched = state.notices.channel != channel;
        let changed = switched || state.notices.enabled != enabled;
        state.notices.enabled = enabled;
        if moved {
            state.notices.source = source;
            state.notices.check = Check::Idle;
        }
        let switched = switched || moved;
        if switched {
            state.notices.channel = channel;
            state.notices.check = Check::Idle;
        }
        drop(state);
        if switched {
            self.app().set_previous_builds(Default::default());
            self.app().set_installed_notes(s(""));
            self.app().set_update_message(s(""));
            self.app().set_update_error(s(""));
        }
        if changed {
            self.check_updates(if switched { CheckMode::Manual } else { CheckMode::Notify });
        }
        self.fill_notices();
    }

    fn wire(self: &Rc<Self>) {
        self.ui
            .global::<pengvin_gui::GraphicsHelp>()
            .on_lookup(|key| view::impact(key.as_str()));
        let me = self.clone();
        self.ui.global::<Ink>().on_popup_shown(move || {
            if !pengvin_gui::navigation::window_has_popup(me.ui.window()) {
                me.ui.global::<Ink>().set_active_popup(0);
                me.popup_timer.stop();
                return;
            }
            let weak = Rc::downgrade(&me);
            me.popup_timer.start(slint::TimerMode::Repeated, std::time::Duration::from_millis(32), move || {
                let Some(app) = weak.upgrade() else { return };
                if !pengvin_gui::navigation::window_has_popup(app.ui.window()) {
                    app.ui.global::<Ink>().set_active_popup(0);
                    app.popup_timer.stop();
                }
            });
        });
        self.wire_bindings();
        self.wire_transfer();
        self.wire_optimizer();
        self.wire_welcome();
        self.wire_mods();
        self.wire_privacy();
        self.wire_reports();
        let app = self.app();
        let me = self.clone();
        app.on_navigate(move |page| {
            if me.app().get_page() == Page::Bindings && me.app().get_bindings_dirty() {
                return me.app().set_message(s(en("Save or discard your key changes first.")));
            }
            me.bindings.borrow_mut().take();
            me.state.borrow().log_search.store(true, Ordering::Relaxed);
            me.app().set_focus_key(s(""));
            me.app().set_checks_open(false);
            me.app().set_setup_open(false);
            me.app().set_achievements_open(false);
            me.app().set_fluxer_open(false);
            if me.app().get_page() == Page::Experiments {
                me.dismiss_experiment_detail();
            }
            if me.app().get_page() == Page::Photos {
                me.show_photo(-1, false);
            }
            if page != Page::Details && me.app().get_page() == Page::Details {
                me.reset_replay();
            }
            let access = me.read_access();
            me.app().set_page(page);
            if matches!(page, Page::Settings | Page::Experiments | Page::Profiles) {
                me.flush_quick(true);
            }
            match page {
                Page::Logs => me.fill_logs(),
                Page::Experiments if access == pengvin_link::Access::Experiments => {
                    me.browse_experiments()
                }
                Page::Mods => me.fill_mods(None),
                Page::Captures => me.fill_captures(false),
                Page::Photos => me.fill_photos(false),
                Page::Privacy | Page::Reports => me.read_diagnostics(false),
                Page::Setup => me.show_output(),
                Page::Updates => {
                    me.show_output();
                    me.measure_space();
                }
                Page::Benchmark => {
                    me.fill_benchmarks();
                    me.show_output();
                }
                _ => {}
            }
        });
        let me = self.clone();
        app.on_select_profile(move |index| me.select_profile(usize::try_from(index).unwrap_or(0)));
        let me = self.clone();
        app.on_create_profile(move |name| me.create_profile(&name));
        let me = self.clone();
        app.on_delete_profile(move |name| me.delete_profile(&name));
        self.wire_preview();
        let me = self.clone();
        app.on_select_gpu(move |index| {
            let mut state = me.state.borrow_mut();
            state.gpu = usize::try_from(index).unwrap_or(0).min(state.gpus.len().saturating_sub(1));
            me.app().set_gpu(i32::try_from(state.gpu).unwrap_or(0));
            drop(state);
            me.follow_picked_card();
            // The card notice reads the picked card's lanes, and refresh updates driver, checks, and components.
            me.fill();
            me.refresh();
        });
        let me = self.clone();
        app.on_select_monitor(move |index| {
            let index_usize = usize::try_from(index).unwrap_or(0);
            let detected = me.state.borrow().monitors.len();
            if index_usize <= detected {
                let selected = index_usize
                    .checked_sub(1)
                    .and_then(|i| me.state.borrow().monitors.get(i).map(|(name, _)| name.clone()));
                me.queue_quick_write("display.monitor", selected.map(toml::Value::String));
                me.fill_quick_monitors();
                me.fill_console_suggestion();
            }
        });
        let me = self.clone();
        app.on_select_console(move |index| {
            if !me.app().get_free() || me.state.borrow().editable().is_none() { return; }
            let console = if index == 0 { Console::SeriesS } else { Console::SeriesX };
            me.queue_quick_write("title.console", pengvin_core::config::shown(&console));
            me.app().set_console_mode(index);
            me.fill_console_suggestion();
        });
        let me = self.clone();
        app.on_open_checks(move || {
            me.app().set_setup_open(false);
            me.app().set_checks_open(true);
        });
        let me = self.clone();
        app.on_open_setup(move || {
            me.app().set_checks_open(false);
            me.app().set_setup_open(true);
            me.show_output();
        });
        app.on_open_fluxer(|| open(FLUXER_URL));
        let me = self.clone();
        app.on_hide_card_warning(move || {
            let warning = me.card_said();
            me.app().set_card_warning(s(""));
            me.state.borrow_mut().card_hidden = Some(warning);
        });
        let me = self.clone();
        app.on_dismiss_card_warning(move || {
            let warning = me.card_said();
            me.app().set_card_warning(s(""));
            let saved = me.state.borrow_mut().preferences.dismiss_card(&warning);
            me.preference_saved(saved);
        });
        let me = self.clone();
        app.on_benchmark(move || me.start(Activity::Benchmarking(BenchmarkMode::Performance)));
        let me = self.clone();
        app.on_record_frames(move |images| me.start(Activity::Benchmarking(BenchmarkMode::Record { images })));
        self.connect_replay();
        self.wire_priority();
        self.wire_experiments();
        let me = self.clone();
        app.on_export_benchmark(move |id| me.export_benchmark(&id));
        let me = self.clone();
        app.on_open_benchmark(move |id| me.show_details(&id, false));
        let me = self.clone();
        app.on_rename_benchmark(move |id, name| me.rename_benchmark(&id, &name));
        let me = self.clone();
        app.on_delete_benchmark(move |id| me.ask_delete_benchmark(&id));
        let me = self.clone();
        app.on_back_to_benchmark(move || me.back_to_benchmark());
        let me = self.clone();
        app.on_stop(move || {
            let state = me.state.borrow();
            let ui = me.app();
            if state.activity == Activity::Idle || ui.get_stopping() || child::stopped() { return; }
            let job = state.job_id;
            ui.set_stopping(true);
            child::stop();
            let weak = Rc::downgrade(&me);
            slint::Timer::single_shot(std::time::Duration::from_secs(8), move || {
                if let Some(app) = weak.upgrade() && app.state.borrow().job_id == job && app.app().get_stopping() {
                    app.app().set_force_available(true);
                }
            });
        });
        let me = self.clone();
        app.on_force_stop(move || {
            if me.app().get_force_available() && me.app().get_stopping() && me.state.borrow().activity != Activity::Idle {
                me.app().set_force_available(false);
                child::stop();
            }
        });
        let step_of = |component| match component {
            Component::Mesa => Step::Mesa,
            Component::Nouveau => Step::Nouveau,
            Component::Fsr4 => Step::Fsr4,
            Component::FsrMfg => Step::FsrMfg,
            Component::RayRegeneration => Step::RayRegeneration,
            Component::Dlss => Step::Dlss,
            Component::Dlssg => Step::Dlssg,
            Component::Xess => Step::Xess,
            Component::Xefg => Step::Xefg,
            Component::ApexNr => Step::ApexNr,
            Component::Dlssnr => Step::Dlssnr,
        };
        let me = self.clone();
        app.on_setup(move |component| {
            me.start(Activity::SettingUp(step_of(component)));
        });
        let me = self.clone();
        app.on_remove_component(move |component| {
            me.start(Activity::Removing(step_of(component)));
        });
        let me = self.clone();
        app.on_choose_model(move || {
            let title = worded(&me.ui, en("Choose nvngx_dlssnr.dll {versions}, or its ZIP"), &[("versions", &said(setup::dlssnr::VERSIONS, &[]))]);
            if let Some(file) = pengvin_gui::pick_file(&title) {
                me.start_job(Activity::SettingUp(Step::Dlssnr), None, Vec::new(), Some(file));
            }
        });
        let me = self.clone();
        app.on_update(move || me.start(Activity::Updating));
        let me = self.clone();
        app.on_review_cleanup(move |which| me.review_cleanup(which));
        let me = self.clone();
        app.on_confirm_cleanup(move || me.confirm_cleanup());
        let me = self.clone();
        app.on_cancel_cleanup(move || me.cancel_cleanup());
        let me = self.clone();
        app.on_restore_build(move |index| {
            if let Some(build) = me.app().get_previous_builds().row_data(index as usize) {
                me.start_job(Activity::Updating, Some(build.id.to_string()), Vec::new(), None);
            }
        });
        let me = self.clone();
        app.on_check_updates(move || me.check_updates(CheckMode::Manual));
        let me = self.clone();
        app.on_remove_shortcut(move || {
            match install::remove_shortcut() {
                Ok(()) => me.success(en("Shortcut removed.").to_owned()),
                Err(failure) => me.app().set_message(s(failure.message())),
            }
            me.app().set_has_shortcut(install::has_shortcut());
        });
        let me = self.clone();
        app.on_add_shortcut(move || {
            match install::add_shortcut() {
                Ok(()) => me.success(en("Shortcut added.").to_owned()),
                Err(failure) => me.app().set_message(s(failure.message())),
            }
            me.app().set_has_shortcut(install::has_shortcut());
        });
        let me = self.clone();
        app.on_restart(move || me.restart());
        let me = self.clone();
        app.on_set_update_notice(move |enabled| {
            let saved = me.state.borrow_mut().preferences.set_notify_updates(enabled);
            me.preference_saved(saved);
        });
        let me = self.clone();
        app.on_set_auto_update(move |enabled| {
            let saved = me.state.borrow_mut().preferences.set_auto_update(enabled);
            me.preference_saved(saved);
        });
        let me = self.clone();
        app.on_set_unstable_updates(move |unstable| {
            let channel = if unstable { Channel::Unstable } else { Channel::Stable };
            if !me.app().get_free() || me.state.borrow().notices.channel == channel {
                return;
            }
            let saved = me.state.borrow_mut().preferences.set_update_channel(channel);
            me.preference_saved(saved);
        });
        let me = self.clone();
        app.on_set_theme(move |theme| me.set_theme(theme));
        let me = self.clone();
        app.on_set_language(move |index| me.set_language(index));
        let me = self.clone();
        app.on_set_snow(move |on| me.set_snow(on));
        let me = self.clone();
        app.on_set_christmas_splash(move |on| me.set_christmas_splash(on));
        let me = self.clone();
        app.on_set_update_source(move |host, address, fetch, command| {
            use install::{Fetch, Host};
            let source = install::UpdateSource {
                host: [Host::Radicle, Host::GitHub, Host::GitLab, Host::Custom].get(host as usize).copied().unwrap_or_default(),
                address: address.to_string(),
                fetch: [Fetch::Git, Fetch::Gh, Fetch::Custom].get(fetch as usize).copied().unwrap_or_default(),
                command: command.to_string(),
            };
            if !me.app().get_free() || *me.state.borrow().preferences.update_source() == source {
                return;
            }
            let saved = me.state.borrow_mut().preferences.set_update_source(source);
            me.preference_saved(saved);
        });
        let me = self.clone();
        app.on_repair_config(move || me.repaired());
        let me = self.clone();
        app.on_refresh(move || me.refresh());
        app.on_open(|path| open(&path));
        let me = self.clone();
        app.on_choose_game(move || me.pick("game", en("Choose title folder")));
        let me = self.clone();
        app.on_add_to_steam(move |title, chosen| {
            if !me.app().get_free() || me.app().get_adding_to_steam() {
                return;
            }
            let (config, profile, game) = {
                let state = me.state.borrow();
                // A profile picked from the list: the first is the default one, the rest the named ones in order.
                let profile = match usize::try_from(chosen) {
                    Err(_) => state.profile.clone(),
                    Ok(0) => None,
                    Ok(at) => match state.snapshot.as_ref().and_then(|snapshot| snapshot.profiles().get(at - 1).cloned()) {
                        Some(name) => Some(name),
                        None => return,
                    },
                };
                let game = state.snapshot.as_ref().and_then(|snap| snap.loaded.as_ref().ok())
                    .and_then(|loaded| loaded.resolved.settings.game.as_deref()).map(Path::to_path_buf);
                (state.config.clone().unwrap_or_else(pengvin_core::paths::config_file), profile, game)
            };
            me.app().set_adding_to_steam(true);
            std::thread::spawn(move || {
                use install::steam::{Shortcut, Target};
                let target = if title { Target::Title } else { Target::Launcher };
                let result = Shortcut::new(target, &config, profile.as_deref(), game.as_deref()).and_then(|shortcut| shortcut.add());
                post(move |app| {
                    app.app().set_adding_to_steam(false);
                    app.app().set_message(s(match result {
                        Ok(()) => en("Added to Steam; open Steam to see it in your library.").to_owned(),
                        Err(error) => worded(&app.ui, en("Could not add to Steam: {error}"), &[("error", &format!("{error:#}"))]),
                    }));
                });
            });
        });
        let me = self.clone();
        app.on_choose_path(move |key| me.pick(&key, &key));
        let me = self.clone();
        app.on_set_switch(move |key, on| {
            // Turning Custom's last part off picks Minimal, the least there is; the part stays on for the next Custom.
            if !on && me.last_ray_traced_part(&key) {
                me.write("display.ray_tracing", Some(&toml::Value::String("off".to_owned())));
                me.bump_settings_reset();
                return;
            }
            me.write(&key.to_string(), Some(&toml::Value::Boolean(on)));
        });
        let me = self.clone();
        app.on_set_text(move |key, raw| me.set_text(&key.to_string(), &raw));
        let me = self.clone();
        app.on_set_number(move |key, value| me.set_text(&key.to_string(), &((f64::from(value) * 1e4).round() / 1e4).to_string()));
        let me = self.clone();
        app.on_choose(move |key, index| me.choose(&key.to_string(), usize::try_from(index).unwrap_or(usize::MAX)));
        let me = self.clone();
        app.on_clear(move |key| me.write(&key.to_string(), None));
        let me = self.clone();
        app.on_reset_group(move || me.reset_group());
        let me = self.clone();
        app.on_export_settings(move || me.open_export());
        let me = self.clone();
        app.on_import_settings(move || {
            if let Some(file) = pengvin_gui::pick_file(&worded(&me.ui, en("Import settings"), &[])) {
                me.open_import(&file);
            }
        });
        let me = self.clone();
        app.on_import_saves(move || me.import_saves());
        let me = self.clone();
        app.on_accept_confirm(move || me.accept_confirm());
        let me = self.clone();
        app.on_cancel_confirm(move || me.cancel_confirm());
        let me = self.clone();
        app.on_edit_setting(move |key| me.edit_setting(&key));
        let me = self.clone();
        app.on_select_group(move |group| {
            me.app().set_focus_key(s(""));
            {
                let mut state = me.state.borrow_mut();
                state.group = group.to_string();
                state.query.clear();
            }
            me.fill_settings();
            // A monitor plugged in while the window kept focus shows up when another group is opened.
            me.read_monitors();
        });
        let me = self.clone();
        app.on_search_settings(move |query| {
            me.app().set_focus_key(s(""));
            me.state.borrow_mut().query = query.to_string();
            me.fill_settings();
        });
        let me = self.clone();
        app.on_toggle_diagnostics(move |on| {
            me.state.borrow_mut().diagnostics = on;
            me.fill_settings();
        });
        let me = self.clone();
        app.on_open_capture(move |path| {
            let file = if path.is_empty() { pengvin_gui::pick_file(&worded(&me.ui, en("Open performance capture"), &[])) } else { Some(PathBuf::from(path.as_str())) };
            if let Some(file) = file {
                me.read_capture(file, false);
            }
        });
        let me = self.clone();
        app.on_export_capture(move || me.export_capture());
        let me = self.clone();
        app.on_show_photo(move |row| me.show_photo(row, false));
        let me = self.clone();
        app.on_save_photo(move |row| me.save_photo(row));
        let me = self.clone();
        app.on_delete_photo(move |row| me.delete_photo(row, false));
        app.on_open_photos(photos::open_folder);
        let me = self.clone();
        app.on_open_log(move |item| {
            {
                let mut state = me.state.borrow_mut();
                state.opened = if item.live { Opened::Live } else { Opened::File(PathBuf::from(item.path.as_str())) };
            }
            me.show_log();
        });
        let me = self.clone();
        app.on_open_run_log(move || me.open_run_log());
        let me = self.clone();
        app.on_filter_log(move |index| {
            me.state.borrow_mut().level = usize::try_from(index).unwrap_or(0).min(logs::LEVELS.len() - 1);
            me.show_log();
        });
        let me = self.clone();
        app.on_search_log(move |_| me.show_log());
        let me = self.clone();
        app.on_open_achievements(move || {
            me.state.borrow_mut().revealed_achievements.clear();
            me.reload_achievements();
            me.app().set_achievements_edit(false);
            me.app().set_achievements_reset_confirm(false);
            me.app().set_achievements_reset_seconds(3);
            if !me.app().get_achievements_syncing() {
                me.app().set_achievements_populate_open(false);
                me.app().set_achievements_sync_error(s(""));
            }
            me.app().set_achievements_open(true);
        });
        let me = self.clone();
        app.on_close_achievements(move || {
            if me.app().get_achievements_syncing() {
                return;
            }
            me.state.borrow_mut().revealed_achievements.clear();
            me.app().set_achievements_reset_confirm(false);
            me.app().set_achievements_populate_open(false);
            me.app().set_achievements_sync_error(s(""));
            me.app().set_achievements_edit(false);
            me.app().set_achievements_open(false);
        });
        let me = self.clone();
        app.on_toggle_achievements_edit(move || {
            let next = !me.app().get_achievements_edit();
            me.app().set_achievements_edit(next);
            if !next {
                me.app().set_achievements_reset_confirm(false);
            }
        });
        let me = self.clone();
        app.on_toggle_achievement(move |id| {
            let id = id.to_string();
            let (profile, currently_unlocked) = {
                let st = me.state.borrow();
                let unlocked = st
                    .snapshot
                    .as_ref()
                    .and_then(|snap| snap.achievements.iter().find(|a| a.id == id))
                    .is_some_and(|a| a.unlocked);
                (st.profile.clone(), unlocked)
            };
            if let Err(error) = pengvin_win32::achievements::set_unlocked_manual(profile.as_deref(), &id, !currently_unlocked) {
                return me.app().set_message(s(worded(&me.ui, en("Could not save achievements: {error}"), &[("error", &error.to_string())])));
            }
            me.reload_achievements();
        });
        let me = self.clone();
        app.on_reveal_achievement(move |id| {
            me.state.borrow_mut().revealed_achievements.insert(id.to_string());
            me.fill_achievements();
        });
        let me = self.clone();
        app.on_set_achievements_filter(move |idx| {
            me.state.borrow_mut().achievements_filter = idx;
            me.fill_achievements();
        });
        let me = self.clone();
        app.on_ask_reset_achievements(move || {
            me.app().set_achievements_reset_seconds(3);
            me.app().set_achievements_reset_confirm(true);
        });
        let me = self.clone();
        app.on_cancel_reset_achievements(move || {
            me.app().set_achievements_reset_confirm(false);
            me.app().set_achievements_reset_seconds(3);
        });
        let me = self.clone();
        app.on_confirm_reset_achievements(move || {
            let profile = me.state.borrow().profile.clone();
            if let Err(error) = pengvin_win32::achievements::reset_profile(profile.as_deref()) {
                me.app().set_achievements_reset_confirm(false);
                return me.app().set_message(s(worded(&me.ui, en("Could not reset achievements: {error}"), &[("error", &error.to_string())])));
            }
            me.state.borrow_mut().revealed_achievements.clear();
            me.app().set_achievements_reset_confirm(false);
            me.app().set_achievements_reset_seconds(3);
            me.reload_achievements();
        });
        let me = self.clone();
        app.on_open_populate_achievements(move || {
            me.app().set_achievements_sync_error(s(""));
            me.app().set_achievements_populate_open(true);
        });
        let me = self.clone();
        app.on_cancel_populate_achievements(move || {
            if !me.app().get_achievements_syncing() {
                me.app().set_achievements_populate_open(false);
                me.app().set_achievements_sync_error(s(""));
            }
        });
        let me = self.clone();
        app.on_submit_populate_achievements(move |api_key| {
            if me.app().get_achievements_syncing() {
                return;
            }
            let key = api_key.to_string();
            let game_dir = me
                .state
                .borrow()
                .snapshot
                .as_ref()
                .and_then(|snap| snap.loaded.as_ref().ok())
                .and_then(|loaded| loaded.resolved.settings.game.as_deref())
                .map(Path::to_path_buf);
            me.app().set_achievements_sync_error(s(""));
            me.app().set_achievements_syncing(true);
            std::thread::spawn(move || {
                let res = crate::openxbl::fetch_and_populate(game_dir.as_deref(), &key);
                post(move |app| {
                    app.app().set_achievements_syncing(false);
                    match res {
                        Ok(_count) => {
                            app.app().set_achievements_api_key(s(""));
                            app.app().set_achievements_populate_open(false);
                            app.app().set_achievements_sync_error(s(""));
                            app.reload_achievements();
                        }
                        Err(err) => {
                            app.app().set_achievements_sync_error(s(err));
                        }
                    }
                });
            });
        });
        let me = self.clone();
        self.ui.window().on_winit_window_event(move |_, event| {
            pengvin_gui::controller::window_event(&me.ui, event);
            me.window_event(event);
            if me.app().get_page() == Page::Experiments && me.experiment_back(event) {
                return EventResult::PreventDefault;
            }
            EventResult::Propagate
        });
        self.ui.on_minimize_requested(pengvin_gui::window::minimize(self.ui.as_weak()));
        let me = self.clone();
        self.ui.window().on_close_requested(move || {
            if me.app().get_page() == Page::Bindings && me.app().get_bindings_dirty() {
                me.app().set_message(s(en("Save or discard your key changes first.")));
                return CloseRequestResponse::KeepWindowShown;
            }
            if !me.flush_quick(false) && me.state.borrow().activity == Activity::Idle {
                me.ask_discard();
                return CloseRequestResponse::KeepWindowShown;
            }
            me.close_experiments();
            me.close_browser();
            if me.state.borrow().activity == Activity::Idle {
                let _ = slint::quit_event_loop();
            } else {
                me.state.borrow_mut().closing = true;
                if me.app().get_preparing() {
                    me.app().invoke_stop();
                }
            }
            pengvin_gui::controller::window_hidden();
            CloseRequestResponse::HideWindow
        });
    }
}

fn report_saved(measured: bool) -> &'static str {
    if measured {
        en("Report saved.")
    } else {
        en("The benchmark ended without FPS results.")
    }
}

fn screenshots(app: &App, surface: &pengvin_gui::Offscreen, folder: &Path) -> std::io::Result<()> {
    let card = |vendor, device, name: &str, integrated, local_vram_mib| Adapter {
        vendor,
        device,
        name: name.to_owned(),
        integrated,
        local_vram_mib,
        preference: 0,
    };
    app.show_gpus(vec![
        card(
            0x1002,
            0x744c,
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            false,
            24 * 1024,
        ),
        card(0x10de, 0x2487, "NVIDIA GeForce RTX 3060", false, 12 * 1024),
        card(
            0x1002,
            0x13c0,
            "AMD Ryzen 9 9950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO)",
            true,
            0,
        ),
    ]);
    let pages = [
        ("home", Page::Home),
        ("profiles", Page::Profiles),
        ("settings", Page::Settings),
        ("logs", Page::Logs),
        ("captures", Page::Captures),
        ("photos", Page::Photos),
        ("updates", Page::Updates),
        ("benchmark", Page::Benchmark),
        ("experiments", Page::Experiments),
        ("mods", Page::Mods),
    ];
    let capture = |name: &str| -> std::io::Result<()> {
        let path = folder.join(format!("{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
        Ok(())
    };
    for (name, page) in pages {
        app.app().set_page(page);
        if page == Page::Captures { app.fill_captures(true); }
        if page == Page::Mods { app.fill_mods_now(); }
        if page == Page::Benchmark {
            app.show_history(benchmark::history(&benchmark::folder()));
        }
        capture(name)?;
    }
    if app.app().get_group() == "Graphics" {
        app.app().set_page(Page::Settings);
        let optimizer = app.ui.global::<pengvin_gui::Optimizer>();
        optimizer.invoke_open();
        if optimizer.get_opened() {
            capture("optimizer-setup")?;
            pengvin_gui::navigation::activate(&app.ui, "About Upscaler")?;
            capture("optimizer-help")?;
            app.ui.global::<pengvin_gui::GraphicsHelp>().set_active(0);
            optimizer.invoke_suggest();
            capture("optimizer-review")?;
            if optimizer.get_reviewing() {
                let ui = app.app();
                optimizer.set_progress(s("City test 1 of 3"));
                ui.set_activity(Shown::Benchmarking);
                ui.set_stopping(true);
                ui.set_force_available(true);
                capture("optimizer-stop")?;
                ui.set_force_available(false);
                ui.set_stopping(false);
                ui.set_activity(Shown::Idle);
            }
            optimizer.invoke_close();
        }
    }
    // The newest photo shown large, when there is one.
    app.app().set_page(Page::Photos);
    app.show_photo(0, true);
    if app.app().get_photo_zoomed() == 0 {
        let path = folder.join("photo-view.png");
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.show_photo(-1, true);
    use crate::priority::{State as Priority, Status};
    app.ui.global::<pengvin_gui::Privacy>().set_notice_hidden(true);
    app.app().set_page(Page::Home);
    app.show_priority(Status { state: Priority::Off, other: None });
    app.app().set_priority_invite(true);
    let path = folder.join("home-priority.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.edit_setting("title.affinity");
    for (name, state) in [("settings-hardware", Priority::Missing), ("settings-priority-off", Priority::Off), ("settings-priority-on", Priority::On)] {
        app.show_priority(Status { state, other: None });
        app.app().set_priority_invite(false);
        let path = folder.join(format!("{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.show_priority(Status::default());
    // The Controls section is not out yet; its picture goes with the work in progress.
    app.app().set_page(Page::Settings);
    app.app().set_controls_ready(true);
    for (name, device) in [("controls", 0), ("controls-dualsense", 1), ("controls-ds4", 2), ("controls-switch", 3), ("controls-steam", 4), ("controls-keyboard", 5)] {
        pengvin_gui::navigation::activate(&app.ui, "Controls")?;
        app.app().set_controls_device(device);
        let path = folder.join(format!("{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.app().set_controls_ready(false);
    pengvin_gui::navigation::activate(&app.ui, "Import and export")?;
    let path = folder.join("settings-transfer.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.state.borrow_mut().monitor_sizes = vec![Some((2560, 1440))];
    app.open_share_export();
    let path = folder.join("share-export.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().invoke_share_export_close();
    app.open_share_import();
    app.app().set_share_import_new_profile(true);
    app.app().set_share_import_profile_name(s("fluxer-4k"));
    let path = folder.join("share-import.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().invoke_share_import_close();
    // The disk space card as an installed build shows it, and the dialog each Remove… opens.
    let restart_offered = app.app().get_restart_offered();
    app.app().set_has_install(true);
    app.app().set_restart_offered(false);
    app.measure_space_now();
    app.app().set_page(Page::Updates);
    for (name, which) in [("updates-space", None), ("cleanup-builds", Some(0)), ("cleanup-logs", Some(1))] {
        if let Some(which) = which {
            app.review_cleanup(which);
        }
        let path = folder.join(format!("{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
        app.cancel_cleanup();
    }
    app.app().set_has_install(false);
    app.app().set_restart_offered(restart_offered);
    app.app().set_setup_open(true);
    let setup_path = folder.join("setup.png");
    surface.save(&setup_path)?;
    println!("{}", setup_path.display());
    app.app().set_setup_open(false);
    // The first run, on a PC with a 5120 × 2160 display, a folder picked and one place to bring saves from.
    app.show_monitors(vec![("DP-1".to_owned(), Some(144))], std::collections::HashMap::new);
    app.state.borrow_mut().monitor_sizes = vec![Some((5120, 2160))];
    let gpu = app.state.borrow().gpu;
    app.state.borrow_mut().welcome = Some(welcome::Welcome::screenshot(gpu));
    app.fill_welcome();
    app.app().set_welcome_open(true);
    for step in 0..5 {
        app.app().set_welcome_step(step);
        let path = folder.join(format!("welcome-{step}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.app().set_welcome_open(false);
    app.state.borrow_mut().welcome = None;
    app.app().set_page(Page::Settings);
    app.app().set_settings_section(1);
    let path = folder.join("appearance.png");
    surface.save(&path)?;
    println!("{}", path.display());
    // Another update source, on GitHub with a custom fetch.
    let restart = app.app().get_restart_offered();
    app.app().set_restart_offered(false);
    app.app().set_update_host(1);
    app.app().set_update_fetch(2);
    app.app().set_page(Page::Updates);
    let path = folder.join("updates-source.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().set_restart_offered(restart);
    app.app().set_update_host(0);
    app.app().set_update_fetch(0);
    app.app().set_page(Page::Settings);
    app.app().set_settings_section(0);
    app.app().set_page(Page::Home);
    app.app().set_checks_open(true);
    let checks_path = folder.join("checks.png");
    surface.save(&checks_path)?;
    println!("{}", checks_path.display());
    // The same checks on a card with resizable BAR off and half its PCIe lanes.
    let link = crate::run::bus::Link {
        lanes: 8, card_lanes: 16, slot_lanes: Some(8), speed: Some(16.0), card_speed: Some(16.0), slot_speed: Some(32.0),
        cause: crate::run::bus::Cause::Drive("0000:05:00.0".into()),
    };
    let short = crate::run::bus::Bus { vendor: 0x1002, window: 256 << 20, memory: Some(16 << 30), largest: Some(16 << 30), lanes: Some(8), narrowed: Some((8, 16)), link: Some(link) };
    // The notice follows the card picked on Home, read from this PC; without one it reads the snapshot's.
    let picked = std::mem::take(&mut app.state.borrow_mut().gpus);
    let swap = |bus| {
        let mut state = app.state.borrow_mut();
        let loaded = state.snapshot.as_mut().and_then(|snapshot| snapshot.loaded.as_mut().ok());
        loaded.map(|loaded| std::mem::replace(&mut loaded.bus, bus)).flatten()
    };
    let was = swap(Some(short));
    app.fill();
    let short_path = folder.join("checks-short-card.png");
    surface.save(&short_path)?;
    println!("{}", short_path.display());
    app.app().set_checks_open(false);
    let short_path = folder.join("home-short-card.png");
    surface.save(&short_path)?;
    println!("{}", short_path.display());
    app.app().set_lanes_open(true);
    let details_path = folder.join("home-card-details.png");
    surface.save(&details_path)?;
    println!("{}", details_path.display());
    app.app().set_lanes_open(false);
    app.app().set_checks_open(true);
    swap(was);
    app.state.borrow_mut().gpus = picked;
    // The same checks with a DualSense whose hidraw node this user may not write.
    let controller = crate::run::plan::Controller {
        name: "Sony Interactive Entertainment DualSense Edge Wireless Controller".to_owned(),
        off: "Trigger effects and the light bar are off",
        rule: pengvin_core::paths::data_home().join("udev/70-dualsense.rules"),
    };
    let notes = |add: Option<crate::run::plan::Note>| {
        let mut state = app.state.borrow_mut();
        let loaded = state.snapshot.as_mut().and_then(|snapshot| snapshot.loaded.as_mut().ok());
        if let Some(Ok(notes)) = loaded.map(|loaded| loaded.plan.as_mut()) {
            match add {
                Some(note) => notes.push(note),
                None => notes.retain(|note| !matches!(note, crate::run::plan::Note::Controller(_))),
            }
        }
    };
    notes(Some(crate::run::plan::Note::Controller(controller)));
    app.fill();
    let controller_path = folder.join("checks-controller.png");
    surface.save(&controller_path)?;
    println!("{}", controller_path.display());
    notes(None);
    app.fill();
    app.app().set_checks_open(false);
    app.app().set_fluxer_open(true);
    let fluxer_path = folder.join("fluxer.png");
    surface.save(&fluxer_path)?;
    println!("{}", fluxer_path.display());
    app.app().set_fluxer_open(false);
    // Home on a build from the unstable channel, with the moon.
    app.app().set_page(Page::Home);
    let was = app.app().get_on_unstable();
    app.app().set_on_unstable(true);
    let path = folder.join("home-unstable.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().set_on_unstable(was);
    // Home and the notices on an NVIDIA card.
    let ready = app.app().get_ready();
    app.app().set_ready(true);
    for (name, stage) in [
        ("stable", PreviewStage::Nightly),
        ("card", PreviewStage::Card),
        ("setup", PreviewStage::Setup),
        ("update", PreviewStage::Update),
        ("ready", PreviewStage::Ready),
    ] {
        app.app().set_preview(stage);
        let path = folder.join(format!("nvidia-home-{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.app().set_preview(PreviewStage::Driver);
    app.app().set_preview_undone(s(en("Nobody kept the driver within 3 minutes, so NVIDIA’s came back.")));
    let path = folder.join("nvidia-home-undone.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().set_preview_undone(s(""));
    app.app().set_preview(PreviewStage::Ready);
    for (name, trouble) in [("notice", ""), ("notice-after-crash", en("Your PC stopped during your last session."))] {
        app.app().set_preview_trouble(s(trouble));
        app.app().set_preview_driver(!trouble.is_empty());
        app.app().set_preview_open(true);
        let path = folder.join(format!("nvidia-{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
        app.app().set_preview_open(false);
    }
    app.app().set_driver_switch_open(true);
    for (name, slower) in [("switch", ""), ("switch-slower", "/lib/firmware/nvidia/ga104")] {
        app.app().set_driver_switch_slower(s(slower));
        let path = folder.join(format!("nvidia-{name}.png"));
        surface.save(&path)?;
        println!("{}", path.display());
    }
    app.app().set_driver_switch_slower(s(""));
    app.app().set_driver_switch_open(false);
    app.app().set_preview(PreviewStage::None);
    app.app().set_ready(ready);
    // The new-profile form, open with a name typed in.
    app.app().set_page(Page::Profiles);
    app.app().set_new_profile_name(s("home"));
    let path = folder.join("profile-new.png");
    surface.save(&path)?;
    println!("{}", path.display());
    app.app().set_new_profile_name(s(""));
    // The question before a profile is deleted.
    if !app.app().get_default_profile() {
        app.app().set_deleting_profile(app.app().get_profile());
        let path = folder.join("profile-delete.png");
        surface.save(&path)?;
        println!("{}", path.display());
        app.app().set_deleting_profile(s(""));
    }
    app.app().set_page(Page::Experiments);
    app.lab().set_gpu(s("AMD Radeon RX 9070 XT"));
    app.lab().set_ready(true);
    app.lab().set_experiments(view::model(vec![
        pengvin_gui::RunOffer {
            key: s("1"),
            title: s("Shader cache comparison"),
            purpose: s("Shader preparation time"),
            gpu: s("AMD Radeon RX 9070 XT"),
            estimate: s("~18 min"),
            facts: view::model(vec![
                experiments::fact("Source", "Build 1\nBuild 2"),
                experiments::fact("Shader cache", "Cold"),
                experiments::fact("Shares", "Shader compilation"),
            ]),
            ..Default::default()
        },
        pengvin_gui::RunOffer {
            key: s("2"),
            title: s("AMD GPU performance"),
            purpose: s("Average FPS, 1% low and frame times"),
            gpu: s("AMD Radeon RX 9070 XT"),
            estimate: s("~7 min"),
            ..Default::default()
        },
    ]));
    surface.save(&folder.join("experiments.png"))?;
    pengvin_gui::navigation::activate(&app.ui, "Automatic runs")?;
    surface.save(&folder.join("experiments-confirm.png"))?;
    pengvin_gui::navigation::dismiss_popup(&app.ui);
    use pengvin_experiments::session::{
        Event, FrameProgress, Mode, Pace, Progress, RouteProgress, Stage,
    };
    app.experiment_event(Event::Progress {
        id: 1,
        device: false,
        title: "Shader cache comparison".into(),
        progress: Progress {
            stage: Stage::Benchmarking,
            mode: Mode::Performance,
            pass: 2,
            total: 2,
            elapsed: 134,
            stage_started: Some(37),
            shaders: None,
            frames: Some(FrameProgress {
                done: 3659,
                advanced: 134,
                pace: Some(Pace {
                    expected: 354,
                    route: Some(RouteProgress { permille: 200, advanced: 133 }),
                }),
            }),
        },
        tasks: None,
    });
    surface.save(&folder.join("experiments-running.png"))?;
    if let Some(export) = benchmark::exports(&benchmark::folder()).first() {
        app.app().set_page(Page::Benchmark);
        app.app().set_frame_options(true);
        surface.save(&folder.join("benchmark-frames.png"))?;
        app.app().set_frame_options(false);
        app.show_details(&export.run_id, true);
        let replay = app.ui.global::<pengvin_gui::Replay>();
        if replay.get_shown() {
            surface.save(&folder.join("frame-replay.png"))?;
            replay.set_shown(false);
        }
        let path = folder.join("details.png");
        surface.save(&path)?;
        println!("{}", path.display());
    }
    reports::screenshots(app, surface, folder)
}

fn show_update_source(ui: &AppWindow, source: &install::UpdateSource) {
    use install::{Fetch, Host};
    let app = ui.global::<Ui>();
    app.set_update_host(match source.host {
        Host::Radicle => 0,
        Host::GitHub => 1,
        Host::GitLab => 2,
        Host::Custom => 3,
    });
    app.set_update_address(s(&source.address));
    app.set_update_fetch(match source.fetch {
        Fetch::Git => 0,
        Fetch::Gh => 1,
        Fetch::Custom => 2,
    });
    app.set_update_command(s(&source.command));
}

/// A theme change fades over from the theme on screen. The fade's start is set with the theme, so no frame shows the
/// new theme at full strength before the fade begins.
fn show_theme(ui: &AppWindow, theme: Theme, fade: std::time::Duration) {
    let ink = ui.global::<Ink>();
    if ink.get_theme() != theme && ink.get_motion() {
        if theme == ink.get_from_theme() && ink.get_fade() == 0.0 {
            // Back before any of the fade showed: the window never sees a theme change, so nothing would end the fade.
            ink.set_fade(1.0);
        } else {
            ink.set_from_theme(ink.get_theme());
            ink.set_fade(0.0);
            ink.set_fade_time(fade.as_millis() as i64);
        }
    }
    ink.set_theme(theme);
}

/// English text with values in its placeholders, in the window's language as it shows. For a banner, a status or a
/// file dialog written once from one of many places, where a property for each value would only go stale.
fn worded(ui: &AppWindow, text: &str, values: &[(&str, &str)]) -> String {
    let language = ui.global::<Locale>().get_language();
    values.iter().fold(locale::lookup(&language, text), |said, (name, value)| locale::fill(&said, name, value))
}

thread_local! {
    /// The code of the language the windows speak, for words put together in Rust away from any window.
    static SPOKEN: RefCell<String> = const { RefCell::new(String::new()) };
}

/// English text with values in its placeholders, in the language the windows speak. For a label built from parts
/// (a name and a number, a setup and a measure), which `Locale.t` could no longer find whole.
pub(crate) fn said(text: &str, values: &[(&str, &str)]) -> String {
    let language = SPOKEN.with_borrow(Clone::clone);
    values.iter().fold(locale::lookup(&language, text), |said, (name, value)| locale::fill(&said, name, value))
}

/// Gives a small window of its own the launcher's theme and language, or the defaults when its preferences can't be
/// read.
pub(crate) fn dress(ink: Ink<'_>, locale: Locale<'_>) {
    let preferences = Preferences::load().unwrap_or_else(|_| Preferences::fresh(preferences::file()));
    ink.set_theme(preferences.theme());
    speak(locale, preferences.language());
}

/// Shows a window's text in the language `code` names, the desktop's when it is empty or no longer bundled. A test's
/// window speaks English on every desktop.
pub(crate) fn speak(locale: Locale<'_>, code: &str) {
    locale.on_lookup(|code, source| locale::lookup(&code, &source).into());
    locale.on_fill(|text, name, value| locale::fill(&text, &name, &value).into());
    let code = if cfg!(test) && code.is_empty() { "en" } else { locale::chosen(code).code };
    SPOKEN.with_borrow_mut(|spoken| *spoken = code.into());
    locale.set_language(code.into());
}

/// Speaks the main window in `code`'s language and marks it in the settings' language menu.
fn show_language(ui: &AppWindow, code: &str) {
    speak(ui.global::<Locale>(), code);
    let names: Vec<slint::SharedString> =
        std::iter::once(en("System language").into()).chain(locale::languages().iter().map(|language| language.name.as_str().into())).collect();
    let app = ui.global::<Ui>();
    app.set_languages(ModelRc::new(VecModel::from(names)));
    let index = locale::languages().iter().position(|language| !code.is_empty() && language.code == code);
    app.set_language_index(index.map_or(0, |index| index as i32 + 1));
}

/// How long a theme picked by hand takes to fade in, and the Christmas theme turning itself on.
const THEME_FADE: std::time::Duration = std::time::Duration::from_millis(450);
const CHRISTMAS_FADE: std::time::Duration = std::time::Duration::from_secs(5);

/// The launcher's state around its window, wired to it and with the parts that never change filled in.
fn assemble(ui: AppWindow, preferences: Preferences, config: Option<PathBuf>, profile: Option<String>, group: Option<String>) -> Rc<App> {
    show_language(&ui, preferences.language());
    ui.global::<Ink>().set_theme(preferences.theme());
    ui.global::<Ink>().set_snow(preferences.snow());
    ui.global::<Ink>().set_christmas_splash(preferences.christmas_splash());
    show_update_source(&ui, preferences.update_source());
    ui.global::<Ui>().set_version(s(env!("CARGO_PKG_VERSION")));
    let notices = Notices {
        enabled: preferences.notify_updates(),
        channel: preferences.update_channel(),
        source: preferences.update_source().clone(),
        check_id: 0,
        check: Check::Idle,
    };
    let app = Rc::new(App {
        bindings: RefCell::default(),
        transfer: RefCell::default(),
        optimizer: RefCell::default(),
        desk: RefCell::default(),
        mods: RefCell::new(mods::Shelf::new(pengvin_core::paths::mods())),
        capture: RefCell::default(),
        replay: RefCell::default(),
        ui,
        state: RefCell::new(State {
            card_hidden: None,
            previewing: false,
            monitor_sizes: Vec::new(),
            welcome: None,
            config,
            profile,
            snapshot: None,
            reading: 0,
            activity: Activity::Idle,
            stage: String::new(),
            watch: None,
            job_id: 0,
            monitors: Vec::new(),
            monitor_names: std::collections::HashMap::new(),
            pending_quick: Default::default(),
            quick_write_token: 0,
            settle_token: 0,
            history_loading: false,
            history_pending: false,
            benchmark_report: None,
            benchmark_measured: false,
            output: Output::default(),
            progress: 0.0,
            shaders: shaders::Preparation::default(),
            failed: None,
            group: group.unwrap_or_default(),
            diagnostics: false,
            query: String::new(),
            listed: None,
            files: Vec::new(),
            opened: Opened::None,
            log_search: Arc::default(),
            level: 0,
            log_view: None,
            notices,
            preferences,
            neural: None,
            gpus: Vec::new(),
            gpu: 0,
            closing: false,
            confirming: None,
            achievements_filter: 0,
            revealed_achievements: std::collections::HashSet::new(),
            achievement_icons: std::collections::HashMap::new(),
            photos: photos::Photos::default(),
            icons_loading: false,
            space: space::Space::default(),
            first_run: true,
            settings_reset: 0,
        }),
        feed: Arc::new(Feed::default()),
        update_timer: slint::Timer::default(),
        experiment_timer: slint::Timer::default(),
        popup_timer: slint::Timer::default(),
        christmas_timer: slint::Timer::default(),
        experiment_shaders: Default::default(),
        experiments: RefCell::new(None),
        studio_data: Default::default(),
        settings: Rc::new(VecModel::default()),
    });
    APP.with(|slot| *slot.borrow_mut() = Some(app.clone()));
    app.wire();
    let shown = app.app();
    shown.set_fluxer_url(s(FLUXER_URL));
    shown.set_settings(ModelRc::from(app.settings.clone()));
    shown.set_log_levels(strings(logs::LEVELS.map(|(label, _)| label)));
    // December 25 puts on the Christmas theme once, also when it comes while the launcher is open.
    app.christmas_check();
    let me = Rc::downgrade(&app);
    app.christmas_timer.start(slint::TimerMode::Repeated, std::time::Duration::from_secs(60), move || {
        if let Some(app) = me.upgrade() {
            app.christmas_check();
        }
    });
    app
}

/// Today's local date as year, month, day.
pub fn local_date() -> (i32, u32, u32) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() as libc::time_t);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: localtime_r fills `tm` from a valid time.
    unsafe { libc::localtime_r(&now, &mut tm) };
    (tm.tm_year + 1900, (tm.tm_mon + 1) as u32, tm.tm_mday as u32)
}

/// Checks for available updates, falling back to local history when an automatic startup refresh fails offline.
fn check_available(
    mode: CheckMode,
    mut fetch: impl FnMut(bool) -> Result<install::Releases, Failure>,
) -> (Result<install::Releases, Failure>, bool, Option<Failure>) {
    let refresh = mode != CheckMode::Notify;
    match fetch(refresh) {
        Ok(releases) => (Ok(releases), refresh, None),
        Err(failure) if mode == CheckMode::AutoUpdate => match fetch(false) {
            Ok(releases) => (Ok(releases), false, Some(failure)),
            Err(_) => (Err(failure), false, None),
        },
        Err(failure) => (Err(failure), false, None),
    }
}

fn open_next(mut next: std::process::Command, exe: &Path) -> std::io::Result<()> {
    use std::io::Read;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    if !exe.parent().is_some_and(|dir| dir.join("source").is_dir()) {
        next.spawn()?;
        return Ok(());
    }
    let (mut receiver, sender) = UnixStream::pair()?;
    receiver.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
    let mut child = next.arg("--report-opened").stdin(OwnedFd::from(sender)).spawn()?;
    drop(next);
    let mut byte = [0];
    let ready = receiver.read_exact(&mut byte);
    if ready.is_ok() && byte == [1] {
        return Ok(());
    }
    let _ = child.kill();
    let _ = child.wait();
    ready.and(Err(std::io::Error::other("The launcher didn’t confirm startup.")))
}

fn report_opened() {
    use std::io::Write;
    use std::os::fd::AsFd;
    if let Ok(fd) = std::io::stdin().as_fd().try_clone_to_owned() {
        let _ = std::fs::File::from(fd).write_all(&[1]);
    }
}

fn opened(args: Args) -> Result<(), String> {
    let failed = |error: slint::PlatformError| error.to_string();
    let surface = args.screenshot.as_ref().map(|_| pengvin_gui::Offscreen::new(1280, 800)).transpose().map_err(failed)?;
    let ui = AppWindow::new().map_err(failed)?;
    // set_xdg_app_id needs a Slint context; the backend reads it when it creates the OS window on show().
    slint::set_xdg_app_id("pengvin").map_err(failed)?;
    let (preferences, refused) = match Preferences::load() {
        Ok(preferences) => (preferences, None),
        Err(failure) => (Preferences::fresh(preferences::file()), Some(failure)),
    };
    // A relative --config stays the same file for the threads that read and write it.
    let config = args.config.map(|file| std::path::absolute(&file).unwrap_or(file));
    let profile = args.profile.or_else(|| preferences.profile().filter(|name| {
        settings::resolve(config.as_deref(), None, &[]).is_ok_and(|base| base.profiles.contains(name))
    }));
    let app = assemble(ui, preferences, config, profile, args.group);
    let ui = app.app();
    if let Some(failure) = refused {
        ui.set_message(s(failure.message()));
    }
    app.show_activity();
    if args.screenshot.is_none() {
        std::thread::spawn(|| {
            let gpus = cards(pengvin_gpu::vk::context::adapters(), &driver::gpus());
            post(move |app| {
                app.show_gpus(gpus);
                app.refresh();
            });
        });
    }
    if let (Some(surface), Some(folder)) = (&surface, &args.screenshot) {
        let (config, profile) = { let state = app.state.borrow(); (state.config.clone(), state.profile.clone()) };
        app.state.borrow_mut().snapshot = Some(Snapshot::read_from(config.as_deref(), profile));
        app.fill();
        app.fill_photos(true);
        // Captures show settled frames: no opening, no transition caught halfway.
        app.ui.global::<Ink>().set_motion(false);
        app.ui.invoke_skip_intro();
        app.ui.show().map_err(failed)?;
        return screenshots(&app, surface, folder).map_err(|error| format!("{}: {error}", folder.display()));
    }
    app.refresh();
    let auto_update = !args.report_opened && app.state.borrow().preferences.auto_update();
    app.check_updates(if auto_update { CheckMode::AutoUpdate } else { CheckMode::Notify });
    let show_fluxer = !app.state.borrow().preferences.fluxer_dismissed();
    if show_fluxer {
        app.ui.invoke_skip_intro();
        app.app().set_fluxer_open(true);
    }
    // The opening starts once the first frame is on screen, so a slow first frame does not eat into it.
    let window = app.ui.as_weak();
    let mut waiting = true;
    let report = args.report_opened;
    let notified = app.ui.window().set_rendering_notifier(move |state, _| {
        if waiting && matches!(state, slint::RenderingState::AfterRendering) {
            waiting = false;
            if report { report_opened(); }
            let window = window.clone();
            slint::Timer::single_shot(std::time::Duration::ZERO, move || {
                if let Some(ui) = window.upgrade() {
                    pengvin_gui::window::fit_monitor(&ui);
                    if !show_fluxer { ui.invoke_play_intro(); }
                }
            });
        }
    });
    app.ui.show().map_err(failed)?;
    if show_fluxer {
        let saved = app.state.borrow_mut().preferences.dismiss_fluxer();
        app.preference_saved(saved);
    }
    // A renderer without frame notifications plays it straight away.
    if notified.is_err() {
        if report { slint::Timer::single_shot(std::time::Duration::ZERO, report_opened); }
        let window = app.ui.as_weak();
        slint::Timer::single_shot(std::time::Duration::ZERO, move || {
            if let Some(ui) = window.upgrade() { pengvin_gui::window::fit_monitor(&ui); }
        });
        if !show_fluxer { app.ui.invoke_play_intro(); }
    }
    app.desk.borrow_mut().live = true;
    app.read_diagnostics(true);
    let controllers = Rc::new(RefCell::new(None));
    let running = controllers.clone();
    let window = app.ui.as_weak();
    let startup = slint::spawn_local(async move {
        let Some(ui) = window.upgrade() else {
            return;
        };
        match pengvin_gui::controller::ControllerWorker::start(&ui).await {
            Ok(worker) => *running.borrow_mut() = Some(worker),
            Err(error) => tracing::warn!(%error, "launcher controller worker could not start"),
        }
    })
    .map_err(|error| error.to_string())?;
    let ran = slint::run_event_loop_until_quit().map_err(failed);
    app.close_experiments();
    app.shutdown_browser();
    startup.abort();
    drop(controllers.borrow_mut().take());
    APP.with(|slot| slot.borrow_mut().take());
    ran
}

pub fn run(args: Args) -> ExitCode {
    match opened(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("pengvin: the window cannot open: {why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: u32 = 900;
    const HEIGHT: u32 = 560;

    /// The launcher on its Settings page over a config file of its own, loaded on `profile` the way a refresh
    /// loads it.
    fn settings_window(config: &str, profile: Option<&str>, group: &str) -> (pengvin_gui::Offscreen, tempfile::TempDir, PathBuf, Rc<App>) {
        let surface = pengvin_gui::Offscreen::new(WIDTH, HEIGHT).expect("offscreen window");
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("config.toml");
        std::fs::write(&file, config).unwrap();
        let preferences = Preferences::fresh(folder.path().join("gui.json"));
        let app = assemble(AppWindow::new().unwrap(), preferences, None, profile.map(str::to_owned), Some(group.to_owned()));
        app.state.borrow_mut().config = Some(file.clone());
        refreshed(&app, &file);
        app.ui.global::<Ink>().set_motion(false);
        app.ui.invoke_skip_intro();
        app.ui.show().unwrap();
        app.app().set_page(Page::Settings);
        (surface, folder, file, app)
    }

    /// The refresh a write or a profile switch started, as far as Settings goes: the file read again on the
    /// window's profile and the page filled from it. (The rest of `fill` reads the player's log folders.)
    fn refreshed(app: &App, file: &Path) {
        let profile = app.state.borrow().profile.clone();
        app.state.borrow_mut().snapshot = Some(Snapshot::read_from(Some(file), profile));
        app.fill_settings();
    }

    /// One setting's value in a layer of the config file: the file's own, or a profile's.
    fn written(file: &Path, profile: Option<&str>, key: &str) -> Option<toml::Value> {
        let text = std::fs::read_to_string(file).unwrap();
        let mut table: toml::Table = toml::from_str(&text).unwrap();
        if let Some(profile) = profile {
            table = table.get("profile")?.get(profile)?.as_table()?.clone();
        }
        let (section, name) = key.split_once('.').unwrap();
        table.get(section)?.get(name).cloned()
    }

    #[test]
    fn optimizer_previews_without_writing_and_copies_only_into_an_unused_profile() {
        let config = "[display]\noutput = '3840x2160'\nupscaler = 'fsr4'\n[profile.play.display]\nupscaler_quality = 'balanced'\n[profile.play.audio]\nmute = true\n";
        let (_surface, _folder, file, app) = settings_window(config, Some("play"), "Graphics");
        app.state.borrow_mut().gpus.push(Adapter {
            vendor: 0x1002,
            device: 0x7550,
            name: "Radeon".into(),
            integrated: false,
            local_vram_mib: 16384,
            preference: 0,
        });
        let ui = app.ui.global::<pengvin_gui::Optimizer>();
        ui.invoke_open();
        ui.set_priority(4);
        ui.invoke_suggest();
        assert!(ui.get_reviewing());
        assert!(ui.get_changes().row_count() > 0);
        ui.set_name(s("play"));
        ui.invoke_save(true);
        assert!(ui.get_opened());
        assert!(!ui.get_note().is_empty() && !ui.get_note().contains(file.to_str().unwrap()));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), config);
        ui.set_name(s("detail"));
        ui.invoke_save(true);
        assert!(!ui.get_opened(), "{}", ui.get_note());
        let before = settings::resolve(Some(&file), Some("play"), &[])
            .unwrap()
            .settings;
        let copy = settings::resolve(Some(&file), Some("detail"), &[])
            .unwrap()
            .settings;
        assert_eq!(copy.display.output, before.display.output);
        assert_eq!(copy.display.upscaler, before.display.upscaler);
        assert_eq!(
            copy.display.upscaler_quality,
            before.display.upscaler_quality
        );
        assert_eq!(
            copy.display.frame_generation,
            before.display.frame_generation
        );
        assert!(copy.audio.mute);
        assert_ne!(copy.graphics.lod_scale, before.graphics.lod_scale);
        assert_eq!(written(&file, Some("play"), "graphics.lod_scale"), None);
        assert_eq!(written(&file, None, "graphics.lod_scale"), None);
    }

    #[test]
    fn an_import_writes_what_the_file_sets_and_with_all_picked_the_file_exactly() {
        let config = "[display]\nvsync = true\n[profile.a.display]\nhdr = true\n";
        let (_surface, folder, file, app) = settings_window(config, Some("a"), "Display");
        let given = folder.path().join("given.toml");
        std::fs::write(&given, "settings = 'pengvin'\n[display]\nfullscreen = true\n").unwrap();

        app.open_import(&given);
        assert!(app.app().get_transfer_open());
        app.app().invoke_transfer_cancel();
        app.app().invoke_transfer_apply();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), config, "a cancelled import writes nothing");

        // As offered: only what the file sets.
        app.open_import(&given);
        app.app().invoke_transfer_apply();
        assert_eq!(written(&file, Some("a"), "display.fullscreen"), Some(true.into()));
        assert_eq!(written(&file, Some("a"), "display.hdr"), Some(true.into()));
        assert_eq!(written(&file, Some("a"), "display.vsync"), None);

        // All picked: the settings the file leaves at default go back to it.
        std::fs::write(&given, "settings = 'pengvin'\n[display]\nfullscreen = false\n").unwrap();
        app.open_import(&given);
        app.app().invoke_transfer_all(true);
        app.app().invoke_transfer_apply();
        assert_eq!(written(&file, Some("a"), "display.fullscreen"), Some(false.into()));
        assert_eq!(written(&file, Some("a"), "display.hdr"), None);
        assert_eq!(written(&file, Some("a"), "display.vsync"), Some(false.into()), "the default, over the base file's value");
        assert_eq!(written(&file, None, "display.vsync"), Some(true.into()));
    }

    #[test]
    fn share_export_preselects_visual_groups_updates_live_and_edits_picks() {
        let config = "[audio]\nmute = true\n[display]\nupscaler = 'fsr4'\nhdr = true\n\
            [graphics]\npreset = 'ps5_pro'\n[discord]\nstatus = true\n";
        let (_surface, _folder, _file, app) = settings_window(config, None, "Display");
        app.state.borrow_mut().monitor_sizes = vec![Some((2560, 1440))];

        app.app().invoke_export_share();
        assert!(app.app().get_share_export_open());
        assert!(app.app().get_share_export_summary());
        assert!(app.app().get_share_export_hardware_on());
        let initial_picked = app.app().get_share_export_picked();
        let preview = app.app().get_share_export_preview().to_string();
        assert!(preview.contains("**PengVIn Config** — 2560×1440 · PS5 Pro · FSR 4 Quality"), "{preview}");
        assert!(preview.contains("**Hardware:** "), "{preview}");
        assert!(preview.contains("`PV1:"), "{preview}");

        // Audio (General) and Discord are unchecked by default, while Display & Graphics are checked.
        app.app().invoke_share_export_edit_settings();
        assert!(!app.app().get_share_export_open());
        assert!(app.app().get_transfer_open());
        let items: Vec<_> = app.app().get_transfer_items().iter().collect();
        let group_on = |name: &str| items.iter().find(|i| i.heading && i.group == name).unwrap().on;
        assert!(group_on("Display") && group_on("Graphics"));
        assert!(!group_on("General") && !group_on("Discord"));

        // Opting General in updates the count when Done returns to ShareExportModal.
        let general = items.into_iter().find(|i| i.heading && i.group == "General").unwrap();
        app.app().invoke_transfer_toggle(general, true);
        app.app().invoke_transfer_apply();
        assert!(!app.app().get_transfer_open());
        assert!(app.app().get_share_export_open());
        assert_eq!(app.app().get_share_export_picked(), initial_picked + 1);

        // Editing hardware and toggling both summary and hardware off yields a bare PV1:... token.
        app.app().invoke_share_export_set_hardware("Custom Rig".into());
        assert!(app.app().get_share_export_preview().contains("**Hardware:** Custom Rig"));
        app.app().invoke_share_export_toggle_summary(false);
        app.app().invoke_share_export_toggle_hardware(false);
        let bare = app.app().get_share_export_preview().to_string();
        assert!(bare.starts_with("PV1:") && !bare.contains('\n') && !bare.contains('`'), "{bare}");
    }

    #[test]
    fn share_import_applies_fluxer_post_to_current_and_new_profile() {
        let token = settings::transfer::encode_share(&[
            ("display.upscaler".into(), toml::Value::String("fsr4".into())),
            ("display.hdr".into(), toml::Value::Boolean(true)),
            ("graphics.preset".into(), toml::Value::String("ps5_pro".into())),
        ])
        .unwrap();
        let fluxer_post = settings::transfer::format_share_post(
            Some("2560×1440 · PS5 Pro · FSR 4 Quality · HDR"),
            Some("RX 9070 XT · 32 GB RAM"),
            &token,
        );

        let (_surface, _folder, file, app) = settings_window("[profile.existing]\n", None, "Display");

        // Rejects invalid and duplicate profile names before opening PickModal.
        app.app().invoke_import_share();
        app.app().invoke_share_import_review(fluxer_post.clone().into(), true, "Bad Name!".into(), false);
        assert!(app.app().get_share_import_open() && !app.app().get_share_import_error().is_empty());
        app.app().invoke_share_import_review(fluxer_post.clone().into(), true, "existing".into(), false);
        assert!(app.app().get_share_import_open() && app.app().get_share_import_error().contains("already exists"));

        // Import into a new profile with shared saves (default).
        app.app().invoke_share_import_review(fluxer_post.clone().into(), true, "fluxer-4k".into(), false);
        assert!(!app.app().get_share_import_open());
        assert!(app.app().get_transfer_open());
        app.app().invoke_transfer_apply();
        assert!(!app.app().get_transfer_open());
        assert_eq!(app.state.borrow().profile.as_deref(), Some("fluxer-4k"));
        assert_eq!(written(&file, Some("fluxer-4k"), "display.upscaler"), Some("fsr4".into()));
        assert_eq!(written(&file, Some("fluxer-4k"), "display.hdr"), Some(true.into()));
        assert_eq!(written(&file, Some("fluxer-4k"), "paths.saves"), None, "shared saves by default");

        // Import into a second new profile with separate saves enabled.
        app.app().invoke_import_share();
        app.app().invoke_share_import_review(fluxer_post.clone().into(), true, "isolated".into(), true);
        app.app().invoke_transfer_apply();
        assert_eq!(app.state.borrow().profile.as_deref(), Some("isolated"));
        assert!(written(&file, Some("isolated"), "paths.saves").is_some(), "separate saves written");

        // Import into the current profile (base) leaves base updated.
        app.state.borrow_mut().profile = None;
        app.state.borrow_mut().snapshot = Some(view::Snapshot::read_from(Some(&file), None));
        app.app().invoke_import_share();
        app.app().invoke_share_import_review(fluxer_post.into(), false, "".into(), false);
        assert!(app.app().get_transfer_open());
        app.app().invoke_transfer_apply();
        assert_eq!(written(&file, None, "display.upscaler"), Some("fsr4".into()));
        assert_eq!(written(&file, None, "graphics.preset"), Some("ps5_pro".into()));
    }
}

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pengvin_core::measurement::{Event, Instruments, Readings};
use pengvin_core::switch::Host;

use super::launcher::{Driver, Finished, Options, stops};
use super::{CutShort, Round, Stop, report};
use crate::run::failure::Failure;
use crate::run::{self, driver, session::Asked};
use crate::settings::{self, Flag, Precompile, Resolved, SettingsLayer};
use crate::setup::Step;

const STANDARD: [&str; 7] = [
    "graphics.preset=series_x",
    "display.output=1920x1080",
    "display.upscaler=off",
    "display.frame_generation=off",
    "display.vsync=false",
    "display.frame_interval=0",
    "audio.mute=true",
];

const DEBUG: [(&str, &[&str]); 3] = [
    (
        "NVK_DEBUG",
        &[
            "all", "ampere_v3", "bare_slots", "broad_deps", "ce_depth", "coherent", "compute_turns",
            "compute_waits", "drain_binds", "drop_zcull", "eager_root", "early_constants", "edb_bview", "every_wait", "flat_bvh",
            "four_grids", "gart", "global_ldcg", "host_indirect", "inner_coverage", "instant_early_z", "leaf_binds",
            "list_invalidate", "mme_membar", "no_cbuf", "no_compression", "no_shadow_zcull", "no_tiled_cache", "no_view_align",
            "old_header", "old_rop", "old_sampler", "old_state", "one_bvh_node", "pixel_waits", "plain_qmd", "plain_split_depth",
            "plc_depth", "push", "push_dump", "push_sync", "rebind_pages", "rebuild_commands", "reload_zcull", "reuse_addresses",
            "safe_indirect", "separate_binds", "separate_cells", "serial_bvh", "short_copies", "short_prefetch", "signal_jobs",
            "single_grid", "single_sector", "single_triangles", "slm_gart", "small_pages", "software_rays", "trash_memory", "vm",
            "wave_clock", "z_only_zcull", "zcull_less", "zero_memory",
        ],
    ),
    (
        "NAK_DEBUG",
        &[
            "annotate", "cycles", "eagerugpr", "farspills", "fewwaves", "latereads", "loosepreds", "manywaves", "nakstats", "narrowreads", "noadaptive", "nobalance", "nobusy", "nocbufsink", "nochains",
            "nodirect", "nofoldreads", "nohold", "nolift", "nooffstores", "nopark", "norepeat", "noreplay", "noretry", "noscorechoice", "nospillreuse",
            "nosqueeze", "nougpr", "nowaveindex", "orderedreads", "panic", "print", "repeatpins", "serial", "shadow_cull", "slowconvert", "spill",
            "staleloads", "strongmemory", "zeroundef",
        ],
    ),
    ("NVK_EXPERIMENTAL", &["chains_anyway", "dlss", "every_zcull_wait", "keep_sked", "late_binds", "no_latches", "one_class_waits", "shader_copies", "stage_waits", "unbounded_depth", "video"]),
];

#[derive(clap::Args)]
pub(crate) struct Args {
    #[command(flatten)]
    config: run::Config,
    #[arg(long, value_name = "FILE", help = "Where the results go. Default: pengvin-round.json in this folder, or the next free number.")]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = 75, value_parser = clap::value_parser!(u32).range(5..=240), help = "Stop starting new launches after this many minutes.")]
    minutes: u32,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=12), help = "Give up after the card stops this many times.")]
    losses: u32,
    #[arg(long, help = "Start with every option on its safe side, when you already know the card stops.")]
    known: bool,
    #[arg(long, help = "Only measure, with every option as the profile sets it: FPS at every stop, then card time by pass and shader. If the card stops, find the option that stops it and measure without it.", conflicts_with = "known")]
    fps: bool,
    #[arg(long, requires = "fps", help = "On NVK, open the title twice more after the FPS to time the waves of every shader, once with small pages.")]
    waves: bool,
    #[arg(long, value_name = "FILE", help = "Print the summary of a finished round and run nothing.", conflicts_with_all = ["out", "minutes", "losses", "known", "fps"])]
    read: Option<PathBuf>,
}

fn base(layer: &mut SettingsLayer) {
    layer.run.performance_history = Some(true);
    layer.title.mods = Some(None);
}

fn numbered(number: u32) -> PathBuf {
    if number == 1 { "pengvin-round.json".into() } else { format!("pengvin-round-{number}.json").into() }
}

fn cut_short(file: &Path, called: &str) -> Option<CutShort> {
    let wrote = file.metadata().ok()?.modified().ok()?;
    let round: Round = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    Some(CutShort {
        file: called.to_owned(),
        during: round.running?,
        kernel: super::kernel::Since::at(wrote).told(&[]),
    })
}

fn comparable(config: &mut toml::Table, top: bool) {
    config.retain(|section, value| match (section, value) {
        ("game" | "paths" | "driver", _) => true,
        ("dev", _) => !top,
        ("display", toml::Value::Table(display)) => {
            display.retain(|key, _| matches!(key, "monitor" | "window_system"));
            true
        }
        ("run", toml::Value::Table(run)) => {
            run.retain(|key, _| matches!(key, "shader_cache" | "keep_free" | "compile_keep_free" | "swap_max"));
            true
        }
        ("profile", toml::Value::Table(profiles)) if top => {
            for profile in profiles.iter_mut().filter_map(|(_, profile)| profile.as_table_mut()) {
                comparable(profile, false);
            }
            true
        }
        _ => false,
    });
}

fn copied(from: &Path, to: &Path) -> Result<(), Failure> {
    let text = match std::fs::read_to_string(from) {
        Err(why) if why.kind() == std::io::ErrorKind::NotFound && from == pengvin_core::paths::config_file() => String::new(),
        read => read.map_err(|why| Failure::Config(format!("{}: {why}", from.display())))?,
    };
    let mut config: toml::Table =
        toml::from_str(&text).map_err(|why: toml::de::Error| Failure::Config(format!("{}: {why}", from.display())))?;
    comparable(&mut config, true);
    let failed = |why: &dyn std::fmt::Display| Failure::Tool(format!("the round's settings: {why}"));
    let text = toml::to_string(&config).map_err(|why| failed(&why))?;
    std::fs::write(to, text).map_err(|why| failed(&why))
}

fn host(asked: &Asked) -> Result<(Host, BTreeMap<String, bool>, Resolved), Failure> {
    let resolved = asked.resolve()?;
    hide_places(&resolved.settings);
    let chosen = driver::Driver::choose(&resolved.settings, &driver::gpus());
    let host = settings::switch_host(&resolved.settings, &chosen);
    let mut wanted = resolved.settings.dev.gpu.clone();
    for (name, words) in &resolved.settings.driver.env {
        let words = words.split([',', ' ']).filter(|word| !word.is_empty());
        wanted.extend(words.map(|word| (format!("{}={word}", name.as_str()), true)));
    }
    Ok((host, wanted, resolved))
}

fn debugging<'a>(env: impl Iterator<Item = (&'a str, &'a str)>) -> Option<String> {
    let (mut shown, mut others) = (Vec::new(), 0);
    for (name, value) in env {
        let known = DEBUG.iter().find(|(known, _)| *known == name).map(|(_, words)| *words).unwrap_or_default();
        let words = value.split([',', ' ']).filter(|word| !word.is_empty());
        let (listed, rest): (Vec<&str>, Vec<&str>) = words.partition(|word| known.contains(word));
        others += rest.len();
        if !listed.is_empty() {
            shown.push(format!("{name}={}", listed.join(",")));
        }
    }
    if others > 0 {
        shown.push(format!("{others} driver word{} not shown", if others == 1 { "" } else { "s" }));
    }
    (!shown.is_empty()).then(|| shown.join(" and "))
}

fn hide_places(settings: &settings::Settings) {
    let paths = &settings.paths;
    let asked = [&paths.saves, &paths.cache, &paths.logs, &paths.deps].into_iter().chain(&settings.game).map(|place| place.to_path_buf());
    let own = [std::env::home_dir(), std::env::current_dir().ok(), std::env::current_exe().ok(), Some(std::env::temp_dir())];
    report::hide(asked.chain(own.into_iter().flatten()));
}

fn machine(resolved: &Resolved) -> BTreeMap<String, String> {
    let facts = crate::benchmark::provenance::collect(resolved);
    let ram = ram_gib().map(|gib| format!("{gib} GB"));
    let nouveau = std::fs::read_to_string("/sys/module/nouveau/srcversion").ok().map(|text| {
        let other = if crate::run::nouveau::current() { "" } else { ", not the one this PengVIn builds" };
        format!("{}{other}", text.trim())
    });
    let env = debugging(resolved.settings.driver.env.iter().map(|(name, value)| (name.as_str(), value.as_str())));
    [("nouveau", nouveau), ("env", env), ("gpu", facts.gpu), ("driver", facts.driver), ("cpu", facts.cpu), ("kernel", facts.kernel_release), ("ram", ram)]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), value?)))
        .collect()
}

fn ram_gib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text.lines().find_map(|line| line.strip_prefix("MemTotal:"))?.split_whitespace().next()?.parse().ok()?;
    Some((kib + (1 << 19)) >> 20)
}

pub(crate) fn run(args: &Args) -> anyhow::Result<ExitCode> {
    if let Some(file) = &args.read {
        let mut text = String::new();
        std::fs::File::open(file)?.take(256 << 20).read_to_string(&mut text)?;
        println!("{}", report::summary(&serde_json::from_str::<Round>(&text)?));
        return Ok(ExitCode::SUCCESS);
    }
    let number = (1..).find(|&number| !numbered(number).exists()).unwrap_or(1);
    let out = args.out.clone().unwrap_or_else(|| numbered(number));
    let before = match &args.out {
        Some(out) => cut_short(out, "the same file"),
        None => (number > 1).then(|| numbered(number - 1)).and_then(|file| cut_short(&file, &file.to_string_lossy())),
    };
    let failed = |why: Failure| anyhow::anyhow!("{why}");
    let folder = tempfile::Builder::new().prefix("pengvin-round-").tempdir()?;
    let config = folder.path().join("config.toml");
    let own = args.config.asked(None, None).map_err(failed)?.file.unwrap_or_else(pengvin_core::paths::config_file);
    copied(&own, &config).map_err(failed)?;
    let asked = |precompile: Precompile| -> Result<Asked, Failure> {
        let mut asked = args.config.asked(None, Some(precompile))?;
        asked.file = Some(config.clone());
        for (at, set) in STANDARD.iter().enumerate() {
            asked.flags.insert(at, Flag::set(set)?);
        }
        let mut layer = SettingsLayer::default();
        base(&mut layer);
        asked.flags.insert(0, Flag::new("round", layer));
        Ok(asked)
    };
    let (host, wanted, resolved) = host(&asked(Precompile::First).map_err(failed)?).map_err(failed)?;
    let game = run::plan::GameDir::check(&resolved.settings, &own).map_err(failed)?.path().to_owned();
    let (played, saves) = (resolved.settings.paths.saves.to_path_buf(), folder.path().join("saves"));
    let logs = resolved.settings.paths.logs.to_path_buf();
    let fresh = || -> Result<bool, Failure> {
        match std::fs::remove_dir_all(&saves) {
            Err(why) if why.kind() != std::io::ErrorKind::NotFound => {
                return Err(Failure::Tool(format!("the round's saves: {why}")));
            }
            _ => {}
        }
        run::benchmark_saves(&game, &played, &saves)
    };
    let save = |round: &Round| -> std::io::Result<()> {
        let bytes = serde_json::to_vec(round)?;
        let part = out.with_extension("part");
        std::fs::write(&part, bytes)?;
        std::fs::rename(part, &out)?;
        std::fs::File::open(&out)?.sync_all()
    };
    let kept = |round: &Round| {
        if let Err(why) = save(round) {
            eprintln!("the results so far were not saved: {why}");
        }
    };
    let mut facts = machine(&resolved);
    let dlss = dlss(host, &resolved);
    drop(resolved);
    let story = if fresh().map_err(failed)? { "their own autosave" } else { "the benchmark save" };
    facts.insert("save".into(), story.into());
    let launched = |precompile: Precompile| -> Result<Asked, Failure> {
        fresh()?;
        let mut asked = asked(precompile)?;
        let mut layer = SettingsLayer::default();
        layer.paths.saves = Some(pengvin_core::paths::Place::new(&saves));
        asked.flags.push(Flag::new("round", layer));
        Ok(asked)
    };
    let plan = if args.fps {
        let (times, minutes) = if args.waves && host == Host::Nvk { ("four or five", 25) } else { ("two or three", 15) };
        format!(
            "This opens the title {times} times and closes it by itself. Each stop's partial FPS shows here as soon as it is measured. \
             Leave the PC alone for about {minutes} minutes"
        )
    } else {
        format!("This opens the title several times and closes it by itself. Leave the PC alone for up to {} minutes", args.minutes)
    };
    println!("{plan}, and 10 to 30 more the first time, while it builds the shaders for this version.");
    if args.fps {
        println!(
            "If your card stops, it keeps going for up to {} minutes to find the option that stops it and measure without it. \
             The screen can freeze for a few seconds each time, {} times at most.",
            args.minutes, args.losses,
        );
    } else {
        println!("If your card stops, the screen can freeze for a few seconds, {} times at most.", args.losses);
    }
    if args.fps && host == Host::Nvidia && !dlss {
        println!("DLSS is not installed, so 1440p is measured with FSR 3.1. Run ./pengvin setup dlss first to measure it with DLSS.");
    }
    let shown = AtomicU64::new(0);
    let options = Options {
        asked: &launched,
        precompile: Precompile::First,
        folder: folder.path().to_owned(),
        stops: stops(),
        minutes: args.minutes,
        losses: args.losses,
        known: args.known,
        fps: args.fps,
        waves: args.waves,
        marks: true,
        hold_s: 60,
        window_ms: 2500,
        photos: true,
        target: true,
        dlss,
        logs,
        first_apart: true,
        tell: &|line| println!("{line}"),
        shaders: &|progress| {
            let tenth = 10 * progress.done / progress.total.max(1);
            if shown.swap(tenth, Relaxed) != tenth && tenth > 0 {
                println!("  shaders: {tenth}0%");
            }
        },
        permille: &|_| {},
        saved: &kept,
        done: &|round, _| kept(round),
    };
    let mut driver = Driver::new(options, host, &wanted, true);
    driver.machine(facts);
    driver.after(before);
    let round = driver.run().map_err(failed)?.round;
    save(&round)?;
    println!("\n{}", report::summary(&round));
    println!("Everything is in {}. It holds no user name or folder.", out.display());
    if let Some(before) = round.before.as_ref().filter(|_| args.out.is_none()) {
        println!("Send {} too: that one was cut short.", before.file);
    }
    Ok(ExitCode::SUCCESS)
}

fn dlss(host: Host, resolved: &Resolved) -> bool {
    host == Host::Nvidia && Step::Dlss.installed(&resolved.settings)
}

pub(crate) fn wanted(inputs: &Instruments) -> bool {
    inputs.parameters.get("round").is_some_and(|on| *on != 0)
}

fn number(inputs: &Instruments, name: &str, usual: u32) -> u32 {
    inputs.parameters.get(name).and_then(|value| u32::try_from(*value).ok()).unwrap_or(usual)
}

pub(crate) fn first_set(inputs: &Instruments) -> Vec<String> {
    if !wanted(inputs) || number(inputs, "round.known", 0) == 0 {
        return Vec::new();
    }
    super::launcher::safest(number(inputs, "round.settings", 1) != 0)
}

pub(crate) fn measure(inputs: &Instruments, precompile: Precompile) -> anyhow::Result<ExitCode> {
    let precompile = if precompile == Precompile::Off { precompile } else { Precompile::First };
    let number = |name: &str, usual: u32| number(inputs, name, usual);
    let asked = |precompile: Precompile| -> Result<Asked, Failure> {
        let mut asked = run::Config::measurement().asked(None, Some(precompile))?;
        let mut layer = SettingsLayer::default();
        base(&mut layer);
        if let Some(mute) = inputs.audio_mute {
            layer.audio.mute = Some(mute);
        }
        asked.flags.insert(0, Flag::new("round", layer));
        Ok(asked)
    };
    let failed = |why: Failure| anyhow::anyhow!("{why}");
    let (host, wanted, resolved) = host(&asked(precompile).map_err(failed)?).map_err(failed)?;
    let facts = machine(&resolved);
    let dlss = dlss(host, &resolved);
    let logs = resolved.settings.paths.logs.to_path_buf();
    drop(resolved);
    let places: Vec<Stop> = inputs
        .points
        .iter()
        .enumerate()
        .filter_map(|(at, point)| Some(Stop { name: format!("point{at}"), at: point.position? }))
        .collect();
    let options = Options {
        asked: &asked,
        precompile,
        folder: "/out".into(),
        stops: if places.is_empty() { stops() } else { places },
        minutes: number("round.minutes", 45),
        losses: number("round.losses", 1).clamp(1, 2),
        known: number("round.known", 0) != 0,
        fps: false,
        waves: number("round.waves", 0) != 0,
        marks: number("round.marks", 1) != 0,
        hold_s: number("round.hold", 60),
        window_ms: number("round.window", 2500),
        photos: false,
        target: number("round.target", 0) != 0,
        dlss,
        logs,
        first_apart: false,
        tell: &|line| eprintln!("{line}"),
        shaders: &|_| {},
        permille: &run::progress,
        saved: &|_| {},
        done: &|round, launch| {
            for rows in report::rows(round, launch, &inputs.metrics).chunks(128) {
                run::emit(Event::Readings { data: Readings { rows: rows.to_vec(), ..Readings::default() } });
            }
        },
    };
    let mut driver = Driver::new(options, host, &wanted, number("round.settings", 1) != 0);
    driver.machine(facts);
    let Finished { round, lines, whole, lost, complete } = driver.run().map_err(failed)?;
    let short = complete == Some(false);
    let mut configuration = round.settings.clone();
    let room = 256usize.saturating_sub(configuration.len());
    configuration.extend(report::words(&round).into_iter().take(room));
    if inputs.configuration {
        run::emit(Event::Readings { data: Readings { configuration, ..Readings::default() } });
    }
    for line in lines {
        println!("{line}");
    }
    if lost {
        run::emit(Event::Ended { code: Some(1), cause: None, outcome: "device_lost".into() });
    } else if short {
        run::emit(Event::Ended { code: Some(1), cause: None, outcome: "incomplete_evidence".into() });
    }
    Ok(if whole && !lost && !short { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

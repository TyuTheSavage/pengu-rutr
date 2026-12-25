use anyhow::{Context, Result, bail, ensure};
use pengvin_gpu::d3d12x::work::{Frame, Report, replay};
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(clap::Args)]
pub struct Args {
    #[command(subcommand)]
    command: Action,
}

#[derive(clap::Subcommand)]
enum Action {
    #[command(about = "Record with --set dev.frame_work=DIR --set dev.frame_work_at=60,65s+10 on a benchmark run.")]
    Replay {
        #[arg(value_name = "FILE_OR_DIR")]
        capture: PathBuf,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=1000))]
        repeat: u32,
        #[arg(
            long,
            help = "Count instructions in the replayed decisions with Valgrind Cachegrind."
        )]
        instructions: bool,
        #[arg(long, help = "Check replay decisions and Vulkan command names in order, not command arguments.")]
        verify: bool,
        #[arg(long, help = "Require a complete RADV packet count for every submitted buffer.")]
        require_pm4: bool,
    },
    #[command(about = "Recompose saved presentation layers on Vulkan and check every pixel against the reference.")]
    Present {
        #[arg(value_name = "FILE_OR_DIR")]
        capture: PathBuf,
        #[arg(long, short)]
        output: Option<PathBuf>,
        #[arg(long, value_name = "VENDOR:DEVICE")]
        gpu: Option<String>,
    },
    #[command(about = "Compare results from the same recording.")]
    Diff { before: PathBuf, after: PathBuf },
}

type Counts = BTreeMap<String, u64>;

#[cfg(feature = "launcher")]
pub(crate) fn folder(run: &str) -> PathBuf {
    crate::run::session::export_directory().join("frames").join(run)
}

#[cfg(feature = "launcher")]
pub(crate) fn rush_hour() -> String {
    use pengvin_core::measurement::rush_hour::{DURATION, SCENES};
    let mut times = Vec::new();
    for (i, (_, start)) in SCENES.iter().copied().enumerate() {
        let end = SCENES.get(i + 1).map_or(DURATION as u32, |&(_, t)| t);
        for n in 0..10 {
            let second = start + (end - start - 1) * n / 10 + 1;
            times.push(format!("{second}s+1"));
        }
    }
    times.join(",")
}

fn instructions(file: &Path) -> Result<Counts> {
    let mut counts = Counts::new();
    let mut name = String::new();
    let mut total = None;
    let mut ir = false;
    for line in BufReader::new(std::fs::File::open(file)?).lines() {
        let line = line?;
        if let Some(events) = line.strip_prefix("events:") {
            ir = events.trim() == "Ir";
        } else if let Some(symbol) = line.strip_prefix("fn=") {
            name = format!("{:#}", rustc_demangle::demangle(symbol));
        } else if let Some(summary) = line.strip_prefix("summary:") {
            total = Some(summary.trim().parse::<u64>()?);
        } else if let Some((_, value)) = line.split_once(' ')
            && !name.is_empty()
            && !line.contains('=')
            && !line.contains(':')
        {
            *counts.entry(name.clone()).or_default() += value.trim().parse::<u64>()?;
        }
    }
    let measured = counts.values().sum::<u64>();
    ensure!(
        ir && measured != 0 && total == Some(measured),
        "incomplete Cachegrind instruction counts"
    );
    Ok(counts)
}

pub(crate) fn profile(capture: &Path) -> Result<Report> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ir");
    let report = dir.path().join("replay.json");
    let status = Command::new("valgrind")
        .args([
            "--quiet",
            "--tool=cachegrind",
            "--instr-at-start=no",
            "--cache-sim=no",
            "--branch-sim=no",
        ])
        .arg(format!("--cachegrind-out-file={}", path.display()))
        .arg(std::env::current_exe()?)
        .args(["frame-work", "replay"])
        .arg(capture)
        .arg("--output")
        .arg(&report)
        .stdout(std::process::Stdio::null())
        .status()
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => anyhow::anyhow!("Counting CPU instructions requires Valgrind with Cachegrind."),
            _ => anyhow::anyhow!("Could not start Cachegrind: {error}"),
        })?;
    ensure!(status.success(), "Cachegrind exited with {status}");
    let mut report = read(&report)?;
    report.functions = instructions(&path)?;
    report
        .replayed
        .insert("cpu_instructions".into(), report.functions.values().sum());
    Ok(report)
}

fn read(path: &Path) -> Result<Report> {
    let data = std::fs::read(path).with_context(|| path.display().to_string())?;
    serde_json::from_slice(&data).with_context(|| format!("invalid report: {}", path.display()))
}

#[derive(Serialize)]
struct Change {
    before: u64,
    after: u64,
    delta: i128,
    percent: Option<f64>,
}

fn changes(a: &Counts, b: &Counts) -> BTreeMap<String, Change> {
    let mut result = BTreeMap::new();
    for name in a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))) {
        let before = a.get(name).copied().unwrap_or_default();
        let after = b.get(name).copied().unwrap_or_default();
        if before != after {
            let delta = i128::from(after) - i128::from(before);
            let percent = (before != 0).then(|| delta as f64 * 100.0 / before as f64);
            result.insert(
                name.clone(),
                Change {
                    before,
                    after,
                    delta,
                    percent,
                },
            );
        }
    }
    result
}

fn groups(a: &BTreeMap<String, Counts>, b: &BTreeMap<String, Counts>) -> BTreeMap<String, BTreeMap<String, Change>> {
    let empty = Counts::new();
    let mut result = BTreeMap::new();
    for name in a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))) {
        let change = changes(a.get(name).unwrap_or(&empty), b.get(name).unwrap_or(&empty));
        if !change.is_empty() {
            result.insert(name.clone(), change);
        }
    }
    result
}

fn diff(a: &Report, b: &Report) -> Result<serde_json::Value> {
    ensure!(
        a.recording == b.recording && a.frame == b.frame,
        "different recordings; replay the same .pvwork file in both builds"
    );
    ensure!(
        a.captured == b.captured && a.vulkan == b.vulkan && a.pm4 == b.pm4 && a.lanes == b.lanes,
        "capture counters disagree for the same recording"
    );
    ensure!(
        a.functions.is_empty() == b.functions.is_empty(),
        "only one report includes instruction counts"
    );
    Ok(serde_json::json!({
        "frame": a.frame, "recording": a.recording,
        "first_difference": a.first_difference(b),
        "replayed": changes(&a.replayed, &b.replayed),
        "regenerated_vulkan": changes(&a.regenerated_vulkan, &b.regenerated_vulkan),
        "passes": groups(&a.passes, &b.passes), "shaders": groups(&a.shaders, &b.shaders),
        "functions": changes(&a.functions, &b.functions),
    }))
}

pub(crate) fn files(dir: &Path, extension: &str) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|v| v == extension) {
            paths.push(PathBuf::from(entry.file_name()));
        }
    }
    ensure!(!paths.is_empty(), "no .{extension} files in {}", dir.display());
    paths.sort();
    Ok(paths)
}

fn compare(before: &Path, after: &Path) -> Result<serde_json::Value> {
    if !before.is_dir() && !after.is_dir() {
        return diff(&read(before)?, &read(after)?);
    }
    let names = files(before, "json")?;
    ensure!(names == files(after, "json")?, "report folders contain different files");
    let (mut a, mut b) = (Counts::new(), Counts::new());
    let mut changed = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut profiled = None;
    for name in &names {
        let left = read(&before.join(name))?;
        let right = read(&after.join(name))?;
        let delta = diff(&left, &right).with_context(|| name.display().to_string())?;
        ensure!(
            seen.insert(left.recording.clone()),
            "duplicate recording: {}",
            name.display()
        );
        ensure!(
            *profiled.get_or_insert(!left.functions.is_empty()) == !left.functions.is_empty(),
            "some frames have no instruction counts"
        );
        for (out, report) in [(&mut a, &left), (&mut b, &right)] {
            for (key, n) in &report.replayed {
                let sum = out.entry(key.clone()).or_default();
                *sum = sum.checked_add(*n).context("frame totals overflow")?;
            }
        }
        if !delta["first_difference"].is_null()
            || ["replayed", "regenerated_vulkan", "functions", "shaders", "passes"]
                .iter()
                .any(|k| delta[*k].as_object().is_some_and(|m| !m.is_empty()))
        {
            changed.push(delta);
        }
    }
    Ok(serde_json::json!({ "frames": names.len(), "totals": changes(&a, &b), "changed_frames": changed }))
}

pub(crate) fn check_packets(report: &Report) -> Result<()> {
    let captured = |name: &str| report.captured.get(name).copied().unwrap_or(0);
    let missing = captured("unmeasured_buffers");
    let unread = captured("unparsed_bytes");
    let submitted = captured("submitted_buffers");
    let measured = captured("executed_buffers");
    ensure!(
        missing == 0 && unread == 0 && submitted == measured && captured("pm4_packets") != 0,
        "frame {}: incomplete RADV coverage ({measured} recorded, {submitted} submitted, {missing} without counters, {unread} unparsed bytes)",
        report.frame
    );
    Ok(())
}

fn one(
    capture: &Path,
    output: Option<&Path>,
    repeat: u32,
    instructions: bool,
    verify: bool,
    require_pm4: bool,
) -> Result<()> {
    let (frame, hash) = Frame::read(capture).with_context(|| capture.display().to_string())?;
    let run = || {
        if instructions {
            profile(capture)
        } else {
            Ok(replay(&frame, &hash))
        }
    };
    let report = run()?;
    ensure!(report.recording == hash, "recording changed during replay");
    if require_pm4 {
        check_packets(&report)?;
    }
    if verify && let Some(reason) = report.first_mismatch.as_ref() {
        bail!("frame {} differs from the recording: {reason}", report.frame);
    }
    for iteration in 2..=repeat {
        let next = run()?;
        if report != next {
            let reason = report.first_difference(&next).unwrap_or_else(|| {
                let counts = changes(&report.functions, &next.functions);
                if let Some((name, change)) = counts.first_key_value() {
                    format!("{name}: {} -> {} instructions", change.before, change.after)
                } else {
                    "counters differ".into()
                }
            });
            bail!("replay {iteration} diverged: {reason}");
        }
    }
    if let Some(path) = output {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut writer = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer(&mut writer, &report)?;
        writer.flush()?;
        writer
            .persist_noclobber(path)
            .map_err(|e| e.error)
            .with_context(|| path.display().to_string())?;
        println!(
            "{}",
            serde_json::json!({
                "frame": report.frame, "boundary": report.boundary, "elapsed_ns": report.elapsed_ns, "runs": repeat, "checked": report.checked, "first_mismatch": report.first_mismatch,
                "captured": report.captured, "replayed": report.replayed,
            })
        );
    } else {
        serde_json::to_writer(std::io::stdout().lock(), &report)?;
        println!();
    }
    Ok(())
}

fn each(
    capture: &Path,
    output: Option<&Path>,
    extension: &str,
    mut process: impl FnMut(&Path, Option<&Path>) -> Result<()>,
) -> Result<()> {
    if !capture.is_dir() {
        if let Some(path) = output {
            ensure!(!path.try_exists()?, "{} already exists", path.display());
        }
        return process(capture, output);
    }
    let names = files(capture, "pvwork")?;
    if let Some(dir) = output {
        std::fs::create_dir_all(dir)?;
        for name in &names {
            let dest = dir.join(name.with_extension(extension));
            ensure!(!dest.try_exists()?, "{} already exists", dest.display());
        }
    }
    for name in names {
        let dest = output.map(|dir| dir.join(name.with_extension(extension)));
        process(&capture.join(&name), dest.as_deref()).with_context(|| name.display().to_string())?;
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    match args.command {
        Action::Present { capture, output, gpu } => {
            if let Some(card) = gpu {
                let mut settings = pengvin_gpu::settings::Settings::for_tools();
                settings.card = Some(card.try_into().map_err(anyhow::Error::msg)?);
                pengvin_gpu::settings::install(settings);
            }
            each(&capture, output.as_deref(), "png", |path, out| {
                let pixels = pengvin_gpu::d3d12x::work::planes::recompose(path, out).map_err(|e| anyhow::anyhow!("{e}"))?;
                println!("{}: {pixels} matching pixels", path.display());
                Ok(())
            })
        }
        Action::Diff { before, after } => {
            println!("{}", serde_json::to_string_pretty(&compare(&before, &after)?)?);
            Ok(())
        }
        Action::Replay {
            capture,
            output,
            repeat,
            instructions,
            verify,
            require_pm4,
        } => each(&capture, output.as_deref(), "json", |path, out| {
            one(path, out, repeat, instructions, verify, require_pm4)
        }),
    }
}

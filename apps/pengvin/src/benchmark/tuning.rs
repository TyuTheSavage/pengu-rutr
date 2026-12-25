use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::cli::Status;
use crate::run::{
    channel::Message,
    child::{Exit, Ran},
};

// Keep the authored moving lead-in, 30 measured seconds and two seconds of cooldown.
// The city route has one point every 125 ms. Its bytes give this test a separate identity.
fn route() -> &'static str {
    static COURSE: OnceLock<String> = OnceLock::new();
    COURSE.get_or_init(|| {
        let mut course = String::new();
        for line in include_str!("../../../../config/flight-stress.txt").lines() {
            if let Some(pose) = line.strip_prefix("p304 ") {
                course.push_str("cooldown ");
                course.push_str(pose);
            } else {
                course.push_str(line);
            }
            course.push('\n');
            if line.starts_with("p320 ") {
                break;
            }
        }
        course
    })
}

pub(crate) fn route_hash() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| pengvin_runtime::script_hook::benchmark_route_hash(route().as_bytes()))
}

pub(super) struct Trial<'a> {
    pub dir: tempfile::TempDir,
    pub gpu: (u32, u32),
    pub changes: &'a [(&'static str, toml::Value)],
    observed: Mutex<Observed>,
}

#[derive(Default)]
struct Observed {
    gpu: bool,
    wrong_gpu: bool,
    display: bool,
    started: bool,
    status: Option<Status>,
    measured_fg: Option<bool>,
    changed: bool,
    card_usage: Option<PathBuf>,
    card_peak_mib: Option<u64>,
}

impl Observed {
    // Sample the whole card alongside the title's own once-a-second samples.
    // Other applications can leave much less room than the installed VRAM.
    #[cfg(feature = "launcher")]
    fn card_usage(gpu: (u32, u32), cards: &[pengvin_core::gpu::Gpu]) -> Option<PathBuf> {
        let mut matching = cards
            .iter()
            .filter(|card| card.vendor == gpu.0 && card.device_id() == Some(gpu.1));
        let card = matching.next()?;
        // The launcher cannot distinguish two identical PCI IDs.
        if matching.next().is_some() {
            return None;
        }
        let used = card.sysfs.join("mem_info_vram_used");
        used.is_file().then_some(used)
    }

    /// `reported` is the title's own reading, for a kernel driver without the card's `mem_info_vram_used`.
    fn sample_card(&mut self, reported: Option<u64>) {
        let read = |path| std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok();
        let used = self.card_usage.as_ref().map_or(reported, read);
        self.card_peak_mib = self.card_peak_mib.max(used.map(|bytes| bytes >> 20));
    }

    fn matches_generation(&self, reported: Option<bool>) -> bool {
        self.started
            && !self.changed
            && self
                .measured_fg
                .is_none_or(|active| Some(active) == reported)
    }
}

impl Trial<'_> {
    // Provenance starts with requested values. Require actual reports before trusting them.
    pub(super) fn observe(&self, message: &Message) {
        match message {
            Message::BenchmarkGpu { vendor, device, .. } => {
                let mut seen = self.observed.lock().unwrap();
                seen.gpu = true;
                seen.wrong_gpu |= (*vendor, *device) != self.gpu;
            }
            Message::BenchmarkRun { payload, .. } => match payload.as_ref() {
                Message::BenchmarkStarted { .. } => self.observed.lock().unwrap().started = true,
                Message::BenchmarkEvent { event } => {
                    if let super::EventKind::Resources { card_vram_bytes, .. } = event.kind {
                        self.observed.lock().unwrap().sample_card(card_vram_bytes);
                    }
                }
                _ => {}
            },
            // Frame generation can start during warmup. For external upscalers
            // the display reports at measure-open and measure-close sample the
            // active presenter. The final report carries the state at stop.
            Message::BenchmarkDisplay {
                upscaler,
                frame_generation,
                ..
            } => {
                let mut seen = self.observed.lock().unwrap();
                seen.display |= !upscaler.is_empty();
                if seen.started
                    && seen
                        .measured_fg
                        .replace(*frame_generation)
                        .is_some_and(|was| was != *frame_generation)
                {
                    seen.changed = true;
                }
            }
            _ => {}
        }
    }

    // The host can publish a result at flush, before the child exits. A
    // subsequent crash invalidates even a complete or displayed-only result.
    pub(super) fn ended(&self, status: Status, run: Option<&Ran>) {
        self.observed.lock().unwrap().status = run
            .filter(|ran| ran.exit == Exit::Code(0) && ran.stop.is_none())
            .map(|_| status);
    }
}

/// Return the trial report and optional whole-card peak in MiB. The report
/// itself retains the benchmark's per-process VRAM definition.
#[cfg(feature = "launcher")]
pub(crate) fn measure(
    original: &str,
    profile: Option<&str>,
    gpu: (u32, u32),
    changes: &[(&'static str, toml::Value)],
    full: bool,
    reporter: &crate::run::Reporter,
) -> anyhow::Result<(super::Report, Option<u64>)> {
    use super::cli;
    use std::fs;

    let trial = Trial {
        dir: tempfile::tempdir()?,
        gpu,
        changes,
        observed: Mutex::new(Observed {
            card_usage: Observed::card_usage(gpu, &pengvin_core::gpu::gpus()),
            ..Default::default()
        }),
    };
    let config = trial.dir.path().join("config.toml");
    fs::write(&config, original)?;
    let mut cli = cli::from_gui(Some(&config), profile).map_err(anyhow::Error::msg)?;
    cli.allow_fg = true;
    if !full {
        let path = trial.dir.path().join("city.txt");
        fs::write(&path, route())?;
        cli.route = Some(path);
    }
    let code = cli::launch(&cli, reporter, Some(&trial))
        .map_err(|why| anyhow::anyhow!("{}", why.message()))?;
    let card_peak_mib = trial.observed.lock().unwrap().card_peak_mib;
    Ok((finish(trial, code, full)?, card_peak_mib))
}

#[cfg(feature = "launcher")]
#[derive(Debug, thiserror::Error)]
#[error("{0:.1} displayed FPS. Rendered FPS is unavailable, so tuning stopped.")]
pub(crate) struct DisplayedOnly(pub f64);

#[cfg(feature = "launcher")]
pub(crate) fn missing_rendered(displayed: Option<f64>) -> anyhow::Error {
    match displayed {
        Some(fps) => DisplayedOnly(fps).into(),
        None => anyhow::anyhow!("Rendered FPS is unavailable with these settings."),
    }
}

#[cfg(feature = "launcher")]
fn finish(
    trial: Trial<'_>,
    code: std::process::ExitCode,
    full: bool,
) -> anyhow::Result<super::Report> {
    use anyhow::ensure;
    use std::{fs, process::ExitCode};

    let seen = trial.observed.into_inner().unwrap();
    // An unpaced FSR presenter can complete the route with only displayed
    // timestamps. The CLI correctly treats NoPresentProgress as a failed test.
    ensure!(
        (code == ExitCode::SUCCESS && seen.status == Some(Status::Completed))
            || (code == ExitCode::FAILURE && seen.status == Some(Status::NoPresentProgress)),
        "The test did not finish. Check the launcher log."
    );
    ensure!(
        seen.gpu && !seen.wrong_gpu && seen.display,
        "Couldn’t confirm the graphics card and display settings."
    );
    let mut files = fs::read_dir(trial.dir.path().join("reports"))?;
    let path = files
        .next()
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("No benchmark result."))?
        .path();
    ensure!(
        files.next().is_none(),
        "The benchmark restarted. Please retest."
    );
    let report: super::Report = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        seen.matches_generation(report.evidence.provenance.frame_generation),
        "Frame generation changed during testing."
    );
    if seen.status == Some(Status::NoPresentProgress) {
        // Lost presents invalidate scoring, but do not erase displayed timestamps.
        let shown = super::stats::summarize_shown(&report.evidence);
        return Err(missing_rendered(shown.map(|stats| stats.mean_fps)));
    }
    validate(&report.evidence, full)?;
    Ok(report)
}

#[cfg(feature = "launcher")]
fn validate(evidence: &super::Evidence, full: bool) -> anyhow::Result<()> {
    use super::{EventKind, FlushOutcome, RunOutcome, stats};
    use anyhow::ensure;
    let expected = if full {
        pengvin_runtime::script_hook::builtin_benchmark_route_hash()
    } else {
        route_hash().to_owned()
    };
    ensure!(
        evidence
            .route_hash
            .as_ref()
            .is_some_and(|h| h.0 == expected),
        "The benchmark route changed."
    );
    let duration = if full {
        pengvin_core::measurement::rush_hour::DURATION as u64
    } else {
        30
    };
    ensure!(
        stats::measured_window(evidence)
            .is_some_and(|w| w.duration_ns().abs_diff(duration * 1_000_000_000) < 1_000_000_000)
            && evidence.events.iter().any(|e| matches!(
                e.kind,
                EventKind::RunEnded {
                    outcome: RunOutcome::Completed
                }
            ))
            && evidence.events.iter().any(|e| matches!(
                e.kind,
                EventKind::Flush {
                    outcome: FlushOutcome::Complete,
                    lost_events: 0
                }
            )),
        "Incomplete measurements. Please retest."
    );
    Ok(())
}

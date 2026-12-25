use std::path::PathBuf;

use super::{App, Candidate, Machine, Reading, Review, s};
use super::super::said;
use pengvin_gui::locale::en;
use crate::{
    benchmark::{self, Report},
    run::{Reporter, child},
    settings::{FrameGeneration, Settings},
};
use anyhow::{Result, ensure};

pub(in crate::gui) struct Job {
    config: PathBuf,
    original: String,
    profile: Option<String>,
    source: Settings,
    current: super::model::Current,
    machine: Machine,
    review: Review,
    limit: usize,
    full: bool,
}

pub(in crate::gui) struct Outcome {
    review: Review,
    note: String,
}

impl Candidate {
    fn reading(
        self,
        source: &Settings,
        report: &Report,
        card_peak_mib: Option<u64>,
    ) -> Result<Reading> {
        let p = &report.evidence.provenance;
        let mut display = source.display.clone();
        display.upscaler = self.upscaler;
        display.upscaler_quality = self.quality;
        let provider =
            benchmark::provenance::upscaler_name(&display, display.fidelityfx().preset());
        ensure!(
            p.output_extent_px == Some(self.size.into())
                && p.render_extent_px == Some(self.render.into())
                && p.upscaler.as_deref() == Some(&provider)
                && p.frame_generation == Some(self.generation != FrameGeneration::Off)
                && (self.generation == FrameGeneration::Off
                    || report
                        .evidence
                        .launch_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| {
                            snapshot.requested_generation(
                                self.generation,
                                source.display.frame_generation_frames.get(),
                            )
                        })),
            en("The resolution, upscaler or frame generation changed during testing.")
        );
        let shown = benchmark::stats::summarize_shown(&report.evidence);
        let displayed = shown.as_ref().map(|stats| stats.mean_fps);
        let stats = report
            .statistics
            .as_ref()
            .ok_or_else(|| benchmark::tuning::missing_rendered(displayed))?;
        ensure!(
            stats.mean_fps.is_finite() && stats.mean_fps > 0.,
            en("Missing rendered FPS.")
        );
        let measured = benchmark::stats::diagnose(&report.evidence)
            .segments
            .into_iter()
            .find(|s| s.segment == benchmark::Segment::Measured)
            .ok_or_else(|| anyhow::anyhow!("Missing measured frame times."))?;
        let hitches = measured.stutter_count.unwrap_or_default();
        let shader_hitch = hitches == 1
            && measured
                .worst_frames
                .first()
                .and_then(|f| f.work)
                .is_some_and(|w| w.urgent_compiles > 0 || w.urgent_links > 0);
        Ok(Reading {
            average: stats.mean_fps,
            low: stats.low_1_percent_fps,
            displayed,
            pacing_ms: shown
                .filter(|s| self.generation != FrameGeneration::Off && s.interval_count >= 100)
                .map(|s| s.pacing_p95_delta_ms),
            hitches,
            worst_ms: stats.max_frame_ms,
            shader_hitch,
            peak_vram_mib: stats.sampled_peak_vram_bytes.map(|bytes| bytes >> 20),
            card_peak_mib,
        })
    }
}

impl Job {
    pub(in crate::gui) fn run(mut self, reporter: &Reporter) -> Outcome {
        let result = self.test(
            |job, candidate, pass| {
                // Said on the window's thread, which knows the window's language.
                let (full, original, limit) = (job.full, candidate.original, job.limit);
                super::super::post(move |app| {
                    let (pass, limit) = (pass.to_string(), limit.to_string());
                    let label = match (full, original) {
                        (true, true) => said(en("Current settings in Rush hour"), &[]),
                        (true, false) => said(en("Verifying with Rush hour"), &[]),
                        (false, true) => said(en("Current settings · {pass} of {limit}"), &[("pass", &pass), ("limit", &limit)]),
                        (false, false) => said(en("City test {pass} of {limit}"), &[("pass", &pass), ("limit", &limit)]),
                    };
                    app.optimizer_ui().set_progress(s(label));
                });
                let gpu = &job.machine.gpu;
                let edits = candidate.edits(&job.source, &job.machine, &job.current);
                let (report, card_peak_mib) = benchmark::tuning::measure(
                    &job.original,
                    job.profile.as_deref(),
                    (gpu.vendor, gpu.device),
                    &edits,
                    job.full,
                    reporter,
                )?;
                candidate.reading(&job.source, &report, card_peak_mib)
            },
            child::stopped,
        );
        let note = match result {
            Ok(()) => String::new(),
            Err(error) => error.to_string(),
        };
        Outcome {
            review: self.review,
            note,
        }
    }

    fn test(
        &mut self,
        measure: impl Fn(&Self, Candidate, usize) -> Result<Reading>,
        stopped: impl Fn() -> bool,
    ) -> Result<()> {
        let compare_full = self.full && self.review.compare_full();
        let mut candidate = if compare_full {
            self.review.search.original.expect("tested current profile")
        } else {
            self.review.shown
        };
        for pass in 1..=self.limit {
            if stopped() {
                break;
            }
            let current = match std::fs::read_to_string(&self.config) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                other => other?,
            };
            ensure!(
                self.original == current,
                en("Settings changed. Reopen the optimizer.")
            );
            let reading = measure(self, candidate, pass)?;
            if stopped() {
                break;
            }
            ensure!(
                reading.metric(self.review.search.goal).is_some(),
                en("Too few rendered frames for a 1% low. Try average FPS.")
            );
            if self.full {
                if compare_full {
                    self.review.verified_current = Some(reading);
                } else {
                    self.review.verified = Some(reading);
                    self.review.verified_current = None;
                }
                break;
            }
            // Test the proposal first. A comparison uses one slot of the same
            // batch and must never launch a profile with known crash settings.
            let compare = pass == 1
                && self.limit > 1
                && !candidate.original
                && self.review.search.comparison().is_none()
                && !candidate
                    .edits(&self.source, &self.machine, &self.current)
                    .is_empty()
                && !(self.source.display.full_reflections && self.source.display.ray_regeneration)
                && !self
                    .current
                    .iter()
                    .any(|(key, value)| crate::graphics_ui::warning(key, Some(value)).is_some());
            self.review.clear_verification();
            let search = &mut self.review.search;
            search.results.retain(|(c, _)| *c != candidate);
            search.results.push((candidate, reading));
            self.review.shown = search.best().expect("a valid measurement");
            if compare && let Some(original) = search.original {
                candidate = original;
                continue;
            }
            let Some(next) = search.next() else { break };
            candidate = next;
        }
        Ok(())
    }
}

impl App {
    pub(in crate::gui) fn tuning_job(&self, full: bool, automatic: bool) -> Job {
        let borrow = self.optimizer.borrow();
        let dialog = borrow.as_ref().expect("optimizer open");
        let ui = self.optimizer_ui();
        ui.set_note(s(""));
        ui.set_progress(s(en("Preparing test…")));
        Job {
            config: dialog.source.file.clone(),
            original: dialog.original.clone(),
            profile: dialog.source.profile.clone(),
            source: dialog.source.settings.clone(),
            current: dialog.current.clone(),
            machine: dialog.machine.clone(),
            review: dialog.review.clone().expect("recommendation shown"),
            limit: if full || !automatic {
                1
            } else {
                ui.get_limit().clamp(1, 10) as usize
            },
            full,
        }
    }

    pub(in crate::gui) fn finish_tuning(&self, outcome: Outcome, stopped: bool) {
        let mut borrow = self.optimizer.borrow_mut();
        let Some(dialog) = borrow.as_mut() else {
            return;
        };
        let ui = self.optimizer_ui();
        dialog.review = Some(outcome.review);
        dialog.show(&ui);
        if stopped {
            ui.set_note(s(en("Test stopped. Your profile is unchanged.")));
        } else if !outcome.note.is_empty() {
            ui.set_note(s(outcome.note));
        }
    }
}

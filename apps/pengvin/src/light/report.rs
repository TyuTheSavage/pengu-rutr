use std::fmt;

use pengvin_core::bench_stats::summarize_intervals;
use pengvin_core::config::en;
use pengvin_gpu::light::{Stage, Timing};
use serde::Serialize;

use super::{Capture, SECOND};

#[derive(Default, Serialize)]
pub struct Report {
    pub headline: String,
    pub evidence: String,
    /// `evidence` before its values went in, and those by name, for a window in another language.
    #[serde(skip)]
    pub wording: (&'static str, Vec<(&'static str, String)>),
    pub confidence: String,
    pub fps: Option<f64>,
    pub p99_ms: Option<f64>,
    pub max_ms: Option<f64>,
    pub hitches: usize,
    pub facts: Vec<(&'static str, String)>,
    /// The facts whose unit has words: the label, the text the value goes in, and the value.
    #[serde(skip)]
    pub units: Vec<(&'static str, &'static str, String)>,
    pub settings: Vec<(&'static str, String)>,
}

impl fmt::Display for Report {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(out, "{}", self.headline)?;
        if !self.evidence.is_empty() {
            writeln!(out, "{}", self.evidence)?;
        }
        if !self.confidence.is_empty() {
            writeln!(out, "Confidence: {}", self.confidence)?;
        }
        if let Some(fps) = self.fps {
            writeln!(out, "Native FPS: {fps:.1}")?;
        }
        if let Some(ms) = self.p99_ms {
            writeln!(out, "P99: {ms:.2} ms")?;
        }
        if let Some(ms) = self.max_ms {
            writeln!(out, "Worst frame: {ms:.2} ms")?;
        }
        writeln!(out, "Hitches: {}", self.hitches)?;
        for (label, value) in self.facts.iter().chain(&self.settings) {
            writeln!(out, "{label}: {value}")?;
        }
        Ok(())
    }
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0., 0u64), |(sum, n), v| (sum + v, n + 1));
    (n > 0).then(|| sum / n as f64)
}

impl Capture {
    pub fn intervals(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.frames
            .iter()
            .zip(self.frames.iter().skip(1))
            .map(|(a, b)| (b.at_us, b.at_us.saturating_sub(a.at_us)))
    }

    pub fn report(&self) -> Report {
        let mut report = Report {
            headline: en("Not enough frames").into(),
            ..Report::default()
        };
        let Some(summary) =
            summarize_intervals(self.intervals().map(|(_, us)| us.saturating_mul(1000)))
        else {
            return report;
        };
        report.fps = Some(summary.mean_fps);
        report.max_ms = Some(summary.max_frame_ms);
        report.p99_ms = summary.p99_frame_ms;
        let threshold = (2. * summary.median_frame_ms).max(summary.median_frame_ms + 8.);
        report.hitches = self
            .intervals()
            .filter(|(_, us)| *us as f64 > threshold * 1000.)
            .count();
        let first = &self.frames[0];
        let last = &self.frames[self.frames.len() - 1];
        let duration = last.at_us.saturating_sub(first.at_us);
        let third = duration / 3;
        let fps = |a, b| {
            mean(
                self.intervals()
                    .filter(|(end, _)| *end >= a && *end <= b)
                    .map(|(_, us)| us as f64),
            )
            .filter(|v| *v > 0.)
            .map(|us| 1e6 / us)
        };
        let trend = fps(first.at_us, first.at_us + third).zip(fps(last.at_us - third, last.at_us));
        let times = || self.frames.iter().skip(1).filter_map(|f| f.timing);
        let compiles = times()
            .map(|t| u64::from(t.urgent_compiles) + u64::from(t.urgent_links))
            .sum::<u64>();
        let late_compiles = self
            .intervals()
            .zip(self.frames.iter().skip(1))
            .filter(|((_, us), f)| {
                *us as f64 > threshold * 1000.
                    && f.timing
                        .is_some_and(|t| t.urgent_compiles != 0 || t.urgent_links != 0)
            })
            .count();
        let avg = |value: fn(Timing) -> u32| mean(times().map(|t| value(t) as f64 / 1000.));
        let gap = self
            .samples
            .back()
            .map_or(0, |(at, _)| at.saturating_sub(last.at_us));
        let samples = || {
            self.samples
                .iter()
                .filter(|(at, _)| (first.at_us..=last.at_us).contains(at))
                .map(|(_, s)| s)
        };
        let loads = samples().filter_map(|s| s.gpu_percent.filter(|p| *p <= 100));
        let gpu_samples = loads.clone().count();
        let gpu = mean(loads.map(|v| v as f64));
        let min_free = samples().filter_map(|s| s.vram_free_mib).min();
        let start = samples().next();
        let end = samples().next_back();
        let skips = start.zip(end).map_or(0, |(a, b)| {
            b.pager_budget_skips.saturating_sub(a.pager_budget_skips)
        });
        let pressure = samples()
            .filter(|s| s.vram_free_mib.is_some_and(|m| m < 512))
            .count();
        let frame_ms = 1000. / summary.mean_fps;
        let limiter = avg(|t| t.limiter_us).unwrap_or_default();
        let cpu = avg(|t| t.sim_cpu_us).unwrap_or_default();
        let (missing, missed_gpu) = self
            .losses
            .iter()
            .fold((0_u64, 0_u64), |(a, b), (_, x, y)| {
                (a.saturating_add(*x), b.saturating_add(*y))
            });
        let mut tail = (gap >= 2 * SECOND).then(|| format!("{:.1} s", gap as f64 / SECOND as f64));
        let (title, confidence, wording) = if missing > 0 {
            (
                en("Incomplete capture"),
                "",
                (en("{count} frame samples missing. Timings may include gaps."), vec![("count", missing.to_string())]),
            )
        } else if self.interrupted {
            (
                en("Capture interrupted"),
                "",
                (en("The session ended before the capture finished."), Vec::new()),
            )
        } else if duration < SECOND * 2 || summary.interval_count < 30 {
            (
                en("Short capture"),
                "",
                (en("Too few frames to identify a bottleneck."), Vec::new()),
            )
        } else if pressure >= 3 && skips > 0 {
            (
                en("Possible VRAM pressure"),
                "Moderate",
                (
                    en("VRAM fell to {free} MiB free. Streaming skipped {count} allocations to stay within budget."),
                    vec![("free", min_free.unwrap_or_default().to_string()), ("count", skips.to_string())],
                ),
            )
        } else if late_compiles > 0 && late_compiles * 2 >= report.hitches {
            (
                en("Shader work coincided with hitches"),
                "Moderate",
                (
                    en("Urgent compiles or links occurred in {count} of {total} late frames."),
                    vec![("count", late_compiles.to_string()), ("total", report.hitches.to_string())],
                ),
            )
        } else if limiter > frame_ms * 0.25 {
            (
                en("Frame pacing is holding frames"),
                "High",
                (en("The frame limiter waited {time} ms per frame on average."), vec![("time", format!("{limiter:.1}"))]),
            )
        } else if let Some(busy) = gpu.filter(|p| *p >= 95. && gpu_samples >= 4) {
            (
                en("Possible GPU bottleneck"),
                "Moderate",
                (en("The GPU was {percent}% busy on average across all applications."), vec![("percent", format!("{busy:.0}"))]),
            )
        } else if cpu > frame_ms * 0.85 && gpu_samples >= 4 && gpu.is_some_and(|p| p < 85.) {
            (
                en("Possible simulation bottleneck"),
                "Moderate",
                (
                    en("The simulation thread used {cpu} ms of CPU time per {frame} ms frame."),
                    vec![("cpu", format!("{cpu:.1}")), ("frame", format!("{frame_ms:.1}"))],
                ),
            )
        } else if let Some((early, late)) =
            trend.filter(|(a, b)| *b < a * 0.85 && duration >= 12 * SECOND)
        {
            (
                en("Native frame rate fell"),
                "Low",
                (
                    en("{early} FPS in the first third and {late} in the last. The cause is unclear."),
                    vec![("early", format!("{early:.1}")), ("late", format!("{late:.1}"))],
                ),
            )
        } else if let Some(time) = tail.take() {
            (
                en("Frames stopped"),
                "",
                (en("No frames in the last {time}."), vec![("time", time)]),
            )
        } else {
            (en("No clear bottleneck"), "", {
                let n = self.intervals().filter(|(_, us)| *us > 50_000).count();
                let text = match n {
                    0 => en("Median frame time was {median} ms. No frames exceeded 50 ms."),
                    1 => en("Median frame time was {median} ms. One frame exceeded 50 ms."),
                    _ => en("Median frame time was {median} ms. {count} frames exceeded 50 ms."),
                };
                (text, vec![("median", format!("{:.1}", summary.median_frame_ms)), ("count", n.to_string())])
            })
        };
        report.headline = title.into();
        report.confidence = confidence.into();
        report.evidence = wording.1.iter().fold(wording.0.to_owned(), |text, (name, value)| text.replace(&format!("{{{name}}}"), value));
        report.wording = wording;
        let facts = &mut report.facts;
        let units = &mut report.units;
        let mut per = |facts: &mut Vec<_>, label, text: &'static str, value: String| {
            facts.push((label, text.replace("{value}", &value)));
            units.push((label, text, value));
        };
        if let Some(time) = tail {
            facts.push((en("No frames at the end"), time));
        }
        if missed_gpu > 0 {
            facts.push((en("Unavailable GPU samples"), missed_gpu.to_string()));
        }
        if self.reduced {
            facts.push((en("Detail"), en("Subsampled to fit the file limit").into()));
        }
        if let Some((a, b)) = trend {
            facts.push((en("First vs. last third"), format!("{a:.1} → {b:.1} FPS")));
        }
        if let Some((a, b)) = self
            .session
            .iter()
            .find(|w| w.frames >= 30)
            .zip(self.session.iter().rev().find(|w| w.frames >= 30))
            && a.end_us < b.start_us
            && a.end_us > a.start_us
            && b.end_us > b.start_us
        {
            let rate = |w: &super::Window| w.frames as f64 * 1e6 / (w.end_us - w.start_us) as f64;
            facts.push((en("Session FPS"), format!("{:.1} → {:.1}", rate(a), rate(b))));
        }
        facts.push((
            en("Generated"),
            last.generated.saturating_sub(first.generated).to_string(),
        ));
        let confirmed = last.confirmed.saturating_sub(first.confirmed);
        facts.push((
            en("Confirmed on screen"),
            if confirmed > 0 {
                confirmed.to_string()
            } else {
                en("Not confirmed").into()
            },
        ));
        if times().next().is_some() {
            facts.push((en("Urgent shader jobs"), compiles.to_string()));
        }
        for (label, ms) in [
            (en("Simulation CPU"), avg(|t| t.sim_cpu_us)),
            (en("Sim to present"), avg(|t| t.sim_to_present_us)),
            (en("Queue wait"), avg(|t| t.queue_us)),
            (en("Display wait"), avg(|t| t.display_wait_us)),
            (en("GPU flip wait"), avg(|t| t.flip_wait_us)),
            (en("GPU fence wait"), avg(|t| t.fence_us)),
            (en("Acquire"), avg(|t| t.acquire_us)),
            (en("Present call"), avg(|t| t.present_us)),
            (en("Limiter"), Some(limiter)),
            (en("Anti-Lag"), avg(|t| t.anti_lag_us)),
        ] {
            if let Some(ms) = ms.filter(|ms| *ms >= 0.001) {
                per(facts, label, en("{value} ms/frame"), format!("{ms:.2}"));
            }
        }
        if let Some(us) = mean(times().filter_map(|t| t.feed_host_us).map(f64::from)) {
            per(facts, en("Mean Feed host time"), en("{value} ms/frame"), format!("{:.2}", us / 1000.));
        }
        if let Some(calls) = mean(times().filter_map(|t| t.dispatch_x_calls).map(f64::from)) {
            per(facts, en("Mean DispatchX"), en("{value} calls/frame"), format!("{calls:.2}"));
        }
        for (stage, label) in [
            (Stage::Pacer, en("GPU busy (pacer)")),
            (Stage::GraphicsBatch, en("Graphics batch")),
            (Stage::ComputeBatch, en("Compute batch")),
            (Stage::Composition, en("Present pass")),
        ] {
            if let Some(us) = mean(
                self.gpu
                    .iter()
                    .filter(|s| s.stage == stage)
                    .map(|s| s.duration_us as f64),
            ) {
                per(facts, label, en("{value} ms/sample"), format!("{:.3}", us / 1000.));
            }
        }
        if let Some(delay) = mean(
            self.gpu
                .iter()
                .filter_map(|g| g.queue_delay_us)
                .map(|us| us as f64 / 1000.),
        ) {
            per(facts, en("GPU queue delay"), en("{value} ms/sample"), format!("{delay:.2}"));
        }
        if let Some(p) = gpu {
            facts.push((en("GPU busy"), format!("{p:.0}%")));
        }
        if let Some(mib) = min_free {
            facts.push((en("Lowest free VRAM"), format!("{mib} MiB")));
        }
        for (label, value, unit) in [
            (
                en("GPU clock"),
                (|s: &super::System| s.gpu_mhz) as fn(&super::System) -> Option<u64>,
                "MHz",
            ),
            (en("GPU power"), |s| s.gpu_watts, "W"),
            (en("GPU temperature"), |s| s.gpu_celsius, "°C"),
        ] {
            if let Some(v) = mean(samples().filter_map(value).map(|v| v as f64)) {
                facts.push((label, format!("{v:.0} {unit}")));
            }
        }
        let settings = &mut report.settings;
        settings.push(("PengVIn", format!("{} ({})", self.version, self.build)));
        settings.push(("CPU", self.cpu.clone()));
        if let Some(s) = end.or_else(|| self.samples.back().map(|(_, s)| s)) {
            settings.push((en("CPU affinity"), s.affinity.clone()));
            settings.push((en("Console"), s.console.clone()));
            settings.push(("GPU", s.gpu.clone()));
            if let Some(v) = s.driver_version {
                settings.push((en("Vulkan driver"), format!("{v:#x}")));
            }
            let dims = |[w, h]: [u32; 2]| format!("{w} × {h}");
            if s.output[0] > 0 {
                settings.push((en("Output"), dims(s.output)));
            }
            if s.interval_us > 0 {
                settings.push((
                    en("Target rate"),
                    format!("{:.1} FPS", 1e6 / s.interval_us as f64),
                ));
            }
            if s.render[0] > 0 {
                settings.push((en("Render"), dims(s.render)));
            }
            settings.push((
                en("Upscaler"),
                s.upscaler.clone().unwrap_or_else(|| en("Not detected").into()),
            ));
            settings.push((
                en("Frame generation"),
                s.frame_generation.clone().unwrap_or_else(|| en("Off").into()),
            ));
            settings.push((en("Frame start"), s.frame_start.clone()));
            settings.push(("HDR", if s.hdr { en("On") } else { en("Off") }.into()));
            settings.push((en("VSync"), if s.vsync { en("On") } else { en("Off") }.into()));
            let changes = samples()
                .zip(samples().skip(1))
                .filter(|(a, b)| {
                    a.output != b.output
                        || a.render != b.render
                        || a.frame_start != b.frame_start
                        || a.upscaler != b.upscaler
                        || a.frame_generation != b.frame_generation
                        || a.interval_us != b.interval_us
                        || a.vsync != b.vsync
                        || a.hdr != b.hdr
                })
                .count();
            if changes > 0 {
                settings.push((en("Display changes"), changes.to_string()));
            }
            if let Some(a) = start {
                for (key, pair) in [
                    (en("Read from disk"), a.disk_read_bytes.zip(s.disk_read_bytes)),
                    (
                        en("Uploaded to VRAM"),
                        Some((a.pager_upload_bytes, s.pager_upload_bytes)),
                    ),
                    (
                        en("CPU copies to VRAM"),
                        Some((a.pager_cpu_bytes, s.pager_cpu_bytes)),
                    ),
                ] {
                    if let Some((from, to)) = pair
                        && to > from
                    {
                        facts.push((key, format!("{:.1} MiB", (to - from) as f64 / 1048576.)));
                    }
                }
                for (key, pair) in [
                    (en("Free VRAM"), a.vram_free_mib.zip(s.vram_free_mib)),
                    ("GTT", a.gtt_mib.zip(s.gtt_mib)),
                    (
                        en("Read buffers"),
                        a.stream_buffers_mib.zip(s.stream_buffers_mib),
                    ),
                    (en("Process VRAM"), a.process_vram_mib.zip(s.process_vram_mib)),
                    (
                        en("Texture gaps"),
                        a.texture_fragmented_mib.zip(s.texture_fragmented_mib),
                    ),
                    (en("Process RAM"), a.rss_mib.zip(s.rss_mib)),
                ] {
                    if let Some((from, to)) = pair {
                        facts.push((key, format!("{from} → {to} MiB")));
                    }
                }
            }
        }
        report
    }
}

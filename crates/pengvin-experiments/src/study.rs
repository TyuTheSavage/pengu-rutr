use crate::model::{Config, DAY_US, Experiment, Settings, printable};
use anyhow::{Result, ensure};
use pengvin_core::measurement::{
    Instruments, Readings,
    instruments::{Reading, Reduction},
};

const LIVE_READINGS: usize = 1 << 20;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
}

impl std::fmt::Display for Scalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bool(v) => v.fmt(f),
            Self::Integer(v) => v.fmt(f),
            Self::Float(v) => v.fmt(f),
            Self::Text(v) => v.fmt(f),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precompile {
    First,
    All,
    Off,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub name: String,
    pub unit: String,
    #[serde(default)]
    pub phase: Phase,
    #[serde(default)]
    pub reduce: Reduce,
    #[serde(default)]
    pub window: Window,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    #[default]
    Full,
    Measured,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Run,
    Prepare,
    Probe,
    Diagnostic,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reduce {
    #[default]
    Median,
    Mean,
    Sum,
    Min,
    Max,
    Last,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispatchPlan {
    pub samples: u32,
    #[serde(default = "one")]
    pub stride: u32,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum, PartialEq, Eq)]
pub enum Group {
    Cpu,
    Shaders,
    Streaming,
    Arena,
}

impl Group {
    pub fn metrics(self, probe: bool) -> Vec<Metric> {
        use Phase::*;
        use Reduce::*;
        let mut metrics = Vec::new();
        let mut add = |phase, names: &[&str], unit: &str, reduce| {
            metrics.extend(names.iter().map(|name| Metric {
                name: name.to_string(),
                unit: unit.to_string(),
                phase,
                reduce,
                window: if phase == Run {
                    Window::Measured
                } else {
                    Window::Full
                },
            }));
        };
        match self {
            Self::Cpu => {
                add(Run, &["cpu.frame_ms"], "ms", Mean);
                add(
                    Run,
                    &[
                        "cpu.thread.title",
                        "cpu.thread.recording",
                        "cpu.thread.present",
                        "cpu.thread.audio",
                        "cpu.thread.io",
                        "cpu.thread.compile",
                        "cpu.thread.background",
                        "cpu.thread.other",
                    ],
                    "ms",
                    Sum,
                );
            }
            Self::Shaders => {
                if !probe {
                    add(
                        Prepare,
                        &[
                            "prep.open_us",
                            "prep.plan_us",
                            "prep.schedule_us",
                            "prep.size_us",
                            "prep.build_us",
                            "prep.finalize_us",
                        ],
                        "us",
                        Sum,
                    );
                }
                add(
                    if probe { Probe } else { Prepare },
                    &[
                        "shader.lookup_ns",
                        "shader.translate_ns",
                        "shader.driver_ns",
                        "shader.binary_ns",
                        "shader.write_ns",
                        "shader.registry_wait_ns",
                        "shader.queue_wait_ns",
                        "shader.permit_wait_ns",
                    ],
                    "ns",
                    Sum,
                );
            }
            Self::Streaming => {
                add(Run, &["stream.record_us", "stream.views_us"], "us", Sum);
                add(Run, &["stream.upload_ns"], "ns", Sum);
                add(
                    Run,
                    &[
                        "stream.uploads",
                        "stream.retiles",
                        "stream.copies",
                        "stream.views",
                    ],
                    "count",
                    Sum,
                );
            }
            Self::Arena => add(
                Diagnostic,
                &[
                    "arena.allocated",
                    "arena.mapped",
                    "arena.stale",
                    "arena.free",
                    "arena.leaving",
                    "arena.pooled",
                ],
                "MiB",
                Max,
            ),
        }
        metrics
    }
}

fn one() -> u32 {
    1
}

fn identifier(key: &str) -> bool {
    (1..=64).contains(&key.len())
        && key.split('.').all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        })
}

fn reading_valid(r: &Reading, count: usize) -> bool {
    usize::from(r.metric) < count
        && r.at_us <= DAY_US
        && r.value.is_finite()
        && r.value.abs() <= 1e30
}

impl Config {
    pub fn precompile_off(&self) -> bool {
        matches!(self.precompile, Some(Precompile::Off))
    }

    pub fn normalize(&mut self) -> Result<()> {
        self.validate_controls()?;
        let take = |set: &mut std::collections::BTreeMap<String, Scalar>, key: &str| {
            set.remove(key).map(|v| v.to_string())
        };
        if let Some(v) = take(&mut self.set, "run.precompile") {
            self.precompile = Some(serde_json::from_value(v.into())?);
        }
        if let Some(v) = take(&mut self.set, "display.frame_generation") {
            self.fg = Some(v);
        }
        if let Some(v) = take(&mut self.set, "graphics.preset") {
            self.preset = Some(serde_json::from_value(v.into())?);
        }
        if let Some(v) = self.set.get("display.output").map(ToString::to_string) {
            self.resolution = if v == "monitor" {
                None
            } else {
                self.set.remove("display.output");
                Some(crate::resolution(&v)?)
            };
        }
        for (name, field) in [
            ("display.upscaler", &mut self.upscaler),
            ("display.upscaler_quality", &mut self.quality),
        ] {
            if let Some(v) = take(&mut self.set, name) {
                *field = Some(v);
            }
        }
        if self.set.contains_key("display.ray_tracing") {
            self.rt = None;
        }
        Ok(())
    }

    pub fn validate_controls(&self) -> Result<()> {
        ensure!(
            self.set.len() <= 192 && self.parameters.len() <= 32,
            "too many settings or parameters"
        );
        for (key, value) in &self.set {
            ensure!(
                identifier(key) && key.matches('.').count() == 1,
                "invalid setting: {key}"
            );
            ensure!(
                match value {
                    Scalar::Text(s) =>
                        s.len() <= 160
                            && !s.is_empty()
                            && s.bytes().all(|b| b.is_ascii_alphanumeric()
                                || matches!(
                                    b,
                                    b'-' | b'_' | b'.' | b'%' | b'+' | b':' | b' ' | b'=' | b';'
                                )),
                    Scalar::Float(n) => n.is_finite(),
                    _ => true,
                },
                "invalid value for {key}"
            );
        }
        ensure!(
            self.parameters.keys().all(|k| identifier(k)),
            "invalid parameter name"
        );
        Ok(())
    }
}

impl Settings {
    pub fn names(&self, phase: Phase) -> impl Iterator<Item = &Metric> {
        self.metrics.iter().filter(move |m| m.phase == phase)
    }

    pub fn draw_metric(&self) -> Option<(usize, &Metric)> {
        self.names(Phase::Run)
            .enumerate()
            .find(|(_, m)| m.name == "gpu.draw_ms")
    }

    pub fn instruments(&self, phase: Phase, config: &Config, pixels: usize) -> Option<Instruments> {
        let dispatch = self.dispatch.as_ref().filter(|_| phase == Phase::Run);
        let metrics = self
            .names(phase)
            .map(|m| m.name.clone())
            .collect::<Vec<_>>();
        let precompile_off = config.precompile_off();
        if !self.configuration
            && !precompile_off
            && metrics.is_empty()
            && config.parameters.is_empty()
            && dispatch.is_none()
        {
            return None;
        }
        let gameplay = matches!(phase, Phase::Run | Phase::Diagnostic);
        Some(Instruments {
            configuration: self.configuration,
            points: if gameplay {
                self.points.clone()
            } else {
                Vec::new()
            },
            pixels,
            shots: if gameplay {
                self.shots.clone()
            } else {
                Vec::new()
            },
            precompile_off,
            audio_mute: config
                .set
                .get("audio.mute")
                .and_then(|v| v.to_string().parse().ok()),
            metrics,
            parameters: config.parameters.clone(),
            dispatch_samples: dispatch.map(|d| d.samples),
            dispatch_stride: dispatch.map(|d| d.stride),
        })
    }

    pub fn dispatch_limit(&self) -> usize {
        self.dispatch.as_ref().map_or(64, |d| d.samples as usize) * self.shaders.len()
    }

    pub fn reading_limit(&self, exp: &Experiment, phase: Phase) -> usize {
        let passes = exp.plan.order.len().max(exp.plan.variants.len()).max(1);
        let streams = [Phase::Run, Phase::Prepare, Phase::Diagnostic, Phase::Probe]
            .into_iter()
            .filter(|&p| self.names(p).next().is_some())
            .count()
            .max(1);
        let probes = if phase == Phase::Probe {
            self.shaders.len().max(1)
        } else {
            1
        };
        if self.names(phase).next().is_some() {
            32768 / passes / streams / probes
        } else {
            0
        }
    }

    pub fn validate_study(&self) -> Result<()> {
        ensure!(self.metrics.len() <= 64, "at most 64 metrics");
        for (i, metric) in self.metrics.iter().enumerate() {
            ensure!(
                identifier(&metric.name)
                    && (1..=16).contains(&metric.unit.len())
                    && metric
                        .unit
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'%' | b'/' | b'_')),
                "invalid metric name or unit: {}",
                metric.name
            );
            ensure!(
                !self.metrics[..i]
                    .iter()
                    .any(|m| m.name == metric.name && m.phase == metric.phase),
                "duplicate metric: {}",
                metric.name
            );
            ensure!(
                metric.window == Window::Full
                    || matches!(metric.phase, Phase::Run | Phase::Diagnostic),
                "only title runs have a measured window"
            );
            ensure!(
                match metric.phase {
                    Phase::Run => self.launches_title(),
                    Phase::Prepare => !self.probe(),
                    Phase::Probe => self.probe(),
                    Phase::Diagnostic => self.diagnostic(),
                },
                "{} requests a phase that won't run",
                metric.name
            );
        }
        if let Some(d) = &self.dispatch {
            ensure!(
                self.timed()
                    && (1..=4096).contains(&d.samples)
                    && (1..=10000).contains(&d.stride)
                    && (d.samples as usize) * self.shaders.len() <= 8192,
                "dispatch timing requires up to 8192 samples per pass, 1 to 4096 per shader and stride 1 to 10000"
            );
        }
        Ok(())
    }

    pub fn readings_valid(&self, exp: &Experiment, phase: Phase, data: &Readings) -> bool {
        let count = self.names(phase).count();
        data.rows.len() <= self.reading_limit(exp, phase)
            && (data.full.is_empty()
                || (data.full.len() == count
                    && data.full.iter().all(|r| {
                        r.samples <= LIVE_READINGS
                            && (r.samples == 0) == r.value.is_none()
                            && r.value.is_none_or(|n| {
                                n.is_finite() && n.abs() <= 1e30 * LIVE_READINGS as f64
                            })
                    })
                    && (data.rows.len() + 1..=LIVE_READINGS)
                        .contains(&data.full.iter().map(|r| r.samples).sum::<usize>())))
            && (count != 0 || (data.rows.is_empty() && data.dropped == 0))
            && (data.configuration.is_empty()
                || (self.configuration && configuration_valid(&data.configuration)))
            && data.rows.iter().all(|r| reading_valid(r, count))
    }
}

fn configuration_valid(config: &std::collections::BTreeMap<String, String>) -> bool {
    config.len() <= 256
        && config
            .iter()
            .all(|(k, v)| identifier(k) && printable(v, 160))
}

pub fn receive(
    output: &mut Readings,
    mut incoming: Readings,
    count: usize,
    configuration: bool,
) -> Result<()> {
    ensure!(incoming.full.is_empty(), "unexpected metric summary");
    if !incoming.configuration.is_empty() {
        ensure!(
            configuration
                && output.configuration.is_empty()
                && configuration_valid(&incoming.configuration),
            "unexpected configuration"
        );
        output.configuration = std::mem::take(&mut incoming.configuration);
        if incoming.is_empty() {
            return Ok(());
        }
    }
    ensure!(
        count > 0
            && incoming.rows.len() <= 128
            && incoming.rows.iter().all(|r| reading_valid(r, count)),
        "invalid measurement batch"
    );
    let remaining = LIVE_READINGS.saturating_sub(output.rows.len());
    let skipped = incoming.rows.len().saturating_sub(remaining);
    incoming.rows.truncate(remaining);
    output.rows.extend(incoming.rows);
    output.dropped = output
        .dropped
        .saturating_add(incoming.dropped)
        .saturating_add(skipped as u64);
    Ok(())
}

impl Experiment {
    pub fn compact_readings(&self, data: &mut Readings, phase: Phase, bounds: Option<(u64, u64)>) {
        if data.rows.is_empty() {
            return;
        }
        let metrics = self.settings.names(phase).collect::<Vec<_>>();
        data.rows.retain(|row| {
            metrics[row.metric as usize].bounds(bounds).is_some_and(|range| range.contains(&row.at_us))
        });
        let limit = self.settings.reading_limit(self, phase);
        if data.rows.len() <= limit {
            return;
        }
        let mut rows = std::mem::take(&mut data.rows);
        rows.sort_by_key(|r| (r.metric, r.at_us));
        let mut rest = rows.as_slice();
        let mut groups = Vec::new();
        for (i, m) in metrics.iter().enumerate() {
            let n = rest.partition_point(|r| r.metric as usize == i);
            let (group, tail) = rest.split_at(n);
            rest = tail;
            let value = m.reduce(group.iter());
            data.full.push(Reduction { samples: n, value });
            if n > 0 {
                groups.push(group);
            }
        }
        groups.sort_by_key(|g| g.len());
        for (index, group) in groups.iter().enumerate() {
            let n = group
                .len()
                .min((limit - data.rows.len()) / (groups.len() - index));
            for j in 0..n {
                let i = if n == 1 {
                    group.len() - 1
                } else {
                    j * (group.len() - 1) / (n - 1)
                };
                data.rows.push(group[i]);
            }
        }
        data.rows.sort_unstable_by_key(|r| r.at_us);
    }
}

impl Metric {
    pub(crate) fn bounds(&self, measured: Option<(u64, u64)>) -> Option<std::ops::RangeInclusive<u64>> {
        match self.window {
            Window::Full => Some(0..=u64::MAX),
            Window::Measured => measured.map(|(start, end)| start..=end),
        }
    }

    pub(crate) fn value(
        &self,
        data: &Readings,
        index: usize,
        measured: Option<(u64, u64)>,
    ) -> Option<f64> {
        let bounds = self.bounds(measured)?;
        if let Some(all) = data.full.get(index) {
            return all.value;
        }
        self.reduce(data.rows.iter().filter(|r| {
            r.metric as usize == index
                && bounds.contains(&r.at_us)
        }))
    }
    fn reduce<'a>(
        &self,
        rows: impl Iterator<Item = &'a Reading> + Clone,
    ) -> Option<f64> {
        let values = rows.clone().map(|r| r.value);
        match self.reduce {
            Reduce::Median => crate::model::median(values),
            Reduce::Mean => {
                let (sum, n) = values.fold((0., 0u64), |(s, n), v| (s + v, n + 1));
                (n > 0).then(|| sum / n as f64)
            }
            Reduce::Min => values.reduce(f64::min),
            Reduce::Max => values.reduce(f64::max),
            Reduce::Last => rows.max_by_key(|r| r.at_us).map(|r| r.value),
            Reduce::Sum => values.reduce(|a, b| a + b),
        }
    }
}

impl crate::model::Execution {
    pub fn additional(
        &self,
        settings: &Settings,
        variant: usize,
        skip_seed: usize,
    ) -> Vec<Option<f64>> {
        settings
            .metrics
            .iter()
            .enumerate()
            .map(|(slot, metric)| {
                let index = settings.metrics[..slot]
                    .iter()
                    .filter(|m| m.phase == metric.phase)
                    .count();
                let preparations = self
                    .preparations
                    .iter()
                    .skip(skip_seed)
                    .filter(|p| p.variant == variant);
                match metric.phase {
                    Phase::Prepare => crate::model::median(
                        preparations.filter_map(|p| metric.value(&p.readings, index, None)),
                    ),
                    Phase::Probe => crate::model::median(
                        preparations
                            .flat_map(|p| &p.probes)
                            .filter_map(|p| metric.value(&p.readings, index, None)),
                    ),
                    phase => crate::model::median(
                        self.traces
                            .iter()
                            .filter(|t| {
                                t.variant == variant && t.diagnostic == (phase == Phase::Diagnostic)
                            })
                            .filter_map(|t| metric.value(&t.readings, index, t.measured())),
                    ),
                }
            })
            .collect()
    }

    pub fn samples(&self, settings: &Settings) -> serde_json::Value {
        let mut groups = Vec::new();
        let mut append = |phase: Phase,
                          pass: usize,
                          variant,
                          shader: Option<u32>,
                          data: &Readings| {
            if data.is_empty() {
                return;
            }
            let names: Vec<_> = settings.names(phase).collect();
            groups.push(serde_json::json!({"phase":phase,"pass":pass,"variant":variant,"shader":shader,"metrics":names,"readings":data}));
        };
        for (i, prep) in self.preparations.iter().enumerate() {
            append(Phase::Prepare, i + 1, prep.variant, None, &prep.readings);
            for probe in &prep.probes {
                append(
                    Phase::Probe,
                    i + 1,
                    prep.variant,
                    probe.index,
                    &probe.readings,
                );
            }
        }
        let mut pass = 0;
        for trace in &self.traces {
            let phase = if trace.diagnostic {
                Phase::Diagnostic
            } else {
                pass += 1;
                Phase::Run
            };
            append(phase, pass, trace.variant, None, &trace.readings);
        }
        groups.into()
    }
}

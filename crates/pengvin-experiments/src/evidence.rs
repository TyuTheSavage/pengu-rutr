use crate::model::{Collector, DAY_US, Effective, Scenario, Settings, hex};
use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use pengvin_core::measurement::benchmark::Segment;
use pengvin_core::measurement::{Batch, Event, PresentOutcome, Readings, Stage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Probe {
    #[serde(skip_serializing_if = "Readings::is_empty")]
    pub readings: Readings,
    pub index: Option<u32>,
    pub hash: Option<String>,
    pub micros: Option<u64>,
    pub elapsed_ms: u64,
    pub peak_ram: u64,
    pub cached: bool,
    pub finished: bool,
}
impl Probe {
    pub fn read(&mut self, event: Event) {
        if let Event::Probe {
            hash,
            micros,
            peak_ram,
            cached,
        } = event
        {
            self.hash = hash.filter(|h| hex(h, 64));
            self.micros = Some(micros);
            self.cached = cached;
            self.peak_ram = peak_ram;
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    #[default]
    Unknown,
    Completed,
    DeviceLost,
    Timeout,
    Failed,
    Killed,
    Interrupted,
    RouteLost,
    NoGameplay,
    NoPresentProgress,
    IncompleteEvidence,
    MissingReport,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportIssue {
    Missing,
    Unreadable,
    InvalidJson,
    InvalidId,
    Incompatible,
    WrongBuild,
    FrameGeneration,
    UnknownFrameGeneration,
    InvalidStatistics,
    InvalidSettings,
}

impl ReportIssue {
    pub fn label(self) -> &'static str {
        match self {
            Self::Missing => "The benchmark ended without a report",
            Self::Unreadable => "The benchmark report could not be read",
            Self::InvalidJson => "The benchmark report was malformed",
            Self::InvalidId => "The report had an invalid run ID",
            Self::Incompatible => "The report used an unsupported format",
            Self::WrongBuild => "The report came from a different build",
            Self::FrameGeneration => "Frame generation was enabled",
            Self::UnknownFrameGeneration => "Frame generation status was unavailable",
            Self::InvalidStatistics => "Frame statistics could not be calculated",
            Self::InvalidSettings => "The reported display settings were invalid",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnosis {
    pub report_issue: Option<ReportIssue>,
    pub reasons: Vec<String>,
    pub last_segment: Option<Segment>,
    pub frames: u64,
    pub rejected: u64,
    pub lost: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Trace {
    #[serde(skip)]
    pub diagnosis: Diagnosis,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<pengvin_core::measurement::view::View>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub visits: Vec<Visit>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pictures: Vec<Picture>,
    #[serde(skip_serializing_if = "Readings::is_empty")]
    pub readings: Readings,
    pub driver_writes_bytes: Option<u64>,
    pub variant: usize,
    pub diagnostic: bool,
    pub end: End,
    #[serde(skip)]
    pub route_reason: Option<String>,
    pub exit_code: Option<i32>,
    pub route_completed: bool,
    pub lost: u64,
    pub missing_gpu: u64,
    pub omitted: u64,
    pub urgent: u64,
    pub rejected: u64,
    pub accepted: u64,
    pub start_us: Option<u64>,
    pub end_us: Option<u64>,
    pub markers_us: Vec<u64>,
    pub frames_us: Vec<u64>,
    pub selected: Vec<u32>,
    pub dispatches: Vec<[u64; 6]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dispatch_paths: Vec<pengvin_core::measurement::ComputePath>,
    pub sampled_us: Vec<[u64; 3]>,
    pub cpu: Vec<[Option<u64>; 9]>,
    pub gpu: Vec<[Option<u64>; 4]>,
    pub presents: Vec<[Option<u64>; 5]>,
    pub shaders: Vec<[u64; 3]>,
    pub memory: Vec<[Option<u64>; 10]>,
    pub owners: Vec<(u64, [[Option<u64>; 2]; 8])>,
    pub budget: Vec<[Option<u64>; 4]>,
    pub allocations: Vec<[Option<u64>; 8]>,
    pub clocks: Vec<[Option<u64>; 4]>,
    pub threads: Vec<(u64, Vec<u32>)>,
    pub observed: Option<Effective>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub output_changes: Vec<(u64, [u32; 2])>,
    pub rgb_320x180: Option<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Visit {
    pub start_us: u64,
    pub end_us: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Picture {
    pub source: [u32; 2],
    pub area: Option<[u32; 4]>,
    pub rgb: Option<String>,
}

impl Picture {
    pub fn pixels(&self) -> usize {
        self.area.map_or(0, |[_, _, w, h]| w as usize * h as usize)
    }
}

pub fn side(pixels: &u32) -> bool {
    (1..=16384).contains(pixels)
}

fn scene_image(encoded: &str) -> bool {
    encoded.len() == 230400 && STANDARD.decode(encoded).is_ok_and(|b| b.len() == 172800)
}

impl crate::model::Execution {
    pub fn shares_images(&self) -> bool {
        self.traces
            .iter()
            .any(|t| t.rgb_320x180.is_some() || t.pictures.iter().any(|p| p.rgb.is_some()))
    }
    pub fn images(&self, dir: &std::path::Path, id: &str) -> Result<Vec<std::path::PathBuf>> {
        let mut paths = Vec::new();
        for (pass, t) in self.traces.iter().filter(|t| !t.diagnostic).enumerate() {
            let legacy = t.rgb_320x180.as_deref().map(|rgb| ([0, 0, 320, 180], rgb));
            for (i, picture) in t
                .pictures
                .iter()
                .map(|p| p.area.zip(p.rgb.as_deref()))
                .chain(legacy.map(Some))
                .enumerate()
            {
                let Some(([_, _, w, h], encoded)) = picture else {
                    continue;
                };
                let path = dir.join(format!("{id}-pass{:02}-shot{:02}.png", pass + 1, i + 1));
                let rgb = STANDARD.decode(encoded)?;
                ensure!(
                    side(&w) && side(&h) && 3 * w as usize * h as usize == rgb.len(),
                    "invalid picture"
                );
                crate::storage::folder(dir)?;
                let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
                let mut encoder = png::Encoder::new(tmp.as_file_mut(), w, h);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder.write_header()?;
                writer.write_image_data(&rgb)?;
                writer.finish()?;
                tmp.persist_noclobber(&path)?;
                paths.push(path);
            }
        }
        Ok(paths)
    }
}

pub const MAX_FRAMES: usize = 4_000_000;
const STALLS: usize = 5;
pub fn frame_interval(ns: &u64) -> bool {
    (1..=86_400_000_000_000).contains(ns)
}
pub fn positions(n: usize, limit: usize, keep: &[usize]) -> Vec<usize> {
    let mut picked: Vec<usize> = (0..limit).map(|i| i * (n - 1) / (limit - 1)).collect();
    for &index in keep {
        let at = picked.partition_point(|&p| p < index);
        if picked.get(at) == Some(&index) {
            continue;
        }
        if let Some(spare) = (at..limit - 1)
            .chain((1..at).rev())
            .find(|&i| !keep.contains(&picked[i]))
        {
            picked.remove(spare);
            picked.insert(picked.partition_point(|&p| p < index), index);
        }
    }
    picked
}

fn view_limit(settings: &Settings) -> usize {
    match settings.scenario {
        Scenario::RushHour => pengvin_core::measurement::rush_hour::DURATION as usize,
        _ => 128,
    }
}

impl Trace {
    pub fn compact(&mut self, limit: usize) {
        let n = self.frames_us.len().saturating_sub(1);
        if n > limit {
            let keep: Vec<_> = self.worst().map(|(_, frame, ..)| frame as usize - 1).collect();
            self.sampled_us = positions(n, limit, &keep)
                .into_iter()
                .map(|i| [i as u64 + 1, self.frames_us[i], self.frames_us[i + 1]])
                .collect();
            self.frames_us = Vec::new();
            self.omitted += (n - limit) as u64;
        }
    }
    pub fn pictures_valid(&self, s: &Settings, pixels: usize, completed: bool) -> bool {
        if self.diagnostic || s.shots.is_empty() {
            return self.pictures.is_empty();
        }
        let mut remaining = pixels;
        self.rgb_320x180.is_none()
            && self.pictures.len() <= s.shots.len()
            && (!completed || self.pictures.len() == s.shots.len())
            && self.pictures.iter().zip(&s.shots).all(|(picture, shot)| {
                if picture.area != shot.region(picture.source) || !picture.source.iter().all(side) {
                    return false;
                }
                let count = picture.pixels();
                if count == 0 || count > remaining {
                    return picture.rgb.is_none();
                }
                remaining -= count;
                picture.rgb.as_ref().is_some_and(|v| {
                    v.len() == count * 4 && STANDARD.decode(v).is_ok_and(|p| p.len() == count * 3)
                })
            })
    }
    pub fn validate(&self, s: &Settings) -> bool {
        let has = |c| s.collect.contains(&c);
        (self.rgb_320x180.as_ref().is_none_or(|v| has(Collector::Visual) && scene_image(v)))
            && ((self.allocations.is_empty() && self.owners.is_empty())
                || (self.diagnostic && s.diagnostic()))
            && (self.sampled_us.is_empty() || self.frames_us.is_empty())
            && self
                .sampled_us
                .iter()
                .all(|w| w[2] > w[1] && (1..=MAX_FRAMES as u64).contains(&w[0]))
            && (if s.dispatch.is_some() {
                self.dispatch_paths.len() == self.dispatches.len()
            } else {
                self.dispatch_paths.is_empty()
            })
            && (if s.timed() {
                self.selected == s.shaders
                    && self.dispatches.len() <= s.dispatch_limit()
                    && self.dispatches.iter().all(|r| {
                        u32::try_from(r[0]).is_ok_and(|i| s.shaders.contains(&i)) && r[2] > 0
                    })
            } else {
                self.selected.is_empty() && self.dispatches.is_empty()
            })
            && self.threads.iter().all(|(_, t)| t.len() <= 16)
            && self.visits.len() <= s.points.len()
            && self.visits.iter().enumerate().all(|(i, v)| {
                v.start_us <= DAY_US
                    && v.end_us
                        .is_none_or(|end| (v.start_us..=DAY_US).contains(&end))
                    && (i == 0
                        || self.visits[i - 1]
                            .end_us
                            .is_some_and(|end| end <= v.start_us))
            })
            && self.views.len() <= view_limit(s)
            && self
                .views
                .windows(2)
                .all(|pair| pair[0].at_us <= pair[1].at_us)
            && self
                .views
                .iter()
                .all(|v| v.at_us <= DAY_US && v.valid())
            && self.frames_us.windows(2).all(|w| w[0] < w[1])
            && self.output_changes.len() <= 128
            && self.observed.as_ref().is_none_or(|o| o.labels_ok())
    }
    pub fn measured(&self) -> Option<(u64, u64)> {
        self.start_us.zip(self.end_us)
    }
    fn windows(&self) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
        self.frames_us
            .windows(2)
            .enumerate()
            .map(|(i, w)| (i as u64 + 1, w[0], w[1]))
            .chain(self.sampled_us.iter().map(|w| (w[0], w[1], w[2])))
    }

    pub fn coverage(&self) -> Option<u32> {
        if self.selected.is_empty() {
            return None;
        }
        let (start, end) = self.measured().filter(|(a, b)| b > a)?;
        let mut bins = 0u32;
        for row in &self.dispatches {
            if (start..=end).contains(&row[1]) {
                let bin = ((row[1] - start).saturating_mul(10) / (end - start)).min(9);
                bins |= 1 << bin;
            }
        }
        Some(bins.count_ones())
    }

    fn worst(&self) -> impl Iterator<Item = (u64, u64, u64, u64)> {
        let mut worst = std::collections::BinaryHeap::new();
        for (frame, from, to) in self.windows() {
            let duration = to.saturating_sub(from);
            if duration < 50_000 {
                continue;
            }
            worst.push(std::cmp::Reverse((duration, frame, from, to)));
            if worst.len() > STALLS {
                worst.pop();
            }
        }
        worst
            .into_sorted_vec()
            .into_iter()
            .map(|std::cmp::Reverse(frame)| frame)
    }

    pub fn stalls(&self, settings: &Settings) -> Vec<Value> {
        let Some(start) = self.start_us else {
            return Vec::new();
        };
        self.worst()
            .map(|(duration, frame, from, to)| {
                let within = |t| from < t && t <= to;
                let gpu = self
                    .gpu
                    .iter()
                    .filter(|r| r[0].is_some_and(within))
                    .filter_map(|r| r[2])
                    .reduce(u64::saturating_add);
                let mut dispatches = self
                    .dispatches
                    .iter()
                    .filter(|r| within(r[1]))
                    .collect::<Vec<_>>();
                dispatches.sort_unstable_by_key(|r| std::cmp::Reverse(r[2]));
                let shaders = dispatches
                    .iter()
                    .take(5)
                    .map(|r| serde_json::json!({"index": r[0], "duration_ns": r[2]}))
                    .collect::<Vec<_>>();
                let work = settings.collect.contains(&Collector::Shaders).then(|| {
                    self.shaders
                        .iter()
                        .filter(|r| within(r[0]))
                        .fold([0u64; 2], |v, r| {
                            [v[0].saturating_add(r[1]), v[1].saturating_add(r[2])]
                        })
                });
                let view = self
                    .views
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, v)| v.at_us <= from)
                    .map(|(i, v)| {
                        serde_json::json!({
                            "check": i + 1, "at_us": v.at_us.saturating_sub(start),
                            "scene": v.scene, "camera": v.camera, "target": v.target
                        })
                    });
                serde_json::json!({
                    "frame": frame, "start_us": from.saturating_sub(start),
                    "at_us": to.saturating_sub(start), "duration_us": duration,
                    "sampled_gpu_us": gpu, "last_view": view,
                    "urgent_compiles": work.map(|w| w[0]), "urgent_links": work.map(|w| w[1]),
                    "dispatches": shaders
                })
            })
            .collect()
    }

    pub fn inspector(&self) -> Vec<[Option<u64>; 13]> {
        let start = self.start_us.unwrap_or_default();
        let mut gpu = self.gpu.clone();
        gpu.sort_unstable_by_key(|g| g[0]);
        let mut dispatches = self.dispatches.iter().collect::<Vec<_>>();
        dispatches.sort_unstable_by_key(|d| d[1]);
        self.windows()
            .map(|(ordinal, from, time)| {
                let cpu = self
                    .cpu
                    .get(self.cpu.partition_point(|r| r[0] < Some(time)))
                    .filter(|r| r[0] == Some(time));
                let sample = self
                    .memory
                    .partition_point(|r| r[0] <= Some(time))
                    .checked_sub(1)
                    .and_then(|i| self.memory.get(i));
                let work = self
                    .shaders
                    .get(self.shaders.partition_point(|r| r[0] < time))
                    .filter(|r| r[0] == time);
                let begin = gpu.partition_point(|g| g[0] <= Some(from));
                let end = gpu.partition_point(|g| g[0] <= Some(time));
                let busy = gpu
                    .get(begin..end)
                    .into_iter()
                    .flatten()
                    .filter_map(|g| g[2])
                    .reduce(u64::saturating_add);
                let largest = dispatches[dispatches.partition_point(|d| d[1] <= from)..]
                    .iter()
                    .take_while(|d| d[1] <= time)
                    .max_by_key(|d| d[2]);
                [
                    Some(time.saturating_sub(start)),
                    Some(time.saturating_sub(from)),
                    cpu.and_then(|r| r[1]),
                    busy,
                    sample.and_then(|r| r[1]),
                    sample.and_then(|r| r[2]),
                    work.map(|w| w[1]),
                    cpu.and_then(|r| r[2]),
                    Some(ordinal),
                    cpu.and_then(|r| r[6]),
                    work.map(|w| w[2]),
                    largest.map(|d| d[0]),
                    largest.map(|d| d[2]),
                ]
            })
            .collect()
    }
    pub fn pixels(&self) -> Option<Vec<u8>> {
        STANDARD.decode(self.rgb_320x180.as_ref()?).ok()
    }
}

pub const REASON_BYTES: usize = 240;

pub fn route_reason(reason: &str) -> Option<String> {
    let mut clean = String::new();
    for word in reason.split_whitespace() {
        let word: String = word
            .chars()
            .filter(|c| c.is_alphanumeric() || c.is_ascii_punctuation())
            .take(REASON_BYTES)
            .collect();
        if word.is_empty() {
            continue;
        }
        if !clean.is_empty() {
            clean.push(' ');
        }
        if word.contains(['/', '\\']) {
            clean.push_str("[path]");
        } else if word
            .split(['=', '(', ':'])
            .any(|s| s.starts_with("0x") || s.starts_with("0X"))
        {
            clean.push_str("[address]");
        } else {
            clean.push_str(&word);
        }
        if clean.len() >= REASON_BYTES {
            clean.truncate(clean.floor_char_boundary(REASON_BYTES));
            break;
        }
    }
    clean.truncate(clean.trim_end().len());
    (!clean.is_empty()).then_some(clean)
}

pub struct Capture<'a> {
    s: &'a Settings,
    pub data: Trace,
    pub frames_seen: u64,
    pub intervals: Vec<u64>,
    output: Option<[u32; 2]>,
    budget: usize,
    pub overflow: bool,
}
impl<'a> Capture<'a> {
    pub fn new(s: &'a Settings, variant: usize, budget: usize, diagnostic: bool) -> Self {
        Self {
            s,
            data: Trace {
                variant,
                selected: if s.timed() { s.shaders.clone() } else { vec![] },
                diagnostic,
                ..Default::default()
            },
            frames_seen: 0,
            intervals: vec![],
            output: None,
            budget,
            overflow: false,
        }
    }
    fn has(&self, c: Collector) -> bool {
        self.s.collect.contains(&c)
            && if self.data.diagnostic {
                matches!(
                    c,
                    Collector::Allocations | Collector::Memory | Collector::Gpu
                )
            } else {
                c != Collector::Allocations
            }
    }
    fn take(&mut self, n: usize) -> bool {
        if self.budget < n {
            self.data.omitted += 1;
            false
        } else {
            self.budget -= n;
            true
        }
    }
    fn frame(&mut self, t: u64, interval: Option<u64>) {
        if !self.has(Collector::Frames) {
            return;
        }
        if self.data.frames_us.len() > MAX_FRAMES {
            self.overflow = true;
            self.data.omitted += 1;
            return;
        }
        if let Some(&prev) = self.data.frames_us.last() {
            if t <= prev {
                self.data.omitted += 1;
                return;
            }
            if self.s.native() {
                let Some(d) = interval.filter(frame_interval) else {
                    self.data.omitted += 1;
                    return;
                };
                self.intervals.push(d);
            }
        }
        self.data.frames_us.push(t);
    }
    fn work(&mut self, t: u64, urgent: u64, links: u64) {
        self.data.urgent = self.data.urgent.saturating_add(urgent);
        if self.has(Collector::Shaders) && (urgent != 0 || links != 0) && self.take(68) {
            self.data.shaders.push([t, urgent, links]);
        }
    }
    pub fn event(&mut self, event: Event) -> Result<()> {
        let batched = self.s.native() || self.data.diagnostic;
        self.frames_seen += match &event {
            Event::Samples { batch } if batched => batch.frames.len() as u64,
            Event::Present { outcome, .. } if !batched && *outcome == PresentOutcome::Accepted => 1,
            _ => 0,
        };
        match event {
            Event::View(view) => {
                ensure!(
                    self.data.views.len() < view_limit(self.s) && view.valid(),
                    "invalid camera reading"
                );
                self.data.views.push(view);
            }
            Event::RouteMarker { at_us } if self.data.markers_us.len() < 256 => {
                self.data.start_us.get_or_insert(at_us);
                self.data.markers_us.push(at_us);
                if self.s.scenario == Scenario::RushHour && self.data.markers_us.len() == 2 {
                    self.data.end_us = Some(at_us);
                }
            }
            Event::Dwell { entering, at_us } => {
                let visits = &mut self.data.visits;
                if entering {
                    ensure!(
                        visits.len() < self.s.points.len()
                            && visits.last().is_none_or(|v| v.end_us.is_some()),
                        "unexpected route point"
                    );
                    visits.push(Visit {
                        start_us: at_us,
                        end_us: None,
                    });
                } else {
                    let Some(visit) = visits
                        .last_mut()
                        .filter(|v| v.end_us.is_none() && v.start_us <= at_us)
                    else {
                        anyhow::bail!("unexpected route departure");
                    };
                    visit.end_us = Some(at_us);
                }
            }
            Event::SegmentStarted { at_ns, segment } => {
                self.data.diagnosis.last_segment = Some(segment);
                if segment == Segment::Measured {
                    self.data.start_us = Some(at_ns / 1000);
                }
            }
            Event::SegmentEnded {
                at_ns,
                segment: Segment::Measured,
            } => self.data.end_us = Some(at_ns / 1000),
            Event::Present {
                at_ns,
                present_id,
                outcome,
                work,
                timing: a,
            } if self.data.start_us.is_some() && self.data.end_us.is_none() => {
                let t = at_ns / 1000;
                let accepted = outcome == PresentOutcome::Accepted;
                if accepted {
                    self.data.accepted += 1;
                    self.frame(t, None)
                } else {
                    self.data.rejected += 1;
                }
                if let Some(w) = work {
                    self.work(t, w.urgent_compiles, w.urgent_links);
                }
                let us = |ns: Option<u64>| ns.map(|n| n / 1000);
                if self.has(Collector::Cpu) && self.take(80) {
                    self.data.cpu.push([
                        Some(t),
                        us(a.cpu_busy_ns),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        work.map(|w| w.hold_ns / 1000),
                    ]);
                }
                if self.has(Collector::Gpu) {
                    self.data.missing_gpu = self
                        .data
                        .missing_gpu
                        .saturating_add(a.title_queries_lost)
                        .saturating_add(u64::from(a.composition_query_lost));
                }
                if self.has(Collector::Gpu) && self.take(72) {
                    self.data
                        .gpu
                        .push([Some(t), Some(0), us(a.gpu_busy_ns), us(a.gpu_span_ns)]);
                }
                if self.has(Collector::Presentation) && self.take(92) {
                    self.data.presents.push([
                        Some(t),
                        Some(u64::from(accepted)),
                        None,
                        us(a.composition_gpu_span_ns),
                        Some(present_id),
                    ]);
                }
            }
            Event::Resources {
                at_ns,
                ram_bytes,
                vram_bytes,
            } if self.has(Collector::Memory) && self.take(100) => {
                self.data.memory.push([
                    Some(at_ns / 1000),
                    ram_bytes,
                    vram_bytes,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ]);
            }
            Event::Dispatches { rows, paths } if self.s.timed() => {
                ensure!(
                    self.data.dispatches.len() + rows.len() <= self.s.dispatch_limit(),
                    "excess dispatches"
                );
                if self.s.dispatch.is_some() {
                    ensure!(paths.len() == rows.len(), "missing dispatch implementation");
                    self.data.dispatch_paths.extend(paths);
                }
                self.data.dispatches.extend(rows);
            }
            Event::Samples { batch } => self.batch(&batch),
            Event::Pixels {
                rgb_320x180: pixels,
            } if self.has(Collector::Visual) && self.s.shots.is_empty() => {
                ensure!(
                    self.data.rgb_320x180.is_none() && scene_image(&pixels),
                    "invalid scene image"
                );
                self.data.rgb_320x180 = Some(pixels);
            }
            Event::Bench { result, why } => {
                self.data.route_completed = result == "done";
                if !self.data.route_completed {
                    if self.data.end != End::DeviceLost {
                        self.data.end = End::RouteLost;
                    }
                    self.data.route_reason = match result.as_str() {
                        "lost" => why.as_deref().and_then(route_reason),
                        "unfinished" => Some("The title closed before the route ended".into()),
                        _ => None,
                    };
                }
            }
            Event::Ended {
                code,
                outcome,
                cause,
            } => {
                if code.is_some() {
                    self.data.exit_code = code;
                }
                match outcome.as_str() {
                    "timed_out" => self.data.end = End::Timeout,
                    "warmup_timeout" => {
                        self.data.end = End::Timeout;
                        self.data.route_reason = Some("Warmup reached its time limit".into());
                    }
                    "no_gameplay" => self.data.end = End::NoGameplay,
                    "no_present_progress" => self.data.end = End::NoPresentProgress,
                    "warmup_incomplete" => {
                        self.data.end = End::IncompleteEvidence;
                        self.data.route_reason = Some("Warmup did not finish".into());
                    }
                    "incomplete_evidence" => self.data.end = End::IncompleteEvidence,
                    "precompile_failed" => {
                        self.data.end = End::Failed;
                        self.data.route_reason = Some("Shader compilation failed".into());
                    }
                    "export_failed" => {
                        self.data.end = End::Failed;
                        self.data.route_reason =
                            Some("The benchmark could not save its report".into());
                    }
                    "cancelled" | "flight_interrupted" => self.data.end = End::Interrupted,
                    "device_lost" => {
                        self.data.end = End::DeviceLost;
                        self.data.route_reason = match cause.as_deref() {
                            Some("gpu_memory") => Some("The GPU ran out of system memory".into()),
                            Some("gpu_memory_rebar_off") => Some(
                                "The GPU ran out of system memory with Resizable BAR off".into(),
                            ),
                            _ => self.data.route_reason.take(),
                        };
                    }
                    "failed" | "title_failed" if self.data.end != End::RouteLost => {
                        self.data.end = End::Failed
                    }
                    "killed" => self.data.end = End::Killed,
                    "interrupted" => self.data.end = End::Interrupted,
                    "completed" => self.data.route_completed = true,
                    _ => (),
                }
            }
            Event::Flush { lost_events } => {
                self.data.lost = self.data.lost.saturating_add(lost_events)
            }
            _ => (),
        }
        Ok(())
    }
    fn batch(&mut self, b: &Batch) {
        let finish = (self.s.scenario == Scenario::RushHour)
            .then(|| self.data.markers_us.get(1).copied())
            .flatten();
        if finish.is_some_and(|end| b.at_us >= end && b.frames.iter().all(|f| f.at_us >= end)) {
            return;
        }
        if !self.s.native() || self.data.start_us.is_some_and(|start| b.at_us >= start) {
            self.data.lost = self.data.lost.saturating_add(b.dropped);
        }
        self.data.missing_gpu = self.data.missing_gpu.saturating_add(b.missing_gpu);
        let at = Some(b.at_us);
        if let Some(s) = &b.system {
            let label = |v: &str| {
                v.chars()
                    .filter(|c| !c.is_control())
                    .take(40)
                    .collect::<String>()
            };
            let output = self
                .data
                .observed
                .as_ref()
                .map(|o| o.output)
                .unwrap_or_default();
            self.data.observed = Some(Effective {
                gpu: label(&s.gpu),
                driver: s.driver_version.map(|v| v.to_string()).unwrap_or_default(),
                output,
                render: s.render,
                upscaler: label(s.upscaler.as_deref().unwrap_or_default()),
                fg: label(s.frame_generation.as_deref().unwrap_or_default()),
                ..Default::default()
            });
            let bytes = |v: Option<u64>| v.map(|n| n.saturating_mul(1 << 20));
            let pct = |v: Option<f64>| v.map(|n| (n * 100.) as u64);
            if self.has(Collector::Memory) && self.take(224) {
                self.data.memory.push([
                    at,
                    bytes(s.rss_mib),
                    bytes(s.vram_mib),
                    bytes(s.vram_free_mib),
                    bytes(s.gtt_mib),
                    bytes(s.process_vram_mib),
                    bytes(s.process_gtt_mib),
                    bytes(s.evicted_mib),
                    pct(s.vram_budget_percent),
                    pct(s.memory_stall_percent),
                ]);
            }
            if self.has(Collector::Memory) && self.take(92) {
                self.data.budget.push([
                    at,
                    s.device_budget.map(|d| d.0),
                    s.device_budget.map(|d| d.1),
                    s.swap_bytes,
                ]);
            }
            if self.has(Collector::Allocations) && self.take(180) {
                if let Some(owners) = s.owners
                    && self.take(400)
                {
                    self.data.owners.push((b.at_us, owners));
                }
                self.data.allocations.push([
                    at,
                    bytes(s.texture_used_mib),
                    bytes(s.texture_fragmented_mib),
                    bytes(s.texture_empty_mib),
                    bytes(s.stream_buffers_mib),
                    bytes(Some(s.pager_mib)),
                    Some(s.pager_upload_bytes),
                    Some(s.pager_cpu_bytes),
                ]);
            }
            if self.has(Collector::Gpu) && self.take(92) {
                self.data
                    .clocks
                    .push([at, s.gpu_mhz, s.gpu_percent, s.gpu_watts]);
            }
            if self.has(Collector::Cpu) && self.take(212) {
                self.data.threads.push((
                    b.at_us,
                    s.busiest_threads
                        .iter()
                        .take(16)
                        .map(|(_, v)| (v * 100.) as u32)
                        .collect(),
                ));
            }
        }
        if !self.s.native() {
            return;
        }
        for f in &b.frames {
            let t = f.at_us;
            if self.data.start_us.is_none_or(|start| t < start)
                || finish.is_some_and(|end| t >= end)
            {
                continue;
            }
            let size = |[w, h]: [u32; 2]| (w > 0 && h > 0).then_some([w, h]);
            if let Some(output) = size(f.output).or_else(|| size(b.system.as_ref()?.output)) {
                match self.output.replace(output) {
                    None => self.data.observed.get_or_insert_default().output = output,
                    Some(old) if old != output => {
                        let elapsed = t.saturating_sub(self.data.start_us.unwrap_or_default());
                        if self.data.output_changes.len() < 128 {
                            self.data.output_changes.push((elapsed, output));
                        } else {
                            self.data.omitted += 1;
                        }
                    }
                    _ => (),
                }
            }
            self.data.end_us = finish.or(Some(t));
            self.frame(t, f.interval_ns);
            if let Some(a) = &f.timing {
                self.work(t, a.urgent_compiles.into(), a.urgent_links.into());
            }
            if self.has(Collector::Cpu) && self.take(122) {
                self.data.cpu.push([
                    Some(t),
                    f.timing.map(|a| u64::from(a.sim_cpu_us)),
                    f.timing.map(|a| u64::from(a.queue_us)),
                    f.timing.map(|a| u64::from(a.display_wait_us)),
                    f.timing.map(|a| u64::from(a.flip_wait_us)),
                    f.timing.map(|a| u64::from(a.fence_us)),
                    f.timing.map(|a| u64::from(a.acquire_us)),
                    f.timing.map(|a| u64::from(a.present_us)),
                    f.timing.map(|a| u64::from(a.anti_lag_us)),
                ]);
            }
            if self.has(Collector::Presentation) && self.take(112) {
                self.data.presents.push([
                    Some(t),
                    Some(f.confirmed),
                    Some(f.generated),
                    f.timing.map(|a| u64::from(a.sim_to_present_us)),
                    f.timing.map(|a| u64::from(a.limiter_us)),
                ]);
            }
        }
        if self.has(Collector::Gpu) {
            for g in &b.gpu {
                if self.take(62) {
                    let stage = match g.stage {
                        Stage::GraphicsBatch => 1,
                        Stage::ComputeBatch => 2,
                        Stage::Composition => 3,
                        Stage::Pacer => 4,
                    };
                    self.data.gpu.push([
                        Some(g.at_us),
                        Some(stage),
                        Some(g.duration_us.into()),
                        g.queue_delay_us.map(u64::from),
                    ]);
                }
            }
        }
    }
}

pub fn columns() -> Value {
    serde_json::json!({
        "output_changes":["elapsed_us","output_px"],
        "sampled_us":["frame","start_us","end_us"],
        "dispatch_paths":"implementation of each dispatch, in dispatches order",
        "dispatches":["compute_index","recorded_us","duration_ns","groups_x","groups_y","groups_z"],
        "cpu":["at_us","cpu_us","queue_us","display_wait_us","flip_wait_us","fence_us","acquire_us","present_us","hold_or_anti_lag_us"],
        "gpu":["at_us","stage","duration_us","span_or_queue_delay_us"],"stages":["frame","graphics","compute","composition","pacer"],
        "presents":["at_us","confirmed","generated","sim_to_present_or_composition_us","limiter_us_or_present_id"],
        "shaders":["at_us","urgent_compiles","urgent_links"],"clocks":["at_us","mhz","utilization_percent","watts"],
        "memory":["at_us","rss_bytes","vram_bytes","free_vram_bytes","gtt_bytes","process_vram_bytes","process_gtt_bytes","evicted_bytes","budget_basis_points","stall_basis_points"],
        "budget":["at_us","used_bytes","budget_bytes","swap_bytes"],"threads":["at_us","busiest_basis_points"],
        "allocations":["at_us","texture_bytes","fragmented_bytes","empty_bytes","stream_bytes","pager_bytes","pager_upload_bytes","pager_cpu_bytes"],
        "owners":["at_us","vram_ram_byte_pairs"],"owner_order":["title_committed","title_pages","title_resources","images","pengvin","driver","image_allocations","image_reserve"]
    })
}

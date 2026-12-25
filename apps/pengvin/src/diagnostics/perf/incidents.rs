use std::collections::VecDeque;

use pengvin_core::diagnostics::perf::{
    CLIP_AFTER_MS, CLIP_BEFORE_MS, CLIP_FRAMES, Clip, ClipPhase, ClipWork, Clue, ClueKind,
    INCIDENTS_KEPT, Incident, IncidentKind, Memory, Phase, Window, confidence, round32,
};

use super::aggregate::Item;

const MILLISECOND: u64 = 1_000_000;
const SECOND: u64 = 1_000_000_000;
const CLIP_LONGEST_NS: u64 = 60 * SECOND;
const HISTORY_NS: u64 = 60 * SECOND;
const REGROUP_NS: u64 = 30 * SECOND;
const GROUP_MS: u32 = 300_000;
const MARK_REGROUP_NS: u64 = 5 * SECOND;
const CLIP_SAMPLES: usize = 30;
const CLUE_SETTINGS_NS: u64 = 10 * SECOND;
const CLUE_PHASE_NS: u64 = 2 * SECOND;
const STALL_PERCENT: f32 = 1.0;
const IO_STALL_PERCENT: f32 = 5.0;
const FAULTS: u32 = 50;
const BASELINE_WINDOWS: usize = 6;
const LOW_WINDOWS: usize = 3;
const DROP_WINDOWS: usize = 48;
const DROP_SHARE: f32 = 0.75;
const RECOVERED_SHARE: f32 = 0.9;
const WINDOW_GAMEPLAY_MS: u32 = 5000;
const PRESSURE_PERCENT: f32 = 5.0;
const PRESSURE_SWAP_MIB: u32 = 256;
const PRESSURE_EVICTED_MIB: u32 = 128;
const PRESSURE_SKIPS: u32 = 100;
const PRESSURE_LOOKBACK: usize = 60;
const PRESSURE_STEP: usize = 5;
const PRESSURE_POINTS: usize = 120;
const PRESSURE_QUIET: u32 = 60;
const PRESSURE_REGROUP: u32 = 300;

pub struct Signals {
    pub origin_ns: u64,
    pub epoch: u16,
    pub phase: Phase,
    pub memory: Option<Memory>,
    pub evicting: bool,
    pub settings_changed_ns: Option<u64>,
    pub phase_changed_ns: Option<u64>,
}

impl Signals {
    fn ms(&self, at_ns: u64) -> u32 {
        (at_ns.saturating_sub(self.origin_ns) / MILLISECOND).min(u64::from(u32::MAX)) as u32
    }
}

#[derive(Default)]
struct Hits {
    of: u32,
    compile: u32,
    link: u32,
    stall: u32,
    io: u32,
    faults: u32,
    eviction: u32,
    settings: u32,
    phase: u32,
}

impl Hits {
    fn add(&mut self, item: &Item, before: Option<&Item>, signals: &Signals) {
        let start_ns = item.at_ns.saturating_sub(item.interval_ns);
        let near = |at: Option<u64>, within: u64| {
            at.is_some_and(|at| at <= item.at_ns && start_ns.saturating_sub(at) <= within)
        };
        self.of += 1;
        self.compile +=
            u32::from(item.compiles != 0 || before.is_some_and(|before| before.compiles != 0));
        self.link += u32::from(item.links != 0 || before.is_some_and(|before| before.links != 0));
        self.settings += u32::from(near(signals.settings_changed_ns, CLUE_SETTINGS_NS));
        self.phase += u32::from(near(signals.phase_changed_ns, CLUE_PHASE_NS));
        self.eviction += u32::from(signals.evicting);
        if let Some(memory) = &signals.memory {
            self.stall += u32::from(
                memory
                    .stall_percent
                    .is_some_and(|percent| percent >= STALL_PERCENT),
            );
            self.io += u32::from(
                memory
                    .io_stall_percent
                    .is_some_and(|percent| percent >= IO_STALL_PERCENT),
            );
            self.faults += u32::from(memory.major_faults.is_some_and(|faults| faults >= FAULTS));
        }
    }

    fn clues(&self) -> Vec<Clue> {
        let of = self.of;
        [
            (ClueKind::ShaderCompile, self.compile),
            (ClueKind::PipelineLink, self.link),
            (ClueKind::MemoryStall, self.stall),
            (ClueKind::IoStall, self.io),
            (ClueKind::MajorFaults, self.faults),
            (ClueKind::VideoMemoryEviction, self.eviction),
            (ClueKind::SettingsChange, self.settings),
            (ClueKind::PhaseChange, self.phase),
        ]
        .into_iter()
        .filter(|(_, matched)| *matched != 0)
        .map(|(kind, matched)| Clue {
            kind,
            matched,
            of,
            confidence: confidence(matched, of),
        })
        .collect()
    }
}

struct Open {
    at_ns: u64,
    incident: Incident,
    clip: Clip,
    until_ns: u64,
    hard_ns: u64,
    phase: Option<Phase>,
    last: Option<Item>,
    hits: Hits,
    latency: bool,
}

impl Open {
    fn new(
        kind: IncidentKind,
        at_ns: u64,
        before_ns: u64,
        history: &VecDeque<Item>,
        samples: &VecDeque<Memory>,
        signals: &Signals,
    ) -> Self {
        let from_ns = at_ns.saturating_sub(before_ns);
        let first = history.partition_point(|item| item.at_ns < from_ns);
        let room = match kind {
            IncidentKind::End => CLIP_FRAMES,
            IncidentKind::Marked => CLIP_FRAMES * 7 / 8,
            _ => CLIP_FRAMES * 3 / 4,
        };
        let skipped = (history.len() - first).saturating_sub(room);
        let mut open = Self {
            at_ns,
            incident: Incident {
                kind,
                events: u32::from(kind != IncidentKind::Hitch),
                at_ms: signals.ms(at_ns),
                phase: signals.phase,
                epoch: signals.epoch,
                memory: samples
                    .iter()
                    .rev()
                    .take(CLIP_SAMPLES / 2)
                    .rev()
                    .copied()
                    .collect(),
                ..Incident::default()
            },
            clip: Clip {
                truncated: skipped != 0,
                ..Clip::default()
            },
            until_ns: at_ns + u64::from(CLIP_AFTER_MS) * MILLISECOND,
            hard_ns: at_ns + CLIP_LONGEST_NS,
            phase: None,
            last: None,
            hits: Hits::default(),
            latency: false,
        };
        for item in history.iter().skip(first + skipped) {
            if item.at_ns <= at_ns {
                open.clip.trigger = open.clip.frame_us.len() as u32;
            }
            open.push(item, signals);
        }
        open
    }

    fn push(&mut self, item: &Item, signals: &Signals) {
        if self.clip.frame_us.len() >= CLIP_FRAMES {
            self.clip.truncated = true;
            return;
        }
        let frame = self.clip.frame_us.len() as u32;
        if frame == 0 {
            self.clip.start_ms = signals.ms(item.at_ns.saturating_sub(item.interval_ns));
        }
        if item.interval_ns == 0 && frame != 0 {
            self.clip.lost += 1;
        }
        self.clip
            .frame_us
            .push((item.interval_ns / 1000).min(u64::from(u32::MAX)) as u32);
        self.clip.latency_us.push(item.latency_us);
        self.latency |= item.latency_us != 0;
        if item.compiles != 0 || item.links != 0 {
            self.clip.work.push(ClipWork {
                frame,
                compiles: item.compiles,
                links: item.links,
            });
        }
        if self.phase != Some(item.phase) {
            self.phase = Some(item.phase);
            self.clip.phases.push(ClipPhase {
                frame,
                phase: item.phase,
            });
        }
        self.last = Some(*item);
    }

    fn note(&mut self, item: &Item, before: Option<&Item>, signals: &Signals) {
        self.incident.worst_ms = self
            .incident
            .worst_ms
            .max(round32(item.interval_ns as f64 * 1e-6, 2));
        self.hits.add(item, before, signals);
    }

    fn hitch(&mut self, item: &Item, before: Option<&Item>, signals: &Signals) {
        self.incident.events += 1;
        self.note(item, before, signals);
        self.until_ns = (item.at_ns + u64::from(CLIP_AFTER_MS) * MILLISECOND)
            .min(self.hard_ns)
            .max(self.until_ns);
    }

    fn close(&self) -> Incident {
        let mut incident = self.incident.clone();
        let mut clip = self.clip.clone();
        if !self.latency {
            clip.latency_us.clear();
        }
        incident.clues = self.hits.clues();
        incident.clip = Some(clip);
        incident
    }
}

#[derive(Default)]
struct Dropping {
    recent: VecDeque<Window>,
    low: Vec<Window>,
    open: Option<(Incident, f32, usize, u32, Hits)>,
}

struct Pressure {
    kind: IncidentKind,
    open: Option<(Incident, u32, usize)>,
    closed_at: Option<u32>,
    hot: bool,
}

impl Pressure {
    fn new(kind: IncidentKind) -> Self {
        Self {
            kind,
            open: None,
            closed_at: None,
            hot: false,
        }
    }
}

pub struct Incidents {
    list: Vec<Incident>,
    dropped: u32,
    open: Option<Open>,
    hitch_closed_ns: Option<u64>,
    marks: u32,
    marking: Option<Open>,
    marked: Option<Incident>,
    dropping: Dropping,
    memory: Pressure,
    video: Pressure,
}

impl Default for Incidents {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            dropped: 0,
            open: None,
            hitch_closed_ns: None,
            marks: 0,
            marking: None,
            marked: None,
            dropping: Dropping::default(),
            memory: Pressure::new(IncidentKind::MemoryPressure),
            video: Pressure::new(IncidentKind::VideoMemoryPressure),
        }
    }
}

fn weight(incident: &Incident) -> f32 {
    incident.worst_ms * (incident.events.max(1) as f32).sqrt()
}

fn rank(incident: &Incident) -> (u8, f32) {
    match incident.kind {
        IncidentKind::Hitch => (0, weight(incident)),
        IncidentKind::Drop | IncidentKind::MemoryPressure | IncidentKind::VideoMemoryPressure => {
            (1, incident.at_ms as f32)
        }
        IncidentKind::Marked | IncidentKind::End => (2, incident.at_ms as f32),
    }
}

fn keep(list: &mut Vec<Incident>, dropped: &mut u32, incident: Incident) {
    if list.len() < INCIDENTS_KEPT {
        list.push(incident);
        return;
    }
    *dropped += 1;
    let order = |a: &(u8, f32), b: &(u8, f32)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1));
    let weakest = list
        .iter()
        .enumerate()
        .map(|(index, kept)| (index, rank(kept)))
        .min_by(|a, b| order(&a.1, &b.1));
    if let Some((index, least)) = weakest
        && order(&rank(&incident), &least).is_gt()
    {
        list.remove(index);
        list.push(incident);
    }
}

fn hot_memory(memory: &Memory, samples: &VecDeque<Memory>) -> bool {
    let before = samples.iter().rev().nth(PRESSURE_LOOKBACK);
    memory
        .stall_percent
        .is_some_and(|percent| percent >= PRESSURE_PERCENT)
        || before
            .and_then(|before| before.swap_mib)
            .zip(memory.swap_mib)
            .is_some_and(|(before, now)| now >= before + PRESSURE_SWAP_MIB)
}

fn hot_video(memory: &Memory, samples: &VecDeque<Memory>) -> bool {
    let Some(before) = samples.iter().rev().nth(PRESSURE_LOOKBACK) else {
        return false;
    };
    before
        .evicted_mib
        .zip(memory.evicted_mib)
        .is_some_and(|(before, now)| now >= before + PRESSURE_EVICTED_MIB)
        || before
            .pager_skips
            .zip(memory.pager_skips)
            .is_some_and(|(before, now)| now >= before.saturating_add(PRESSURE_SKIPS))
}

impl Incidents {
    pub fn marks(&self) -> u32 {
        self.marks
    }

    fn close(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        self.hitch_closed_ns = open.last.map(|item| item.at_ns);
        keep(&mut self.list, &mut self.dropped, open.close());
    }

    fn close_mark(&mut self) {
        if let Some(open) = self.marking.take() {
            self.marked = Some(open.close());
        }
    }

    pub fn frame(&mut self, item: &Item, signals: &Signals) {
        if let Some(open) = &mut self.open
            && open.last.is_none_or(|last| last.at_ns < item.at_ns)
        {
            open.push(item, signals);
            if item.at_ns >= open.until_ns {
                self.close();
            }
        }
        if let Some(open) = &mut self.marking
            && open.last.is_none_or(|last| last.at_ns < item.at_ns)
        {
            open.push(item, signals);
            if item.at_ns >= open.until_ns {
                self.close_mark();
            }
        }
    }

    pub fn tick(&mut self, now_ns: u64) {
        let over = |open: &Option<Open>| {
            open.as_ref()
                .is_some_and(|open| now_ns >= open.until_ns + SECOND)
        };
        if over(&self.open) {
            self.close();
        }
        if over(&self.marking) {
            self.close_mark();
        }
    }

    pub fn hitch(
        &mut self,
        item: &Item,
        history: &VecDeque<Item>,
        samples: &VecDeque<Memory>,
        signals: &Signals,
    ) {
        let before = history.iter().rev().nth(1);
        if let Some(open) = &mut self.marking {
            open.note(item, before, signals);
        }
        if let Some(open) = &mut self.open {
            open.hitch(item, before, signals);
            return;
        }
        let at_ms = signals.ms(item.at_ns);
        if self
            .hitch_closed_ns
            .is_some_and(|closed| item.at_ns.saturating_sub(closed) < REGROUP_NS)
            && let Some(last) = self
                .list
                .iter_mut()
                .rev()
                .find(|kept| kept.kind == IncidentKind::Hitch)
            && at_ms.saturating_sub(last.at_ms) < GROUP_MS
        {
            last.events += 1;
            last.worst_ms = last
                .worst_ms
                .max(round32(item.interval_ns as f64 * 1e-6, 2));
            self.hitch_closed_ns = Some(item.at_ns);
            return;
        }
        let before_ns = u64::from(CLIP_BEFORE_MS) * MILLISECOND + item.interval_ns;
        let mut open = Open::new(
            IncidentKind::Hitch,
            item.at_ns,
            before_ns,
            history,
            samples,
            signals,
        );
        open.hitch(item, before, signals);
        self.open = Some(open);
    }

    pub fn mark(
        &mut self,
        at_ns: u64,
        history: &VecDeque<Item>,
        samples: &VecDeque<Memory>,
        signals: &Signals,
    ) {
        self.marks += 1;
        if let Some(open) = &mut self.marking
            && at_ns.saturating_sub(open.at_ns) < MARK_REGROUP_NS
        {
            open.at_ns = at_ns;
            open.incident.events += 1;
            open.until_ns = (at_ns + u64::from(CLIP_AFTER_MS) * MILLISECOND)
                .min(open.hard_ns)
                .max(open.until_ns);
            return;
        }
        self.close_mark();
        self.marking = Some(Open::new(
            IncidentKind::Marked,
            at_ns,
            HISTORY_NS,
            history,
            samples,
            signals,
        ));
    }

    pub fn end(
        &mut self,
        at_ns: u64,
        history: &VecDeque<Item>,
        samples: &VecDeque<Memory>,
        signals: &Signals,
    ) {
        self.close();
        let open = Open::new(
            IncidentKind::End,
            at_ns,
            HISTORY_NS,
            history,
            samples,
            signals,
        );
        keep(&mut self.list, &mut self.dropped, open.close());
    }

    pub fn epoch_changed(&mut self) {
        self.dropping.recent.clear();
        self.dropping.low.clear();
        if let Some((mut incident, _, _, low_secs, hits)) = self.dropping.open.take() {
            incident.low_secs = Some(low_secs);
            incident.recovered = Some(false);
            incident.clues = hits.clues();
            keep(&mut self.list, &mut self.dropped, incident);
        }
    }

    pub fn window(&mut self, window: &Window, samples: &VecDeque<Memory>, signals: &Signals) {
        if window.gameplay_ms < WINDOW_GAMEPLAY_MS {
            return;
        }
        let dropping = &mut self.dropping;
        let span = pengvin_core::diagnostics::perf::WINDOW_SECS;
        if let Some((incident, baseline, recovering, low_secs, hits)) = &mut dropping.open {
            incident.windows.push(*window);
            if let Some(memory) = samples.back() {
                incident.memory.push(*memory);
            }
            incident.lowest_fps = incident.lowest_fps.map(|lowest| lowest.min(window.fps));
            if window.fps >= *baseline * RECOVERED_SHARE {
                *recovering += 1;
            } else {
                *recovering = 0;
                *low_secs += span;
                incident.events += 1;
                Self::drop_hits(hits, signals);
            }
            let recovered = *recovering >= LOW_WINDOWS;
            if recovered || incident.windows.len() >= DROP_WINDOWS {
                let (mut incident, _, _, low_secs, hits) = dropping.open.take().expect("open drop");
                incident.low_secs = Some(low_secs);
                incident.recovered = Some(recovered);
                incident.clues = hits.clues();
                dropping.recent = incident
                    .windows
                    .iter()
                    .rev()
                    .take(BASELINE_WINDOWS)
                    .rev()
                    .copied()
                    .collect();
                keep(&mut self.list, &mut self.dropped, incident);
            }
            return;
        }
        let baseline = (dropping.recent.len() == BASELINE_WINDOWS).then(|| {
            let mut rates: Vec<f32> = dropping.recent.iter().map(|window| window.fps).collect();
            rates.sort_by(f32::total_cmp);
            (rates[BASELINE_WINDOWS / 2 - 1] + rates[BASELINE_WINDOWS / 2]) / 2.0
        });
        let Some(baseline) = baseline.filter(|baseline| window.fps < baseline * DROP_SHARE) else {
            let low = std::mem::take(&mut dropping.low);
            for window in low.into_iter().chain([*window]) {
                if dropping.recent.len() == BASELINE_WINDOWS {
                    dropping.recent.pop_front();
                }
                dropping.recent.push_back(window);
            }
            return;
        };
        dropping.low.push(*window);
        if dropping.low.len() < LOW_WINDOWS {
            return;
        }
        let low = std::mem::take(&mut dropping.low);
        let mut hits = Hits::default();
        Self::drop_hits(&mut hits, signals);
        let incident = Incident {
            kind: IncidentKind::Drop,
            at_ms: low[0].at.saturating_mul(1000),
            phase: Phase::Gameplay,
            epoch: signals.epoch,
            events: low.len() as u32,
            baseline_fps: Some(baseline),
            lowest_fps: low.iter().map(|window| window.fps).min_by(f32::total_cmp),
            windows: dropping.recent.iter().chain(&low).copied().collect(),
            memory: samples
                .iter()
                .rev()
                .step_by(10)
                .take(BASELINE_WINDOWS + LOW_WINDOWS)
                .rev()
                .copied()
                .collect(),
            ..Incident::default()
        };
        dropping.open = Some((incident, baseline, 0, low.len() as u32 * span, hits));
    }

    fn drop_hits(hits: &mut Hits, signals: &Signals) {
        hits.of += 1;
        hits.eviction += u32::from(signals.evicting);
        if let Some(memory) = &signals.memory {
            hits.stall += u32::from(
                memory
                    .stall_percent
                    .is_some_and(|percent| percent >= STALL_PERCENT),
            );
            hits.io += u32::from(
                memory
                    .io_stall_percent
                    .is_some_and(|percent| percent >= IO_STALL_PERCENT),
            );
            hits.faults += u32::from(memory.major_faults.is_some_and(|faults| faults >= FAULTS));
        }
    }

    pub fn sample(&mut self, memory: &Memory, samples: &VecDeque<Memory>, signals: &Signals) {
        for open in [&mut self.open, &mut self.marking].into_iter().flatten() {
            if open.incident.memory.len() < CLIP_SAMPLES {
                open.incident.memory.push(*memory);
            }
        }
        let hot = [hot_memory(memory, samples), hot_video(memory, samples)];
        for (pressure, hot) in [&mut self.memory, &mut self.video].into_iter().zip(hot) {
            let rose = hot && !std::mem::replace(&mut pressure.hot, hot);
            if let Some((incident, quiet, seen)) = &mut pressure.open {
                incident.events += u32::from(rose);
                *seen += 1;
                if seen.is_multiple_of(PRESSURE_STEP) && incident.memory.len() < PRESSURE_POINTS {
                    incident.memory.push(*memory);
                }
                *quiet = if hot { 0 } else { *quiet + 1 };
                if *quiet >= PRESSURE_QUIET {
                    let (incident, _, _) = pressure.open.take().expect("open pressure");
                    pressure.closed_at = Some(memory.at);
                    keep(&mut self.list, &mut self.dropped, incident);
                }
                continue;
            }
            if !rose {
                continue;
            }
            if pressure
                .closed_at
                .is_some_and(|closed| memory.at.saturating_sub(closed) < PRESSURE_REGROUP)
                && let Some(last) = self
                    .list
                    .iter_mut()
                    .rev()
                    .find(|kept| kept.kind == pressure.kind)
            {
                last.events += 1;
                pressure.closed_at = Some(memory.at);
                continue;
            }
            let mut points: Vec<Memory> = samples
                .iter()
                .rev()
                .step_by(PRESSURE_STEP)
                .copied()
                .collect();
            points.reverse();
            pressure.open = Some((
                Incident {
                    kind: pressure.kind,
                    at_ms: memory.at.saturating_mul(1000),
                    phase: signals.phase,
                    epoch: signals.epoch,
                    events: 1,
                    memory: points,
                    ..Incident::default()
                },
                0,
                0,
            ));
        }
    }

    pub fn finish(&mut self) {
        self.close();
        self.close_mark();
        self.epoch_changed();
        for pressure in [&mut self.memory, &mut self.video] {
            if let Some((incident, _, _)) = pressure.open.take() {
                keep(&mut self.list, &mut self.dropped, incident);
            }
        }
    }

    pub fn marked(&self) -> Option<Incident> {
        match &self.marking {
            Some(open) => Some(open.close()),
            None => self.marked.clone(),
        }
    }

    pub fn snapshot(&self) -> (Vec<Incident>, u32) {
        let mut list = self.list.clone();
        let mut dropped = self.dropped;
        if let Some(open) = &self.open {
            keep(&mut list, &mut dropped, open.close());
        }
        if let Some((incident, _, _, low_secs, hits)) = &self.dropping.open {
            let mut incident = incident.clone();
            incident.low_secs = Some(*low_secs);
            incident.clues = hits.clues();
            keep(&mut list, &mut dropped, incident);
        }
        for pressure in [&self.memory, &self.video] {
            if let Some((incident, _, _)) = &pressure.open {
                keep(&mut list, &mut dropped, incident.clone());
            }
        }
        list.sort_by_key(|incident| incident.at_ms);
        (list, dropped)
    }
}

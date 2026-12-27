mod activity;
pub(super) mod idle;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use pengvin_core::bench_stats::{self, Segment, SegmentWindow};
use pengvin_core::console::Subscription;
use pengvin_core::gpu::nvidia::{self, Pass};
use pengvin_core::measurement::PresentOutcome;
use pengvin_gpu::d3d12x::{command_stats, pass_time, waves};
use pengvin_gpu::frame::{self, PresentSample};
use pengvin_gpu::um::nvk;
use pengvin_gpu::vk::stalls;
use pengvin_linux::mem;
use serde::{Deserialize, Serialize};

use super::{Launch, Passes, Round};

const MATERIALS: usize = 96;
const BINARIES: usize = 160;
const SHOWN_COPIES: usize = 40;
const MANY_CLOCKS: f64 = 100.0;

pub(super) struct Passive {
    events: Subscription<'static, bench_stats::Present>,
    draws: u64,
    start_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Free {
    pub summary: bench_stats::Summary,
    pub intervals_ns: Vec<u64>,
    pub duration_ns: u64,
    pub draws: u64,
    pub builds: u64,
    pub moved: bool,
    pub rejected: usize,
    pub tick_gap_ns: u64,
}

impl Passive {
    pub(super) fn start() -> Self {
        Self { events: frame::PRESENTS.subscribe(4096), draws: frame::drawn(), start_ns: frame::monotonic_ns() }
    }

    pub(super) fn finish(self, builds: u64, moved: bool, tick_gap_ns: u64) -> Option<Box<Free>> {
        let end_ns = frame::monotonic_ns();
        let draws = frame::drawn().saturating_sub(self.draws);
        let mut events = Vec::new();
        loop {
            match self.events.try_recv() {
                Ok(event) => events.push(event),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            }
        }
        let window = SegmentWindow { segment: Segment::Measured, start_ns: self.start_ns, end_ns };
        let rejected = events.iter().filter(|event| !event.accepted).count();
        let presents = events.into_iter().map(|event| (event, ()));
        let intervals_ns: Vec<_> = bench_stats::frame_intervals(presents, window).map(|(frame, ())| frame.frame_ns).collect();
        let summary = bench_stats::summarize_intervals(intervals_ns.iter().copied())?;
        Some(Box::new(Free { summary, intervals_ns, duration_ns: end_ns.saturating_sub(self.start_ns), draws, builds, moved, rejected, tick_gap_ns }))
    }
}

impl Free {
    pub(super) fn clean(&self) -> bool {
        let covered: u64 = self.intervals_ns.iter().sum();
        self.rejected == 0 && self.draws != 0 && self.builds == 0 && !self.moved && self.summary.interval_count >= 2
            && self.tick_gap_ns as f64 <= self.summary.max_frame_ms * 1e6 + 500e6
            && covered as f64 >= 0.9 * self.duration_ns as f64
    }

    pub(super) fn mean_ms(&self) -> f64 {
        self.intervals_ns.iter().sum::<u64>() as f64 / (1e6 * self.summary.interval_count.max(1) as f64)
    }
}

pub(super) struct Opening {
    _timing: stalls::Timing,
    pages: Option<nvk::PageWork>,
    reused: Option<u64>,
    traffic: Option<nvk::Traffic>,
    vram: Option<(u64, u64)>,
    vm: Option<[u64; 8]>,
    resting: Option<stalls::NvkResting>,
    bind_waits: Option<stalls::NvkBindWaits>,
    copies: [usize; 2],
    commands: command_stats::Counters,
    driver: Option<[u64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct Evidence {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pages: Option<BTreeMap<String, u64>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    reused_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    traffic: Option<BTreeMap<String, u64>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    used_and_budget_bytes: Option<[(u64, u64); 2]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    stray_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    plan: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    vm: Option<VirtualMemory>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    resting: Option<Resting>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    bind_waits: Option<BindWaits>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    commands: Option<BTreeMap<String, u64>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    driver_ns: Option<[u64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    direct_copies: Option<Copies>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    copied: Vec<Copied>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    attribution: Option<Attribution>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub(super) activity: Option<activity::Profiled>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    idle: Option<idle::Idle>,
    #[serde(skip)]
    pending: Vec<waves::Waves>,
    cpu_read_bytes: u64,
    bytes_moved_for_write: u64,
    presents: Vec<Present>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    timeline: Option<Timeline>,
    budgets: Vec<Budget>,
    paths: BTreeMap<String, Cost>,
    recorded_entries_and_rows: BTreeMap<String, [u64; 2]>,
    materials: Vec<Material>,
    other_materials: usize,
    binaries: Vec<Binary>,
    other_binaries: usize,
    recording_frames: BTreeMap<String, BTreeMap<String, u64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Copies {
    logical_bytes: u64,
    timed_ns: u64,
    effective_gb_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Copied {
    what: String,
    detail: String,
    queue: String,
    runs: u32,
    between_draws: u32,
    bytes: u64,
    ns: u64,
    beside_ns: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Attribution {
    with_program_ns: u64,
    matched_ids_ns: u64,
    mixed_materials_ns: u64,
    selector_ns: u64,
    specialized_ns: u64,
    base_selections: u64,
    specialized_selections: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct VirtualMemory {
    releases: u64,
    released_bytes: u64,
    reservations: u64,
    reserved_bytes: u64,
    unmaps: u64,
    unmapped_bytes: u64,
    maps: u64,
    mapped_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Resting {
    spans: u64,
    bytes: u64,
    peak_bytes: u64,
    rested: u64,
    returned: u64,
    early: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BindWaits {
    waited: u64,
    waited_ns: u64,
    longest_ns: u64,
    late: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Timeline {
    span_ns: u64,
    covered_ns: u64,
    overlap_ns: u64,
    largest_gap_ns: u64,
    unassigned_ns: u64,
    queues: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Present {
    id: u64,
    interval_ns: Option<u64>,
    cpu_ns: Option<u64>,
    busy_ns: Option<u64>,
    span_ns: Option<u64>,
    gfx_ns: Option<u64>,
    hold_ns: u64,
    missing_queries: u64,
    urgent: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Budget {
    pass: String,
    target_ns: u64,
    shared_time_ns: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    model: Option<Model>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Model {
    counted_shaders: u32,
    scalar_instructions: u64,
    texture_instructions: u64,
    tensor_ops: u64,
    estimated_floor_ns: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    estimated_rates: Option<serde_json::Value>,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
struct Cost {
    runs: u32,
    ns: u64,
    share_ns: u64,
}

impl Cost {
    fn add(&mut self, segment: &pass_time::Segment) {
        self.runs += 1;
        self.ns += segment.ns;
        self.share_ns += segment.share_ns;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Material {
    pass: String,
    programs: [u32; 4],
    #[serde(skip_serializing_if = "Option::is_none", default)]
    selection: Option<pass_time::Selection>,
    cost: Cost,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Binary {
    programs: Vec<u32>,
    stage: String,
    registers: u32,
    fits: u32,
    instructions: u32,
    profile: waves::Profile,
}

impl Opening {
    pub(super) fn now() -> Option<Box<Self>> {
        let vm = stalls::nvk_activity();
        let pages = nvk::page_work();
        if vm.is_none() && pages.is_none() && nvidia::plan().is_none() {
            return None;
        }
        idle::start();
        Some(Box::new(Self {
            _timing: stalls::time_window(),
            pages,
            reused: nvk::reused_bytes(),
            traffic: (vm.is_some() || pages.is_some()).then(nvk::traffic),
            vram: pengvin_gpu::device_budget(),
            vm,
            resting: stalls::nvk_resting(),
            bind_waits: stalls::nvk_bind_waits(),
            copies: mem::far::counts(),
            commands: command_stats::snapshot(),
            driver: stalls::kept_ns(),
        }))
    }

    pub(super) fn close(&self, samples: &[PresentSample]) -> Evidence {
        idle::stop();
        let vm = self.vm.zip(stalls::nvk_activity()).map(|(before, now)| {
            let [releases, released_bytes, reservations, reserved_bytes, unmaps, unmapped_bytes, maps, mapped_bytes] =
                std::array::from_fn(|i| now[i].saturating_sub(before[i]));
            VirtualMemory { releases, released_bytes, reservations, reserved_bytes, unmaps, unmapped_bytes, maps, mapped_bytes }
        });
        let resting = self.resting.zip(stalls::nvk_resting()).map(|(a, b)| Resting {
            spans: b.spans,
            bytes: b.bytes,
            peak_bytes: b.peak_bytes,
            rested: b.rested.saturating_sub(a.rested),
            returned: b.returned.saturating_sub(a.returned),
            early: b.early.saturating_sub(a.early),
        });
        let bind_waits = self.bind_waits.zip(stalls::nvk_bind_waits()).map(|(a, b)| BindWaits {
            waited: b.waited.saturating_sub(a.waited),
            waited_ns: b.waited_ns.saturating_sub(a.waited_ns),
            longest_ns: b.longest_ns,
            late: b.late.saturating_sub(a.late),
        });
        macro_rules! counts {
            ($from:ident, $to:ident; $($key:ident),*) => {
                BTreeMap::from([$( (stringify!($key).to_owned(), $to.$key.saturating_sub($from.$key)) ),*])
            };
        }
        let pages = self.pages.zip(nvk::page_work()).map(|(a, b)| counts!(a, b;
            batches, retained_bytes, joined, restored, maps, eligible_2m, eligible_64k, eligible_4k));
        let traffic = self.traffic.map(|a| {
            let b = nvk::traffic();
            counts!(a, b; to_card, to_ram, prefetched, hit, wait_us, held_us, refused)
        });
        let stray_bytes = nvk::stray_bytes();
        let reused_bytes = self.reused.zip(nvk::reused_bytes()).map(|(a, b)| b.saturating_sub(a));
        let used_and_budget_bytes = self.vram.zip(pengvin_gpu::device_budget()).map(|(a, b)| [a, b]);
        let from = self.commands;
        let to = command_stats::snapshot();
        let commands = (to.lists > from.lists).then(|| counts!(from, to; lists, launches, compiled, indirect, chained, barriers, deferred,
            idle_waits, shader_flushes, constant_invalidates, sked_invalidates, mme_fences, host_fences, skipped_draws));
        let driver_ns = self.driver.zip(stalls::kept_ns()).map(|(a, b)| std::array::from_fn(|i| b[i].saturating_sub(a[i])));
        let [read, moved] = mem::far::counts();
        let mut shown: Vec<_> = samples.iter().filter(|s| s.outcome == PresentOutcome::Accepted).collect();
        shown.sort_unstable_by_key(|s| s.at_ns);
        let mut last = None;
        let presents = shown.into_iter().map(|s| Present {
            id: s.present_id,
            interval_ns: last.replace((s.present_id, s.at_ns)).and_then(|(id, at)| {
                (id.checked_add(1) == Some(s.present_id) && s.at_ns > at).then(|| s.at_ns - at)
            }),
            cpu_ns: s.timing.cpu_busy_ns,
            busy_ns: s.timing.gpu_busy_ns,
            span_ns: s.timing.gpu_span_ns,
            gfx_ns: s.timing.gfx_busy_ns,
            hold_ns: s.hold_ns,
            missing_queries: s.timing.title_queries_lost,
            urgent: s.urgent_compiles + s.urgent_links,
        }).collect();
        Evidence {
            vm, resting, bind_waits, commands, driver_ns, presents, pages, traffic, reused_bytes, used_and_budget_bytes, stray_bytes,
            cpu_read_bytes: (read.saturating_sub(self.copies[0]) as u64).saturating_mul(mem::PAGE as u64),
            bytes_moved_for_write: (moved.saturating_sub(self.copies[1]) as u64).saturating_mul(mem::far::UNIT as u64),
            ..Evidence::default()
        }
    }
}

fn category(name: &str) -> Pass {
    if name == pass_time::COPIES { Pass::Transfers } else { nvidia::pass(name) }
}

impl Evidence {
    pub(super) fn rows(&self, passes: &Passes, mut emit: impl FnMut(&str, u32, f64)) {
        let window = u32::from(passes.stop) << 24 | u32::from(passes.programs) << 23;
        emit("round.timed_frames", window, f64::from(passes.frames));
        if passes.frames == 0 {
            return;
        }
        let frames = f64::from(passes.frames);
        let each = |value: u64| value as f64 / frames;
        if let Some(clock) = &self.timeline {
            emit("round.queues", window, f64::from(clock.queues));
            emit("round.covered_ms", window, each(clock.covered_ns) / 1e6);
            emit("round.overlap_ms", window, each(clock.overlap_ns) / 1e6);
            emit("round.unassigned_ms", window, each(clock.unassigned_ns) / 1e6);
            emit("round.largest_gap_ms", window, clock.largest_gap_ns as f64 / 1e6);
        }
        if let Some(idle) = &self.idle {
            idle.emit(|name, value| emit(name, window, value));
        }
        if let Some(vm) = &self.vm {
            emit("round.mapped_bytes", window, each(vm.mapped_bytes));
            emit("round.unmapped_bytes", window, each(vm.unmapped_bytes));
        }
        if let Some(resting) = &self.resting {
            emit("round.resting_spans", window, resting.spans as f64);
            emit("round.resting_bytes", window, resting.bytes as f64);
            emit("round.resting_peak_bytes", window, resting.peak_bytes as f64);
            emit("round.rested", window, resting.rested as f64);
            emit("round.rested_returned", window, resting.returned as f64);
            emit("round.rested_early", window, resting.early as f64);
        }
        if let Some(binds) = &self.bind_waits {
            emit("round.bind_waits", window, each(binds.waited));
            emit("round.bind_wait_ms", window, each(binds.waited_ns) / 1e6);
            emit("round.bind_wait_longest_ms", window, binds.longest_ns as f64 / 1e6);
            emit("round.late_binds", window, each(binds.late));
        }
        if let Some(copies) = &self.direct_copies {
            emit("round.copy_logical_bytes", window, each(copies.logical_bytes));
            emit("round.copy_ns", window, each(copies.timed_ns));
            emit("round.copy_effective_gb_s", window, copies.effective_gb_s);
        }
        let mut copied = BTreeMap::<(&str, &str), [u64; 4]>::new();
        for row in &self.copied {
            let sum = copied.entry((row.what.as_str(), row.queue.as_str())).or_default();
            for (sum, more) in sum.iter_mut().zip([row.ns, u64::from(row.runs), u64::from(row.between_draws), row.bytes]) {
                *sum += more;
            }
        }
        for ((what, queue), [ns, runs, between_draws, bytes]) in copied {
            let name = format!("{what} {queue}").replace(|c: char| !c.is_ascii_alphanumeric(), "_");
            emit(&format!("round.copied_{name}_ms"), window, each(ns) / 1e6);
            emit(&format!("round.copied_{name}_times"), window, each(runs));
            emit(&format!("round.copied_{name}_between_draws"), window, each(between_draws));
            emit(&format!("round.copied_{name}_bytes"), window, each(bytes));
        }
        if let Some(a) = &self.attribution {
            emit("round.shader_share_ns", window, each(a.with_program_ns));
            emit("round.binary_match_ns", window, each(a.matched_ids_ns));
            emit("round.selector_share_ns", window, each(a.selector_ns));
            emit("round.specialized_share_ns", window, each(a.specialized_ns));
            emit("round.selector_base", window, each(a.base_selections));
            emit("round.selector_hits", window, each(a.specialized_selections));
        }
        if let Some(reused) = self.reused_bytes {
            emit("round.reused_bytes", window, each(reused));
        }
        for counts in [&self.commands, &self.traffic, &self.pages].into_iter().flatten() {
            for (name, value) in counts {
                emit(&format!("round.{name}"), window, each(*value));
            }
        }
        for (name, [entries, rows]) in &self.recorded_entries_and_rows {
            emit(&format!("round.{name}_entries"), window, each(*entries));
            emit(&format!("round.{name}_rows"), window, each(*rows));
        }
        for (index, budget) in self.budgets.iter().enumerate() {
            let subject = window | index as u32;
            emit("round.budget_ms", subject, budget.target_ns as f64 / 1e6);
            emit("round.share_ms", subject, budget.shared_time_ns as f64 / 1e6);
        }
        for bin in &self.binaries {
            let [program] = bin.programs.as_slice() else { continue };
            emit("round.program_stop", *program, f64::from(passes.stop));
            emit("round.registers", *program, f64::from(bin.registers));
            emit("round.fits", *program, f64::from(bin.fits));
            emit("round.instructions", *program, f64::from(bin.instructions));
            emit("round.spills", *program, f64::from(bin.profile.spills));
            emit("round.fills", *program, f64::from(bin.profile.fills));
            emit("round.wait_sites", *program, f64::from(bin.profile.wait_sites));
        }
    }

    pub(super) fn capture(&mut self, taken: waves::Taken, count: u32) {
        self.activity = Some(activity::Profiled::collect(&taken, count));
        self.pending = taken.rows;
    }

    pub(super) fn programs(&mut self, rows: Vec<waves::Waves>) {
        self.binaries = rows.into_iter().filter_map(|row| Some(Binary {
            programs: row.programs,
            stage: super::title::stage_named(row.stage).to_owned(),
            registers: row.registers,
            instructions: row.instructions,
            fits: row.fits,
            profile: row.profile?,
        })).collect();
    }

    pub(super) fn measured(&mut self, taken: &pass_time::Taken, count: u32, waves: Option<&super::Waves>) {
        self.idle = idle::Idle::take(count);
        let pass_time::Timeline { span_ns, covered_ns, overlap_ns, largest_gap_ns, unassigned_ns, queues } = taken.timeline;
        self.timeline = Some(Timeline { span_ns, covered_ns, overlap_ns, largest_gap_ns, unassigned_ns, queues });
        self.recorded_entries_and_rows = taken.paths.iter().map(|&(name, entries, rows)| (name.to_owned(), [entries, rows])).collect();
        let mut spent = BTreeMap::<Pass, u64>::new();
        let mut stages = HashMap::<u32, BTreeMap<Pass, u64>>::new();
        self.direct_copies = (taken.copy_ns > 0 && taken.copy_bytes > 0).then(|| Copies {
            logical_bytes: taken.copy_bytes,
            timed_ns: taken.copy_ns,
            effective_gb_s: taken.copy_bytes as f64 / taken.copy_ns as f64,
        });
        self.copied = taken.copied.iter().map(|row| Copied {
            what: row.what.to_owned(),
            detail: row.detail.clone(),
            queue: row.queue.to_owned(),
            runs: row.times,
            between_draws: row.between_draws,
            bytes: row.bytes,
            ns: row.ns,
            beside_ns: row.beside_ns,
        }).collect();
        let mut materials = BTreeMap::<(&str, [u32; 4], Option<pass_time::Selection>), Cost>::new();
        let known: HashSet<_> = self.binaries.iter().flat_map(|bin| bin.programs.iter().copied()).collect();
        for segment in &taken.segments {
            let pass = category(segment.pass);
            *spent.entry(pass).or_default() += segment.share_ns;
            let frame = self.recording_frames.entry(segment.frame.to_string()).or_default();
            *frame.entry(pass.name().to_owned()).or_default() += segment.share_ns;
            if segment.path == "all" {
                continue;
            }
            self.paths.entry(segment.path.to_owned()).or_default().add(segment);
            for id in segment.programs.into_iter().filter(|id| *id != 0) {
                *stages.entry(id).or_default().entry(pass).or_default() += segment.share_ns;
            }
            let attribution = self.attribution.get_or_insert_with(|| Attribution {
                base_selections: taken.selections[0], specialized_selections: taken.selections[1], ..Attribution::default()
            });
            if segment.programs != [0; 4] {
                attribution.with_program_ns += segment.share_ns;
                if segment.programs.iter().all(|id| *id == 0 || known.contains(id)) {
                    attribution.matched_ids_ns += segment.share_ns;
                }
            } else if segment.path == "materials" {
                attribution.mixed_materials_ns += segment.share_ns;
            }
            if let Some(selector) = segment.selection {
                attribution.selector_ns += segment.share_ns;
                if selector.specialized {
                    attribution.specialized_ns += segment.share_ns;
                }
            }
            if segment.selection.is_some() || matches!(segment.path, "draw" | "mesh" | "stream") {
                materials.entry((segment.pass, segment.programs, segment.selection)).or_default().add(segment);
            }
        }
        self.other_materials = materials.len().saturating_sub(MATERIALS);
        self.materials = materials.into_iter().map(|((name, programs, selection), cost)| Material { pass: name.to_owned(), programs, selection, cost }).collect();
        self.materials.sort_by_key(|m| (m.selection.is_none(), std::cmp::Reverse(m.cost.share_ns)));
        self.materials.truncate(MATERIALS);
        let hot = |codes: &[u32]| codes.iter().filter_map(|id| stages.get(id)).flat_map(|by| by.values()).sum::<u64>();
        self.other_binaries = self.binaries.len().saturating_sub(BINARIES);
        self.binaries.sort_by_cached_key(|bin| (std::cmp::Reverse(hot(&bin.programs)), bin.programs.clone(), bin.stage.clone(), bin.instructions));
        self.binaries.truncate(BINARIES);
        let raw = std::mem::take(&mut self.pending);
        let models = self.activity.as_mut().map(|data| data.assign(&raw, &stages)).unwrap_or_default();
        let Some(plan) = nvidia::plan() else { return };
        let card = waves.and_then(|w| w.mhz).map_or(*plan, |mhz| plan.at_clock(mhz.round() as u32));
        self.plan = serde_json::to_value(card).ok();
        for pass in Pass::ALL {
            let shared_time_ns = spent.get(&pass).copied().unwrap_or_default() / u64::from(count.max(1));
            let model = models.get(&pass).map(|(work, shaders)| Model {
                counted_shaders: *shaders,
                scalar_instructions: work.instructions,
                texture_instructions: work.textures,
                tensor_ops: work.tensor_ops,
                estimated_floor_ns: card.floor_ns(work),
                estimated_rates: serde_json::to_value(card.rates(work)).ok().map(|mut rates| {
                    for missing in ["vram_ns", "raster_ns", "traversal_ns", "serial_ns"] {
                        rates[missing] = serde_json::Value::Null;
                    }
                    rates
                }),
            });
            self.budgets.push(Budget { pass: pass.name().to_owned(), target_ns: plan.budget_ns(pass), shared_time_ns, model });
        }
    }
}

pub(super) struct Stops {
    pub clocks: f64,
    pub ms: [f64; 2],
    pub each_us: f64,
    pub own: Option<f64>,
}

impl Stops {
    pub(super) fn all_ms(&self) -> Option<f64> {
        self.own.map(|own| own * self.each_us / 1e3)
    }
}

pub(super) fn stops(launch: &Launch, passes: &Passes) -> Option<Stops> {
    if passes.programs || passes.frames == 0 || passes.full {
        return None;
    }
    let clocks: f64 = passes.rows.iter().map(|row| row.times).sum();
    let mut usual: Vec<f64> = launch.cells.iter()
        .filter(|cell| cell.stop == passes.stop && cell.flipped.is_none() && cell.walked_m.is_none() && cell.moved_m < 0.1)
        .filter_map(|cell| cell.gpu_ms)
        .collect();
    usual.sort_unstable_by(f64::total_cmp);
    let ms = [*usual.get(usual.len() / 2)?, passes.gpu_ms?];
    if clocks < MANY_CLOCKS || ms[1] <= ms[0] {
        return None;
    }
    let counted = passes.evidence.as_ref().and_then(|data| data.commands.as_ref()).and_then(|counts| counts.get("idle_waits"));
    Some(Stops {
        clocks,
        ms,
        each_us: (ms[1] - ms[0]) * 1e3 / clocks,
        own: counted.map(|&count| count as f64 / f64::from(passes.frames)),
    })
}

pub(super) fn describe(out: &mut String, round: &Round, launch: &Launch, passes: &Passes) {
    let Some(data) = &passes.evidence else { return };
    let frames = f64::from(passes.frames.max(1));
    let ms = |ns: u64| ns as f64 / (frames * 1e6);
    if let Some(clock) = &data.timeline {
        let _ = writeln!(out, "\n{} queues: {:.2} ms covered per frame, {:.2} ms overlapping, {:.2} ms between stamps without a timed command. Longest gap: {:.2} ms.",
            clock.queues, ms(clock.covered_ns), ms(clock.overlap_ns), ms(clock.span_ns.saturating_sub(clock.covered_ns)), clock.largest_gap_ns as f64 / 1e6);
        if clock.unassigned_ns != 0 {
            let _ = writeln!(out, "{:.2} ms per frame with an unknown queue. Overlap is a lower bound.", ms(clock.unassigned_ns));
        }
    }
    if let Some(idle) = &data.idle {
        idle.describe(out, passes.gpu_ms, data.timeline.as_ref().map(|clock| ms(clock.covered_ns)));
    }
    if let Some(copies) = &data.direct_copies {
        let _ = writeln!(out, "\nDirect buffer copies with timed windows: {:.2} MiB in {:.3} ms per frame, {:.2} effective GB/s. Logical bytes, not VRAM or PCIe traffic.",
            copies.logical_bytes as f64 / frames / 1048576.0, ms(copies.timed_ns), copies.effective_gb_s);
    }
    if passes.programs && !data.copied.is_empty() {
        let _ = writeln!(out, "\n| copy | what | queue | times per frame | between draws | KiB | ms | with other work beside |\n|---|---|---|---:|---:|---:|---:|---:|");
        for row in data.copied.iter().take(SHOWN_COPIES) {
            let each = |value: f64| value / frames;
            let _ = writeln!(out, "| {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.3} | {:.3} |", row.what, row.detail, row.queue,
                each(f64::from(row.runs)), each(f64::from(row.between_draws)), each(row.bytes as f64 / 1024.0), ms(row.ns), ms(row.beside_ns));
        }
        let ns = data.copied.iter().map(|row| row.ns).sum::<u64>();
        let _ = writeln!(out, "\n{:.3} ms of copies per frame. Each runs from the end of the work before it to the end of its own, with the wait that follows it.", ms(ns));
    }
    if let Some(vm) = &data.vm {
        let _ = writeln!(out, "\nPer frame: {:.1} VM maps ({:.2} MiB), {:.1} unmaps ({:.2} MiB), {:.1} KiB read back by the CPU.",
            vm.maps as f64 / frames, vm.mapped_bytes as f64 / frames / 1048576.0, vm.unmaps as f64 / frames,
            vm.unmapped_bytes as f64 / frames / 1048576.0, data.cpu_read_bytes as f64 / frames / 1024.0);
    }
    if let Some([(before, _), (after, budget)]) = data.used_and_budget_bytes {
        let mib = |bytes: u64| bytes as f64 / 1048576.0;
        let _ = writeln!(out, "\nVRAM: {:.0} to {:.0} MiB used, {:.0} MiB budget.", mib(before), mib(after), mib(budget));
    }
    if let Some(traffic) = &data.traffic {
        let each = |name: &str| traffic.get(name).copied().unwrap_or(0) as f64 / frames;
        let _ = writeln!(out, "\nPage migrations per frame: {:.1} KiB to VRAM, {:.1} KiB to RAM, {:.1} µs waiting, {:.1} KiB refused. These are not total bus traffic.",
            each("to_card") / 1024.0, each("to_ram") / 1024.0, each("wait_us"), each("refused") / 1024.0);
    }
    if let Some(pages) = &data.pages {
        let kib = |name: &str| pages.get(name).copied().unwrap_or(0) as f64 / frames / 1024.0;
        let _ = writeln!(out, "\nMappings per frame: {:.1} KiB retained, {:.1} KiB eligible for 2 MiB pages, {:.1} for 64 KiB, {:.1} for 4 KiB.",
            kib("retained_bytes"), kib("eligible_2m"), kib("eligible_64k"), kib("eligible_4k"));
    }
    if let Some([begin, end, submit]) = data.driver_ns {
        let _ = writeln!(out, "\nThread time in driver calls per frame: {:.2} ms beginning buffers, {:.2} ending, {:.2} submitting.", ms(begin), ms(end), ms(submit));
    }
    if let Some(commands) = &data.commands {
        let each = |name: &str| commands.get(name).copied().unwrap_or(0) as f64 / frames;
        let _ = writeln!(out, "\n{:.0} launches per frame, {:.0} precompiled, {:.0} indirect, {:.0} chained. {:.0} idle waits, {:.0} shader flushes, {:.0} constant invalidations.",
            each("launches"), each("compiled"), each("indirect"), each("chained"), each("idle_waits"), each("shader_flushes"), each("constant_invalidates"));
    }
    if let Some(stops) = stops(launch, passes) {
        let [before, after] = stops.ms;
        let _ = write!(out, "\n{:.0} clocks per frame took the card from {before:.2} to {after:.2} ms, {:.1} µs each.", stops.clocks, stops.each_us);
        let own = stops.own.zip(stops.all_ms()).map_or_else(String::new, |(count, ms)| {
            format!(" At that price the {count:.0} waits between passes come to about {ms:.1} ms, an estimate: a clock also keeps apart work that could overlap.")
        });
        let _ = writeln!(out, "{own}");
    }
    if !data.recorded_entries_and_rows.is_empty() {
        let _ = writeln!(out, "\n| recorded path | groups or binds per frame | rows per frame |\n|---|---:|---:|");
        for (name, [entries, rows]) in &data.recorded_entries_and_rows {
            let _ = writeln!(out, "| {name} | {:.1} | {:.1} |", *entries as f64 / frames, *rows as f64 / frames);
        }
        if passes.programs {
            let _ = writeln!(out, "\nPer-shader timing separates dispatches and meshes that can run together in the pass window.");
        }
    }
    let usable = |p: &Passes| p.programs && p.frames > 0 && p.lost == 0 && !p.full;
    let model = round.launches.iter().find(|other| {
        other.waves && !other.small_pages && other.lived() && other.complete != Some(false) && launch.complete != Some(false)
            && !launch.render.contains(&0) && other.render == launch.render && other.output == launch.output
            && other.target == launch.target && other.quick == launch.quick && other.set == launch.set
    }).and_then(|other| other.passes.iter().find(|p| {
        p.stop == passes.stop && usable(p) && usable(passes) && p.queues.and_then(|q| q.ran) == passes.queues.and_then(|q| q.ran)
    })).and_then(|p| p.evidence.as_ref());
    if !data.budgets.is_empty() {
        let quality = if launch.target {
            format!("Series S, {} {}", round.upscaler, if launch.quick { "Performance" } else { "Quality" })
        } else {
            "Series X, upscaling off".to_owned()
        };
        let ([x, y], [w, h]) = (launch.render, launch.output);
        let _ = writeln!(out, "\n{x}x{y} internal, {w}x{h} output, {quality}. The engineering budget is a design target, not a measurement at this resolution. \
            Timed commands share overlap equally. Times exclude gaps and untimed work.\n\n| pass | timed share (ms) | budget | over budget | estimated floor | share minus estimate |\n|---|---:|---:|---:|---:|---:|");
        for budget in &data.budgets {
            let took = budget.shared_time_ns as f64 / 1e6;
            let target = budget.target_ns as f64 / 1e6;
            let estimate = model.and_then(|m| m.budgets.iter().find(|b| b.pass == budget.pass)).and_then(|b| b.model.as_ref());
            let pair = estimate.map_or_else(|| "n/a | n/a".to_owned(), |m| {
                let floor = m.estimated_floor_ns as f64 / 1e6;
                format!("{floor:.2} | {:+.2}", took - floor)
            });
            let _ = writeln!(out, "| {} | {took:.2} | {target:.2} | {:+.2} | {pair} |", budget.pass, took - target);
        }
        if model.is_some() {
            let _ = writeln!(out, "\nBudgets use the nominal clock. Estimates use the clock sample when available, static instruction and texture counts times measured warps, and the shapes of visited matrix operations. Static counts include the clock code and ignore branch and loop frequency. Memory traffic, rasterization, ray tests, serial dependencies and unmatched shaders are absent, not zero.");
        }
    }
    if let Some(a) = &data.attribution {
        let _ = writeln!(out, "\n{:.2} ms per frame tagged by shader, {:.2} ms with all IDs seen in unclocked binaries. {:.2} ms in batches without a unique shader.",
            ms(a.with_program_ns), ms(a.matched_ids_ns), ms(a.mixed_materials_ns));
        let selected = a.base_selections + a.specialized_selections;
        if selected > 0 {
            let _ = writeln!(out, "\nMaterial selector: {} of {} binds used a specialized shader ({:.2} of {:.2} ms per frame). This identifies the masked setting, not a unique asset.",
                a.specialized_selections, selected, ms(a.specialized_ns), ms(a.selector_ns));
        }
    }
    if !data.materials.is_empty() {
        let _ = writeln!(out, "\n| shader stages | material setting | pass | ms per frame |\n|---|---|---|---:|");
        for material in data.materials.iter().take(12) {
            let ids = material.programs.iter().filter(|&&id| id != 0).map(|id| format!("{id:08x}")).collect::<Vec<_>>().join("/");
            let key = material.selection.map_or_else(|| "unknown".to_owned(), |s| {
                format!("`u{} & {:08x} = {:08x}` {}", s.word, s.mask, s.value, if s.specialized { "specialized" } else { "base" })
            });
            let _ = writeln!(out, "| `{ids}` | {key} | {} | {:.2} |", material.pass, ms(material.cost.share_ns));
        }
    }
    if !data.binaries.is_empty() {
        let _ = writeln!(out, "\n| unclocked shader | stage | regs | warps per SM | spill / fill sites | scratch B | loads / stores | textures | waits | TTU / MMA |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for bin in data.binaries.iter().take(25) {
            let profile = &bin.profile;
            let first = bin.programs.first().copied().unwrap_or_default();
            let _ = writeln!(out, "| `{first:08x}` | {} | {} | {} | {} / {} | {} | {} / {} | {} | {} | {} / {} |", bin.stage, bin.registers, bin.fits,
                profile.spills, profile.fills, profile.scratch, profile.loads, profile.stores, profile.textures, profile.wait_sites, profile.ttu_go, profile.mma);
        }
    }
}

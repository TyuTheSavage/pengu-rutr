use crate::run::driver::NVIDIA;
use crate::settings::{FrameGeneration, Settings};
use pengvin_gui::locale::en;
use crate::setup::Step;
use pengvin_game::{
    graphics_settings::Quality,
    resolution::{self, Fsr4Preset, Output, Upscaler},
};
use pengvin_gpu::vk::{
    context::Adapter,
    host::{Dp4a, MenuFacts, Rdna},
};
use toml::Value;

pub type Edits = Vec<(&'static str, Value)>;
pub type Current = std::collections::BTreeMap<String, Value>;

// Keep the player's multiplier. The FSR picker offers at most five frames.
pub fn frame_count(s: &Settings, generation: FrameGeneration) -> u32 {
    let frames = s.display.frame_generation_frames.get();
    match generation {
        FrameGeneration::Off => 1,
        FrameGeneration::Fsr => frames.min(5),
        _ => frames,
    }
}

// Use the same effective values when comparing, testing and writing. An unset
// graphics override inherits the active preset, even in a named profile.
pub fn current(source: &crate::settings::Resolved) -> Current {
    let mut values: Current = crate::graphics_ui::preset_fill(source.settings.graphics.preset)
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    for entry in source.entries() {
        if (entry.key.starts_with("graphics.") || entry.key.starts_with("display."))
            && let Some(v) = entry.value
        {
            values.insert(entry.key, v);
        }
    }
    values
}

/// None means the player explicitly allowed tuning. Monitor, Off and Native AA
/// are fixed choices, even when they came from an inherited setting.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub output: Option<Output>,
    pub upscaler: Option<Upscaler>,
    pub quality: Option<Fsr4Preset>,
    pub generation: Option<FrameGeneration>,
}

impl Setup {
    pub fn from_settings(s: &Settings) -> Self {
        Self {
            output: Some(s.display.output.unwrap_or(Output::Monitor)),
            upscaler: Some(s.display.upscaler),
            quality: Some(s.display.upscaler_quality),
            generation: Some(s.display.frame_generation),
        }
    }
}

#[derive(Clone)]
pub struct Machine {
    pub gpu: Adapter,
    /// `Driver::label` of the driver that runs the title on this card.
    pub driver: &'static str,
    pub monitor: (u32, u32),
    pub threads: usize,
    pub upscalers: Vec<Upscaler>,
    pub generators: Vec<FrameGeneration>,
    pub regeneration: bool,
}

impl Machine {
    pub fn detect(gpu: Adapter, driver: &'static str, monitor: (u32, u32), s: &Settings) -> Self {
        let caps = MenuFacts::resolve(gpu.vendor, gpu.device, &gpu.name);
        let fsr = Step::Fsr4.installed(s);
        let mut upscalers = vec![Upscaler::Title, Upscaler::Off];
        if fsr {
            upscalers.push(Upscaler::Fsr3);
            if caps.rdna != Rdna::None {
                upscalers.push(Upscaler::Fsr4);
            }
            if Step::Dlss.installed(s) {
                upscalers.push(Upscaler::Dlss);
            }
        }
        if (fsr || !s.title.menu) && caps.dp4a == Dp4a::Present && Step::Xess.installed(s) {
            upscalers.push(Upscaler::Xess);
        }
        let mut generators = vec![FrameGeneration::Off];
        if Step::Xefg.installed(s) {
            generators.push(FrameGeneration::Xefg);
        }
        if Step::Dlssg.installed(s) {
            generators.push(FrameGeneration::Lite);
            generators.push(FrameGeneration::Full);
        }
        if Step::ApexNr.installed(s) {
            generators.push(FrameGeneration::ApexNr);
        }
        if fsr
            && (s.display.frame_generation_frames.get() < 3 || Step::FsrMfg.installed(s))
            && s.paths
                .fsr4()
                .join(pengvin_hle::modules::fidelityfx::FRAMEGEN_DLL)
                .is_file()
        {
            generators.push(FrameGeneration::Fsr);
        }
        Self {
            regeneration: caps.rdna != Rdna::None && Step::RayRegeneration.installed(s),
            gpu,
            driver,
            monitor,
            upscalers,
            generators,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }

    pub fn matched_output(&self) -> (u32, u32) {
        resolution::automatic_output_for(self.monitor).unwrap_or_else(resolution::default_output)
    }

    pub(super) fn extent(&self, s: &Settings, output: Output) -> (u32, u32) {
        if s.title.menu {
            return crate::pengvin_menu::menu_output_for(
                Some(output),
                crate::pengvin_menu::config::aspect_ratio_value(s.display.aspect_ratio.row()),
                Some(self.monitor),
            )
            .unwrap_or_else(resolution::default_output);
        }
        match output {
            Output::Monitor => self.matched_output(),
            Output::Size(w, h) => (w, h),
        }
    }

    pub fn outputs(&self) -> Vec<Output> {
        let (w, h) = self.monitor;
        let mut sizes = vec![Output::Monitor];
        if resolution::supported((w, h)) {
            sizes.push(Output::Size(w, h));
        }
        for (x, y) in super::super::welcome::sizes_for((w, h)) {
            if y >= 720 && resolution::supported((x, y)) {
                sizes.push(Output::Size(x, y));
            }
        }
        sizes
    }

    // Relative throughput used until the first city result rescales the prediction.
    // 0x7550 is the measured RX 9070 XT reference (see upgrades). The 0x744c
    // family, integrated GPUs and memory tiers are estimates, not device timings.
    fn capacity(&self) -> f64 {
        if self.gpu.integrated {
            return 0.27;
        }
        let vram = self.gpu.local_vram_mib;
        match (self.gpu.vendor, self.gpu.device) {
            (0x1002, 0x7550) => 1.0,
            (0x1002, 0x744c) => 0.9,
            (NVIDIA, device) => nvidia_capacity(self.driver, device),
            _ if vram >= 20 * 1024 => 1.12,
            _ if vram >= 14 * 1024 => 0.82,
            _ if vram >= 10 * 1024 => 0.65,
            _ => 0.45,
        }
    }

    /// Whether the first estimate can be far off, so that only a test tells.
    pub(super) fn rough(&self) -> bool {
        self.gpu.vendor == NVIDIA
    }
}

// Provisional factors for NVIDIA cards, one set per driver. Each is this model's frame time for the RX 9070 XT
// over a posted one for the card, both with the Series X preset. One run or a few stand behind each, so expect
// 25 % either way. The cards get faster with almost every merge: put a newer result in here.
fn nvidia_capacity(driver: &str, device: u32) -> f64 {
    match (driver, device) {
        // RTX 5070 Ti: 44.2 ms at 1280 × 720 (1080p DLSS Quality), four stops (`main` in #74).
        ("nvidia", 0x2c05) => 0.25,
        // RTX 4060 Ti 16 GB: 70.0 ms at 1920 × 1080, seven stops (`main` in #74).
        ("nvidia", 0x2805) => 0.21,
        // RTX 5070 Ti: 70.6 ms at 1920 × 1080, busy downtown only (#98).
        ("nvk", 0x2c05) => 0.20,
        // RTX 4070, on either of its two chips: 84.1 ms at 1920 × 1080, seven stops (#98).
        ("nvk", 0x2709 | 0x2786) => 0.17,
        // No result posted. Lower than every card that has one: too slow a guess costs image detail until the
        // first test, too fast a guess costs the test.
        ("nvk", _) => 0.14,
        _ => 0.17,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Goal {
    pub priority: u8,
    pub fps: Option<f64>,
    pub lows: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub original: bool,
    textures: Textures,
    pub output: Output,
    pub size: (u32, u32),
    pub render: (u32, u32),
    pub upscaler: Upscaler,
    pub quality: Fsr4Preset,
    pub generation: FrameGeneration,
    pub level: u8,
    pub detail: f64,
    pub predicted: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Textures {
    quality: Quality,
    streaming: Quality,
    upgrades: i64,
}

impl Textures {
    fn new(budget: u64, level: u8) -> Self {
        use Quality::{High, Low, Medium, Ultra};
        let (quality, streaming, upgrades) = match budget {
            15_000.. if level >= 8 => (Ultra, High, 5),
            12_500.. => (Ultra, Medium, 4),
            9_000.. => (High, Medium, 4),
            6_500.. => (High, Low, 2),
            _ => (Medium, Low, 2),
        };
        Self {
            quality,
            streaming,
            upgrades,
        }
    }

    fn lighter(self) -> Self {
        use Quality::{High, Low, Medium};
        // Reduce distant streaming first. Keep nearby textures sharp if the
        // lighter transfer load is enough to get rid of the stalls.
        match self.streaming {
            High => Self {
                streaming: Medium,
                upgrades: 4,
                ..self
            },
            Medium => Self {
                streaming: Low,
                upgrades: 2,
                ..self
            },
            _ => Self {
                quality: if self.quality == Quality::Ultra {
                    High
                } else {
                    Medium
                },
                ..self
            },
        }
    }
}

fn options<T: Copy>(fixed: Option<T>, available: &[T]) -> Vec<T> {
    fixed.map_or_else(|| available.to_vec(), |item| vec![item])
}

#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub average: f64,
    pub low: Option<f64>,
    pub displayed: Option<f64>,
    pub pacing_ms: Option<f64>,
    pub hitches: u64,
    pub worst_ms: f64,
    pub shader_hitch: bool,
    pub peak_vram_mib: Option<u64>,
    pub card_peak_mib: Option<u64>,
}

impl Reading {
    pub fn metric(self, goal: Goal) -> Option<f64> {
        if goal.lows {
            self.low
        } else {
            Some(self.average)
        }
        .filter(|fps| fps.is_finite() && *fps > 0.0)
    }

    // Allow some run-to-run noise. A faster mean can hide recurring stalls,
    // especially with generated frames. Compare only equal-length city runs.
    fn rougher_than(self, other: Self) -> bool {
        self.hitches >= other.hitches + 2
            || (self.hitches > 0 && self.worst_ms >= 100. && self.worst_ms > other.worst_ms * 1.5)
            || self
                .pacing_ms
                .zip(other.pacing_ms)
                .is_some_and(|(now, before)| now > before * 1.5 && now > before + 2.0)
            || self.low.zip(other.low).is_some_and(|(low, reference)| {
                low < reference * 0.90
                    && (self.average >= other.average * 0.95
                        || low / self.average < reference / other.average * 0.90)
            })
    }

    pub(super) fn uneven(self) -> bool {
        self.hitches >= 2
            || (self.hitches > 0 && self.worst_ms >= 100.)
            || self.low.is_some_and(|low| low < self.average * 0.67)
    }
}

#[derive(Clone)]
pub struct Search {
    pub goal: Goal,
    pub(super) candidates: Vec<Candidate>,
    vram_mib: u64,
    pub original: Option<Candidate>,
    pub results: Vec<(Candidate, Reading)>,
}

impl Search {
    pub fn new(s: &Settings, machine: &Machine, setup: Setup, goal: Goal) -> Result<Self, String> {
        let mut candidates = Vec::new();
        let mut original = None;
        let outputs = match setup.output {
            Some(fixed) => vec![fixed],
            None => machine.outputs().into_iter().skip(1).collect(),
        };
        let mut display = s.display.clone();
        let generators = options(setup.generation, &machine.generators);
        let providers = options(setup.upscaler, &machine.upscalers);
        let caps = MenuFacts::resolve(machine.gpu.vendor, machine.gpu.device, &machine.gpu.name);
        if setup.upscaler == Some(Upscaler::Fsr4) && caps.rdna == Rdna::None {
            return Err(en("FSR 4 needs a Radeon RDNA 2 or newer. Choose another upscaler.").into());
        }
        if setup.upscaler == Some(Upscaler::Xess) && caps.dp4a != Dp4a::Present {
            return Err(en("This card can’t run XeSS. Choose another upscaler.").into());
        }
        for upscaler in providers {
            display.upscaler = upscaler;
            let external = display.fidelityfx().preset().is_some();
            let own_scale =
                upscaler == Upscaler::Title && (display.render_scale.is_some() || !s.title.menu);
            if (upscaler == Upscaler::Off || own_scale)
                && setup.upscaler.is_none()
                && setup.quality.is_some()
            {
                continue;
            }
            let qualities = if upscaler == Upscaler::Off || own_scale {
                vec![setup.quality.unwrap_or(s.display.upscaler_quality)]
            } else {
                options(setup.quality, Fsr4Preset::available(upscaler))
            };
            for quality in qualities {
                if !own_scale && !Fsr4Preset::available(upscaler).contains(&quality) {
                    continue;
                }
                display.upscaler_quality = quality;
                for &generation in &generators {
                    if generation != FrameGeneration::Off && !external {
                        continue;
                    }
                    display.frame_generation = generation;
                    // AMD's unpaced 2× presenter can supply only displayed FPS.
                    // Keep a player's fixed choice, but never auto-select it for a rendered target.
                    if setup.generation.is_none()
                        && generation == FrameGeneration::Fsr
                        && !display
                            .fsr_presenter()
                            .paced(display.frame_generation_frames.get())
                    {
                        continue;
                    }
                    for &output in &outputs {
                        let size = machine.extent(s, output);
                        let render = display.scaling(s.title.menu).extent(size);
                        let base = Candidate {
                            original: false,
                            textures: Textures::new(0, 0),
                            output,
                            size,
                            render,
                            upscaler,
                            quality,
                            generation,
                            level: 0,
                            predicted: 0.,
                            detail: 0.,
                        };
                        // Only compare the current profile when all locks allow it.
                        // Auto may list an explicit size in place of Match monitor.
                        let saved = s.display.output.unwrap_or(Output::Monitor);
                        if upscaler == s.display.upscaler
                            && quality == s.display.upscaler_quality
                            && generation == s.display.frame_generation
                            && (!s.display.ray_regeneration || machine.regeneration)
                            && (output == saved
                                || setup.output.is_none() && size == machine.extent(s, saved))
                        {
                            original = Some(Candidate {
                                original: true,
                                output: saved,
                                ..base
                            });
                        }
                        let budget = base.texture_budget(machine, s.display.load_ray_tracing);
                        for level in 0..=10 {
                            if !s.display.load_ray_tracing && matches!(level, 4 | 6 | 9) {
                                continue;
                            }
                            let mut candidate = Candidate {
                                level,
                                textures: Textures::new(budget, level),
                                ..base
                            };
                            candidate.estimate(machine, s, goal);
                            candidates.push(candidate);
                        }
                    }
                }
            }
        }
        if candidates.is_empty() {
            return Err(
                en("Choose compatible upscaling and frame generation settings or set one to Auto.")
                    .into(),
            );
        }
        Ok(Self {
            goal,
            candidates,
            vram_mib: machine.gpu.local_vram_mib,
            original,
            results: Vec::new(),
        })
    }

    fn rank(&self, candidate: Candidate, fps: f64) -> (bool, f64) {
        let goal = self.goal;
        if let Some(target) = goal.fps
            && fps < target
        {
            return (false, fps);
        }
        // Diminishing returns above a comfortable frame rate. The end stops
        // sort purely by speed or image detail, with ties broken by the other.
        let speed = 100. * fps / (fps + 45.);
        let visual = candidate.detail;
        let score = match goal.priority {
            0 => fps + visual * 0.00001,
            1 => speed + visual * 0.13,
            2 => speed + visual * 0.33,
            3 => speed + visual * 0.79,
            _ => visual + fps * 0.00001,
        };
        (true, score)
    }

    fn choose(&self, entries: impl Iterator<Item = (Candidate, f64)>) -> Option<Candidate> {
        entries
            .max_by(|(a, af), (b, bf)| {
                let (met_a, score_a) = self.rank(*a, *af);
                let (met_b, score_b) = self.rank(*b, *bf);
                met_a.cmp(&met_b).then(score_a.total_cmp(&score_b))
            })
            .map(|(item, _)| item)
    }

    pub fn comparison(&self) -> Option<Reading> {
        self.results
            .iter()
            .find(|(c, _)| c.original)
            .map(|(_, r)| *r)
    }

    // The existing profile has no invented detail score. It wins by default
    // if every change stutters more or moves away from the requested target.
    pub(super) fn improves(&self, reading: Reading, current: Reading) -> bool {
        let Some(fps) = reading.metric(self.goal) else {
            return false;
        };
        let reference = current.metric(self.goal).unwrap_or_default();
        if reading.rougher_than(current) {
            return false;
        }
        if self.goal.priority == 0 || self.goal.fps.is_some_and(|target| fps < target) {
            return fps >= reference;
        }
        self.goal.priority >= 3 || fps >= reference * 0.95
    }

    pub fn best(&self) -> Option<Candidate> {
        let current = self.comparison();
        let eligible = self.results.iter().filter(|(candidate, reading)| {
            !candidate.original && current.is_none_or(|r| self.improves(*reading, r))
        });
        // Also compare the proposals to one another when there was no safe
        // current profile to test, or several alternatives beat it.
        let scores = |(c, r): &(Candidate, Reading)| Some((*c, r.metric(self.goal)?));
        let Some(top) = self.choose(eligible.clone().filter_map(scores)) else {
            return current.and(self.original);
        };
        let (_, reading) = self.results.iter().find(|(c, _)| *c == top)?;
        let fps = reading.metric(self.goal)?;
        let floor = self
            .goal
            .fps
            .filter(|&target| fps >= target)
            .unwrap_or(fps * 0.90);
        if let Some(smoother) = self.choose(eligible.clone().filter_map(|pair| {
            let (c, fps) = scores(pair)?;
            (fps >= floor && reading.rougher_than(pair.1)).then_some((c, fps))
        })) {
            return Some(smoother);
        }
        // On Balanced, don't give up fine detail for a near tie in a short
        // test. Both the average and slow frames must hold up, and the extra
        // detail must not introduce hitches or sacrifice a requested target.
        if self.goal.priority == 2 && self.goal.fps.is_none_or(|target| fps >= target) {
            return eligible
                .filter(|(candidate, other)| {
                    candidate.detail > top.detail
                        && other.hitches <= reading.hitches
                        && other.average >= reading.average * 0.97
                        && reading
                            .low
                            .is_none_or(|low| other.low.is_some_and(|v| v >= low * 0.97))
                        && !other.rougher_than(*reading)
                        && other.metric(self.goal).is_some_and(|v| v >= floor)
                })
                .max_by(|(a, _), (b, _)| a.detail.total_cmp(&b.detail))
                .map(|(c, _)| *c)
                .or(Some(top));
        }
        Some(top)
    }

    fn last_trial(&self) -> Option<(Candidate, Reading)> {
        self.results
            .iter()
            .rev()
            .find(|(c, _)| !c.original)
            .copied()
    }

    pub fn estimate(&self, candidate: Candidate) -> f64 {
        let scale = self
            .last_trial()
            .and_then(|(c, r)| Some(r.metric(self.goal)? / c.predicted))
            .unwrap_or(1.);
        candidate.predicted * scale
    }

    pub(super) fn lighter_trial(&self, c: Candidate, r: Reading) -> Option<Candidate> {
        // When the driver exposes only this process's memory, leave a
        // little extra room for the desktop and other applications.
        let tight = match r.card_peak_mib {
            Some(used) => used as f64 >= self.vram_mib as f64 * 0.90,
            None => r.peak_vram_mib? as f64 >= self.vram_mib as f64 * 0.85,
        };
        if c.original || !r.uneven() || r.shader_hitch || self.vram_mib == 0 || !tight {
            return None;
        }
        let lighter = Candidate {
            textures: c.textures.lighter(),
            detail: c.detail - 1.,
            ..c
        };
        (lighter.textures != c.textures && !self.results.iter().any(|(item, _)| *item == lighter))
            .then_some(lighter)
    }

    pub fn next(&self) -> Option<Candidate> {
        let last = self.last_trial();
        // A single shader hitch can disappear on a warm retest. Don't spend
        // the next slot lowering detail to compensate for that one frame.
        if last.is_some_and(|(_, r)| r.shader_hitch) {
            return None;
        }
        let best = self.best();
        let retreat = last.is_some_and(|(_, r)| r.uneven() || best.is_some_and(|c| c.original));
        if let Some((c, r)) = last
            && let Some(lighter) = self.lighter_trial(c, r)
        {
            return Some(lighter);
        }
        if !retreat && last.is_some_and(|(candidate, _)| best != Some(candidate)) {
            return None;
        }
        let preferred = self.choose(self.candidates.iter().map(|&c| (c, self.estimate(c))))?;
        if !retreat && !self.results.iter().any(|(item, _)| *item == preferred) {
            return Some(preferred);
        }
        let (last, reading) = last?;
        let fps = reading.metric(self.goal)?;
        if self.goal.priority == 0 && !retreat {
            return None;
        }
        // Probe one neighbouring tradeoff even if the first estimate was close.
        // Never repeat a setup in an automatic batch.
        let faster = retreat
            || self
                .goal
                .fps
                .map_or(self.goal.priority < 2, |target| fps < target);
        self.choose(
            self.candidates
                .iter()
                .filter(|c| {
                    let useful = if faster {
                        c.predicted > last.predicted * 1.02
                    } else {
                        c.detail > last.detail + 0.5
                            && self.estimate(**c) >= self.goal.fps.unwrap_or(fps * 0.90)
                    };
                    useful && !self.results.iter().any(|(item, _)| item == *c)
                })
                .map(|&c| (c, self.estimate(c))),
        )
    }
}

impl Candidate {
    // Reserve room for the surfaces and acceleration structures that compete
    // with streaming. Coarse allowances, not a byte count of the title's heaps.
    // A 16 GB card at 4K with upscaling and FG can keep nearby textures on
    // Ultra without requesting the same detail across the entire city.
    fn texture_budget(self, machine: &Machine, rt: bool) -> u64 {
        if machine.gpu.integrated {
            return 0;
        }
        let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
        let large_output = pixels(self.size) > 5_000_000;
        let large_render = pixels(self.render) > 5_000_000;
        let generated = self.generation != FrameGeneration::Off;
        let reserved = u64::from(large_output)
            + u64::from(large_render)
            + u64::from(generated && large_output)
            + u64::from(rt);
        machine.gpu.local_vram_mib.saturating_sub(reserved * 1024)
    }

    pub fn texture_label(self) -> &'static str {
        match self.textures.quality {
            Quality::Low => "Low",
            Quality::Medium => "Medium",
            Quality::High => "High",
            Quality::Ultra => "Ultra",
        }
    }

    fn estimate(&mut self, machine: &Machine, s: &Settings, goal: Goal) {
        let pixels = |(w, h): (u32, u32)| f64::from(w) * f64::from(h);
        let ratio = pixels(self.render) / (2256. * 1264.);
        let output = pixels(self.size) / (3840. * 2160.);
        let scale = (pixels(self.render) / pixels(self.size)).sqrt();
        let native = (pixels(self.size) / pixels(machine.monitor)).min(1.).sqrt();
        let level = self.level;
        let rt = s.display.load_ray_tracing;
        let (mut cost, mut detail) = (0., 0.);
        for (threshold, time, benefit) in upgrades(rt) {
            if level >= threshold {
                cost += time;
                detail += benefit;
            }
        }
        if rt && machine.regeneration && s.display.ray_regeneration && level >= 9 {
            // Same city route and settings at 4K FSR 4 Balanced, XeFG 3×:
            // 33.20 rendered FPS without regeneration and 31.12 with it.
            cost += 2.01;
            detail += 1.5;
        }
        let provider = match self.upscaler {
            Upscaler::Fsr4 | Upscaler::Dlss => (2.3, 5.),
            Upscaler::Xess => (2.1, 4.),
            Upscaler::Fsr3 => (1.3, 2.),
            Upscaler::Off => (0., 0.),
            Upscaler::Title => (0.6, 0.),
        };
        let generated = self.generation != FrameGeneration::Off;
        // Generated frames consume GPU time at output resolution. At 4K the
        // XeFG 3× runs averaged about 33 rendered FPS on the reference card.
        // This is an estimate of the added work, never an FPS multiplier.
        let extra = f64::from(frame_count(s, self.generation) - 1);
        let compose = match self.generation {
            FrameGeneration::Off => 0.,
            FrameGeneration::Xefg => 4.75 * extra,
            FrameGeneration::Lite => 1.6 * extra,
            FrameGeneration::Full => 2.5 * extra,
            _ => 2. * extra,
        };
        let gpu_ms = (5.5 + (8.0 + cost) * ratio.powf(0.78) + (provider.0 + compose) * output)
            / machine.capacity();
        let cpu_ms =
            (8.0 + 0.32 * f64::from(level)) * (12. / machine.threads.max(1) as f64).max(1.);
        let low_factor = if goal.lows { 0.75 } else { 1. };
        self.predicted = 1000. * low_factor / gpu_ms.max(cpu_ms);
        let rendered = self.predicted / low_factor;
        let smooth = if generated && (35.0..=85.0).contains(&rendered) {
            1.5
        } else {
            0.
        };
        self.detail = detail + 32. * native + 24. * scale + provider.1 * (1. - scale) * 2. + smooth;
    }

    pub fn edits(self, s: &Settings, machine: &Machine, current: &Current) -> Edits {
        if self.original {
            return Vec::new();
        }
        let mut edits = Vec::new();
        let mut set = |key, value: Value| edits.push((key, value));
        if self.output != s.display.output.unwrap_or(Output::Monitor) {
            set("display.output", self.output.to_string().into());
        }
        if self.upscaler != s.display.upscaler {
            set("display.upscaler", value(&self.upscaler));
        }
        if self.quality != s.display.upscaler_quality {
            set("display.upscaler_quality", value(&self.quality));
        }
        if self.generation != s.display.frame_generation {
            set("display.frame_generation", value(&self.generation));
        }
        let level = self.level;
        if s.display.load_ray_tracing {
            // Avoid the full-resolution raw reflection path. A 4K FSR 4
            // Balanced run with AMD Ray Regeneration lost the GPU device.
            if level < 9 || s.display.ray_regeneration {
                set("display.full_reflections", false.into());
            }
            if level < 9 || !machine.regeneration {
                set("display.ray_regeneration", false.into());
            }
            set("display.ray_tracing", "custom".into());
            set("display.ray_traced_reflections", (level >= 6).into());
            set("display.ray_traced_lighting", (level >= 4).into());
            set("display.ray_traced_shadows", (level >= 9).into());
            if level >= 4 {
                set(
                    "graphics.global_illumination_quality",
                    if level >= 8 { "high" } else { "medium" }.into(),
                );
                set(
                    "graphics.bvh_quality",
                    if level >= 6 { "high" } else { "low" }.into(),
                );
            }
            if level >= 9 {
                set("graphics.rt_local_shadows", "medium".into());
                set("graphics.rt_directional_shadows", "high".into());
            }
        }
        let budget = self.texture_budget(machine, s.display.load_ray_tracing);
        let Textures {
            quality: textures,
            streaming,
            upgrades,
        } = self.textures;
        // This separate cap drops the sharpest mip levels before the title
        // can use them, even if texture quality itself is set to Ultra.
        set(
            "display.texture_detail",
            if budget < 5_500 { "half" } else { "full" }.into(),
        );
        set("graphics.texture_quality", value(&textures));
        set("graphics.texture_streaming_quality", value(&streaming));
        set("graphics.max_tex_upgrades_per_frame", upgrades.into());
        set("graphics.vehicle_max_texture_quality", value(&textures));
        set(
            "graphics.hair_gpu_memory_budget",
            if budget >= 9000 { "high" } else { "low" }.into(),
        );
        let distance = |high, [near, medium, far]: [f64; 3]| {
            if level >= high {
                far
            } else if level >= 2 {
                medium
            } else {
                near
            }
        };
        let wide = level >= 9 && budget >= 9_000 && machine.threads >= 8;
        set(
            "display.small_objects",
            if level < 2 { "fewer" } else { "default" }.into(),
        );
        set("display.tree_lod_distance", if wide { 2 } else { 1 }.into());
        set(
            "graphics.lod_scale",
            distance(10, [0.75, 1.0, if wide { 1.25 } else { 1.0 }]).into(),
        );
        set("graphics.grass_lod", distance(7, [0.5, 0.8, 1.0]).into());
        set(
            "graphics.vehicle_hd_count",
            if level >= 2 && budget >= 6_500 && machine.threads >= 6 {
                2
            } else {
                0
            }
            .into(),
        );
        // Limit inherited costs too. Keep post-processing preferences, HDR,
        // sharpness and the player's frame cap untouched.
        set(
            "graphics.ssro_sample_count",
            if level >= 8 { 4 } else { 2 }.into(),
        );
        let water = if level >= 8 {
            1024
        } else if level >= 2 {
            512
        } else {
            256
        };
        set("graphics.water_reflection_res_x", water.into());
        set("graphics.water_reflection_res_y", (water / 2).into());
        set(
            "graphics.volumetrics_raymarch_resolution_unclamped",
            false.into(),
        );
        set(
            "graphics.volumetrics_lighting_quality",
            if level >= 5 { "medium" } else { "low" }.into(),
        );
        // First level at which each control moves to medium, then high.
        for (key, medium, high) in [
            ("graphics.sun_shadow_quality", 3, 7),
            ("graphics.local_shadow_quality", 3, 8),
            ("graphics.reflection_quality", 2, 6),
            ("graphics.mirror_quality", 0, 6),
            ("graphics.pom_quality", 0, 8),
            ("graphics.subsurface_scatter_quality", 0, 8),
            ("graphics.volumetrics_raymarch_quality", 5, 10),
            ("graphics.terrain_quality", 1, 8),
            ("graphics.tree_quality", 1, 8),
            ("graphics.imposter_quality", 1, 7),
            ("graphics.particle_quality", 1, 8),
            ("graphics.hair_quality", 1, 8),
            ("graphics.hair_simulation_quality", 2, 10),
            ("graphics.water_simulation_quality", 0, 5),
            ("graphics.water_surface_wave_sim_quality", 0, 5),
        ] {
            let quality = if level >= high {
                "high"
            } else if level >= medium {
                "medium"
            } else {
                "low"
            };
            set(key, quality.into());
        }
        // An inherited Ultra value can also be unsafe. Keep inactive controls
        // untouched unless a known crash combination needs to be removed.
        for (key, safe) in [
            ("graphics.rt_local_shadows", "medium"),
            ("graphics.global_illumination_quality", "high"),
        ] {
            if crate::graphics_ui::warning(key, current.get(key)).is_some()
                && !edits.iter().any(|(k, _)| *k == key)
            {
                edits.push((key, safe.into()));
            }
        }
        edits.retain(|(key, v)| {
            current
                .get(*key)
                .is_none_or(|before| !crate::graphics_ui::same(before, v))
        });
        edits
    }
}

fn value(choice: &impl serde::Serialize) -> Value {
    pengvin_core::config::shown(choice).expect("a graphics choice has a value")
}

// Observed deltas in mean frame time, each against the same 45.77 FPS city
// run on a 9070 XT at 3840 × 2160, FSR 4 Balanced (2256 × 1264), FG off.
// Single-run differences, especially below 0.5 ms, are approximate. Other
// timings and the distribution between medium and high are estimates.
const LIGHTING: f64 = 1.54;
const REFLECTIONS: f64 = 0.58;
const DISTANCE: f64 = 0.32;
const SUN: f64 = 0.64;
const FOG: f64 = 0.18;

// Each step adds detail to the preceding one. Visual weights are subjective:
// matched daylight and rainy views showed the largest differences in shaded
// storefronts and glass, much smaller differences in distant detail and fog.
// (First enabled level, extra milliseconds, relative visual benefit.)
fn upgrades(rt: bool) -> [(u8, f64, f64); 10] {
    let tracing = if rt { 1.0 } else { 0.0 };
    [
        (1, 0.35, 5.),                                     // Terrain, trees, particles and hair
        (2, DISTANCE + 0.28, 5.5),                         // Objects, grass and vehicles
        (3, SUN / 2. + 0.03, 3.),                          // Medium shadow maps
        (4, LIGHTING * tracing, 10. * tracing),            // Includes indirect lighting
        (5, FOG / 2. + 0.16, 2.),                          // Volumetric light and textures
        (6, (REFLECTIONS + 0.12) * tracing, 4. * tracing), // Includes scene detail
        (7, SUN / 2. + 0.15, 1.5),                         // Grass and high sun shadows
        (8, 0.86, 1.6),                                    // Fine detail
        (9, 0.95 * tracing, 1.4 * tracing),                // Ray-traced shadows
        (10, FOG / 2. + 0.88, 0.55),                       // Extended distance and high fog
    ]
}

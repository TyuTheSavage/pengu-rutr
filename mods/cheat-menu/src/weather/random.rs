//! An optional random schedule, underneath the title's scripted weather.
//!
//! Only the live schedule's call at +0x2370ff2 is hooked. Its caller has already
//! respected a frozen weather (+0xab461d0), a scripted blend (+0xab461e8/ec), and a
//! persistent weather (+0xab461cc). The original evaluator still runs, keeping the
//! season/day bookkeeping intact. Forecasts and the release's probes stay original.
//! We also leave its answer alone during a forced transition (+0xab461b0), a pending
//! release (+0xab461c6), or its hold (+0xab461c8). No script-owned state is written or
//! cleared. The final override at +0xab46418 still runs after this call.
//!
//! Each configurable world-clock interval has an independent, equally likely choice from the
//! available menu weathers, including storms. The first ten game minutes blend from
//! the previous choice. A session seed and the absolute interval determine both, so
//! frames, midnight, pauses, and clock jumps cannot reroll a transition halfway through.

use std::collections::hash_map::{DefaultHasher, RandomState};
use std::hash::{BuildHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use pengvin_mod::hooks::Regs;
use pengvin_mod::{Host, LogLevel};

use crate::natives::joaat;
use crate::state::{self, WEATHERS, WeatherMode, WeatherSettings};

/// The world clock, a date-time of 32 bytes (see the host's weather fixes).
const CLOCK: usize = 0xab5_cdc0;
/// Evaluates the schedule `hours` from the clock: (xmm0 hours, rdx scratch, r8 out).
const EVAL_AT_HOURS: usize = 0x158_1280;
const LIVE_CALL: usize = 0x237_0ff2;
const LOOKUP: usize = 0x1cd_5210;
const EPOCH_SECONDS: usize = 0x535_1dc0;
const WEATHER_COUNT: usize = 0xab4_5e80;
const OVERRIDES: usize = 0xab4_61b0;
const DEFAULT_INTERVAL_HOURS: u32 = state::DEFAULT_WEATHER_INTERVAL_HOURS;
const MAX_INTERVAL_HOURS: u32 = state::MAX_WEATHER_INTERVAL_HOURS;
const TRANSITION: i64 = 10 * 60;

type Evaluate = unsafe extern "win64" fn(f32, *mut [u32; 3], *mut Blend);
type Lookup = unsafe extern "win64" fn(u32) -> u32;
type Seconds = unsafe extern "win64" fn(*const [u32; 8], u32) -> u32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    previous: u32,
    next: u32,
    weight: f32,
}

struct Runtime {
    host: Host,
    base: usize,
    schedule: Schedule,
    catalogue: OnceLock<Catalogue>,
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
static INSTALLED: AtomicBool = AtomicBool::new(false);
static HAIL_STRENGTH: AtomicU32 = AtomicU32::new(0);
static CONTROL: Mutex<Control> = Mutex::new(Control::new());

struct Catalogue {
    random: Vec<u32>,
    manual: [Option<u32>; WEATHERS.len()],
}

struct Control {
    mode: WeatherMode,
    interval_hours: u32,
}

impl Control {
    const fn new() -> Self {
        Self {
            mode: WeatherMode::Default,
            interval_hours: DEFAULT_INTERVAL_HOURS,
        }
    }

    fn set_interval(&mut self, hours: u32) {
        self.interval_hours = hours.clamp(1, MAX_INTERVAL_HOURS);
    }

    fn set_mode(&mut self, mode: WeatherMode) {
        self.mode = match mode {
            WeatherMode::Fixed(index) if index >= WEATHERS.len() => WeatherMode::Default,
            mode => mode,
        };
    }

    fn replace(
        &mut self,
        schedule: &Schedule,
        overrides: Overrides,
        seconds: i64,
        catalogue: &Catalogue,
        out: &mut Blend,
    ) -> f32 {
        if overrides.active() {
            return 0.0;
        }
        let selection = match self.mode {
            WeatherMode::Default => return 0.0,
            WeatherMode::Fixed(index) => Blend {
                previous: index as u32,
                next: index as u32,
                weight: 1.0,
            },
            WeatherMode::Random => {
                let Some(blend) = schedule.blend(seconds, self.interval_hours, &catalogue.random)
                else {
                    return 0.0;
                };
                blend
            }
        };
        let Some((blend, hail)) = catalogue.resolve(selection) else {
            return 0.0;
        };
        *out = blend;
        hail
    }
}

pub(crate) fn settings() -> WeatherSettings {
    let control = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    WeatherSettings {
        available: INSTALLED.load(Ordering::Acquire),
        mode: control.mode,
        interval_hours: control.interval_hours,
    }
}

/// Publish mode and selection together; title calls stay on the weather update thread.
pub(crate) fn step_mode(delta: i32) -> Option<WeatherMode> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    let mut control = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    let mode = control.mode.step(delta);
    control.set_mode(mode);
    HAIL_STRENGTH.store(0, Ordering::Release);
    Some(mode)
}

pub(crate) fn step_interval(delta: i32) -> Option<u32> {
    if !INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    let mut control = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if control.mode != WeatherMode::Random {
        return None;
    }
    let hours = state::cycle(
        control.interval_hours as usize - 1,
        delta,
        MAX_INTERVAL_HOURS as usize,
    ) as u32
        + 1;
    control.set_interval(hours);
    Some(hours)
}

fn hail(index: usize) -> bool {
    WEATHERS.get(index).is_some_and(|&(_, name)| name == "hail")
}

/// Catalogue selections are menu indices, so Hail and Heavy rain remain distinct
/// random choices even though both use the same rainy sky.
impl Catalogue {
    fn resolve(&self, selection: Blend) -> Option<(Blend, f32)> {
        let previous = selection.previous as usize;
        let next = selection.next as usize;
        let strength = if hail(previous) { 1.0 - selection.weight } else { 0.0 }
            + if hail(next) { selection.weight } else { 0.0 };
        Some((
            Blend {
                previous: self.manual.get(previous).copied().flatten()?,
                next: self.manual.get(next).copied().flatten()?,
                weight: selection.weight,
            },
            strength,
        ))
    }
}

/// The host the schedule was installed through, once it is installed.
pub(super) fn host() -> Option<Host> {
    INSTALLED
        .load(Ordering::Acquire)
        .then(|| RUNTIME.get().map(|runtime| runtime.host))
        .flatten()
}

/// A weather script can skip our evaluator entirely, so recheck its gates on
/// the script thread before applying a precipitation modifier.
pub(crate) fn hail_strength(base: usize) -> f32 {
    let strength = f32::from_bits(HAIL_STRENGTH.load(Ordering::Acquire));
    if strength <= 0.0 {
        return 0.0;
    }
    let Some(host) = host() else { return 0.0 };
    let mut state = [0; 33];
    if !host.memory().read(base + OVERRIDES, &mut state) || Overrides::decode(state).active() {
        return 0.0;
    }
    strength
}

pub(crate) fn select_hail() -> bool {
    if !INSTALLED.load(Ordering::Acquire) {
        return false;
    }
    let Some(index) = WEATHERS.iter().position(|&(_, name)| name == "hail") else {
        return false;
    };
    CONTROL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_mode(WeatherMode::Fixed(index));
    true
}

impl Runtime {
    /// Called after the live schedule has run, with the catalogue loaded and on
    /// the title's weather thread. A settings callback never invokes title code.
    unsafe fn catalogue(&self) -> Option<&Catalogue> {
        if let Some(ids) = self.catalogue.get() {
            return Some(ids);
        }
        // SAFETY: install verified these addresses in the lifetime-mapped title;
        // the caller has just evaluated the title's live weather schedule.
        let ids = unsafe {
            let lookup: Lookup = std::mem::transmute(self.base + LOOKUP);
            let count = ((self.base + WEATHER_COUNT) as *const u32).read();
            let mut ids = Catalogue {
                random: Vec::new(),
                manual: [None; WEATHERS.len()],
            };
            for (index, (_, name)) in WEATHERS.iter().enumerate() {
                // Kerosene uses this precipitation module over rainy weather; the
                // title remaps the legacy HAIL name to an absent AM_HAIL definition.
                let sky = if hail(index) { "am_heavyrain" } else { name };
                let id = lookup(joaat(sky.as_bytes()));
                if id < count {
                    ids.manual[index] = Some(id);
                    ids.random.push(index as u32);
                }
            }
            ids
        };
        if ids.random.is_empty() {
            return None;
        }
        let _ = self.catalogue.set(ids);
        self.catalogue.get()
    }
}

#[derive(Default)]
struct Overrides {
    forced: bool,
    persistent: bool,
    frozen: bool,
    releasing: bool,
    held: bool,
}

impl Overrides {
    fn active(&self) -> bool {
        self.forced || self.persistent || self.frozen || self.releasing || self.held
    }

    /// The block from +0xab461b0 through the frozen byte at +0xab461d0.
    fn decode(bytes: [u8; 33]) -> Self {
        let int = |at| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        Self {
            forced: int(0) != -1,
            persistent: int(28) >= 0,
            frozen: bytes[32] != 0,
            releasing: bytes[22] != 0,
            held: int(24) > 0,
        }
    }
}

struct Schedule {
    seed: u64,
}

impl Schedule {
    fn pick(&self, interval: i64, count: usize) -> usize {
        // Rejection sampling avoids modulo bias. Hashing a keyed time interval is
        // stateless: the preceding target remains the next interval's source.
        let count = count as u64;
        let threshold = count.wrapping_neg() % count;
        for attempt in 0u64.. {
            let mut hasher = DefaultHasher::new();
            (self.seed, interval, attempt).hash(&mut hasher);
            let value = hasher.finish();
            if value >= threshold {
                return (value % count) as usize;
            }
        }
        unreachable!()
    }

    fn blend(&self, seconds: i64, interval_hours: u32, catalogue: &[u32]) -> Option<Blend> {
        if catalogue.is_empty() {
            return None;
        }
        let duration = i64::from(interval_hours.clamp(1, MAX_INTERVAL_HOURS)) * 3600;
        let interval = seconds.div_euclid(duration);
        Some(Blend {
            previous: catalogue[self.pick(interval - 1, catalogue.len())],
            next: catalogue[self.pick(interval, catalogue.len())],
            weight: (seconds.rem_euclid(duration) as f32 / TRANSITION as f32).min(1.0),
        })
    }
}

/// Stands in for the live schedule's call: runs the original evaluator with the call's
/// arguments, then replaces its answer, and skips the call itself.
unsafe extern "C" fn evaluate(_user: usize, regs: *mut Regs) {
    // SAFETY: the host passes this thread's saved register frame of the hooked call.
    let regs = unsafe { &mut *regs };
    // Skip the call in every case below: the original evaluator runs here.
    regs.rax = 1;
    let Some(runtime) = RUNTIME.get() else {
        // Unreachable: the hook is staged only after RUNTIME is set.
        regs.rax = 0;
        return;
    };
    let hours = regs.xmm_f32(0);
    let scratch = regs.rdx as *mut [u32; 3];
    let out = regs.r8 as *mut Blend;
    // SAFETY: the hooked call has this signature; the caller owns both output buffers and
    // the original evaluator initializes them.
    unsafe {
        let original: Evaluate = std::mem::transmute(runtime.base + EVAL_AT_HOURS);
        original(hours, scratch, out);
    }
    // A panic must not unwind into the title; the original answer then stands.
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: install verified these addresses in the lifetime-mapped title, and `out`
        // is the evaluator's output buffer, just written.
        unsafe {
            let overrides =
                Overrides::decode(((runtime.base + OVERRIDES) as *const [u8; 33]).read());
            if overrides.active() {
                HAIL_STRENGTH.store(0, Ordering::Release);
                return;
            }
            let Some(catalogue) = runtime.catalogue() else {
                return;
            };
            let clock = ((runtime.base + CLOCK) as *const [u32; 8]).read();
            let seconds: Seconds = std::mem::transmute(runtime.base + EPOCH_SECONDS);
            let hail = CONTROL.lock().unwrap_or_else(|e| e.into_inner()).replace(
                &runtime.schedule,
                overrides,
                i64::from(seconds(&clock, 1970)),
                catalogue,
                &mut *out,
            );
            HAIL_STRENGTH.store(hail.to_bits(), Ordering::Release);
        }
    }));
}

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// Checked in addition to the host's weather fixes and the hooked call.
const SITES: &[Site] = &[
    Site {
        at: 0x237_0f55,
        what: "the live weather's freeze gates",
        bytes: &[
            0x83, 0x3d, 0xb4, 0xa1, 0x1a, 0x05, 0x00, 0x0f, 0x85, 0x2d, 0x01, 0x00, 0x00, 0x80,
            0x3d, 0x67, 0x52, 0x7d, 0x08, 0x00, 0x0f, 0x85, 0x20, 0x01, 0x00, 0x00,
        ],
    },
    Site {
        at: 0x237_0f8e,
        what: "the live weather's script gates",
        bytes: &[
            0xe8, 0xdd, 0xf9, 0xff, 0xff, 0x84, 0xc0, 0x0f, 0x85, 0xde, 0x00, 0x00, 0x00, 0x83,
            0x3d, 0x2a, 0x52, 0x7d, 0x08, 0x00, 0x0f, 0x89, 0xd1, 0x00, 0x00, 0x00,
        ],
    },
    Site {
        at: LOOKUP,
        what: "weather name lookup",
        bytes: &[0x8b, 0x05, 0xbe, 0x0c, 0xe7, 0x08, 0x48, 0x85, 0xc0, 0x74, 0x1d],
    },
    Site {
        at: EPOCH_SECONDS,
        what: "weather clock seconds",
        bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xe8, 0x22, 0, 0, 0],
    },
];

/// The first site whose bytes are not the expected ones, if any.
fn differs(host: Host) -> Option<&'static Site> {
    let (base, size) = (host.title_base(), host.title_image_size() as usize);
    SITES.iter().find(|site| {
        let mut there = vec![0; site.bytes.len()];
        site.at + site.bytes.len() > size
            || !host.memory().read(base + site.at, &mut there)
            || there != site.bytes
    })
}

/// Stages the live schedule's hook. Must run during the mod's entry, while the title is idle:
/// staged hooks are written before the title's first instruction runs.
pub(super) fn install(host: Host) {
    let (base, size) = (host.title_base(), host.title_image_size() as usize);
    if CLOCK + 32 > size || OVERRIDES + 33 > size || WEATHER_COUNT + 4 > size {
        host.log(LogLevel::Warn, "random weather: unsupported title image");
        return;
    }
    if let Some(site) = differs(host) {
        host.log(
            LogLevel::Warn,
            &format!(
                "random weather: unsupported title image ({} at +{:#x})",
                site.what, site.at
            ),
        );
        return;
    }
    if RUNTIME
        .set(Runtime {
            host,
            base,
            schedule: Schedule {
                seed: RandomState::new().hash_one(0u8),
            },
            catalogue: OnceLock::new(),
        })
        .is_err()
    {
        return;
    }
    // SAFETY: the site is a direct Win64 call to the evaluator (the host checks its bytes),
    // and `evaluate` runs the original with the call's own arguments before skipping it.
    let staged = unsafe {
        host.hooks().stage_call(
            base + LIVE_CALL,
            base + EVAL_AT_HOURS,
            Some(evaluate),
            None,
            0,
            None,
            true,
        )
    };
    if staged {
        INSTALLED.store(true, Ordering::Release);
    } else {
        host.log(LogLevel::Warn, "random weather: hook unavailable");
    }
}

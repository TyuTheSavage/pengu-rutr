use super::{constants, dlss::guides, every::Step, raw::{self, Layer, SURFACE}, words};
use crate::d3d12x::{backend, release_slots, sync, textures};
use crate::host_rt::{
    self,
    parts::{self, Part},
};
use crate::vk::{NativeImage, dlssg, ffi::*};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Light {
    radiance: u64,
    view: u64,
    checkerboard: bool,
    thin: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Rays(Part),
    Reflections,
    /// What the title does to half size reflections at full size: its resolve, which the filter stands in for, and its
    /// own filters after it.
    Resolving,
    Settling,
    Raw(Layer),
    /// Half size reflections of glass.
    Panes,
    /// Those of water.
    Waves,
    /// Fog and smoke, after the title's own pass, and how many places further that one has its images.
    Fog(u8),
    /// A pass that leads up to those.
    FogRays(Step),
    /// The pass that lays them over the picture.
    FogOver,
    Light(Light),
    Shadows,
}

impl Role {
    pub(crate) fn of(program: u32) -> Option<Self> {
        let light = |radiance, view, checkerboard| Self::Light(Light { radiance, view, checkerboard, thin: (radiance == 15).then_some(3) });
        Some(match program {
            0xf5ac_780e | 0x7530_5ff8 | 0x7aeb_02d1 | 0x8654_95e4 | 0xa550_0c72 | 0xc1c1_0d9b => Self::Rays(Part::Reflections),
            0xffe0_c0cb => Self::Reflections,
            0x47d5_ac13 => Self::Resolving,
            0xb4ff_554d | 0x1c6b_5e12 => Self::Settling,
            0xcf9a_cf21 => Self::Panes,
            0x1aa8_68fc => Self::Waves,
            0xe2c9_b517 | 0x192e_ea33 => Self::Fog(0),
            0x5633_f1ab => Self::Fog(1),
            0x6b90_7872 | 0x8dec_20b3 => Self::FogOver,
            0x0fd6_e973 | 0xebd6_852d | 0xec00_f895 | 0x106b_e9ce | 0x49fe_ac3c | 0x7092_fb0d | 0x6214_2fc4
            | 0x07a7_2baf => Self::Rays(Part::Lighting),
            0x845c_3237 | 0x20bf_e5a6 => light(15, 27, false),
            0xbae8_096a | 0x33f4_6662 => light(15, 27, true),
            0xde16_4000 | 0x052d_394a => light(16, 28, true),
            // Keep the title's own distant shadow filter (avoids swaying-foliage boiling with AMD's AO denoiser).
            _ => return Step::of(program).map(Self::FogRays),
        })
    }

    fn part(self) -> Part {
        match self {
            Self::Rays(part) => part,
            Self::Reflections | Self::Resolving | Self::Settling | Self::Raw(_) | Self::Panes | Self::Waves => Part::Reflections,
            Self::Light(_) | Self::Fog(_) | Self::FogRays(_) | Self::FogOver => Part::Lighting,
            Self::Shadows => Part::Shadows,
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::Raw(Layer::Water) => 3,
            Self::Raw(Layer::Glass) | Self::Panes => 4,
            role => role.part() as usize,
        }
    }
}

const SIGNALS: [(Part, &str); 5] = [
    (Part::Reflections, "reflections"),
    (Part::Lighting, "indirect light"),
    (Part::Shadows, "distant shadows"),
    (Part::Reflections, "water reflections"),
    (Part::Reflections, "glass reflections"),
];

pub(super) struct Traced {
    pub light: Arc<NativeImage>,
    pub rays: Arc<NativeImage>,
    pub distance: Arc<NativeImage>,
    pub surface: Arc<NativeImage>,
    pub depth: Arc<NativeImage>,
    pub scene: Option<[Arc<NativeImage>; 2]>,
    pub output: Arc<NativeImage>,
    pub exposure: u64,
    /// The exposure and the address of the weight by which the title holds bright rays down.
    pub glare: Option<(Arc<NativeImage>, u64)>,
}

struct Trace {
    bytes: usize,
    digest: [u8; 32],
    history: &'static [usize],
}

const TRACES: [Trace; 4] = [
    Trace {
        bytes: 23528,
        digest: [
            0xbb, 0xdc, 0x07, 0x3f, 0xc8, 0xe1, 0xa6, 0x2b, 0xd3, 0x15, 0xa4, 0xff, 0x4a, 0xac, 0xa3, 0x9d,
            0x41, 0xa4, 0xf9, 0xf8, 0x79, 0x81, 0x2d, 0x6c, 0x4a, 0xcc, 0xf5, 0xae, 0xaf, 0x7f, 0xfa, 0x86,
        ],
        history: &[0x3bf8, 0x4490, 0x4d04, 0x5550],
    },
    Trace {
        bytes: 19880,
        digest: [
            0x23, 0x17, 0xa7, 0x1c, 0x7f, 0x34, 0xc2, 0xd6, 0x25, 0x26, 0xbd, 0x6b, 0xf2, 0x0c, 0x04, 0x53,
            0x61, 0x37, 0xb3, 0x9a, 0x7d, 0xa0, 0xd7, 0x9a, 0x66, 0xbc, 0x43, 0xc3, 0xf0, 0x74, 0x50, 0x7b,
        ],
        history: &[0x2dec, 0x3670, 0x3ee4, 0x4728],
    },
    Trace {
        bytes: 25448,
        digest: [
            0x8d, 0x51, 0xe4, 0xde, 0xaa, 0xe1, 0xcd, 0xbd, 0x7c, 0x15, 0xf9, 0xc8, 0x31, 0xe6, 0xb8, 0x52,
            0x4c, 0x90, 0xbc, 0xd9, 0x9b, 0x8b, 0xd9, 0x54, 0xb9, 0xea, 0x4a, 0xc7, 0x89, 0xd1, 0xfe, 0xe9,
        ],
        history: &[0x5d8c],
    },
    Trace {
        bytes: 21992,
        digest: [
            0x96, 0x71, 0xdb, 0x26, 0xca, 0xac, 0xa8, 0xb3, 0x83, 0x8e, 0x24, 0xc0, 0x87, 0xd3, 0x78, 0x81,
            0xdb, 0x6d, 0x0a, 0x21, 0xc9, 0x2e, 0xbb, 0x99, 0xd2, 0x11, 0x93, 0x11, 0xfe, 0xea, 0xc0, 0x69,
        ],
        history: &[0x4ff4],
    },
];

pub(crate) fn trace_only(code: &mut [u8]) -> Option<()> {
    let digest = Sha256::digest(&*code);
    let trace = TRACES.iter().find(|trace| trace.bytes == code.len() && trace.digest == digest[..])?;
    for at in trace.history {
        code[at + 2..at + 4].copy_from_slice(&0xbf82u16.to_le_bytes());
    }
    Some(())
}

pub(crate) fn wants(role: Role) -> bool {
    match role {
        Role::Waves => return super::water::enabled(),
        Role::Fog(_) => return super::fog::enabled(),
        Role::FogOver => return super::fog::enabled() && super::every::takes_tables(),
        Role::FogRays(step) => return step == Step::LastLamps && super::every::runs(),
        _ => {}
    }
    active(role.part()) && (attached() && on() || role == Role::Reflections && guides::native_enabled())
}

pub(super) fn active(part: Part) -> bool {
    host_rt::ray_tracing() && parts::parts_off() & part.bit() == 0
}

const RAYS: u32 = 3;
const PANES: u32 = 6;
/// Full size rays filtered at less than full size.
const PICKED: u32 = 7;

/// In hundredths.
static SCALE: AtomicU32 = AtomicU32::new(50);

/// The share of each side of the picture that full size rays are filtered at.
pub fn filter_scale(scale: f32) {
    SCALE.store(hundredths(scale), Ordering::Relaxed);
}

pub fn filters_at(scale: f32) -> bool {
    SCALE.load(Ordering::Relaxed) == hundredths(scale)
}

fn hundredths(scale: f32) -> u32 {
    (scale * 100.0).round() as u32
}

/// Whether the filter runs. The title's own do while it is off.
static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn switch(on: bool) {
    if ON.swap(on, Ordering::Relaxed) == on {
        return;
    }
    crate::d3d12x::discard_zero::regenerated(on);
    // What it keeps of the picture is out of date by the time it runs again, and takes much of the card's memory.
    let released = provider().map(|mut state| state.effects.each_mut().map(Effect::release));
    drop(released);
    *halved() = None;
    *enlarged() = None;
    tracing::info!(on, "AMD Ray Regeneration switched");
}

/// Whether the filter is there to run.
pub fn attached() -> bool {
    PROVIDER.get().is_some()
}

/// How much windows look like real glass.
#[derive(Clone, Copy, Debug)]
pub struct Glass {
    pub on: bool,
    pub strength: f32,
    /// From how many meters on what they show gets all of it.
    pub meters: f32,
}

static GLASS: Mutex<Glass> = Mutex::new(Glass { on: false, strength: 0.0, meters: 0.0 });

pub fn glass() -> Glass {
    *GLASS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn edit_glass(change: impl FnOnce(&mut Glass)) {
    change(&mut GLASS.lock().unwrap_or_else(|e| e.into_inner()));
}

/// How much car paint looks like real clear coat.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub on: bool,
    pub strength: f32,
}

static PAINT: Mutex<Paint> = Mutex::new(Paint { on: false, strength: 0.0 });

pub fn paint() -> Paint {
    *PAINT.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn edit_paint(change: impl FnOnce(&mut Paint)) {
    change(&mut PAINT.lock().unwrap_or_else(|e| e.into_inner()));
}

pub(super) type Refusal = Cow<'static, str>;

pub const DLL: &str = "amd_fidelityfx_denoiser_dx12.dll";
pub const LIB: &str = "libpengvin_rr.so";
pub const SHA: &str = "4ca5182d5c8a855441e0c82673716e4776f9afcfadfdb4225d2fc6113b0f853c";

pub fn verify(image: &[u8]) -> bool {
    format!("{:x}", Sha256::digest(image)) == SHA
}

pub type Api = [usize; 4];

type Create = unsafe extern "C" fn(
    VkPhysicalDevice,
    VkDevice,
    &Api,
    u32,
    u32,
    u32,
    f32,
    u32,
    usize,
    &mut usize,
) -> *const c_char;
type Plan = unsafe extern "C" fn(usize, &Frame, &mut u32) -> *const c_char;
type Record = unsafe extern "C" fn(usize, VkCommandBuffer, &Frame);
type Destroy = unsafe extern "C" fn(usize);
type Import = unsafe extern "C" fn(u32) -> usize;

pub struct Bridge {
    create: Create,
    plan: Plan,
    record: Record,
    destroy: Destroy,
    import: Import,
}

impl Bridge {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join(LIB);
        let symbol = super::dlss::symbols(&path)?;
        unsafe {
            Ok(Self {
                create: std::mem::transmute::<*mut c_void, Create>(symbol(c"rr_create")?),
                plan: std::mem::transmute::<*mut c_void, Plan>(symbol(c"rr_plan")?),
                record: std::mem::transmute::<*mut c_void, Record>(symbol(c"rr_record")?),
                destroy: std::mem::transmute::<*mut c_void, Destroy>(symbol(c"rr_destroy")?),
                import: std::mem::transmute::<*mut c_void, Import>(symbol(c"rr_import")?),
            })
        }
    }

    pub fn imports(&self) -> Result<[usize; 3], String> {
        let imports = std::array::from_fn(|i| unsafe { (self.import)(i as u32) });
        if imports.contains(&0) {
            return Err("Incomplete denoiser interface".into());
        }
        Ok(imports)
    }

    pub fn install(self, api: Api) -> Result<(), String> {
        let _ = crate::hud::RAY_REGENERATION.set(shown);
        PROVIDER
            .set(Mutex::new(Provider {
                bridge: self,
                effects: std::array::from_fn(|slot| Effect::new(slot, api)),
                measured: None,
                _tracking: guides::track(),
            }))
            .map_err(|_| "Denoiser already installed".into())
    }
}

struct Context {
    handle: usize,
    destroy: Destroy,
    signal: u32,
    size: [u32; 2],
    /// Of the filter's picture, in hundredths. Only `PICKED` has one of its own.
    scale: u32,
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}

struct Provider {
    bridge: Bridge,
    effects: [Effect; SIGNALS.len()],
    measured: Option<[Tally; SIGNALS.len()]>,
    _tracking: guides::Tracking,
}

static PROVIDER: OnceLock<Mutex<Provider>> = OnceLock::new();

fn provider() -> Option<MutexGuard<'static, Provider>> {
    PROVIDER.get().map(|provider| provider.lock().unwrap_or_else(|e| e.into_inner()))
}

const PATIENCE: u64 = 60;

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    traced: u64,
    seen: u64,
    filtered: u64,
    restarted: u64,
}

impl Tally {
    fn since(self, start: Self) -> Self {
        Self {
            traced: self.traced - start.traced,
            seen: self.seen - start.seen,
            filtered: self.filtered - start.filtered,
            restarted: self.restarted - start.restarted,
        }
    }

    fn missed(self) -> bool {
        if self.seen == 0 {
            return self.traced > PATIENCE;
        }
        self.filtered + 2 < self.seen && self.filtered * 100 < self.seen * 99
    }
}

fn stamp(last: &AtomicU64) -> bool {
    let now = crate::frame::current() + 1;
    last.swap(now, Ordering::Relaxed) != now
}

fn recent(last: &AtomicU64) -> bool {
    let last = last.load(Ordering::Relaxed);
    last != 0 && (crate::frame::current() + 1).saturating_sub(last) <= PATIENCE
}

static TRACED: [AtomicU64; SIGNALS.len()] = [const { AtomicU64::new(0) }; SIGNALS.len()];
static FILTERED: [AtomicU64; SIGNALS.len()] = [const { AtomicU64::new(0) }; SIGNALS.len()];
static UNAVAILABLE: AtomicBool = AtomicBool::new(false);
static SHORTFALL: Mutex<Option<String>> = Mutex::new(None);

struct Effect {
    api: Result<Api, Refusal>,
    part: Part,
    name: &'static str,
    slot: usize,
    current: Option<Arc<Context>>,
    previous: Option<Camera>,
    tally: Tally,
    unresolved: u64,
    refused: u64,
    why: Option<Refusal>,
    reported: Option<Refusal>,
    restarts: Restarts,
    batches: Batches,
    /// What the last dispatch of an unfinished frame was given.
    unfinished: Option<Inputs>,
}

/// The title traces its distant shadows in several dispatches a frame, each for some of the tiles, and only the
/// last leaves a whole picture to filter.
#[derive(Default)]
struct Batches {
    frame: Option<([f32; 11], u32)>,
    seen: u32,
    /// How many the frame before had.
    expected: Option<u32>,
}

impl Batches {
    /// Counts a dispatch of `frame`, told by its view and its parity, and whether it is the last of it. A title at
    /// rest may repeat the view.
    fn last(&mut self, frame: ([f32; 11], u32)) -> bool {
        if self.frame != Some(frame) {
            self.expected = self.frame.replace(frame).map(|_| self.seen);
            self.seen = 0;
        }
        self.seen += 1;
        self.expected.is_none_or(|expected| self.seen >= expected)
    }
}

#[derive(Default)]
struct Restarts {
    unreported: u64,
    quiet_until: u64,
}

pub fn unavailable() {
    UNAVAILABLE.store(true, Ordering::Relaxed);
    let _ = crate::hud::RAY_REGENERATION.set(shown);
}

fn shown() -> Option<(&'static str, &'static str)> {
    if PROVIDER.get().is_some() && !on() {
        return None;
    }
    if PROVIDER.get().is_none() {
        return UNAVAILABLE.load(Ordering::Relaxed).then_some(("Unavailable", ""));
    }
    let live = |part: Part| (0..SIGNALS.len()).filter(move |&slot| SIGNALS[slot].0 == part && recent(&TRACED[slot]));
    let traced = Part::ALL.map(|part| active(part) && live(part).next().is_some());
    let filtered = Part::ALL.map(|part| traced[part as usize] && live(part).all(|slot| recent(&FILTERED[slot])));
    let state = match (traced, filtered) {
        ([false, false, false], _) => "Idle",
        (_, [false, false, false]) => "Unavailable",
        _ if traced == filtered => "On",
        _ => "Partial",
    };
    let parts = match filtered {
        [true, true, true] => "Refl \u{b7} Light \u{b7} Shadow",
        [true, true, false] => "Refl \u{b7} Light",
        [true, false, true] => "Refl \u{b7} Shadow",
        [false, true, true] => "Light \u{b7} Shadow",
        [true, false, false] => "Refl",
        [false, true, false] => "Light",
        [false, false, true] => "Shadow",
        [false, false, false] => "",
    };
    Some((state, parts))
}

pub fn begin_measurement() {
    *SHORTFALL.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if let Some(mut state) = provider() {
        state.measured = Some(state.effects.each_ref().map(|effect| effect.tally));
    }
}

pub fn end_measurement() -> Option<String> {
    let missed = match provider() {
        Some(mut state) => {
            let started = state.measured.take()?;
            let tallies: [_; SIGNALS.len()] = std::array::from_fn(|i| state.effects[i].tally.since(started[i]));
            tracing::info!(reflections = ?tallies[0], lighting = ?tallies[1], shadows = ?tallies[2], water = ?tallies[3], glass = ?tallies[4], "AMD Ray Regeneration: measured coverage");
            let missed: Vec<_> = state.effects.iter().zip(tallies)
                .filter(|(effect, tally)| active(effect.part) && tally.missed())
                .map(|(effect, tally)| {
                    let why = effect.why.as_deref().unwrap_or("no reason recorded");
                    format!("{} in {} of {} passes ({why})", effect.name, tally.filtered, tally.seen)
                })
                .collect();
            (!missed.is_empty()).then(|| format!("AMD Ray Regeneration filtered {}", missed.join(", ")))
        }
        None => UNAVAILABLE.load(Ordering::Relaxed).then(|| "AMD Ray Regeneration is unavailable".to_owned()),
    };
    (*SHORTFALL.lock().unwrap_or_else(|e| e.into_inner())).clone_from(&missed);
    missed
}

pub fn shortfall() -> Option<String> {
    SHORTFALL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

type Matrix = [[f32; 4]; 4];
#[repr(C)]
pub(super) struct Frame {
    inputs: [VkImageView; 8],
    output: VkImageView,
    view: Matrix,
    projection: Matrix,
    camera_delta: [f32; 3],
    jitter: [f32; 2],
    previous: [[f32; 4]; 3],
    reset: u32,
    pattern: u32,
    exposure: u64,
    glare: VkImageView,
    weight: u64,
    enlarged: [VkImageView; 2],
    /// The strength of the look of real glass, 0 for none, and its distance in meters.
    glass: [f32; 2],
    /// Where the camera is, or NaN.
    place: [f32; 3],
    /// How strong the look of real clear coat is, 0 for none.
    painted: f32,
}

impl Frame {
    /// What a shader places the pixels of this frame and of the last by.
    pub(super) fn geometry(&self) -> [f32; 28] {
        let (view, clip) = (&self.view, &self.projection);
        let scale = [1.0 / clip[0][0], 1.0 / clip[1][1]];
        let axis = |at: usize, scale: f32| [view[0][at] * scale, view[1][at] * scale, view[2][at] * scale, 0.0];
        let rows = [
            [scale[0], scale[1], clip[2][2], clip[3][2]],
            self.previous[0],
            self.previous[1],
            self.previous[2],
            axis(0, scale[0]),
            axis(1, scale[1]),
            axis(2, 1.0),
        ];
        std::array::from_fn(|i| rows[i / 4][i % 4])
    }
}

const _: () = {
    assert!(size_of::<Frame>() == 344);
    assert!(std::mem::offset_of!(Frame, output) == 64);
    assert!(std::mem::offset_of!(Frame, view) == 72);
    assert!(std::mem::offset_of!(Frame, projection) == 136);
    assert!(std::mem::offset_of!(Frame, camera_delta) == 200);
    assert!(std::mem::offset_of!(Frame, jitter) == 212);
    assert!(std::mem::offset_of!(Frame, previous) == 220);
    assert!(std::mem::offset_of!(Frame, reset) == 268);
    assert!(std::mem::offset_of!(Frame, pattern) == 272);
    assert!(std::mem::offset_of!(Frame, exposure) == 280);
    assert!(std::mem::offset_of!(Frame, glare) == 288);
    assert!(std::mem::offset_of!(Frame, enlarged) == 304);
    assert!(std::mem::offset_of!(Frame, glass) == 320);
};

/// How far apart the frame counts of two consecutive passes may be. The count moves when the title starts a frame
/// on its own thread, while the pass is recorded later on another: one pass can read the count before it moves and
/// the next after it has moved twice. Asking for exactly one apart threw the history away many times a second, and
/// the indirect light jumped brighter with each reset and settled again over seconds.
const FRAME_JITTER: u64 = 2;
const QUIET: u64 = 600;

/// Whether a pass at frame count `next` can take on the history of the pass at `last`.
fn follows(last: u64, next: u64) -> bool {
    next.checked_sub(last).is_some_and(|gap| gap <= FRAME_JITTER)
}

pub(super) struct Camera {
    number: u64,
    position: Option<[f32; 3]>,
    axes: [[f32; 3]; 3],
    scale: [f32; 2],
    near: f32,
    far: f32,
    jitter: [f32; 2],
}

impl Camera {
    /// What tells one frame's view from the next: the jitter moves even when the camera rests.
    fn view(&self) -> [f32; 11] {
        let [a, b, c] = self.axes;
        [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], self.jitter[0], self.jitter[1]]
    }
}

#[derive(Clone, Copy)]
struct Before {
    axes: [[f32; 3]; 3],
    scale: [f32; 2],
    moved: [f32; 3],
}

const REPROJECTION: u64 = 0x1a0;

impl Before {
    fn read(view: u64) -> Option<Self> {
        Self::decode(words(view + REPROJECTION)?.map(f32::from_bits))
    }

    fn decode(m: [f32; 16]) -> Option<Self> {
        let column = |i: usize| ([m[i], m[i + 4], m[i + 8]], m[i + 12]);
        let (forward, depth) = column(3);
        let unit = dot(forward, forward);
        let centred = |i| {
            let (axis, shift) = column(i);
            let skew = dot(axis, forward) / unit;
            let axis: [f32; 3] = std::array::from_fn(|k| axis[k] - skew * forward[k]);
            (axis, shift - skew * depth, dot(axis, axis))
        };
        let ((right, x, wide), (up, y, tall)) = (centred(0), centred(1));
        let ahead = cross(up, right);
        let sound = m.iter().all(|v| v.is_finite())
            && (unit - 1.0).abs() < 0.01
            && wide > 0.0
            && tall > 0.0
            && dot(right, up).abs() < 0.01 * (wide * tall).sqrt()
            && dot(ahead, forward) > 0.0;
        sound.then(|| Self {
            axes: [up.map(|v| v / tall.sqrt()), right.map(|v| v / wide.sqrt()), forward],
            scale: [1.0 / wide.sqrt(), 1.0 / tall.sqrt()],
            moved: std::array::from_fn(|k| forward[k] * depth + right[k] * x / wide + up[k] * y / tall),
        })
    }

    fn tracked(last: &Camera, now: &Camera) -> Option<Self> {
        let (from, to) = (last.position?, now.position?);
        Some(Self { axes: last.axes, scale: last.scale, moved: std::array::from_fn(|k| to[k] - from[k]) })
    }

    fn follows(&self, last: &Camera) -> bool {
        dot(self.axes[2], last.axes[2]) > 0.9998
            && dot(self.axes[0], last.axes[0]) > 0.9998
            && (0..2).all(|i| (self.scale[i] / last.scale[i] - 1.0).abs() < 0.01)
    }

    fn cut(&self, now: &Camera) -> Option<&'static str> {
        let [up, _, forward] = now.axes;
        if dot(self.moved, self.moved) > 400.0 {
            Some("the camera jumped")
        } else if dot(self.axes[2], forward) < 0.94 || dot(self.axes[0], up) < 0.94 {
            Some("the camera turned away")
        } else if (0..2).any(|i| (now.scale[i] / self.scale[i] - 1.0).abs() > 0.25) {
            Some("the field of view jumped")
        } else {
            None
        }
    }
}

/// Where the camera of a pass is, from its view. The script's camera may already be that of the next frame.
fn place(view: u64) -> Option<[f32; 3]> {
    let [x, y, z, one] = words::<4>(view + 0xc0)?.map(f32::from_bits);
    (one == 1.0).then_some([-x, -y, -z])
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
}

fn unit(a: [f32; 3]) -> [f32; 3] {
    a.map(|v| v / dot(a, a).sqrt())
}

pub(crate) fn bound(table: u32, slot: u64) -> Option<Arc<NativeImage>> {
    let (va, 0, id) = release_slots::view_of(&words(u64::from(table) + slot * 32)?)? else {
        return None;
    };
    textures::from_slot(va, id)
}

fn image(table: u32, slot: u64, formats: &[u32], size: [u32; 2], what: &str) -> Result<Arc<NativeImage>, Refusal> {
    let native = bound(table, slot).ok_or_else(|| format!("its {what} is not bound"))?;
    let d = &native.desc;
    if !formats.contains(&d.dxgi_format)
        || [d.width, d.height] != size
        || d.samples != 1
        || d.array_layers != 1
        || d.image_type != VK_IMAGE_TYPE_2D
        || native.default_view == 0
        || native.effective_usage & VK_IMAGE_USAGE_SAMPLED_BIT == 0
    {
        return Err(format!("its {what} is {}x{} in format {}, not {}x{} in one of {formats:?}", d.width, d.height, d.dxgi_format, size[0], size[1]).into());
    }
    Ok(native)
}

/// The frame of the cycle by which the title turns between the surfaces of a pixel and between the pixels it traces.
fn shadow_pattern(global: u32) -> Option<u32> {
    words::<1>(constants(global, 10)? + 0x5f0).map(|[frame]| frame & 3)
}

pub(super) struct Inputs {
    signal: u32,
    pub(super) size: [u32; 2],
    pub(super) camera: Camera,
    before: Option<Before>,
    pub(super) images: [Arc<NativeImage>; 8],
    pub(super) output: VkImageView,
    pub(super) written: Option<Arc<NativeImage>>,
    pattern: u32,
    pub(super) exposure: u64,
    pub(super) glare: Option<(Arc<NativeImage>, u64)>,
    /// What bringing half size reflections to full size reads and writes besides, or the light in thin surfaces.
    enlarged: Option<([VkImageView; 2], Arc<NativeImage>)>,
    /// The title's own light where it sent no ray.
    own: Option<Arc<NativeImage>>,
    thin: Option<super::thin::Mask>,
}

const THIN_MASK: u64 = 8;
const SKIPPED_TILES: u64 = 56;

/// The 16x16 tiles the title lights nothing in.
fn skipped_tiles(global: u32) -> Option<Arc<NativeImage>> {
    let on: [u32; 2] = words(constants(global, 123)? + 0x9d8)?;
    on.iter().all(|&on| on != 0).then(|| bound(global, SKIPPED_TILES)).flatten()
}

impl Inputs {
    pub(super) fn read(global: u32, pass: u32, role: Role, traced: Option<Traced>) -> Result<Self, Refusal> {
        let (projection, view_slot) = match role {
            Role::Reflections => (1, 11),
            Role::Raw(Layer::Opaque) => (1, 18),
            Role::Raw(_) => (1, 12),
            Role::Panes => (1, 20),
            Role::Waves => (1, 19),
            Role::Light(light) => (0, light.view),
            Role::Shadows => (4, 12),
            Role::Rays(_) | Role::Resolving | Role::Settling | Role::Fog(_) | Role::FogRays(_) | Role::FogOver => return Err("it only traces".into()),
        };
        let cb = constants(pass, projection).and_then(words::<19>).ok_or("its projection is not bound")?.map(f32::from_bits);
        let [w, h] = [cb[17] as u32, cb[18] as u32];
        if cb[17] != w as f32
            || cb[18] != h as f32
            || w == 0
            || h == 0
            || !w.is_multiple_of(2)
            || !h.is_multiple_of(2)
            || !cb[0..=14].iter().all(|v| v.is_finite())
            || !(cb[0] > 0.0 && cb[1] > 0.0 && cb[13] > 0.0 && cb[14] > cb[13])
        {
            return Err(format!("its projection is not one of a {}x{} view", cb[17], cb[18]).into());
        }
        let full = [w, h];
        let size = if matches!(role, Role::Raw(_)) { full } else { [w / 2, h / 2] };
        let number = crate::frame::current();
        let (surface, velocity) = match role {
            Role::Raw(Layer::Water | Layer::Glass) | Role::Panes | Role::Waves => (None, None),
            Role::Light(_) => (Some(image(global, 86, &[20], full, "scene depth")?), None),
            Role::Shadows => (None, Some(image(pass, 9, &[34], full, "motion")?)),
            _ => (Some(image(global, 56, &[20], full, "scene depth")?), Some(image(global, 66, &[34], full, "motion")?)),
        };
        let materials = || {
            guides::lighting_materials(
                number,
                surface.as_ref().map(|s| s.image),
                velocity.as_ref().map(|v| v.image),
                full,
            )
            .ok_or("no materials were drawn with its depth and motion")
        };
        let mut pattern = 0;
        let mut exposure = 0;
        let mut glare = None;
        let mut written = None;
        let mut enlarged = None;
        let mut mask = None;
        let storage = |image: &NativeImage| image.typed_storage_view().map_err(|why| format!("its output cannot be written: {why}"));
        let images = match (role, &surface) {
            (Role::Raw(layer), _) => {
                let Traced { light, rays, distance, surface: facing, depth, scene, output, exposure: scale, glare: held } = traced.ok_or("its rays were not seen")?;
                if [light.desc.width, light.desc.height] != full {
                    return Err(format!("its rays are {}x{}, not {}x{}", light.desc.width, light.desc.height, full[0], full[1]).into());
                }
                (exposure, written, glare) = (scale, Some(output), held);
                match (layer, &surface) {
                    (Layer::Glass, _) => {
                        let [scene, motion] = scene.ok_or("the scene behind it was not seen")?;
                        [rays, facing, scene, distance, light.clone(), motion, light.clone(), light]
                    }
                    (Layer::Opaque, Some(depth)) => {
                        let [_, normal, specular, motion] = materials()?;
                        [rays, specular, depth.clone(), motion, normal, distance, light, facing]
                    }
                    _ => [rays, facing, depth, distance, light.clone(), light.clone(), light.clone(), light],
                }
            }
            (Role::Panes, _) => {
                let [scene, motion] = raw::behind(global, full).ok_or("the scene behind it was not seen")?;
                let (scale, held) = raw::exposure(global)?;
                let output = image(pass, 17, &[42], full, "output")?;
                let surface = raw::panes(global, full).ok_or("its surface is not bound")?;
                let light = image(pass, 14, &[26], size, "light")?;
                enlarged = Some(([scene.default_view, motion.default_view], scene.clone()));
                (exposure, glare, written) = (scale, Some(held), Some(output));
                [
                    image(pass, 6, &[42], size, "rays")?,
                    surface.clone(),
                    scene,
                    motion,
                    light.clone(),
                    image(pass, 2, &[34], size, "hit distance")?,
                    light,
                    surface,
                ]
            }
            (Role::Waves, _) => {
                let (scale, held) = raw::exposure(global)?;
                (exposure, glare) = (scale, Some(held));
                written = Some(image(pass, 18, &[42], full, "output")?);
                let light = image(pass, 13, &[26], size, "light")?;
                [
                    image(pass, 6, &[42], size, "rays")?,
                    image(pass, 12, SURFACE, full, "surface")?,
                    image(pass, 4, raw::DEPTH, full, "depth")?,
                    image(pass, 10, SURFACE, full, "last surface")?,
                    light.clone(),
                    image(pass, 2, &[34], size, "hit distance")?,
                    light.clone(),
                    light,
                ]
            }
            (Role::Light(light), Some(depth)) => {
                let [base, normal, specular, motion] = materials()?;
                let radiance = match image(pass, light.radiance, &[42], full, "light") {
                    Err(_) if light.checkerboard => image(pass, light.radiance, &[42], [w, h / 2], "light")?,
                    other => other?,
                };
                pattern = u32::from(light.checkerboard);
                // The light of both sides of thin cloth and leaves, which the title lights with it instead.
                let held = [radiance.desc.width, radiance.desc.height];
                mask = light.thin.and_then(|_| bound(pass, THIN_MASK)).and_then(|image| super::thin::Mask::of(image, full))
                    .map(|mask| mask.skipping(skipped_tiles(global)));
                if light.thin.is_some() && mask.is_none() {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        let found = bound(pass, THIN_MASK).map(|image| (image.desc.dxgi_format, image.desc.width, image.desc.height));
                        let held = words::<8>(u64::from(pass) + THIN_MASK * 32);
                        let view = held.as_ref().and_then(release_slots::view_of);
                        tracing::warn!(?found, ?held, ?view, "ray regeneration: no mask of the light in thin surfaces, which is left out");
                    });
                }
                let thin = light.thin.filter(|_| mask.is_some()).and_then(|slot| image(pass, slot, &[26], held, "light in thin surfaces").ok());
                enlarged = thin.as_ref().and_then(|thin| Some(([0, thin.typed_storage_view().ok()?], thin.clone())));
                let thin = thin.unwrap_or_else(|| normal.clone());
                [radiance, specular, depth.clone(), motion, normal.clone(), base, thin, normal]
            }
            (Role::Shadows, _) => {
                let [base, normal, specular, motion] = materials()?;
                pattern = shadow_pattern(global).ok_or("its frame constants are not bound")?;
                let mask = image(pass, 10, &[57], size, "mask")?;
                let depth = image(pass, 7, &[41], full, "depth")?;
                [mask, specular, depth, motion, normal.clone(), base, normal.clone(), normal]
            }
            (_, Some(surface)) => {
                let [_, normal, specular, motion] = materials()?;
                raw::behind(global, full);
                let (scale, held) = raw::exposure(global)?;
                let light = image(pass, 8, &[26], size, "light")?;
                enlarged = Some(([surface.default_view, 0], surface.clone()));
                (exposure, glare) = (scale, Some(held));
                [
                    image(pass, 4, &[42], size, "rays")?,
                    specular,
                    image(pass, 7, &[41], size, "depth")?,
                    motion,
                    normal,
                    image(pass, 2, &[34], size, "hit distance")?,
                    light,
                    image(pass, 6, SURFACE, full, "reflecting surface")?,
                ]
            }
            _ => return Err("the scene's depth is not bound".into()),
        };
        // Half size reflections are written by the resolve.
        let output = if role == Role::Reflections { 0 } else { storage(written.as_ref().unwrap_or(&images[0]))? };
        let viewport = constants(pass, view_slot).ok_or("its view is not bound")?;
        let view = words::<12>(viewport).ok_or("its view is not bound")?.map(f32::from_bits);
        let (mut right, mut up) = ([view[0], view[4], view[8]], [view[1], view[5], view[9]]);
        let mut forward = [-view[2], -view[6], -view[10]];
        if role == Role::Shadows {
            // Its view is the sun's: the camera's axes are those its pixels are placed by.
            (right, up) = (unit([cb[4], cb[7], cb[10]]), unit([cb[5], cb[8], cb[11]]));
            forward = cross(up, right);
        }
        if ![right, up, forward].as_flattened().iter().all(|v| v.is_finite()) {
            return Err("its view is not finite".into());
        }
        let ray = [cb[6], cb[9], cb[12]];
        let jitter = [
            -dot(ray, right) * size[0] as f32 * 0.5 / cb[0],
            dot(ray, up) * size[1] as f32 * 0.5 / cb[1],
        ];
        if !jitter.iter().all(|j| j.is_finite()) {
            return Err("its jitter is not finite".into());
        }
        let camera = Camera {
            number,
            position: place(viewport).filter(|_| role != Role::Shadows).or_else(crate::frame::camera).filter(|p| p.iter().all(|v| v.is_finite())),
            axes: [up, right, forward],
            scale: [cb[0], cb[1]],
            near: cb[13],
            far: cb[14],
            jitter,
        };
        Ok(Self {
            signal: match role {
                Role::Raw(Layer::Opaque) if SCALE.load(Ordering::Relaxed) < 100 => PICKED,
                Role::Raw(layer) => RAYS + layer as u32,
                Role::Panes => PANES,
                role => role.part() as u32,
            },
            size,
            camera,
            before: if role == Role::Shadows { None } else { Before::read(viewport) },
            images,
            output,
            written,
            pattern,
            exposure,
            glare,
            enlarged,
            own: None,
            thin: mask,
        })
    }

    fn history(&self, last: Option<&Camera>) -> Result<Before, &'static str> {
        let now = &self.camera;
        let last = last.ok_or("nothing was filtered before")?;
        if !follows(last.number, now.number) {
            return Err("frames were missed");
        }
        let before = self
            .before
            .filter(|before| before.follows(last))
            .or_else(|| Before::tracked(last, now))
            .ok_or("the last camera is not known")?;
        before.cut(now).map_or(Ok(before), Err)
    }

    pub(super) fn frame(&self, last: Option<&Camera>) -> Option<(Frame, Option<&'static str>)> {
        let now = &self.camera;
        let [up, right, forward] = now.axes;
        let view = dlssg::invert(&dlssg::view_to_world(&[[0.0; 3], up, right, forward], [0.0; 3]))?;
        let projection = dlssg::view_to_clip(
            2.0 * now.scale[1].atan(),
            now.scale[0] / now.scale[1],
            now.near,
            now.far,
            true,
            false,
        );
        if !view
            .as_flattened()
            .iter()
            .chain(projection.as_flattened())
            .all(|v| v.is_finite())
        {
            return None;
        }
        let (before, lost) = match self.history(last) {
            Ok(before) => (before, None),
            Err(why) => (Before { axes: now.axes, scale: now.scale, moved: [0.0; 3] }, Some(why)),
        };
        let row = |axis: [f32; 3], scale: f32| {
            [dot(right, axis), dot(up, axis), dot(forward, axis), dot(before.moved, axis)].map(|v| v / scale)
        };
        let [above, aside, ahead] = before.axes;
        let glass = glass();
        let paint = paint();
        let frame = Frame {
            inputs: self
                .images
                .each_ref()
                .map(|i| i.depth_view.unwrap_or(i.default_view)),
            output: self.output,
            view,
            projection,
            camera_delta: before.moved.map(|v| -v),
            jitter: now.jitter,
            previous: [row(aside, before.scale[0]), row(above, before.scale[1]), row(ahead, 1.0)],
            reset: u32::from(lost.is_some()),
            pattern: self.pattern,
            exposure: self.exposure,
            glare: self.glare.as_ref().map_or(self.images[0].default_view, |(image, _)| image.default_view),
            weight: self.glare.as_ref().map_or(0, |&(_, weight)| weight),
            enlarged: self.enlarged.as_ref().map_or_else(Default::default, |&(views, _)| views),
            glass: [if glass.on { glass.strength } else { 0.0 }, glass.meters],
            place: now.position.unwrap_or([f32::NAN; 3]),
            painted: if paint.on { paint.strength } else { 0.0 },
        };
        Some((frame, lost))
    }
}

fn check(error: *const c_char) -> Result<(), Refusal> {
    if error.is_null() {
        Ok(())
    } else {
        Err(unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned().into())
    }
}

impl Effect {
    fn new(slot: usize, api: Api) -> Self {
        let (part, name) = SIGNALS[slot];
        Self {
            api: Ok(api),
            part,
            name,
            slot,
            current: None,
            previous: None,
            tally: Tally::default(),
            unresolved: 0,
            refused: 0,
            why: None,
            reported: None,
            restarts: Restarts::default(),
            batches: Batches::default(),
            unfinished: None,
        }
    }

    fn restart(&mut self, why: &'static str) {
        self.tally.restarted += 1;
        self.restarts.unreported += 1;
        let now = crate::frame::current();
        if now >= self.restarts.quiet_until {
            tracing::info!(part = self.name, why, times = self.restarts.unreported, "AMD Ray Regeneration started over");
            self.restarts = Restarts { unreported: 0, quiet_until: now + QUIET };
        }
    }

    fn settle(&mut self, result: Result<(), Refusal>) {
        let part = self.name;
        match result {
            Ok(()) => {
                self.tally.filtered += 1;
                stamp(&FILTERED[self.slot]);
                self.refused = 0;
                if self.reported.take().is_some() {
                    tracing::info!(part, "AMD Ray Regeneration filters this signal again");
                }
            }
            Err(why) => {
                self.previous = None;
                self.refused += 1;
                if self.refused >= PATIENCE && self.reported.as_ref() != Some(&why) {
                    tracing::warn!(part, %why, "AMD Ray Regeneration does not filter this signal");
                    self.reported = Some(why.clone());
                }
                self.why = Some(why);
            }
        }
    }

    /// Forgets what it knows of the picture. The context goes once no work of the card needs it.
    fn release(&mut self) -> (Option<Arc<Context>>, Option<Inputs>) {
        self.previous = None;
        self.unresolved = 0;
        self.refused = 0;
        self.reported = None;
        (self.current.take(), self.unfinished.take())
    }

    fn fail(&mut self, why: &Refusal) {
        self.api = Err(why.clone());
        self.current = None;
    }

    fn trace(&mut self) {
        if !stamp(&TRACED[self.slot]) {
            return;
        }
        self.tally.traced += 1;
        self.unresolved += 1;
        if self.unresolved > PATIENCE {
            self.settle(Err("the title resolves its rays in an unknown pass".into()));
        }
    }

    fn record(
        &mut self,
        bridge: &Bridge,
        cmd: VkCommandBuffer,
        input: Inputs,
        sibling: Option<Arc<Context>>,
        retrace: impl FnOnce(),
    ) -> Result<(), Refusal> {
        let api = self.api.as_ref().map_err(Clone::clone)?;
        let part = self.name;
        let vk = backend::get().ok_or("Vulkan device unavailable")?;
        let ctx = vk.ctx;
        let e = &ctx.extensions;
        let matrices = e.fp8_cooperative_matrix && e.dlss_matrix;
        if ctx.properties.vendor_id != pengvin_core::gpu::AMD
            || !(matrices || e.dlss_dot2 && ctx.vulkan_memory_model)
            || !ctx.subgroups.full
            || !e.push_descriptor
            || !e.compute_derivative_groups[0]
            || !ctx.subgroups.control
        {
            return Err("it needs FP8 cooperative matrices or mixed dot products, linear derivatives, full subgroups of a chosen size and push descriptors".into());
        }
        let Inputs { size, signal, .. } = input;
        let scale = if signal == PICKED { SCALE.load(Ordering::Relaxed) } else { 100 };
        if self.current.as_ref().is_none_or(|c| c.size != size || c.signal != signal || c.scale != scale) {
            let mut handle = 0;
            tracing::info!(?size, part, matrices, "AMD Ray Regeneration: creating context");
            let created = check(unsafe {
                (bridge.create)(
                    ctx.physical_device,
                    ctx.device,
                    api,
                    size[0],
                    size[1],
                    signal,
                    scale as f32 / 100.0,
                    u32::from(matrices),
                    sibling.map_or(0, |context| context.handle),
                    &mut handle,
                )
            });
            if let Err(why) = created.and_then(|()| (handle != 0).then_some(()).ok_or("Missing denoiser context".into())) {
                self.fail(&why);
                return Err(why);
            }
            self.current = Some(Arc::new(Context { handle, destroy: bridge.destroy, signal, size, scale }));
            self.previous = None;
        }
        let (frame, lost) = input.frame(self.previous.as_ref()).ok_or("its camera cannot be inverted")?;
        if let Some(why) = lost.filter(|_| self.previous.is_some()) {
            self.restart(why);
        }
        let context = self.current.as_ref().ok_or("Missing denoiser context")?;
        let mut passes = 0;
        if let Err(why) = check(unsafe { (bridge.plan)(context.handle, &frame, &mut passes) }) {
            self.fail(&why);
            return Err(why);
        }
        retrace();
        if let (Some(mask), Some((views, light))) = (&input.thin, &input.enlarged) {
            super::thin::clear(cmd, mask, views[1], light)?;
        }
        unsafe { (bridge.record)(context.handle, crate::vk::tape::driver(cmd), &frame) };
        if self.previous.is_none() {
            tracing::info!(?size, part, passes, "AMD Ray Regeneration active");
        }
        sync::hold(cmd, (Arc::clone(context), input.images, input.written, input.glare, input.enlarged, input.own));
        self.previous = Some(input.camera);
        Ok(())
    }
}

fn capture_hit(cmd: VkCommandBuffer, global: u32, pass: u32) -> Option<()> {
    let cb = words::<19>(constants(pass, 1)?)?.map(f32::from_bits);
    let full = [cb[17] as u32, cb[18] as u32];
    if full.iter().any(|&d| d == 0 || d > 16384 || !d.is_multiple_of(2)) {
        return None;
    }
    let half = full.map(|d| d / 2);
    let motion = image(global, 66, &[34], full, "motion").ok()?;
    let inputs = [
        image(pass, 2, &[34], half, "hit distance").ok()?,
        image(pass, 4, &[42], half, "rays").ok()?,
        image(pass, 7, &[41], half, "depth").ok()?,
    ];
    guides::capture_hit(cmd, motion.image, full, inputs)
}

pub(super) fn rebuilds() -> bool {
    on() && provider().is_some_and(|state| state.effects[Part::Reflections as usize].api.is_ok())
}

pub(super) fn rebuild(cmd: VkCommandBuffer, global: u32, pass: u32, layer: Layer, traced: impl FnOnce() -> Result<Traced, String>) -> bool {
    filter(cmd, Role::Raw(layer), Ok(None::<fn()>), || Inputs::read(global, pass, Role::Raw(layer), Some(traced()?)))
}

pub(crate) fn traced(part: Part) {
    if on() && let Some(mut state) = provider() {
        state.effects[part as usize].trace();
    }
}

/// Whether the title's own pass has nothing left to do after the filter.
pub(crate) fn replaces(role: Role) -> bool {
    matches!(role, Role::Shadows | Role::Resolving | Role::Panes | Role::Waves) || role == Role::Reflections && !guides::native_enabled()
}

/// The rays of half size reflections, or why they cannot be filtered, until the title has added its own light where it sent
/// none.
static HALVED: Mutex<Option<Result<Inputs, Refusal>>> = Mutex::new(None);
/// The last reflections the filter brought to full size.
static ENLARGED: Mutex<Option<VkImage>> = Mutex::new(None);

fn halved() -> MutexGuard<'static, Option<Result<Inputs, Refusal>>> {
    HALVED.lock().unwrap_or_else(|e| e.into_inner())
}

fn enlarged() -> MutexGuard<'static, Option<VkImage>> {
    ENLARGED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's resolve averages the picture with the last frames' and the pixels around whatever surface they show, and
/// brightens rough ones and edges by up to twelve times.
fn resolve(pass: u32) -> Result<Inputs, Refusal> {
    let mut input = halved().take().ok_or("its rays were not seen")??;
    let full = input.size.map(|side| side * 2);
    let (own, output) = (image(pass, 13, &[26], full, "picture")?, image(pass, 18, &[42], full, "output")?);
    input.output = output.typed_storage_view().map_err(|why| format!("its output cannot be written: {why}"))?;
    if let Some((views, _)) = &mut input.enlarged {
        views[1] = own.default_view;
    }
    input.written = Some(output);
    input.own = Some(own);
    Ok(input)
}

/// Whether a later filter of the title reads or writes reflections that need no more of it.
pub(crate) fn settled(pass: u32) -> bool {
    let done = *enlarged();
    done.is_some() && [2, 6].into_iter().any(|slot| raw::image(pass, slot, &[42], None).is_some_and(|image| Some(image.image) == done))
}

pub(crate) fn record(cmd: VkCommandBuffer, global: u32, pass: u32, role: Role, retrace: Result<Option<impl FnOnce()>, &'static str>) -> bool {
    if role == Role::Reflections && guides::native_enabled() {
        return capture_hit(cmd, global, pass).is_some();
    }
    if role == Role::Reflections {
        let read = Inputs::read(global, pass, role, None);
        // The title's copy to full size is only for its own resolve.
        let spare = read.is_ok() && enlarged().is_some();
        *halved() = Some(read);
        return spare;
    }
    if role == Role::Resolving {
        if halved().is_none() {
            *enlarged() = None;
            return false;
        }
        let mut written = None;
        let done = filter(cmd, role, retrace, || resolve(pass).inspect(|input| written = input.written.as_ref().map(|image| image.image)));
        *enlarged() = written.filter(|_| done);
        return done;
    }
    match role {
        Role::Waves => return super::water::record(cmd, global, pass),
        Role::Fog(moved) => return super::fog::record(cmd, pass, moved.into()),
        Role::FogRays(_) | Role::FogOver => return false,
        _ => {}
    }
    filter(cmd, role, retrace, || Inputs::read(global, pass, role, None))
}

fn filter(cmd: VkCommandBuffer, role: Role, retrace: Result<Option<impl FnOnce()>, &'static str>, read: impl FnOnce() -> Result<Inputs, Refusal>) -> bool {
    let Some(mut state) = provider().filter(|_| on()) else {
        return false;
    };
    let Provider { bridge, effects, .. } = &mut *state;
    let slot = role.slot();
    let sibling = effects.iter().enumerate().filter(|&(at, _)| at != slot).find_map(|(_, effect)| effect.current.clone().filter(|c| c.signal != PICKED && (c.signal >= RAYS || c.signal == 0)));
    let effect = &mut effects[slot];
    if matches!(role, Role::Shadows | Role::Raw(Layer::Water | Layer::Glass) | Role::Panes) {
        effect.trace();
    }
    effect.unresolved = 0;
    let result = retrace.map_err(Refusal::from).and_then(|retrace| {
        let input = read()?;
        let retrace = || {
            if let Some(retrace) = retrace {
                retrace();
            }
        };
        if role == Role::Shadows && !effect.batches.last((input.camera.view(), input.pattern)) && effect.previous.is_some() {
            retrace();
            effect.unfinished = Some(input);
            return Ok(false);
        }
        effect.unfinished = None;
        effect.record(bridge, cmd, input, sibling, retrace).map(|()| true)
    });
    let recorded = result.is_ok();
    // A dispatch that leaves its picture unfinished is not one to filter.
    if !matches!(result, Ok(false)) {
        effect.tally.seen += 1;
        effect.settle(result.map(|_| ()));
    }
    recorded
}

/// Filters a frame that ended with fewer dispatches than the one before, once the title goes on to other work.
pub(crate) fn finish(cmd: VkCommandBuffer) -> bool {
    let Some(mut state) = provider() else {
        return false;
    };
    let Provider { bridge, effects, .. } = &mut *state;
    let effect = &mut effects[Role::Shadows.slot()];
    let Some(input) = effect.unfinished.take() else {
        return false;
    };
    let result = effect.record(bridge, cmd, input, None, || {});
    let recorded = result.is_ok();
    effect.tally.seen += 1;
    effect.settle(result);
    recorded
}

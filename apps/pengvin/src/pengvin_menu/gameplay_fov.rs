//! Per-camera field of view on the title's gameplay cameras, in horizontal degrees at 16:9.
//!
//! The title's modular gameplay cameras each end their frame in a finalize routine that computes the vertical field
//! of view in degrees, clamps it and stores it at `cam + 0x70` (with the 0.05 near clip at `cam + 0x74`). There are
//! three of them, one per camera class, each the only pointer to its routine in the image (one vtable slot):
//!
//! | class vtable | slot | finalize    | what it is                                                        |
//! |--------------|------|-------------|-------------------------------------------------------------------|
//! | +0x65b5f10   | 25   | +0x420c260  | first-person modular camera (the routine larp hooks)                 |
//! | +0x65b60b0   | 32   | +0x0fbcc20  | modular third-person camera, FOV from focal length at cam+0x4970     |
//! | +0x63d96d0   | 32   | +0x3222d50  | derived from +0x65b60b0 (its ctor runs the base ctor), same FOV path |
//!
//! Each slot is pointed at a wrapper that calls the title's routine and then, when the row for that camera is not
//! "Game default", rewrites `cam + 0x70` with [`remap`]. A slot is only patched when it still points at the routine
//! and the routine starts with the bytes this build has. Scripted shots (cutscenes, the character mirror) use the
//! lens routine (+0x4163180) of the older camera library, which is left stock.
//!
//! **Rows.** Four rows ([`Cam`]): third person on foot / in a vehicle, first person on foot / in a vehicle. Each holds
//! a horizontal FOV at 16:9 in degrees (60 to 130 in [`STEP_DEG`] steps), or 0 for "Game default", which writes
//! nothing at all. A camera's hipfire view is mapped exactly to the row's degrees; every other FOV the title gives
//! that camera (aim, scope, sprint and speed kicks) keeps its `tan(vfov / 2)` ratio to hipfire.
//!
//! **Hipfire baseline.** First person: the camera's FOV multiplier (`cam + 0x4464`, about 1.0) and zoom
//! (`cam + 0x1B20`, at least 0.96) mark an unzoomed frame (the test larp uses); its FOV is kept as hipfire. Third
//! person has no such signal known, so [`Dwell`] keeps the FOV the camera spends the most time at while it holds
//! still for at least a second (35° to 95° vertical; aiming, at about 33°, never counts). The on-foot camera starts
//! from the 49.55° measured in play. Until a baseline is known the current FOV counts as hipfire.
//!
//! The routines read only `rcx` (the camera) and return a bool in `al`; the wrapper passes all four integer argument
//! registers through and returns `rax` untouched.

#![allow(unsafe_code)]

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use pengvin_probe::Mutex;

use super::config;
use super::hook::hook_vtable_slot;
use super::sys;

/// Offset of the vertical FOV (degrees, f32) on every camera.
const VFOV_AT: usize = 0x70;
/// First-person camera: FOV multiplier (about 1.0 unzoomed) and horizontal zoom look scale (about 1.0 unzoomed).
const FP_FOV_MULT_AT: usize = 0x4464;
const FP_ZOOM_X_AT: usize = 0x1B20;
/// The title clamps every camera FOV to this range; so do we.
const MIN_VFOV: f32 = 1.0;
const MAX_VFOV: f32 = 130.0;
/// A hipfire baseline is a vertical FOV in this range.
const HIP_MIN: f32 = 35.0;
const HIP_MAX: f32 = 95.0;
/// The on-foot third-person camera's hipfire vertical FOV, measured in play (2026-12-14).
pub const THIRD_FOOT_STOCK_VFOV: f32 = 49.55;
/// The first-person camera's vertical FOV, from one reading in play (104.98° at the old 2.00x scale): about 54°.
/// Only used to carry an old Player FOV Scale over; the live baseline comes from the camera itself.
const FIRST_STOCK_VFOV: f32 = 54.0;

/// The rows' range, in horizontal degrees at 16:9; 0 is "Game default".
pub const MIN_DEG: u32 = 60;
pub const MAX_DEG: u32 = 130;
pub const STEP_DEG: u32 = 2;
/// Stepper positions: "Game default", then MIN_DEG..=MAX_DEG.
pub const OPTIONS: usize = 1 + ((MAX_DEG - MIN_DEG) / STEP_DEG) as usize + 1;

/// The four FOV rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cam {
    ThirdFoot = 0,
    ThirdVehicle = 1,
    FirstFoot = 2,
    FirstVehicle = 3,
}

impl Cam {
    pub const ALL: [Cam; 4] = [Cam::ThirdFoot, Cam::ThirdVehicle, Cam::FirstFoot, Cam::FirstVehicle];

    /// The row's title on the page.
    pub fn title(self) -> &'static str {
        match self {
            Cam::ThirdFoot => "Third-Person FOV on Foot",
            Cam::ThirdVehicle => "Third-Person FOV in Vehicles",
            Cam::FirstFoot => "First-Person FOV on Foot",
            Cam::FirstVehicle => "First-Person FOV in Vehicles",
        }
    }

    /// The key the old pengvin-menu.ini kept this camera under, which the move to config.toml reads.
    pub fn key(self) -> &'static str {
        match self {
            Cam::ThirdFoot => "fov_third_person_foot",
            Cam::ThirdVehicle => "fov_third_person_vehicle",
            Cam::FirstFoot => "fov_first_person_foot",
            Cam::FirstVehicle => "fov_first_person_vehicle",
        }
    }

    fn short(self) -> &'static str {
        match self {
            Cam::ThirdFoot => "3p-foot",
            Cam::ThirdVehicle => "3p-vehicle",
            Cam::FirstFoot => "1p-foot",
            Cam::FirstVehicle => "1p-vehicle",
        }
    }
}

// ---- degrees, stepper positions and the remap (pure) ----

/// `deg` on the rows' grid: 0 stays "Game default", anything else lands on a step inside MIN_DEG..=MAX_DEG.
pub fn snap_degrees(deg: u32) -> u32 {
    if deg == 0 {
        return 0;
    }
    let d = deg.clamp(MIN_DEG, MAX_DEG);
    MIN_DEG + ((d - MIN_DEG + STEP_DEG / 2) / STEP_DEG) * STEP_DEG
}

/// The degrees at stepper position `index` (0 = "Game default").
pub fn degrees_of_index(index: i32) -> u32 {
    if index <= 0 {
        return 0;
    }
    (MIN_DEG + (index as u32 - 1) * STEP_DEG).min(MAX_DEG)
}

/// The stepper position of `deg` (0 = "Game default").
pub fn index_of_degrees(deg: u32) -> i32 {
    match snap_degrees(deg) {
        0 => 0,
        d => ((d - MIN_DEG) / STEP_DEG) as i32 + 1,
    }
}

/// Vertical FOV for a horizontal FOV at 16:9 (both in degrees).
pub fn hfov_to_vfov(hfov: f32) -> f32 {
    ((hfov * 0.5).to_radians().tan() * (9.0 / 16.0)).atan().to_degrees() * 2.0
}

/// Horizontal FOV at 16:9 for a vertical FOV (both in degrees).
pub fn vfov_to_hfov(vfov: f32) -> f32 {
    ((vfov * 0.5).to_radians().tan() * (16.0 / 9.0)).atan().to_degrees() * 2.0
}

fn tan_half(v: f32) -> f32 {
    (v * 0.5).to_radians().tan()
}

/// The FOV to store for a camera the title gave `vfov`, whose hipfire is `hip`, with the row at `target_deg`
/// (horizontal at 16:9). `None` writes nothing: the row is at "Game default" (0), or the title's value is outside
/// its own range. Hipfire lands exactly on the target; any other FOV keeps its `tan` ratio to hipfire.
pub fn remap(vfov: f32, hip: f32, target_deg: u32) -> Option<f32> {
    if target_deg == 0 || !vfov.is_finite() || !(MIN_VFOV..=MAX_VFOV).contains(&vfov) {
        return None;
    }
    let hip = if hip.is_finite() && (MIN_VFOV..=MAX_VFOV).contains(&hip) { hip } else { vfov };
    let target = hfov_to_vfov(snap_degrees(target_deg) as f32);
    let ratio = (tan_half(vfov) / tan_half(hip).max(1e-4)).clamp(1.0 / 16.0, 2.0);
    Some(((tan_half(target) * ratio).atan().to_degrees() * 2.0).clamp(MIN_VFOV, MAX_VFOV))
}

/// Which row a routine's camera takes: routine 0 is first person, 1 and 2 third person.
pub fn route(routine: usize, in_vehicle: bool) -> Cam {
    match (routine == 0, in_vehicle) {
        (true, false) => Cam::FirstFoot,
        (true, true) => Cam::FirstVehicle,
        (false, false) => Cam::ThirdFoot,
        (false, true) => Cam::ThirdVehicle,
    }
}

/// The degrees an old Player FOV Scale `k` gave a camera whose stock vertical FOV is `stock` (the old tan-space
/// scale, reference 50° vertical), on the rows' grid; 0 when the scale was 1.00.
fn degrees_of_old_scale(stock: f32, k: f32) -> u32 {
    if !k.is_finite() || (k - 1.0).abs() < 1e-3 {
        return 0;
    }
    const REF: f32 = 50.0;
    let k = k.clamp(0.5, 2.0);
    let factor = tan_half((REF * k).clamp(MIN_VFOV, MAX_VFOV)) / tan_half(REF);
    let v = ((tan_half(stock) * factor).atan().to_degrees() * 2.0).clamp(MIN_VFOV, MAX_VFOV);
    snap_degrees(vfov_to_hfov(v).round() as u32)
}

/// pengvin-menu.ini's old `fov_scale` as the on-foot rows: (third person, first person) degrees.
pub fn migrate_old_scale(k: f32) -> (u32, u32) {
    (degrees_of_old_scale(THIRD_FOOT_STOCK_VFOV, k), degrees_of_old_scale(FIRST_STOCK_VFOV, k))
}

/// The hipfire baseline of a camera without an unzoomed signal: the vertical FOV it spends the most time at while
/// holding still for at least [`Dwell::SETTLE`] seconds, within [`HIP_MIN`]..=[`HIP_MAX`]. Aim (narrower) and
/// sprint (wider) plateaus are shorter than the time spent at hipfire, so they lose; a seed is used until a plateau
/// has been held for a second.
#[derive(Debug, Clone, Copy)]
pub struct Dwell {
    seed: Option<f32>,
    run_v: f32,
    run_since: f64,
    last: f64,
    /// (vertical FOV, seconds held there).
    seen: [(f32, f32); 4],
}

impl Dwell {
    const SETTLE: f64 = 1.0;
    /// Two frames' FOVs this close are the same plateau.
    const STILL: f32 = 0.05;
    /// Plateaus this close are the same one.
    const SAME: f32 = 0.25;
    /// Credit stops here, so a new hipfire (a title option, a patch) takes over within two minutes.
    const CAP: f32 = 120.0;

    pub const fn new(seed: Option<f32>) -> Self {
        Dwell { seed, run_v: f32::NAN, run_since: 0.0, last: 0.0, seen: [(0.0, 0.0); 4] }
    }

    pub fn observe(&mut self, v: f32, now: f64) {
        let dt = (now - self.last).clamp(0.0, 0.25) as f32;
        self.last = now;
        if !v.is_finite() || (v - self.run_v).abs() > Self::STILL || self.run_v.is_nan() {
            self.run_v = v;
            self.run_since = now;
            return;
        }
        if now - self.run_since < Self::SETTLE || !(HIP_MIN..=HIP_MAX).contains(&v) {
            return;
        }
        if let Some(slot) = self.seen.iter_mut().find(|s| s.1 > 0.0 && (s.0 - v).abs() < Self::SAME) {
            slot.0 = v;
            slot.1 = (slot.1 + dt).min(Self::CAP);
        } else if let Some(slot) =
            self.seen.iter_mut().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            *slot = (v, dt);
        }
    }

    /// The baseline: the plateau held longest (once one has a second), else the seed.
    pub fn hip(&self) -> Option<f32> {
        self.seen
            .iter()
            .filter(|s| s.1 >= Self::SETTLE as f32)
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|s| s.0)
            .or(self.seed)
    }
}

/// Whether a first-person frame is unzoomed hipfire (the test larp uses on the multiplier and zoom).
pub fn first_person_unzoomed(mult: f32, zoom: f32, vfov: f32) -> bool {
    mult.is_finite() && (mult - 1.0).abs() < 0.03 && (!zoom.is_finite() || zoom >= 0.96) && vfov >= HIP_MIN
}

// ---- the routines ----

struct Routine {
    name: &'static str,
    vtable_rva: usize,
    slot: usize,
    rva: usize,
    prologue: [u8; 9],
}

const ROUTINES: [Routine; 3] = [
    Routine {
        name: "first-person",
        vtable_rva: 0x65b5f10,
        slot: 25,
        rva: 0x420c260,
        prologue: [0x56, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00],
    },
    Routine {
        name: "third-person",
        vtable_rva: 0x65b60b0,
        slot: 32,
        rva: 0x0fbcc20,
        prologue: [0x56, 0x48, 0x81, 0xec, 0x90, 0x00, 0x00, 0x00, 0xc5],
    },
    Routine {
        name: "third-person (derived)",
        vtable_rva: 0x63d96d0,
        slot: 32,
        rva: 0x3222d50,
        prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55],
    },
];

static ORIG: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// First-person hipfire, on foot and in a vehicle (vertical degrees, 0 until seen).
static FP_HIP: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Third-person baselines: routines 1 and 2, on foot and in a vehicle.
static TP_HIP: Mutex<[Dwell; 4]> = Mutex::new([
    Dwell::new(Some(THIRD_FOOT_STOCK_VFOV)),
    Dwell::new(None),
    Dwell::new(Some(THIRD_FOOT_STOCK_VFOV)),
    Dwell::new(None),
]);

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// The hipfire baseline (vertical degrees) the row `cam` is mapped from this run, if one is known: the
/// first-person one once seen, the third-person one of the main routine (+0xfbcc20).
pub fn baseline(cam: Cam) -> Option<f32> {
    let fp = |i: usize| Some(f32::from_bits(FP_HIP[i].load(Ordering::Relaxed))).filter(|v| *v >= HIP_MIN);
    match cam {
        Cam::FirstFoot => fp(0),
        Cam::FirstVehicle => fp(1),
        Cam::ThirdFoot => TP_HIP.lock().ok().and_then(|d| d[0].hip()),
        Cam::ThirdVehicle => TP_HIP.lock().ok().and_then(|d| d[1].hip()),
    }
}

#[inline(always)]
unsafe fn after(i: usize, cam: usize) {
    if cam < 0x10000 {
        return;
    }
    let p = (cam + VFOV_AT) as *mut f32;
    // SAFETY: `cam` is the live camera the title's finalize routine just wrote `cam + 0x70` on.
    let v = unsafe { p.read_volatile() };
    if !v.is_finite() || !(MIN_VFOV..=MAX_VFOV).contains(&v) {
        return;
    }
    let veh = context::in_vehicle();
    let row = route(i, veh);
    let hip = if i == 0 {
        // SAFETY: the first-person camera object, which holds both fields (larp reads them on the same call).
        let (mult, zoom) = unsafe {
            (
                ((cam + FP_FOV_MULT_AT) as *const f32).read_volatile(),
                ((cam + FP_ZOOM_X_AT) as *const f32).read_volatile(),
            )
        };
        let slot = &FP_HIP[usize::from(veh)];
        if first_person_unzoomed(mult, zoom, v) {
            slot.store(v.clamp(HIP_MIN, HIP_MAX).to_bits(), Ordering::Relaxed);
        }
        Some(f32::from_bits(slot.load(Ordering::Relaxed))).filter(|h| *h >= HIP_MIN)
    } else {
        let now = START.elapsed().as_secs_f64();
        TP_HIP.lock().ok().and_then(|mut d| {
            let dwell = &mut d[(i - 1) * 2 + usize::from(veh)];
            dwell.observe(v, now);
            dwell.hip()
        })
    };
    if let Some(nv) = remap(v, hip.unwrap_or(v), config::fov_degrees(row)) {
        // SAFETY: as above.
        unsafe { p.write_volatile(nv) };
    }
}

type Finalize = unsafe extern "win64" fn(usize, usize, usize, usize) -> u64;

macro_rules! wrapper {
    ($name:ident, $i:expr) => {
        unsafe extern "win64" fn $name(cam: usize, a: usize, b: usize, c: usize) -> u64 {
            // SAFETY: ORIG[$i] holds the title routine this vtable slot pointed at; the slot is only patched after it is set.
            let orig: Finalize = unsafe { std::mem::transmute(ORIG[$i].load(Ordering::Acquire)) };
            let r = unsafe { orig(cam, a, b, c) };
            unsafe { after($i, cam) };
            r
        }
    };
}
wrapper!(hk_fin0, 0);
wrapper!(hk_fin1, 1);
wrapper!(hk_fin2, 2);

// ---- the rows' texts on the page ----

/// The rows' title and description hashes: `H_TEXT_BASE + 2 * cam` and the next one.
pub const H_TEXT_BASE: u32 = 0x5056_0230;
/// The degree sign every label and description uses.
const DEG: &str = "\u{b0}";

pub const fn title_hash(cam: Cam) -> u32 {
    H_TEXT_BASE + 2 * cam as u32
}

pub const fn desc_hash(cam: Cam) -> u32 {
    title_hash(cam) + 1
}

/// The label the rows' stepper shows at `index` (0-based), as the page's own steppers write it.
pub fn stepper_label(index: usize) -> Option<&'static [u8]> {
    static LABELS: std::sync::OnceLock<Vec<Box<[u8]>>> = std::sync::OnceLock::new();
    let labels = LABELS.get_or_init(|| {
        (0..OPTIONS)
            .map(|i| {
                let text = match degrees_of_index(i as i32) {
                    0 => "Title default\0".to_owned(),
                    d => format!("{d}{DEG}\0"),
                };
                text.into_bytes().into_boxed_slice()
            })
            .collect()
    });
    labels.get(index).map(|label| &label[..])
}

/// A row's description: what the degrees mean, and the title's own hipfire view for that camera, as seen this run
/// when it has been.
pub fn description(cam: Cam, seen: Option<f32>) -> String {
    let view = match cam {
        Cam::ThirdFoot => "third-person view on foot",
        Cam::ThirdVehicle => "third-person view in vehicles",
        Cam::FirstFoot => "first-person view on foot",
        Cam::FirstVehicle => "first-person view in vehicles",
    };
    let stock = seen.or(match cam {
        Cam::ThirdFoot => Some(THIRD_FOOT_STOCK_VFOV),
        Cam::FirstFoot => Some(FIRST_STOCK_VFOV),
        _ => None,
    });
    match stock {
        Some(v) => format!("How wide the {view} is, with aiming zoomed from it; the title's own is about {:.0}{DEG}.", vfov_to_hfov(v)),
        None => format!("How wide the {view} is, with aiming zoomed from it."),
    }
}

/// A text the page asks for by hash: a row's title or description.
pub fn text(hash: u32) -> Option<String> {
    let index = hash.checked_sub(H_TEXT_BASE)? as usize;
    let cam = *Cam::ALL.get(index / 2)?;
    Some(if index.is_multiple_of(2) { cam.title().to_owned() } else { description(cam, baseline(cam)) })
}

/// Logs a row's new value.
pub fn note_changed(cam: Cam, deg: u32) {
    let shown = if deg == 0 { "Game default (title's FOV, nothing written)".to_owned() } else { format!("{deg} deg horizontal at 16:9") };
    super::log(&format!("gameplay fov: {} = {shown}", cam.title()));
}

pub fn install(base: usize) {
    let hooks: [usize; 3] = [
        hk_fin0 as *const () as usize,
        hk_fin1 as *const () as usize,
        hk_fin2 as *const () as usize,
    ];
    let mut done = 0;
    for (i, r) in ROUTINES.iter().enumerate() {
        let target = base + r.rva;
        let Some(cur) = sys::peek(target, r.prologue.len()) else {
            super::log(&format!(
                "gameplay fov: {} +{:#x} unreadable; not hooked",
                r.name, r.rva
            ));
            continue;
        };
        if cur[..] != r.prologue[..] {
            super::log(&format!(
                "gameplay fov: {} +{:#x} starts {:02x?}, expected {:02x?}; not hooked",
                r.name, r.rva, cur, r.prologue
            ));
            continue;
        }
        if hook_vtable_slot(
            &format!("gameplay fov {}", r.name),
            base + r.vtable_rva,
            r.slot,
            target,
            hooks[i],
            &ORIG[i],
        ) {
            done += 1;
            super::log(&format!(
                "gameplay fov: hooked {} finalize +{:#x} (vtable +{:#x}[{}], prologue {:02x?})",
                r.name, r.rva, r.vtable_rva, r.slot, cur
            ));
        } else {
            ORIG[i].store(0, Ordering::Release);
        }
    }
    let rows: Vec<String> = Cam::ALL
        .iter()
        .map(|&c| match config::fov_degrees(c) {
            0 => format!("{}=default", c.short()),
            d => format!("{}={d}", c.short()),
        })
        .collect();
    super::log(&format!(
        "gameplay fov: {done} of {} camera finalize routines hooked; rows {} (horizontal degrees at 16:9)",
        ROUTINES.len(),
        rows.join(" ")
    ));
    if done > 0 {
        context::BASE.store(base, Ordering::Release);
    }
}

mod context {
    use super::*;
    use pengvin_runtime::mods::api::title::{self, Access, Mem};

    pub(super) static BASE: AtomicUsize = AtomicUsize::new(0);
    static VEHICLE: AtomicU64 = AtomicU64::new(u64::MAX);

    struct Reader;

    impl Mem for Reader {
        fn bytes(&self, at: usize, out: &mut [u8]) -> bool {
            pengvin_loader::title_read::read(at as u64, out)
        }
    }

    fn entity(at: u64, kind: u8) -> bool {
        (0x10000..1 << 47).contains(&at) && at & 3 == 0 && Reader.u8(at as usize + 0x30) == Some(kind)
    }

    fn seated(base: usize) -> Option<bool> {
        let player = Reader.u64(base + title::PLAYER_PED)?;
        if !entity(player, 3) { return None }
        let handle = Reader.u32(player as usize + 0x9c)?;
        let component = |column| title::component(&Reader, base, handle, column, Access::Checked).ok().flatten();
        let vehicle = |at| Reader.u64(at).is_some_and(|v| entity(v, 2));
        Some(component(0x47).is_some_and(|c| {
            Reader.u32(c + 0x10).is_some_and(|flags| flags & 0x20 != 0) && vehicle(c + 0x898)
        }) || component(0x46).is_some_and(|c| {
            Reader.u8(c + 0xdb2).is_some_and(|flags| flags & 1 != 0) && vehicle(c + 0xda0)
        }))
    }

    pub(super) fn in_vehicle() -> bool {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 { return false }
        let Some(frame) = Reader.u32(base + title::FRAME_NUMBER) else { return false };
        let last = VEHICLE.load(Ordering::Relaxed);
        if last >> 1 == u64::from(frame) {
            return last & 1 != 0;
        }
        let value = seated(base).unwrap_or(false);
        let state = u64::from(frame) << 1 | u64::from(value);
        let _ = VEHICLE.compare_exchange(last, state, Ordering::Relaxed, Ordering::Relaxed);
        value
    }
}

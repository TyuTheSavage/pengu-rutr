//! Sample a scripted flight on the clock used to prepare each view.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::script_hook::{Natives, axes};

use super::flight::{Area, Pose, flight_pose};

const EVALUATE_CALL: usize = 0x00C6_CAFB;
const EVALUATE_CALL_BYTES: [u8; 5] = [0xe8, 0xf0, 0x38, 0x2f, 0x00];
const EVALUATE: usize = 0x00F6_03F0;
const RESOLVE_SCRIPT_CAMERA: usize = 0x0585_5030;
const RESOLVE_SCRIPT_CAMERA_BYTES: [u8; 5] = [0xe9, 0xab, 0x59, 0x2e, 0xfc];
const MAX_POSE_AGE: Duration = Duration::from_millis(80);

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static RETIMED: AtomicU64 = AtomicU64::new(0);
static FLIGHT_VIEW: Mutex<Option<FlightView>> = Mutex::new(None);

struct FlightView {
    areas: Vec<Area>,
    started: Instant,
    moving_window: Range<f32>,
    script: ScriptPose,
}

struct ScriptPose {
    position: [u32; 4],
    heading: f32,
    pitch: f32,
    written: Instant,
}

/// # Safety
/// The title image has been verified and its code has yet to execute.
pub(crate) unsafe fn install(base: usize, bytes: &[u8]) -> anyhow::Result<()> {
    anyhow::ensure!(
        bytes.get(RESOLVE_SCRIPT_CAMERA..RESOLVE_SCRIPT_CAMERA + RESOLVE_SCRIPT_CAMERA_BYTES.len())
            == Some(&RESOLVE_SCRIPT_CAMERA_BYTES),
        "the script camera resolver has a different signature"
    );
    anyhow::ensure!(
        EVALUATE < bytes.len() && EVALUATE_CALL + EVALUATE_CALL_BYTES.len() <= bytes.len(),
        "the flight view is outside the image"
    );
    TITLE_BASE.store(base, Ordering::Release);
    // SAFETY: the checked title call passes a selector and destination transform using the Win64 ABI.
    unsafe {
        pengvin_loader::detour::call_site(
            base + EVALUATE_CALL,
            &EVALUATE_CALL_BYTES,
            evaluate as *const () as usize,
        )
    }?;
    INSTALLED.store(true, Ordering::Release);
    tracing::info!("camera flight: view-phase sampling installed at +{EVALUATE_CALL:#x}");
    Ok(())
}

pub(super) fn reset_count() {
    RETIMED.store(0, Ordering::Relaxed);
}

pub(super) fn retimed_count() -> u64 {
    RETIMED.load(Ordering::Relaxed)
}

pub(super) fn clear() {
    if !INSTALLED.load(Ordering::Acquire) {
        return;
    }
    *FLIGHT_VIEW
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

impl FlightView {
    fn sample(&self, now: Instant) -> Option<Pose> {
        let seconds = now.checked_duration_since(self.started)?.as_secs_f32();
        let age = now.saturating_duration_since(self.script.written);
        (self.moving_window.contains(&seconds) && age <= MAX_POSE_AGE)
            .then(|| flight_pose(&self.areas, seconds))
    }
}

/// Called on the script thread immediately after the title's position and rotation setters.
pub(super) fn record(
    n: &Natives<'_>,
    handle: i32,
    pose: &Pose,
    areas: &[Area],
    started: Instant,
    moving_window: Range<f32>,
) {
    if !INSTALLED.load(Ordering::Acquire) {
        return;
    }
    let base = TITLE_BASE.load(Ordering::Acquire);
    let elapsed = started.elapsed().as_secs_f32();
    if areas.is_empty()
        || !moving_window.contains(&elapsed)
        || !n.is_script_camera_rendering(handle)
    {
        clear();
        return;
    }
    let mut args = [0; 8];
    args[0] = u64::from(handle as u32);
    // SAFETY: the resolver signature is checked at startup and the handle belongs to this flight.
    let position = unsafe {
        pengvin_loader::title_read::call_win64_guarded(base + RESOLVE_SCRIPT_CAMERA, &args)
    }
    .ok()
    .and_then(|object| object.checked_add(0x50).filter(|_| object >= 0x10000))
    .and_then(|address| read_packed(address as usize));
    let Some(position) = position else {
        clear();
        return;
    };
    let written = Instant::now();
    let script = ScriptPose {
        position,
        heading: pose.heading,
        pitch: pose.pitch,
        written,
    };
    let mut view = FLIGHT_VIEW
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(view) = view.as_mut() {
        view.started = started;
        view.moving_window = moving_window;
        view.script = script;
    } else {
        *view = Some(FlightView {
            areas: areas.to_vec(),
            started,
            moving_window,
            script,
        });
    }
}

extern "win64" fn evaluate(selector: usize, output: usize) {
    let base = TITLE_BASE.load(Ordering::Acquire);
    // SAFETY: preserve the selector and stack transform arguments of the checked original call.
    let original: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(base + EVALUATE) };
    original(selector, output);

    let Ok(view) = FLIGHT_VIEW.try_lock() else {
        return;
    };
    let Some(view) = view.as_ref() else { return };
    let now = Instant::now();
    let Some(pose) = view.sample(now) else { return };
    let mut transform = [0; 64];
    if pengvin_loader::title_read::read(output as u64, &mut transform)
        && replace_transform(&mut transform, &view.script, &pose)
        && pengvin_loader::title_read::write(output, &transform)
    {
        RETIMED.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(
            seconds = now.saturating_duration_since(view.started).as_secs_f32(),
            at = ?pose.at,
            heading = pose.heading,
            pitch = pose.pitch,
            "camera flight: retimed view pose"
        );
    }
}

fn words(bytes: &[u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("four-byte word"))
    })
}

fn read_packed(address: usize) -> Option<[u32; 4]> {
    let mut bytes = [0; 16];
    pengvin_loader::title_read::read(address as u64, &mut bytes).then(|| words(&bytes))
}

fn packed_position([x, y, z]: [f32; 3]) -> Option<[u32; 4]> {
    let cells = [x, y].map(|v| (v / 32.0).trunc());
    if !z.is_finite()
        || !cells
            .iter()
            .all(|v| (f32::from(i16::MIN)..=f32::from(i16::MAX)).contains(v))
    {
        return None;
    }
    let cell_x = cells[0] as i16 as u16;
    let cell_y = cells[1] as i16 as u16;
    Some([
        (x - cells[0] * 32.0).to_bits(),
        (y - cells[1] * 32.0).to_bits(),
        z.to_bits(),
        u32::from(cell_x) | (u32::from(cell_y) << 16),
    ])
}

fn replace_transform(view: &mut [u8; 64], script: &ScriptPose, pose: &Pose) -> bool {
    if !pose.heading.is_finite() || !pose.pitch.is_finite() {
        return false;
    }
    let Some(position) = packed_position(pose.at) else {
        return false;
    };
    if words(view[48..].try_into().expect("packed translation")) != script.position {
        return false;
    }
    let [up, right, forward] = axes([script.pitch.to_radians(), 0.0, script.heading.to_radians()]);
    let [new_up, new_right, new_forward] =
        axes([pose.pitch.to_radians(), 0.0, pose.heading.to_radians()]);
    let old = [right, forward, up];
    let new = [new_right, new_forward, new_up];
    let mut rows = [[0.0; 3]; 3];
    let mut used = [false; 3];

    for (row, original) in rows.iter_mut().zip(view[..48].chunks_exact(16)) {
        let coordinates = words(original.try_into().expect("camera basis row")).map(f32::from_bits);
        let Some(index) = old.iter().position(|expected| {
            expected
                .iter()
                .zip(coordinates)
                .all(|(a, b)| (a - b).abs() < 0.002)
        }) else {
            return false;
        };
        if used[index] {
            return false;
        }
        used[index] = true;
        *row = new[index];
    }

    // Preserve the fourth word of each basis row. The title uses it separately from the three axes.
    for (row, target) in rows.into_iter().zip(view[..48].chunks_exact_mut(16)) {
        for (value, bytes) in row.into_iter().zip(target[..12].chunks_exact_mut(4)) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }
    for (value, bytes) in position.into_iter().zip(view[48..].chunks_exact_mut(4)) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    true
}

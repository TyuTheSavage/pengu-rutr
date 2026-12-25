//! Wasted Extender - native PengVIn mod (ABI v1).
//!
//! A GTA IV-style Wasted screen for players who like ragdoll physics: holds the
//! title's death camera and ragdoll open for 30 s, ramps slow motion from 0.30x
//! to 0.50x over 10 s and holds it for the full hold, follows the ragdoll with
//! a rubber-band orbit camera, keeps the giant WASTED title hidden for the
//! whole death sequence, and skips silently (pad A / Spacebar). Slow motion
//! only returns to 1.00x on Skip or when the hold ends.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use pengvin_mod::actions::{ActionId, KeyChord, PadChord};
use pengvin_mod::config::ConfigId;
use pengvin_mod::hooks::{HookCallback, Regs};
use pengvin_mod::input::{PAD_A, Pad, VK_DOWN, VK_LEFT, VK_RIGHT, VK_SPACE, VK_UP};
use pengvin_mod::overlay::Overlay;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

// ---- Title constants (build 1.0.2.1) --------------------------------------

/// RVA of the `GET_GAME_TIMER_NON_SCALED_CLIPPED` native handler.
const TIMER_RVA: usize = 0x03E8_57D0;

/// First 12 bytes of that handler (four whole instructions, no branches):
///   push rsi; sub rsp,20h; cmp dword ptr [rcx+10h], 0; mov rsi, rcx
/// The `js` at +12 stays in place and is resumed by the host trampoline.
const TIMER_PROLOGUE: [u8; 12] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xCE,
];

/// RVA of `_EVENTS_UI_NOTIFY_FIELD_CHANGED`, the native the end-screen script
/// calls after writing its `_gameOverAnimationType` field.
const UI_NOTIFY_RVA: usize = 0x044C_C9A0;

/// First 13 bytes of that handler (whole instructions, before its `js`):
///   push rsi; push rdi; sub rsp,28h; cmp dword ptr [rcx+10h], 0; mov rsi, rcx
const UI_NOTIFY_PROLOGUE: [u8; 13] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xCE,
];

// End-screen UI animation hashes (joaat of the keys in wasted_busted_failed).
const ANIM_SHOW_DEFAULT: u32 = 0x3818_AD80;
const ANIM_HIDE_DEFAULT: u32 = 0x8FCD_5D4D;
const ANIM_OVER_FADE_WASTED: u32 = 0x77D3_F706;
const ANIM_OVER_FADE_BUSTED: u32 = 0xFB70_299E;
const ANIM_OVER_FADE_FAILED: u32 = 0xD610_56D2;

const H_PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
const H_IS_PED_DEAD_OR_DYING: u64 = 0x7736_AFC7_CCE8_2124;
const H_GET_ENTITY_HEALTH: u64 = 0x158C_3F08_7DC9_7878;
const H_GET_GAME_TIMER: u64 = 0xDEFC_528D_B7C4_73AB;
const H_GET_PLAYER_DEATH_TYPE: u64 = 0x16DB_948F_0876_43BE;
const H_SET_TIME_SCALE: u64 = 0xAF7A_B7A9_697D_509F;

// Follow camera: a third-person script camera that orbits the ragdoll's pelvis
// in world space. The camera is NOT attached with relative offsets; its
// position and aim are recomputed from the live skeleton bone every tick.
const H_GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9; // fallback if bone query fails
// The title's skeleton is named, not GTA V-indexed: GET_PED_BONE_COORDS and
// POINT_CAM_AT_PED_BONE take the joaat32 of a lowercase SKEL_* name
// ("skel_pelvis" = 0x8133DE19, verified live in the title).
const H_GET_PED_BONE_COORDS: u64 = 0xBF17_94B1_E83F_8039;
const H_POINT_CAM_AT_PED_BONE: u64 = 0x631C_84D8_5C0A_271F;
const H_GET_ENTITY_HEADING: u64 = 0x91D0_AAF8_3DCF_226A;
const H_GET_GAMEPLAY_CAM_COORD: u64 = 0xF467_A691_A6AC_DFDF;
const H_GET_GAMEPLAY_CAM_FOV: u64 = 0x3113_91AF_0956_91A5;
const H_CREATE_CAMERA: u64 = 0x15B9_93B9_A832_0786;
const H_SET_CAM_COORD: u64 = 0x611B_6219_0611_82BE;
const H_SET_CAM_FOV: u64 = 0x7726_2BD6_D899_91A6;
const H_POINT_CAM_AT_COORD: u64 = 0xE3C5_BF3D_6B74_C6CB;
const H_SET_CAM_ACTIVE: u64 = 0x9EC7_FF37_78D6_A435;
const H_RENDER_SCRIPT_CAMS: u64 = 0x1B6B_D1B0_CCD7_EE98;
const H_DESTROY_CAM: u64 = 0x2802_AEBA_B198_1F49;
const H_IS_CAM_ACTIVE: u64 = 0xE7EF_4719_9C10_3381;
const H_IS_CAM_RENDERING: u64 = 0x3AC9_2C60_BBEA_0759;
const H_IS_GAMEPLAY_CAM_RENDERING: u64 = 0xB7CB_1BED_799F_158E;
const H_IS_INTERPOLATING_TO_SCRIPT_CAMS: u64 = 0x82BE_AB87_BC54_62A5;
const H_GET_FINAL_RENDERED_CAM_COORD: u64 = 0x13D4_BE90_ACAD_1FDA;
const DEFAULT_SCRIPTED_CAMERA: u32 = 0x0192_86A9;
/// Global byte the title's script-camera creation checks (0 in normal play;
/// the benchmark flight bypasses the same check). Set for the create call only.
const CREATE_ALLOWED_RVA: usize = 0x0AB7_F998;

// Camera handlers on the title's native table, hooked so the death flow's
// camera transitions cannot take the frame away from our follow camera.
const CAM_SET_CAM_ACTIVE_RVA: usize = 0x03CD_64A0;
const CAM_RENDER_SCRIPT_CAMS_RVA: usize = 0x03CD_5EE0;
const CAM_SET_CAM_ACTIVE_WITH_INTERP_RVA: usize = 0x03CD_6440;
const CAM_STOP_RENDERING_CATCH_UP_RVA: usize = 0x03CD_9430;

/// Title skeleton names (joaat32 of the lowercase name) used for both the
/// world-space camera position and the aim. Pelvis first, then spine root and
/// spine 3; entity coordinates are only a fallback if no bone resolves.
const BONE_SKEL_PELVIS: u32 = 0x8133_DE19; // joaat("skel_pelvis")
const BONE_SKEL_SPINE_ROOT: u32 = 0x9E0F_B7AF; // joaat("skel_spine_root")
const BONE_SKEL_SPINE3: u32 = 0x2B3F_A955; // joaat("skel_spine3")
/// A resolved bone must sit within this distance of the ped's entity position;
/// a hash that maps to another skeleton (or nowhere) must not steer the camera.
const CAM_BONE_NEAR_MAX: f32 = 3.0;
/// Upward aim offset used only by the entity-coordinate fallback; bone aiming
/// uses `POINT_CAM_AT_PED_BONE` with a zero offset.
const CAM_FALLBACK_AIM_Z: f32 = 0.7;

// Manual orbit while the follow camera is active. The orbit is a slow spring
// (rubber band): input pulls the view away gently and releasing eases it back
// to the default framing with the ragdoll centered.
const CAM_YAW_LIMIT: f32 = 1.05; // hard clamp, ~60 degrees either way
const CAM_PITCH_LIMIT: f32 = 0.45; // hard clamp, ~26 degrees up/down
const CAM_YAW_TARGET: f32 = 0.72; // equilibrium at full stick, ~41 degrees
const CAM_PITCH_TARGET: f32 = 0.32; // equilibrium at full stick, ~18 degrees
// Pulling away is damped against tension, like stretching a rubber band;
// releasing snaps back hard and quickly.
const CAM_INPUT_K: f32 = 5.0;
const CAM_INPUT_C: f32 = 5.0;
const CAM_RELEASE_K: f32 = 55.0;
const CAM_RELEASE_C: f32 = 12.0;
// Bone follow is intentionally 1:1: every tick reads the live bone's world
// position and writes SET_CAM_COORD + POINT_CAM_AT_PED_BONE directly. There is
// no positional or target interpolation/damping on the bone path, so high-speed
// momentum cannot outrun the camera. Only the manual-orbit input spring below
// is damped for feel.
//
// The entity-coordinate fallback keeps the old downward-only vertical guard:
// the title re-seats a dead ped upward a few seconds after death, and the
// fallback anchor must not snap up with it.
const CAM_FOLLOW_TAU: f32 = 0.14;
const CAM_FOLLOW_Z_TAU: f32 = 0.55;
const CAM_FOLLOW_Z_MAX_SPEED: f32 = 1.0; // m/s
const CAM_DEADZONE: f32 = 0.18;
const CAM_MOUSE_IMPULSE: f32 = 0.010; // rad/s per mouse pixel

/// Added to the title timer when releasing the death flow, so the vanilla
/// fade/respawn timers complete immediately.
const BOOST_MS: u32 = 30_000;
/// How long the boosted timer is kept before falling back to normal.
const BOOST_HOLD_MS: u64 = 3_000;

const MODE_IDLE: u32 = 0;
const MODE_GRACE: u32 = 1;
const MODE_EXTEND: u32 = 2;
const MODE_SKIP_FADE: u32 = 3;
const MODE_BOOST: u32 = 4;
const MODE_FADE_IN: u32 = 5;

/// If the end-screen UI never notifies its animation field, start holding the
/// timer anyway after this long so the death is still extended.
const HOLD_FALLBACK_MS: u64 = 7_000;

fn is_animation_hash(value: u32) -> bool {
    matches!(
        value,
        ANIM_SHOW_DEFAULT | ANIM_OVER_FADE_WASTED | ANIM_OVER_FADE_BUSTED | ANIM_OVER_FADE_FAILED
    )
}

/// Host hook gate: zero lets the title bypass the hook callbacks after unload.
static HOOK_GATE: AtomicU64 = AtomicU64::new(1);
static CLOCK: OnceLock<Instant> = OnceLock::new();

thread_local! {
    /// Native-call context captured before the timer handler; the result cell
    /// (not rax) is what the script VM reads back from a native handler.
    static TIMER_CTX: Cell<u64> = const { Cell::new(0) };
}

fn now_ms() -> u64 {
    CLOCK
        .get()
        .map_or(0, |start| start.elapsed().as_millis() as u64)
}

// ---- Guarded title-memory access ------------------------------------------
//
// Hook callbacks run against title memory that can be unmapped or recycled
// between deaths. Every read and write goes through the host's guarded memory
// API instead of raw pointer dereferences, and addresses are validated first.

fn mem_read<const N: usize>(host: &Host, addr: usize) -> Option<[u8; N]> {
    if addr < 0x1_0000 {
        return None;
    }
    let mut buf = [0u8; N];
    host.memory().read(addr, &mut buf).then_some(buf)
}

fn mem_write(host: &Host, addr: usize, bytes: &[u8]) -> bool {
    if addr < 0x1_0000 {
        return false;
    }
    // SAFETY: callers only rewrite validated script-context argument/result
    // cells and captured end-screen UI fields, preserving the title's state.
    unsafe { host.memory().write(addr, bytes) }
}

fn mem_read_u32(host: &Host, addr: usize) -> Option<u32> {
    mem_read::<4>(host, addr).map(u32::from_le_bytes)
}

fn mem_read_i32(host: &Host, addr: usize) -> Option<i32> {
    mem_read::<4>(host, addr).map(i32::from_le_bytes)
}

fn mem_read_u64(host: &Host, addr: usize) -> Option<u64> {
    mem_read::<8>(host, addr).map(u64::from_le_bytes)
}

fn mem_write_u8(host: &Host, addr: usize, value: u8) -> bool {
    mem_write(host, addr, &[value])
}

fn mem_write_u32(host: &Host, addr: usize, value: u32) -> bool {
    mem_write(host, addr, &value.to_le_bytes())
}

fn mem_write_u64(host: &Host, addr: usize, value: u64) -> bool {
    mem_write(host, addr, &value.to_le_bytes())
}

/// A script-native call context read through the host's guarded memory API.
/// `args`/`results` are title addresses, not raw pointers.
#[derive(Clone, Copy)]
struct ScriptCall {
    args: usize,
    argc: i32,
    results: usize,
}

fn script_call_at(host: &Host, ctx: usize) -> Option<ScriptCall> {
    if ctx < 0x1_0000 {
        return None;
    }
    let argc = mem_read_i32(host, ctx.checked_add(0x10)?)?;
    if argc < 0 {
        return None;
    }
    let args = usize::try_from(mem_read_u64(host, ctx)?).ok()?;
    let results = usize::try_from(mem_read_u64(host, ctx.checked_add(8)?)?).ok()?;
    Some(ScriptCall {
        args,
        argc,
        results,
    })
}

fn script_call(host: &Host, regs: &Regs) -> Option<ScriptCall> {
    script_call_at(host, usize::try_from(regs.rcx).ok()?)
}

impl ScriptCall {
    fn arg(&self, host: &Host, index: i32) -> Option<u64> {
        if index < 0 || index >= self.argc {
            return None;
        }
        let addr = self.args.checked_add((index as usize).checked_mul(8)?)?;
        mem_read_u64(host, addr)
    }

    fn set_arg(&self, host: &Host, index: i32, value: u64) -> bool {
        if index < 0 || index >= self.argc {
            return false;
        }
        (index as usize)
            .checked_mul(8)
            .and_then(|offset| self.args.checked_add(offset))
            .is_some_and(|addr| mem_write_u64(host, addr, value))
    }

    fn result(&self, host: &Host, index: i32) -> Option<u64> {
        if index < 0 || self.results < 0x1_0000 {
            return None;
        }
        let addr = self.results.checked_add((index as usize).checked_mul(8)?)?;
        mem_read_u64(host, addr)
    }

    fn set_result(&self, host: &Host, index: i32, value: u64) -> bool {
        if index < 0 || self.results < 0x1_0000 {
            return false;
        }
        (index as usize)
            .checked_mul(8)
            .and_then(|offset| self.results.checked_add(offset))
            .is_some_and(|addr| mem_write_u64(host, addr, value))
    }
}

/// Slow-motion time scale at `elapsed` ms into the extension: ramps from
/// `start` to `held` over `taper_ms`, then stays at `held` for the rest of the
/// hold. Only Skip (or the end of the hold) returns the title to 1.00x.
fn taper_scale(start: f32, held: f32, elapsed: u64, taper_ms: u64) -> f32 {
    if taper_ms == 0 || elapsed >= taper_ms {
        held
    } else {
        let t = (elapsed as f32 / taper_ms as f32).clamp(0.0, 1.0);
        start + (held - start) * t
    }
}

/// The slowed title timer while holding the death flow.
fn held_timer(anchor_t: u32, anchor_real: u64, now: u64, percent: u64) -> u32 {
    let elapsed = now.saturating_sub(anchor_real);
    let adv = elapsed.saturating_mul(percent) / 100;
    anchor_t.wrapping_add(adv as u32)
}

fn behind_player(heading: f32) -> [f32; 3] {
    // The native heading is in radians, from +Y towards -X.
    let (sin, cos) = heading.sin_cos();
    [sin * 4.2, -cos * 4.2, 2.0]
}

/// Offset from the target for an orbit radius/elevation/yaw (radians).
fn orbit_offset(radius: f32, yaw: f32, pitch: f32) -> [f32; 3] {
    let horizontal = radius * pitch.cos();
    [
        horizontal * yaw.cos(),
        horizontal * yaw.sin(),
        radius * pitch.sin(),
    ]
}

/// One step of a damped spring (rubber band) toward `target`.
fn spring_step(pos: f32, vel: f32, target: f32, dt: f32, k: f32, c: f32) -> (f32, f32) {
    let accel = (target - pos) * k - vel * c;
    let next_vel = (vel + accel * dt).clamp(-8.0, 8.0);
    let next_pos = pos + next_vel * dt;
    (next_pos, next_vel)
}

/// Length of the whole, position-independent instructions at a native handler's
/// entry covering at least five bytes (enough for a rel32 jump), or None when
/// the first instruction is not one of the forms the title's handlers use.
fn native_prologue_len(code: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < 5 {
        let b = code.get(i..)?;
        let n = match b {
            [0x50..=0x57, ..] => 1,
            [0x41, 0x50..=0x57, ..] => 2,
            [0x48, 0x83, 0xEC, _, ..] => 4,
            [0x48, 0x81, 0xEC, _, _, _, _, ..] => 7,
            [0x48 | 0x49 | 0x4C | 0x4D, 0x89 | 0x8B, m, ..] if m >> 6 == 3 => 3,
            [0x48 | 0x4C, 0x89, m, 0x24, _, ..] if m >> 6 == 1 && m & 7 == 4 => 5,
            [0x83, 0x79, 0x10, 0x00, ..] => 4,
            _ => return None,
        };
        i += n;
    }
    Some(i)
}

/// Packs a GTA VI vector3 into the two Win64 cells its natives use.
fn pack_vec(v: [f32; 3]) -> [u64; 2] {
    let x = u64::from(v[0].to_bits());
    let y = u64::from(v[1].to_bits());
    let z = u64::from(v[2].to_bits());
    [x | (y << 32), z]
}

fn unpack_vec(r: [u64; 2]) -> [f32; 3] {
    [
        f32::from_bits(r[0] as u32),
        f32::from_bits((r[0] >> 32) as u32),
        f32::from_bits(r[1] as u32),
    ]
}

/// True for a finite world position that is not the all-zero "bone not found"
/// result some natives return for an invalid ped/bone pair.
fn valid_world_position(v: [f32; 3]) -> bool {
    v[0].is_finite()
        && v[1].is_finite()
        && v[2].is_finite()
        && (v[0].abs() > 0.001 || v[1].abs() > 0.001 || v[2].abs() > 0.001)
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// A bone resolved through the title's named skeleton lookup.
#[derive(Clone, Copy)]
struct CamBone {
    hash: u32,
    label: &'static str,
}

/// The camera's follow target for the current tick: a live skeleton bone when
/// one resolves, otherwise raw entity coordinates for the guarded fallback.
struct CameraAnchor {
    pos: [f32; 3],
    bone: Option<CamBone>,
    entity: Option<[f32; 3]>,
}

unsafe fn n_call<const N: usize>(host: &Host, hash: u64, args: &[u64]) -> Option<[u64; N]> {
    // SAFETY: caller is on the script tick thread and passes native-correct cells.
    unsafe { host.natives().call::<N>(hash, args) }
}

#[derive(Clone, Copy, Default)]
struct ConfigIds {
    enabled: ConfigId,
    hold_ms: ConfigId,
    grace_ms: ConfigId,
    timer_percent: ConfigId,
    slowmo_start: ConfigId,
    slowmo_end: ConfigId,
    taper_ms: ConfigId,
    skip_fade_ms: ConfigId,
    fade_in_ms: ConfigId,
}

struct WastedExtender {
    host: Host,
    config_ids: OnceLock<ConfigIds>,
    action_id: OnceLock<ActionId>,

    // Live settings (mirrored from the host config).
    enabled: AtomicBool,
    hold_ms: AtomicU64,
    grace_ms: AtomicU64,
    timer_percent: AtomicU64,
    slowmo_start_bits: AtomicU64,
    slowmo_end_bits: AtomicU64,
    taper_ms: AtomicU64,
    skip_fade_ms: AtomicU64,
    fade_in_ms: AtomicU64,

    // Death / extension state machine.
    mode: AtomicU32,
    skip_requested: AtomicBool,
    extend_start: AtomicU64,
    hold_started: AtomicBool,
    hold_requested: AtomicBool,
    anchor_timer: AtomicU32,
    anchor_real: AtomicU64,
    boost_until: AtomicU64,
    fade_start: AtomicU64,
    after_skip: AtomicBool,
    taper_logged: AtomicBool,
    alive: AtomicBool,
    dead_since: AtomicU64,

    // Camera follow (script camera in a world-space orbit around the ragdoll's
    // live pelvis/spine-root bone; never attached with relative offsets).
    cam_handle: AtomicU32,
    cam_active: AtomicBool,
    cam_fail_logged: AtomicBool,
    cam_next_try_at: AtomicU64,
    cam_tries: AtomicU32,
    cam_base_yaw_bits: AtomicU64,
    cam_base_pitch_bits: AtomicU64,
    cam_radius_bits: AtomicU64,
    cam_user_yaw_bits: AtomicU64,
    cam_user_pitch_bits: AtomicU64,
    cam_yaw_vel_bits: AtomicU64,
    cam_pitch_vel_bits: AtomicU64,
    // Entity-coordinate fallback anchor (only used when no skeleton bone resolves).
    cam_anchor_x_bits: AtomicU64,
    cam_anchor_y_bits: AtomicU64,
    cam_anchor_z_bits: AtomicU64,
    cam_bone_fallback_logged: AtomicBool,
    cam_pad_x_bits: AtomicU64,
    cam_pad_y_bits: AtomicU64,
    cam_pad_slot: AtomicU32,
    cam_key_x: AtomicI32,
    cam_key_y: AtomicI32,
    cam_mouse_dx: AtomicI64,
    cam_mouse_dy: AtomicI64,
    cam_last_update: AtomicU64,
    cam_updates: AtomicU32,
    // Camera takeover/hook diagnostics.
    cam_hook_logs: AtomicU32,
    cam_prev_state: AtomicU32,
    cam_prev_final_x_bits: AtomicU64,
    cam_prev_final_y_bits: AtomicU64,
    cam_prev_final_z_bits: AtomicU64,
    // Previous camera anchor (live bone position) for jump diagnostics.
    cam_prev_ped_x_bits: AtomicU64,
    cam_prev_ped_y_bits: AtomicU64,
    cam_prev_ped_z_bits: AtomicU64,

    // End-screen UI hide (giant WASTED title).
    ui_field: AtomicU64,
    ui_shown_at: AtomicU64,
    ui_hidden: AtomicBool,
    ui_late_logged: AtomicBool,
    ui_wait_logged: AtomicBool,
    ui_field_logged: AtomicBool,
}

impl WastedExtender {
    fn log(&self, msg: &str) {
        self.host.log(LogLevel::Info, msg);
    }

    fn slowmo_start(&self) -> f32 {
        f32::from_bits(self.slowmo_start_bits.load(Ordering::Acquire) as u32)
    }

    fn slowmo_end(&self) -> f32 {
        f32::from_bits(self.slowmo_end_bits.load(Ordering::Acquire) as u32)
    }

    fn set_time_scale(&self, scale: f32) {
        // SAFETY: called from the script tick thread.
        let _ = unsafe {
            self.host
                .natives()
                .call_void(H_SET_TIME_SCALE, &[u64::from(scale.to_bits())])
        };
    }

    fn set_mode(&self, mode: u32) {
        self.mode.store(mode, Ordering::Release);
    }

    fn player_ped(&self) -> Option<[u64; 2]> {
        // SAFETY: called from the script tick thread.
        unsafe { self.host.natives().call::<2>(H_PLAYER_PED_ID, &[]) }
            .filter(|p| p[0] != 0 || p[1] != 0)
    }

    fn player_dead(&self) -> bool {
        let Some(ped) = self.player_ped() else {
            return false;
        };
        let args = [ped[0], ped[1]];
        // SAFETY: called from the script tick thread.
        let dying = unsafe {
            self.host
                .natives()
                .call::<1>(H_IS_PED_DEAD_OR_DYING, &[ped[0], ped[1], 1])
        }
        .is_some_and(|r| (r[0] & 0xFF) != 0);
        if dying {
            return true;
        }
        // Some Wasted frames keep the ped entity around with zero health before
        // IS_PED_DEAD_OR_DYING flips; mirror the old extender's fallback.
        unsafe { self.host.natives().call::<1>(H_GET_ENTITY_HEALTH, &args) }
            .is_some_and(|r| (r[0] as i64 as i32) <= 0)
    }

    fn game_timer(&self) -> u32 {
        // SAFETY: called from the script tick thread; the hook passes the real
        // timer through while mode != EXTEND/SKIP_FADE/BOOST.
        unsafe { self.host.natives().call::<1>(H_GET_GAME_TIMER, &[]) }.map_or(0, |r| r[0] as u32)
    }

    fn death_type(&self) -> u32 {
        // SAFETY: called from the script tick thread.
        unsafe { self.host.natives().call::<1>(H_GET_PLAYER_DEATH_TYPE, &[]) }
            .map_or(u32::MAX, |r| r[0] as u32)
    }

    // ---- Follow camera -----------------------------------------------------

    fn entity_coords(&self, ped: [u64; 2]) -> Option<[f32; 3]> {
        // SAFETY: called from the script tick thread.
        let r = unsafe {
            self.host
                .natives()
                .call::<2>(H_GET_ENTITY_COORDS, &[ped[0], ped[1], 1])
        }?;
        let v = unpack_vec(r);
        valid_world_position(v).then_some(v)
    }

    /// World-space position of a named title skeleton bone via
    /// GET_PED_BONE_COORDS(ped, joaat("skel_*"), <<0,0,0>>).
    fn ped_bone_coords(&self, ped: [u64; 2], name_hash: u32) -> Option<[f32; 3]> {
        let zero = pack_vec([0.0, 0.0, 0.0]);
        // SAFETY: called from the script tick thread; cells match
        // GET_PED_BONE_COORDS(Entity, int, Vector3) -> Vector3.
        let r = unsafe {
            self.host.natives().call::<2>(
                H_GET_PED_BONE_COORDS,
                &[ped[0], ped[1], u64::from(name_hash), zero[0], zero[1]],
            )
        }?;
        let v = unpack_vec(r);
        valid_world_position(v).then_some(v)
    }

    /// Camera anchor for the current tick: resolve a title skeleton bone by its
    /// actual SKEL_* name hash (pelvis, then spine root, then spine 3) and verify
    /// it sits near the ped. Entity coordinates are used only if every bone fails,
    /// and that fallback is logged rather than silent.
    fn camera_anchor(&self, ped: [u64; 2]) -> Option<CameraAnchor> {
        let entity = self.entity_coords(ped);
        for (name_hash, label) in [
            (BONE_SKEL_PELVIS, "skel_pelvis"),
            (BONE_SKEL_SPINE_ROOT, "skel_spine_root"),
            (BONE_SKEL_SPINE3, "skel_spine3"),
        ] {
            let Some(pos) = self.ped_bone_coords(ped, name_hash) else {
                continue;
            };
            let near = entity.is_none_or(|e| dist2(pos, e) < CAM_BONE_NEAR_MAX * CAM_BONE_NEAR_MAX);
            if near {
                return Some(CameraAnchor {
                    pos,
                    bone: Some(CamBone {
                        hash: name_hash,
                        label,
                    }),
                    entity,
                });
            }
        }
        let entity = entity?;
        if !self.cam_bone_fallback_logged.swap(true, Ordering::AcqRel) {
            self.log(
                "camera: title skeleton bone lookup failed (skel_pelvis/skel_spine_root/skel_spine3); falling back to guarded entity follow",
            );
        }
        Some(CameraAnchor {
            pos: entity,
            bone: None,
            entity: Some(entity),
        })
    }

    fn store_fallback_anchor(&self, pos: [f32; 3]) {
        self.cam_anchor_x_bits
            .store(u64::from(pos[0].to_bits()), Ordering::Release);
        self.cam_anchor_y_bits
            .store(u64::from(pos[1].to_bits()), Ordering::Release);
        self.cam_anchor_z_bits
            .store(u64::from(pos[2].to_bits()), Ordering::Release);
    }

    /// Aim at the live bone via POINT_CAM_AT_PED_BONE; the guarded entity
    /// fallback aims at its anchor instead.
    fn aim_camera(&self, cam: u32, ped: [u64; 2], bone: Option<CamBone>, anchor: [f32; 3]) {
        // SAFETY: called from the script tick thread with our live camera handle;
        // cells match POINT_CAM_AT_PED_BONE(i32, h, i32, Vector3, BOOL) -> void.
        unsafe {
            let n = self.host.natives();
            match bone {
                Some(bone) => {
                    n.call_void(
                        H_POINT_CAM_AT_PED_BONE,
                        &[
                            u64::from(cam),
                            ped[0],
                            ped[1],
                            u64::from(bone.hash),
                            0,
                            0,
                            1,
                        ],
                    );
                }
                None => {
                    let target = pack_vec([anchor[0], anchor[1], anchor[2] + CAM_FALLBACK_AIM_Z]);
                    n.call_void(
                        H_POINT_CAM_AT_COORD,
                        &[u64::from(cam), target[0], target[1]],
                    );
                }
            }
        }
    }

    fn gameplay_cam_coord(&self) -> Option<[f32; 3]> {
        // SAFETY: called from the script tick thread.
        let r = unsafe { self.host.natives().call::<2>(H_GET_GAMEPLAY_CAM_COORD, &[]) }?;
        let v = unpack_vec(r);
        (v[0].is_finite() && v[1].is_finite() && v[2].is_finite()).then_some(v)
    }

    fn gameplay_cam_fov(&self) -> Option<f32> {
        // SAFETY: called from the script tick thread.
        let r = unsafe { self.host.natives().call::<1>(H_GET_GAMEPLAY_CAM_FOV, &[]) }?;
        let f = f32::from_bits(r[0] as u32);
        (f.is_finite() && (20.0..=100.0).contains(&f)).then_some(f)
    }

    /// Creates an inactive script camera. The title refuses script-camera
    /// creation unless its global "create allowed" byte is 1; flip it for the
    /// call and restore it immediately after.
    fn create_script_camera(&self) -> Option<u32> {
        let allow_addr = self.host.title_base().wrapping_add(CREATE_ALLOWED_RVA);
        let mut allow = [0u8; 1];
        let readable = self.host.memory().read(allow_addr, &mut allow);
        let changed =
            readable && allow[0] == 0 && unsafe { self.host.memory().write(allow_addr, &[1]) };
        // SAFETY: called from the script tick thread.
        let created = unsafe {
            self.host
                .natives()
                .call::<1>(H_CREATE_CAMERA, &[u64::from(DEFAULT_SCRIPTED_CAMERA), 0])
        };
        if changed {
            // SAFETY: restore the original byte read above.
            unsafe { self.host.memory().write(allow_addr, &allow) };
        }
        match created {
            Some(cam_r) if cam_r[0] as u32 != 0 => Some(cam_r[0] as u32),
            Some(_) => {
                if !self.cam_fail_logged.swap(true, Ordering::AcqRel) {
                    self.log("camera: CREATE_CAMERA returned 0; retrying");
                }
                None
            }
            None => {
                if !self.cam_fail_logged.swap(true, Ordering::AcqRel) {
                    self.log(&format!(
                        "camera: CREATE_CAMERA failed (allow readable={readable}, value={}, changed={changed}); retrying",
                        allow[0]
                    ));
                }
                None
            }
        }
    }

    fn camera_start(&self) {
        if self.cam_active.load(Ordering::Acquire) {
            return;
        }
        let now = now_ms();
        if now < self.cam_next_try_at.load(Ordering::Acquire) {
            return;
        }
        let tries = self.cam_tries.fetch_add(1, Ordering::AcqRel);
        if tries >= 12 {
            if !self.cam_fail_logged.swap(true, Ordering::AcqRel) {
                self.log(
                    "camera: giving up on the follow camera after repeated CREATE_CAMERA failures",
                );
            }
            return;
        }
        let Some(ped) = self.player_ped() else { return };
        // Resolve the title's skeleton by name hash; entity coordinates are the
        // logged, guarded fallback when no bone answers.
        let Some(anchor) = self.camera_anchor(ped) else {
            return;
        };
        let follow_pos = anchor.pos;
        let bone = anchor.bone;
        let mut offset = self
            .gameplay_cam_coord()
            .map(|c| {
                [
                    c[0] - follow_pos[0],
                    c[1] - follow_pos[1],
                    c[2] - follow_pos[2],
                ]
            })
            .unwrap_or([f32::NAN; 3]);
        let horiz = (offset[0] * offset[0] + offset[1] * offset[1]).sqrt();
        if !horiz.is_finite() || !(1.0..=12.0).contains(&horiz) {
            // Fall back to a camera a little behind and above the player.
            let heading = unsafe {
                self.host
                    .natives()
                    .call::<1>(H_GET_ENTITY_HEADING, &[ped[0], ped[1]])
            }
            .map_or(0.0, |r| f32::from_bits(r[0] as u32));
            offset = behind_player(heading);
        }
        if !offset[2].is_finite() || !(0.3..=8.0).contains(&offset[2]) {
            offset[2] = 1.9;
        }
        let horiz = (offset[0] * offset[0] + offset[1] * offset[1])
            .sqrt()
            .max(0.1);
        let radius = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2])
            .sqrt()
            .clamp(2.0, 10.0);
        let base_yaw = offset[1].atan2(offset[0]);
        let base_pitch = offset[2].atan2(horiz).clamp(0.08, 1.10);
        let fov = self.gameplay_cam_fov().unwrap_or(55.0);
        let Some(cam) = self.create_script_camera() else {
            self.cam_next_try_at
                .store(now_ms().saturating_add(1_200), Ordering::Release);
            if !self.cam_fail_logged.swap(true, Ordering::AcqRel) {
                self.log(&format!(
                    "camera: could not create the follow camera on attempt {}; retrying",
                    tries + 1
                ));
            }
            return;
        };
        let now = now_ms();
        self.cam_handle.store(cam, Ordering::Release);
        self.cam_updates.store(0, Ordering::Release);
        self.cam_base_yaw_bits
            .store(u64::from(base_yaw.to_bits()), Ordering::Release);
        self.cam_base_pitch_bits
            .store(u64::from(base_pitch.to_bits()), Ordering::Release);
        self.cam_radius_bits
            .store(u64::from(radius.to_bits()), Ordering::Release);
        self.cam_user_yaw_bits
            .store(u64::from(0.0f32.to_bits()), Ordering::Release);
        self.cam_user_pitch_bits
            .store(u64::from(0.0f32.to_bits()), Ordering::Release);
        self.cam_yaw_vel_bits
            .store(u64::from(0.0f32.to_bits()), Ordering::Release);
        self.cam_pitch_vel_bits
            .store(u64::from(0.0f32.to_bits()), Ordering::Release);
        self.store_fallback_anchor(follow_pos);
        self.cam_pad_x_bits.store(0, Ordering::Release);
        self.cam_pad_y_bits.store(0, Ordering::Release);
        self.cam_pad_slot.store(u32::MAX, Ordering::Release);
        self.cam_key_x.store(0, Ordering::Release);
        self.cam_key_y.store(0, Ordering::Release);
        self.cam_mouse_dx.store(0, Ordering::Release);
        self.cam_mouse_dy.store(0, Ordering::Release);
        self.cam_last_update.store(now, Ordering::Release);
        self.cam_prev_state.store(0, Ordering::Release);
        self.cam_prev_final_x_bits
            .store(u64::from(f32::NAN.to_bits()), Ordering::Release);
        self.cam_prev_final_y_bits
            .store(u64::from(f32::NAN.to_bits()), Ordering::Release);
        self.cam_prev_final_z_bits
            .store(u64::from(f32::NAN.to_bits()), Ordering::Release);
        self.cam_prev_ped_x_bits
            .store(u64::from(follow_pos[0].to_bits()), Ordering::Release);
        self.cam_prev_ped_y_bits
            .store(u64::from(follow_pos[1].to_bits()), Ordering::Release);
        self.cam_prev_ped_z_bits
            .store(u64::from(follow_pos[2].to_bits()), Ordering::Release);
        // Camera position is the follow anchor plus a world-space orbit offset;
        // the aim is the live bone itself. No relative attach, so a spinning
        // ragdoll cannot whip the camera around.
        let off = orbit_offset(radius, base_yaw, base_pitch);
        let pos = pack_vec([
            follow_pos[0] + off[0],
            follow_pos[1] + off[1],
            follow_pos[2] + off[2],
        ]);
        // SAFETY: all calls run on the script tick thread; cam is a fresh script camera handle.
        unsafe {
            let n = self.host.natives();
            n.call_void(H_SET_CAM_FOV, &[u64::from(cam), u64::from(fov.to_bits())]);
            n.call_void(H_SET_CAM_COORD, &[u64::from(cam), pos[0], pos[1], 1]);
        }
        self.aim_camera(cam, ped, bone, follow_pos);
        // SAFETY: same tick thread; activate and render the camera we just posed.
        unsafe {
            let n = self.host.natives();
            n.call_void(H_SET_CAM_ACTIVE, &[u64::from(cam), 1]);
            n.call_void(H_RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0]);
        }
        self.cam_active.store(true, Ordering::Release);
        let follow_desc = match bone {
            Some(bone) => format!("{} ({:#010x})", bone.label, bone.hash),
            None => "entity fallback (guarded)".to_owned(),
        };
        self.log(&format!(
            "camera: following {follow_desc} (cam={cam}, radius={radius:.2}, yaw={:.0} deg, pitch={:.0} deg, fov={fov:.0}); world-space offset, direct per-tick bone tracking, right stick/mouse/arrows orbit, auto-recenter",
            base_yaw.to_degrees(),
            base_pitch.to_degrees()
        ));
    }

    fn camera_update(&self) {
        if !self.cam_active.load(Ordering::Acquire) {
            return;
        }
        let cam = self.cam_handle.load(Ordering::Acquire);
        if cam == 0 {
            return;
        }
        let Some(ped) = self.player_ped() else { return };
        // Resolve the live skeleton bone every tick. On the bone path this is
        // the only follow position used below: no smoothing, no lag, no cache.
        let Some(anchor) = self.camera_anchor(ped) else {
            return;
        };
        let now = now_ms();
        let last = self.cam_last_update.swap(now, Ordering::AcqRel);
        let dt = if last == 0 || now < last {
            0.0
        } else {
            ((now - last) as f32 / 1000.0).clamp(0.0, 0.1)
        };

        // Bone path: 1:1 with the live skeleton position. Entity fallback:
        // keep the old horizontal follow and downward-only vertical guard so an
        // upward re-seat of the dead ped cannot snap the fallback camera up.
        let follow_pos = if anchor.bone.is_some() {
            self.store_fallback_anchor(anchor.pos);
            anchor.pos
        } else {
            let mut ax = f32::from_bits(self.cam_anchor_x_bits.load(Ordering::Acquire) as u32);
            let mut ay = f32::from_bits(self.cam_anchor_y_bits.load(Ordering::Acquire) as u32);
            let mut az = f32::from_bits(self.cam_anchor_z_bits.load(Ordering::Acquire) as u32);
            if dt > 0.0 {
                let k = 1.0 - (-dt / CAM_FOLLOW_TAU).exp();
                ax += (anchor.pos[0] - ax) * k;
                ay += (anchor.pos[1] - ay) * k;
                let kz = 1.0 - (-dt / CAM_FOLLOW_Z_TAU).exp();
                let max_dz = CAM_FOLLOW_Z_MAX_SPEED * dt;
                az += ((anchor.pos[2] - az) * kz).clamp(-max_dz, 0.0);
                self.store_fallback_anchor([ax, ay, az]);
            }
            [ax, ay, az]
        };

        // Manual orbit state (angles + spring velocity). `dt` only drives this
        // input spring; the follow position and target track the bone 1:1.
        let mut user_yaw = f32::from_bits(self.cam_user_yaw_bits.load(Ordering::Acquire) as u32);
        let mut user_pitch =
            f32::from_bits(self.cam_user_pitch_bits.load(Ordering::Acquire) as u32);
        let mut yaw_vel = f32::from_bits(self.cam_yaw_vel_bits.load(Ordering::Acquire) as u32);
        let mut pitch_vel = f32::from_bits(self.cam_pitch_vel_bits.load(Ordering::Acquire) as u32);

        // Mouse motion nudges the spring; pad/keys set the target angle.
        let mdx = self.cam_mouse_dx.swap(0, Ordering::AcqRel);
        let mdy = self.cam_mouse_dy.swap(0, Ordering::AcqRel);
        if mdx != 0 || mdy != 0 {
            // Mouse right turns the view right; mouse up looks up.
            yaw_vel = (yaw_vel - mdx as f32 * CAM_MOUSE_IMPULSE).clamp(-6.0, 6.0);
            pitch_vel = (pitch_vel + mdy as f32 * CAM_MOUSE_IMPULSE).clamp(-6.0, 6.0);
        }

        // Right stick (and arrow keys as a keyboard fallback). Only the active
        // pad slot writes these; an empty slot never clears the physical pad.
        let mut ix = f32::from_bits(self.cam_pad_x_bits.load(Ordering::Acquire) as u32);
        let mut iy = f32::from_bits(self.cam_pad_y_bits.load(Ordering::Acquire) as u32);
        if !ix.is_finite() || ix.abs() < CAM_DEADZONE {
            ix = 0.0;
        }
        if !iy.is_finite() || iy.abs() < CAM_DEADZONE {
            iy = 0.0;
        }
        let kx = self.cam_key_x.load(Ordering::Relaxed) as f32;
        let ky = self.cam_key_y.load(Ordering::Relaxed) as f32;
        if kx != 0.0 {
            ix = kx;
        }
        if ky != 0.0 {
            iy = ky;
        }
        // Stick right / right arrow turns the view right (orbit the camera
        // left around the ragdoll); stick up / up arrow looks up (camera lowers).
        let target_yaw = (-ix * CAM_YAW_TARGET).clamp(-CAM_YAW_TARGET, CAM_YAW_TARGET);
        let target_pitch = (-iy * CAM_PITCH_TARGET).clamp(-CAM_PITCH_TARGET, CAM_PITCH_TARGET);
        let stretching = ix != 0.0 || iy != 0.0 || mdx != 0 || mdy != 0;
        let (k, c) = if stretching {
            (CAM_INPUT_K, CAM_INPUT_C)
        } else {
            (CAM_RELEASE_K, CAM_RELEASE_C)
        };
        if dt > 0.0 {
            let (ny, nvy) = spring_step(user_yaw, yaw_vel, target_yaw, dt, k, c);
            let (np, nvp) = spring_step(user_pitch, pitch_vel, target_pitch, dt, k, c);
            user_yaw = ny;
            user_pitch = np;
            yaw_vel = nvy;
            pitch_vel = nvp;
            if !stretching {
                // Kill sub-degree residual so "center" is truly centered.
                if user_yaw.abs() < 0.006 && yaw_vel.abs() < 0.03 {
                    user_yaw = 0.0;
                    yaw_vel = 0.0;
                }
                if user_pitch.abs() < 0.006 && pitch_vel.abs() < 0.03 {
                    user_pitch = 0.0;
                    pitch_vel = 0.0;
                }
            }
        }
        if user_yaw > CAM_YAW_LIMIT {
            user_yaw = CAM_YAW_LIMIT;
            yaw_vel = yaw_vel.min(0.0);
        } else if user_yaw < -CAM_YAW_LIMIT {
            user_yaw = -CAM_YAW_LIMIT;
            yaw_vel = yaw_vel.max(0.0);
        }
        if user_pitch > CAM_PITCH_LIMIT {
            user_pitch = CAM_PITCH_LIMIT;
            pitch_vel = pitch_vel.min(0.0);
        } else if user_pitch < -CAM_PITCH_LIMIT {
            user_pitch = -CAM_PITCH_LIMIT;
            pitch_vel = pitch_vel.max(0.0);
        }
        self.cam_user_yaw_bits
            .store(u64::from(user_yaw.to_bits()), Ordering::Release);
        self.cam_user_pitch_bits
            .store(u64::from(user_pitch.to_bits()), Ordering::Release);
        self.cam_yaw_vel_bits
            .store(u64::from(yaw_vel.to_bits()), Ordering::Release);
        self.cam_pitch_vel_bits
            .store(u64::from(pitch_vel.to_bits()), Ordering::Release);

        let base_yaw = f32::from_bits(self.cam_base_yaw_bits.load(Ordering::Acquire) as u32);
        let base_pitch = f32::from_bits(self.cam_base_pitch_bits.load(Ordering::Acquire) as u32);
        let radius = f32::from_bits(self.cam_radius_bits.load(Ordering::Acquire) as u32);
        let total_pitch = (base_pitch + user_pitch).clamp(0.05, 1.15);
        let off = orbit_offset(radius, base_yaw + user_yaw, total_pitch);
        let cam_world = [
            follow_pos[0] + off[0],
            follow_pos[1] + off[1],
            follow_pos[2] + off[2],
        ];
        let cam_pos = pack_vec(cam_world);
        // Position and target are rewritten from the live bone every frame. The
        // camera is never attached to the ragdoll, so spins cannot whip it; and
        // there is no interpolation/damping on the bone follow path, so high-speed
        // momentum cannot outrun it.
        // SAFETY: called from the script tick thread with our live camera handle.
        unsafe {
            let n = self.host.natives();
            n.call_void(
                H_SET_CAM_COORD,
                &[u64::from(cam), cam_pos[0], cam_pos[1], 1],
            );
        }
        // Aim directly at the bone (or the guarded fallback anchor) every tick.
        self.aim_camera(cam, ped, anchor.bone, follow_pos);
        // SAFETY: same tick thread; keep the script camera active and rendering
        // even when the death flow changes cameras or starts an interp.
        unsafe {
            let n = self.host.natives();
            n.call_void(H_SET_CAM_ACTIVE, &[u64::from(cam), 1]);
            n.call_void(H_RENDER_SCRIPT_CAMS, &[1, 0, 0, 1, 0, 0]);
        }
        let tick = self.cam_updates.fetch_add(1, Ordering::AcqRel);
        let active = unsafe { n_call::<1>(&self.host, H_IS_CAM_ACTIVE, &[u64::from(cam)]) }
            .is_some_and(|r| r[0] & 0xFF != 0);
        let rendering = unsafe { n_call::<1>(&self.host, H_IS_CAM_RENDERING, &[u64::from(cam)]) }
            .is_some_and(|r| r[0] & 0xFF != 0);
        let gameplay_rendering =
            unsafe { n_call::<1>(&self.host, H_IS_GAMEPLAY_CAM_RENDERING, &[]) }
                .is_some_and(|r| r[0] & 0xFF != 0);
        let interpolating =
            unsafe { n_call::<1>(&self.host, H_IS_INTERPOLATING_TO_SCRIPT_CAMS, &[]) }
                .is_some_and(|r| r[0] & 0xFF != 0);
        let final_coord =
            unsafe { n_call::<2>(&self.host, H_GET_FINAL_RENDERED_CAM_COORD, &[]) }.map(unpack_vec);
        let state = 0x10
            | u32::from(active)
            | (u32::from(rendering) << 1)
            | (u32::from(gameplay_rendering) << 2)
            | (u32::from(interpolating) << 3);
        let prev_state = self.cam_prev_state.load(Ordering::Acquire);
        let follow_desc = match anchor.bone {
            Some(bone) => format!("{} ({:#010x})", bone.label, bone.hash),
            None => "entity fallback".to_owned(),
        };
        if prev_state != 0 && state != prev_state {
            self.log(&format!(
                "camera watch #{tick}: render state {:05b} -> {:05b} (bits: active,rendering,gameplay_rendering,interp) follow={follow_desc} entity={:?} cam=({:.1},{:.1},{:.1}) final={final_coord:?}",
                prev_state & 0x0F, state & 0x0F,
                anchor.entity,
                cam_world[0], cam_world[1], cam_world[2],
            ));
        }
        self.cam_prev_state.store(state, Ordering::Release);
        let want = cam_world;
        if let Some(fc) = final_coord {
            let dev =
                ((fc[0] - want[0]).powi(2) + (fc[1] - want[1]).powi(2) + (fc[2] - want[2]).powi(2))
                    .sqrt();
            if dev > 0.35 {
                self.log(&format!(
                    "camera watch #{tick}: final is {dev:.2} m from requested (requested=({:.1},{:.1},{:.1}) final=({:.1},{:.1},{:.1}) active={active} rendering={rendering} gameplay_rendering={gameplay_rendering} interp={interpolating})",
                    want[0], want[1], want[2], fc[0], fc[1], fc[2]
                ));
            }
            if prev_state != 0 {
                let px = f32::from_bits(self.cam_prev_final_x_bits.load(Ordering::Acquire) as u32);
                let py = f32::from_bits(self.cam_prev_final_y_bits.load(Ordering::Acquire) as u32);
                let pz = f32::from_bits(self.cam_prev_final_z_bits.load(Ordering::Acquire) as u32);
                if px.is_finite() && py.is_finite() && pz.is_finite() {
                    let jump =
                        ((fc[0] - px).powi(2) + (fc[1] - py).powi(2) + (fc[2] - pz).powi(2)).sqrt();
                    if jump > 0.5 {
                        self.log(&format!(
                            "camera watch #{tick}: final camera jumped {jump:.2} m in one update: ({px:.1},{py:.1},{pz:.1}) -> ({:.1},{:.1},{:.1}) requested=({:.1},{:.1},{:.1})",
                            fc[0], fc[1], fc[2], want[0], want[1], want[2]
                        ));
                    }
                }
            }
            self.cam_prev_final_x_bits
                .store(u64::from(fc[0].to_bits()), Ordering::Release);
            self.cam_prev_final_y_bits
                .store(u64::from(fc[1].to_bits()), Ordering::Release);
            self.cam_prev_final_z_bits
                .store(u64::from(fc[2].to_bits()), Ordering::Release);
        }
        if prev_state != 0 {
            let ppx = f32::from_bits(self.cam_prev_ped_x_bits.load(Ordering::Acquire) as u32);
            let ppy = f32::from_bits(self.cam_prev_ped_y_bits.load(Ordering::Acquire) as u32);
            let ppz = f32::from_bits(self.cam_prev_ped_z_bits.load(Ordering::Acquire) as u32);
            let pjump = ((follow_pos[0] - ppx).powi(2)
                + (follow_pos[1] - ppy).powi(2)
                + (follow_pos[2] - ppz).powi(2))
            .sqrt();
            if pjump > 0.5 {
                self.log(&format!(
                    "camera watch #{tick}: camera anchor moved {pjump:.2} m in one update: ({ppx:.1},{ppy:.1},{ppz:.1}) -> ({:.1},{:.1},{:.1}) follow={follow_desc}",
                    follow_pos[0], follow_pos[1], follow_pos[2]
                ));
            }
        }
        self.cam_prev_ped_x_bits
            .store(u64::from(follow_pos[0].to_bits()), Ordering::Release);
        self.cam_prev_ped_y_bits
            .store(u64::from(follow_pos[1].to_bits()), Ordering::Release);
        self.cam_prev_ped_z_bits
            .store(u64::from(follow_pos[2].to_bits()), Ordering::Release);
        if tick.is_multiple_of(30) && tick <= 900 {
            self.log(&format!(
                "camera diag #{tick}: active={active} rendering={rendering} gameplay_rendering={gameplay_rendering} interp={interpolating} in=({ix:.2},{iy:.2}) orbit=({:.0},{:.0}) deg vel=({:.2},{:.2}) follow={follow_desc} follow_pos=({:.1},{:.1},{:.1}) entity={:?} cam=({:.1},{:.1},{:.1}) final={final_coord:?}",
                user_yaw.to_degrees(), user_pitch.to_degrees(), yaw_vel, pitch_vel,
                follow_pos[0], follow_pos[1], follow_pos[2], anchor.entity,
                cam_world[0], cam_world[1], cam_world[2],
            ));
        }
    }

    fn camera_stop(&self) {
        if !self.cam_active.swap(false, Ordering::AcqRel) {
            return;
        }
        let cam = self.cam_handle.load(Ordering::Acquire);
        self.cam_handle.store(0, Ordering::Release);
        self.cam_pad_x_bits.store(0, Ordering::Release);
        self.cam_pad_y_bits.store(0, Ordering::Release);
        self.cam_pad_slot.store(u32::MAX, Ordering::Release);
        self.cam_key_x.store(0, Ordering::Release);
        self.cam_key_y.store(0, Ordering::Release);
        self.cam_mouse_dx.store(0, Ordering::Release);
        self.cam_mouse_dy.store(0, Ordering::Release);
        self.cam_user_yaw_bits.store(0, Ordering::Release);
        self.cam_user_pitch_bits.store(0, Ordering::Release);
        self.cam_yaw_vel_bits.store(0, Ordering::Release);
        self.cam_pitch_vel_bits.store(0, Ordering::Release);
        if cam != 0 {
            // SAFETY: called on the script tick thread; releases the follow view.
            unsafe {
                let n = self.host.natives();
                n.call_void(H_RENDER_SCRIPT_CAMS, &[0, 0, 0, 0, 0, 0]);
                n.call_void(H_SET_CAM_ACTIVE, &[u64::from(cam), 0]);
                n.call_void(H_DESTROY_CAM, &[u64::from(cam), 1]);
            }
        }
        self.log("camera: released");
    }

    /// Forces the captured WASTED title field back to HIDE in memory, without
    /// calling any UI native from the tick (calling the UI native during the
    /// death transition can stall the title's script thread).
    fn hide_wasted_text(&self, why: &str) {
        let field = self.ui_field.load(Ordering::Acquire);
        if let Some(field) = usize::try_from(field).ok().filter(|f| *f >= 0x1_0000) {
            if let Some(current) = mem_read_u32(&self.host, field)
                && current != ANIM_HIDE_DEFAULT
                && is_animation_hash(current)
            {
                mem_write_u32(&self.host, field, ANIM_HIDE_DEFAULT);
            }
            if let Some(state) = field.checked_add(4) {
                mem_write_u32(&self.host, state, 0);
            }
            self.log(&format!("wasted text: hidden ({why}; field={field:#x})"));
        }
        self.ui_hidden.store(true, Ordering::Release);
    }

    /// While the title must stay hidden, force its animation field to HIDE in
    /// memory if the title has rewritten it to a show/fade hash.
    fn enforce_hold_title_hidden(&self, why: &str) {
        let field = self.ui_field.load(Ordering::Acquire);
        let Some(field) = usize::try_from(field).ok().filter(|f| *f >= 0x1_0000) else {
            return;
        };
        let Some(current) = mem_read_u32(&self.host, field) else {
            return;
        };
        if current != ANIM_HIDE_DEFAULT && is_animation_hash(current) {
            self.log(&format!(
                "wasted text: forced HIDE ({why}; field={field:#x}, animation={current:#x})"
            ));
            mem_write_u32(&self.host, field, ANIM_HIDE_DEFAULT);
        }
    }

    fn black(&self, surface: &Overlay, alpha: f32) {
        if alpha <= 0.0 {
            return;
        }
        surface.rect(
            0.0,
            0.0,
            surface.width,
            surface.height,
            [0.0, 0.0, 0.0, alpha.clamp(0.0, 1.0)],
            0.0,
        );
    }
}

// ---- Config / action callbacks --------------------------------------------

fn from_user<'a>(user: usize) -> Option<&'a WastedExtender> {
    if user == 0 {
        None
    } else {
        // SAFETY: `user` is the live WastedExtender pointer installed in `register`.
        Some(unsafe { &*(user as *const WastedExtender) })
    }
}

unsafe extern "C" fn on_enabled_change(user: usize, id: ConfigId, value: bool) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(m) = from_user(user) else { return };
        if m.config_ids.get().is_some_and(|ids| ids.enabled == id) {
            m.enabled.store(value, Ordering::Release);
        }
    }));
}

unsafe extern "C" fn on_int_change(user: usize, id: ConfigId, value: i64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(m) = from_user(user) else { return };
        let Some(ids) = m.config_ids.get().copied() else {
            return;
        };
        let v = value.max(0) as u64;
        if id == ids.hold_ms {
            m.hold_ms.store(v.clamp(1_000, 120_000), Ordering::Release);
        } else if id == ids.grace_ms {
            m.grace_ms.store(v.clamp(0, 5_000), Ordering::Release);
        } else if id == ids.timer_percent {
            m.timer_percent.store(v.clamp(1, 100), Ordering::Release);
        } else if id == ids.taper_ms {
            m.taper_ms.store(v.clamp(0, 20_000), Ordering::Release);
        } else if id == ids.skip_fade_ms {
            m.skip_fade_ms.store(v.clamp(0, 5_000), Ordering::Release);
        } else if id == ids.fade_in_ms {
            m.fade_in_ms.store(v.clamp(0, 5_000), Ordering::Release);
        }
    }));
}

unsafe extern "C" fn on_float_change(user: usize, id: ConfigId, value: f64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(m) = from_user(user) else { return };
        let Some(ids) = m.config_ids.get().copied() else {
            return;
        };
        if id == ids.slowmo_start {
            let scale = value.clamp(0.05, 1.0) as f32;
            m.slowmo_start_bits
                .store(u64::from(scale.to_bits()), Ordering::Release);
        } else if id == ids.slowmo_end {
            let scale = value.clamp(0.05, 1.0) as f32;
            m.slowmo_end_bits
                .store(u64::from(scale.to_bits()), Ordering::Release);
        }
    }));
}

unsafe extern "C" fn on_skip_action(user: usize, _id: ActionId) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(m) = from_user(user) else { return };
        if m.mode.load(Ordering::Acquire) == MODE_EXTEND {
            m.log("input: skip action fired");
            m.skip_requested.store(true, Ordering::Release);
        }
    }));
}

/// Entry hook callback for `GET_GAME_TIMER_NON_SCALED_CLIPPED` (runs before the
/// original handler): remember this call's native context so the after callback
/// can rewrite the handler's result cell.
unsafe extern "C" fn timer_before(_user: usize, regs: *mut Regs) {
    if regs.is_null() {
        return;
    }
    // SAFETY: the host owns this frame for the call.
    let regs = unsafe { &*regs };
    TIMER_CTX.set(regs.rcx);
}

/// After callback for `GET_GAME_TIMER_NON_SCALED_CLIPPED`. Kept allocation-free
/// and panic-free: it runs on title script threads and can be called many times
/// per frame while the death flow is held.
unsafe extern "C" fn timer_after(user: usize, _regs: *mut Regs) {
    let ctx = TIMER_CTX.replace(0);
    let Some(ctx) = usize::try_from(ctx).ok().filter(|ctx| *ctx >= 0x1_0000) else {
        return;
    };
    if user == 0 {
        return;
    }
    // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE is cleared in shutdown.
    let m = unsafe { &*(user as *const WastedExtender) };
    if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
        return;
    }
    let mode = m.mode.load(Ordering::Acquire);
    if !matches!(mode, MODE_EXTEND | MODE_SKIP_FADE | MODE_BOOST) {
        return;
    }
    // Wait for the WASTED title to appear before holding the script timer;
    // until then the title gets the vanilla start of the death UI.
    if mode != MODE_BOOST && !m.hold_started.load(Ordering::Acquire) {
        return;
    }
    let Some(call) = script_call_at(&m.host, ctx) else {
        return;
    };
    let Some(raw) = call.result(&m.host, 0) else {
        return;
    };
    let out: i32 = match mode {
        MODE_EXTEND | MODE_SKIP_FADE => {
            let now = now_ms();
            let anchor_real = m.anchor_real.load(Ordering::Acquire);
            let anchor_t = m.anchor_timer.load(Ordering::Acquire);
            let percent = m.timer_percent.load(Ordering::Relaxed).clamp(1, 100);
            held_timer(anchor_t, anchor_real, now, percent) as i32
        }
        MODE_BOOST => {
            let t = raw as u32;
            (t as i32).wrapping_add(BOOST_MS as i32)
        }
        _ => return,
    };
    call.set_result(&m.host, 0, (out as i64) as u64);
}

/// Entry hook callback for `_EVENTS_UI_NOTIFY_FIELD_CHANGED`. The title passes
/// the address of the script UI field in `rcx`; end-screen animation changes
/// carry one of the animation hashes in that field. Capture it and, once the
/// WASTED-title timeout has passed, rewrite SHOW/OVER_FADE to HIDE_DEFAULT before
/// the UI sees it, so the giant title stays gone while the death hold continues.
unsafe extern "C" fn ui_notify_before(user: usize, regs: *mut Regs) {
    if user == 0 || regs.is_null() {
        return;
    }
    // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE is cleared in shutdown.
    let m = unsafe { &*(user as *const WastedExtender) };
    if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: non-null checked above; the host owns this frame for the call.
    let regs = unsafe { &*regs };
    let Some(call) = script_call(&m.host, regs) else {
        return;
    };
    let Some(field) = call
        .arg(&m.host, 0)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|field| *field >= 0x1_0000)
    else {
        return;
    };
    let Some(value) = mem_read_u32(&m.host, field) else {
        return;
    };
    let mode = m.mode.load(Ordering::Acquire);
    let title_field = usize::try_from(m.ui_field.load(Ordering::Acquire)).unwrap_or(0);
    if mode != MODE_IDLE
        && value != 0
        && title_field >= 0x1_0000
        && (field == title_field.wrapping_add(4) || field == title_field.wrapping_add(5))
    {
        // About two seconds into the death the title sets a visibility flag next
        // to the title's animation field. Rewrite it to 0 so the handler (which
        // still runs and stays consistent) cannot flash the title during the
        // hold.
        if field == title_field.wrapping_add(4) {
            mem_write_u32(&m.host, field, 0);
        } else {
            mem_write_u8(&m.host, field, 0);
        }
        if !m.ui_late_logged.swap(true, Ordering::AcqRel) {
            m.log(&format!(
                "wasted text: cleared late title state field={field:#x} (was {value:#x})"
            ));
        }
        return;
    }
    let animation = is_animation_hash(value);
    let now = now_ms();
    if animation {
        let old = m.ui_field.swap(field as u64, Ordering::AcqRel);
        if old != field as u64 && !m.ui_field_logged.swap(true, Ordering::AcqRel) {
            m.log(&format!(
                "wasted text: UI field captured at {field:#x} (animation {value:#x})"
            ));
        }
        let mode = m.mode.load(Ordering::Acquire);
        if mode != MODE_IDLE {
            if matches!(mode, MODE_GRACE | MODE_EXTEND) {
                let first = m.ui_shown_at.swap(now.max(1), Ordering::AcqRel) == 0;
                if first {
                    m.hold_requested.store(true, Ordering::Release);
                    m.log("wasted text: title event seen; holding timer (title stays hidden)");
                }
            }
            // The WASTED title is never shown by this mod. Rewrite every show
            // animation to HIDE before the title's notify handler sees it.
            mem_write_u32(&m.host, field, ANIM_HIDE_DEFAULT);
            if !m.ui_hidden.swap(true, Ordering::AcqRel) {
                m.log("wasted text: title hidden");
            }
        }
    }
}

/// After the title's UI notify handler runs, hide any show/fade animation that
/// would make the WASTED title visible during the extended hold. The next tick
/// also enforces this, so the title never actually shows.
unsafe extern "C" fn ui_notify_after(user: usize, _regs: *mut Regs) {
    if user == 0 {
        return;
    }
    // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE is cleared in shutdown.
    let m = unsafe { &*(user as *const WastedExtender) };
    if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
        return;
    }
    if m.mode.load(Ordering::Acquire) == MODE_IDLE {
        return;
    }
    let field = m.ui_field.load(Ordering::Acquire);
    let Some(field) = usize::try_from(field)
        .ok()
        .filter(|field| *field >= 0x1_0000)
    else {
        return;
    };
    let Some(value) = mem_read_u32(&m.host, field) else {
        return;
    };
    if value != ANIM_HIDE_DEFAULT && is_animation_hash(value) {
        mem_write_u32(&m.host, field, ANIM_HIDE_DEFAULT);
    }
}

// ---- Camera takeover hooks -------------------------------------------------
//
// The death flow owns its own cameras; at the transition between them it calls
// SET_CAM_ACTIVE / SET_CAM_ACTIVE_WITH_INTERP / RENDER_SCRIPT_CAMS. While our
// follow camera is active we rewrite those calls so the title cannot take the
// frame back: the active camera stays ours and script cameras stay rendering.

fn camera_hook_log(m: &WastedExtender, msg: &str) {
    let n = m.cam_hook_logs.fetch_add(1, Ordering::AcqRel);
    if n < 48 {
        m.log(msg);
    }
}

/// Reads the native handler at `rva`, decodes its entry prologue, and stages an
/// entry hook. Returns false (with a warning) when the handler cannot be read
/// or its prologue is not one the decoder understands.
unsafe fn stage_camera_hook(
    host: &Host,
    rva: usize,
    before: Option<HookCallback>,
    after: Option<HookCallback>,
    user: usize,
    name: &str,
) -> bool {
    let Some(addr) = host.title_base().checked_add(rva) else {
        host.log(
            LogLevel::Warn,
            &format!("camera hook: {name}: address overflow"),
        );
        return false;
    };
    let mut code = [0u8; 80];
    if !host.memory().read(addr, &mut code) {
        host.log(
            LogLevel::Warn,
            &format!("camera hook: {name}: handler unreadable at {addr:#x}"),
        );
        return false;
    }
    let Some(len) = native_prologue_len(&code) else {
        host.log(
            LogLevel::Warn,
            &format!("camera hook: {name}: unknown prologue {:02x?}", &code[..8]),
        );
        return false;
    };
    // SAFETY: called from register before the title runs; callbacks and gate
    // live for the whole process and the prologue is a whole-instruction copy.
    let ok = unsafe {
        host.hooks()
            .stage_entry(addr, &code[..len], before, after, user, Some(&HOOK_GATE))
    };
    if !ok {
        host.log(
            LogLevel::Warn,
            &format!("camera hook: {name}: staging failed at {addr:#x}"),
        );
    }
    ok
}

unsafe extern "C" fn cam_set_active_before(user: usize, regs: *mut Regs) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 || regs.is_null() {
            return;
        }
        // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE guards unload.
        let m = unsafe { &*(user as *const WastedExtender) };
        if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
            return;
        }
        let mode = m.mode.load(Ordering::Acquire);
        if !matches!(mode, MODE_GRACE | MODE_EXTEND | MODE_SKIP_FADE) {
            return;
        }
        if !matches!(mode, MODE_EXTEND | MODE_SKIP_FADE) {
            return;
        }
        // SAFETY: non-null checked above; host owns this frame for the call.
        let regs = unsafe { &*regs };
        let Some(call) = script_call(&m.host, regs) else {
            return;
        };
        let Some(handle) = call.arg(&m.host, 0).map(|value| value as u32) else {
            return;
        };
        let Some(active) = call.arg(&m.host, 1).map(|value| (value & 0xFF) != 0) else {
            return;
        };
        let ours = m.cam_handle.load(Ordering::Acquire);
        let cam_on = m.cam_active.load(Ordering::Acquire);
        if ours == 0 || !cam_on {
            return;
        }
        if handle != ours || !active {
            camera_hook_log(
                m,
                &format!(
                    "camera hook: SET_CAM_ACTIVE({handle}, active={active}) from the death flow -> keeping ours ({ours}) active"
                ),
            );
            call.set_arg(&m.host, 0, u64::from(ours));
            call.set_arg(&m.host, 1, 1);
        }
    }));
}

unsafe extern "C" fn cam_render_before(user: usize, regs: *mut Regs) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 || regs.is_null() {
            return;
        }
        // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE guards unload.
        let m = unsafe { &*(user as *const WastedExtender) };
        if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
            return;
        }
        if !matches!(m.mode.load(Ordering::Acquire), MODE_EXTEND | MODE_SKIP_FADE) {
            return;
        }
        if m.cam_handle.load(Ordering::Acquire) == 0 || !m.cam_active.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: non-null checked above; host owns this frame for the call.
        let regs = unsafe { &*regs };
        let Some(call) = script_call(&m.host, regs) else {
            return;
        };
        let (Some(render), Some(ease), Some(ease_time), Some(p3)) = (
            call.arg(&m.host, 0),
            call.arg(&m.host, 1),
            call.arg(&m.host, 2),
            call.arg(&m.host, 3),
        ) else {
            return;
        };
        let render = (render & 0xFF) != 0;
        let ease = (ease & 0xFF) != 0;
        let ease_time = ease_time as u32;
        let p3 = (p3 & 0xFF) != 0;
        if render && !ease && ease_time == 0 && p3 {
            return;
        }
        camera_hook_log(
            m,
            &format!(
                "camera hook: RENDER_SCRIPT_CAMS({render}, {ease}, {ease_time}, {p3}) -> forcing our script-camera render"
            ),
        );
        call.set_arg(&m.host, 0, 1);
        call.set_arg(&m.host, 1, 0);
        call.set_arg(&m.host, 2, 0);
        call.set_arg(&m.host, 3, 1);
        if call.argc >= 5 {
            call.set_arg(&m.host, 4, 0);
        }
        if call.argc >= 6 {
            call.set_arg(&m.host, 5, 0);
        }
    }));
}

unsafe extern "C" fn cam_set_active_interp_before(user: usize, regs: *mut Regs) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 || regs.is_null() {
            return;
        }
        // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE guards unload.
        let m = unsafe { &*(user as *const WastedExtender) };
        if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
            return;
        }
        if !matches!(m.mode.load(Ordering::Acquire), MODE_EXTEND | MODE_SKIP_FADE) {
            return;
        }
        let ours = m.cam_handle.load(Ordering::Acquire);
        if ours == 0 || !m.cam_active.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: non-null checked above; host owns this frame for the call.
        let regs = unsafe { &*regs };
        let Some(call) = script_call(&m.host, regs) else {
            return;
        };
        let Some(orig_to) = call.arg(&m.host, 0).map(|value| value as u32) else {
            return;
        };
        let Some(orig_from) = call.arg(&m.host, 1).map(|value| value as u32) else {
            return;
        };
        let duration = call.arg(&m.host, 2).map_or(0, |value| value as u32);
        let ease_loc = call.arg(&m.host, 3).map_or(0, |value| value as u32);
        camera_hook_log(
            m,
            &format!(
                "camera hook: SET_CAM_ACTIVE_WITH_INTERP(to={orig_to}, from={orig_from}, duration={duration}, easeLoc={ease_loc}) -> keeping ours ({ours}) active"
            ),
        );
        // Activate ours from the title's target camera with zero duration and no
        // easing: instant, no blend; the title's target camera is left as "from".
        call.set_arg(&m.host, 0, u64::from(ours));
        call.set_arg(&m.host, 1, u64::from(orig_to));
        if call.argc > 2 {
            call.set_arg(&m.host, 2, 0);
        }
        if call.argc > 3 {
            call.set_arg(&m.host, 3, 0);
        }
        if call.argc > 4 {
            call.set_arg(&m.host, 4, 0);
        }
    }));
}

unsafe extern "C" fn cam_stop_rendering_before(user: usize, regs: *mut Regs) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 || regs.is_null() {
            return;
        }
        // SAFETY: `user` is the live WastedExtender pointer; HOOK_GATE guards unload.
        let m = unsafe { &*(user as *const WastedExtender) };
        if !m.alive.load(Ordering::Acquire) || !m.enabled.load(Ordering::Acquire) {
            return;
        }
        if !matches!(m.mode.load(Ordering::Acquire), MODE_EXTEND | MODE_SKIP_FADE) {
            return;
        }
        if m.cam_handle.load(Ordering::Acquire) == 0 || !m.cam_active.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: non-null checked above; host owns this frame for the call.
        let regs = unsafe { &*regs };
        let (a0, a1, a2, a3) = match script_call(&m.host, regs) {
            Some(call) => (
                call.arg(&m.host, 0).unwrap_or(0),
                call.arg(&m.host, 1).unwrap_or(0),
                call.arg(&m.host, 2).unwrap_or(0),
                call.arg(&m.host, 3).unwrap_or(0),
            ),
            None => (0, 0, 0, 0),
        };
        camera_hook_log(
            m,
            &format!(
                "camera hook: STOP_RENDERING_SCRIPT_CAMS_USING_CATCH_UP({}, {:#x}, {:#x}, {:#x}) seen",
                a0 & 0xFF,
                a1,
                a2,
                a3
            ),
        );
    }));
}

impl NativeMod for WastedExtender {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_MOUSE_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        CLOCK.get_or_init(Instant::now);
        HOOK_GATE.store(1, Ordering::Release);
        Ok(Self {
            host,
            config_ids: OnceLock::new(),
            action_id: OnceLock::new(),
            enabled: AtomicBool::new(true),
            hold_ms: AtomicU64::new(30_000),
            grace_ms: AtomicU64::new(350),
            timer_percent: AtomicU64::new(5),
            slowmo_start_bits: AtomicU64::new(u64::from(0.30f32.to_bits())),
            slowmo_end_bits: AtomicU64::new(u64::from(0.50f32.to_bits())),
            taper_ms: AtomicU64::new(10_000),
            skip_fade_ms: AtomicU64::new(1_500),
            fade_in_ms: AtomicU64::new(500),
            mode: AtomicU32::new(MODE_IDLE),
            skip_requested: AtomicBool::new(false),
            extend_start: AtomicU64::new(0),
            hold_started: AtomicBool::new(false),
            hold_requested: AtomicBool::new(false),
            anchor_timer: AtomicU32::new(0),
            anchor_real: AtomicU64::new(0),
            boost_until: AtomicU64::new(0),
            fade_start: AtomicU64::new(0),
            after_skip: AtomicBool::new(false),
            taper_logged: AtomicBool::new(false),
            alive: AtomicBool::new(true),
            dead_since: AtomicU64::new(0),
            cam_handle: AtomicU32::new(0),
            cam_active: AtomicBool::new(false),
            cam_fail_logged: AtomicBool::new(false),
            cam_next_try_at: AtomicU64::new(0),
            cam_tries: AtomicU32::new(0),
            cam_base_yaw_bits: AtomicU64::new(0),
            cam_base_pitch_bits: AtomicU64::new(0),
            cam_radius_bits: AtomicU64::new(0),
            cam_user_yaw_bits: AtomicU64::new(0),
            cam_user_pitch_bits: AtomicU64::new(0),
            cam_yaw_vel_bits: AtomicU64::new(0),
            cam_pitch_vel_bits: AtomicU64::new(0),
            cam_anchor_x_bits: AtomicU64::new(0),
            cam_anchor_y_bits: AtomicU64::new(0),
            cam_anchor_z_bits: AtomicU64::new(0),
            cam_bone_fallback_logged: AtomicBool::new(false),
            cam_pad_x_bits: AtomicU64::new(0),
            cam_pad_y_bits: AtomicU64::new(0),
            cam_pad_slot: AtomicU32::new(u32::MAX),
            cam_key_x: AtomicI32::new(0),
            cam_key_y: AtomicI32::new(0),
            cam_mouse_dx: AtomicI64::new(0),
            cam_mouse_dy: AtomicI64::new(0),
            cam_last_update: AtomicU64::new(0),
            cam_updates: AtomicU32::new(0),
            cam_hook_logs: AtomicU32::new(0),
            cam_prev_state: AtomicU32::new(0),
            cam_prev_final_x_bits: AtomicU64::new(0),
            cam_prev_final_y_bits: AtomicU64::new(0),
            cam_prev_final_z_bits: AtomicU64::new(0),
            cam_prev_ped_x_bits: AtomicU64::new(0),
            cam_prev_ped_y_bits: AtomicU64::new(0),
            cam_prev_ped_z_bits: AtomicU64::new(0),
            ui_field: AtomicU64::new(0),
            ui_shown_at: AtomicU64::new(0),
            ui_hidden: AtomicBool::new(false),
            ui_late_logged: AtomicBool::new(false),
            ui_wait_logged: AtomicBool::new(false),
            ui_field_logged: AtomicBool::new(false),
        })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        let user = self as *const WastedExtender as usize;
        let cfg = host.config();

        let ids = ConfigIds {
            enabled: cfg
                .register_bool(
                    "enabled",
                    "Enabled",
                    "Hold the Wasted screen longer, hide the giant WASTED title after a moment, and allow skipping.",
                    true,
                    Some(on_enabled_change),
                    user,
                )
                .ok_or_else(|| "registering the enabled setting failed".to_owned())?,
            hold_ms: cfg
                .register_int(
                    "hold_ms",
                    "Hold time (ms)",
                    "How long the death camera and ragdoll are held before the vanilla respawn (1000-120000 ms).",
                    30_000,
                    1_000,
                    120_000,
                    1_000,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering hold_ms failed".to_owned())?,
            grace_ms: cfg
                .register_int(
                    "grace_ms",
                    "Wasted screen delay (ms)",
                    "Wait this long after death before stretching, so the Wasted screen appears first.",
                    350,
                    0,
                    5_000,
                    50,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering grace_ms failed".to_owned())?,
            timer_percent: cfg
                .register_int(
                    "timer_percent",
                    "Hold timer speed (%)",
                    "Speed of the death-camera script timer during the hold (1-100%).",
                    5,
                    1,
                    100,
                    1,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering timer_percent failed".to_owned())?,
            slowmo_start: cfg
                .register_float(
                    "slowmo_start",
                    "Initial slow motion",
                    "Title time scale at the start of the hold.",
                    0.30,
                    0.05,
                    1.0,
                    0.05,
                    Some(on_float_change),
                    user,
                )
                .ok_or_else(|| "registering slowmo_start failed".to_owned())?,
            slowmo_end: cfg
                .register_float(
                    "slowmo_end",
                    "Held slow motion",
                    "Time scale held for the rest of the hold; Skip returns to 1.00 immediately.",
                    0.50,
                    0.05,
                    1.0,
                    0.05,
                    Some(on_float_change),
                    user,
                )
                .ok_or_else(|| "registering slowmo_end failed".to_owned())?,
            taper_ms: cfg
                .register_int(
                    "taper_ms",
                    "Slow-motion ramp (ms)",
                    "Time for slow motion to ramp to the held scale.",
                    10_000,
                    0,
                    20_000,
                    100,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering taper_ms failed".to_owned())?,
            skip_fade_ms: cfg
                .register_int(
                    "skip_fade_ms",
                    "Skip fade-out (ms)",
                    "Fade to black when skipping, before the respawn runs.",
                    1_500,
                    0,
                    5_000,
                    100,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering skip_fade_ms failed".to_owned())?,
            fade_in_ms: cfg
                .register_int(
                    "fade_in_ms",
                    "Fade-in after respawn (ms)",
                    "Reveal the title after the respawn.",
                    500,
                    0,
                    5_000,
                    100,
                    Some(on_int_change),
                    user,
                )
                .ok_or_else(|| "registering fade_in_ms failed".to_owned())?,
        };
        self.config_ids
            .set(ids)
            .map_err(|_err| "config ids already set".to_owned())?;

        // Mirror the initial values into our lock-free cache.
        self.enabled
            .store(cfg.get_bool(ids.enabled), Ordering::Release);
        self.hold_ms
            .store(cfg.get_int(ids.hold_ms) as u64, Ordering::Release);
        self.grace_ms
            .store(cfg.get_int(ids.grace_ms) as u64, Ordering::Release);
        self.timer_percent
            .store(cfg.get_int(ids.timer_percent) as u64, Ordering::Release);
        self.slowmo_start_bits.store(
            u64::from((cfg.get_float(ids.slowmo_start) as f32).to_bits()),
            Ordering::Release,
        );
        self.slowmo_end_bits.store(
            u64::from((cfg.get_float(ids.slowmo_end) as f32).to_bits()),
            Ordering::Release,
        );
        self.taper_ms
            .store(cfg.get_int(ids.taper_ms) as u64, Ordering::Release);
        self.skip_fade_ms
            .store(cfg.get_int(ids.skip_fade_ms) as u64, Ordering::Release);
        self.fade_in_ms
            .store(cfg.get_int(ids.fade_in_ms) as u64, Ordering::Release);

        let action = host
            .actions()
            .action("skip", "Skip Wasted extension")
            .description("Ends the Wasted hold and fades out to respawn.")
            .default_key(KeyChord::key(VK_SPACE))
            .default_pad(PadChord::new(PAD_A))
            .consume(false)
            .on_trigger(on_skip_action, user)
            .ok_or_else(|| "registering the skip action failed".to_owned())?;
        self.action_id
            .set(action)
            .map_err(|_err| "skip action id already set".to_owned())?;

        let timer_addr = host
            .title_base()
            .checked_add(TIMER_RVA)
            .ok_or_else(|| "timer address overflow".to_owned())?;
        let staged = unsafe {
            host.hooks().stage_entry(
                timer_addr,
                &TIMER_PROLOGUE,
                Some(timer_before),
                Some(timer_after),
                user,
                Some(&HOOK_GATE),
            )
        };
        if !staged {
            return Err(format!(
                "could not stage the GET_GAME_TIMER hook at {timer_addr:#x} (unexpected title build?)"
            ));
        }

        let ui_addr = host
            .title_base()
            .checked_add(UI_NOTIFY_RVA)
            .ok_or_else(|| "UI notify address overflow".to_owned())?;
        let ui_staged = unsafe {
            host.hooks().stage_entry(
                ui_addr,
                &UI_NOTIFY_PROLOGUE,
                Some(ui_notify_before),
                Some(ui_notify_after),
                user,
                Some(&HOOK_GATE),
            )
        };
        if !ui_staged {
            host.log(
                LogLevel::Warn,
                &format!("wasted text: could not stage the UI field hook at {ui_addr:#x}; the WASTED title will stay visible"),
            );
        }

        // Take over the title's camera control while our follow camera is live.
        let mut cam_hooks = 0u32;
        for (rva, cb, name) in [
            (
                CAM_SET_CAM_ACTIVE_RVA,
                cam_set_active_before as HookCallback,
                "SET_CAM_ACTIVE",
            ),
            (
                CAM_RENDER_SCRIPT_CAMS_RVA,
                cam_render_before as HookCallback,
                "RENDER_SCRIPT_CAMS",
            ),
            (
                CAM_SET_CAM_ACTIVE_WITH_INTERP_RVA,
                cam_set_active_interp_before as HookCallback,
                "SET_CAM_ACTIVE_WITH_INTERP",
            ),
            (
                CAM_STOP_RENDERING_CATCH_UP_RVA,
                cam_stop_rendering_before as HookCallback,
                "STOP_RENDERING_SCRIPT_CAMS_USING_CATCH_UP",
            ),
        ] {
            if unsafe { stage_camera_hook(&host, rva, Some(cb), None, user, name) } {
                cam_hooks += 1;
            }
        }
        host.log(
            LogLevel::Info,
            &format!("camera hooks: {cam_hooks}/4 installed"),
        );

        host.log(
            LogLevel::Info,
            &format!(
                "wasted-extender ready: hold={} ms, grace={} ms, timer={}%, slowmo={:.2}->{:.2} over {} ms (held), skip fade={} ms, fade in={} ms, skip=Space/A, prompt=none, title=hidden",
                self.hold_ms.load(Ordering::Acquire),
                self.grace_ms.load(Ordering::Acquire),
                self.timer_percent.load(Ordering::Acquire),
                self.slowmo_start(),
                self.slowmo_end(),
                self.taper_ms.load(Ordering::Acquire),
                self.skip_fade_ms.load(Ordering::Acquire),
                self.fade_in_ms.load(Ordering::Acquire),
            ),
        );
        Ok(())
    }

    fn tick(&self, _frame: u32, _dt: f64, _player_ready: bool) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }

        let now = now_ms();
        let enabled = self.enabled.load(Ordering::Acquire);
        let mode = self.mode.load(Ordering::Acquire);
        if !enabled {
            if mode != MODE_IDLE {
                self.set_time_scale(1.0);
                self.camera_stop();
                self.hold_started.store(false, Ordering::Release);
                self.ui_field.store(0, Ordering::Release);
                self.set_mode(MODE_IDLE);
                self.after_skip.store(false, Ordering::Release);
                self.log("disabled: extension cancelled");
            }
            return;
        }

        let dead = self.player_dead();
        if !dead {
            self.camera_stop();
            // The captured field may belong to the previous death's UI graph;
            // drop it on respawn so no stale address is ever touched again.
            self.ui_field.store(0, Ordering::Release);
            match mode {
                MODE_GRACE => {
                    self.set_mode(MODE_IDLE);
                    self.log("death: ended during grace (no extension)");
                }
                MODE_EXTEND => {
                    self.set_time_scale(1.0);
                    self.hold_started.store(false, Ordering::Release);
                    self.set_mode(MODE_IDLE);
                    self.log("death: respawned while extending; extension cancelled");
                }
                MODE_SKIP_FADE => {
                    self.set_time_scale(1.0);
                    self.hide_wasted_text("respawned during skip");
                    self.after_skip.store(true, Ordering::Release);
                    self.fade_start.store(now, Ordering::Release);
                    self.set_mode(MODE_FADE_IN);
                    self.log("death: respawned during skip fade; fading in");
                }
                MODE_BOOST => {
                    self.set_time_scale(1.0);
                    if self.after_skip.load(Ordering::Acquire) {
                        self.fade_start.store(now, Ordering::Release);
                        self.set_mode(MODE_FADE_IN);
                        self.log("death: respawned; fading in");
                    } else {
                        self.set_mode(MODE_IDLE);
                        self.log("death: respawned; boost done");
                    }
                }
                _ => {}
            }
            return;
        }

        if matches!(mode, MODE_GRACE | MODE_EXTEND) {
            self.enforce_hold_title_hidden("hold");
            // Watchdog for the title's adjacent visibility/state fields.
            let field = self.ui_field.load(Ordering::Acquire);
            if let Some(state_addr) = usize::try_from(field)
                .ok()
                .and_then(|field| field.checked_add(4))
                && let Some(state) = mem_read_u32(&self.host, state_addr)
                && state != 0
            {
                mem_write_u32(&self.host, state_addr, 0);
                if !self.ui_late_logged.swap(true, Ordering::AcqRel) {
                    self.log(&format!(
                        "wasted text: late title state cleared by watchdog (was {state:#x})"
                    ));
                }
            }
        }

        match mode {
            MODE_IDLE => {
                self.dead_since.store(now, Ordering::Release);
                let kind = self.death_type();
                self.taper_logged.store(false, Ordering::Release);
                self.after_skip.store(false, Ordering::Release);
                self.skip_requested.store(false, Ordering::Release);
                self.extend_start.store(0, Ordering::Release);
                self.hold_started.store(false, Ordering::Release);
                self.hold_requested.store(false, Ordering::Release);
                self.anchor_timer.store(0, Ordering::Release);
                self.anchor_real.store(0, Ordering::Release);
                self.ui_field.store(0, Ordering::Release);
                self.ui_shown_at.store(0, Ordering::Release);
                self.ui_hidden.store(false, Ordering::Release);
                self.ui_wait_logged.store(false, Ordering::Release);
                self.ui_late_logged.store(false, Ordering::Release);
                self.cam_fail_logged.store(false, Ordering::Release);
                self.cam_bone_fallback_logged
                    .store(false, Ordering::Release);
                self.cam_next_try_at.store(0, Ordering::Release);
                self.cam_tries.store(0, Ordering::Release);
                self.set_mode(MODE_GRACE);
                self.log(&format!("death: detected (type={kind})"));
            }
            MODE_GRACE => {
                let since = self.dead_since.load(Ordering::Acquire);
                if now.saturating_sub(since) >= self.grace_ms.load(Ordering::Relaxed) {
                    self.extend_start.store(now, Ordering::Release);
                    self.skip_requested.store(false, Ordering::Release);
                    self.set_mode(MODE_EXTEND);
                    let start = self.slowmo_start();
                    let held = self.slowmo_end();
                    self.set_time_scale(start);
                    self.log(&format!(
                        "death: extending; slowmo {start:.2} -> {held:.2} over {} ms then held for {} ms; waiting for WASTED end screen",
                        self.taper_ms.load(Ordering::Relaxed),
                        self.hold_ms.load(Ordering::Relaxed),
                    ));
                }
            }
            MODE_EXTEND => {
                let extend_start = self.extend_start.load(Ordering::Acquire);
                let extend_elapsed = now.saturating_sub(extend_start);
                let taper_ms = self.taper_ms.load(Ordering::Relaxed);
                let start = self.slowmo_start();
                let held = self.slowmo_end();
                let scale = taper_scale(start, held, extend_elapsed, taper_ms);
                self.set_time_scale(scale);
                if extend_elapsed >= taper_ms && !self.taper_logged.swap(true, Ordering::AcqRel) {
                    self.log(&format!(
                        "slowmo: ramp complete ({held:.2}x); holding for the rest of the hold"
                    ));
                }

                // The timer is held once the title's own WASTED end screen has
                // appeared (or after a fallback wait). That lets the giant title
                // show at its normal time, then we hold the death flow until
                // skip/timeout.
                if !self.hold_started.load(Ordering::Acquire) {
                    let requested = self.hold_requested.swap(false, Ordering::AcqRel);
                    if requested || extend_elapsed >= HOLD_FALLBACK_MS {
                        let anchor = self.game_timer();
                        self.anchor_timer.store(anchor, Ordering::Release);
                        self.anchor_real.store(now, Ordering::Release);
                        self.hold_started.store(true, Ordering::Release);
                        self.log(&format!(
                            "death: timer hold started ({}; title timer={anchor})",
                            if requested {
                                "end-screen UI seen"
                            } else {
                                "fallback"
                            }
                        ));
                    }
                }
                let hold_started = self.hold_started.load(Ordering::Acquire);
                let hold_elapsed = if hold_started {
                    now.saturating_sub(self.anchor_real.load(Ordering::Acquire))
                } else {
                    0
                };
                if hold_started {
                    self.camera_start();
                    self.camera_update();
                }

                // The title stays hidden during the extended hold; remember
                // whether we ever saw its UI field so skip can show it again.
                if self.ui_shown_at.load(Ordering::Acquire) == 0
                    && !self.ui_wait_logged.swap(true, Ordering::AcqRel)
                {
                    self.log("wasted text: waiting for the title UI");
                }

                if self.skip_requested.swap(false, Ordering::AcqRel) {
                    self.after_skip.store(true, Ordering::Release);
                    self.set_mode(MODE_SKIP_FADE);
                    self.set_time_scale(1.0);
                    self.fade_start.store(now, Ordering::Release);
                    self.log(&format!(
                        "death: skip; slowmo off, fading out over {} ms",
                        self.skip_fade_ms.load(Ordering::Relaxed)
                    ));
                } else if hold_started && hold_elapsed >= self.hold_ms.load(Ordering::Relaxed) {
                    self.camera_stop();
                    self.after_skip.store(false, Ordering::Release);
                    self.boost_until
                        .store(now.saturating_add(BOOST_HOLD_MS), Ordering::Release);
                    self.set_mode(MODE_BOOST);
                    self.set_time_scale(1.0);
                    self.log("death: timeout; hold complete, restoring 1.00x for respawn");
                }
            }
            MODE_SKIP_FADE => {
                self.set_time_scale(1.0);
                self.camera_update();
                let fade_ms = self.skip_fade_ms.load(Ordering::Relaxed);
                let fade_start = self.fade_start.load(Ordering::Acquire);
                let since = now.saturating_sub(fade_start);
                if since >= fade_ms {
                    self.camera_stop();
                    self.boost_until
                        .store(now.saturating_add(BOOST_HOLD_MS), Ordering::Release);
                    self.set_mode(MODE_BOOST);
                    self.log("death: skip fade done; releasing to respawn");
                }
            }
            MODE_BOOST => {
                self.set_time_scale(1.0);
                if now >= self.boost_until.load(Ordering::Acquire) {
                    if self.after_skip.load(Ordering::Acquire) {
                        self.fade_start.store(now, Ordering::Release);
                        self.set_mode(MODE_FADE_IN);
                        self.log("death: boost hold done; fading in");
                    } else {
                        self.set_mode(MODE_IDLE);
                        self.log("death: boost done, back to real timer");
                    }
                }
            }
            MODE_FADE_IN => {
                self.set_time_scale(1.0);
                if now.saturating_sub(self.fade_start.load(Ordering::Acquire))
                    >= self.fade_in_ms.load(Ordering::Relaxed)
                {
                    self.set_mode(MODE_IDLE);
                    self.log("death: fade in done");
                }
            }
            _ => {}
        }
    }

    fn on_key(&self, vk: u8, down: bool, _repeats: u16, _modifiers: u8) -> bool {
        // Arrow keys orbit the follow camera while it is active; they are not
        // consumed outside the hold.
        if self.cam_active.load(Ordering::Acquire)
            && self.alive.load(Ordering::Acquire)
            && self.enabled.load(Ordering::Acquire)
            && matches!(
                self.mode.load(Ordering::Acquire),
                MODE_EXTEND | MODE_SKIP_FADE
            )
        {
            let axis = match vk {
                VK_LEFT => Some((-1, 0)),
                VK_RIGHT => Some((1, 0)),
                VK_UP => Some((0, 1)),
                VK_DOWN => Some((0, -1)),
                _ => None,
            };
            if let Some((x, y)) = axis {
                if down {
                    if x != 0 {
                        self.cam_key_x.store(x, Ordering::Release);
                    }
                    if y != 0 {
                        self.cam_key_y.store(y, Ordering::Release);
                    }
                } else {
                    if x != 0 {
                        self.cam_key_x.store(0, Ordering::Release);
                    }
                    if y != 0 {
                        self.cam_key_y.store(0, Ordering::Release);
                    }
                }
                return true;
            }
        }
        false
    }

    fn on_gamepad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        if connected {
            // Only the connected slot writes the stick, and empty slots must
            // not wipe it: the host calls this for every one of the eight slots.
            self.cam_pad_slot.store(slot, Ordering::Release);
            self.cam_pad_x_bits
                .store(u64::from(pad.right_x.to_bits()), Ordering::Release);
            self.cam_pad_y_bits
                .store(u64::from(pad.right_y.to_bits()), Ordering::Release);
        } else if self.cam_pad_slot.load(Ordering::Acquire) == slot {
            // The active pad went away; release its stick.
            self.cam_pad_slot.store(u32::MAX, Ordering::Release);
            self.cam_pad_x_bits.store(0, Ordering::Release);
            self.cam_pad_y_bits.store(0, Ordering::Release);
        }
        // Skip is driven solely by the registered "skip" action, so rebinding
        // works and a held A button cannot skip on the first hold frame.
        0
    }

    fn on_mouse(&self, _buttons: u8, dx: i32, dy: i32, _wheel: i32) -> bool {
        if self.cam_active.load(Ordering::Acquire) && (dx != 0 || dy != 0) {
            self.cam_mouse_dx
                .fetch_add(i64::from(dx), Ordering::Relaxed);
            self.cam_mouse_dy
                .fetch_add(i64::from(dy), Ordering::Relaxed);
        }
        false
    }

    fn overlay(&self, surface: &Overlay) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }
        let mode = self.mode.load(Ordering::Acquire);
        let now = now_ms();
        match mode {
            MODE_SKIP_FADE => {
                let fade_ms = self.skip_fade_ms.load(Ordering::Relaxed).max(1);
                let elapsed = now.saturating_sub(self.fade_start.load(Ordering::Acquire));
                self.black(surface, elapsed as f32 / fade_ms as f32);
            }
            MODE_BOOST => {
                if self.after_skip.load(Ordering::Acquire) {
                    self.black(surface, 1.0);
                }
            }
            MODE_FADE_IN => {
                let fade_ms = self.fade_in_ms.load(Ordering::Relaxed);
                let elapsed = now.saturating_sub(self.fade_start.load(Ordering::Acquire));
                let alpha = if fade_ms == 0 {
                    0.0
                } else {
                    1.0 - elapsed.min(fade_ms) as f32 / fade_ms as f32
                };
                self.black(surface, alpha);
            }
            _ => {}
        }
    }

    fn shutdown(&self) {
        self.camera_stop();
        self.alive.store(false, Ordering::Release);
        HOOK_GATE.store(0, Ordering::Release);
        self.log("wasted-extender shutting down");
    }
}

declare_mod!(WastedExtender);

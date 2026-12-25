//! The section camera: while the studio is open the picture the title is about to draw is replaced by ours, a camera
//! that frames the part of the body the open section is about (feet for shoes, wrist for watches ...), on the preview
//! copy (or the player when there is none). No script camera is made; the title's cameras keep running underneath and
//! are back the moment the studio closes.
//!
//! Ported from Modmee 0.26.2 (GPL-3.0, creator.inc "the view": cv_frame_cb, cv_hook_install, cv_hook2_install,
//! cc_cam_view). The title writes its final camera picture in one place (a 15-byte routine at S_CAM_FINAL_SET that
//! copies a frame into the final frame); a stub there runs the copy and then `frame_cb` on the final frame. A second
//! stub, where the title hands that final frame on each frame (S_CAM_TO_VIEW), writes ours over it just before.
//!
//! Threads: `frame_cb` runs on the title's camera threads; `tick` (targets, framing) runs on the script thread through
//! VISE. They share only atomics. Lamps (Modmee's S_DRAW_LIGHT) are not ported.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering::*};
use std::sync::Mutex;

const S_CAM_FINAL_SET: (usize, [u8; 16]) =
    (0x05DB_2BD0, [0x48, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x66, 0xa3, 0x27, 0x04, 0xe9, 0xd1, 0xcc, 0x5f, 0xff, 0xcc]);
const S_CAM_TO_VIEW: (usize, [u8; 16]) =
    (0x00A8_1B08, [0x48, 0x8d, 0x15, 0x31, 0xb4, 0x5a, 0x09, 0x48, 0x89, 0xf9, 0xe8, 0x99, 0xdd, 0x92, 0x04, 0x48]);
/// The final camera frame and the routine that copies a frame into it (both referenced by the sites' own code).
const FINAL_RVA: usize = pengvin_mod::title::CAMERA;
const COPY_RVA: usize = 0x053A_F8B0;

/// Our picture is written (the studio is open and a target is framed).
static ON: AtomicBool = AtomicBool::new(false);
/// Hooks: 0 not tried, 1 in place, 2 refused (never tried again this run).
static HOOKED: AtomicU8 = AtomicU8::new(0);
static FRAMES: AtomicU32 = AtomicU32::new(0);

/// What the camera circles (world), where it sits around it (radians), how far (m), the angle (degrees), and how far
/// sideways (a share of the distance) so the target stands left of the studio panel.
static TX: AtomicU32 = AtomicU32::new(0);
static TY: AtomicU32 = AtomicU32::new(0);
static TZ: AtomicU32 = AtomicU32::new(0);
static HEAD: AtomicU32 = AtomicU32::new(0);
static PITCH: AtomicU32 = AtomicU32::new(0);
static DIST: AtomicU32 = AtomicU32::new(0x4000_0000); // 2.0
static FOV: AtomicU32 = AtomicU32::new(0x4200_0000); // 32.0
static SIDE: AtomicU32 = AtomicU32::new(0);
/// Card capture running: the target is centred in the title frame (no sideways shift). The shift only makes room for
/// our panel, which is not in the captured frame, and with it the crop reached the title's minimap in the bottom-left
/// corner (run 20, 12-10: a light-blue box in the upper and legs cards; no HUD-hide native is known, findings/C).
pub static CAPTURE_CENTRED: AtomicBool = AtomicBool::new(false);
static NEAR: AtomicU32 = AtomicU32::new(0x3D4C_CCCD); // 0.05
static FAR: AtomicU32 = AtomicU32::new(0);

fn ld(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Relaxed))
}
fn st(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Relaxed);
}

/// Where the picture is between frames: it moves a part of the way to where it was asked to be each frame, so a
/// change of section glides instead of jumping (Modmee's ease 0.30).
struct Ease {
    h: f32,
    p: f32,
    d: f32,
    t: [f32; 3],
    last_ms: u64,
    primed: bool,
}
static EASE: Mutex<Ease> = Mutex::new(Ease { h: 0.0, p: 0.0, d: 0.0, t: [0.0; 3], last_ms: 0, primed: false });
const EASE_K: f32 = 0.30;

/// When the eased framing last moved more than `STILL_EPS_M` in one picture, and when a picture was last written
/// (GetTickCount64 ms). The card capture shoots only after the camera stood still a while (`still_ms`).
static LAST_MOVE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_WRITE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// 2 mm at the target (about 0.4 card pixels in the head view).
const STILL_EPS_M: f32 = 0.002;

/// The card capture holds the framing still while it works (`hold`): the target is no longer re-read from the bones
/// each tick, so the copy's idle sway moves the copy, not the whole picture (run 12, 12-10: "base head failed
/// (unstable)" three times, the camera following the head bone by a few cm). `HELD_VIEW` = the view the held
/// framing belongs to (255 none yet).
static HOLD: AtomicBool = AtomicBool::new(false);
static HELD_VIEW: AtomicU8 = AtomicU8::new(255);
static HELD_AIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HELD_AIM_OVERRIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const SET_ENTITY_HEADING: u64 = 0xBA3B9AE430D463F9;
/// Turntable base heading (radians) latched when the studio opens so horizontal rotation spins the
/// preview character instead of orbiting the camera into nearby walls/furniture.
static TURNTABLE_BASE: AtomicU32 = AtomicU32::new(0);
static TURNTABLE_LOCKED: AtomicBool = AtomicBool::new(false);

/// The owner switched the section camera off from the menu (Numpad * or a long L3 press; owner 12-10 run 12: hair
/// partly missing while our camera draws). Until toggled again or the menu closes.
static USER_OFF: AtomicBool = AtomicBool::new(false);

fn now_ms() -> u64 {
    crate::mem::tick_ms()
}

/// Called by both stubs with the title's final frame (floats). Writes ours over it while `ON`.
unsafe extern "win64" fn frame_cb(frame: *mut f32) {
    if !ON.load(Acquire) || frame.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: the title's final camera frame (at least 0x2c floats, Modmee reads that many), ours to change here.
        let m = unsafe { std::slice::from_raw_parts_mut(frame, 0x2c) };
        write_frame(m);
    });
}

fn write_frame(m: &mut [f32]) {
    let (wh, wp, wd, fov) = (ld(&HEAD), ld(&PITCH), ld(&DIST), ld(&FOV));
    let wt = [ld(&TX), ld(&TY), ld(&TZ)];
    if !(wh + wp + wd + fov + wt[0] + wt[1] + wt[2]).is_finite() || wd <= 0.1 || !(5.0..=90.0).contains(&fov) {
        return;
    }
    let (h, p, d, t) = {
        let Ok(mut e) = EASE.try_lock() else { return }; // non-blocking on camera thread: skip frame rather than stall
        let ms = now_ms();
        let far_jump = (0..3).map(|i| (wt[i] - e.t[i]).powi(2)).sum::<f32>() >= 1.0;
        let snap = !e.primed || ms.saturating_sub(e.last_ms) > 400 || far_jump;
        e.last_ms = ms;
        e.primed = true;
        let k = if snap { 1.0 } else { EASE_K };
        let dh = (wh - e.h + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        // how far this picture moves the camera: the turn and tilt at the target's distance, the dolly, the target
        let step = (dh * k * e.d).abs().max(((wp - e.p) * k * e.d).abs()).max(((wd - e.d) * k).abs()).max((0..3).map(|i| ((wt[i] - e.t[i]) * k).abs()).fold(0.0, f32::max));
        if snap || !(step < STILL_EPS_M) {
            LAST_MOVE_MS.store(ms, Relaxed);
        }
        LAST_WRITE_MS.store(ms, Relaxed);
        e.h = if snap { wh } else { e.h + dh * k };
        e.p += (wp - e.p) * k;
        e.d += (wd - e.d) * k;
        for i in 0..3 {
            e.t[i] += (wt[i] - e.t[i]) * k;
        }
        (e.h, e.p, e.d, e.t)
    };
    // from the target to the camera; the camera looks back along it
    let out = [p.cos() * h.cos(), p.cos() * h.sin(), p.sin()];
    let f = [-out[0], -out[1], -out[2]];
    let mut r = [f[1], -f[0], 0.0f32]; // forward x up(0,0,1)
    let rl = (r[0] * r[0] + r[1] * r[1]).sqrt();
    if rl <= 1e-4 {
        return;
    }
    r[0] /= rl;
    r[1] /= rl;
    let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    let sd = ld(&SIDE) * d;
    // the frame's position is relative to a world origin packed in m[15] (two i16, 32 m units)
    let w = m[15].to_bits();
    let (ox, oy) = (32.0 * (w & 0xffff) as u16 as i16 as f32, 32.0 * (w >> 16) as u16 as i16 as f32);
    for i in 0..3 {
        m[i] = r[i];
        m[4 + i] = f[i];
        m[8 + i] = u[i];
    }
    m[12] = t[0] + out[0] * d + r[0] * sd - ox;
    m[13] = t[1] + out[1] * d + r[1] * sd - oy;
    m[14] = t[2] + out[2] * d;
    m[20] = fov;
    // near plane from the eased distance (the user's zoom included): a close zoom is not clipped (owner 12-12: "bring the
    // camera very close and see high detail")
    m[21] = ld(&NEAR).min((d - 0.9).max(0.015));
    let fc = ld(&FAR);
    if fc > 0.5 {
        m[22] = fc;
    }
    // Parlor-calibrated DOF (ev=scene_cam): 0.5 near planes, 0.1 m near-focus floor, 200 m far range,
    // f/3000 pinhole infinite DOF, and m[31] = 10.0 so face/eyes close-ups stay razor sharp.
    for v in &mut m[16..20] {
        *v = 0.5;
    }
    m[23] = 1.0;
    m[24] = 0.1;
    m[25] = 1.0;
    m[26] = 200.0;
    m[27] = 1.0;
    m[28] = 3000.0;
    m[29] = ((d - 0.10).max(0.05).powi(2) + sd * sd).sqrt();
    m[30] = 1.0;
    m[31] = 10.0;
    m[32] = 300.0;
    for v in &mut m[33..=40] {
        *v = 0.0;
    }
    FRAMES.fetch_add(1, Relaxed);
}

fn put(c: &mut Vec<u8>, b: &[u8]) {
    c.extend_from_slice(b);
}
fn imm(c: &mut Vec<u8>, v: u64) {
    c.extend_from_slice(&v.to_le_bytes());
}

fn site_ok(base: usize, s: &(usize, [u8; 16])) -> bool {
    let mut b = [0u8; 16];
    crate::mem::bytes(base + s.0, &mut b) && b == s.1
}

/// Puts both stubs in place once per run (on the first studio opening that wants the camera). Returns whether they are.
fn ensure_hooks(base: usize) -> bool {
    match HOOKED.load(Acquire) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let r = install(base);
    match &r {
        Ok(()) => {
            HOOKED.store(1, Release);
            crate::preview_copy::note("cam_hooked", "final frame and hand-over stubs in place");
        }
        Err(e) => {
            HOOKED.store(2, Release);
            crate::preview_copy::note("cam_refused", e);
        }
    }
    r.is_ok()
}

fn install(base: usize) -> Result<(), String> {
    if base == 0 || !site_ok(base, &S_CAM_FINAL_SET) || !site_ok(base, &S_CAM_TO_VIEW) {
        return Err("the title's camera routines are not what this build expects".into());
    }
    let (fin, cp, cb) = ((base + FINAL_RVA) as u64, (base + COPY_RVA) as u64, frame_cb as unsafe extern "win64" fn(*mut f32) as usize as u64);
    // 1: the whole 15-byte routine (rcx = the frame to copy): copy it into the final frame, then ours over it
    let mut s1 = Vec::new();
    put(&mut s1, &[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
    put(&mut s1, &[0x48, 0x89, 0xCA]); // mov rdx, rcx
    put(&mut s1, &[0x48, 0xB9]);
    imm(&mut s1, fin); // mov rcx, final
    put(&mut s1, &[0x48, 0xB8]);
    imm(&mut s1, cp); // mov rax, copy
    put(&mut s1, &[0xFF, 0xD0]); // call rax
    put(&mut s1, &[0x48, 0xB9]);
    imm(&mut s1, fin); // mov rcx, final
    put(&mut s1, &[0x48, 0xB8]);
    imm(&mut s1, cb); // mov rax, frame_cb
    put(&mut s1, &[0xFF, 0xD0]); // call rax
    put(&mut s1, &[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 28h; ret
    let at1 = base + S_CAM_FINAL_SET.0;
    let stub1 = crate::hook::place(at1, &s1)?;
    // 2: mid-routine (lea rdx,[final]; mov rcx,rdi; call copy): ours over the final frame first, then those three
    let at2 = base + S_CAM_TO_VIEW.0;
    let mut s2 = Vec::new();
    put(&mut s2, &[0x48, 0xB9]);
    imm(&mut s2, fin); // mov rcx, final
    put(&mut s2, &[0x48, 0xB8]);
    imm(&mut s2, cb); // mov rax, frame_cb
    put(&mut s2, &[0xFF, 0xD0]); // call rax
    put(&mut s2, &[0x48, 0xBA]);
    imm(&mut s2, fin); // mov rdx, final
    put(&mut s2, &[0x48, 0x89, 0xF9]); // mov rcx, rdi
    put(&mut s2, &[0x48, 0xB8]);
    imm(&mut s2, cp); // mov rax, copy
    put(&mut s2, &[0xFF, 0xD0]); // call rax
    put(&mut s2, &[0xFF, 0x25, 0, 0, 0, 0]);
    imm(&mut s2, (at2 + 15) as u64); // jmp back after the three
    let stub2 = crate::hook::place(at2, &s2)?;
    let jump = |to: usize, pad: u8| {
        let mut j = vec![0xFF, 0x25, 0, 0, 0, 0];
        j.extend_from_slice(&(to as u64).to_le_bytes());
        j.push(pad);
        j
    };
    let patches = [
        crate::hook::Patch { at: at1, expected: S_CAM_FINAL_SET.1[..15].to_vec(), new: jump(stub1, 0xCC), what: "camera final frame" },
        crate::hook::Patch { at: at2, expected: S_CAM_TO_VIEW.1[..15].to_vec(), new: jump(stub2, 0x90), what: "camera hand-over" },
    ];
    crate::hook::write_live(&patches).map(|_| ()).map_err(|e| e.reason)
}

/// A framing: what is looked at and from where.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum View {
    Whole,
    Upper,
    Legs,
    Feet,
    Head,
    Face,
    Neck,
    Ear,
    Wrist,
    Hand,
    Hips,
    /// The nail salon's camera (owner 12-11): straight down over both hands, fov 14 (nails_cam_logic.rs).
    Nails,
    /// Hats and helmets (owner 12-12: "the hat isn't the focus ... the hat camera should be raised a bit"). Last, so
    /// the views' numbers (card capture codes) stay as they were.
    Hat,
    /// A watch: the left wrist, from the left (owner 12-12).
    LeftWrist,
    /// Tight front pelvis close-up framing (M12).
    PelvisClose,
    /// Mascot/fur tails: rear 3/4 pelvis view (B09).
    Tail,
}

/// The framing a catalog category is about (owner 2026-12-10: "shoes should bring me to foot cam", "showing the wrist
/// when looking at watches").
pub fn view_of(category: &str) -> View {
    // an item's tattoo category ("Left Arm Tattoos") frames as its area chip ("Left Arm")
    if let Some(area) = category.strip_suffix(" Tattoos") {
        return view_of(area);
    }
    if let Some(v) = cac_core::addon::category_view(category).and_then(view_from) {
        return v;
    }
    match category {
        "Shoes" | "Socks" | "Feet" | "Toenails" | "Pedicure" => View::Feet,
        "Pants" | "Shorts" | "Skirts" | "Leggings" => View::Legs,
        "Underwear" | "Bikini Bottoms & Leggings" => View::Hips,
        "Bags" => View::Whole,
        "Watches" | "Left Wrist" | "Right Wrist" => View::LeftWrist,
        "Bracelets" => View::Wrist,
        // owner 12-10 (run 11): gloves gave the watch view; a glove is the whole hand
        "Gloves" => View::Hand,
        "Rings" => View::Hand,
        "Nails" | "Fingernails" | "Manicure" => View::Nails,
        "Piercings & Earrings" | "Headphones & Earbuds" => View::Ear,
        "Necklaces & Chains" => View::Neck,
        // the Hair tab's colour wheel chip (owner 12-12: "hair color editing should give me a head cam")
        "Hats & Caps" | "Helmets" => View::Hat,
        "Glasses" | "Masks" | "Hairstyles" | "Hair Color" | "Any colour" => View::Head,
        "Makeup" | "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Brows" | "Lashes" | "Eyebrows" | "Face Piercings" | "Facial Hair" | "Facial Hair & Brow Color" | "Grills" | "Grillz Color" => View::Face,
        // tattoo area chips (ui models::chip_of)
        "Left Leg" | "Right Leg" | "Back of Left Leg" | "Back of Right Leg" => View::Legs,
        "Neck" => View::Neck,
        "Face" => View::Face,
        "Bras & Bikinis" => View::Whole,
        "Tails" => View::Tail,
        "Outfits" | "Outfits & Uniforms" | "Dresses & Jumpsuits" | "Coveralls & Unitards" | "Bodysuits & Swimsuits" | "Animal Suits" | "Full Suits" | "Tattoos" => View::Whole,
        _ => View::Upper,
    }
}

/// The framing of a whole tab ("All" chosen, no single category), by the tab's label (owner 2026-12-10: Hair with
/// "All" kept the last view, only "Hairstyles" brought the head in).
pub fn view_of_tab(tab: &str) -> View {
    match tab {
        "Hair" | "Headwear" => View::Head,
        // owner 12-13: the Eyes tab frames the face close-up, as the face jewelry does
        "Face" | "Eyes" | "Makeup & Nails" => View::Face,
        "Clothing" => View::Upper,
        _ => View::Whole,
    }
}

/// The section the studio shows: 255 none (closed, or the camera not wanted). Set by the overlay each tick.
pub static WANT_VIEW: AtomicU8 = AtomicU8::new(255);

pub fn view_index(v: View) -> u8 {
    v as u8
}

pub fn view_from(i: u8) -> Option<View> {
    use View::*;
    [Whole, Upper, Legs, Feet, Head, Face, Neck, Ear, Wrist, Hand, Hips, Nails, Hat, LeftWrist, PelvisClose, Tail].get(i as usize).copied()
}

pub static ENABLED: AtomicBool = AtomicBool::new(false);

/// The side the section is seen from (radians around the character from its front; f32 bits), set with WANT_VIEW by
/// the overlay (owner 12-10 run 11: back tattoos "doesn't bring me to the back view like it should").
pub static WANT_FACING: AtomicU32 = AtomicU32::new(0);
/// The studio's stage (between the rail and the panel) as the overlay laid it out this frame: its horizontal centre
/// as a share of the screen width, and the screen's aspect (f32 bits; 0 = not known, the view's own share is used).
pub static STAGE_CX: AtomicU32 = AtomicU32::new(0);
pub static STAGE_ASPECT: AtomicU32 = AtomicU32::new(0);
/// The card capture's aim bone (owner 12-11: a tattoo's own place): low 32 bits the bone id, high 32 the distance (f32
/// bits); 0 = the view's own framing. Seen from the front plus `WANT_FACING`.
pub static AIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The menu's aim while a tattoo is hovered (same word as `AIM`); `AIM` takes it when the card capture is idle.
pub static MENU_AIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The menu's parlor override while a tattoo is hovered (same word as `AIM_OVERRIDE`).
pub static MENU_AIM_OVERRIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Fine-grained parlor tattoo azimuth, distance, vertical offset & raw-joint override, packed into a `u64`
/// (0 = legacy quadrant/view default):
/// bit 0 = valid flag, bits 1..33 = azimuth in milliradians (`i32` as `u32`, 0 = front, + = ped left, - = ped right),
/// bits 33..49 = distance in millimetres (`u16`, 0 = keep bone/view distance),
/// bits 49..57 = vertical target offset in centimetres (`i8` as `u8`, 0 = none),
/// bit 57 = raw bone joint flag (1 = aim directly at bone joint without `limb_end` lerp).
pub static AIM_OVERRIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_FACING: AtomicU32 = AtomicU32::new(0);
static LAST_AIM_OVERRIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Packs azimuth, optional distance, vertical offset (`dz_m` metres), and `raw_bone` flag for `AIM_OVERRIDE`.
pub fn pack_aim_override_ext(az_rad: f32, dist_m: Option<f32>, dz_m: f32, raw_bone: bool) -> u64 {
    let mrad = (az_rad * 1000.0).round().clamp(i32::MIN as f32, i32::MAX as f32) as i32 as u32;
    let dmm = dist_m
        .filter(|d| d.is_finite() && *d > 0.0)
        .map_or(0u16, |d| (d * 1000.0).round().clamp(1.0, u16::MAX as f32) as u16);
    let dz_cm = if dz_m.is_finite() {
        (dz_m * 100.0).round().clamp(i8::MIN as f32, i8::MAX as f32) as i8 as u8
    } else {
        0u8
    };
    1u64
        | (u64::from(mrad) << 1)
        | (u64::from(dmm) << 33)
        | (u64::from(dz_cm) << 49)
        | (u64::from(raw_bone) << 57)
}

/// Unpacks `AIM_OVERRIDE` into `(az_rad, Option<dist_m>)`, or `None` when unset (legacy quadrant/view default).
pub fn unpack_aim_override(v: u64) -> Option<(f32, Option<f32>)> {
    let (az, dist, _, _) = unpack_aim_override_ext(v)?;
    Some((az, dist))
}

/// Unpacks `AIM_OVERRIDE` into `(az_rad, Option<dist_m>, dz_m, raw_bone)`, or `None` when unset.
pub fn unpack_aim_override_ext(v: u64) -> Option<(f32, Option<f32>, f32, bool)> {
    if v & 1 == 0 {
        return None;
    }
    let mrad = ((v >> 1) & 0xFFFF_FFFF) as u32 as i32;
    let dmm = ((v >> 33) & 0xFFFF) as u16;
    let dz_cm = ((v >> 49) & 0xFF) as u8 as i8;
    let raw_bone = ((v >> 57) & 1) != 0;
    let az_rad = mrad as f32 / 1000.0;
    let dist_m = (dmm != 0).then(|| f32::from(dmm) / 1000.0);
    let dz_m = f32::from(dz_cm) / 100.0;
    Some((az_rad, dist_m, dz_m, raw_bone))
}

/// The side a category is shown from: the back for back tattoos, the arm's own side for arm tattoos, else the front.
/// Left = the character's left; the sign follows the frame's heading (positive turns counter-clockwise, z up: from the
/// front towards the character's left). UNVERIFIED in the title: the two arms may come out swapped.
pub fn facing_of(category: &str) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    match category {
        "Back" | "Back of Left Leg" | "Back of Right Leg" | "Back Tattoos" | "Back of Left Leg Tattoos" | "Back of Right Leg Tattoos" => PI,
        // bags hang on the back (12-14 capture: 199 of 202 Bags cards from the front showed no bag at all)
        "Bags" => PI,
        // watches and left-wrist bracelets sit on the left wrist; right-wrist bangles/bracelets on the right wrist
        "Left Arm" | "Left Arm Tattoos" | "Watches" | "Left Wrist" => FRAC_PI_2,
        "Right Arm" | "Right Arm Tattoos" | "Right Wrist" => -FRAC_PI_2,
        _ => 0.0,
    }
}
static LAST_VIEW: AtomicU8 = AtomicU8::new(255);

/// The player's own turn of the section camera (right stick, mouse drag) and zoom (triggers, wheel): yaw and pitch
/// offsets in radians, zoom a distance factor. Back to none on each new section.
static USER_YAW: AtomicU32 = AtomicU32::new(0);
static USER_CAM_YAW: AtomicU32 = AtomicU32::new(0);
static USER_PITCH: AtomicU32 = AtomicU32::new(0);
static USER_ZOOM: AtomicU32 = AtomicU32::new(0x3F80_0000); // 1.0
static USER_Z: AtomicU32 = AtomicU32::new(0);

/// Whether the section camera is drawing now (the overlay then sends the stick and triggers here, not to the menu).
pub fn active() -> bool {
    ON.load(Relaxed)
}

/// Turns the section camera by (dyaw, dpitch) radians and scales its distance by `zoom` (above 1 farther).
pub fn orbit(dyaw: f32, dpitch: f32, zoom: f32) {
    if !(dyaw.is_finite() && dpitch.is_finite() && zoom.is_finite() && zoom > 0.0) {
        return;
    }
    st(&USER_YAW, (ld(&USER_YAW) + dyaw).rem_euclid(std::f32::consts::TAU));
    st(&USER_PITCH, (ld(&USER_PITCH) + dpitch).clamp(-0.6, 1.1));
    st(&USER_ZOOM, (ld(&USER_ZOOM) * zoom).clamp(0.08, 2.5));
}

/// Moves the physical section camera around the character in the world by `dyaw` radians (positive = right).
pub fn orbit_cam(dyaw: f32) {
    if !dyaw.is_finite() || dyaw == 0.0 {
        return;
    }
    st(&USER_CAM_YAW, (ld(&USER_CAM_YAW) + dyaw).rem_euclid(std::f32::consts::TAU));
}

/// Moves the section camera's target vertically by `dz` metres (positive = up, clamped to ±0.90 m).
pub fn pan_z(dz: f32) {
    if !dz.is_finite() || dz == 0.0 {
        return;
    }
    st(&USER_Z, (ld(&USER_Z) + dz).clamp(-0.90, 0.90));
}

pub(crate) fn orbit_reset() {
    st(&USER_YAW, 0.0);
    st(&USER_CAM_YAW, 0.0);
    st(&USER_PITCH, 0.0);
    st(&USER_ZOOM, 1.0);
    st(&USER_Z, 0.0);
}

/// As `orbit_reset`, and the wanted side (`WANT_FACING`) is applied again on the next tick even when it did not change
/// (the card capture's reset must not lose a tattoo's turn).
pub(crate) fn orbit_reset_refacing() {
    orbit_reset();
    LAST_FACING.store(u32::MAX, Relaxed);
}

/// The card capture's hold (see `HOLD`): on, the framing of the view shown now is kept as it is; off, the camera
/// follows the bones again from the next tick.
pub fn hold(on: bool) {
    // Always invalidate HELD_VIEW / HELD_AIM on hold transitions so a new capture shot on the same View (e.g. front->back)
    // re-reads cam_frame, WANT_FACING, AIM and AIM_OVERRIDE on the next tick.
    HELD_VIEW.store(255, Relaxed);
    HELD_AIM.store(u64::MAX, Relaxed);
    HELD_AIM_OVERRIDE.store(u64::MAX, Relaxed);
    HOLD.store(on, Release);
}

/// Save load starting: immediately disable `ON` and `HOLD` so `frame_cb` cannot touch camera matrices during save load.
pub fn on_save_load() {
    ON.store(false, Release);
    HOLD.store(false, Release);
    HELD_VIEW.store(255, Relaxed);
    HELD_AIM.store(0, Relaxed);
    HELD_AIM_OVERRIDE.store(0, Relaxed);
}

/// How long the camera's picture has stood still (ms), None while it is not drawing or moved in the last picture.
pub fn still_ms() -> Option<u64> {
    let now = now_ms();
    if !ON.load(Relaxed) || now.saturating_sub(LAST_WRITE_MS.load(Relaxed)) > 400 {
        return None;
    }
    Some(now.saturating_sub(LAST_MOVE_MS.load(Relaxed)))
}

/// The owner's live switch (menu open): flips the camera off or back on; returns whether it is on now.
pub fn toggle_user() -> bool {
    !USER_OFF.fetch_xor(true, Relaxed)
}

/// The menu closed: the next opening has the camera again.
pub fn user_reset() {
    USER_OFF.store(false, Relaxed);
}

/// Whether the owner left the camera on (it may still be off for other reasons).
pub fn user_on() -> bool {
    !USER_OFF.load(Relaxed)
}

/// `SHAPETEST::START_EXPENSIVE_SYNCHRONOUS_SHAPE_TEST_LOS_PROBE` / `GET_SHAPE_TEST_RESULT` (natives.1.0.2.1.json)
const START_LOS_PROBE: u64 = 0x5CE1_AA79_C886_F927;
const GET_SHAPE_RESULT: u64 = 0xAEF7_04E2_1217_5383;

/// Packed 16-byte RAGE 9 Vector3 (`x | y << 32`, `z`), matching `photo_spot.rs`.
fn v3_arg(p: [f32; 3]) -> [u64; 2] {
    [u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32), u64::from(p[2].to_bits())]
}

/// Raycasts from `target` toward `cam_pos` against world geometry, vehicles and props (flags 1|2|16, ignoring peds).
/// Returns the safe distance (pulled 0.18 m in front of any hit) or `dist` if clear.
fn collide_dist(target: [f32; 3], cam_pos: [f32; 3], dist: f32) -> f32 {
    static CACHE: std::sync::Mutex<Option<([f32; 3], [f32; 3], f32, u64)>> = std::sync::Mutex::new(None);
    let now = now_ms();
    if let Ok(g) = CACHE.lock() {
        if let Some((ct, cc, cd, at)) = *g {
            let moved = (target[0] - ct[0]).abs() + (target[1] - ct[1]).abs() + (target[2] - ct[2]).abs()
                + (cam_pos[0] - cc[0]).abs() + (cam_pos[1] - cc[1]).abs() + (cam_pos[2] - cc[2]).abs();
            if moved < 0.01 && now.saturating_sub(at) < 100 {
                return cd.min(dist);
            }
        }
    }
    let [a1, b1] = v3_arg(target);
    let [a2, b2] = v3_arg(cam_pos);
    let Ok(Some(r)) = crate::guard::guarded(|| {
        crate::vise_link::invoke(
            START_LOS_PROBE,
            &[
                a1, b1, a2, b2,
                19,   // world (1) | vehicles (2) | objects/props (16); ignores peds (4/8)
                0, 0, // ignoreEntity (128-bit Entity)
                4,    // options
            ],
        )
    }) else {
        return dist;
    };
    let handle = r[0];
    if handle == 0 {
        return dist;
    }
    #[repr(C, align(16))]
    struct Out {
        hit: [u32; 4],
        end: [f32; 4],
        norm: [f32; 4],
        ent: [u64; 2],
    }
    let mut o = Out { hit: [0; 4], end: [0.0; 4], norm: [0.0; 4], ent: [0; 2] };
    let Ok(Some(sr)) = crate::guard::guarded(|| {
        crate::vise_link::invoke(
            GET_SHAPE_RESULT,
            &[
                handle,
                std::ptr::addr_of_mut!(o.hit) as u64,
                std::ptr::addr_of_mut!(o.end) as u64,
                std::ptr::addr_of_mut!(o.norm) as u64,
                std::ptr::addr_of_mut!(o.ent) as u64,
            ],
        )
    }) else {
        return dist;
    };
    let status = sr[0] as u32;
    let mut out = dist;
    if status == 2 && (o.hit[0] & 1) != 0 {
        let dx = o.end[0] - target[0];
        let dy = o.end[1] - target[1];
        let dz = o.end[2] - target[2];
        let hd = (dx * dx + dy * dy + dz * dz).sqrt();
        if hd.is_finite() && hd < dist {
            out = (hd - 0.18).max(0.42);
        }
    }
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((target, cam_pos, out, now));
    }
    out
}

/// Nail cards on the player in the salon (`card_capture_target = player`): the title's own camera passes through, ours
/// never writes a frame.
pub static GAME_CAMERA: AtomicBool = AtomicBool::new(false);

/// On the script thread (VISE tick): frames the preview copy (else the player) for the wanted section.
pub fn tick(base: usize, target: Option<(u64, u64)>) {
    let want = view_from(WANT_VIEW.load(Relaxed)).filter(|_| ENABLED.load(Relaxed) && !USER_OFF.load(Relaxed) && !GAME_CAMERA.load(Relaxed));
    let (Some(view), Some(h)) = (want, target) else {
        ON.store(false, Relaxed);
        LAST_VIEW.store(255, Relaxed);
        TURNTABLE_LOCKED.store(false, Relaxed);
        return;
    };
    if !ensure_hooks(base) {
        return;
    }
    let cur_facing = WANT_FACING.load(Relaxed);
    let cur_aim = AIM.load(Relaxed);
    let cur_ovr = AIM_OVERRIDE.load(Relaxed);
    let pose_ready = crate::anim_play::pose_settled(h);
    // held by the card capture and this view/facing/aim already framed (after any held pose settled): keep the picture where it is
    if HOLD.load(Acquire)
        && pose_ready
        && HELD_VIEW.load(Relaxed) == view as u8
        && LAST_VIEW.load(Relaxed) == view as u8
        && ON.load(Relaxed)
        && cur_facing == LAST_FACING.load(Relaxed)
        && cur_aim == HELD_AIM.load(Relaxed)
        && cur_ovr == HELD_AIM_OVERRIDE.load(Relaxed)
    {
        return;
    }
    let Some(f) = crate::cam_frame::framing(h, view) else {
        ON.store(false, Release);
        return;
    };
    if HOLD.load(Acquire) && pose_ready {
        HELD_VIEW.store(view as u8, Relaxed);
        HELD_AIM.store(cur_aim, Relaxed);
        HELD_AIM_OVERRIDE.store(cur_ovr, Relaxed);
    } else {
        HELD_VIEW.store(255, Relaxed);
    }
    let shown = LAST_VIEW.swap(view as u8, Relaxed);
    let turned = LAST_FACING.swap(cur_facing, Relaxed) != cur_facing;
    let ovr_changed = LAST_AIM_OVERRIDE.swap(cur_ovr, Relaxed) != cur_ovr;
    if shown != view as u8 || turned || ovr_changed {
        orbit_reset();
        if unpack_aim_override(cur_ovr).is_none() {
            st(&USER_YAW, f32::from_bits(cur_facing).rem_euclid(std::f32::consts::TAU));
        }
    }
    let tz = f.target[2] + ld(&USER_Z);
    st(&TX, f.target[0]);
    st(&TY, f.target[1]);
    st(&TZ, tz);
    let dist = f.dist * ld(&USER_ZOOM);
    let user_yaw = ld(&USER_YAW);
    if CAPTURE_CENTRED.load(Relaxed) {
        TURNTABLE_LOCKED.store(false, Relaxed);
        st(&HEAD, f.head + user_yaw);
    } else {
        // Turntable mode: latch the initial clear camera heading so right-stick / mouse turn rotates the
        // preview character in place while left-stick horizontal can optionally orbit the physical camera
        // around the character (clamped by `collide_dist` against walls/furniture). Only rotate the preview
        // copy (never the live player ped), and only invoke SET_ENTITY_HEADING when the heading changes.
        static LAST_PED_HEAD: std::sync::Mutex<Option<((u64, u64), f32)>> = std::sync::Mutex::new(None);
        if !TURNTABLE_LOCKED.swap(true, Relaxed) {
            st(&TURNTABLE_BASE, f.front);
            if let Ok(mut lp) = LAST_PED_HEAD.lock() {
                *lp = None;
            }
        }
        let base_head = ld(&TURNTABLE_BASE);
        let cam_head = (base_head + ld(&USER_CAM_YAW)).rem_euclid(std::f32::consts::TAU);
        st(&HEAD, cam_head);
        if crate::target::status().copy != 0 {
            let view_off = f.head - f.front;
            let ped_heading = (base_head - std::f32::consts::FRAC_PI_2 - view_off - user_yaw).rem_euclid(std::f32::consts::TAU);
            let need = LAST_PED_HEAD
                .lock()
                .ok()
                .is_none_or(|lp| lp.is_none_or(|(lh, la)| lh != h || (la - ped_heading).abs() > 1e-4));
            if need {
                let _ = crate::vise_link::invoke(SET_ENTITY_HEADING, &[h.0, h.1, u64::from(ped_heading.to_bits())]);
                if let Ok(mut lp) = LAST_PED_HEAD.lock() {
                    *lp = Some((h, ped_heading));
                }
            }
        }
    }
    // the nail salon view looks 85 degrees down (nails_cam_logic.rs): its own higher limit; every other view 1.2 rad
    let top = if f.pitch > 1.2 { 1.5 } else { 1.2 };
    let pitch = (f.pitch + ld(&USER_PITCH)).clamp(-0.6, top);
    st(&PITCH, pitch);
    let (cx, aspect) = (f32::from_bits(STAGE_CX.load(Relaxed)), f32::from_bits(STAGE_ASPECT.load(Relaxed)));
    let side = if CAPTURE_CENTRED.load(Relaxed) {
        0.0
    } else if cx > 0.0 && aspect > 0.0 {
        cac_ui::theme::stage_side(cx, aspect, f.fov)
    } else {
        f.side
    };
    // Camera collision: raycast from target to desired camera position and pull in front of walls/props/vehicles.
    let safe_dist = if CAPTURE_CENTRED.load(Relaxed) {
        dist
    } else {
        let ch = ld(&HEAD);
        let out = [pitch.cos() * ch.cos(), pitch.cos() * ch.sin(), pitch.sin()];
        let fvec = [-out[0], -out[1], -out[2]];
        let rl = (fvec[1] * fvec[1] + fvec[0] * fvec[0]).sqrt().max(1e-4);
        let rvec = [fvec[1] / rl, -fvec[0] / rl, 0.0];
        let sd = side * dist;
        let cam_pos = [
            f.target[0] + out[0] * dist + rvec[0] * sd,
            f.target[1] + out[1] * dist + rvec[1] * sd,
            tz + out[2] * dist,
        ];
        collide_dist([f.target[0], f.target[1], tz], cam_pos, dist)
    };
    st(&DIST, safe_dist);
    st(&FOV, f.fov);
    st(&SIDE, side);
    if shown != view as u8 {
        crate::preview_copy::note("cam_view", &format!("{view:?} target=({:.2},{:.2},{:.2}) dist={:.2} frames_so_far={}", f.target[0], f.target[1], f.target[2], f.dist, frames()));
    }
    st(&NEAR, (safe_dist - 0.9).max(0.05));
    st(&FAR, safe_dist + 2.5);
    ON.store(true, Release);
}

/// The lens now: sideways shift (share of the distance) and vertical field of view in degrees (card capture crop).
pub fn lens() -> (f32, f32) {
    (ld(&SIDE), ld(&FOV))
}

pub fn frames() -> u32 {
    FRAMES.load(Relaxed)
}

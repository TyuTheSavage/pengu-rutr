//! Where the section camera looks for each view: a body point of the framed ped and the angle, distance and lens
//! (Modmee 0.26.2 creator.inc cc_cam_view numbers: pitch 2/4/6/14/20 degrees and distance 1.0/1.9/3.7/2.2/1.5 m for
//! face/upper/whole/legs/feet, lens 32 degrees; the closer views are ours). Body points come from the ped's bones by
//! name (ENTITY natives on the script thread); a bone the title does not answer for falls back to a fixed height over
//! the ped's position, so a view never fails for a missing bone.

use crate::preview_copy::H;
use crate::section_cam::View;
use crate::vise_link::invoke;

/// Takes the bone id (joaat32 of the lowercase name), the same lookup as Modmee's S_BONE_ID_TO_IDX (findings/CE).
const GET_PED_BONE_INDEX: u64 = 0x41A551CEC0BD72F7;
const GET_WORLD_POSITION_OF_ENTITY_BONE: u64 = 0xCB97E35A7D305AF1;
const GET_ENTITY_COORDS: u64 = 0x6C660BB25792A0F9;
const GET_ENTITY_HEADING: u64 = 0x91D0AAF83DCF226A;

#[derive(Clone, Copy, Debug)]
pub struct Framing {
    pub target: [f32; 3],
    /// Radians in front of the ped (`heading + pi/2`); turntable mode folds `head - front` into ped heading.
    pub front: f32,
    /// Radians around the target, 0 = +x (the camera sits at target + (cos, sin) * dist).
    pub head: f32,
    /// Radians above the horizon.
    pub pitch: f32,
    pub dist: f32,
    /// Degrees.
    pub fov: f32,
    /// Sideways shift, a share of the distance (the target stands left of the studio panel).
    pub side: f32,
}

fn v3(r: &[u64]) -> [f32; 3] {
    [f32::from_bits(r[0] as u32), f32::from_bits((r[0] >> 32) as u32), f32::from_bits(r[1] as u32)]
}

/// A bone's world position, if the title names it and it lies near the ped (a wrong answer is never framed).
fn bone(h: H, id: u32, near: [f32; 3]) -> Option<[f32; 3]> {
    let i = invoke(GET_PED_BONE_INDEX, &[h.0, h.1, u64::from(id)])?[0] as u32 as i32;
    if i < 0 {
        return None;
    }
    let p = v3(&invoke(GET_WORLD_POSITION_OF_ENTITY_BONE, &[h.0, h.1, i as u32 as u64])?);
    let d2: f32 = (0..3).map(|k| (p[k] - near[k]).powi(2)).sum();
    (p.iter().all(|v| v.is_finite()) && d2 < 2.5 * 2.5 && d2 > 0.0).then_some(p)
}

/// joaat32 of the bone names (findings/CE table).
const SKEL_HEAD: u32 = 0x34C53E77;
const SKEL_NECK1: u32 = 0x5F057D66;
const SKEL_PELVIS: u32 = 0x8133DE19;
const SKEL_L_FOOT: u32 = 0x3EC3BB37;
const SKEL_R_FOOT: u32 = 0xAFCE3373;
const SKEL_L_HAND: u32 = 0xA49BBD43;
const SKEL_R_HAND: u32 = 0xB35ABA83;
const SKEL_L_FOREARM: u32 = 0x052EA8FA;
const EARRIG_L_LOBE: u32 = 0xD72E561E;
const EARRIG_R_LOBE: u32 = 0x3C93EA81;
/// fb_l_eyeball (findings/CE table) and fb_r_eyeball (joaat32, same function as the table's hashes).
const FB_L_EYEBALL: u32 = 0x28FCAB60;
const FB_R_EYEBALL: u32 = 0x67904650;

/// The next joint down a limb bone (its other end) and the fraction along the bone to aim at.
/// Upper arm aims closer to the shoulder (0.3) so shoulder/upper-arm tattoos do not drop into the elbow.
fn limb_end(id: u32) -> Option<(u32, f32)> {
    match id {
        0x3314_F242 => Some((0xAF6F_89C0, 0.5)), // skel_l_thigh -> skel_l_calf
        0x364E_7F26 => Some((0xD1BD_2D01, 0.5)), // skel_r_thigh -> skel_r_calf
        0xAF6F_89C0 => Some((SKEL_L_FOOT, 0.5)), // skel_l_calf -> skel_l_foot
        0xD1BD_2D01 => Some((SKEL_R_FOOT, 0.5)), // skel_r_calf -> skel_r_foot
        0x3363_E579 => Some((SKEL_L_FOREARM, 0.3)), // skel_l_upperarm -> skel_l_forearm
        0x0295_D8F8 => Some((0xB409_B89D, 0.3)), // skel_r_upperarm -> skel_r_forearm
        SKEL_L_FOREARM => Some((SKEL_L_HAND, 0.45)),
        0xB409_B89D => Some((SKEL_R_HAND, 0.45)), // skel_r_forearm -> skel_r_hand
        _ => None,
    }
}

fn lerp(a: [f32; 3], b: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]
}

fn mid(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]
}

fn up(p: [f32; 3], dz: f32) -> [f32; 3] {
    [p[0], p[1], p[2] + dz]
}

/// `head` moved along the ped's left-right axis onto the midpoint of the eyes (the nose line). `front` is the ped's
/// forward angle; its right is `front - 90 degrees`. Unchanged when an eye is not found or the shift is over 10 cm
/// (a bad bone read).
fn nose_line<F>(head: [f32; 3], front: f32, bone_pos: &F) -> [f32; 3]
where
    F: Fn(u32) -> Option<[f32; 3]>,
{
    let (Some(l), Some(r)) = (bone_pos(FB_L_EYEBALL), bone_pos(FB_R_EYEBALL)) else {
        return head;
    };
    let side = [front.sin(), -front.cos()];
    let mid = [(l[0] + r[0]) * 0.5 - head[0], (l[1] + r[1]) * 0.5 - head[1]];
    let d = mid[0] * side[0] + mid[1] * side[1];
    if !d.is_finite() || d.abs() > 0.10 {
        return head;
    }
    [head[0] + side[0] * d, head[1] + side[1] * d, head[2]]
}

/// The hair card's turn from straight ahead (positive = towards the ped's left as seen by the camera's heading).
const HAIR_CARD_TURN_DEG: f32 = 40.0;
/// Head-view card capture camera distance (was 1.3 m, the live menu's): at the 32 degree lens the card shows ~0.5 m
/// of height around the head, enough for shoulder-length hair.
const HAIR_CARD_DIST_M: f32 = 0.92;

pub fn framing(h: H, view: View) -> Option<Framing> {
    use std::sync::atomic::Ordering::Relaxed;
    let at = v3(&invoke(GET_ENTITY_COORDS, &[h.0, h.1, 0])?);
    let heading = f32::from_bits(invoke(GET_ENTITY_HEADING, &[h.0, h.1])?[0] as u32);
    if !at.iter().all(|v| v.is_finite()) || !heading.is_finite() {
        return None;
    }
    let aim = crate::section_cam::AIM.load(Relaxed);
    let ovr = crate::section_cam::unpack_aim_override_ext(crate::section_cam::AIM_OVERRIDE.load(Relaxed));
    let want_facing = f32::from_bits(crate::section_cam::WANT_FACING.load(Relaxed));
    let capture_centred = crate::section_cam::CAPTURE_CENTRED.load(Relaxed);
    let parlor_capture = crate::probe_logic::PARLOR_CAPTURE.load(Relaxed);
    let parlor_tab = crate::probe_logic::PARLOR_TAB.load(Relaxed);
    let nails_capture = view == View::Hand && crate::anim_play::NAILS_CAPTURE.load(Relaxed);
    let bone_pos = |id: u32| bone(h, id, at);
    // Log aim bone lookup changes when a specific bone id is requested.
    let aim_bone = aim as u32;
    let raw_bone = ovr.is_some_and(|(_, _, _, raw)| raw);
    let mut aim_logged = None;
    if aim_bone != 0 {
        static LAST_AIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let found = bone_pos(aim_bone).map(|p| {
            if raw_bone {
                p
            } else {
                limb_end(aim_bone).and_then(|(c, k)| bone_pos(c).map(|e| lerp(p, e, k))).unwrap_or(p)
            }
        });
        let key = aim ^ (u64::from(found.is_some()) << 63) ^ (u64::from(raw_bone) << 62);
        if LAST_AIM.swap(key, Relaxed) != key {
            crate::log(&format!("cam_frame: aim bone {aim_bone:#010x} dist {:.2} raw {raw_bone} found {}", f32::from_bits((aim >> 32) as u32), found.is_some()));
        }
        aim_logged = found;
    }
    let (frame, nails_info) = compute_framing(
        at,
        heading,
        view,
        aim,
        aim_logged,
        ovr,
        want_facing,
        capture_centred,
        parlor_capture,
        parlor_tab,
        nails_capture,
        &bone_pos,
    );
    if let Some((target, span, dist, capture)) = nails_info {
        nails_note(target, span, dist, capture);
    }
    Some(frame)
}

#[allow(clippy::too_many_arguments)]
fn compute_framing<F>(
    at: [f32; 3],
    heading: f32,
    view: View,
    aim: u64,
    precomputed_aim_pos: Option<[f32; 3]>,
    ovr: Option<(f32, Option<f32>, f32, bool)>,
    want_facing: f32,
    capture_centred: bool,
    parlor_capture: bool,
    parlor_tab: bool,
    nails_capture: bool,
    bone_pos: &F,
) -> (Framing, Option<([f32; 3], f32, f32, bool)>)
where
    F: Fn(u32) -> Option<[f32; 3]>,
{
    // in front of the ped: its forward is (-sin h, cos h), which is the angle h + 90 degrees
    let front = heading + std::f32::consts::FRAC_PI_2;
    let deg = |d: f32| d.to_radians();
    let aim_bone = aim as u32;
    let aim_dist = f32::from_bits((aim >> 32) as u32);
    let aim_dist_ok = aim_dist.is_finite() && aim_dist > 0.2 && aim_dist < 4.0;
    let raw_bone = ovr.is_some_and(|(_, _, _, raw)| raw);
    let dz_ovr = ovr.map_or(0.0, |(_, _, dz, _)| dz);
    if aim_bone != 0 {
        let found = precomputed_aim_pos.or_else(|| {
            bone_pos(aim_bone).map(|p| {
                if raw_bone {
                    p
                } else {
                    limb_end(aim_bone).and_then(|(c, k)| bone_pos(c).map(|e| lerp(p, e, k))).unwrap_or(p)
                }
            })
        });
        if let Some(p) = found {
            let dist = ovr
                .and_then(|(_, d, _, _)| d)
                .filter(|&d| d.is_finite() && d > 0.2 && d < 4.0)
                .or_else(|| aim_dist_ok.then_some(aim_dist));
            if let Some(dist) = dist {
                if (aim_bone == SKEL_L_FOOT || aim_bone == SKEL_R_FOOT) && dist <= 0.52 {
                    let sign = if aim_bone == SKEL_L_FOOT { 1.0 } else { -1.0 };
                    let target = [p[0] + front.cos() * 0.13, p[1] + front.sin() * 0.13, p[2] + dz_ovr - 0.05];
                    let head = front + deg(22.0 * sign);
                    let side = if capture_centred { 0.0 } else { 0.10 };
                    return (Framing { target, front, head, pitch: deg(38.0), dist: 0.38, fov: 32.0, side }, None);
                }
                let head = front + ovr.map_or(0.0, |(az, _, _, _)| az);
                return (Framing { target: up(p, dz_ovr), front, head, pitch: deg(4.0), dist, fov: 32.0, side: 0.12 }, None);
            }
        }
    }
    let head_b = || bone_pos(SKEL_HEAD).unwrap_or(up(at, 0.62));
    let pelvis = || bone_pos(SKEL_PELVIS).unwrap_or(at);
    // Nails close-up: frame the left hand's fingers & nails from outer-front (owner 12-14: overhead 85 deg on
    // mid(L, R) framed her head/back/ass because the two hands sit ~0.5 m apart). Extrapolating forearm -> hand
    // by 1.32 lands ~8 cm past the wrist directly on the fingertips in any pose.
    // owner 12-17 card review: all 157 nail cards of the 12-17 run framed only the ground (the fingertip
    // extrapolation and the 78 degree side angle aim past the hand of the standing still pose), while the hand view's
    // own framing below showed the left hand and its nails sharp on every hand tattoo card; nail cards use it.
    if view == View::Nails || (nails_capture && view != View::Hand) {
        let capture = nails_capture || capture_centred;
        let hand_tip = |hand: Option<[f32; 3]>, forearm: Option<[f32; 3]>| {
            hand.map(|hd| match forearm {
                Some(fa) => lerp(fa, hd, 1.35),
                None => up(hd, -0.07),
            })
        };
        let (target, az_deg) = if let Some(t) = hand_tip(bone_pos(SKEL_L_HAND), bone_pos(SKEL_L_FOREARM)) {
            (t, 78.0f32)
        } else if let Some(t) = hand_tip(bone_pos(SKEL_R_HAND), bone_pos(0xB409_B89D)) {
            (t, -78.0f32)
        } else {
            (up(pelvis(), 0.0), 78.0f32)
        };
        let dist = if capture { 0.34 } else { 0.38 };
        return (
            Framing { target, front, head: front + deg(az_deg), pitch: deg(28.0), dist, fov: 32.0, side: if capture { 0.0 } else { 0.12 } },
            Some((target, 0.10, dist, capture)),
        );
    }
    let (mut target, mut around, pitch, mut dist, side) = match view {
        // owner 12-12 parlor trace: the parlor's face and eyebrow cameras frame the face at the equivalent of 0.45-0.55 m at
        // our 32 degree lens ("also a good face camera"); was 0.40 (too tight on eyebrows/nose jewelry, 12-14)
        // owner 12-12: "face sculpt camera is just a bit too low": aimed at the head bone (was 4 cm under it)
        // owner 12-16 ("still swaying side to side, center on her nose"): the head bone sits behind the face, so its
        // side-to-side sway does not match the nose; the target moves sideways onto the line between the eyes (the
        // nose line), keeping the head bone's height and depth so the card size stays the same
        View::Face if capture_centred => (nose_line(head_b(), front, bone_pos), front, deg(2.0), 0.58, 0.0),
        View::Face => (head_b(), front, deg(2.0), 0.50, 0.08),
        // card capture (owner 12-13: "head-on isn't capturing the actual hairstyle very well"): a three-quarter view
        // from the side the face turns to, so the hair's sides and back show. Owner 12-14 ("zoomed hair cards look
        // awful"): HAIR_CARD_DIST_M brings the head from ~40% to ~70% of the card height.
        View::Head if capture_centred => (up(head_b(), 0.075), front + deg(HAIR_CARD_TURN_DEG), deg(6.0), HAIR_CARD_DIST_M, 0.2),
        View::Head => (up(head_b(), 0.04), front, deg(4.0), 1.3, 0.2),
        // owner 12-17 card review: hat cards aimed at the hat left the top third sky and cut the face at the chin;
        // cards aim 10 cm lower so the hat and the whole face fill the card
        View::Hat if capture_centred => (up(head_b(), 0.04), front, deg(12.0), 1.1, 0.0),
        View::Hat => (up(head_b(), 0.14), front, deg(12.0), 1.1, 0.18),
        // Fix tattoofacetemplert / right-side ear views with bone=0: pick EARRIG_R_LOBE when facing right,
        // and avoid adding +70 deg on top of an explicit facing or parlor azimuth override.
        View::Ear => {
            let az = ovr.map(|(a, _, _, _)| a).unwrap_or(want_facing);
            let right = az.is_finite() && az.sin() < -0.1;
            let lobe = if right { EARRIG_R_LOBE } else { EARRIG_L_LOBE };
            let target = bone_pos(lobe).unwrap_or_else(head_b);
            let around = if ovr.is_some() || (want_facing.is_finite() && want_facing.abs() > 0.01) {
                front
            } else {
                front + deg(70.0)
            };
            (target, around, deg(10.0), 0.6, 0.1)
        }
        View::Neck => (bone_pos(SKEL_NECK1).map_or_else(|| up(head_b(), -0.16), |n| up(n, -0.06)), front, deg(2.0), 0.62, 0.12), // owner 12-12: neck tattoos too small at 1.05 m
        // tattoos (parlor mode): the parlor frames chest, back, and full arm sleeves at 1.2-1.35 m; clothes keep
        // the whole upper body (1.9 m). Both capture and the live Wear Tattoos tab use parlor framing for consistency.
        View::Upper if parlor_capture => {
            let (hb, pv) = (head_b(), pelvis());
            (lerp(hb, pv, 0.45), front, deg(4.0), 1.2, 0.0)
        }
        View::Upper if parlor_tab => {
            let (hb, pv) = (head_b(), pelvis());
            (lerp(hb, pv, 0.45), front, deg(4.0), 1.35, 0.14)
        }
        View::Upper => {
            let (hb, pv) = (head_b(), pelvis());
            (mid(hb, pv), front, deg(4.0), 1.9, 0.22)
        }
        // card capture: full head-to-toe framing so Outfit and full-suit cards show the entire outfit
        View::Whole if capture_centred && !parlor_capture => (up(pelvis(), -0.02), front, deg(6.0), 3.65, 0.25),
        View::Whole => (up(pelvis(), -0.05), front, deg(6.0), 3.7, 0.25),
        View::Legs => {
            let pv = pelvis();
            let ft = match (bone_pos(SKEL_L_FOOT), bone_pos(SKEL_R_FOOT)) {
                (Some(l), Some(r)) => mid(l, r),
                (Some(f), None) | (None, Some(f)) => f,
                _ => up(at, -0.9),
            };
            (mid(pv, ft), front, deg(14.0), 2.2, 0.22)
        }
        View::Feet => {
            let ft = match (bone_pos(SKEL_L_FOOT), bone_pos(SKEL_R_FOOT)) {
                (Some(l), Some(r)) => mid(l, r),
                (Some(f), None) | (None, Some(f)) => f,
                _ => up(at, -0.9),
            };
            (up(ft, 0.05), front, deg(20.0), 1.5, 0.2)
        }
        // both wrists from the front (owner 12-12: many bracelets and watches sit on the right wrist and the left-wrist
        // close-up missed them; neither the names nor the catalog say which wrist)
        View::Wrist => {
            // the right forearm's bone hash is not in our verified list: that side aims at the hand bone
            let left = bone_pos(SKEL_L_HAND).map(|hd| bone_pos(SKEL_L_FOREARM).map_or(hd, |f| lerp(hd, f, 0.15)));
            let t = match (left, bone_pos(SKEL_R_HAND)) {
                (Some(l), Some(r)) => mid(l, r),
                (Some(x), None) | (None, Some(x)) => x,
                _ => bone_pos(SKEL_L_HAND).unwrap_or(up(at, 0.0)),
            };
            (t, front, deg(8.0), 1.15, 0.0)
        }
        View::LeftWrist => {
            let az = ovr.map(|(a, _, _, _)| a).unwrap_or(want_facing);
            let right = az.is_finite() && az.sin() < -0.1;
            let t = if right {
                bone_pos(SKEL_R_HAND)
                    .map(|hd| bone_pos(0xB409_B89D).map_or(hd, |f| lerp(hd, f, 0.25)))
                    .unwrap_or(up(at, 0.0))
            } else {
                bone_pos(SKEL_L_HAND)
                    .map(|hd| bone_pos(SKEL_L_FOREARM).map_or(hd, |f| lerp(hd, f, 0.25)))
                    .unwrap_or(up(at, 0.0))
            };
            (t, front, deg(8.0), 0.65, 0.0)
        }
        View::Hand => (bone_pos(SKEL_L_HAND).unwrap_or(up(at, 0.0)), front + deg(60.0), deg(15.0), 0.6, if nails_capture { 0.0 } else { 0.12 }),
        View::Hips => (pelvis(), front, deg(6.0), 1.6, 0.2),
        View::PelvisClose => (up(pelvis(), -0.15), front, deg(6.0), 0.62, 0.08),
        View::Tail => (up(pelvis(), -0.04), front + deg(150.0), deg(10.0), 1.45, 0.16),
        View::Nails => unreachable!("handled above"),
    };
    if let Some((az, d_ovr, dz, _)) = ovr {
        around = front + az;
        target = up(target, dz);
        if let Some(d) = d_ovr.filter(|&d| d.is_finite() && d > 0.2 && d < 4.0).or_else(|| aim_dist_ok.then_some(aim_dist)) {
            dist = d;
        }
    } else if aim_bone == 0 && aim_dist_ok {
        around = front;
        dist = aim_dist;
    }
    (Framing { target, front, head: around, pitch, dist, fov: 32.0, side }, None)
}

/// One `nails_cam` line when the framing changes noticeably (not every frame).
fn nails_note(target: [f32; 3], span: f32, dist: f32, capture: bool) {
    use std::sync::Mutex;
    static LAST: Mutex<Option<([f32; 3], f32, bool)>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let moved = last.is_none_or(|(t, d, c)| c != capture || (d - dist).abs() > 0.1 || (0..3).any(|k| (t[k] - target[k]).abs() > 0.1));
    if moved {
        *last = Some((target, dist, capture));
        crate::preview_copy::note(
            "nails_cam",
            &format!("target=({:.2},{:.2},{:.2}) hands_apart={span:.2} dist={dist:.2} fov={} pitch_down={} for={}", target[0], target[1], target[2], crate::nails_cam_logic::FOV_DEG, crate::nails_cam_logic::PITCH_DEG, if capture { "card" } else { "menu" }),
        );
    }
}

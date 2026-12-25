//! Clothes Fit (cm), Garment-Coupled Jiggle, and Standing Hip-Lift pure logic.
//!
//! Adapted from:
//! - Modmee Character Editor v0.37.1 (`fit.inc`, `jiggle.inc`, GPL-3.0-or-later,
//!   <https://github.com/Modmee/modmee-character-editor>)
//! - Kerosene v0.13.0 (`src/bodyshape.cpp`, MIT, <https://github.com/ACDevkit/Kerosene>)
//! Villain Wear — Copyright (c) 2026 Villain (Villain-GH), GPL-3.0-or-later.

use std::sync::{Mutex, MutexGuard};

use crate::face::pose_base;
use crate::jiggle::to_local;

#[derive(Clone, Copy, Debug)]
pub struct FitCtl {
    pub key: &'static str,
    pub label: &'static str,
    pub lo: f32,
}

/// Groups from `AXIAL_START` onward stretch along the bone's own axis rather than radially outward.
pub const AXIAL_START: usize = 6;

pub const FIT_CTLS: [FitCtl; 8] = [
    FitCtl { key: "chest", label: "Clothes at the chest", lo: -6.0 },
    FitCtl { key: "waist", label: "Clothes at the waist", lo: -6.0 },
    FitCtl { key: "hips", label: "Clothes at the hips", lo: -6.0 },
    FitCtl { key: "legs", label: "Clothes at the legs", lo: -6.0 },
    FitCtl { key: "shoulders", label: "Clothes at the shoulders and neck", lo: -6.0 },
    FitCtl { key: "bust", label: "Bust of the clothes", lo: -6.0 },
    FitCtl { key: "shoulderw", label: "Shoulder width (each side)", lo: 0.0 },
    FitCtl { key: "arms", label: "Arm length", lo: 0.0 },
];

pub const N: usize = FIT_CTLS.len();

/// Garment ring (`gm_*`) and axial build bones: `(bone_name, group_index)`.
pub const FIT_BONES: &[(&str, usize)] = &[
    // Bust (5)
    ("gm_bra_c_spine4_c", 5),
    ("gm_bra_l_breast01_c", 5), ("gm_bra_l_breast02_c", 5), ("gm_bra_l_breast02_i", 5), ("gm_bra_l_breast02_o", 5),
    ("gm_bra_l_breast03_c", 5), ("gm_bra_l_breast03_i", 5), ("gm_bra_l_breast03_o", 5),
    ("gm_bra_l_breast04_c", 5), ("gm_bra_l_breast04_i", 5), ("gm_bra_l_strap01_c", 5),
    ("gm_bra_r_breast01_c", 5), ("gm_bra_r_breast02_c", 5), ("gm_bra_r_breast02_i", 5), ("gm_bra_r_breast02_o", 5),
    ("gm_bra_r_breast03_c", 5), ("gm_bra_r_breast03_i", 5), ("gm_bra_r_breast03_o", 5),
    ("gm_bra_r_breast04_c", 5), ("gm_bra_r_breast04_i", 5), ("gm_bra_r_strap01_c", 5),
    // Hips / pelvis lower (2)
    ("gm_l01_c_pelvis_cb", 2), ("gm_l01_c_pelvis_cf", 2), ("gm_l01_c_pelvis_cm", 2),
    ("gm_l01_c_pelvis_l", 2), ("gm_l01_c_pelvis_lb", 2), ("gm_l01_c_pelvis_lf", 2),
    ("gm_l01_c_pelvis_r", 2), ("gm_l01_c_pelvis_rb", 2), ("gm_l01_c_pelvis_rf", 2),
    ("gm_l01_l_thighbutt_cb", 2), ("gm_l01_r_thighbutt_cb", 2),
    // Waist lower (1)
    ("gm_l01_c_spine0_cb", 1), ("gm_l01_c_spine0_cf", 1), ("gm_l01_c_spine0_l", 1), ("gm_l01_c_spine0_lb", 1),
    ("gm_l01_c_spine0_lf", 1), ("gm_l01_c_spine0_r", 1), ("gm_l01_c_spine0_rb", 1), ("gm_l01_c_spine0_rf", 1),
    ("gm_l01_c_spine1_cb", 1), ("gm_l01_c_spine1_cf", 1), ("gm_l01_c_spine1_l", 1), ("gm_l01_c_spine1_lb", 1),
    ("gm_l01_c_spine1_lf", 1), ("gm_l01_c_spine1_r", 1), ("gm_l01_c_spine1_rb", 1), ("gm_l01_c_spine1_rf", 1),
    // Legs lower (3)
    ("gm_l01_l_knee_cb", 3), ("gm_l01_l_knee_cf", 3), ("gm_l01_l_knee_i", 3), ("gm_l01_l_knee_o", 3),
    ("gm_l01_l_thigh01_cb", 3), ("gm_l01_l_thigh01_cf", 3), ("gm_l01_l_thigh01_i", 3), ("gm_l01_l_thigh01_o", 3),
    ("gm_l01_l_thigh02_cb", 3), ("gm_l01_l_thigh02_cf", 3), ("gm_l01_l_thigh02_i", 3), ("gm_l01_l_thigh02_o", 3),
    ("gm_l01_r_knee_cb", 3), ("gm_l01_r_knee_cf", 3), ("gm_l01_r_knee_i", 3), ("gm_l01_r_knee_o", 3),
    ("gm_l01_r_thigh01_cb", 3), ("gm_l01_r_thigh01_cf", 3), ("gm_l01_r_thigh01_i", 3), ("gm_l01_r_thigh01_o", 3),
    ("gm_l01_r_thigh02_cb", 3), ("gm_l01_r_thigh02_cf", 3), ("gm_l01_r_thigh02_i", 3), ("gm_l01_r_thigh02_o", 3),
    // Shoulders & neck upper (4)
    ("gm_u01_c_neck1_cb", 4), ("gm_u01_c_neck1_cf", 4), ("gm_u01_c_neck1_lb", 4), ("gm_u01_c_neck1_lf", 4),
    ("gm_u01_c_neck1_rb", 4), ("gm_u01_c_neck1_rf", 4), ("gm_u01_c_trap", 4),
    ("gm_u01_l_delt_b", 4), ("gm_u01_l_delt_f", 4), ("gm_u01_l_delt_o", 4), ("gm_u01_l_trap", 4),
    ("gm_u01_r_delt_b", 4), ("gm_u01_r_delt_f", 4), ("gm_u01_r_delt_o", 4), ("gm_u01_r_trap", 4),
    // Hips upper (2)
    ("gm_u01_c_pelvis_cb", 2), ("gm_u01_c_pelvis_cf", 2), ("gm_u01_c_pelvis_l", 2), ("gm_u01_c_pelvis_lb", 2),
    ("gm_u01_c_pelvis_lf", 2), ("gm_u01_c_pelvis_r", 2), ("gm_u01_c_pelvis_rb", 2), ("gm_u01_c_pelvis_rf", 2),
    // Waist upper (1)
    ("gm_u01_c_spine0_cb", 1), ("gm_u01_c_spine0_cf", 1), ("gm_u01_c_spine0_l", 1), ("gm_u01_c_spine0_lb", 1),
    ("gm_u01_c_spine0_lf", 1), ("gm_u01_c_spine0_r", 1), ("gm_u01_c_spine0_rb", 1), ("gm_u01_c_spine0_rf", 1),
    ("gm_u01_c_spine1_cb", 1), ("gm_u01_c_spine1_cf", 1), ("gm_u01_c_spine1_l", 1), ("gm_u01_c_spine1_lb", 1),
    ("gm_u01_c_spine1_lf", 1), ("gm_u01_c_spine1_r", 1), ("gm_u01_c_spine1_rb", 1), ("gm_u01_c_spine1_rf", 1),
    // Chest upper (0)
    ("gm_u01_c_spine3_cb", 0), ("gm_u01_c_spine3_cf", 0), ("gm_u01_c_spine3_l", 0), ("gm_u01_c_spine3_lb", 0),
    ("gm_u01_c_spine3_lf", 0), ("gm_u01_c_spine3_r", 0), ("gm_u01_c_spine3_rb", 0), ("gm_u01_c_spine3_rf", 0),
    ("gm_u01_c_spine4_cb", 0), ("gm_u01_c_spine4_cf", 0), ("gm_u01_c_spine4_lb", 0), ("gm_u01_c_spine4_lf", 0),
    ("gm_u01_c_spine4_rb", 0), ("gm_u01_c_spine4_rf", 0),
    ("gm_u01_c_spine5_cb", 0), ("gm_u01_c_spine5_cf", 0), ("gm_u01_c_spine5_lb", 0), ("gm_u01_c_spine5_lf", 0),
    ("gm_u01_c_spine5_rb", 0), ("gm_u01_c_spine5_rf", 0),
    ("gm_u01_l_armpit", 0), ("gm_u01_r_armpit", 0),
    // Legs upper (3)
    ("gm_u01_c_thigh01_cb", 3), ("gm_u01_c_thigh01_cf", 3),
    ("gm_u01_l_thigh01_cb", 3), ("gm_u01_l_thigh01_cf", 3), ("gm_u01_l_thigh01_o", 3),
    ("gm_u01_r_thigh01_cb", 3), ("gm_u01_r_thigh01_cf", 3), ("gm_u01_r_thigh01_o", 3),
    // Axial build (6 = shoulder width, 7 = arm length)
    ("skel_l_upperarm", 6), ("skel_r_upperarm", 6),
    ("skel_l_forearm", 7), ("skel_r_forearm", 7),
    ("skel_l_hand", 7), ("skel_r_hand", 7),
];

/// Maps an overlying garment bone to the jiggle spring index `(spring_idx, weight)`:
/// 0 = left breast, 1 = right breast, 2 = left butt, 3 = right butt.
pub fn follow_spring(name: &str) -> Option<(usize, f32)> {
    if name.contains("gm_bra_l_") {
        return Some((0, 1.0));
    }
    if name.contains("gm_bra_r_") {
        return Some((1, 1.0));
    }
    if name.contains("thighbutt") {
        return Some((if name.contains("_l_thighbutt") { 2 } else { 3 }, 1.0));
    }
    if name.contains("spine4_lf") || name.contains("spine5_lf") {
        return Some((0, 0.6));
    }
    if name.contains("spine4_rf") || name.contains("spine5_rf") {
        return Some((1, 0.6));
    }
    if name.contains("pelvis_lb") || name.contains("gm_u01_l_thigh01_cb") || name.contains("gm_l01_l_thigh01_cb") {
        return Some((2, 0.6));
    }
    if name.contains("pelvis_rb") || name.contains("gm_u01_r_thigh01_cb") || name.contains("gm_l01_r_thigh01_cb") {
        return Some((3, 0.6));
    }
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FitEnt {
    pub bone: i32,
    pub parent: i32,
    pub slot: usize,
    pub pslot: usize,
    pub grp: usize,
    /// Coupled jiggle spring index (0..=3), or `None`.
    pub fol: Option<(usize, f32)>,
    pub base: [f32; 3],
    pub last: [f32; 3],
    pub seen: bool,
}

/// Applies one pose pass of clothes fit (cm -> metres) + coupled breast/butt jiggle swing to a
/// garment ring or axial bone slot `d`.
pub fn pose_fit_bone(
    e: &mut FitEnt,
    d: &mut [f32; 12],
    parent_obj: Option<&[f32; 12]>,
    off_m: f32,
    jg_out: &[[f32; 3]; 4],
) -> bool {
    if !pose_base(e.seen, &d[4..7], &e.last, &mut e.base) {
        return false;
    }
    if e.grp >= AXIAL_START {
        let al = (e.base[0] * e.base[0] + e.base[1] * e.base[1] + e.base[2] * e.base[2]).sqrt();
        if !al.is_finite() || al < 0.01 {
            return false;
        }
        let ao = off_m.max(0.0) * if e.grp == AXIAL_START + 1 { 0.5 } else { 1.0 };
        let k = 1.0 + ao / al;
        let nt = [e.base[0] * k, e.base[1] * k, e.base[2] * k];
        if !(nt[0] + nt[1] + nt[2]).is_finite() {
            return false;
        }
        d[4..7].copy_from_slice(&nt);
        e.last = nt;
        e.seen = true;
        return true;
    }

    let mut jl = [0.0f32; 3];
    if let (Some((fol, fw)), Some(p)) = (e.fol, parent_obj) {
        let wo = [jg_out[fol][0] * fw, jg_out[fol][1] * fw, jg_out[fol][2] * fw];
        let loc = to_local(wo, p);
        if (loc[0] + loc[1] + loc[2]).is_finite() {
            jl = loc;
        }
    }

    let len = (e.base[1] * e.base[1] + e.base[2] * e.base[2]).sqrt();
    if !len.is_finite() {
        return false;
    }
    let mut o = if len < 0.01 { 0.0 } else { off_m };
    if o < -len * 0.8 {
        o = -len * 0.8;
    }
    let ul = if len < 0.01 { 1.0 } else { len };
    let nt = [
        e.base[0] + jl[0],
        e.base[1] + (e.base[1] / ul) * o + jl[1],
        e.base[2] + (e.base[2] / ul) * o + jl[2],
    ];
    if !(nt[0] + nt[1] + nt[2]).is_finite() {
        return false;
    }
    d[4..7].copy_from_slice(&nt);
    e.last = nt;
    e.seen = true;
    true
}

// ----------------------------------------------------------------------------------------------- Standing Hip-Lift

/// Computes standing hip-lift in metres for a ped scaled to `body_size` (Modmee v0.37.1 / Kerosene v0.13.0).
/// - `body_size`: whole-body scale (e.g. 1.0 = own height, 1.15 = 15% taller).
/// - `hip_to_ankle_m`: standing hip-to-ankle vertical distance in skeleton space (~0.90..1.05 m).
/// - `leg_slack_m`: remaining vertical reach before legs lock straight.
/// - `seated`: true while in/on a vehicle (seat carries the body -> 0 lift).
pub fn standing_hip_lift_m(body_size: f32, hip_to_ankle_m: f32, leg_slack_m: f32, seated: bool) -> f32 {
    if seated || !body_size.is_finite() || !hip_to_ankle_m.is_finite() || !leg_slack_m.is_finite() {
        return 0.0;
    }
    if body_size <= 1.001 || hip_to_ankle_m <= 0.2 || leg_slack_m <= 0.0 {
        return 0.0;
    }
    let want = (body_size - 1.0) * hip_to_ankle_m;
    want.clamp(0.0, leg_slack_m.min(0.28))
}

// ----------------------------------------------------------------------------------------------- values, file, shared

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Values(pub [f32; N]);

impl Values {
    pub fn any(&self) -> bool {
        self.0.iter().any(|&v| v != 0.0)
    }

    pub fn metres(&self, i: usize) -> f32 {
        self.0.get(i).copied().unwrap_or(0.0) * 0.01
    }
}

#[derive(Clone, Debug, Default)]
pub struct FitShared {
    pub enabled: bool,
    pub values: Values,
    pub hip_lift_enabled: bool,
    pub rev: u64,
}

static FIT: Mutex<FitShared> = Mutex::new(FitShared {
    enabled: false,
    values: Values([0.0; N]),
    hip_lift_enabled: true,
    rev: 0,
});

pub fn lock() -> MutexGuard<'static, FitShared> {
    FIT.lock().unwrap_or_else(|e| e.into_inner())
}

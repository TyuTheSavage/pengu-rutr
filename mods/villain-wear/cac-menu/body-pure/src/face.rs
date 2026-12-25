//! Face sculpt, the pure part (owner 12-11: Face tab from Modmee's work).
//!
//! Ported from Modmee sculpt.inc and posehook.inc (KLVS, Z-ROX), GPL-3.0-or-later. Copyright of the method, the
//! control table, the ranges and the pose maths: KLVS and Z-ROX (Modmee Character Editor v0.30.1). Credit "KLVS and
//! Z-ROX" (NOTICE.md, NOTICE-Z-ROX.md).
//!
//! What it is: the head's own bones (head, eyes, iris, pupils, ears, teeth, back of the head, throat, neck sides) get
//! a scale or a small move written on top of the title's pose every time the title poses the skeleton (the pose hook,
//! dll `face_sculpt.rs`). Only Modmee's bone controls are here; its mesh controls (jaw, chin, cheeks, nose, lips:
//! facemesh.inc rewrites the head mesh in memory) are not ported.
//!
//! ADULTS ONLY, fixed in code as in Modmee: the head and the eyes can only grow a little (`HEAD_MAX`, `EYE_MAX`) and
//! every range is small. Do not widen these or add a switch.

use std::sync::{Mutex, MutexGuard};

pub type V3 = [f32; 3];
/// Quaternion x, y, z, w.
pub type Q = [f32; 4];

/// How a control moves its bones (Modmee FS_SW..FS_MB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FKind {
    /// Scale along the bone axis nearest the head's side / up / forward direction.
    ScaleSide,
    ScaleUp,
    ScaleFwd,
    /// Scale all three axes.
    ScaleAll,
    /// Move to the side (mirrored on the second, right-hand bone), up, forward, back.
    MoveSide,
    MoveUp,
    MoveFwd,
    MoveBack,
}

/// Head mesh vertex sculpt shape (Modmee v0.37.1 `sculpt.inc` / `facemesh.inc`, GPL-3.0-or-later).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshShape {
    JawSize,
    JawWidth,
    JawFwd,
    JawLen,
    ChinSize,
    ChinWidth,
    ChinFwd,
    ChinHeight,
    CheekFull,
    CheekOut,
    CheekHeight,
    NoseWidth,
    NoseLen,
    NoseTipHeight,
    NoseBridge,
    LipFull,
    MouthWidth,
}

#[derive(Clone, Copy, Debug)]
pub struct FaceCtl {
    pub key: &'static str,
    pub label: &'static str,
    pub sect: &'static str,
    /// The left (or only) bone and the right-hand bone (`[None, None]` for head mesh vertex controls).
    pub bones: [Option<&'static str>; 2],
    pub kind: FKind,
    pub lo: f32,
    pub hi: f32,
    /// `Some(shape)` for LOD0 head mesh vertex sculpting controls; `None` for skeleton bone controls.
    pub mesh: Option<MeshShape>,
}

/// Head and eyes grow at most this much (Modmee FS_HEAD_MAX, FS_EYE_MAX).
pub const HEAD_MAX: f32 = 0.10;
pub const EYE_MAX: f32 = 0.12;

use FKind::*;

const fn c(key: &'static str, label: &'static str, sect: &'static str, b0: &'static str, b1: Option<&'static str>, kind: FKind, lo: f32, hi: f32) -> FaceCtl {
    FaceCtl { key, label, sect, bones: [Some(b0), b1], kind, lo, hi, mesh: None }
}

const fn m(key: &'static str, label: &'static str, sect: &'static str, kind: FKind, lo: f32, hi: f32, shape: MeshShape) -> FaceCtl {
    FaceCtl { key, label, sect, bones: [None, None], kind, lo, hi, mesh: Some(shape) }
}

/// Modmee FS_CTLS: 17 bone controls + 17 LOD0 head mesh vertex sculpt controls (Modmee v0.37.1, GPL-3.0-or-later).
pub const FACE_CTLS: [FaceCtl; 34] = [
    c("head_w", "Head width", "Head", "bm_head", None, ScaleSide, -0.15, HEAD_MAX),
    c("head_h", "Head height", "Head", "bm_head", None, ScaleUp, -0.15, HEAD_MAX),
    c("head_d", "Head depth", "Head", "bm_head", None, ScaleFwd, -0.15, HEAD_MAX),
    m("jaw_s", "Jaw size", "Jaw and chin", ScaleAll, -0.12, 0.12, MeshShape::JawSize),
    m("jaw_wm", "Jaw width", "Jaw and chin", MoveSide, -0.010, 0.012, MeshShape::JawWidth),
    m("jaw_f", "Jaw forward", "Jaw and chin", MoveFwd, -0.008, 0.008, MeshShape::JawFwd),
    m("jaw_u", "Jaw length", "Jaw and chin", MoveUp, -0.008, 0.008, MeshShape::JawLen),
    m("chin_s", "Chin size", "Jaw and chin", ScaleAll, -0.30, 0.30, MeshShape::ChinSize),
    m("chin_w", "Chin width", "Jaw and chin", ScaleSide, -0.30, 0.30, MeshShape::ChinWidth),
    m("chin_f", "Chin forward", "Jaw and chin", MoveFwd, -0.010, 0.010, MeshShape::ChinFwd),
    m("chin_u", "Chin height", "Jaw and chin", MoveUp, -0.008, 0.008, MeshShape::ChinHeight),
    m("cheek_s", "Cheek fullness", "Cheeks", ScaleAll, -0.30, 0.30, MeshShape::CheekFull),
    m("cheek_o", "Cheekbones out", "Cheeks", MoveSide, -0.008, 0.010, MeshShape::CheekOut),
    m("cheek_u", "Cheekbone height", "Cheeks", MoveUp, -0.006, 0.006, MeshShape::CheekHeight),
    m("nose_w", "Nose width", "Nose", ScaleSide, -0.30, 0.30, MeshShape::NoseWidth),
    m("nose_l", "Nose length (shorter)", "Nose", MoveFwd, -0.006, 0.0, MeshShape::NoseLen),
    m("nose_u", "Nose tip height", "Nose", MoveUp, -0.005, 0.005, MeshShape::NoseTipHeight),
    m("nose_b", "Nose bridge", "Nose", MoveFwd, -0.005, 0.005, MeshShape::NoseBridge),
    m("lip_f", "Lip fullness", "Lips", ScaleAll, -0.30, 0.30, MeshShape::LipFull),
    m("mouth_w", "Mouth width", "Lips", ScaleSide, -0.25, 0.25, MeshShape::MouthWidth),
    c("eye_s", "Eye size", "Eyes", "fb_l_eyeball", Some("fb_r_eyeball"), ScaleAll, -0.12, EYE_MAX),
    c("eye_o", "Eyes apart", "Eyes", "fb_l_eyeball", Some("fb_r_eyeball"), MoveSide, -0.004, 0.004),
    c("eye_u", "Eye height", "Eyes", "fb_l_eyeball", Some("fb_r_eyeball"), MoveUp, -0.004, 0.004),
    c("eye_f", "Eye depth", "Eyes", "fb_l_eyeball", Some("fb_r_eyeball"), MoveFwd, -0.004, 0.004),
    c("iris_s", "Iris size", "Eyes", "fb_l_iris", Some("fb_r_iris"), ScaleAll, -0.25, 0.25),
    c("pupil_s", "Pupil size", "Eyes", "fb_l_pupil", Some("fb_r_pupil"), ScaleAll, -0.50, 0.80),
    c("ear_s", "Ear size", "Ears", "earrig_l_canal", Some("earrig_r_canal"), ScaleAll, -0.25, 0.30),
    c("ear_o", "Ears out", "Ears", "earrig_l_canal", Some("earrig_r_canal"), MoveSide, -0.008, 0.008),
    c("ear_u", "Ear height", "Ears", "earrig_l_canal", Some("earrig_r_canal"), MoveUp, -0.008, 0.008),
    c("ear_lobe", "Earlobe size", "Ears", "earrig_l_lobe", Some("earrig_r_lobe"), ScaleAll, -0.40, 0.60),
    c("teeth_s", "Teeth size", "Teeth", "fb_teeth_root_top", Some("fb_teeth_root_bot"), ScaleAll, -0.12, 0.15),
    c("occ", "Back of the head", "Head and neck", "bm_occipitalis", None, MoveBack, -0.010, 0.012),
    c("throat", "Throat (Adam's apple)", "Head and neck", "bm_throat2", None, MoveFwd, -0.008, 0.010),
    c("neck_w", "Neck sides", "Head and neck", "bm_l_mastoid2", Some("bm_r_mastoid2"), MoveSide, -0.008, 0.010),
];

pub const N: usize = FACE_CTLS.len();

/// The sections in display order.
pub const SECTIONS: [&str; 9] = ["Head", "Jaw and chin", "Cheeks", "Nose", "Lips", "Eyes", "Ears", "Teeth", "Head and neck"];

/// The bones that give the head's directions (Modmee fs_bind).
pub const FRAME_BONES: [&str; 4] = ["fb_l_eyeball", "fb_r_eyeball", "skel_head", "skel_neck1"];

pub fn find(key: &str) -> Option<usize> {
    FACE_CTLS.iter().position(|c| c.key == key)
}

/// joaat of the lower-case name (the title's bone ids, Modmee st_bone_id).
pub fn joaat(s: &str) -> u32 {
    let mut h: u32 = 0;
    for b in s.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

// ------------------------------------------------------------------------------------------ values and file

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values(pub [f32; N]);

impl Default for Values {
    fn default() -> Values {
        Values([0.0; N])
    }
}

/// `v` inside control `i`'s range; None for NaN or infinity or a bad index.
pub fn clamp(i: usize, v: f32) -> Option<f32> {
    let c = FACE_CTLS.get(i)?;
    v.is_finite().then(|| v.clamp(c.lo, c.hi))
}

impl Values {
    pub fn any(&self) -> bool {
        self.0.iter().any(|v| *v != 0.0)
    }
    pub fn set(&mut self, i: usize, v: f32) -> bool {
        match clamp(i, v) {
            Some(v) => {
                let changed = self.0[i] != v;
                self.0[i] = v;
                changed
            }
            None => false,
        }
    }
}

/// The file of a character's face (beside the DLL), one per model key.
pub fn file_name(model: u64) -> String {
    format!("villain-wear-face-{model:016x}.txt")
}

/// `face <key> <value>` lines (Modmee's character-file line), only controls off zero.
pub fn to_text(v: &Values) -> String {
    let mut s = String::from("# Villain Wear face sculpt (method: Modmee, KLVS and Z-ROX)\n");
    for (i, c) in FACE_CTLS.iter().enumerate() {
        if v.0[i] != 0.0 {
            s.push_str(&format!("face {} {:.5}\n", c.key, v.0[i]));
        }
    }
    s
}

/// Reads `face <key> <value>` lines; unknown keys and bad numbers are counted and skipped, values clamped.
pub fn from_text(text: &str) -> (Values, usize) {
    let mut v = Values::default();
    let mut bad = 0;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        match (it.next(), it.next(), it.next().and_then(|x| x.parse::<f32>().ok()), it.next()) {
            (Some("face"), Some(k), Some(x), None) => match find(k).and_then(|i| clamp(i, x).map(|x| (i, x))) {
                Some((i, x)) => v.0[i] = x,
                None => bad += 1,
            },
            _ => bad += 1,
        }
    }
    (v, bad)
}

// ------------------------------------------------------------------------------------------ maths

pub fn qrot(q: Q, v: V3) -> V3 {
    let tx = 2.0 * (q[1] * v[2] - q[2] * v[1]);
    let ty = 2.0 * (q[2] * v[0] - q[0] * v[2]);
    let tz = 2.0 * (q[0] * v[1] - q[1] * v[0]);
    [v[0] + q[3] * tx + (q[1] * tz - q[2] * ty), v[1] + q[3] * ty + (q[2] * tx - q[0] * tz), v[2] + q[3] * tz + (q[0] * ty - q[1] * tx)]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(v: V3) -> Option<V3> {
    let l = dot(v, v).sqrt();
    (l > 1e-6 && l.is_finite()).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

/// The head's side (to the character's left), up and forward directions in the world, from the two eyeballs, the
/// head and the first neck bone (Modmee fs_bind).
pub fn head_frame(el: V3, er: V3, head: V3, neck: V3) -> Option<[V3; 3]> {
    let side = norm([el[0] - er[0], el[1] - er[1], el[2] - er[2]])?;
    let mut up = [head[0] - neck[0], head[1] - neck[1], head[2] - neck[2]];
    let du = dot(up, side);
    for i in 0..3 {
        up[i] -= side[i] * du;
    }
    let up = norm(up)?;
    let mut fwd = [side[1] * up[2] - side[2] * up[1], side[2] * up[0] - side[0] * up[2], side[0] * up[1] - side[1] * up[0]];
    let em = [(el[0] + er[0]) / 2.0 - head[0], (el[1] + er[1]) / 2.0 - head[1], (el[2] + er[2]) / 2.0 - head[2]];
    if dot(fwd, em) < 0.0 {
        fwd = [-fwd[0], -fwd[1], -fwd[2]];
    }
    Some([side, up, fwd])
}

/// What one bone gets on top of the title's pose: a local move and a local scale factor per axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Offset {
    pub t: V3,
    pub s: V3,
}

impl Default for Offset {
    fn default() -> Offset {
        Offset { t: [0.0; 3], s: [1.0; 3] }
    }
}

impl Offset {
    pub fn is_identity(&self) -> bool {
        self.t == [0.0; 3] && self.s == [1.0; 3]
    }
}

/// Adds control kind `kind` at value `v` to a bone's offset (Modmee fs_bind `add`). `bone_rot`: the bone's world
/// rotation (for the scale kinds along one axis), `parent_rot`: its parent's (moves are written in the parent's
/// space); `right`: the second, right-hand bone of a mirrored pair. False when a needed rotation is missing.
pub fn add_control(off: &mut Offset, kind: FKind, v: f32, right: bool, bone_rot: Option<Q>, parent_rot: Option<Q>, dirs: &[V3; 3]) -> bool {
    if v == 0.0 {
        return true;
    }
    match kind {
        ScaleAll => {
            for s in &mut off.s {
                *s *= 1.0 + v;
            }
            true
        }
        ScaleSide | ScaleUp | ScaleFwd => {
            let Some(q) = bone_rot else { return false };
            let want = dirs[match kind {
                ScaleSide => 0,
                ScaleUp => 1,
                _ => 2,
            }];
            let mut best = 0;
            let mut bd = -1.0;
            for a in 0..3 {
                let mut ax = [0.0; 3];
                ax[a] = 1.0;
                let d = dot(qrot(q, ax), want).abs();
                if d > bd {
                    bd = d;
                    best = a;
                }
            }
            off.s[best] *= 1.0 + v;
            true
        }
        MoveSide | MoveUp | MoveFwd | MoveBack => {
            let Some(q) = parent_rot else { return false };
            let want = dirs[match kind {
                MoveSide => 0,
                MoveUp => 1,
                _ => 2,
            }];
            let sg = if (kind == MoveSide && right) || kind == MoveBack { -1.0 } else { 1.0 };
            let wv = [want[0] * v * sg, want[1] * v * sg, want[2] * v * sg];
            let lv = qrot([-q[0], -q[1], -q[2], q[3]], wv);
            if !(lv[0] + lv[1] + lv[2]).is_finite() {
                return false;
            }
            for i in 0..3 {
                off.t[i] += lv[i];
            }
            true
        }
    }
}

/// The title's own values of one posed slot as last seen, and what we last wrote (Modmee FsEnt).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlotState {
    pub base_t: V3,
    pub base_s: V3,
    pub last_t: V3,
    pub last_s: V3,
    pub seen: bool,
}

/// The title's own value of each axis as the base, per axis (ported from Modmee 0.31.4 sculpt.inc `pose_base`, KLVS and
/// Z-ROX (Modmee 0.31.4), GPL-3.0-or-later): a pose can write one axis anew and leave our output on the others, so only
/// the axes the title changed (or all, before the first pass) take the slot's value. False, and `base` untouched, when
/// any input axis is not finite.
pub fn pose_base(seen: bool, now: &[f32], last: &[f32], base: &mut [f32]) -> bool {
    if !now.iter().all(|v| v.is_finite()) {
        return false;
    }
    for i in 0..base.len().min(now.len()).min(last.len()) {
        if !seen || now[i] != last[i] {
            base[i] = now[i];
        }
    }
    true
}

/// Writes `off` on top of the title's values in a 48-byte pose slot `d` (floats 4..6 translate, 8..10 scale), keeping
/// the title's own value as the base, per axis, whenever the title wrote it anew (Modmee 0.31.4 fs_adjust, KLVS and Z-ROX
/// (Modmee 0.31.4)). False (nothing written, the state untouched) when an input or the result is not finite.
pub fn pose_apply(st: &mut SlotState, off: &Offset, d: &mut [f32; 12]) -> bool {
    // the bases are worked on copies and kept only when the whole result is finite (Modmee 0.31.4 fs_adjust)
    let (mut bt, mut bs) = (st.base_t, st.base_s);
    if !pose_base(st.seen, &d[4..7], &st.last_t, &mut bt) || !pose_base(st.seen, &d[8..11], &st.last_s, &mut bs) {
        return false;
    }
    let nt = [bt[0] + off.t[0], bt[1] + off.t[1], bt[2] + off.t[2]];
    let ns = [bs[0] * off.s[0], bs[1] * off.s[1], bs[2] * off.s[2]];
    if !nt.iter().chain(ns.iter()).all(|v| v.is_finite()) {
        return false;
    }
    st.base_t = bt;
    st.base_s = bs;
    d[4..7].copy_from_slice(&nt);
    d[8..11].copy_from_slice(&ns);
    st.last_t = nt;
    st.last_s = ns;
    st.seen = true;
    true
}

/// Skeleton header values read from the title are believed only inside these bounds (Modmee st_open).
pub fn skeleton_ok(n: i32, count: u32, parts: u32, n0: u32) -> bool {
    n > 0 && n <= 2048 && count > 0 && count <= 4096 && parts > 0 && parts <= 48 && n0 <= count
}

/// Where things live in a skeleton's pose buffer `buf` with `n` posed slots (Modmee StSkel).
pub fn local_slot(buf: usize, slot: usize) -> usize {
    buf + slot * 48
}
pub fn slot_table(buf: usize, n: usize) -> usize {
    buf + (2 * n + 1) * 48
}

/// Parses `face_sculpt = on|off` (default off).
pub fn parse_config(text: &str) -> bool {
    let mut on = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        if let Some((k, v)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("face_sculpt") {
                on = matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true");
            }
        }
    }
    on
}

// ------------------------------------------------------------------------------------------ shared with the UI

pub struct FaceShared {
    /// Config on and every title routine matched.
    pub enabled: bool,
    /// The pose hook is in and a target skeleton is bound.
    pub ready: bool,
    pub reason: String,
    pub model: u64,
    pub values: Values,
    /// Bumped by every UI change.
    pub rev: u64,
    /// Bumped when values were loaded from a file.
    pub loaded_rev: u64,
}

static FACE: Mutex<FaceShared> = Mutex::new(FaceShared { enabled: false, ready: false, reason: String::new(), model: 0, values: Values([0.0; N]), rev: 0, loaded_rev: 0 });

pub fn lock() -> MutexGuard<'static, FaceShared> {
    FACE.lock().unwrap_or_else(|e| e.into_inner())
}

/// UI: control `i` to `v` (clamped). Only while enabled.
pub fn ui_set(i: usize, v: f32) -> bool {
    let mut g = lock();
    if !g.enabled {
        return false;
    }
    let ok = g.values.set(i, v);
    if ok {
        g.rev += 1;
    }
    ok
}

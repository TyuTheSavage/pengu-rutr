//! Face sculpt, the title side (Face tab). Config `face_sculpt = on|off` (default off). Pure logic and tests:
//! `cac_body_pure::face`. Findings: findings/CZ-modmee-port.md.
//!
//! Ported from Modmee sculpt.inc and posehook.inc (KLVS, Z-ROX), GPL-3.0-or-later: the skeleton layout, the five game
//! routines and their bytes, the post-call pose hook, the bind maths (in `cac_body_pure::face`) and the per-pose write
//! on top of the title's own values. Credit "KLVS and Z-ROX".
//!
//! How: the title poses a skeleton in one routine (S_SKEL_POSE). A post-call stub (`hook::hook_entry_after`) runs it,
//! then `pose_cb(skeleton)`. When that skeleton is the bound one (the preview copy's), each bound bone's local move
//! and scale go on top of what the title just wrote, and the title's skeleton update (S_SKEL_UPDATE) runs again.
//! The binding (which pose slots, which offsets) is made on the title's script thread (`tick`, from `vise_link`) and
//! published as a whole through one atomic pointer; old bindings are kept until no pose thread is inside the callback.
//!
//! Safety: the preview copy only, never the played character (`cac_body_pure::target`); every routine byte-checked
//! once (a mismatch turns the feature off); the hook is put in only when a face control is first moved off zero;
//! nothing is bound while the title loads or fades (and for 2.5 s after); every title call and read is
//! `guard::guarded`, and a fault inside the pose callback unbinds everything at once (the title's values come back
//! on the next pose). Adults-only ranges are fixed in `cac_body_pure::face`.
//! Limits: the hook stays in for the title's run (the DLL is not unloaded); if Modmee itself is loaded, the routine's
//! bytes are its jump and the byte check turns this off (the two would collide).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Mutex;

use cac_body_pure as bp;
use cac_body_pure::face as fp;
use cac_body_pure::fit as cf;
use cac_body_pure::jiggle as jg;

/// Config `face_sculpt = on` (default off); set from `probe_live::configure`.
pub static ENABLED: AtomicBool = AtomicBool::new(false);
/// Config `jiggle = on` (default off): breast and butt bounce on the same pose hook (Modmee jiggle.inc, KLVS and
/// Z-ROX, GPL-3.0-or-later); pure part `cac_body_pure::jiggle`.
pub static JIGGLE_ON: AtomicBool = AtomicBool::new(false);

struct Site {
    rva: usize,
    bytes: &'static [u8],
}
const S_SKEL_POSE: Site = Site { rva: 0x04DA_5740, bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x28, 0x01, 0x00, 0x00] };
const S_SKEL_UPDATE: Site = Site { rva: 0x04DA_4DB0, bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x8b, 0x81, 0xd4, 0x01, 0x00, 0x00, 0x85, 0xc0, 0x7e, 0x4a] };
const S_SKEL_WORLD_POS: Site = Site { rva: 0x04FB_4F10, bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x68, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x50, 0x41, 0x83, 0xf8, 0xff] };
const S_SKEL_WORLD_ROT: Site = Site { rva: 0x0512_9280, bytes: &[0x56, 0x57, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x8c, 0x24, 0x80, 0x00] };
const S_BONE_ID_TO_IDX: Site = Site { rva: 0x0007_46E0, bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38] };
/// Standing hip-lift 1.0.2.1 job sites (Kerosene v0.13.0 MIT / Modmee v0.37.1 GPL-3.0).
const S_COPY_JOB: Site = Site { rva: 0x048A_DB00, bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38] };
const S_POSE_JOB: Site = Site { rva: 0x048A_B3F0, bytes: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8b, 0x41, 0x40] };
/// The title image's size (1.0.2.1); a vtable or getter outside it is not believed.
const IMAGE_SIZE: usize = 184_995_840;
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
const PED_RECORD: usize = 0x20;
const REC_MODEL_KEY: usize = 0x60;
const REBIND_CHECK_MS: u64 = 1_000;

// ------------------------------------------------------------------------------------------ what the pose hook reads

struct Ent {
    /// The bone this slot was bound for: the pose callback steers the slot only while the skeleton's slot table still
    /// maps this bone to it (Modmee 0.31.15 fs_mapping: a face streamed into the same skeleton can move joints).
    bone: i32,
    slot: usize,
    off: fp::Offset,
    st: fp::SlotState,
}

struct Set {
    skel: usize,
    slots: i32,
    /// The skeleton's bone count at bind (obj + 0x1D4); a different count means another layout: nothing is steered.
    count: u32,
    update: usize,
    ents: Vec<Ent>,
    /// Spring bones (jiggle), their constants and the time of the last pass.
    jig: Vec<jg::JEnt>,
    k: f32,
    c: f32,
    amt: [f32; 2],
    last: Option<std::time::Instant>,
    /// Clothes fit (`gm_*` garment rings + axial build) and garment-coupled jiggle followers (Modmee v0.37.1).
    fit: Vec<cf::FitEnt>,
    fit_off: [f32; cf::N],
    /// Standing hip-lift root bone `(bone_idx, slot)` and lift in metres for tall body scales (Modmee v0.37.1 / Kerosene v0.13.0).
    hip_root: Option<(i32, usize)>,
    hip_lift_m: f32,
    hip_base: [f32; 3],
    hip_last: [f32; 3],
    hip_seen: bool,
}

static LIVE: AtomicPtr<Set> = AtomicPtr::new(std::ptr::null_mut());
/// Threads inside the pose callback (counted before `LIVE` is read).
static BUSY: AtomicU32 = AtomicU32::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static FAULTS: AtomicU32 = AtomicU32::new(0);
/// Bindings no longer live, freed once no thread is inside the callback.
static OLD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static HOOKED: AtomicBool = AtomicBool::new(false);

fn publish(set: Option<Box<Set>>) {
    let new = set.map_or(std::ptr::null_mut(), Box::into_raw);
    let old = LIVE.swap(new, AcqRel);
    let Ok(mut g) = OLD.lock() else { return };
    if !old.is_null() {
        g.push(old as usize);
    }
    if BUSY.load(Acquire) == 0 {
        for p in g.drain(..) {
            // SAFETY: made by `Box::into_raw` above, no longer live, and no thread is inside the callback (any thread
            // entering now counts itself before it reads `LIVE`, which no longer holds these).
            drop(unsafe { Box::from_raw(p as *mut Set) });
        }
    }
}

/// The pose hook's callback: after the title posed `skel`, on whatever thread posed it.
unsafe extern "win64" fn pose_cb(skel: usize) {
    BUSY.fetch_add(1, AcqRel);
    let p = LIVE.load(Acquire);
    if !p.is_null() && unsafe { (*p).skel } == skel {
        // SAFETY: a live binding is only freed when no thread is counted in BUSY; `skel` matched before forming
        // `&mut *p`, and the same skeleton is posed by one thread at a time (as Modmee assumes).
        let set = unsafe { &mut *p };
        if crate::guard::guarded(|| apply(set)).is_err() {
            let _ = LIVE.compare_exchange(p, std::ptr::null_mut(), AcqRel, Relaxed);
            FAULTS.fetch_add(1, Relaxed);
        }
    }
    BUSY.fetch_sub(1, AcqRel);
}

/// Set by `apply` when the bound skeleton no longer matches (Modmee 0.31.15 d3358af: a body or LOD switch can keep the
/// skeleton object and change its slot map); the next tick binds again.
static STALE: AtomicBool = AtomicBool::new(false);

fn apply(set: &mut Set) {
    // SAFETY (whole function): reads and writes inside the skeleton's pose buffer, whose size was checked at bind
    // (2n+1 slots of 48 bytes) and whose slot count is checked again here; a fault comes back through the guard.
    unsafe {
        let buf = std::ptr::read_unaligned(set.skel as *const usize);
        let n = std::ptr::read_unaligned((set.skel + 0x1D8) as *const i32);
        if buf < 0x10000 || n != set.slots {
            STALE.store(true, Relaxed);
            return;
        }
        // Modmee 0.31.15 fs_mapping: never steer a slot after it has become another joint
        let count = std::ptr::read_unaligned((set.skel + 0x1D4) as *const u32);
        if count != set.count || count == 0 || count > 4096 {
            STALE.store(true, Relaxed);
            return;
        }
        let map = fp::slot_table(buf, n as usize);
        let still = |bone: i32, slot: usize| bone >= 0 && (bone as u32) < count && i32::from(std::ptr::read_unaligned((map + bone as usize * 2) as *const i16)) == slot as i32;
        if !set.ents.iter().all(|e| still(e.bone, e.slot)) {
            STALE.store(true, Relaxed);
            return;
        }
        for e in &mut set.ents {
            if e.slot >= n as usize {
                continue;
            }
            let at = fp::local_slot(buf, e.slot) as *mut [f32; 12];
            let mut d = std::ptr::read_unaligned(at);
            if fp::pose_apply(&mut e.st, &e.off, &mut d) {
                std::ptr::write_unaligned(at, d);
            }
        }
        let f: extern "win64" fn(usize) = std::mem::transmute(set.update);
        f(set.skel);
        // the springs (Modmee jg_pose): the parents' object-space places come from the update just made
        let mut jg_out = [[0.0f32; 3]; 4];
        let mut post_wrote = false;
        if !set.jig.is_empty() {
            let now = std::time::Instant::now();
            let dt = set.last.map_or(0.0, |l| now.duration_since(l).as_secs_f64());
            if !(dt > 0.0 && dt < jg::SAME_FRAME_S) {
                set.last = Some(now);
            }
            for e in &mut set.jig {
                if e.slot >= n as usize || e.pslot >= n as usize {
                    continue;
                }
                let at = fp::local_slot(buf, e.slot) as *mut [f32; 12];
                let p = std::ptr::read_unaligned((buf + (n as usize + 1 + e.pslot) * 48) as *const [f32; 12]);
                let mut d = std::ptr::read_unaligned(at);
                if let Some(off) = jg::pose_bone_out(e, &mut d, &p, dt, set.k, set.c, set.amt[e.grp.min(1)]) {
                    std::ptr::write_unaligned(at, d);
                    jg_out[(e.grp * 2 + e.side) & 3] = off;
                    post_wrote = true;
                }
            }
        }
        // Clothes fit (cm) + coupled breast/butt jiggle on overlying gm_* garment bones (Modmee v0.37.1 fit.inc)
        if !set.fit.is_empty() && set.fit.iter().all(|e| still(e.bone, e.slot) && (e.fol.is_none() || still(e.parent, e.pslot))) {
            for e in &mut set.fit {
                if e.slot >= n as usize {
                    continue;
                }
                let at = fp::local_slot(buf, e.slot) as *mut [f32; 12];
                let mut d = std::ptr::read_unaligned(at);
                let parent_obj = (e.fol.is_some() && e.pslot < n as usize).then(|| {
                    std::ptr::read_unaligned((buf + (n as usize + 1 + e.pslot) * 48) as *const [f32; 12])
                });
                let off_m = set.fit_off[e.grp.min(cf::N - 1)];
                if cf::pose_fit_bone(e, &mut d, parent_obj.as_ref(), off_m, &jg_out) {
                    std::ptr::write_unaligned(at, d);
                    post_wrote = true;
                }
            }
        }
        // Standing hip-lift for tall body scales (Modmee v0.37.1 / Kerosene v0.13.0)
        if set.hip_lift_m > 0.0 {
            if let Some((rbone, rslot)) = set.hip_root {
                if rslot < n as usize && still(rbone, rslot) {
                    let at = fp::local_slot(buf, rslot) as *mut [f32; 12];
                    let mut d = std::ptr::read_unaligned(at);
                    if fp::pose_base(set.hip_seen, &d[4..7], &set.hip_last, &mut set.hip_base) {
                        let nt = [set.hip_base[0], set.hip_base[1], set.hip_base[2] + set.hip_lift_m];
                        if (nt[0] + nt[1] + nt[2]).is_finite() {
                            d[4..7].copy_from_slice(&nt);
                            std::ptr::write_unaligned(at, d);
                            set.hip_last = nt;
                            set.hip_seen = true;
                            post_wrote = true;
                        }
                    }
                }
            }
        }
        if post_wrote {
            f(set.skel);
        }
    }
    HITS.fetch_add(1, Relaxed);
}

// ------------------------------------------------------------------------------------------ the skeleton

fn rd(a: usize) -> Option<usize> {
    if a < 0x10000 {
        return None;
    }
    crate::mem::u64(a).map(|v| v as usize).filter(|v| *v >= 0x10000)
}

fn site_ok(base: usize, s: &Site) -> bool {
    let mut b = vec![0u8; s.bytes.len()];
    crate::mem::bytes(base + s.rva, &mut b) && b == s.bytes
}

struct Skel {
    obj: usize,
    buf: usize,
    n: i32,
    count: u32,
    n0: u32,
}

/// The skeleton of a ped (Modmee st_open): the entity's vtable+0xA8 getter, then the header.
fn open_skel(base: usize, ped: usize) -> Option<Skel> {
    let in_image = |a: usize| a >= base && a < base + IMAGE_SIZE;
    let vt = rd(ped).filter(|v| in_image(*v))?;
    let getter = rd(vt + 0xA8).filter(|v| in_image(*v))?;
    // SAFETY: a getter of the entity's own vtable (inside the title image), one pointer argument; guarded.
    let f: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(getter) };
    let obj = crate::guard::guarded(|| f(ped)).ok().filter(|o| *o >= 0x10000)?;
    let buf = rd(obj)?;
    let parts = crate::mem::u32(obj + 0x14)?;
    let n0 = crate::mem::u32(obj + 0x1D0)?;
    let count = crate::mem::u32(obj + 0x1D4)?;
    let n = crate::mem::u32(obj + 0x1D8)? as i32;
    if !fp::skeleton_ok(n, count, parts, n0) {
        return None;
    }
    // the whole buffer must be readable: 2n+1 slots and the slot table
    let mut probe = [0u8; 8];
    let end = fp::slot_table(buf, n as usize) + count as usize * 2 - 8;
    if !crate::mem::bytes(end, &mut probe) {
        return None;
    }
    Some(Skel { obj, buf, n, count, n0 })
}

fn bone_index(base: usize, obj: usize, name: &str) -> Option<i32> {
    let f: extern "win64" fn(usize, u32, *mut i32) -> bool = unsafe { std::mem::transmute(base + S_BONE_ID_TO_IDX.rva) };
    let mut ix: i32 = -1;
    let id = fp::joaat(name);
    // SAFETY: the title's bone look-up (bytes checked); `ix` outlives the call; guarded.
    let ok = crate::guard::guarded(|| f(obj, id, &mut ix)).unwrap_or(false);
    (ok && ix >= 0).then_some(ix)
}

#[repr(C, align(16))]
#[derive(Default)]
struct V4([f32; 4]);

fn world(base: usize, rva: usize, obj: usize, bone: i32) -> Option<[f32; 4]> {
    let f: extern "win64" fn(usize, *mut V4, i32) = unsafe { std::mem::transmute(base + rva) };
    let mut v = V4::default();
    // SAFETY: the title's world position / rotation of a bone (bytes checked), into our aligned vector; guarded.
    crate::guard::guarded(|| f(obj, &mut v, bone)).ok()?;
    v.0.iter().all(|x| x.is_finite()).then_some(v.0)
}

fn pos(base: usize, obj: usize, bone: i32) -> Option<fp::V3> {
    world(base, S_SKEL_WORLD_POS.rva, obj, bone).map(|v| [v[0], v[1], v[2]])
}

fn rot(base: usize, obj: usize, bone: i32) -> Option<fp::Q> {
    world(base, S_SKEL_WORLD_ROT.rva, obj, bone)
}

/// A bone's parent (Modmee fs_parent): the skeleton data's table for the first n0 bones, the object's own after.
fn parent(s: &Skel, i: i32) -> Option<i32> {
    let p = if (i as u32) < s.n0 {
        let par0 = rd(rd(s.obj + 0x18)? + 0x40)?;
        crate::mem::u16(par0 + i as usize * 2)? as i16
    } else {
        let par1 = rd(s.obj + 0x198)?;
        crate::mem::u16(par1 + (i as u32 - s.n0) as usize * 2)? as i16
    };
    (p >= 0).then_some(i32::from(p))
}

fn slot_of(s: &Skel, bone: i32) -> Option<usize> {
    if bone < 0 || bone as u32 >= s.count {
        return None;
    }
    let slot = crate::mem::u16(fp::slot_table(s.buf, s.n as usize) + bone as usize * 2)? as i16;
    (slot >= 0 && i32::from(slot) < s.n).then_some(slot as usize)
}

/// Builds a binding of `values` onto the skeleton (Modmee fs_bind). Returns the set and how many listed bones this
/// body lacks; None when the head's directions cannot be read.
fn bind(base: usize, s: &Skel, values: &fp::Values, jv: &jg::Values, fv: &cf::Values, body_size: f32, hip_lift_on: bool, keep: Option<&Set>) -> Option<(Set, usize)> {
    let idx = |n: &str| bone_index(base, s.obj, n);
    let (k, c) = jg::spring(jv.0[2], jv.0[3]);
    let mut fit_off = [0.0f32; cf::N];
    for i in 0..cf::N {
        fit_off[i] = fv.metres(i);
    }
    let hip_sites_ok = site_ok(base, &S_COPY_JOB) && site_ok(base, &S_POSE_JOB);
    let hip_lift_m = if hip_lift_on && hip_sites_ok {
        cf::standing_hip_lift_m(body_size, 0.96, 0.25, false)
    } else {
        0.0
    };
    let hip_root = if hip_lift_m > 0.0 {
        idx("skel_root").or_else(|| idx("skel_pelvis")).and_then(|b| slot_of(s, b).map(|sl| (b, sl)))
    } else {
        None
    };
    let mut set = Set {
        skel: s.obj,
        slots: s.n,
        count: s.count,
        update: base + S_SKEL_UPDATE.rva,
        ents: Vec::new(),
        jig: Vec::new(),
        k,
        c,
        amt: [jv.0[0], jv.0[1]],
        last: None,
        fit: Vec::new(),
        fit_off,
        hip_root,
        hip_lift_m,
        hip_base: keep.filter(|k| k.skel == s.obj).map_or([0.0; 3], |k| k.hip_base),
        hip_last: keep.filter(|k| k.skel == s.obj).map_or([0.0; 3], |k| k.hip_last),
        hip_seen: keep.filter(|k| k.skel == s.obj).is_some_and(|k| k.hip_seen),
    };
    let mut missing = 0;
    if JIGGLE_ON.load(Relaxed) {
        for (g, pair) in jg::BONES.iter().enumerate() {
            if set.amt[g] <= 0.0 {
                continue;
            }
            for (side, bone) in pair.iter().enumerate() {
                let found = idx(bone).and_then(|b| Some((slot_of(s, b)?, slot_of(s, parent(s, b)?)?)));
                let Some((slot, pslot)) = found else {
                    missing += 1;
                    continue;
                };
                // keep what is known of the title's own value and the swing
                let old = keep.filter(|k| k.skel == s.obj).and_then(|k| k.jig.iter().find(|e| e.slot == slot)).copied();
                set.jig.push(jg::JEnt { slot, pslot, grp: g, side, ..old.unwrap_or_default() });
            }
        }
    }
    // Bind garment ring bones (cm clothes fit) and overlying garment jiggle followers
    for &(bname, grp) in cf::FIT_BONES {
        let fol = cf::follow_spring(bname).filter(|&(sp, _)| JIGGLE_ON.load(Relaxed) && set.amt[(sp / 2).min(1)] > 0.0);
        if set.fit_off[grp] == 0.0 && fol.is_none() {
            continue;
        }
        let Some(b) = idx(bname) else { continue };
        let Some(slot) = slot_of(s, b) else { continue };
        let (pb, pslot) = if fol.is_some() {
            match parent(s, b).and_then(|p| slot_of(s, p).map(|ps| (p, ps))) {
                Some(v) => v,
                None => continue,
            }
        } else {
            (-1, 0)
        };
        let old = keep.filter(|k| k.skel == s.obj).and_then(|k| k.fit.iter().find(|e| e.slot == slot)).copied();
        set.fit.push(cf::FitEnt {
            bone: b,
            parent: pb,
            slot,
            pslot,
            grp,
            fol,
            ..old.unwrap_or_default()
        });
    }
    if !values.any() && !keep.is_some_and(|k| k.skel == s.obj && !k.ents.is_empty()) {
        return Some((set, missing)); // no face work (and none to put back): springs/fit/hip-lift only
    }
    let [el, er, hd, nk] = fp::FRAME_BONES.map(|b| idx(b).and_then(|i| pos(base, s.obj, i)));
    let dirs = fp::head_frame(el?, er?, hd?, nk?)?;
    for (ci, c) in fp::FACE_CTLS.iter().enumerate() {
        for (k, bone) in c.bones.iter().enumerate() {
            let Some(bone) = bone else { continue };
            let Some((b, slot)) = idx(bone).and_then(|b| slot_of(s, b).map(|sl| (b, sl))) else {
                missing += 1;
                continue;
            };
            let e = match set.ents.iter().position(|e| e.slot == slot) {
                Some(i) => i,
                None => {
                    // keep what is known of the title's own values for this slot (no jump on a rebind)
                    let st = keep.filter(|k| k.skel == s.obj).and_then(|k| k.ents.iter().find(|e| e.slot == slot)).map_or(fp::SlotState::default(), |e| e.st);
                    set.ents.push(Ent { bone: b, slot, off: fp::Offset::default(), st });
                    set.ents.len() - 1
                }
            };
            let v = fp::clamp(ci, values.0[ci]).unwrap_or(0.0);
            if v == 0.0 {
                continue;
            }
            let br = rot(base, s.obj, b);
            let pr = parent(s, b).and_then(|p| rot(base, s.obj, p));
            let _ = fp::add_control(&mut set.ents[e].off, c.kind, v, k == 1, br, pr, &dirs);
        }
    }
    Some((set, missing))
}

// ------------------------------------------------------------------------------------------ tick

struct St {
    checked: bool,
    gate: bp::Gate,
    ped: usize,
    model: u64,
    skel: usize,
    last_rev: u64,
    bound_rev: u64,
    next_check: u64,
    dirty_at: Option<u64>,
    proof_at: Option<(u64, u64)>,
    refused_logged: bool,
    /// A bind that found only part of the list (a body half made): (bones missing, tried again from, until).
    /// Modmee 0.31.15 fs_bind: tried again each second for up to 60 s; a try that finds fewer is not taken.
    partial: Option<(usize, u64, u64)>,
}

static ST: Mutex<Option<St>> = Mutex::new(None);

pub fn note(what: &str, detail: &str) {
    crate::probe_live::emit_ext(&format!("face_{what}"), &[("detail", detail.to_string())]);
}

pub fn note_with(what: &str, detail: impl FnOnce() -> String) {
    crate::probe_live::emit_lazy("face_", what, detail);
}

fn disable(why: &str) {
    ENABLED.store(false, Relaxed);
    JIGGLE_ON.store(false, Relaxed);
    {
        let mut j = jg::lock();
        j.enabled = false;
        j.ready = false;
    }
    publish(None);
    let mut g = fp::lock();
    g.enabled = false;
    g.ready = false;
    g.reason = why.to_string();
    drop(g);
    note("disabled", why);
}

fn not_ready(why: &str) {
    let mut g = fp::lock();
    g.ready = false;
    if g.reason != why {
        g.reason = why.to_string();
    }
}

fn model_of(ped: usize) -> Option<u64> {
    crate::mem::u64(rd(ped + PED_RECORD)? + REC_MODEL_KEY).filter(|k| *k != 0)
}

fn load(model: u64) {
    let (v, bad) = crate::beside(&fp::file_name(model)).and_then(|p| std::fs::read_to_string(p).ok()).filter(|t| t.len() < 64 * 1024).map_or((fp::Values::default(), 0), |t| fp::from_text(&t));
    let mut g = fp::lock();
    g.model = model;
    g.values = v;
    g.rev += 1;
    g.loaded_rev = g.rev;
    drop(g);
    note_with("character", || format!("model={model:#x} refused_lines={bad}"));
}

fn save(model: u64, v: &fp::Values) {
    let Some(p) = crate::beside(&fp::file_name(model)) else { return };
    let tmp = p.with_extension("tmp");
    if std::fs::write(&tmp, fp::to_text(v)).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
        note_with("saved", || format!("model={model:#x}"));
    }
}

fn load_jiggle(model: u64) {
    let (v, bad) = crate::beside(&jg::file_name(model)).and_then(|p| std::fs::read_to_string(p).ok()).filter(|t| t.len() < 64 * 1024).map_or((jg::Values::default(), 0), |t| jg::from_text(&t));
    let mut g = jg::lock();
    g.values = v;
    g.rev += 1;
    g.loaded_rev = g.rev;
    drop(g);
    note_with("jiggle_character", || format!("model={model:#x} refused_lines={bad}"));
}

/// Wear confirmed: the face and bounce choices of the character in the menu are saved (owner 12-12: face changes
/// go on only through Wear).
pub fn wear_save() {
    crate::skin_tone::wear_save();
    let model = {
        let mut guard = ST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = guard.as_mut() else { return };
        st.dirty_at = None;
        st.model
    };
    if model == 0 {
        return;
    }
    let dirty = {
        let f = fp::lock();
        let fd = f.rev != f.loaded_rev;
        drop(f);
        let j = jg::lock();
        fd || j.rev != j.loaded_rev
    };
    if !dirty {
        return;
    }
    save_all(model);
    let mut f = fp::lock();
    f.loaded_rev = f.rev;
    drop(f);
    let mut j = jg::lock();
    j.loaded_rev = j.rev;
}

static RELOAD_PENDING: AtomicBool = AtomicBool::new(false);

/// Menu opened: the choices are read again from the files, so a Just exit leaves nothing behind.
/// Uses an atomic flag so the UI thread never blocks on `ST.lock()`.
pub fn reload_on_open() {
    RELOAD_PENDING.store(true, Relaxed);
    crate::skin_tone::reload_on_open();
}

/// Saves the face and bounce choices of `model` (each only when its feature is on).
fn save_all(model: u64) {
    if model == 0 {
        return;
    }
    if ENABLED.load(Relaxed) {
        let v = fp::lock().values;
        save(model, &v);
    }
    if JIGGLE_ON.load(Relaxed) {
        let v = jg::lock().values;
        if let Some(p) = crate::beside(&jg::file_name(model)) {
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, jg::to_text(&v)).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
                note_with("jiggle_saved", || format!("model={model:#x}"));
            }
        }
    }
}

fn install_hook(base: usize) -> Result<(), String> {
    if HOOKED.load(Acquire) {
        return Ok(());
    }
    let patch = crate::hook::hook_entry_after(base + S_SKEL_POSE.rva, S_SKEL_POSE.bytes, pose_cb, "face_pose_hook")?;
    match crate::hook::write_live(&[patch]) {
        Ok(_) => {
            HOOKED.store(true, Release);
            note_with("hook", || format!("in place at {:#x}", base + S_SKEL_POSE.rva));
            Ok(())
        }
        Err(f) => Err(format!("{} (modified={})", f.reason, f.modified)),
    }
}

/// On the title's script thread, through VISE, every script tick.
pub fn tick() {
    let (face_on, jig_on) = (ENABLED.load(Relaxed), JIGGLE_ON.load(Relaxed));
    if !face_on && !jig_on {
        return;
    }
    let Ok(mut guard) = ST.try_lock() else { return };
    let st = guard.get_or_insert_with(|| St { checked: false, gate: bp::Gate::new(), ped: 0, model: 0, skel: 0, last_rev: 0, bound_rev: u64::MAX, next_check: 0, dirty_at: None, proof_at: None, refused_logged: false, partial: None });
    if RELOAD_PENDING.swap(false, Relaxed) {
        st.dirty_at = None;
        st.model = 0;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    if !st.checked {
        st.checked = true;
        let all = [&S_SKEL_POSE, &S_SKEL_UPDATE, &S_SKEL_WORLD_POS, &S_SKEL_WORLD_ROT, &S_BONE_ID_TO_IDX];
        if !all.iter().all(|s| site_ok(base, s)) {
            disable("title routines are not what this build expects (byte check failed; Modmee loaded too?)");
            return;
        }
        let mut g = fp::lock();
        g.enabled = face_on;
        g.reason.clear();
        drop(g);
        jg::lock().enabled = jig_on;
        note_with("enabled", || format!("sites checked face={face_on} jiggle={jig_on}"));
    }
    if FAULTS.load(Relaxed) > 0 {
        disable("a fault inside the pose callback");
        return;
    }
    let now = crate::preview_copy::now_ms();
    let open = st.gate.update(crate::body_shape::blocked(base), now);
    let copy = crate::target::status().copy;
    let player = rd(base + RVA_PLAYER_PED).unwrap_or(0);
    let target = match bp::target(copy, player) {
        Ok(t) => t,
        Err(why) => {
            if st.ped != 0 {
                publish(None);
                st.ped = 0;
                st.skel = 0;
            }
            if !st.refused_logged {
                st.refused_logged = true;
                note_with("refused", || format!("why={why}"));
            }
            not_ready("Waiting for the preview character. Face changes only show on the preview.");
            return;
        }
    };
    st.refused_logged = false;
    if !open {
        // a load or fade: let go of the skeleton, bind again afterwards (Modmee: the heads move during a switch)
        if st.skel != 0 {
            publish(None);
            st.skel = 0;
        }
        not_ready("Waiting for the title to finish loading.");
        return;
    }
    let Some(model) = model_of(target) else { return not_ready("Waiting for the preview character.") };
    if model != st.model {
        st.dirty_at = None; // another character: choices not worn are dropped
        st.model = model;
        load(model);
        load_jiggle(model);
    }
    let (frev, floaded, fvalues) = {
        let g = fp::lock();
        (g.rev, g.loaded_rev, g.values)
    };
    let (jrev, jloaded, jvalues) = {
        let g = jg::lock();
        (g.rev, g.loaded_rev, g.values)
    };
    let (cf_rev, cf_values, hip_lift_on) = {
        let g = cf::lock();
        (g.rev, g.values, g.hip_lift_enabled)
    };
    let body_size = bp::shared::lock().ov.size.unwrap_or(1.0);
    let values = if face_on { fvalues } else { fp::Values::default() };
    let jv = if jig_on { jvalues } else { jg::Values([0.0, 0.0, 0.5, 0.5]) };
    let rev = frev ^ (jrev << 21) ^ (cf_rev << 42) ^ (body_size.to_bits() as u64);
    if rev != st.last_rev {
        st.last_rev = rev;
        if frev != floaded || jrev != jloaded {
            st.dirty_at = Some(now);
        }
    }
    // saved only by Wear (`wear_save`, owner 12-12); Just exit leaves the files and the next open loads them again
    // another skeleton (a respawned copy, a look change): bind again
    let mut again = rev != st.bound_rev || target != st.ped;
    let mut retry = false;
    if let Some((_, next, until)) = st.partial {
        if again || now > until {
            st.partial = None;
        } else if now >= next {
            again = true;
            retry = true;
        }
    }
    if STALE.swap(false, Relaxed) {
        again = true;
    }
    if now >= st.next_check {
        st.next_check = now + REBIND_CHECK_MS;
        match open_skel(base, target) {
            Some(s) if s.obj != st.skel => again = true,
            Some(_) => {}
            None => {
                publish(None);
                st.skel = 0;
                return not_ready("The preview character's skeleton cannot be read yet.");
            }
        }
    }
    if !again {
        if let Some((at, hits)) = st.proof_at {
            if now >= at {
                st.proof_at = None;
                note_with("proof", || format!("pose passes in the last second: {}", HITS.load(Relaxed) - hits));
            }
        }
        return;
    }
    st.ped = target;
    // nothing moved off the character's own and never hooked: nothing to do (the title's code stays untouched)
    if !values.any() && !jv.any() && !cf_values.any() && !(hip_lift_on && body_size > 1.001) && !HOOKED.load(Acquire) {
        st.bound_rev = rev;
        let mut g = fp::lock();
        g.ready = true;
        g.reason.clear();
        drop(g);
        jg::lock().ready = true;
        return;
    }
    let Some(s) = open_skel(base, target) else { return not_ready("The preview character's skeleton cannot be read yet.") };
    let live = LIVE.load(Acquire);
    // SAFETY: only read here, on the thread that publishes; never freed while live.
    let keep = (!live.is_null()).then(|| unsafe { &*live });
    let Some((set, missing)) = bind(base, &s, &values, &jv, &cf_values, body_size, hip_lift_on, keep) else {
        return not_ready("This body has no eye, head or neck bones to steer by.");
    };
    if retry {
        let (had, _, until) = st.partial.unwrap_or((0, 0, 0));
        st.partial = (missing > 0).then_some((had.min(missing), now + 1_000, until));
        if missing >= had {
            return; // found no more of the list than the live bind: keep it
        }
    } else {
        st.partial = (missing > 0).then_some((missing, now + 1_000, now + 60_000));
    }
    if let Err(why) = install_hook(base) {
        disable(&format!("pose hook not placed: {why}"));
        return;
    }
    let bones = set.ents.iter().filter(|e| !e.off.is_identity()).count();
    let springs = set.jig.len();
    let skel = set.skel;
    publish(Some(Box::new(set)));
    st.skel = skel;
    st.bound_rev = rev;
    st.proof_at = Some((now + 1_000, HITS.load(Relaxed)));
    let mut g = fp::lock();
    g.ready = true;
    g.reason.clear();
    drop(g);
    jg::lock().ready = true;
    note_with("bound", || format!("ped={target:#x} skeleton={skel:#x} bones_moved={bones} springs={springs} missing={missing}"));
}

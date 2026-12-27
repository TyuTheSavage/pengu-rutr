//! How a hand holds the phone on its side. The title poses a body for an upright phone; right after
//! that the arm that holds it is brought to the phone's end: the thumb on the edge above, three
//! fingers straight behind and the little finger below. The title poses it anew each time. The title
//! 1.0.2.1 only; without it the hand stays as it is.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::title::{self, Code, Fault, Title};
use super::turn::Place;
use super::{lock, now_ms};

mod hands;
use hands::Bend::{self, By, To};

/// The title's job that poses a body, where it calls the function that does.
const POSE_CALL: usize = 0x48A_B436;
const POSE_CALL_BYTES: [u8; 5] = [0xE8, 0x05, 0xA3, 0x4F, 0x00];
/// Works out where one bone is from its parent: (the skeleton, the bone).
const PLACE: usize = 0x4DA_4E20;
/// The bone of a name's hash: (the skeleton, the hash, out) whether there is one.
const BONE: usize = 0x7_46E0;
const KNOWN: [Code; 2] = [
    (
        "place of a bone",
        PLACE,
        &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xD8, 0, 0, 0,
        ],
    ),
    (
        "bone of a name",
        BONE,
        &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
            0xEC, 0x38,
        ],
    ),
];
/// Where an entity's class gives its skeleton.
const SKELETON_OF: u64 = 0xA8;
/// In a skeleton: how many bones, and how many of them are posed.
const BONES: u64 = 0x1D4;
const POSED: u64 = 0x1D8;
/// The most a skeleton is believed to have.
const MOST: u32 = 4096;
/// A posed bone: its turn from its parent as a quaternion, its place there and its scale.
const SLOT: usize = 48;
/// The bone a held object is put at.
const PROP: u32 = 0x81D2_D8BE;

type Turn = [f32; 4];

static BASE: AtomicUsize = AtomicUsize::new(0);
/// What poses a body: the title's function, or PengVIn's in its place.
static POSE: AtomicUsize = AtomicUsize::new(0);
/// The skeleton of the player's body, 0 while there is no phone in its hand.
static SKELETON: AtomicUsize = AtomicUsize::new(0);
/// When the home's script last said that the phone is held, in milliseconds.
static SAID: AtomicU64 = AtomicU64::new(0);
/// How long after that the arm goes back to how the title has it.
const LEFT: u64 = 250;
static ARM: Mutex<Holding> = Mutex::new(Holding::NONE);

/// The arm that holds the phone, and how it does.
struct Holding {
    arm: Option<Arc<Arm>>,
    held: Option<Held>,
}

impl Holding {
    const NONE: Holding = Holding {
        arm: None,
        held: None,
    };
}

/// How far an arm held the phone sideways when it was last posed, and where that took the phone's
/// bone, seen from where the title had it.
type Held = (f32, Joint);

/// The arm that holds the phone.
struct Arm {
    skeleton: usize,
    /// The upper arm and all that hangs on it, parents first.
    bones: Vec<(u32, Option<Bend>)>,
    /// The bones from the upper arm to the one the phone is at.
    reach: Vec<u32>,
    /// Where the turned phone goes in this hand.
    phone: [f32; 3],
}

impl Arm {
    const NONE: Arm = Arm {
        skeleton: 0,
        bones: Vec::new(),
        reach: Vec::new(),
        phone: [0.0; 3],
    };
}

/// A bone from its parent: its turn, then its place.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Joint(Turn, [f32; 3]);

impl Joint {
    const NONE: Joint = Joint([0.0, 0.0, 0.0, 1.0], [0.0; 3]);

    /// `on`, which hangs on this, from this one's parent.
    fn then(self, on: Joint) -> Joint {
        let [x, y, z] = rotated(self.0, on.1);
        let [a, b, c] = self.1;
        Joint(times(self.0, on.0), [a + x, b + y, c + z])
    }

    /// `to` as seen from this one.
    fn sees(self, to: Joint) -> Joint {
        let [x, y, z, w] = self.0;
        let back = [-x, -y, -z, w];
        let from = std::array::from_fn(|i| to.1[i] - self.1[i]);
        Joint(times(back, to.0), rotated(back, from))
    }
}

/// The turn `b`, then `a`.
fn times(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// `v` turned by `turn`.
fn rotated([x, y, z, w]: Turn, v: [f32; 3]) -> [f32; 3] {
    let back = [-x, -y, -z, w];
    let [a, b, c, _] = times(times([x, y, z, w], [v[0], v[1], v[2], 0.0]), back);
    [a, b, c]
}

/// The turn that is `share` of the way from `a` to `b`.
fn between(a: Turn, b: Turn, share: f32) -> Turn {
    let along: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
    let near = if along < 0.0 { -1.0 } else { 1.0 };
    let to: Turn = std::array::from_fn(|i| a[i] * (1.0 - share) + near * b[i] * share);
    let long = to.iter().map(|v| v * v).sum::<f32>().sqrt();
    if long.is_finite() && long > 1e-3 {
        to.map(|v| v / long)
    } else {
        a
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

/// `a` and `share` of `b`.
fn plus(a: [f32; 3], b: [f32; 3], share: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + b[i] * share)
}

/// The shortest turn that has `a` point where `b` does.
fn onto(a: [f32; 3], b: [f32; 3]) -> Turn {
    let long = (dot(a, a) * dot(b, b)).sqrt();
    let turn = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        long + dot(a, b),
    ];
    let size = turn.iter().map(|v| v * v).sum::<f32>().sqrt();
    if size > 1e-6 && size.is_finite() {
        turn.map(|v| v / size)
    } else {
        Joint::NONE.0
    }
}

/// The turns of an upper arm, a forearm and a hand that have the hand at `hand`, seen from what the
/// arm hangs on; the elbow is on the side it is with `turns`. `joints` are the three as they are. A
/// hand out of reach is as near as the arm goes.
fn reached(joints: [Joint; 3], turns: [Turn; 3], hand: Joint) -> [Turn; 3] {
    let [shoulder, elbow, wrist] = joints.map(|joint| joint.1);
    let (upper, lower) = (dot(elbow, elbow).sqrt(), dot(wrist, wrist).sqrt());
    let way = plus(hand.1, shoulder, -1.0);
    let far = dot(way, way).sqrt();
    if !(upper > 1e-3 && lower > 1e-3 && far > 1e-3) {
        return turns;
    }
    let ahead = way.map(|v| v / far);
    let far = far.clamp((upper - lower).abs() * 1.001, (upper + lower) * 0.999);
    // The elbow is on a circle about the way to the hand.
    let along = (upper * upper - lower * lower + far * far) / (2.0 * far);
    let aside = (upper * upper - along * along).max(0.0).sqrt();
    let was = rotated(turns[0], elbow);
    let side = plus(was, ahead, -dot(was, ahead));
    let size = dot(side, side).sqrt();
    if size < 1e-4 {
        return turns;
    }
    let to_elbow = plus(ahead.map(|v| v * along), side, aside / size);
    let to_hand = plus(ahead.map(|v| v * far), to_elbow, -1.0);
    let first = times(onto(was, to_elbow), turns[0]);
    let second = times(first, turns[1]);
    let second = times(onto(rotated(second, wrist), to_hand), second);
    let seen = |from: Turn, to: Turn| Joint(from, [0.0; 3]).sees(Joint(to, [0.0; 3])).0;
    [first, seen(first, second), seen(second, hand.0)]
}

/// Redirects the title's posing of bodies; before the title starts.
pub(super) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&KNOWN)?;
    let hook = posed as *const () as usize;
    let at = base + POSE_CALL;
    // SAFETY: a direct call in the title's code, checked by its bytes, which nothing runs yet.
    let pose = unsafe { pengvin_loader::replace::chain_call(at, &POSE_CALL_BYTES, hook) }
        .map_err(|why| why.to_string())?;
    POSE.store(pose, Ordering::Release);
    BASE.store(base, Ordering::Release);
    Ok(())
}

/// The player's body `ped` holds the phone, or no body does.
pub(super) fn hold(t: Title, ped: Option<u64>) -> Result<(), Fault> {
    let skeleton = match ped {
        Some(ped) if ped != 0 && BASE.load(Ordering::Acquire) != 0 => {
            t.skeleton(ped, SKELETON_OF)?
        }
        _ => 0,
    } as usize;
    if skeleton == 0 {
        SKELETON.store(0, Ordering::Release);
        // The next body to be there may be another one.
        *lock(&ARM) = Holding::NONE;
        return Ok(());
    }
    let known = lock(&ARM)
        .arm
        .as_ref()
        .is_some_and(|arm| arm.skeleton == skeleton);
    if !known {
        let arm = arm(t, skeleton)?;
        if arm.bones.is_empty() {
            tracing::warn!("phone: the arm of this body is not known; it stays as it is");
        }
        *lock(&ARM) = Holding {
            arm: Some(Arc::new(arm)),
            held: None,
        };
    }
    SAID.store(now_ms(), Ordering::Release);
    SKELETON.store(skeleton, Ordering::Release);
    Ok(())
}

/// The arm of `skeleton`; without bones when that is not as known.
fn arm(t: Title, skeleton: usize) -> Result<Arm, Fault> {
    let at = skeleton as u64;
    let none = Arm {
        skeleton,
        ..Arm::NONE
    };
    let mut bent = Vec::new();
    for name in hands::BENT {
        match t.bone(BONE, at, name)? {
            Some(bone) => bent.push(bone),
            None => return Ok(none),
        }
    }
    let Some(prop) = t.bone(BONE, at, PROP)? else {
        return Ok(none);
    };
    let count = title::read::<u32>(at + BONES).unwrap_or(0);
    let posed = title::read::<u32>(at + POSED).unwrap_or(0);
    let Some(buffer) = title::read::<u64>(at).filter(|_| count <= MOST && posed <= MOST) else {
        return Ok(none);
    };
    // After the places: a slot for each bone, then its parent.
    let slots = table(buffer as usize, posed as usize) as u64;
    let knuckle = title::read::<i16>(slots + u64::from(bent[hands::INDEX]) * 2)
        .and_then(|slot| u64::try_from(slot).ok())
        .and_then(|slot| title::read::<[f32; 7]>(buffer + slot * SLOT as u64));
    let Some([_, _, _, _, x, y, z]) = knuckle else {
        return Ok(none);
    };
    let grip = hands::grip(dot([x, y, z], [x, y, z]).sqrt());
    let bends: Vec<(u32, Bend)> = bent.into_iter().zip(grip.bends).collect();
    let parents = slots + u64::from(count) * 2;
    let parents: Vec<Option<u32>> = (0..u64::from(count))
        .map(|bone| title::read::<i16>(parents + bone * 2).and_then(|p| u32::try_from(p).ok()))
        .collect();
    let (bones, reach) = hanging(&parents, &bends, prop);
    Ok(Arm {
        bones,
        reach,
        phone: grip.phone,
        ..none
    })
}

type Hanging = (Vec<(u32, Option<Bend>)>, Vec<u32>);

/// The first of `bends` and all that hangs on it, parents first, and the way from it to `prop`; both
/// empty when that or one of the bends does not hang on it.
fn hanging(parents: &[Option<u32>], bends: &[(u32, Bend)], prop: u32) -> Hanging {
    let mut bones: Vec<(u32, Option<Bend>)> = Vec::new();
    let first = bends.first().map(|bend| bend.0);
    for (bone, parent) in (0..).zip(parents) {
        if Some(bone) == first || bones.iter().any(|b| Some(b.0) == *parent) {
            let bend = bends.iter().find(|bend| bend.0 == bone).map(|bend| bend.1);
            bones.push((bone, bend));
        }
    }
    let hangs = |bone| bones.iter().any(|b| b.0 == bone);
    if !hangs(prop) || !bends.iter().all(|bend| hangs(bend.0)) {
        return Hanging::default();
    }
    let mut reach = vec![prop];
    while reach.last().copied() != first {
        let last = reach.last().and_then(|&bone| parents[bone as usize]);
        reach.extend(last);
    }
    reach.reverse();
    (bones, reach)
}

/// Where the table of the slots is in the `buffer` of a skeleton with `posed` of them.
fn table(buffer: usize, posed: usize) -> usize {
    buffer + (2 * posed + 1) * SLOT
}

/// How far the title itself has the phone on its side, as it does for its camera, by how the phone's
/// bone is turned in the body: from 0 to 1.
fn sideways(bone: Turn) -> f32 {
    // Its right is the upright phone's right, and above on the side.
    let up = rotated(bone, [1.0, 0.0, 0.0])[2].clamp(-1.0, 1.0);
    // The title tilts an upright phone by up to 8 degrees, and has one on its side at 75.
    ((up.asin().to_degrees() - 15.0) / 55.0).clamp(0.0, 1.0)
}

/// How far the arm holds the phone sideways, where the turned phone goes for it, and where the phone's
/// bone is then in the space of the upright phone, where the title has it at `at`; `None` when the arm
/// is as the title has it.
pub(super) fn held(at: Place) -> Option<(Place, f32, [f32; 3])> {
    let (share, moved, phone) = {
        let holding = lock(&ARM);
        let (share, moved) = holding.held?;
        (share, moved, holding.arm.as_ref()?.phone)
    };
    let out = |v: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|i| (0..3).map(|axis| v[axis] * at[axis][i]).sum())
    };
    let mut to = at;
    for (axis, v) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        to[axis][..3].copy_from_slice(&out(rotated(moved.0, v)));
    }
    for (to, by) in to[3].iter_mut().zip(out(moved.1)) {
        *to += by;
    }
    Some((to, share, phone))
}

extern "win64" fn posed(skeleton: usize, clip: usize, moves: usize) {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the function that was called here, with what the title gave it.
    let pose: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(POSE.load(Ordering::Acquire)) };
    pose(skeleton, clip, moves);
    if skeleton == 0 || skeleton != SKELETON.load(Ordering::Acquire) {
        return;
    }
    // Not locked while the title's function runs.
    let arm = lock(&ARM).arm.clone();
    let Some(arm) = arm.filter(|arm| arm.skeleton == skeleton) else {
        return;
    };
    if now_ms().saturating_sub(SAID.load(Ordering::Acquire)) > LEFT {
        super::turn::want(false);
    }
    // SAFETY: the title's own function, checked by its bytes.
    let place: extern "win64" fn(usize, u32) = unsafe { std::mem::transmute(base + PLACE) };
    // SAFETY: the title posed this skeleton just now on this thread, so its buffer is there.
    let held = unsafe { bend(&arm, super::turn::now(), |bone| place(skeleton, bone)) };
    let mut holding = lock(&ARM);
    if holding
        .arm
        .as_ref()
        .is_some_and(|now| Arc::ptr_eq(now, &arm))
    {
        holding.held = held;
    }
}

/// Bends the `arm` to hold the phone `share` of the way on its side, or by what the title leaves of
/// that; `place` is told each bone that moves, parents first. `None` when the arm is left as the title
/// has it, as one whose skeleton has no pose or is not laid out as known.
///
/// # Safety
/// The arm's skeleton is laid out as the title does, and only this thread uses it.
unsafe fn bend(arm: &Arm, share: f32, place: impl Fn(u32)) -> Option<Held> {
    if share <= 0.0 {
        return None;
    }
    // SAFETY: the caller's.
    let (buffer, count, slots) = unsafe {
        (
            *(arm.skeleton as *const usize),
            *((arm.skeleton + BONES as usize) as *const u32),
            *((arm.skeleton + POSED as usize) as *const u32),
        )
    };
    if buffer == 0 || count > MOST || slots > MOST {
        return None;
    }
    let slots = slots as usize;
    let slot = |bone: u32| -> Option<*mut Joint> {
        // SAFETY: the table has an entry for each bone.
        let slot = (bone < count)
            .then(|| unsafe { *(table(buffer, slots) as *const i16).add(bone as usize) })?;
        let slot = usize::try_from(slot).ok().filter(|&slot| slot < slots)?;
        Some((buffer + slot * SLOT) as *mut Joint)
    };
    let title = arm.reach.last().and_then(|&phone| slot(phone)).map(|at| {
        // SAFETY: after the slots and one more there is each bone's place in the body, in their order.
        sideways(unsafe { (*at.byte_add((slots + 1) * SLOT)).0 })
    });
    let share = share * (1.0 - title.unwrap_or(0.0));
    if share <= 0.0 {
        return Some((0.0, Joint::NONE));
    }
    // The phone's bone from the arm's first when a body that does not sway is bent by `share`: so the
    // phone keeps its place in the hand however the title moves that.
    let reach = |share: f32| {
        arm.reach.iter().try_fold(Joint::NONE, |on, &bone| {
            // SAFETY: a slot starts with the turn and the place.
            let mut at = unsafe { slot(bone)?.read() };
            let bend = arm.bones.iter().find(|b| b.0 == bone)?.1;
            if let Some(By(from, by)) = bend {
                at.0 = times(from, between(Joint::NONE.0, by, share));
            }
            Some(on.then(at))
        })
    };
    let held = reach(0.0).zip(reach(share));
    let (was, now) = held.filter(|_| !arm.reach.is_empty())?;
    let moved = was.sees(now);
    let bent = arm.reach.first_chunk::<3>().and_then(|&three| {
        // SAFETY: as above.
        let at = |bone: u32| unsafe { Some(slot(bone)?.read()) };
        let by = |bone: u32| arm.bones.iter().find(|b| b.0 == bone)?.1;
        let joints = [at(three[0])?, at(three[1])?, at(three[2])?];
        let mut on = Joint::NONE;
        for &bone in &arm.reach[3..] {
            on = on.then(at(bone)?);
        }
        let mut turns = [Joint::NONE.0; 3];
        for (i, bone) in three.into_iter().enumerate() {
            let Some(By(_, by)) = by(bone) else {
                return None;
            };
            turns[i] = times(joints[i].0, between(Joint::NONE.0, by, share));
        }
        let title = joints[0].then(joints[1]).then(joints[2]).then(on);
        let hand = title.then(moved).then(on.sees(Joint::NONE));
        Some((three, reached(joints, turns, hand)))
    });
    for &(bone, bend) in &arm.bones {
        if let (Some(at), Some(bend)) = (slot(bone), bend) {
            // SAFETY: as above.
            unsafe {
                let turn = (*at).0;
                let set = bent.and_then(|(three, turns)| {
                    let i = three.iter().position(|&of| of == bone)?;
                    Some(turns[i])
                });
                (*at).0 = match (set, bend) {
                    (Some(set), _) => set,
                    (None, By(_, by)) => times(turn, between(Joint::NONE.0, by, share)),
                    (None, To(to)) => between(turn, to, share),
                };
            }
        }
        place(bone);
    }
    Some((share, moved))
}

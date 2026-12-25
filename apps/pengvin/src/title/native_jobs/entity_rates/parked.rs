use super::{
    CAMERA, SECTOR, TITLE, VIEWED, call, distance_squared, place, player, pool, read, same, zoom,
};
use pengvin_loader::detour::{DetourError, detour};
use pengvin_loader::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

const DRIVERS: usize = 0xa21_b6a0;
const VEHICLES: usize = 0x99a_b2f0;
const DISTANCE: f32 = 25.0;
const JUMP: f32 = 4.0;
const REACH: f32 = 40.0;

const FORCED: u32 = 0x8;
const PARKED: u32 = 0x10;
const SLICED: u32 = 0x10;
const STILL: f32 = 1e-8;
const ASLEEP: u8 = 2;

const SETTLED: u8 = 40;
const TURNS: u32 = 16;
const SEEN_TURNS: u32 = 4;
const AWAY_TURNS: u32 = 8;
const ROWS: usize = 1024;
const VEHICLE: u32 = 2;

const POSE: usize = 0;
const WHEELS: usize = 1;
const HIDDEN: usize = 2;
const DETAIL: usize = 3;
const BOUNDS: usize = 4;
const RATE: usize = 5;
const SOUND: usize = 6;
const OUTLINE: usize = 7;
const STAND: usize = 8;
const SHOWN: usize = 9;
const MIND: usize = 10;
const STANDSTILL: usize = 11;
const REGION: usize = 12;
const ANCHORS: usize = 13;
const CABIN: usize = 14;
const EMITTERS: usize = 15;
const KINDS: usize = 16;

struct Row {
    vehicle: AtomicU32,
    seen: AtomicU32,
    still: AtomicU8,
    posed: AtomicBool,
    bare: AtomicBool,
    away: AtomicBool,
    views: AtomicU8,
    thought: AtomicU32,
    place: AtomicU64,
}

static ROW: [Row; ROWS] = [const {
    Row {
        vehicle: AtomicU32::new(0),
        seen: AtomicU32::new(0),
        still: AtomicU8::new(0),
        posed: AtomicBool::new(true),
        bare: AtomicBool::new(false),
        away: AtomicBool::new(false),
        views: AtomicU8::new(0),
        thought: AtomicU32::new(0),
        place: AtomicU64::new(0),
    }
}; ROWS];
static FRAME: AtomicU32 = AtomicU32::new(0);
static FRESH: AtomicU32 = AtomicU32::new(0);
static LAST: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static REAL: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];

type Pass = unsafe extern "win64" fn();
type Tick = unsafe extern "win64" fn(*mut u8) -> usize;
type Mind = unsafe extern "win64" fn(*mut u8, f32) -> usize;
type Skeleton = unsafe extern "win64" fn(*mut u8) -> *const u8;
type Plays = unsafe extern "win64" fn(*mut u8, *mut u8) -> u8;

struct Calls {
    pass: Pass,
    plays: Plays,
}

static CALLS: OnceLock<Calls> = OnceLock::new();

fn put<T: Copy + PartialEq>(was: T, now: T, store: impl FnOnce(T)) -> bool {
    let changed = was != now;
    if changed {
        store(now);
    }
    changed
}

fn fetch(at: *const u8) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at.cast()) };
}

unsafe fn fingerprint(entity: *const u8) -> u64 {
    let words: [u64; 8] = unsafe { read(entity, 0x40) };
    words
        .into_iter()
        .fold(0x9e37_79b9_7f4a_7c15, |sum: u64, word| {
            (sum ^ word)
                .wrapping_mul(0xff51_afd7_ed55_8ccd)
                .rotate_left(29)
        })
}

unsafe fn jumped(camera: *const u8, view: f32) -> bool {
    let [x, y, z]: [f32; 3] = unsafe { read(camera, 0x70) };
    let sector: [i16; 2] = unsafe { read(camera, 0x7c) };
    let now = [
        x + f32::from(sector[0]) * SECTOR,
        y + f32::from(sector[1]) * SECTOR,
        z,
        view,
    ];
    let mut apart = 0.0;
    for (last, now) in LAST.iter().zip(now) {
        let before = f32::from_bits(last.swap(now.to_bits(), Ordering::Relaxed));
        apart += (now - before) * (now - before);
    }
    apart.is_nan() || apart >= JUMP * JUMP
}

struct Scene {
    player: *const u8,
    camera: *const u8,
    near: f32,
    views: *const u32,
}

impl Scene {
    unsafe fn views(&self, id: u32) -> u8 {
        if self.views.is_null() {
            return u8::MAX;
        }
        let index = id as usize & 0x1_ffff;
        let marks = unsafe { self.views.add(index / 8).read_volatile() };
        (marks >> (index % 8 * 4)) as u8 & 0xf
    }

    unsafe fn away(&self, driver: *const u8, entity: *const u8) -> bool {
        unsafe {
            (driver.is_null() || read::<u32>(driver, 0x10) & FORCED == 0) && self.far(entity, REACH)
        }
    }

    unsafe fn far(&self, entity: *const u8, reach: f32) -> bool {
        let clear = |near: f32, from: *const u8| {
            let apart = near + reach;
            unsafe { distance_squared(entity, from) > apart * apart }
        };
        !self.player.is_null() && clear(DISTANCE, self.player) && clear(self.near, self.camera)
    }

    unsafe fn settled(&self, driver: *const u8, entity: *const u8) -> bool {
        unsafe {
            let body: *const u8 = read(entity, 0x38);
            if driver.is_null() {
                return body.is_null() && self.far(entity, REACH);
            }
            read::<u32>(driver, 0x10) & FORCED == 0
                && read::<u32>(driver, 0x14) & PARKED != 0
                && read::<u32>(driver, 0x28) & SLICED != 0
                && read::<f32>(driver, 0x64) < STILL
                && (body.is_null() || read::<u8>(body, 0x156) == ASLEEP)
                && self.far(entity, read::<f32>(driver, 0x4c).clamp(0.0, REACH))
        }
    }

    unsafe fn look(&self, pool: usize, driven: bool, frame: u32) {
        let mut found = [(ptr::null_mut::<u8>(), ptr::null_mut::<u8>()); ROWS];
        let mut count = 0;
        unsafe {
            pool::each(pool, |_, component| {
                let entity = (read::<usize>(component, 8) & !15) as *mut u8;
                if !entity.is_null() && count < ROWS {
                    fetch(entity);
                    fetch(entity.wrapping_add(0x40));
                    fetch(entity.wrapping_add(0x80));
                    found[count] = (component, entity);
                    count += 1;
                }
            });
            let found = &found[..count];
            for (i, &(component, entity)) in found.iter().enumerate() {
                if let Some(&(_, next)) = found.get(i + 6) {
                    fetch(read::<*const u8>(next, 0x38).wrapping_add(0x156));
                }
                let id: u32 = read(entity, 0x9c);
                let Some(row) = row_of(id) else { continue };
                if row.seen.load(Ordering::Relaxed) == frame {
                    continue;
                }
                row.seen.store(frame, Ordering::Relaxed);
                if row.vehicle.load(Ordering::Relaxed) != id
                    || row.bare.load(Ordering::Relaxed) == driven
                {
                    row.still.store(0, Ordering::Release);
                    row.posed.store(true, Ordering::Relaxed);
                    row.bare.store(!driven, Ordering::Relaxed);
                    row.thought.store(frame, Ordering::Relaxed);
                    row.vehicle.store(id, Ordering::Release);
                }
                let place = fingerprint(entity);
                let moved = put(row.place.load(Ordering::Relaxed), place, |place| {
                    row.place.store(place, Ordering::Relaxed);
                });
                let driver = if driven { component } else { ptr::null_mut() };
                let views = self.views(id);
                let turned = put(row.views.load(Ordering::Relaxed), views, |views| {
                    row.views.store(views, Ordering::Relaxed);
                });
                let still = if moved || !self.settled(driver, entity) {
                    0
                } else {
                    let still = row.still.load(Ordering::Relaxed).saturating_add(1);
                    still.min(if turned { SETTLED - 1 } else { u8::MAX })
                };
                let away =
                    still < SETTLED && u32::from(views) & CAMERA == 0 && self.away(driver, entity);
                row.still.store(still, Ordering::Release);
                row.away.store(away, Ordering::Release);
            }
        }
    }
}

unsafe extern "win64" fn look() {
    let title = TITLE.get().unwrap();
    let frame = FRAME.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    unsafe {
        let player = player(title);
        let view = title.view();
        if jumped(title.camera(), view) || player.is_null() || !(1.0..179.0).contains(&view) {
            FRESH.store(frame.wrapping_add(2), Ordering::Release);
        }
        let marks = title.base + VIEWED + VEHICLE as usize * 16;
        let scene = Scene {
            player,
            camera: title.camera(),
            near: DISTANCE * zoom(view.clamp(1.0, 179.0)),
            views: (marks as *const *const u32).read_volatile(),
        };
        scene.look(title.base + DRIVERS, true, frame);
        scene.look(title.base + VEHICLES, false, frame);
        (CALLS.get().unwrap().pass)();
    }
}

fn row_of(id: u32) -> Option<&'static Row> {
    if id >> 17 & 0x1f != VEHICLE {
        return None;
    }
    ROW.get(id as usize & 0x1_ffff)
}

unsafe fn row(component: *const u8) -> Option<(&'static Row, *mut u8, u32)> {
    unsafe {
        let entity = (read::<usize>(component, 8) & !15) as *mut u8;
        if entity.is_null() {
            return None;
        }
        let id: u32 = read(entity, 0x9c);
        let row = row_of(id)?;
        (row.vehicle.load(Ordering::Acquire) == id).then_some((row, entity, id))
    }
}

fn turn(id: u32, turns: u32) -> bool {
    let frame = FRAME.load(Ordering::Acquire);
    frame.wrapping_add(id).is_multiple_of(turns)
        || FRESH.load(Ordering::Acquire).wrapping_sub(frame) as i32 > 0
}

fn waits(row: &Row, id: u32, turns: u32) -> bool {
    row.still.load(Ordering::Acquire) >= SETTLED && !turn(id, turns)
}

fn drifts(row: &Row, id: u32) -> bool {
    row.away.load(Ordering::Acquire) && !turn(id, AWAY_TURNS)
}

unsafe fn stirred(entity: *mut u8) -> bool {
    unsafe {
        let methods: *const u8 = read(entity, 0);
        let skeleton: Skeleton = read(methods, 0x98);
        let held = skeleton(entity);
        if held.is_null() {
            return true;
        }
        let other: *const u8 = read(held, 0x18);
        if other.is_null() {
            read::<u8>(held, 0x20) != 0
        } else {
            other.read() != 0
        }
    }
}

unsafe fn spared<const KIND: usize>(component: *mut u8) -> bool {
    unsafe {
        let Some((row, entity, id)) = row(component) else {
            return false;
        };
        match KIND {
            POSE => {
                if row.bare.load(Ordering::Relaxed) {
                    row.still.store(0, Ordering::Release);
                }
                let calls = CALLS.get().unwrap();
                let spared = (drifts(row, id) || waits(row, id, TURNS) && !stirred(entity))
                    && (calls.plays)(entity, read(component, 0x30)) & 1 == 0;
                row.posed.store(!spared, Ordering::Release);
                spared
            }
            HIDDEN if row.bare.load(Ordering::Relaxed) => drifts(row, id) || waits(row, id, TURNS),
            WHEELS | HIDDEN => !row.posed.load(Ordering::Acquire),
            RATE => {
                !row.posed.load(Ordering::Acquire)
                    && (drifts(row, id) || waits(row, id, SEEN_TURNS))
            }
            DETAIL => drifts(row, id) || waits(row, id, SEEN_TURNS),
            OUTLINE => drifts(row, id) || waits(row, id, TURNS),
            SHOWN => waits(row, id, SEEN_TURNS),
            _ => waits(row, id, TURNS),
        }
    }
}

pub(in crate::title::native_jobs) fn detail_waits(id: u32) -> bool {
    row_of(id).is_some_and(|row| {
        row.vehicle.load(Ordering::Acquire) == id && (drifts(row, id) || waits(row, id, SEEN_TURNS))
    })
}

unsafe extern "win64" fn tick<const KIND: usize>(component: *mut u8) -> usize {
    unsafe {
        if spared::<KIND>(component) {
            return 1;
        }
        std::mem::transmute::<usize, Tick>(REAL[KIND].load(Ordering::Acquire))(component)
    }
}

unsafe extern "win64" fn straight<const KIND: usize>(component: *mut u8) -> usize {
    unsafe {
        if let Some((row, ..)) = row(component) {
            row.still.store(0, Ordering::Release);
            row.posed.store(true, Ordering::Release);
        }
        std::mem::transmute::<usize, Tick>(REAL[KIND].load(Ordering::Acquire))(component)
    }
}

unsafe extern "win64" fn think(component: *mut u8, step: f32) -> usize {
    unsafe {
        let real = std::mem::transmute::<usize, Mind>(REAL[MIND].load(Ordering::Acquire));
        let Some((row, _, id)) = row(component) else {
            return real(component, step);
        };
        if waits(row, id, TURNS) {
            return 1;
        }
        let frame = FRAME.load(Ordering::Relaxed);
        let passed = frame.wrapping_sub(row.thought.swap(frame, Ordering::Relaxed));
        real(component, step * passed.clamp(1, TURNS) as f32)
    }
}

struct Hook {
    name: &'static str,
    kind: usize,
    range: [usize; 2],
    digest: &'static str,
    displaced: &'static [u8],
    with: usize,
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let hooks = [
        Hook {
            name: "pose",
            kind: POSE,
            range: [0x4da_45d0, 0x4da_4a19],
            digest: "ee740db118de212a64f1c2d1f688c8ced8d4b88704267a9d496dcb419ce06004",
            displaced: &[0x41, 0x56, 0x56, 0x57, 0x53],
            with: tick::<POSE> as *const () as usize,
        },
        Hook {
            name: "wheels",
            kind: WHEELS,
            range: [0x4e2_a0d0, 0x4e2_a2bc],
            digest: "ec93074477723e055263121b9bf8cf58b925595175a28d0cbc426e595b450498",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            with: tick::<WHEELS> as *const () as usize,
        },
        Hook {
            name: "hidden parts",
            kind: HIDDEN,
            range: [0x4ec_e550, 0x4ec_e580],
            digest: "fe70a5cf47b3a2b39488bd2e7c4cee2eeafd18b238d343922aa6482da78afd06",
            displaced: &[0x56, 0x48, 0x83, 0xec, 0x20],
            with: tick::<HIDDEN> as *const () as usize,
        },
        Hook {
            name: "detail",
            kind: DETAIL,
            range: [0x3d4_3bd0, 0x3d4_4c75],
            digest: "39c03405c61bceddbd420094f4005e9ee63d355edfa8a9b424236cbdaec7642a",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            with: tick::<DETAIL> as *const () as usize,
        },
        Hook {
            name: "bounds",
            kind: BOUNDS,
            range: [0x37e_be40, 0x37e_c112],
            digest: "37d1ac4ec855de78951cf19d2f40196a6a1dbe54793dc692457b1abaa33cc286",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            with: tick::<BOUNDS> as *const () as usize,
        },
        Hook {
            name: "rate",
            kind: RATE,
            range: [0x3d1_6d00, 0x3d1_6f2f],
            digest: "76d92c99b1f660cac66669448311644a64fae5a76c82f6a72969ed453d809cd5",
            displaced: &[0x41, 0x56, 0x56, 0x57, 0x55],
            with: tick::<RATE> as *const () as usize,
        },
        Hook {
            name: "sound",
            kind: SOUND,
            range: [0x3d1_9df0, 0x3d1_9fc0],
            digest: "c8e6a37c5e2bf35b54bfd81c05271f5a8380a5194b0412fd1616394b76905e2b",
            displaced: &[0x56, 0x57, 0x53, 0xb8, 0x80, 0x10, 0, 0],
            with: tick::<SOUND> as *const () as usize,
        },
        Hook {
            name: "outline",
            kind: OUTLINE,
            range: [0x4ee_6e90, 0x4ee_70f6],
            digest: "2e80404dfdda72238ef26b7778bb28645e286627793577ad2a431a754045f0dc",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            with: tick::<OUTLINE> as *const () as usize,
        },
        Hook {
            name: "stand",
            kind: STAND,
            range: [0x528_e1d0, 0x528_e7eb],
            digest: "99154a3a9e8f2bbb5f4dcce280e7badf145f04ee1b80056db594e92774dd94ed",
            displaced: &[0x41, 0x56, 0x56, 0x57, 0x55],
            with: tick::<STAND> as *const () as usize,
        },
        Hook {
            name: "shown",
            kind: SHOWN,
            range: [0x4eb_bd20, 0x4eb_beae],
            digest: "e1fe08a3b300042f050c6eeaf7e25c6436587a341afc9333b0b4cfcd57af4fa0",
            displaced: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40],
            with: tick::<SHOWN> as *const () as usize,
        },
        Hook {
            name: "standstill",
            kind: STANDSTILL,
            range: [0x86_0bd0, 0x86_1dfd],
            digest: "052d4bad7c3410137032d580bbd4bd8e528ddb7e4b7dbf3caff78959766d0156",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            with: tick::<STANDSTILL> as *const () as usize,
        },
        Hook {
            name: "region",
            kind: REGION,
            range: [0x37e_7d00, 0x37e_7d50],
            digest: "5d0136dd5df7430f48419275e997f43b8b69e86cbce376f050c21c6b2a02ea42",
            displaced: &[0x56, 0x48, 0x83, 0xec, 0x20],
            with: tick::<REGION> as *const () as usize,
        },
        Hook {
            name: "anchors",
            kind: ANCHORS,
            range: [0x3d5_8d40, 0x3d5_8f04],
            digest: "531996c733458c3c3823b7556cf72031a54c1db298a364c47ddc45b7fc9ed8b2",
            displaced: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            with: tick::<ANCHORS> as *const () as usize,
        },
        Hook {
            name: "cabin",
            kind: CABIN,
            range: [0x4fd_ad60, 0x4fd_ada9],
            digest: "276bf7ca442e507b30744bf21ac1e7fefd6e2033b4fae7d5b6501221978370f3",
            displaced: &[0x56, 0x48, 0x83, 0xec, 0x20],
            with: tick::<CABIN> as *const () as usize,
        },
        Hook {
            name: "emitters",
            kind: EMITTERS,
            range: [0x50e_68a0, 0x50e_68ed],
            digest: "a9bf5a8e093af496d594e900780def128ff8fc726b3a12c7b1ea1e45b24dc610",
            displaced: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
            with: tick::<EMITTERS> as *const () as usize,
        },
        Hook {
            name: "mind",
            kind: MIND,
            range: [0x518_c6d0, 0x518_cc98],
            digest: "6b894b9e1a7ad0670fe6fd9378fc7d1523e5a2aaaee191379edf44d8ae719f07",
            displaced: &[0x48, 0x8b, 0x41, 0x08, 0x48, 0x83, 0xe0, 0xf0],
            with: think as *const () as usize,
        },
    ];
    let known = unsafe {
        same(
            base,
            0x103_2b10,
            0x103_3245,
            "72c3218feb0a63736e4b2cf6a6cf618062c4679a5afade03222a3158b3783e9e",
        ) && same(
            base,
            0x4da_4ae0,
            0x4da_4c52,
            "caf0d72891db5e6a26c00f212a924c3cf4cbbb3715b49722544f91648063a189",
        )
    };
    if !known {
        tracing::warn!("parked vehicles: keeping the title's own");
        return Ok(());
    }
    let calls = unsafe {
        Calls {
            pass: std::mem::transmute::<usize, Pass>(base + 0x103_2b10),
            plays: std::mem::transmute::<usize, Plays>(base + 0x4da_4ae0),
        }
    };
    if CALLS.set(calls).is_err() {
        return Ok(());
    }
    let with = look as *const () as usize;
    let look = call(base, "parked_vehicles", 0x103_2af4, 0x103_2b10, with);
    if !place("parked vehicles", &[look])? {
        return Ok(());
    }
    let mut posed = false;
    for hook in &hooks {
        if matches!(hook.kind, WHEELS | HIDDEN) && !posed {
            continue;
        }
        let [start, end] = hook.range;
        if !unsafe { same(base, start, end, hook.digest) } {
            tracing::warn!(
                name = hook.name,
                "parked vehicles: instructions differ, left out"
            );
            continue;
        }
        let real = &REAL[hook.kind];
        match unsafe { detour(base + start, hook.displaced, &[], hook.with, real) } {
            Ok(()) => {}
            Err(error @ DetourError::Write(..)) => {
                tracing::error!(%error, name = hook.name, "parked vehicles: a tick may be half replaced");
                continue;
            }
            Err(error) => {
                tracing::warn!(%error, name = hook.name, "parked vehicles: left out");
                continue;
            }
        }
        posed |= hook.kind == POSE;
        let (at, with) = match hook.kind {
            POSE => (0x3d6_cd18, straight::<POSE> as *const () as usize),
            DETAIL => (0x38d_8d24, straight::<DETAIL> as *const () as usize),
            _ => continue,
        };
        place(
            "parked vehicles, direct calls",
            &[call(base, "parked_vehicles_direct", at, start, with)],
        )?;
    }
    Ok(())
}

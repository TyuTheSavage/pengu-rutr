use super::seen::Seen;
use super::{TITLE, TURN, Title, call, distance_squared, place, read, same, zoom};
use crate::title::native_jobs::body::{self, Span};
use pengvin_loader::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const AWAY: f32 = 60.0;
pub(super) const FAR_AWAY: f32 = 120.0;
const HERTZ: [f32; 2] = [30.0, 15.0];
const LONGEST: f32 = 6.0;
const VIEWS: [usize; 6] = [
    0x8fd_c4e0, 0x8fd_c4e8, 0x98e_6410, 0x98e_6418, 0x98e_6420, 0x98e_6428,
];

type Pose = unsafe extern "win64" fn(*mut u8);
type Materials = unsafe extern "win64" fn(*const Span);
type Material = unsafe extern "win64" fn(*const u8, *const u8);

struct Calls {
    pose: Pose,
    materials: Materials,
    material: Material,
}

static CALLS: OnceLock<Calls> = OnceLock::new();
static VEHICLES: Recent<{ 1 << 11 }> = Recent::new();
static MODELS: Recent<{ 1 << 15 }> = Recent::new();

struct Recent<const N: usize>([AtomicU32; N]);

struct Slot<'a> {
    held: &'a AtomicU32,
    tag: u32,
    seed: u8,
}

impl Slot<'_> {
    fn turn(&self) -> Option<u8> {
        let held = self.held.load(Ordering::Relaxed);
        ((held ^ self.tag) >> 8 == 0).then_some(held as u8)
    }
}

impl<const N: usize> Recent<N> {
    const fn new() -> Self {
        assert!(N.is_power_of_two() && N <= 1 << 16);
        Self([const { AtomicU32::new(0) }; N])
    }

    fn slot(&self, at: *const u8, salt: usize) -> Slot<'_> {
        let mixed = ((at.addr() ^ salt.rotate_left(24)) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mixed = (mixed ^ mixed >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93);
        Slot {
            held: &self.0[at.addr() >> 7 & (N - 1)],
            tag: ((mixed >> 32) as u32 | 1 << 31) & !0xff,
            seed: (mixed >> 24) as u8,
        }
    }
}

struct Turn {
    now: u8,
    camera: *const u8,
    beyond: [f32; 2],
    periods: [u8; 2],
}

impl Turn {
    unsafe fn begin(title: &Title) -> Option<Self> {
        unsafe {
            let step = ((title.base + 0xa94_3774) as *const f32).read();
            let view = title.view();
            if !(0.002..=0.1).contains(&step) || !(1.0..179.0).contains(&view) {
                return None;
            }
            Some(Self {
                now: ((title.base + TURN) as *const u32).read_volatile() as u8,
                camera: title.camera(),
                beyond: [AWAY, FAR_AWAY].map(|apart| apart * zoom(view)),
                periods: HERTZ
                    .map(|hertz| (1.0 / (hertz * step)).round().clamp(1.0, LONGEST) as u8),
            })
        }
    }

    unsafe fn apart(&self, entity: *const u8) -> f32 {
        unsafe { distance_squared(entity, self.camera) }.sqrt()
    }

    fn period(&self, apart: f32) -> u8 {
        if apart > self.beyond[1] {
            self.periods[1]
        } else if apart > self.beyond[0] {
            self.periods[0]
        } else {
            1
        }
    }

    fn waits(&self, slot: &Slot<'_>, apart: f32) -> bool {
        let period = self.period(apart);
        period > 1
            && slot
                .turn()
                .is_some_and(|turn| self.now.wrapping_sub(turn) < period)
    }

    fn ran(&self, slot: &Slot<'_>, listed: f32, apart: f32) {
        let [longest, period] = [listed, apart].map(|apart| self.period(apart));
        if longest == 1 {
            return;
        }
        if period == 1 {
            if slot.turn().is_some() {
                slot.held.store(0, Ordering::Relaxed);
            }
            return;
        }
        let known = slot
            .turn()
            .is_some_and(|turn| self.now.wrapping_sub(turn) < 2 * longest);
        let early = longest.saturating_sub(period) + if known { 0 } else { slot.seed % period };
        let turn = u32::from(self.now.wrapping_sub(early));
        slot.held.store(slot.tag | turn, Ordering::Relaxed);
    }
}

unsafe extern "win64" fn pose(part: *mut u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        let entity = (read::<usize>(part, 8) & !15) as *const u8;
        if !entity.is_null()
            && let Some(turn) = Turn::begin(title)
        {
            let slot = VEHICLES.slot(part, read(entity, 0x28));
            let apart = turn.apart(entity);
            if turn.waits(&slot, apart) {
                return;
            }
            turn.ran(&slot, apart, apart);
        }
        (CALLS.get().unwrap().pose)(part);
    }
}

unsafe fn update(turn: &Turn, seen: &[Seen], views: u64) {
    let calls = CALLS.get().unwrap();
    let mut due = [(ptr::null::<u8>(), 0.0f32, false); 64];
    let mut count = 0;
    for seen in seen.iter().filter(|seen| seen.shown(views)) {
        let Some(entity) = seen.entity() else {
            continue;
        };
        let asked = seen.asked();
        if turn.waits(&MODELS.slot(entity, usize::from(asked)), seen.distance) {
            continue;
        }
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(entity.cast());
            _mm_prefetch::<_MM_HINT_T0>(entity.wrapping_add(0x40).cast());
        }
        due[count] = (entity, seen.distance, asked);
        count += 1;
    }
    let mut models = [(ptr::null::<u8>(), ptr::null::<u8>()); 64];
    let mut left = 0;
    unsafe {
        for &(entity, listed, asked) in &due[..count] {
            let slot = MODELS.slot(entity, usize::from(asked));
            let model: *const u8 = read(entity, 0x28);
            if model.is_null() || !asked && read::<u8>(entity, 0x33) & 1 == 0 {
                turn.ran(&slot, listed, listed);
                continue;
            }
            turn.ran(&slot, listed, turn.apart(entity));
            models[left] = (model.add(0x18), entity);
            left += 1;
        }
        let entities = std::array::from_fn::<_, 64, _>(|i| models[i].1.addr() | 1);
        body::materials_ahead(&entities[..left]);
        for &(model, entity) in &models[..left] {
            (calls.material)(model, entity);
        }
    }
}

unsafe extern "win64" fn materials(span: *const Span) {
    let title = TITLE.get().unwrap();
    unsafe {
        let (first, count) = (*span).entities();
        let Some(turn) = Turn::begin(title).filter(|_| count != 0) else {
            return (CALLS.get().unwrap().materials)(span);
        };
        let views = VIEWS.iter().fold(0, |views, at| {
            views | ((title.base + at) as *const u64).read()
        });
        for seen in std::slice::from_raw_parts(first.cast::<Seen>(), count as usize).chunks(64) {
            update(&turn, seen, views);
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    const POSE: usize = 0x4ec_8c90;
    const MATERIALS: usize = 0x4e6_6d30;
    const MATERIAL: usize = 0x4e6_6e10;
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let poses = same(
        0x4ec_8bd0,
        0x4ec_8c35,
        "751b1726fe9d4a527a44c98a33255a21e217c51c00d36bd5f5acd27a2ae426cf",
    ) && same(
        POSE,
        0x4ec_8f30,
        "1c0e9ccdb477ad4e066d36b10b97b1b522f242aa1d540d9d4dd94eb892c6e6a1",
    );
    let models = same(
        MATERIALS,
        MATERIAL,
        "d10333e755f7481f3fc1099619024450273d06be67031e595871ba72de2f087c",
    ) && same(
        MATERIAL,
        0x4e6_6e8e,
        "04b6e59982e9ad2bf81bff494524717cfb14987a8b0683d98e60065c21bf68df",
    );
    let calls = unsafe {
        Calls {
            pose: std::mem::transmute::<usize, Pose>(base + POSE),
            materials: body::materials()
                .unwrap_or_else(|| std::mem::transmute::<usize, Materials>(base + MATERIALS)),
            material: std::mem::transmute::<usize, Material>(base + MATERIAL),
        }
    };
    if CALLS.set(calls).is_err() {
        return Ok(());
    }
    if poses {
        let with = pose as *const () as usize;
        place(
            "distant vehicles",
            &[call(base, "distant_vehicles", 0x4ec_8c0c, POSE, with)],
        )?;
    } else {
        tracing::warn!("distant vehicles: keeping the title's own");
    }
    if models {
        let with = materials as *const () as usize;
        place(
            "distant materials",
            &[call(base, "distant_materials", 0x3d7_7295, MATERIALS, with)],
        )?;
    } else {
        tracing::warn!("distant materials: keeping the title's own");
    }
    Ok(())
}

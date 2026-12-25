use super::distant::FAR_AWAY;
use super::{
    TITLE, Title, distance_squared, periods, pool, rate_of, read, same, scaled, step, viewed, zoom,
};
use pengvin_loader::replace::{Call, ReplaceError, replace_all};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const SMALL: f32 = 0.05;
const NEAR_OBJECT: f32 = 20.0;
const NEAR_VEHICLE: f32 = 25.0;
const DEGREES: f32 = 57.295_78;
const FAR_HERTZ: f32 = 20.0;
const FARTHER_HERTZ: f32 = 8.0;
const FAINT_HERTZ: f32 = 15.0;
const FAINT_SIZE: f32 = 0.02;
const FAINT_RADIUS: f32 = 10.0;
const CAMERAS: u32 = 0b1001;
const VEHICLES: usize = 0x99a_ad80;
const OBJECTS: usize = 0x99a_af30;

type Pass = unsafe extern "win64" fn();
type Radius = unsafe extern "win64" fn(*const u8, *mut Centre) -> f32;
type Lookup = unsafe extern "win64" fn(u32) -> *const u8;

#[repr(C, align(16))]
struct Centre([f32; 4]);

struct Calls {
    vehicles: Pass,
    objects: Pass,
    pinned: Lookup,
}

struct Look {
    camera: *const u8,
    zoom: f32,
    view: f32,
    step: f32,
    every: u32,
    far: f32,
    farther: f32,
    faint: f32,
}

static CALLS: OnceLock<Calls> = OnceLock::new();
static FRAMES: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

unsafe fn look(title: &Title) -> Option<Look> {
    unsafe {
        let step = step();
        let view = title.view();
        if step <= 0.0 || !(1.0..179.0).contains(&view) {
            return None;
        }
        let game = scaled(title, step);
        Some(Look {
            camera: title.camera(),
            zoom: zoom(view),
            view,
            step: game,
            every: u32::from(periods(step)[0]),
            far: (1.0 / (step * FAR_HERTZ)).round() * game,
            farther: (1.0 / (step * FARTHER_HERTZ)).round() * game,
            faint: (1.0 / (step * FAINT_HERTZ)).round() * game,
        })
    }
}

fn waits(look: &Look, turn: u32, waited: f32) -> bool {
    !turn.is_multiple_of(look.every) && waited < (look.every as f32 + 1.25) * look.step
}

unsafe fn radius(entity: *const u8) -> f32 {
    unsafe {
        let radius: Radius = read(read(entity, 0), 0x218);
        radius(entity, &mut Centre([0.0; 4])).max(0.0)
    }
}

fn height(look: &Look, radius: f32, apart: f32) -> f32 {
    2.0 * radius / apart * DEGREES / look.view
}

unsafe fn small(look: &Look, entity: *const u8) -> bool {
    unsafe {
        let apart = distance_squared(entity, look.camera).sqrt();
        apart > NEAR_OBJECT * look.zoom && height(look, radius(entity), apart) < SMALL
    }
}

unsafe fn faint(title: &Title, look: &Look, entity: *const u8) -> bool {
    unsafe {
        let apart = distance_squared(entity, look.camera).sqrt();
        apart > NEAR_OBJECT * look.zoom && {
            let radius = radius(entity);
            radius < FAINT_RADIUS
                && (height(look, radius, apart) < FAINT_SIZE || !viewed(title, entity, CAMERAS))
        }
    }
}

unsafe extern "win64" fn vehicles() {
    let title = TITLE.get().unwrap();
    let calls = CALLS.get().unwrap();
    let frame = FRAMES[0].fetch_add(1, Ordering::Relaxed);
    unsafe {
        (calls.vehicles)();
        let Some(look) = look(title) else { return };
        pool::each(title.base + VEHICLES, |slot, vehicle| {
            let entity = (read::<usize>(vehicle, 8) & !15) as *const u8;
            let director: *const u8 = read(vehicle, 0x30);
            if entity.is_null() || director.is_null() {
                return;
            }
            let rate = rate_of(title, director);
            if rate.is_null() {
                return;
            }
            let forced = read::<u8>(rate, 0x119) & 0x18 != 0;
            if forced || read::<u8>(rate, 0x116) != 0 || read::<u8>(rate, 0x11a) & 8 == 0 {
                return;
            }
            let waited = read::<f32>(rate, 0x10c);
            let near = NEAR_VEHICLE * look.zoom;
            let wait = if read::<u8>(rate, 0x114) > 1 {
                let farther = FAR_AWAY * look.zoom;
                waited < look.far - look.step * 0.5
                    || waited < look.farther - look.step * 0.5
                        && distance_squared(entity, look.camera) > farther * farther
            } else {
                waits(&look, frame.wrapping_add(slot), waited)
                    && distance_squared(entity, look.camera) > near * near
            };
            if !wait {
                return;
            }
            let pinned = (calls.pinned)(read(entity, 0x9c));
            if !pinned.is_null() && read::<u32>(pinned, 0x24) != 0 {
                return;
            }
            rate.add(0x116).write(1);
        });
    }
}

unsafe extern "win64" fn objects() {
    let title = TITLE.get().unwrap();
    let calls = CALLS.get().unwrap();
    let frame = FRAMES[1].fetch_add(1, Ordering::Relaxed);
    unsafe {
        (calls.objects)();
        let Some(look) = look(title) else { return };
        pool::each(title.base + OBJECTS, |slot, object| {
            let entity = (read::<usize>(object, 8) & !15) as *const u8;
            if entity.is_null() || read::<*const u8>(object, 0x30).is_null() {
                return;
            }
            let flags = read::<u8>(object, 0x1da);
            if flags & 1 != 0 || flags & 2 == 0 || read::<u8>(object, 0x1d9) != 0 {
                return;
            }
            let waited = read::<f32>(object, 0x1d4);
            let wait = if read::<u8>(object, 0x1d8) > 1 {
                waited < look.far - look.step * 0.5
            } else {
                waits(&look, frame.wrapping_add(slot), waited) && small(&look, entity)
            };
            let wait = wait || waited < look.faint - look.step * 0.5 && faint(title, &look, entity);
            if !wait {
                return;
            }
            object.add(0x1d9).write(1);
        });
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        0x10a_c500,
        0x10a_c9e7,
        "d230a080de39253e63de6532bab9b8ebf8b68d735335a03c63f1f10b1bdb6c76",
    ) && same(
        0x111_3390,
        0x111_3931,
        "d7985feb4b042b90a9262d723f6d70906abe84a2d5bdcae0c8e8cca96cfc9391",
    ) && same(
        0x3d1_5bc0,
        0x3d1_5ea4,
        "701edd2bf93b21ca820d28ce28a9eaf58e1b0534ced78fcbd39efdd25067097d",
    ) && same(
        0x3ae_2100,
        0x3ae_21be,
        "3a782dea38146bdcc716947db29d5d64259335bc5b79d882cfbfeef911b4ce90",
    ) && same(
        0x4f2_b0e0,
        0x4f2_b108,
        "0931422d6b9f09d049373fe8e4e6cfa1a709e1ee2ec6af0dd9a76892c15c9ca0",
    ) && same(
        0x53d_3cd0,
        0x53d_3cd9,
        "5a3c06e3b463f7655f7562e2fdf18c37ab396c467e94b7c45ebd6fd80ffc6ec6",
    ) && same(
        0x4ed_a390,
        0x4ed_a3f5,
        "f8a4238d592edcc798a054f67caaf713cafbe3e866defca44b9e58bd58219e6a",
    );
    if !known {
        tracing::warn!("entity parts: keeping the title's own");
        return Ok(());
    }
    let calls = unsafe {
        Calls {
            vehicles: std::mem::transmute::<usize, Pass>(base + 0x3a_d8b0),
            objects: std::mem::transmute::<usize, Pass>(base + 0x3a_d9b0),
            pinned: std::mem::transmute::<usize, Lookup>(base + 0x4ed_a390),
        }
    };
    if CALLS.set(calls).is_err() {
        return Ok(());
    }
    let call = |name, at, with| Call {
        name,
        at: base + at,
        expected: [0xe8, 0x07, 0x00, 0x00, 0x00],
        with,
    };
    let calls = [
        call(
            "entity_parts_vehicles",
            0x3a_d8a4,
            vehicles as *const () as usize,
        ),
        call(
            "entity_parts_objects",
            0x3a_d9a4,
            objects as *const () as usize,
        ),
    ];
    match unsafe { replace_all(&[], &calls) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "entity parts: keeping the title's own");
            Ok(())
        }
    }
}

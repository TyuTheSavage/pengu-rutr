use super::{CAMERA, TITLE, TURN, call, place, read, same, viewed};
use pengvin_loader::replace::ReplaceError;
use std::sync::OnceLock;

const TURNS: u32 = 4;

type Update = unsafe extern "win64" fn(*const u8);

static UPDATE: OnceLock<Update> = OnceLock::new();

unsafe extern "win64" fn update(effects: *const u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        let turn = ((title.base + TURN) as *const u32).read_volatile();
        let entity = (read::<usize>(effects, 8) & !15) as *const u8;
        let waits = !entity.is_null()
            && !turn.wrapping_add(read(entity, 0xf8)).is_multiple_of(TURNS)
            && !viewed(title, entity, CAMERA);
        if !waits {
            UPDATE.get().unwrap()(effects);
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    const TARGET: usize = 0x4ec_11e0;
    let known = unsafe {
        same(
            base,
            0x4ec_12d0,
            0x4ec_12fd,
            "da348628d61b4c6abcaa610928acaf4cbb2b429ff5996d3fe8a06710d11afaf0",
        )
    };
    if !known {
        tracing::warn!("vehicle effects: keeping the title's own");
        return Ok(());
    }
    if UPDATE
        .set(unsafe { std::mem::transmute::<usize, Update>(base + TARGET) })
        .is_err()
    {
        return Ok(());
    }
    let with = update as *const () as usize;
    let calls = [
        0x3d9_0aa8, 0x3d9_0af9, 0x3d9_0c81, 0x3d9_0ccb, 0x3d9_0e2a, 0x3d9_0e7a,
    ]
    .map(|at| call(base, "vehicle_effects", at, TARGET, with));
    place("vehicle effects", &calls).map(drop)
}

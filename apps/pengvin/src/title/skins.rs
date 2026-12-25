use pengvin_gpu::um::arena;
use pengvin_loader::replace::{Call, ReplaceError, replace_all};
use std::sync::atomic::{AtomicUsize, Ordering};

type Handle = [usize; 2];
type Skin = unsafe extern "win64" fn(*mut Handle, usize, usize, u32, u8);
type Bones = unsafe extern "win64" fn(usize, usize, u32, usize);

const SKIN: usize = 0x534_d620;
const BONES: usize = 0x534_dba0;
const SKIN_CALLS: [usize; 5] = [0x3b_1a18, 0x3b_1d47, 0x133_a798, 0x39e_31e8, 0x39e_3254];
const BONES_CALLS: [usize; 2] = [0x44_6f31, 0x338_19ef];
const ROW: usize = 48;

static BASE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn skin(out: *mut Handle, pose: usize, map: usize, count: u32, inverse: u8) {
    unsafe {
        let title = std::mem::transmute::<usize, Skin>(BASE.load(Ordering::Relaxed) + SKIN);
        title(out, pose, map, count, inverse);
        arena::skin_streamed((*out)[0], count as usize * ROW);
    }
}

unsafe extern "win64" fn bones(pose: usize, rows: usize, count: u32, map: usize) {
    unsafe {
        let title = std::mem::transmute::<usize, Bones>(BASE.load(Ordering::Relaxed) + BONES);
        title(pose, rows, count, map);
    }
    arena::skin_streamed(rows, count as usize * ROW);
}

fn call(base: usize, at: usize, target: usize, with: usize) -> Call<'static> {
    let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
    Call { name: "skin", at: base + at, expected: [0xe8, a, b, c, d], with }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    BASE.store(base, Ordering::Release);
    let calls: Vec<_> = SKIN_CALLS
        .map(|at| call(base, at, SKIN, skin as *const () as usize))
        .into_iter()
        .chain(BONES_CALLS.map(|at| call(base, at, BONES, bones as *const () as usize)))
        .collect();
    match unsafe { replace_all(&[], &calls) } {
        Ok(_) => arena::skins_told(),
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => tracing::warn!(%error, "skins: the title's own calls stay, the card reads them from RAM"),
    }
    Ok(())
}

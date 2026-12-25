use std::sync::atomic::{AtomicU32, Ordering};

use super::{At, at, get, put};
use crate::hooks::{Function, Mips};

const QUALITIES: u32 = 4;

static QUALITY: AtomicU32 = AtomicU32::new(QUALITIES);

pub(super) extern "win64" fn set_quality(quality: u32) {
    if quality >= QUALITIES {
        return;
    }
    let t = at();
    let g = &t.m.globals;
    let row = 4 * quality as usize;
    unsafe { put(t.addr(g.imposter_unseen_offset), get::<f32>(t.addr(g.imposter_unseen_offsets) + row)) };
    QUALITY.store(quality, Ordering::Relaxed);
    apply(t);
}

pub(super) fn apply(t: &At) {
    let quality = QUALITY.load(Ordering::Relaxed);
    if quality >= QUALITIES {
        return;
    }
    let g = &t.m.globals;
    let at = t.addr(g.imposter_level_offset);
    unsafe {
        let offset = get::<f32>(t.addr(g.imposter_level_offsets) + 4 * quality as usize) + (t.world_mip_bias)().min(0.0);
        if get::<f32>(at) != offset {
            put(at, offset);
        }
    }
}

pub(super) fn replaced(m: &Mips) -> [(&'static str, &Function, usize); 1] {
    [("mips.imposter_quality", &m.imposter_quality, set_quality as *const () as usize)]
}

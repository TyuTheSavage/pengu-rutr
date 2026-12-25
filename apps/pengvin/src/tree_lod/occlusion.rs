//! The primary view's secondary bounds test can discard an entire mesh
//! group without discarding its independently culled packed imposters.
//! Keep eligible trees in the selector so it can publish the per-root fade.
//! The primary rejection mask, GPU instance culling and other views stand.

use super::{
    DEFAULT, FADE_WIDTH, GROUP_VTABLE, MAX_DISTANCE, TYPES, children, current_multiplier,
    tree_model,
};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) static VIEW: AtomicUsize = AtomicUsize::new(0);
type Filter = extern "win64" fn(usize, usize, usize, i32, usize, u32);

pub(super) extern "win64" fn filter(
    ctx: usize,
    scratch: usize,
    out: usize,
    count: i32,
    view: usize,
    flags: u32,
) {
    // SAFETY: checked call at 4F2C80B. The job owns the compacted columns
    // through the subsequent submission at 4F2C86B or 4F2C8AD.
    let original = unsafe { std::mem::transmute::<usize, Filter>(VIEW.load(Ordering::Acquire)) };
    original(ctx, scratch, out, count, view, flags);
    let scale = current_multiplier();
    if count > 0 && scale > DEFAULT {
        unsafe {
            let types = (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned();
            retain(
                ctx,
                out,
                count as usize,
                view,
                GROUP_VTABLE.load(Ordering::Relaxed),
                types,
                scale,
            );
        }
    }
}

fn in_range(eye: [f32; 3], lo: [f32; 3], hi: [f32; 3], end: f32) -> bool {
    let mut squared = 0.;
    for i in 0..3 {
        if !eye[i].is_finite() || !lo[i].is_finite() || !hi[i].is_finite() || lo[i] > hi[i] {
            return false;
        }
        squared += (eye[i] - eye[i].clamp(lo[i], hi[i])).powi(2);
    }
    squared < end.min(f32::from(MAX_DISTANCE)).powi(2)
}

// SAFETY: same live group and row layout as adjusted_group. The title
// compacts local indices into +B8. Only access the original row after
// checking it against the pre-compaction count at 4F2B9BE.
unsafe fn retain(
    ctx: usize,
    out: usize,
    count: usize,
    view: usize,
    class: usize,
    types: usize,
    scale: f32,
) {
    unsafe {
        let ptr = |at: usize| (at as *const usize).read_unaligned();
        let word = |at: usize| (at as *const u32).read_unaligned() as usize;
        if view == 0
            || ptr(ctx + 0x1d8) != view
            || *((ctx + 0x230) as *const u8) != 1
            || types == 0
            || class == 0
        {
            return;
        }
        let Some(bit) = 1u64.checked_shl(u32::from(*((view + 0x718) as *const u8))) else {
            return;
        };
        let group = ptr(ctx + 0x1e0);
        let len = word(ctx + 0x1e8);
        let start = word(ctx + 0x1ec);
        let soft = ptr(out + 0xa8) as *mut u64;
        let hard = ptr(out + 0xb0) as *const u64;
        let index = ptr(out + 0xb8) as *const u32;
        if group == 0 || count > len || soft.is_null() || hard.is_null() || index.is_null() {
            return;
        }
        let compact = *((group + 0x28) as *const u8) & 1 != 0;
        let (actors, rows, stride, field) = if compact {
            (ptr(group + 0x50), ptr(group + 0x70), 4, 0)
        } else {
            (ptr(group + 8), ptr(group + 8), 80, 24)
        };
        if actors == 0 || rows == 0 {
            return;
        }
        let eye = ((view + 0x610) as *const [f32; 3]).read_unaligned();
        for j in 0..count {
            // 4F2DB91 rejects +B0 independently. Never revive that lane.
            if hard.add(j).read_unaligned() & bit != 0 {
                continue;
            }
            let mask = soft.add(j).read_unaligned();
            if mask & bit == 0 {
                continue;
            }
            let i = index.add(j).read_unaligned() as usize;
            if i >= len {
                continue;
            }
            let row = start + i;
            let info = word(rows + row * stride + field);
            let stock = info as u16;
            if matches!(stock, 0 | u16::MAX) {
                continue;
            }
            if !matches!((info >> 16) & 15, 4 | 12) {
                continue;
            }
            let actor = ptr(actors + row * if compact { 8 } else { stride });
            let (lo, hi, model) = match (info >> 16) & 15 {
                12 => {
                    let Some(model) = tree_model(actor, class, types) else {
                        continue;
                    };
                    if model == 0 {
                        continue;
                    }
                    let bounds = |off: usize| ((actor + off) as *const [f32; 3]).read_unaligned();
                    (bounds(0xf0), bounds(0x100), model as f32)
                }
                4 => {
                    let Some((instance, _)) = children::linked(actor, class, types) else {
                        continue;
                    };
                    let root =
                        [12, 28, 44].map(|off| ((instance + off) as *const f32).read_unaligned());
                    (root, root, f32::from(stock))
                }
                _ => continue,
            };
            if in_range(eye, lo, hi, model * scale + f32::from(FADE_WIDTH)) {
                soft.add(j).write_unaligned(mask & !bit);
            }
        }
    }
}

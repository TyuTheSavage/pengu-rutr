//! Texture feedback is shared by all instances of a type. Only strengthen
//! an existing request when a selected tree of that type is within range.
use super::{DEFAULT, FADE_WIDTH, MAX_DISTANCE, TYPES, current_multiplier};
use pengvin_gpu::d3d12x::tree_view_frame;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub(super) static BASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static RESET: AtomicUsize = AtomicUsize::new(0);

const TYPE_STRIDE: usize = 0xe0;
// The type's feedback index is a u16. Use the type table index rather
// than that transient feedback index so reassignment cannot transfer votes.
static NEAREST: [AtomicU64; 65536] = [const { AtomicU64::new(0) }; 65536];

fn entry(table: usize, object: usize) -> Option<&'static AtomicU64> {
    let offset = object.checked_sub(table)?;
    if table == 0 || !offset.is_multiple_of(TYPE_STRIDE) {
        return None;
    }
    NEAREST.get(offset / TYPE_STRIDE)
}

// Publish a single minimum per group, without retaining guest pointers.
// Upper half is the presentation number. Zero distance bits are encoded
// as all ones so a freshly zeroed cell is always empty.
fn record(cell: &AtomicU64, frame: u32, squared: f32) {
    if !(0.0..f32::from(MAX_DISTANCE).powi(2)).contains(&squared) {
        return;
    }
    let next = (u64::from(frame) << 32) | u64::from(!squared.to_bits());
    let _ = cell.try_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
        let age = frame.wrapping_sub((old >> 32) as u32);
        (old == 0 || (age == 0 && next > old) || (age > 0 && age < 1 << 31)).then_some(next)
    });
}

fn recent(cell: &AtomicU64, frame: u32) -> Option<f32> {
    let value = cell.load(Ordering::Relaxed);
    // The request job may precede selection for the current view.
    (value != 0 && frame.wrapping_sub((value >> 32) as u32) <= 1)
        .then(|| f32::from_bits(!(value as u32)))
}

// SAFETY: the main-view selector supplies the live type and its validated
// class-12 transforms. Read the same streaming eye used by the title.
pub(super) unsafe fn selected(
    object: usize,
    billboard_flags: u8,
    roots: impl Iterator<Item = (f32, f32, f32, f32)>,
) {
    let base = BASE.load(Ordering::Acquire);
    let table = unsafe { (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned() };
    let cell = entry(table, object);
    let frame = tree_view_frame();
    let eye = unsafe { ((base + 0x8D7_A9E0) as *const [f32; 3]).read_unaligned() };
    let nearest = measure_group(eye, billboard_flags, roots);
    if let Some(cell) = cell {
        record(cell, frame, nearest);
    }
}

fn measure_group(
    [x, y, z]: [f32; 3],
    billboard_flags: u8,
    roots: impl Iterator<Item = (f32, f32, f32, f32)>,
) -> f32 {
    let mut nearest = f32::INFINITY;
    let measured = roots.inspect(|&(a, b, c, _)| {
        nearest = nearest.min((a - x).powi(2) + (b - y).powi(2) + (c - z).powi(2));
    });
    // CS613 can switch even when this type has no packed CS625 flags.
    pengvin_gpu::d3d12x::selected_tree_roots(billboard_flags & 3 != 0, measured);
    nearest
}

fn request(
    stock: u8,
    multiplier: f32,
    squared: f32,
    metric: f32,
    bias: f32,
    thresholds: [f32; 3],
) -> u8 {
    if stock >= 3
        || multiplier <= DEFAULT
        || !multiplier.is_finite()
        || !metric.is_finite()
        || !bias.is_finite()
        || !(0.0..f32::from(MAX_DISTANCE).powi(2)).contains(&squared)
        || !thresholds.iter().all(|t| t.is_finite())
        || thresholds[0] > thresholds[1]
        || thresholds[1] > thresholds[2]
    {
        return stock;
    }
    // The title quantizes log2(distance / reference) to 8 fractional
    // bits. Dividing distance by the slider subtracts log2(multiplier).
    // Stagger the extra levels to avoid a triple downgrade at 500 m.
    let adjusted = (metric - multiplier.log2()).max(0.0) + bias;
    for (i, t) in thresholds.into_iter().enumerate() {
        let limit = f32::from(MAX_DISTANCE - (2 - i as u16) * FADE_WIDTH);
        if squared < limit * limit && adjusted < t {
            return stock.max(3 - i as u8);
        }
    }
    stock
}

// SAFETY: 0xC70397 is immediately after the title wrote the stronger of
// the feedback and auxiliary requests. The same live type, texture slot,
// and feedback entry are used above it in 0xC70280. The caller excludes
// absent slots. The original clears the auxiliary input for the next job.
unsafe fn strengthen(object: usize, multiplier: f32) {
    unsafe {
        let base = BASE.load(Ordering::Acquire);
        let table = (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned();
        let Some(squared) = entry(table, object).and_then(|cell| recent(cell, tree_view_frame()))
        else {
            return;
        };
        let index = ((object + 0x8c) as *const u32).read_unaligned();
        if index == u32::MAX || ((object + 0x24) as *const u8).read() == 0 {
            return;
        }
        let slots = ((base + 0x767_65E8) as *const usize).read_unaligned();
        let data = ((base + 0x767_6598) as *const usize).read_unaligned();
        if slots == 0 || data == 0 {
            return;
        }
        let out = (slots + 0x38 * index as usize + 0x28) as *mut u8;
        let stock = out.read();
        if stock >= 3 {
            return;
        }
        let i = ((object + 0x28) as *const u16).read_unaligned() as usize;
        let [flags, raw] = ((data + 8 * i) as *const [u32; 2]).read_unaligned();
        if flags & 0x10 == 0 {
            return;
        }
        let bias = ((base + 0x767_6648) as *const f32).read_unaligned();
        let thresholds = ((base + 0x68B_D180) as *const [f32; 3]).read_unaligned();
        let level = request(
            stock,
            multiplier,
            squared,
            raw as f32 / 256.,
            bias,
            thresholds,
        );
        if level > stock {
            out.write(level);
        }
    }
}

pub(super) extern "win64" fn reset(object: usize) {
    // SAFETY: verified unary type callback. Keep the original reset even
    // if streaming skipped this type or the live setting returned to 1x.
    unsafe {
        let original =
            std::mem::transmute::<usize, extern "win64" fn(usize)>(RESET.load(Ordering::Acquire));
        let multiplier = current_multiplier();
        if multiplier > DEFAULT && object != 0 {
            strengthen(object, multiplier);
        }
        original(object);
    }
}

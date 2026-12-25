//! Mesh-to-mesh transitions. The title fades over [end - width, end].
//! CPU visibility and GPU batch construction both use the same +0x188
//! method, while the per-view selector reads the original model directly.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Band, DEFAULT, MAX_DISTANCE, current_multiplier, is_tree};

const MAX_WIDTH: f32 = 80.0;
const HALF: f32 = MAX_WIDTH / 2.0;

pub(super) static BANDS: AtomicUsize = AtomicUsize::new(0);
pub(super) static LEVEL: AtomicUsize = AtomicUsize::new(0);

// CS613 fades the coarse mesh in over the first half, then fades the
// fine mesh out over the second. Zero means leave the native band alone.
fn target_width(multiplier: f32) -> f32 {
    if multiplier <= DEFAULT {
        0.
    } else if multiplier <= 2. {
        24. * (multiplier - DEFAULT)
    } else if multiplier <= 5. {
        24. + 12. * (multiplier - 2.)
    } else if multiplier <= 7. {
        60. + 5. * (multiplier - 5.)
    } else {
        (70. + (multiplier - 7.) * (10. / 3.)).min(MAX_WIDTH)
    }
}

// Widen around the original midpoint. The skipped meshes have no interval
// to reserve. Leave at least half the remaining distance to the last cutoff
// for the coarse mesh, without moving that cutoff or the billboard ramp.
fn widen(ends: &mut Band, widths: &mut Band, last: usize, target: f32) {
    if !(1..=3).contains(&last) {
        return;
    }
    let end = ends.0[0];
    let width = widths.0[0];
    let terminal = ends.0[last];
    let cap = f32::from(MAX_DISTANCE);
    if !(width > 0.
        && width < target
        && width <= end
        && end <= cap
        && terminal.is_finite()
        && terminal > end)
    {
        return;
    }
    let extra = (target - width) * 0.5;
    let before = extra.min(end - width);
    let after = extra.min((terminal - end) * 0.5).min(cap - end);
    ends.0[0] = end + after;
    widths.0[0] = width + before + after;
}

// Keep the native batch slots contiguous. CS613 walks the ends in
// order, so the intermediate meshes have no distance interval. Negative
// zero tags the otherwise unused width for the second fade export.
fn endpoints(ends: &mut Band, widths: &mut Band, last: usize) {
    for i in 1..last {
        ends.0[i] = ends.0[0];
        widths.0[i] = -0.0;
    }
}

type Bands = extern "win64" fn(usize, *mut Band, *mut Band) -> u32;

pub(super) extern "win64" fn bands(this: usize, ends: *mut Band, widths: *mut Band) -> u32 {
    // SAFETY: the checked prologue belongs to the original +0x188 method.
    let original = unsafe { std::mem::transmute::<usize, Bands>(BANDS.load(Ordering::Acquire)) };
    let last = original(this, ends, widths);
    let multiplier = current_multiplier();
    if multiplier > DEFAULT && (1..=3).contains(&last) && unsafe { is_tree(this) } {
        // SAFETY: the original initialized both distinct aligned output vectors
        // in the caller's scratch space. Neither is shared model storage.
        let (ends, widths) = unsafe { (&mut *ends, &mut *widths) };
        widen(ends, widths, last as usize, target_width(multiplier));
        if last >= 2 {
            endpoints(ends, widths, last as usize);
        }
    }
    last
}

// Bound the view query only while selecting this tree model. Keep the
// original view restrictions and eligibility masks, including missing LODs.
#[derive(Clone, Copy, Default)]
struct Query {
    view: usize,
    model: usize,
    pad: f32,
    ratio: f32,
}

thread_local! {
    static QUERY: Cell<Query> = const { Cell::new(Query { view: 0, model: 0, pad: 0.0, ratio: 1.0 }) };
}

pub(super) fn select(
    model: usize,
    view: usize,
    multiplier: f32,
    live: f32,
    run: impl FnOnce() -> usize,
) -> usize {
    let ratio = if multiplier > DEFAULT && model != 0 && live.is_finite() && live > 0. {
        live.recip()
    } else {
        1.0
    };
    let query = Query {
        view,
        model,
        pad: if model != 0 {
            0.5 * target_width(multiplier)
        } else {
            0.
        },
        ratio,
    };
    let saved = QUERY.replace(query);
    let result = run();
    QUERY.set(saved);
    result
}

fn distance(view: usize, model: usize, d: f32, far: bool) -> f32 {
    let q = QUERY.get();
    if (q.pad > 0.0 || q.ratio != 1.0)
        && model != 0
        && view != 0
        && q.model == model
        && q.view == view
        && (0.0..=f32::from(MAX_DISTANCE) + HALF).contains(&d)
    {
        // The level getter uses the live scale. Include the union of
        // live and corrected bands even when a threshold hits the cap.
        if far {
            (d + q.pad) / q.ratio.min(1.0)
        } else {
            (d - q.pad).max(0.0) / q.ratio.max(1.0)
        }
    } else {
        d
    }
}

type Level = extern "win64" fn(usize, f32, usize, u32, u32, f32) -> u32;

fn level() -> Level {
    // SAFETY: both verified calls have the same target and argument layout.
    unsafe { std::mem::transmute::<usize, Level>(LEVEL.load(Ordering::Acquire)) }
}

// The view getter reads the authored model, independently of bands().
// Match the contiguous mesh lists used by the title at 0x5579cf7.
// Keep level zero and non-mesh results (including cull) intact.
fn endpoint(view: usize, model: usize, level: u32) -> u32 {
    let q = QUERY.get();
    if q.pad <= 0. || model == 0 || q.model != model || q.view != view || !(1..=2).contains(&level)
    {
        return level;
    }
    // SAFETY: select scoped this exact model to the live tree getter.
    let present =
        |i: u32| unsafe { ((model + 0x50 + 8 * i as usize) as *const usize).read_unaligned() != 0 };
    if !(0..=level).all(present) {
        return level;
    }
    (level + 1..=3)
        .take_while(|&i| present(i))
        .last()
        .unwrap_or(level)
}

pub(super) extern "win64" fn near(
    view: usize,
    d: f32,
    model: usize,
    index: u32,
    flags: u32,
    scale: f32,
) -> u32 {
    let selected = level()(
        view,
        distance(view, model, d, false),
        model,
        index,
        flags,
        scale,
    );
    endpoint(view, model, selected)
}

pub(super) extern "win64" fn far(
    view: usize,
    d: f32,
    model: usize,
    index: u32,
    flags: u32,
    scale: f32,
) -> u32 {
    let selected = level()(
        view,
        distance(view, model, d, true),
        model,
        index,
        flags,
        scale,
    );
    endpoint(view, model, selected)
}

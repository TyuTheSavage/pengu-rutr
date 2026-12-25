//! Scale mesh detail independently of the final 3D cutoff. Keep the
//! billboard request early and apply the same fade band in either direction.

mod children;
mod occlusion;
mod textures;
mod transitions;

use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use pengvin_game::hooks::TreeLod;
use pengvin_loader::detour::{DetourError, call_site, detour};
use pengvin_loader::replace::chain_call;

pub const DEFAULT: f32 = 1.0;
pub const MIN: f32 = DEFAULT;
pub const MAX: f32 = 10.0;
pub const STEP: f32 = 1.0;

static APPROACH: AtomicUsize = AtomicUsize::new(0);
static MAP_STORE: AtomicUsize = AtomicUsize::new(0);
static ACTIVATION: AtomicUsize = AtomicUsize::new(0);
static GROUP_VTABLE: AtomicUsize = AtomicUsize::new(0);
static TYPES: AtomicUsize = AtomicUsize::new(0);
static SELECTION: AtomicUsize = AtomicUsize::new(0);
static COVERAGE: AtomicUsize = AtomicUsize::new(0);
static DRAWABLE: AtomicUsize = AtomicUsize::new(0);
static TREE_VTABLE: AtomicUsize = AtomicUsize::new(0);

static SCALE: AtomicU32 = AtomicU32::new(DEFAULT.to_bits());
static AVAILABLE: AtomicBool = AtomicBool::new(false);
static INSTANCE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

pub fn available() -> bool {
    AVAILABLE.load(Ordering::Acquire)
}

pub fn scale() -> f32 {
    f32::from_bits(SCALE.load(Ordering::Relaxed))
}

pub fn set(value: f32) {
    if value.is_finite() {
        let snapped = (value.clamp(MIN, MAX) / STEP).round() * STEP;
        SCALE.store(snapped.to_bits(), Ordering::Relaxed);
        publish_billboard_fade();
    }
}

type Factor = extern "win64" fn() -> f32;

fn scaled(stock: f32, multiplier: f32) -> f32 {
    if multiplier == DEFAULT || !stock.is_finite() || stock <= 0.0 {
        stock
    } else {
        stock * multiplier
    }
}

fn request_scale(stock: f32, multiplier: f32) -> f32 {
    scaled(stock, multiplier.min(DEFAULT))
}

// The guest adds 20 m to the fade start. Cap only the extension:
// distant billboards can already have a longer range than the mesh.
// Pulling those in when the slider increases leaves holes in coverage.
const MAX_DISTANCE: u16 = 500;
const FADE_WIDTH: u16 = 20;
const FADE_START: u16 = MAX_DISTANCE - FADE_WIDTH;

// Keep a longer authored range for distant groups. Their billboard may
// remain visible after the mesh has finished its handoff.
fn handoff(stock: f32, multiplier: f32) -> f32 {
    scaled(stock, multiplier).min(stock.max(f32::from(FADE_START)))
}

// Type +0x58 is the authored start. The title clamps the per-instance
// size to at least one. Stop at the first of the instance, drawable and
// world bounds. The last twenty metres belong to both representations.
fn mesh_end(base: f32, size: f32, drawable: u32, multiplier: f32) -> f32 {
    if !base.is_finite() || base <= 0. || !size.is_finite() || size <= 0. || drawable == 0 {
        return 0.;
    }
    let instance = base * size.max(1.);
    let start = (instance.min(drawable as f32) * multiplier).min(f32::from(FADE_START));
    start + f32::from(FADE_WIDTH)
}

fn publish_billboard_fade() {
    // The packed billboard ramps up over the last FADE_WIDTH metres.
    pengvin_gpu::d3d12x::set_tree_handoff(current_multiplier(), f32::from(MAX_DISTANCE));
}

fn current_multiplier() -> f32 {
    if available() { scale() } else { DEFAULT }
}

extern "win64" fn instance(index: u32, size: f32) -> f32 {
    // The verified caller at DE1DC4 has already checked this type and
    // its imposter flag. Use the same table as 4EF3620 and bypass the
    // additional view multiply in 5070575. The caller adds the bounds.
    let multiplier = current_multiplier();
    if multiplier > DEFAULT && index != u32::MAX {
        let types = unsafe { (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned() };
        if types != 0 {
            let metadata = types + index as usize * 0xe0;
            let base = unsafe { ((metadata + 0x58) as *const f32).read_unaligned() };
            let end = mesh_end(base, size, u32::MAX, multiplier);
            if end > 0. {
                return end;
            }
        }
    }
    // SAFETY: the imposter branch passes the type in ECX and size in XMM1.
    let original = unsafe {
        std::mem::transmute::<usize, extern "win64" fn(u32, f32) -> f32>(
            INSTANCE.load(Ordering::Acquire),
        )
    };
    original(index, size)
}

extern "win64" fn batches() -> f32 {
    // SAFETY: the verified batch getter takes no arguments and returns a float.
    let original =
        unsafe { std::mem::transmute::<usize, Factor>(ORIGINAL.load(Ordering::Acquire)) };
    request_scale(original(), current_multiplier())
}

// A tree's mesh and billboard can live in separate maps. A cold approach
// first tests the camera against a sphere per map (0x1099F54). Extending
// actor visibility alone only helps while the mesh map is still resident.
//
// For an authored distance d the largest extra reach of the slider is
// max_d(min(d * scale, 500) - d) = 500 - 500 / scale. Preserve the map's
// spatial margin and the title's load lead. Never shrink a stock request.
fn request_radius2(stock: f32, outer: f32) -> f32 {
    if outer <= DEFAULT || stock <= 0.0 || !stock.is_finite() {
        return stock;
    }
    let radius = stock.sqrt();
    let extra = (radius * (outer - DEFAULT)).min(f32::from(MAX_DISTANCE) * (1.0 - outer.recip()));
    (radius + extra).powi(2).max(stock)
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Radii([f32; 8]);

// The packed low flags and payload pointers change with residency, even
// when the request spheres do not. Invalidate all thread-local copies on
// bounds edits (including -1 clears) and on map classification. The latter
// can change the high flag bits without writing a new sphere.
static BOUNDS: AtomicUsize = AtomicUsize::new(0);
static CLASSIFY: AtomicUsize = AtomicUsize::new(0);
static MAP_REVISION: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn bounds_changed(grid: usize, slot: u32, bounds: usize, sphere: usize) {
    type Update = extern "win64" fn(usize, u32, usize, usize);
    // SAFETY: the checked bounds writer accepts a grid, handle and two boxes.
    let original = unsafe { std::mem::transmute::<usize, Update>(BOUNDS.load(Ordering::Acquire)) };
    original(grid, slot, bounds, sphere);
    if grid == MAP_STORE.load(Ordering::Relaxed) + 0xc8 {
        MAP_REVISION.fetch_add(1, Ordering::Release);
    }
}

extern "win64" fn classify(slot: u32, descriptor: usize) {
    type Classify = extern "win64" fn(u32, usize);
    // SAFETY: this call assigns the class of a slot in the map store.
    let original =
        unsafe { std::mem::transmute::<usize, Classify>(CLASSIFY.load(Ordering::Acquire)) };
    original(slot, descriptor);
    MAP_REVISION.fetch_add(1, Ordering::Release);
}

#[derive(PartialEq)]
struct RequestKey {
    revision: usize,
    multiplier: f32,
    count: usize,
    records: usize,
    occupancy: usize,
    flags: usize,
    radii: usize,
}

#[derive(Default)]
struct Requests {
    key: Option<RequestKey>,
    occupied: Vec<u8>,
    expanded: Vec<Radii>,
    changed: bool,
}

thread_local! {
    static REQUESTS: RefCell<Requests> = RefCell::default();
}

type Query = extern "win64" fn(usize, usize, u32, usize, u8);

// The checked point query reads the store, flags, counts and four column
// pointers. Its callback retains the real store and the original output.
#[repr(C, align(16))]
struct Spatial([MaybeUninit<usize>; 34]);

// SAFETY: store owns this live query's indexed map pool. The guest checks
// occupancy at 0x4DA24A0. Only inspect the fixed descriptor fields of a
// populated slot. 0x401 alone also matches unrelated instanced props.
unsafe fn mesh_map(store: usize, i: usize) -> bool {
    unsafe {
        let used = *((store + 0x60) as *const *const u8);
        if *used.add(i / 8) & (1 << (i % 8)) == 0 {
            return false;
        }
        let entry = *((store + 0x38) as *const usize) + i * 0x30;
        *((entry + 0x20) as *const u32) == 0x0208_23ff && *((entry + 0x28) as *const u32) == 0x401
    }
}

// SAFETY: this is the synchronous, radius-only map query. Its four
// SIMD columns have eight-lane padding. Never change shared map data.
unsafe fn approach_input(
    grid: usize,
    store: usize,
    x: f32,
    outer: f32,
    scratch: &mut Requests,
) -> Option<Spatial> {
    unsafe {
        let word = |offset: usize| *((grid + offset) as *const usize);
        let count = *((grid + 0x4c) as *const u32) as usize;
        if outer <= DEFAULT
            || count == 0
            || !x.is_finite()
            || word(8) != store
            || *((grid + 0x24) as *const u8) != 0
            || *((store + 0x40) as *const u32) != 0x30
            || count > *((store + 0x44) as *const u32) as usize
            || count > 0x3f_ffff
            || *((store + 0x38) as *const usize) == 0
            || *((store + 0x60) as *const usize) == 0
            || [0x18, 0x50, 0x60, 0x70, 0x80]
                .iter()
                .any(|&off| word(off) == 0)
        {
            return None;
        }
        let key = RequestKey {
            revision: MAP_REVISION.load(Ordering::Acquire),
            multiplier: outer,
            count,
            records: *((store + 0x38) as *const usize),
            occupancy: *((store + 0x60) as *const usize),
            flags: word(0x18),
            radii: word(0x80),
        };
        // The live store has one occupancy bit per slot. Check the bitmap
        // itself so swaps with no change in population cannot hide reuse.
        let occupied = std::slice::from_raw_parts(key.occupancy as *const u8, count.div_ceil(8));
        if scratch.key.as_ref() != Some(&key) || scratch.occupied != occupied {
            let blocks = count.div_ceil(8);
            scratch.expanded.resize(blocks, Radii([0.; 8]));
            std::ptr::copy_nonoverlapping(
                key.radii as *const Radii,
                scratch.expanded.as_mut_ptr(),
                blocks,
            );
            let flags = key.flags as *const u16;
            let mut changed = false;
            // Expand every eligible row, including those outside the current
            // camera's X range. Later queries reuse this column at other points.
            for i in 0..count {
                if *flags.add(i) >> 9 == 4 && mesh_map(store, i) {
                    let r2 = &mut scratch.expanded[i / 8].0[i % 8];
                    *r2 = request_radius2(*r2, outer);
                    changed = true;
                }
            }
            scratch.occupied.clear();
            scratch.occupied.extend_from_slice(occupied);
            scratch.changed = changed;
            scratch.key = Some(key);
        }
        if !scratch.changed {
            return None;
        }
        let mut copy = Spatial([MaybeUninit::uninit(); 34]);
        for off in [8, 0x18, 0x20, 0x48, 0x50, 0x60, 0x70, 0x108] {
            copy.0[off / 8] = ((grid + off) as *const MaybeUninit<usize>).read();
        }
        copy.0[0x80 / 8].write(scratch.expanded.as_ptr() as usize);
        Some(copy)
    }
}

extern "win64" fn approach(grid: usize, bounds: usize, mask: u32, visit: usize, point: u8) {
    // SAFETY: the checked call passes the spatial index, query, mask,
    // collector and flag directly to the synchronous guest traversal.
    let original = unsafe { std::mem::transmute::<usize, Query>(APPROACH.load(Ordering::Acquire)) };
    let outer = current_multiplier();
    let store = MAP_STORE.load(Ordering::Relaxed);
    if outer <= DEFAULT || point != 1 || mask & 0x10 == 0 || grid != store + 0xc8 {
        return original(grid, bounds, mask, visit, point);
    }
    REQUESTS.with(|storage| {
        let Ok(mut scratch) = storage.try_borrow_mut() else {
            return original(grid, bounds, mask, visit, point);
        };
        // SAFETY: the title uses these same two bounds to form the query center.
        let local = unsafe {
            let x = (*(bounds as *const f32) + *((bounds + 16) as *const f32)) * 0.5;
            approach_input(grid, store, x, outer, &mut scratch)
        };
        let input = local
            .as_ref()
            .map_or(grid, |g| std::ptr::from_ref(g) as usize);
        original(input, bounds, mask, visit, point);
    });
}

// The guest culls groups before selecting the drawable. The packed low
// word is the authored activation range, independent of the mesh scale.
// Keep the original spatial margin for groups with widely spaced instances.
fn activation_range(stock: u16, model: u32, outer: f32) -> u16 {
    if stock == u16::MAX || model == 0 || outer <= DEFAULT {
        return stock;
    }
    // The test is against the group center. Cap the model component
    // before adding the authored margin for trees near the group's edge.
    // A group already beyond the cap retains its entire stock range.
    let base = model.min(u32::from(stock)) as u16;
    let reach = handoff(f32::from(base), outer).ceil() as u16;
    let margin = stock - base;
    margin.saturating_add(reach).min(u16::MAX - 1)
}

type Filter = extern "win64" fn(usize, usize, usize, *mut i32);

thread_local! {
    static ROWS: RefCell<Vec<MaybeUninit<u128>>> = const { RefCell::new(Vec::new()) };
}

// SAFETY: actor belongs to a live, class-12 lane in this job. The actor
// class owns the model distance and the index used by 0x4EF3620. Use the
// same imposter test as 0xDE1DC4 even before the drawable is linked.
unsafe fn tree_model(actor: usize, class: usize, types: usize) -> Option<u32> {
    unsafe {
        if actor == 0 || (actor as *const usize).read_unaligned() != class {
            return None;
        }
        let index = ((actor + 0xec) as *const u32).read_unaligned();
        if index == u32::MAX
            || types == 0
            || ((types + index as usize * 0xe0 + 0x24) as *const u8).read() == 0
        {
            return None;
        }
        Some(((actor + 0xe8) as *const u32).read_unaligned())
    }
}

// The occupied-cell test at 0xA5B43 applies the view scalar *after*
// filtering. Cap only the extension, in world metres, before that multiply.
fn grid_range(stock: f32, outer: f32, view: f32) -> f32 {
    if !view.is_finite()
        || view <= 0.0
        || !stock.is_finite()
        || stock <= 0.0
        || !outer.is_finite()
        || outer <= DEFAULT
    {
        return stock;
    }
    // Cancel the scalar applied by A5B43 on the local tree row alone.
    // A longer far-map radius still has to cover its native billboards.
    let radius = (stock * outer).min(stock.max(f32::from(MAX_DISTANCE))) / view;
    if radius.is_finite() { radius } else { stock }
}

// Only the flags and the input directory are consumed from the group.
// The compact path offsets 18 column pointers at +0x50 (0x4F45F20).
// The other path unpacks 80-byte rows from +8 (0x4F322A0).
#[repr(C, align(16))]
struct Group([MaybeUninit<usize>; 28]);

// SAFETY: start and count describe this synchronous filter's input.
// Scratch storage lives through the original call and is private to this
// invocation. No actor, streaming slot or shared column is modified.
unsafe fn adjusted_group(
    group: usize,
    start: usize,
    count: usize,
    outer: f32,
    view: f32,
    scratch: &mut Vec<MaybeUninit<u128>>,
    class: usize,
    types: usize,
) -> Option<Group> {
    unsafe {
        let flags = ((group + 0x28) as *const u16).read_unaligned();
        let compact = flags & 1 != 0;
        let (offset, stride, field) = if compact { (0x70, 4, 0) } else { (8, 80, 24) };
        let rows = ((group + offset) as *const usize).read_unaligned();
        let actors = if compact {
            ((group + 0x50) as *const usize).read_unaligned()
        } else {
            rows
        };
        if rows == 0 || actors == 0 {
            return None;
        }
        let data = rows + start * stride;
        let bytes = (count * stride).next_multiple_of(16);
        let far = if compact {
            ((group + 0x60) as *const usize).read_unaligned()
        } else {
            rows + 0x10
        };
        let separate = compact && far != 0;
        let mut copy = None;
        for i in 0..count {
            let at = i * stride + field;
            let word = ((data + at) as *const u32).read_unaligned();
            let kind = (word >> 16) & 15;
            if !matches!(kind, 4 | 12) || actors == 0 {
                continue;
            }
            let ptr = actors + (start + i) * if compact { 8 } else { stride };
            let actor = (ptr as *const usize).read_unaligned();
            // The linked actor's own range already excludes its 20 m fade.
            // Unlike a group there is no extra spatial margin to preserve.
            let model = if kind == 4 {
                if word as u16 == 0
                    || word as u16 == u16::MAX
                    || children::linked(actor, class, types).is_none()
                {
                    continue;
                }
                u32::from(word as u16)
            } else if let Some(model) = tree_model(actor, class, types) {
                model
            } else {
                continue;
            };
            let range = activation_range(word as u16, model, outer);
            let stock = if far != 0 {
                ((far + (start + i) * stride) as *const f32).read_unaligned()
            } else {
                0.0
            };
            let radius = grid_range(stock, outer, view);
            if range == word as u16 && radius.to_bits() == stock.to_bits() {
                continue;
            }
            if copy.is_none() {
                let mut header = Group([MaybeUninit::new(0); 28]);
                header.0[5].write(flags as usize);
                if compact {
                    std::ptr::copy_nonoverlapping(
                        (group + 0x50) as *const MaybeUninit<usize>,
                        header.0.as_mut_ptr().add(10),
                        18,
                    );
                }
                // Packed SIMD input includes padding to a full four lanes.
                // Row unpacking clamps each final lane to the last real row.
                scratch.resize(
                    (bytes / 16) * if separate { 2 } else { 1 },
                    MaybeUninit::uninit(),
                );
                let dst = scratch.as_mut_ptr().cast::<MaybeUninit<u8>>();
                std::ptr::copy_nonoverlapping(data as *const MaybeUninit<u8>, dst, bytes);
                // The filter adds the job's original start to the column base.
                header.0[offset / 8].write((dst as usize).wrapping_sub(start * stride));
                if separate {
                    let column = dst.add(bytes);
                    std::ptr::copy_nonoverlapping(
                        (far + start * stride) as *const MaybeUninit<u8>,
                        column,
                        bytes,
                    );
                    header.0[12].write((column as usize).wrapping_sub(start * stride));
                }
                copy = Some(header);
            }
            scratch
                .as_mut_ptr()
                .cast::<u8>()
                .add(at)
                .cast::<u16>()
                .write_unaligned(range);
            if radius.to_bits() != stock.to_bits() {
                let pos = if compact { bytes } else { 0x10 };
                scratch
                    .as_mut_ptr()
                    .cast::<u8>()
                    .add(pos + i * stride)
                    .cast::<f32>()
                    .write_unaligned(radius);
            }
        }
        copy
    }
}

extern "win64" fn activation(ctx: usize, out: usize, group: usize, count: *mut i32) {
    // SAFETY: verified direct call. Count is an in/out row count, the job
    // owns the start index, and the worker returns only compacted values.
    let original =
        unsafe { std::mem::transmute::<usize, Filter>(ACTIVATION.load(Ordering::Acquire)) };
    let outer = current_multiplier();
    if outer <= DEFAULT || unsafe { *count } <= 0 {
        return original(ctx, out, group, count);
    }
    ROWS.with(|storage| {
        let Ok(mut rows) = storage.try_borrow_mut() else {
            return original(ctx, out, group, count);
        };
        let local = unsafe {
            let start = ((ctx + 0x1ec) as *const u32).read_unaligned() as usize;
            let types = (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned();
            // The filter and per-view worker share the job's view bank.
            let bank = (ctx as *const usize).read_unaligned();
            let view = if bank == 0 {
                0.0
            } else {
                ((bank + 0x2861c) as *const f32).read_unaligned()
            };
            adjusted_group(
                group,
                start,
                *count as usize,
                outer,
                view,
                &mut rows,
                GROUP_VTABLE.load(Ordering::Relaxed),
                types,
            )
        };
        let input = local
            .as_ref()
            .map_or(group, |g| std::ptr::from_ref(g) as usize);
        original(ctx, out, input, count);
    });
}

// SAFETY: this must be a live drawable with a readable vtable. Only the
// checked subclass has the imposter type field used here.
unsafe fn is_tree(this: usize) -> bool {
    unsafe {
        (this as *const usize).read_unaligned() == TREE_VTABLE.load(Ordering::Relaxed)
            && ((this + 0x320) as *const usize).read_unaligned() != 0
    }
}

// The title also uses this selector to choose shadow casters. Even when
// the camera skips intermediate meshes, those views can require LOD 1.
const MAIN_VIEW: u32 = 35;

// SAFETY: a non-null view must be live for the selector call.
unsafe fn view_multiplier(view: usize, multiplier: f32) -> f32 {
    if multiplier <= DEFAULT || view == 0 {
        return DEFAULT;
    }
    // SAFETY: the title reads the view ID at +8 before filtering the mask.
    if unsafe { ((view + 8) as *const u32).read_unaligned() } == MAIN_VIEW {
        multiplier
    } else {
        DEFAULT
    }
}

// The per-view selector computes near and far levels from the bounds,
// then intersects that range with the visibility masks. It reads the
// authored distances independently of the GPU threshold getter.
type Selection = extern "win64" fn(usize, usize, usize, f32, usize) -> usize;

extern "win64" fn selection(
    this: usize,
    pass: usize,
    view: usize,
    stock: f32,
    output: usize,
) -> usize {
    // SAFETY: vtable +0x60 forwards a valid drawable and the output pointer
    // to the verified routine, with the additional scale argument in XMM3.
    let original =
        unsafe { std::mem::transmute::<usize, Selection>(SELECTION.load(Ordering::Acquire)) };
    // SAFETY: the selector owns this view for the duration of both level queries.
    let multiplier = unsafe { view_multiplier(view, current_multiplier()) };
    let tree = multiplier > DEFAULT && unsafe { is_tree(this) };
    let value = if tree {
        scaled(stock, multiplier)
    } else {
        stock
    };
    // Only the registered tree path above increases the scale. Both level
    // queries run synchronously inside this call, before the mask is built.
    let model = if tree {
        // SAFETY: the selector reads this model from the live tree drawable.
        unsafe { ((this + 8) as *const usize).read_unaligned() }
    } else {
        0
    };
    // The title's level query still consumes its own view scale. Keep
    // eligibility conservative for both its range and the fixed GPU range.
    let live = if tree { original_scale(this) } else { 1. };
    let result = transitions::select(model, view, multiplier, live, || {
        original(this, pass, view, value, output)
    });
    if tree && output != 0 {
        // SAFETY: only the verified tree subclass enters this path. Its
        // multi-level selector writes a level mask for the active view.
        unsafe { record_selection(this, output) };
    }
    result
}

// SAFETY: the drawable and output must be live through the main selector call.
unsafe fn record_selection(this: usize, output: usize) {
    unsafe {
        let mask = (output as *const u16).read_unaligned();
        let eligible = ((this + 0x2d2) as *const u8).read();
        if mask & u16::from(eligible) & 31 == 0 {
            return;
        }
        // The constructor at 0xB6042 copies the instance array for class
        // 12. 0x5214CF7 copies the corresponding count from that resource.
        let resource = ((this + 0x220) as *const usize).read_unaligned();
        let count = ((this + 0x228) as *const u32).read_unaligned() as usize;
        let base = ((this + 0x308) as *const usize).read_unaligned();
        if resource == 0
            || base == 0
            || !(1..=10000).contains(&count)
            || ((resource + 0x90) as *const usize).read_unaligned() != base
            || ((resource + 0x98) as *const u16).read_unaligned() as usize != count
        {
            return;
        }
        let object = ((this + 0x320) as *const usize).read_unaligned();
        // These flags gate the packed billboard fade. The main view can
        // select a textured tree even when both bits are clear.
        let billboard_flags = ((this + 0x127) as *const u8).read();
        let drawable = ((this + 0x2b4) as *const u32).read_unaligned();
        let authored = ((object + 0x58) as *const f32).read_unaligned();
        let multiplier = scale();
        textures::selected(
            object,
            billboard_flags,
            (0..count).map(|i| {
                let row = base + i * 64;
                let axis = (row as *const [f32; 3]).read_unaligned();
                let size = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                (
                    ((row + 12) as *const f32).read_unaligned(),
                    ((row + 28) as *const f32).read_unaligned(),
                    ((row + 44) as *const f32).read_unaligned(),
                    mesh_end(authored, size, drawable, multiplier),
                )
            }),
        );
    }
}

// The shared drawable scale is used for individual mesh levels and for
// the last distance (+0x2B4) before the fixed 20-unit fade. Only the tree
// subclass whose +0x320 points to an imposter type participates.
fn fade_factor(stock: f32, multiplier: f32, distance: u32) -> f32 {
    let factor = scaled(stock, multiplier);
    if multiplier > DEFAULT && distance != 0 && stock.is_finite() && stock > 0.0 {
        factor.min(stock.max(f32::from(FADE_START) / distance as f32))
    } else {
        factor
    }
}

fn original_scale(this: usize) -> f32 {
    // SAFETY: verified direct calls to the same win64 member function.
    let original = unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize) -> f32>(
            DRAWABLE.load(Ordering::Acquire),
        )
    };
    original(this)
}

fn drawable_scale(this: usize, final_fade: bool) -> f32 {
    let stock = original_scale(this);
    let multiplier = current_multiplier();
    if multiplier <= DEFAULT {
        return stock;
    }
    // SAFETY: the title called a member function on this drawable.
    if !unsafe { is_tree(this) } {
        return stock;
    }
    if final_fade {
        // SAFETY: after the class check, read the same u32 the caller
        // multiplies by this factor at 0x4E65458 before adding FADE_WIDTH.
        let distance = unsafe { ((this + 0x2b4) as *const u32).read_unaligned() };
        fade_factor(1., multiplier, distance)
    } else {
        multiplier
    }
}

extern "win64" fn mesh(this: usize) -> f32 {
    drawable_scale(this, false)
}

extern "win64" fn fade(this: usize) -> f32 {
    drawable_scale(this, true)
}

// The CPU visibility test uses [previous end - previous width, end].
// Extending only the end points can disqualify fallback levels. Keep their
// inner edge at the original distance. These widths are local to the CPU
// mask calculation, never the actual GPU cross-fade.
fn coverage_width(end: f32, width: f32, multiplier: f32) -> f32 {
    if multiplier <= DEFAULT || end <= 0.0 || width < 0.0 || !end.is_finite() || !width.is_finite()
    {
        return width;
    }
    width + (end - end / multiplier)
}

#[repr(C, align(16))]
struct Band([f32; 4]);

type Coverage = extern "win64" fn(usize, usize, u32, usize, *const Band, *const Band);

extern "win64" fn coverage(
    region: usize,
    masks: usize,
    count: u32,
    origin: usize,
    ends: *const Band,
    widths: *const Band,
) {
    // SAFETY: this verified call passes aligned stack vectors to a synchronous
    // consumer. Only the two output mask bytes are written by the callee.
    let original =
        unsafe { std::mem::transmute::<usize, Coverage>(COVERAGE.load(Ordering::Acquire)) };
    let multiplier = scale();
    if !available() || multiplier <= DEFAULT || !(2..=4).contains(&count) {
        return original(region, masks, count, origin, ends, widths);
    }
    // SAFETY: the title initializes and passes four lanes for both vectors.
    let mut expanded = Band(unsafe { (*widths).0 });
    for i in 0..(count as usize - 1) {
        // The visibility masks must cover the whole first crossfade,
        // including the last mesh in a direct transition.
        let width = if i > 0 && expanded.0[i].to_bits() == (-0.0f32).to_bits() {
            unsafe { (*widths).0[0] }
        } else {
            expanded.0[i]
        };
        expanded.0[i] = coverage_width(unsafe { (*ends).0[i] }, width, multiplier);
    }
    original(region, masks, count, origin, ends, &expanded);
}

/// # Safety
/// The mapped retail image passed the hook table checks and no title thread is running.
pub unsafe fn place(base: usize, sites: TreeLod) -> Result<(), DetourError> {
    if sites.model.target() != sites.refresh.target() {
        return Err(DetourError::OtherCode(base + sites.refresh.rva));
    }
    if sites.mesh.target() != sites.fade.target() {
        return Err(DetourError::OtherCode(base + sites.fade.rva));
    }
    if sites.near_level.target() != sites.far_level.target() {
        return Err(DetourError::OtherCode(base + sites.far_level.rva));
    }
    transitions::LEVEL.store(base + sites.near_level.target(), Ordering::Release);
    children::MARK.store(base + sites.child_mark.target(), Ordering::Release);
    textures::BASE.store(base, Ordering::Release);
    textures::RESET.store(base + sites.texture_reset.target(), Ordering::Release);
    MAP_STORE.store(base + 0xA02_4230, Ordering::Relaxed);
    CLASSIFY.store(base + sites.classify.target(), Ordering::Release);
    GROUP_VTABLE.store(base + 0x62E_6BF0, Ordering::Relaxed);
    TYPES.store(base + 0x767_65A8, Ordering::Relaxed);
    TREE_VTABLE.store(base + 0x646_D6D0, Ordering::Relaxed);
    DRAWABLE.store(base + sites.mesh.target(), Ordering::Release);
    COVERAGE.store(base + sites.coverage.target(), Ordering::Release);
    SELECTION.store(base + sites.selection.target(), Ordering::Release);
    INSTANCE.store(base + sites.instance.target(), Ordering::Release);
    ORIGINAL.store(base + sites.batches.target(), Ordering::Release);
    // SAFETY: each call site has a build-specific signature and checked
    // destination. Until all bindings are installed each path uses stock.
    // The native jobs may have taken the chained calls first. They keep the
    // title's arguments and reject masks, so ours run them in its place.
    unsafe {
        detour(
            base + sites.mesh_bands.rva,
            sites.mesh_bands.entry,
            sites.mesh_bands.rip_relative,
            transitions::bands as *const () as usize,
            &transitions::BANDS,
        )?;
        call_site(
            base + sites.near_level.rva,
            sites.near_level.bytes,
            transitions::near as *const () as usize,
        )?;
        call_site(
            base + sites.far_level.rva,
            sites.far_level.bytes,
            transitions::far as *const () as usize,
        )?;
        detour(
            base + sites.bounds.rva,
            sites.bounds.entry,
            sites.bounds.rip_relative,
            bounds_changed as *const () as usize,
            &BOUNDS,
        )?;
        call_site(
            base + sites.classify.rva,
            sites.classify.bytes,
            classify as *const () as usize,
        )?;
        let reached = chain_call(
            base + sites.approach.rva,
            sites.approach.bytes,
            approach as *const () as usize,
        )?;
        APPROACH.store(reached, Ordering::Release);
        let reached = chain_call(
            base + sites.activation.rva,
            sites.activation.bytes,
            activation as *const () as usize,
        )?;
        ACTIVATION.store(reached, Ordering::Release);
        let reached = chain_call(
            base + sites.tree_view.rva,
            sites.tree_view.bytes,
            occlusion::filter as *const () as usize,
        )?;
        occlusion::VIEW.store(reached, Ordering::Release);
        // Leave model and refresh untouched. The type cache is the native
        // fallback. The selected instance supplies its own billboard end.
        call_site(
            base + sites.instance.rva,
            sites.instance.bytes,
            instance as *const () as usize,
        )?;
        call_site(
            base + sites.batches.rva,
            sites.batches.bytes,
            batches as *const () as usize,
        )?;
        call_site(
            base + sites.mesh.rva,
            sites.mesh.bytes,
            mesh as *const () as usize,
        )?;
        call_site(
            base + sites.fade.rva,
            sites.fade.bytes,
            fade as *const () as usize,
        )?;
        call_site(
            base + sites.selection.rva,
            sites.selection.bytes,
            selection as *const () as usize,
        )?;
        call_site(
            base + sites.child_mark.rva,
            sites.child_mark.bytes,
            children::mark as *const () as usize,
        )?;
        call_site(
            base + sites.texture_reset.rva,
            sites.texture_reset.bytes,
            textures::reset as *const () as usize,
        )?;
        call_site(
            base + sites.coverage.rva,
            sites.coverage.bytes,
            coverage as *const () as usize,
        )?;
    }
    AVAILABLE.store(true, Ordering::Release);
    publish_billboard_fade();
    Ok(())
}

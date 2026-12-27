use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::{constants, rr, words};
use crate::d3d12x::{backend, discard_zero, release_slots, sync, textures};
use crate::host_rt::parts::Part;
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier};
use crate::vk::ffi::*;
use crate::vk::{NativeImage, VkContext};

pub(super) const DEPTH: &[u32] = &[20, 40, 41];
const DISTANCE: &[u32] = &[34];
const RAYS: &[u32] = &[42];
const LAYER: &[u32] = &[17];
const LIGHT: &[u32] = &[2, 10, 26];
pub(super) const SURFACE: &[u32] = &[28, 87];

const SCALES: u64 = 22;
const SCENE: u64 = 56;
const MOTION: u64 = 66;
const EXPOSURE: u64 = 86;
const GLASS: u64 = 117;
const FRAME: u64 = 129;
const WEIGHT: u64 = 0x90;

pengvin_core::switch!(
    SPARSE_NEIGHBOURS = "dev.gpu.rr_sparse_neighbours", NvidiaAndNvk, Live,
    "Ray Reconstruction weighs a bright ray against 25 of its neighbours instead of 81, over the same distance."
);

pengvin_core::switch!(
    RAW_LIGHT = "dev.gpu.rr_raw_light", Never, Launch,
    "Ray Reconstruction takes the indirect light without the title's own history."
);

pengvin_core::switch!(
    pub FULL_RAYS = "dev.gpu.rr_full_rays", Always, Launch,
    "Ray Reconstruction makes the title trace a reflection ray for every pixel. Off, it takes the title's filtered reflections, from a ray for every four."
);

pengvin_core::switch!(
    JITTER = "dev.gpu.rr_jitter", Always, Launch,
    "Ray Reconstruction gets the camera at 32 places in a pixel or more, as NVIDIA's guide asks."
);

const LIGHT_PROGRAM: u32 = 0x845c_3237;
const JITTER_PHASES: i32 = 32;

const RECENT: u32 = 4;
const PAUSE: u64 = 600;
const SURFACES: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Layer {
    Opaque,
    Water,
    Glass,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    Rays(Layer),
    Resolve(Layer),
}

pub(crate) fn step(program: u32) -> Option<Step> {
    use Layer::*;
    use Step::*;
    match program {
        0x8ca1_c13c | 0xef45_7212 => Some(Rays(Opaque)),
        0x1f9c_dd18 | 0x3c96_0bd5 => Some(Rays(Water)),
        0xe958_f61e | 0xf023_00a7 => Some(Rays(Glass)),
        0x0e62_5660 | 0x69fb_d5de => Some(Resolve(Opaque)),
        0xeb85_3a8f => Some(Resolve(Water)),
        0xd1f7_f58d => Some(Resolve(Glass)),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
enum Cleaner {
    Title,
    Reconstruction,
    Regeneration,
}

static OFFERED: OnceLock<()> = OnceLock::new();
static REGENERATION: OnceLock<()> = OnceLock::new();
static WORD: AtomicU32 = AtomicU32::new(0);
static FULL: AtomicBool = AtomicBool::new(false);
static CLEANER: AtomicU32 = AtomicU32::new(Cleaner::Title as u32);
static RECONSTRUCTED: AtomicU32 = AtomicU32::new(0);
static REFUSALS: AtomicU32 = AtomicU32::new(0);
static RETRY: AtomicU64 = AtomicU64::new(0);

pub fn offer() {
    let _ = OFFERED.set(());
}

pub fn offered() -> bool {
    OFFERED.get().is_some()
}

/// The places in a pixel the title moves its camera through, when the upscaler asks for `count` of them. The title asks
/// each time it makes its upscaler.
pub fn jitter_phases(count: i32, reconstructs: bool) -> i32 {
    if reconstructs && JITTER.on() { count.max(JITTER_PHASES) } else { count }
}

pub fn allow_regeneration() {
    let _ = REGENERATION.set(());
}

fn regenerating() -> bool {
    REGENERATION.get().is_some() && rr::rebuilds() && crate::frame::current() >= RETRY.load(Ordering::Relaxed)
}

fn regenerated(done: bool) {
    if done {
        REFUSALS.store(0, Ordering::Relaxed);
    } else if REFUSALS.fetch_add(1, Ordering::Relaxed) + 1 >= RECENT {
        REFUSALS.store(0, Ordering::Relaxed);
        RETRY.store(crate::frame::current() + PAUSE, Ordering::Relaxed);
    }
}

fn now() -> u32 {
    (crate::frame::current() as u32) << 1 | 1
}

pub(super) fn reconstructed() {
    RECONSTRUCTED.store(now(), Ordering::Relaxed);
}

fn recent(last: u32, now: u32) -> bool {
    last != 0 && now.wrapping_sub(last) <= RECENT << 1
}

/// Whether Ray Reconstruction cleaned one of the last frames.
pub(crate) fn reconstructing() -> bool {
    recent(RECONSTRUCTED.load(Ordering::Relaxed), now())
}

pub fn begin(full: bool) -> bool {
    discard_zero::full_reflections(full);
    FULL.store(full, Ordering::Relaxed);
    let now = now();
    let cleaner = if !full || !rr::active(Part::Reflections) {
        Cleaner::Title
    } else if reconstructing() {
        Cleaner::Reconstruction
    } else if regenerating() {
        Cleaner::Regeneration
    } else {
        Cleaner::Title
    };
    let raw = cleaner != Cleaner::Title;
    let word = match cleaner {
        Cleaner::Title => 0,
        Cleaner::Reconstruction => now,
        // Even, which leaves the title's fade between rays and its own light to the filter.
        Cleaner::Regeneration => now.wrapping_add(1),
    };
    WORD.store(word, Ordering::Relaxed);
    if CLEANER.swap(cleaner as u32, Ordering::Relaxed) != cleaner as u32 {
        tracing::info!(?cleaner, "raw reflections");
        *state() = State::default();
    }
    raw
}

fn word() -> u32 {
    WORD.load(Ordering::Relaxed)
}

/// The frame word a program draws its rays with. Zero keeps the title's own rays, which its own filter needs: with Ray
/// Regeneration that filter still cleans the water.
pub(crate) fn word_for(program: u32) -> u32 {
    match step(program) {
        Some(Step::Rays(Layer::Water)) if cleaned_by(Cleaner::Regeneration) => 0,
        _ => word(),
    }
}

fn cleaned_by(cleaner: Cleaner) -> bool {
    CLEANER.load(Ordering::Relaxed) == cleaner as u32
}

/// Rays at full resolution leave no half-resolution hit distance to capture.
pub(super) fn full() -> bool {
    FULL.load(Ordering::Relaxed)
}

pub(crate) fn light_program(program: u32) -> bool {
    program == LIGHT_PROGRAM && RAW_LIGHT.on()
}

pub(crate) fn reconstructs() -> bool {
    word() != 0 && cleaned_by(Cleaner::Reconstruction)
}

#[derive(Clone)]
struct Traced {
    distance: Arc<NativeImage>,
    rays: Arc<NativeImage>,
    water: Option<[Arc<NativeImage>; 2]>,
}

struct Guide {
    dispatch: u64,
    size: [u32; 2],
    image: Arc<OwnImage>,
}

#[derive(Default)]
struct State {
    traced: [Option<Traced>; 3],
    scene: Option<[Arc<NativeImage>; 2]>,
    /// Water surfaces and the depths drawn with them, the newest last.
    surfaces: VecDeque<[Arc<NativeImage>; 2]>,
    guides: [Option<Guide>; 3],
    merged: Option<([u32; 2], [Arc<OwnImage>; 4])>,
}

static STATE: Mutex<State> = Mutex::new(State {
    traced: [None, None, None],
    scene: None,
    surfaces: VecDeque::new(),
    guides: [None, None, None],
    merged: None,
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn image(table: u32, slot: u64, formats: &[u32], size: Option<[u32; 2]>) -> Option<Arc<NativeImage>> {
    let (va, 0, id) = release_slots::view_of(&words(u64::from(table) + slot * 32)?)? else {
        return None;
    };
    let native = textures::from_slot(va, id)?;
    let d = &native.desc;
    ((formats.is_empty() || formats.contains(&d.dxgi_format))
        && size.is_none_or(|size| [d.width, d.height] == size)
        && d.samples == 1
        && d.array_layers == 1
        && d.image_type == VK_IMAGE_TYPE_2D
        && native.default_view != 0
        && native.effective_usage & VK_IMAGE_USAGE_SAMPLED_BIT != 0)
        .then_some(native)
}

fn rays(layer: Layer, pass: u32) -> Option<Traced> {
    let rays = image(pass, 17, RAYS, None)?;
    let size = Some([rays.desc.width, rays.desc.height]);
    Some(Traced {
        distance: image(pass, 15, DISTANCE, size)?,
        water: match layer {
            Layer::Water => Some([image(pass, 9, SURFACE, size)?, image(pass, 3, DEPTH, size)?]),
            _ => None,
        },
        rays,
    })
}

/// What a water or glass resolve reads itself. Its list can be recorded before its own prepass, whose images are
/// then not the last seen.
fn resolved(state: &State, layer: Layer, pass: u32) -> Option<Traced> {
    let rays = image(pass, 5, RAYS, None)?;
    let size = Some([rays.desc.width, rays.desc.height]);
    let water = match layer {
        Layer::Opaque => return None,
        Layer::Water => {
            let depth = image(pass, 4, DEPTH, size)?;
            let [surface, _] = state.surfaces.iter().find(|[_, known]| known.image == depth.image)?;
            Some([surface.clone(), depth])
        }
        Layer::Glass => None,
    };
    Some(Traced { distance: image(pass, 2, DISTANCE, size)?, rays, water })
}

pub(super) fn own(size: [u32; 2], format: VkFormat, what: &str) -> Result<Arc<OwnImage>, String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    // d4r copies what it is given without a view.
    let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    OwnImage::new(ctx, size, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, what).map(Arc::new)
}

fn address(table: u32, slot: u64, at: u64) -> Option<[u32; 2]> {
    let va = constants(table, slot)? + at;
    if !va.is_multiple_of(4) || !crate::um::mapped(va as usize, 8) {
        return None;
    }
    let va = crate::um::to_gpu_va(va);
    Some([va as u32, (va >> 32) as u32])
}

type Resolve = Storage<8, 0, 4, 6>;

fn resolve(ctx: &'static VkContext, layer: Layer) -> Result<&'static Resolve, String> {
    const SPARSE: usize = 3;
    static PASSES: [OnceLock<Result<Resolve, String>>; 4] = [const { OnceLock::new() }; 4];
    let sparse = layer == Layer::Opaque && cleaned_by(Cleaner::Reconstruction) && SPARSE_NEIGHBOURS.on();
    PASSES[if sparse { SPARSE } else { layer as usize }]
        .get_or_init(|| {
            let code: &[u8] = match layer {
                Layer::Opaque if sparse => include_bytes!(concat!(env!("OUT_DIR"), "/raw_opaque_sparse.raw.spv")),
                Layer::Opaque => include_bytes!(concat!(env!("OUT_DIR"), "/raw_opaque.raw.spv")),
                Layer::Water => include_bytes!(concat!(env!("OUT_DIR"), "/raw_water.raw.spv")),
                Layer::Glass => include_bytes!(concat!(env!("OUT_DIR"), "/raw_glass.raw.spv")),
            };
            Storage::new(ctx, code, "raw reflections").map_err(|why| why.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn scene(global: u32, size: [u32; 2]) -> Option<[Arc<NativeImage>; 2]> {
    Some([image(global, SCENE, DEPTH, Some(size))?, image(global, MOTION, DISTANCE, Some(size))?])
}

/// The depth and motion of the scene. Where they are not bound, they are those last seen.
pub(super) fn behind(global: u32, size: [u32; 2]) -> Option<[Arc<NativeImage>; 2]> {
    let mut state = state();
    if let Some(bound) = scene(global, size) {
        state.scene = Some(bound);
    }
    state.scene.clone().filter(|[depth, _]| [depth.desc.width, depth.desc.height] == size)
}

pub(super) fn panes(global: u32, size: [u32; 2]) -> Option<Arc<NativeImage>> {
    image(global, GLASS, LAYER, Some(size))
}

fn whole([low, high]: [u32; 2]) -> u64 {
    u64::from(low) | u64::from(high) << 32
}

fn scale(global: u32) -> Result<u64, &'static str> {
    address(global, SCALES, 0).map(whole).ok_or("no exposure scale")
}

/// Where the title keeps the scale of its light, and by what it holds bright rays down.
pub(super) fn exposure(global: u32) -> Result<(u64, (Arc<NativeImage>, u64)), &'static str> {
    let adapted = image(global, EXPOSURE, &[], None).ok_or("no exposure")?;
    let weight = address(global, FRAME, WEIGHT).ok_or("no frame constants")?;
    Ok((scale(global)?, (adapted, whole(weight))))
}

fn found(state: &State, global: u32, pass: u32, layer: Layer) -> Result<rr::Traced, String> {
    let traced = resolved(state, layer, pass)
        .or_else(|| state.traced[layer as usize].clone())
        .ok_or("its rays were not seen")?;
    let size = [traced.rays.desc.width, traced.rays.desc.height];
    let bound = |table, slot, formats, what: &str| {
        image(table, slot, formats, Some(size)).ok_or_else(|| format!("its {what} is not one of {formats:?} at {size:?}"))
    };
    let (light, output) = match layer {
        Layer::Opaque => (6, 17),
        Layer::Water | Layer::Glass => (9, 11),
    };
    let (surface, depth) = match (layer, &traced.water) {
        (Layer::Water, Some([surface, depth])) => (surface.clone(), depth.clone()),
        (Layer::Water, None) => return Err("its surface was not seen".into()),
        (Layer::Opaque, _) => (bound(pass, 12, SURFACE, "material")?, traced.distance.clone()),
        (Layer::Glass, _) => (bound(global, GLASS, LAYER, "surface")?, traced.distance.clone()),
    };
    let (exposure, glare) = match layer {
        Layer::Opaque => exposure(global).map(|(scale, held)| (scale, Some(held)))?,
        Layer::Water | Layer::Glass => (scale(global)?, None),
    };
    Ok(rr::Traced {
        light: bound(pass, light, LIGHT, "light")?,
        output: bound(pass, output, RAYS, "output")?,
        rays: traced.rays,
        distance: traced.distance,
        surface,
        depth,
        scene: match layer {
            Layer::Glass => scene(global, size).or_else(|| state.scene.clone()),
            Layer::Opaque | Layer::Water => None,
        },
        exposure,
        glare,
    })
}

/// The rays of water, one for every pixel.
pub(super) fn waves(global: u32, pass: u32) -> Result<rr::Traced, String> {
    let traced = found(&state(), global, pass, Layer::Water)?;
    Ok(rr::Traced { glare: Some(exposure(global)?.1), ..traced })
}

fn replace(cmd: VkCommandBuffer, global: u32, pass: u32, layer: Layer) -> Result<(), String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let mut state = state();
    let rr::Traced { light, output, rays, distance, surface, depth, exposure: scale, .. } = found(&state, global, pass, layer)?;
    let size = [rays.desc.width, rays.desc.height];
    let exposure = image(global, EXPOSURE, &[], None).ok_or("no exposure")?;
    let lit = output.typed_storage_view().map_err(|why| why.to_string())?;
    let [a, b] = [scale as u32, (scale >> 32) as u32];
    let [c, d] = address(global, FRAME, WEIGHT).ok_or("no frame constants")?;
    let inputs = [light, rays, distance, exposure, surface, depth];
    let guide = match &state.guides[layer as usize] {
        Some(guide) if guide.size == size => guide.image.clone(),
        _ => own(size, VK_FORMAT_R32G32B32A32_UINT, "raw reflection guide")?,
    };
    let run = resolve(ctx, layer)?;
    barrier(ctx, cmd, guide.to_general().as_slice());
    let [light, rays, distance, exposure, surface, depth] = inputs.each_ref().map(|i| i.default_view);
    let views = [light, rays, distance, exposure, surface, depth, lit, guide.view];
    unsafe { run.dispatch(cmd, views, [], [a, b, c, d], [size[0].div_ceil(8), size[1].div_ceil(8), 1]) };
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (inputs, output, guide.clone()));
    state.guides[layer as usize] = Some(Guide { dispatch: super::upscaler_dispatches(), size, image: guide });
    Ok(())
}

pub(crate) fn record(cmd: VkCommandBuffer, global: u32, pass: u32, step: Step) -> bool {
    if word() == 0 {
        return false;
    }
    match step {
        Step::Rays(Layer::Water) | Step::Resolve(Layer::Water) if cleaned_by(Cleaner::Regeneration) && !super::water::enabled() => false,
        Step::Resolve(Layer::Water) if cleaned_by(Cleaner::Regeneration) => super::water::record_whole(cmd, global, pass),
        Step::Rays(layer) => {
            let traced = rays(layer, pass);
            let mut state = state();
            if let Some([surface, depth]) = traced.as_ref().and_then(|t| t.water.as_ref()) {
                state.surfaces.retain(|[_, known]| known.image != depth.image);
                if state.surfaces.len() == SURFACES {
                    state.surfaces.pop_front();
                }
                state.surfaces.push_back([surface.clone(), depth.clone()]);
            }
            state.traced[layer as usize] = traced;
            false
        }
        Step::Resolve(layer) if cleaned_by(Cleaner::Regeneration) => {
            let done = rr::rebuild(cmd, global, pass, layer, || {
                let mut state = state();
                let traced = found(&state, global, pass, layer)?;
                if layer == Layer::Opaque {
                    state.scene = scene(global, [traced.rays.desc.width, traced.rays.desc.height]);
                }
                Ok(traced)
            });
            if layer == Layer::Opaque {
                regenerated(done);
            }
            done
        }
        Step::Resolve(layer) => {
            let result = replace(cmd, global, pass, layer);
            if let Err(why) = &result {
                static REFUSED: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
                REFUSED[layer as usize].call_once(|| tracing::warn!(?layer, %why, "ray reconstruction: the title's reflection filter stays"));
            }
            result.is_ok()
        }
    }
}

pub(super) struct Merged {
    pub normal: Arc<OwnImage>,
    pub specular: Arc<OwnImage>,
    pub distance: Arc<OwnImage>,
    /// The scene's depth, or the water's or glass's where it lies in front.
    pub depth: Arc<OwnImage>,
}

pub(super) struct Scene {
    pub normal: VkImageView,
    pub specular: VkImageView,
    pub depth: Arc<NativeImage>,
    pub camera: [[f32; 3]; 4],
    pub scale: [f32; 2],
}

struct Layers {
    guides: [Arc<OwnImage>; 3],
    push: [u32; 12],
}

impl Layers {
    fn of(state: &State, size: [u32; 2], scene: &Scene) -> Option<Self> {
        let dispatch = super::upscaler_dispatches();
        let [opaque, water, glass] = state.guides.each_ref().map(|guide| {
            guide.as_ref().filter(|g| g.size == size && dispatch.wrapping_sub(g.dispatch) <= 1).map(|g| g.image.clone())
        });
        let opaque = opaque?;
        let layers = u32::from(water.is_some()) | u32::from(glass.is_some()) << 1;
        let guides = [opaque.clone(), water.unwrap_or_else(|| opaque.clone()), glass.unwrap_or(opaque)];
        let [_, up, right, forward] = scene.camera;
        let row = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w].map(f32::to_bits);
        let mut push = [0; 12];
        for (to, from) in push.as_chunks_mut::<4>().0.iter_mut().zip([row(right, scene.scale[0]), row(up, scene.scale[1]), row(forward, layers as f32)]) {
            *to = from;
        }
        Some(Self { guides, push })
    }
}

pub(super) fn merge_decoded(
    cmd: VkCommandBuffer,
    size: [u32; 2],
    scene: Scene,
    diffuse: VkImageView,
    outputs: [&Arc<OwnImage>; 4],
) -> Result<bool, String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let Some(Layers { guides, push }) = Layers::of(&state(), size, &scene) else {
        return Ok(false);
    };
    static PASS: OnceLock<Result<Storage<11, 0, 12, 7>, String>> = OnceLock::new();
    let pass = PASS
        .get_or_init(|| {
            Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/layers_decoded.raw.spv")), "ray reconstruction guides")
                .map_err(|why| why.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let fresh: smallvec::SmallVec<[_; 4]> = outputs.iter().filter_map(|image| image.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    let [opaque, water, glass] = guides.each_ref().map(|guide| guide.view);
    let [normals, albedo, specular, distance] = outputs.map(|image| image.view);
    let views = [
        scene.normal, scene.specular, scene.depth.default_view, opaque, water, glass, diffuse, normals, albedo, specular, distance,
    ];
    unsafe { pass.dispatch(cmd, views, [], push, [size[0].div_ceil(8), size[1].div_ceil(8), 1]) };
    sync::hold(cmd, (guides, scene.depth, outputs.map(Arc::clone)));
    Ok(true)
}

pub(super) fn merge(cmd: VkCommandBuffer, size: [u32; 2], scene: Scene) -> Result<Option<Merged>, String> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let mut state = state();
    let Some(Layers { guides, push }) = Layers::of(&state, size, &scene) else {
        return Ok(None);
    };
    if state.merged.as_ref().is_none_or(|(old, _)| *old != size) {
        state.merged = Some((size, [
            own(size, VK_FORMAT_R8G8B8A8_UNORM, "ray reconstruction normals")?,
            own(size, VK_FORMAT_R8G8B8A8_UNORM, "ray reconstruction specular")?,
            own(size, VK_FORMAT_R16_SFLOAT, "ray reconstruction distance")?,
            own(size, VK_FORMAT_R32_SFLOAT, "ray reconstruction depth")?,
        ]));
    }
    static PASS: OnceLock<Result<Storage<10, 0, 12, 6>, String>> = OnceLock::new();
    let pass = PASS
        .get_or_init(|| {
            Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/layers.raw.spv")), "ray reconstruction layers")
                .map_err(|why| why.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let (_, [normal, specular, distance, depth]) = state.merged.clone().unwrap();
    let fresh: smallvec::SmallVec<[_; 4]> = [&normal, &specular, &distance, &depth].into_iter().filter_map(|i| i.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    let [opaque, water, glass] = guides.each_ref().map(|g| g.view);
    let views = [scene.normal, scene.specular, scene.depth.default_view, opaque, water, glass, normal.view, specular.view, distance.view, depth.view];
    unsafe { pass.dispatch(cmd, views, [], push, [size[0].div_ceil(8), size[1].div_ceil(8), 1]) };
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (guides, scene.depth, normal.clone(), specular.clone(), distance.clone(), depth.clone()));
    Ok(Some(Merged { normal, specular, distance, depth }))
}

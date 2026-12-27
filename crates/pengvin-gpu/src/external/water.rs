//! The title only blends the last frames over the rays it sends from water, one for every pixel or, at half size, for
//! every four. This takes the place of that pass: a pixel gathers the rays around that fit the slope of its own wave.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::raw::{self, Layer, own};
use super::rr::{Camera, Inputs, Refusal, Role};
use crate::d3d12x::{backend, sync};
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier};
use crate::vk::ffi::*;
use crate::vk::VkContext;

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether water is filtered here instead of by the title's own pass, from the next frame on.
pub fn set(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

const WORDS: usize = 33;
type Pass = Storage<10, 0, WORDS, 8>;
type Whole = Storage<11, 0, WORDS, 8>;

struct History {
    size: [u32; 2],
    pictures: [Arc<OwnImage>; 2],
    /// The water itself, which the title does not hand to its pass at full size.
    surfaces: Option<[Arc<OwnImage>; 2]>,
    turn: usize,
    camera: Option<Camera>,
}

static HISTORY: Mutex<Option<History>> = Mutex::new(None);

fn pass(ctx: &'static VkContext) -> Result<&'static Pass, String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/water.raw.spv")), "water reflections").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

fn whole(ctx: &'static VkContext) -> Result<&'static Whole, String> {
    static PASS: OnceLock<Result<Whole, String>> = OnceLock::new();
    PASS.get_or_init(|| Whole::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/water_whole.raw.spv")), "water reflections").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

fn filter(cmd: VkCommandBuffer, global: u32, table: u32, every: bool) -> Result<(), Refusal> {
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let (size, input) = if every {
        let input = Inputs::read(global, table, Role::Raw(Layer::Water), Some(raw::waves(global, table)?))?;
        (input.size, input)
    } else {
        let input = Inputs::read(global, table, Role::Waves, None)?;
        (input.size.map(|side| side * 2), input)
    };
    let mut held = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_none_or(|history| history.size != size || history.surfaces.is_some() != every) {
        let picture = |format| own(size, format, "water reflections");
        let light = || picture(VK_FORMAT_R16G16B16A16_SFLOAT);
        let water = || picture(VK_FORMAT_R8G8B8A8_UNORM);
        let surfaces = if every { Some([water()?, water()?]) } else { None };
        *held = Some(History { size, pictures: [light()?, light()?], surfaces, turn: 0, camera: None });
    }
    let history = held.as_mut().ok_or("no history")?;
    let (frame, lost) = input.frame(history.camera.as_ref()).ok_or("its camera cannot be inverted")?;
    let (adapted, weight) = input.glare.clone().ok_or("no exposure")?;
    let fresh: Vec<_> = history.pictures.iter().chain(history.surfaces.iter().flatten()).filter_map(|picture| picture.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    // At full size the fourth is the hit distance.
    let [rays, surface, depth, fourth, light, distance, ..] = input.images.each_ref().map(|image| image.depth_view.unwrap_or(image.default_view));
    let turns = [history.turn, 1 - history.turn];
    let [before, after] = turns.map(|turn| history.pictures[turn].clone());
    let mut push = [0; WORDS];
    push[..28].copy_from_slice(&frame.geometry().map(f32::to_bits));
    push[28..].copy_from_slice(&[input.exposure as u32, (input.exposure >> 32) as u32, weight as u32, (weight >> 32) as u32, u32::from(lost.is_some())]);
    let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
    let surfaces = history.surfaces.as_ref().map(|surfaces| turns.map(|turn| surfaces[turn].clone()));
    if let Some([last, next]) = &surfaces {
        let views = [rays, fourth, light, surface, depth, adapted.default_view, before.view, last.view, after.view, input.output, next.view];
        unsafe { whole(ctx)?.dispatch(cmd, views, [], push, groups) };
    } else {
        let views = [rays, distance, light, surface, depth, adapted.default_view, before.view, fourth, after.view, input.output];
        unsafe { pass(ctx)?.dispatch(cmd, views, [], push, groups) };
    }
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (input.images, input.written, input.glare, before, after, surfaces));
    history.turn = 1 - history.turn;
    history.camera = Some(input.camera);
    Ok(())
}

fn done(result: Result<(), Refusal>) -> bool {
    if let Err(why) = &result {
        static REFUSED: std::sync::Once = std::sync::Once::new();
        REFUSED.call_once(|| tracing::warn!(%why, "water reflections: the title's own filter stays"));
    }
    result.is_ok()
}

/// Whether the light of the water is written. If not, the title's own pass does it.
pub(super) fn record(cmd: VkCommandBuffer, global: u32, pass: u32) -> bool {
    done(filter(cmd, global, pass, false))
}

/// The same with a ray for every pixel.
pub(super) fn record_whole(cmd: VkCommandBuffer, global: u32, pass: u32) -> bool {
    done(filter(cmd, global, pass, true))
}

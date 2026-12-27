//! The title traces one pixel in four of its fog and smoke in a frame, and takes the others from the last frames. Where the
//! light in them moves, new and old differ in a pattern that repeats every four pixels. This evens it out in the picture the
//! title goes on with, not in the one it keeps for the next frame.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::raw::{image, own};
use crate::d3d12x::{backend, sync};
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier};
use crate::vk::ffi::*;

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether the pattern in fog and smoke is evened out, from the next frame on.
pub fn set(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

type Pass = Storage<5, 0, 2, 3>;

struct Between {
    size: [u32; 2],
    light: Arc<OwnImage>,
    clear: Arc<OwnImage>,
}

static BETWEEN: Mutex<Option<Between>> = Mutex::new(None);

fn filter(cmd: VkCommandBuffer, pass: u32, moved: u64) -> Result<(), String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let run = PASS
        .get_or_init(|| Pass::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog.raw.spv")), "fog").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    let light = image(pass, 21 + moved, &[42], None).ok_or("its light is not bound")?;
    let size = [light.desc.width, light.desc.height];
    let clear = image(pass, 24 + moved, &[24], Some(size)).ok_or("what it lets through is not bound")?;
    let depth = image(pass, 14 + moved, &[41], Some(size)).ok_or("its depth is not bound")?;
    let written = |image: &crate::vk::NativeImage| image.typed_storage_view().map_err(|why| format!("it cannot be written: {why}"));
    let to = [written(&light)?, written(&clear)?];
    let mut held = BETWEEN.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_none_or(|between| between.size != size) {
        *held = Some(Between {
            size,
            light: own(size, VK_FORMAT_R32_UINT, "fog light")?,
            clear: own(size, VK_FORMAT_A2B10G10R10_UNORM_PACK32, "fog")?,
        });
    }
    let between = held.as_ref().ok_or("no images")?;
    let fresh: Vec<_> = [&between.light, &between.clear].into_iter().filter_map(|image| image.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
    let own = [between.light.view, between.clear.view];
    unsafe { run.dispatch(cmd, [light.default_view, clear.default_view, depth.default_view, own[0], own[1]], [], [1, 0], groups) };
    barrier(ctx, cmd, &[]);
    unsafe { run.dispatch(cmd, [own[0], own[1], depth.default_view, to[0], to[1]], [], [0, 1], groups) };
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (between.light.clone(), between.clear.clone(), light, clear, depth));
    Ok(())
}

/// Whether the fog that a pass of the title has just written is evened out. `moved` is how many places further the pass has
/// its images than the one for a whole picture.
pub(super) fn record(cmd: VkCommandBuffer, pass: u32, moved: u64) -> bool {
    let done = filter(cmd, pass, moved);
    if let Err(why) = &done {
        static REFUSED: std::sync::Once = std::sync::Once::new();
        REFUSED.call_once(|| tracing::warn!(%why, "fog and smoke: left as the title made them"));
    }
    done.is_ok()
}

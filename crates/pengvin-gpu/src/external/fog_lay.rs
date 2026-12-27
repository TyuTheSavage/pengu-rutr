//! The title works its fog and smoke out for a picture of 720 by 408 pixels at most. To lay it over its own it takes four
//! points of that at random around each pixel, whichever see within a quarter as far as the pixel, and leaves the grain to
//! the frames that follow. Fog runs over the edges of what stands in it that way, and grain is left wherever something moves.
//! Here every pixel has its fog worked out from all the points around it (`fog_lay.comp`), and the title's pass takes it from
//! there: with tables that name that picture, and a view in which its four points are one.

use std::sync::{Arc, Mutex, OnceLock};

use super::every::{GLOBAL_SLOTS, VIEW, VIEW_BYTES, descriptor, make, moved, put, read, turn};
use super::raw::{DEPTH, image};
use super::buffer;
use crate::d3d12x::{backend, sync};
use crate::vk::compute::Storage;
use crate::vk::dlssg::{OwnImage, barrier};
use crate::vk::ffi::*;

const SLOTS: usize = 8;
/// Where the title's pass has the light of the fog, what it lets through and how far it reaches.
const FOG: [(u64, u32, VkFormat); 3] =
    [(2, 10, VK_FORMAT_R16G16B16A16_SFLOAT), (3, 24, VK_FORMAT_A2B10G10R10_UNORM_PACK32), (4, 41, VK_FORMAT_R32_SFLOAT)];

struct Laid {
    size: [u32; 2],
    images: [(Arc<OwnImage>, [u32; 8]); 3],
}

static LAID: Mutex<Option<Laid>> = Mutex::new(None);

/// The tables with which the title's pass lays the fog as it is worked out here.
pub(crate) fn lay(
    cmd: VkCommandBuffer, [global, pass]: [u32; 2], mut room: impl FnMut(usize) -> u64, card: impl FnOnce(usize) -> u64,
) -> Result<[u32; 2], String> {
    static PASS: OnceLock<Result<Storage<7, 0, 2, 4>, String>> = OnceLock::new();
    let ctx = backend::get().ok_or("no Vulkan device")?.ctx;
    let run = PASS
        .get_or_init(|| Storage::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/fog_lay.raw.spv")), "fog over the picture").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    let depth = image(pass, 1, DEPTH, None).ok_or("the depth of the picture is not bound")?;
    let size = [depth.desc.width, depth.desc.height];
    let far = image(pass, 4, &[41], None).ok_or("the depth of the fog is not bound")?;
    let small = Some([far.desc.width, far.desc.height]);
    let light = image(pass, 2, &[42], small).ok_or("the light of the fog is not bound")?;
    let clear = image(pass, 3, &[24], small).ok_or("what the fog lets through is not bound")?;
    let (view, bytes) = buffer(global, VIEW).filter(|&(_, bytes)| bytes <= VIEW_BYTES).ok_or("the view is not bound")?;
    let mut globals = vec![0u32; GLOBAL_SLOTS * 8];
    let mut own = vec![0u32; SLOTS * 8];
    if !read(global.into(), &mut globals) || !read(pass.into(), &mut own) {
        return Err("a table cannot be read".into());
    }
    let mut held = LAID.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_none_or(|laid| laid.size != size) {
        let one = |(_, dxgi, format)| {
            let image = make(size, format)?;
            let words = descriptor(&image, dxgi)?;
            Ok::<_, String>((image, words))
        };
        let [a, b, c] = FOG;
        *held = Some(Laid { size, images: [one(a)?, one(b)?, one(c)?] });
    }
    let laid = held.as_ref().ok_or("no images")?;
    let still = card(bytes as usize);
    if still == 0 {
        return Err("no memory for its view".into());
    }
    moved(&mut globals[VIEW as usize * 8..], still);
    for (&(slot, ..), (_, words)) in FOG.iter().zip(&laid.images) {
        own[slot as usize * 8..][..8].copy_from_slice(words);
    }
    let tables = [put(room(globals.len() * 4), &globals)?, put(room(own.len() * 4), &own)?];
    let fresh: Vec<_> = laid.images.iter().filter_map(|(image, _)| image.to_general()).collect();
    barrier(ctx, cmd, &fresh);
    turn(cmd, view, bytes, still, 0)?;
    let to = laid.images.each_ref().map(|(image, _)| image.view);
    let views = [depth.depth_view.unwrap_or(depth.default_view), far.default_view, light.default_view, clear.default_view, to[0], to[1], to[2]];
    let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
    // SAFETY: a recording command buffer, views of what the pass declares, and the title's constants.
    unsafe { run.dispatch(cmd, views, [], [view as u32, (view >> 32) as u32], groups) };
    barrier(ctx, cmd, &[]);
    sync::hold(cmd, (laid.images.each_ref().map(|(image, _)| image.clone()), depth, far, light, clear));
    Ok(tables)
}

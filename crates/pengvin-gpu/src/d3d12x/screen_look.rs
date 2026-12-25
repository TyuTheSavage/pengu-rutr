//! Screens (mod ABI v1.4): the compute pass that lays a paint which has to look at the picture: one
//! blended over it, or one shown only on frames where points of the picture have given colours.
//! `screens::record` copies the region and the points into a work buffer, this pass lays the paint
//! there, and `screens::record` copies the region back.

use std::sync::OnceLock;

use crate::vk::compute::Storage;
use crate::vk::ffi::*;

const GROUP: u32 = 64;
const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/screen_look.raw.spv"));

/// The shader's push constants.
#[repr(C)]
pub(super) struct Look {
    pub pixels: u32,
    pub points: u32,
    pub needed: u32,
    pub blend: u32,
}

/// Records the pass into `cmd`, outside a render pass: `paint` holds the paint's pixels and its
/// points' colours, `work` the region and the points' pixels, and the region gets the paint.
/// Barriers around it are the caller's.
pub(super) fn record(
    cmd: VkCommandBuffer,
    paint: VkBuffer,
    work: VkBuffer,
    look: &Look,
) -> Result<(), String> {
    static PASS: OnceLock<Result<Storage<0, 2, 4>, String>> = OnceLock::new();
    let pass = PASS.get_or_init(|| {
        let ctx = crate::vk::VkContext::global().map_err(|e| e.to_string())?;
        Storage::new(ctx, SPV, "a mod's paint laid on a screen").map_err(|e| e.to_string())
    }).as_ref().map_err(Clone::clone)?;
    let inputs = [look.pixels, look.points, look.needed, look.blend];
    // SAFETY: `cmd` is recording outside a render pass; the buffers are alive and held by the
    // caller until the list has run; the structs live for the calls.
    unsafe { pass.dispatch(cmd, [], [paint, work], inputs, [look.pixels.div_ceil(GROUP), 1, 1]) };
    Ok(())
}

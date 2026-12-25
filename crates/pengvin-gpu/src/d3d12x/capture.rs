use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::d3d12x::backend::{self, VkSemaphore};
use crate::vk::ffi::*;
use crate::vk::compose::Output;
use crate::vk::{Composer, Plane, VkContext, VkError};

const PATIENCE: Duration = Duration::from_secs(20);

/// Takes the width, the height and the pixels read back.
pub(crate) type Done = Box<dyn FnOnce(u32, u32, &[u8]) + Send>;

pub(crate) fn read_region(plane: Plane<'_>, rect: [i32; 4], waits: &[(VkSemaphore, u64)], done: Done) -> bool {
    let Some(vk) = backend::get() else {
        return false;
    };
    if rect[2] <= 0 || rect[3] <= 0 {
        return false;
    }
    let extent = VkExtent2D { width: rect[2] as u32, height: rect[3] as u32 };
    let plane = Plane { source: Some([rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]]), placement: None, key: None, ..plane };
    match capture(vk.ctx, &[plane], extent, waits, done) {
        Ok(()) => true,
        Err(why) => {
            tracing::warn!(%why, "splash: the prompts' extent was not read");
            false
        }
    }
}

/// The planes composed as presented, `extent` in size, read back as RGBA8 to `done` on a thread of its own.
pub(crate) fn read_planes(planes: &[Plane<'_>], extent: VkExtent2D, waits: &[(VkSemaphore, u64)], done: Done) -> Result<(), VkError> {
    let vk = backend::get().ok_or_else(|| VkError::Unsupported("no backend".into()))?;
    if planes.is_empty() || extent.width == 0 || extent.height == 0 {
        return Err(VkError::InvalidArgument("nothing to read".into()));
    }
    capture(vk.ctx, planes, extent, waits, done)
}

fn composer(ctx: &'static VkContext) -> Option<&'static Composer> {
    static COMPOSER: OnceLock<Option<Composer>> = OnceLock::new();
    COMPOSER
        .get_or_init(|| match Composer::new(ctx, VK_FORMAT_R8G8B8A8_UNORM, Output::Sdr) {
            Ok(c) => Some(c),
            Err(why) => {
                tracing::warn!(%why, "capture: no composer, nothing is captured");
                None
            }
        })
        .as_ref()
}

/// The texels at `texels` of the planes composed as presented, `extent` in size, read back as 4
/// RGBA8 bytes each, in order, to `done` on a thread of its own.
pub(crate) fn read_texels(
    planes: &[Plane<'_>],
    extent: VkExtent2D,
    texels: &[[u32; 2]],
    waits: &[(VkSemaphore, u64)],
    done: Box<dyn FnOnce(&[u8]) + Send>,
) -> Result<(), VkError> {
    let vk = backend::get().ok_or_else(|| VkError::Unsupported("no backend".into()))?;
    if planes.is_empty() || texels.is_empty() || extent.width == 0 || extent.height == 0 {
        return Err(VkError::InvalidArgument("nothing to read".into()));
    }
    if texels.iter().any(|&[x, y]| x >= extent.width || y >= extent.height) {
        return Err(VkError::InvalidArgument("a texel outside the frame".into()));
    }
    let copies = texel_copies(texels);
    compose_and_copy(vk.ctx, planes, extent, &copies, texels.len() as u64 * 4, waits, done)
}

/// One 1x1 copy per texel, packed 4 bytes apart in the buffer.
fn texel_copies(texels: &[[u32; 2]]) -> Vec<VkBufferImageCopy2> {
    texels
        .iter()
        .enumerate()
        .map(|(i, &[x, y])| VkBufferImageCopy2 {
            imageOffset: VkOffset3D { x: x as i32, y: y as i32, z: 0 },
            ..VkBufferImageCopy2::packed(
                i as u64 * 4, VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0), [1, 1, 1],
            )
        })
        .collect()
}

fn capture(ctx: &'static VkContext, planes: &[Plane<'_>], extent: VkExtent2D, waits: &[(VkSemaphore, u64)], done: Done) -> Result<(), VkError> {
    let region = VkBufferImageCopy2::packed(
        0, VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0), [extent.width, extent.height, 1],
    );
    let bytes = u64::from(extent.width) * u64::from(extent.height) * 4;
    let (w, h) = (extent.width, extent.height);
    compose_and_copy(ctx, planes, extent, &[region], bytes, waits, Box::new(move |rgba: &[u8]| done(w, h, rgba)))
}

fn compose_and_copy(
    ctx: &'static VkContext,
    planes: &[Plane<'_>],
    extent: VkExtent2D,
    copies: &[VkBufferImageCopy2],
    bytes: u64,
    waits: &[(VkSemaphore, u64)],
    done: Box<dyn FnOnce(&[u8]) + Send>,
) -> Result<(), VkError> {
    let composer = composer(ctx).ok_or_else(|| VkError::InvalidArgument("no composer".into()))?;
    let canvas = crate::vk::compose::Grid::capture(ctx, extent)?;
    let buffer = ctx.create_buffer(
        bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        false,
    )?;
    let job = ctx.send_once(ctx.graphics_queue(), waits, &[], |cmd| {
        let layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        let (image, view) = canvas.target();
        composer.record_alone(cmd, planes, (image, view), extent, layout);
        unsafe {
            ctx.image_to_buffer(cmd, (image, layout), buffer.buffer, copies);
            ctx.order(
                cmd,
                (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
            );
        }
        Ok((canvas, buffer))
    })?;
    let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin capture", 0, move || {
        let start = Instant::now();
        let mut late = false;
        let waited = job.wait_for(100_000_000, || {
            late = start.elapsed() >= PATIENCE;
            crate::d3d12x::lost().is_none().then_some(if late { 1_000_000_000 } else { 100_000_000 })
        });
        match waited {
            Ok((_canvas, buffer)) if !late => {
                // SAFETY: the fence passed, so the copies into the mapped buffer of `bytes` bytes are done.
                done(unsafe { std::slice::from_raw_parts(buffer.mapped, bytes as usize) });
            }
            Ok(_) => {}
            Err(why) => tracing::warn!(%why, "capture: fence wait failed"),
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(%e, "capture: no thread to finish it");
    }
    Ok(())
}

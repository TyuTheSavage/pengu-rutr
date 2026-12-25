//! Plain layout: the level's rows of elements with no padding; block formats keep their blocks (BC1 8, BC3/BC7 16 bytes per 4x4 texels).
//! Blocks until the card copied the level: callers must hold no lane's submit lock and no [`super::send::Recorded`] whose ops show the texture.

use super::{HostTexture, HostTextures, Model, READ_BYTES, READ_WAITS, READS, Shown};
use crate::d3d12x::sync;
use crate::vk::VkError;
use crate::vk::ffi::*;
use crate::vk::image::{FormatInfo, NativeImageDesc};

pub use pengvin_core::gpu::streamed::{Plain, PlainLayout, ReadError};

/// The title stops at a refused read, so a lost card is reported before the error is only text. The waits report it
/// themselves, which leaves the submit.
fn card(error: VkError) -> ReadError {
    if matches!(error, VkError::Vulkan(_, VK_ERROR_DEVICE_LOST)) {
        crate::d3d12x::report_loss("VK_ERROR_DEVICE_LOST in vkQueueSubmit2");
    }
    ReadError::Card(error.to_string())
}

pub fn plain(
    desc: &NativeImageDesc,
    info: &FormatInfo,
    usage: VkFlags,
    first: u32,
    level: u32,
    slice: u32,
) -> Result<PlainLayout, ReadError> {
    let refuse = |why| {
        Err(ReadError::Format {
            dxgi: desc.dxgi_format,
            why,
        })
    };
    if info.is_depth_stencil() {
        return refuse("a depth or stencil format: a plain image per aspect, not one");
    }
    if desc.samples > VK_SAMPLE_COUNT_1_BIT {
        return refuse("multisampled");
    }
    if info.element_bytes == 0 || info.block_dim == 0 {
        return refuse("no element size");
    }
    if usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT == 0 {
        return refuse("the image is no transfer source");
    }
    let levels = desc.mip_levels.max(1);
    let Some(mip) = level.checked_sub(first).filter(|&m| m < levels) else {
        return Err(ReadError::NotHeld {
            level,
            first,
            levels,
        });
    };
    let slices = if desc.image_type == VK_IMAGE_TYPE_3D {
        1
    } else {
        desc.array_layers.max(1)
    };
    if slice >= slices {
        return Err(ReadError::NoSlice { slice, slices });
    }
    let (width, height, depth) = desc.mip_extent(mip);
    let (columns, rows, _) = desc.mip_element_extent(mip, info.block_dim);
    let row_pitch = u64::from(columns) * u64::from(info.element_bytes);
    let slice_pitch = row_pitch * u64::from(rows);
    Ok(PlainLayout {
        mip,
        slice,
        width,
        height,
        depth,
        element_bytes: info.element_bytes,
        block: info.block_dim,
        row_pitch,
        rows,
        slice_pitch,
        size: slice_pitch * u64::from(depth),
    })
}

fn refused() -> VkError {
    VkError::Unsupported("the card refused the texture's image".into())
}

impl HostTextures {
    pub fn read_shown(
        &self,
        model: &Model,
        handle: u64,
        level: u32,
        slice: u32,
    ) -> Result<Plain, ReadError> {
        let (_, texture) = model.shown(handle).ok_or(ReadError::NotShown { handle })?;
        self.read_level(&texture, level, slice)
    }

    pub fn read_level(
        &self,
        texture: &HostTexture,
        level: u32,
        slice: u32,
    ) -> Result<Plain, ReadError> {
        let image = texture.image().ok_or_else(|| card(refused()))?;
        let layout = plain(
            &image.desc,
            &image.format_info,
            image.effective_usage,
            texture.first(),
            level,
            slice,
        )?;
        if texture.shown() == Shown::Recorded {
            self.count(READ_WAITS, 1);
        }
        // Submitted is enough: the lanes' points below cover the submission (the show need not be
        // made, which waits for them too).
        if !matches!(self.wait_shown(texture), Shown::Submitted | Shown::Made) {
            return Err(ReadError::Unsent {
                texture: texture.id(),
            });
        }
        if self.title_lanes {
            let points = sync::lane_points().map_err(|r| card(VkError::Vulkan("lane points", r)))?;
            for (semaphore, value) in points {
                self.ctx
                    .wait_card(semaphore, value)
                    .map_err(|r| card(VkError::Vulkan("vkWaitSemaphores(lane)", r)))?;
            }
        }
        let bytes = self.copied(texture, &layout).map_err(card)?;
        self.count(READS, 1);
        self.count(READ_BYTES, layout.size);
        Ok(Plain { layout, bytes })
    }

    fn copied(&self, texture: &HostTexture, layout: &PlainLayout) -> Result<Vec<u8>, VkError> {
        let ctx = self.ctx;
        let image = texture.image().ok_or_else(refused)?;
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let buffer =
            ctx.create_buffer(layout.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false)?;
        if buffer.mapped.is_null() {
            return Err(VkError::Unsupported("a readback buffer not mapped".into()));
        }
        let region = VkBufferImageCopy2::packed(
            0,
            VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, layout.mip, layout.slice),
            [layout.width, layout.height, layout.depth],
        );
        let done = ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            unsafe {
                ctx.order(
                    cmd,
                    (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
                    (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
                )
            }
            // A texture's images stay in the general layout once a submission gave it one
            // (`send`), and a texture whose show is submitted was given it.
            // SAFETY: the image is live (the caller holds its texture) and the buffer is ours.
            unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_GENERAL), buffer.buffer, &[region]) };
            unsafe {
                ctx.order(
                    cmd,
                    (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                    (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
                )
            }
            Ok(())
        });
        let bytes = done.map(|()| {
            // SAFETY: the mapped buffer of `layout.size` bytes, written by the copy the card has
            // finished (`submit_one_shot` waits for it).
            unsafe { std::slice::from_raw_parts(buffer.mapped, layout.size as usize) }.to_vec()
        });
        bytes
    }
}

use crate::d3d12x::backend::{
    NativeImageHandle, VK_IMAGE_ASPECT_COLOR_BIT, VkBufferImageCopy2, VkExtent3D, VkImageCopy2,
    VkImageSubresourceLayers, VkOffset3D,
};
use crate::d3d12x::{backend, sync};
use crate::vk::ffi::{VK_FORMAT_A8_UNORM_KHR, VK_FORMAT_R8_UNORM};
use crate::vk::{NativeImage, VkBufferAlloc};
use std::{
    ptr,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

static STAGED_COPIES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn staged_count() -> u64 {
    STAGED_COPIES.load(Ordering::Relaxed)
}

pub(crate) fn per_frame(delta_copies: u64, delta_frames: u64) -> f64 {
    if delta_frames == 0 {
        0.0
    } else {
        delta_copies as f64 / delta_frames as f64
    }
}

pub(crate) struct Copy {
    _keep: [Arc<dyn Send + Sync>; 2],
    regions: Regions,
    src_handle: NativeImageHandle,
    dst_handle: NativeImageHandle,
}

pub(crate) struct Recorded {
    pub cmd: backend::VkCommandBuffer,
    pool: backend::VkCommandPool,
    _buffer: VkBufferAlloc,
    _copy: Arc<Copy>,
}

impl Drop for Recorded {
    fn drop(&mut self) {
        if let Some(vk) = backend::get() {
            vk.destroy_command_pool(self.pool);
        }
    }
}

pub(super) fn invalid() {
    tracing::error!("an A8 texture copy outside its images is not recorded");
}

impl Copy {
    pub(super) fn new(
        src: Arc<NativeImage>,
        dst: Arc<NativeImage>,
        regions: Regions,
        src_handle: NativeImageHandle,
        dst_handle: NativeImageHandle,
    ) -> Self {
        Self {
            _keep: [src, dst],
            regions,
            src_handle,
            dst_handle,
        }
    }

    pub(crate) fn record(self: &Arc<Self>, lane: usize) -> Result<Recorded, backend::VkResult> {
        let Some(vk) = backend::get() else {
            return Err(-3);
        };
        let family = vk.lane_family(lane);
        let recorded = self.record_inner(vk, family).ok_or_else(|| {
            tracing::error!(
                lane,
                "no scratch buffer or submission command buffer for an A8 texture copy"
            );
            -2
        })?;
        STAGED_COPIES.fetch_add(1, Ordering::Relaxed);
        Ok(recorded)
    }

    fn record_inner(self: &Arc<Self>, vk: &backend::VkBackend, family: u32) -> Option<Recorded> {
        use backend::*;
        let alloc = vk
            .ctx
            .create_buffer(
                self.regions.bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false,
            )
            .ok()?;
        let buffer = alloc.buffer;
        let pool = vk.create_family_pool(family)?;
        let mut recorded = Recorded { cmd: 0, pool, _buffer: alloc, _copy: Arc::clone(self) };
        let cmd = vk.allocate_command_buffer(pool, false)?;
        if !vk.begin_command_buffer(cmd) {
            return None;
        }
        sync::memory_barrier(cmd);
        let scratch = VkBufferMemoryBarrier2 {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            pNext: ptr::null(),
            srcStageMask: VK_PIPELINE_STAGE_2_COPY_BIT,
            srcAccessMask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dstStageMask: VK_PIPELINE_STAGE_2_COPY_BIT,
            dstAccessMask: VK_ACCESS_2_TRANSFER_READ_BIT,
            srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
            buffer,
            offset: 0,
            size: self.regions.bytes,
        };
        unsafe {
            vk.ctx.image_to_buffer(cmd, (self.src_handle.image, VK_IMAGE_LAYOUT_GENERAL), buffer, &self.regions.from);
            vk.ctx.barriers(cmd, &[], &[scratch], &[]);
            vk.ctx.buffer_to_image(cmd, buffer, (self.dst_handle.image, VK_IMAGE_LAYOUT_GENERAL), &self.regions.into);
        }
        sync::memory_barrier(cmd);
        if !vk.end_command_buffer(cmd) {
            return None;
        }
        recorded.cmd = cmd;
        Some(recorded)
    }
}

pub(super) fn needs_staging(
    src_dxgi: u32,
    dst_dxgi: u32,
    src: NativeImageHandle,
    dst: NativeImageHandle,
) -> bool {
    src_dxgi == 65
        && dst_dxgi == 65
        && matches!(
            (src.format, dst.format),
            (VK_FORMAT_A8_UNORM_KHR, VK_FORMAT_R8_UNORM)
                | (VK_FORMAT_R8_UNORM, VK_FORMAT_A8_UNORM_KHR)
        )
}

pub(super) struct Regions {
    pub bytes: u64,
    pub from: Vec<VkBufferImageCopy2>,
    pub into: Vec<VkBufferImageCopy2>,
}

fn mip_size(base: u32, level: u32) -> u32 {
    base.checked_shr(level).unwrap_or(0).max(1)
}

fn fits(
    image: NativeImageHandle,
    layers: VkImageSubresourceLayers,
    offset: VkOffset3D,
    extent: VkExtent3D,
) -> bool {
    if layers.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT
        || layers.mipLevel >= image.mip_levels
        || layers.layerCount == 0
        || layers
            .baseArrayLayer
            .checked_add(layers.layerCount)
            .is_none_or(|end| end > image.array_layers)
    {
        return false;
    }
    if image.dimension == 4 {
        if layers.baseArrayLayer != 0 || layers.layerCount != 1 {
            return false;
        }
    } else if offset.z != 0 || extent.depth != 1 {
        return false;
    }
    let mip = |base: u32| mip_size(base, layers.mipLevel);
    let axis = |at: i32, count: u32, limit: u32| {
        count != 0
            && u32::try_from(at)
                .ok()
                .and_then(|at| at.checked_add(count))
                .is_some_and(|end| end <= limit)
    };
    axis(offset.x, extent.width, mip(image.width))
        && axis(offset.y, extent.height, mip(image.height))
        && axis(offset.z, extent.depth, mip(image.depth))
}

pub(super) fn pack(
    src: NativeImageHandle,
    dst: NativeImageHandle,
    copies: &[VkImageCopy2],
) -> Option<Regions> {
    if src.samples != 1 || dst.samples != 1 || copies.is_empty() {
        return None;
    }
    let mut packed = Regions {
        bytes: 0,
        from: Vec::with_capacity(copies.len()),
        into: Vec::with_capacity(copies.len()),
    };
    for copy in copies {
        let extent = copy.extent;
        let layers = copy.srcSubresource.layerCount;
        if layers != copy.dstSubresource.layerCount
            || !fits(src, copy.srcSubresource, copy.srcOffset, extent)
            || !fits(dst, copy.dstSubresource, copy.dstOffset, extent)
        {
            return None;
        }
        let buffer_offset = packed.bytes.checked_add(3)? & !3;
        let bytes = [extent.width, extent.height, extent.depth, layers]
            .into_iter()
            .try_fold(1u64, |bytes, n| bytes.checked_mul(u64::from(n)))?;
        let region = |image, offset| VkBufferImageCopy2 {
            imageOffset: offset,
            ..VkBufferImageCopy2::packed(buffer_offset, image, [extent.width, extent.height, extent.depth])
        };
        packed.from.push(region(copy.srcSubresource, copy.srcOffset));
        packed.into.push(region(copy.dstSubresource, copy.dstOffset));
        packed.bytes = buffer_offset.checked_add(bytes)?;
    }
    Some(packed)
}

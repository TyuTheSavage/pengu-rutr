use super::{VkContext, VkQueueHandle, VkError, ffi::*};
use smallvec::SmallVec;
use std::mem::ManuallyDrop;
use std::ptr::null;

impl VkMemoryBarrier2 {
    pub const fn between(src: (VkFlags64, VkFlags64), dst: (VkFlags64, VkFlags64)) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            pNext: null(),
            srcStageMask: src.0,
            srcAccessMask: src.1,
            dstStageMask: dst.0,
            dstAccessMask: dst.1,
        }
    }
}

impl VkImageMemoryBarrier2 {
    pub fn transition(
        image: VkImage,
        subresource_range: VkImageSubresourceRange,
        src: (VkImageLayout, VkFlags64, VkFlags64),
        dst: (VkImageLayout, VkFlags64, VkFlags64),
    ) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            pNext: null(),
            srcStageMask: src.1,
            srcAccessMask: src.2,
            dstStageMask: dst.1,
            dstAccessMask: dst.2,
            oldLayout: src.0,
            newLayout: dst.0,
            srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresourceRange: subresource_range,
        }
    }
}

impl VkImageSubresourceRange {
    pub const fn whole(aspect: VkFlags, mips: u32, layers: u32) -> Self {
        Self {
            aspectMask: aspect,
            baseMipLevel: 0,
            levelCount: mips,
            baseArrayLayer: 0,
            layerCount: layers,
        }
    }
}

impl VkImageSubresourceLayers {
    pub const fn single(aspect: VkFlags, mip: u32, layer: u32) -> Self {
        Self {
            aspectMask: aspect,
            mipLevel: mip,
            baseArrayLayer: layer,
            layerCount: 1,
        }
    }
}

impl VkBufferImageCopy2 {
    pub fn packed(offset: u64, layers: VkImageSubresourceLayers, [width, height, depth]: [u32; 3]) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            pNext: None,
            bufferOffset: offset,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: layers,
            imageOffset: VkOffset3D::default(),
            imageExtent: VkExtent3D { width, height, depth },
        }
    }
}

impl VkImageCopy2 {
    pub fn whole(
        src: VkImageSubresourceLayers,
        dst: VkImageSubresourceLayers,
        [width, height, depth]: [u32; 3],
    ) -> Self {
        Self::region((src, VkOffset3D::default()), (dst, VkOffset3D::default()), VkExtent3D { width, height, depth })
    }

    pub fn region(
        (src, from): (VkImageSubresourceLayers, VkOffset3D),
        (dst, to): (VkImageSubresourceLayers, VkOffset3D),
        extent: VkExtent3D,
    ) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            pNext: null(),
            srcSubresource: src,
            srcOffset: from,
            dstSubresource: dst,
            dstOffset: to,
            extent,
        }
    }
}

impl VkContext {
    #[inline]
    pub fn compute_to_host(&self, cmd: VkCommandBuffer) {
        self.to_host(cmd, (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
    }

    pub fn copy_to_host(&self, cmd: VkCommandBuffer) {
        self.to_host(cmd, (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    }

    fn to_host(&self, cmd: VkCommandBuffer, src: (VkFlags64, VkFlags64)) {
        unsafe { self.order(cmd, src, (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT)) };
    }

    pub unsafe fn order(&self, cmd: VkCommandBuffer, src: (VkFlags64, VkFlags64), dst: (VkFlags64, VkFlags64)) {
        let memory = VkMemoryBarrier2::between(src, dst);
        unsafe { self.barriers(cmd, &[memory], &[], &[]) };
    }

    #[inline]
    pub unsafe fn copy_image(
        &self,
        cmd: VkCommandBuffer,
        (src, from): (VkImage, VkImageLayout),
        (dst, to): (VkImage, VkImageLayout),
        regions: &[VkImageCopy2],
    ) {
        let info = VkCopyImageInfo2 {
            sType: VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
            pNext: null(),
            srcImage: src,
            srcImageLayout: from,
            dstImage: dst,
            dstImageLayout: to,
            regionCount: regions.len() as u32,
            pRegions: regions.as_ptr(),
        };
        unsafe { (self.dev.cmd_copy_image2)(cmd, &info) };
    }

    #[inline]
    pub unsafe fn blit_image(
        &self,
        cmd: VkCommandBuffer,
        (src, from): (VkImage, VkImageLayout),
        (dst, to): (VkImage, VkImageLayout),
        region: &VkImageBlit2,
        filter: u32,
    ) {
        let info = VkBlitImageInfo2 {
            sType: VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            pNext: null(),
            srcImage: src,
            srcImageLayout: from,
            dstImage: dst,
            dstImageLayout: to,
            regionCount: 1,
            pRegions: region,
            filter,
        };
        unsafe { (self.dev.cmd_blit_image2)(cmd, &info) };
    }

    #[inline]
    pub unsafe fn barriers(
        &self,
        cmd: VkCommandBuffer,
        memory: &[VkMemoryBarrier2],
        buffers: &[VkBufferMemoryBarrier2],
        images: &[VkImageMemoryBarrier2],
    ) {
        let info = VkDependencyInfo {
            sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: null(),
            dependencyFlags: 0,
            memoryBarrierCount: memory.len() as u32,
            pMemoryBarriers: memory.as_ptr(),
            bufferMemoryBarrierCount: buffers.len() as u32,
            pBufferMemoryBarriers: buffers.as_ptr(),
            imageMemoryBarrierCount: images.len() as u32,
            pImageMemoryBarriers: images.as_ptr(),
        };
        unsafe { (self.dev.cmd_pipeline_barrier2)(cmd, &info) };
    }

    #[inline]
    pub unsafe fn image_to_buffer(
        &self,
        cmd: VkCommandBuffer,
        (image, layout): (VkImage, VkImageLayout),
        buffer: VkBuffer,
        regions: &[VkBufferImageCopy2],
    ) {
        let info = VkCopyImageToBufferInfo2 {
            sType: VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            pNext: null(),
            srcImage: image,
            srcImageLayout: layout,
            dstBuffer: buffer,
            regionCount: regions.len() as u32,
            pRegions: regions.as_ptr(),
        };
        unsafe { (self.dev.cmd_copy_image_to_buffer2)(cmd, &info) };
    }

    #[inline]
    pub unsafe fn buffer_to_image(
        &self,
        cmd: VkCommandBuffer,
        buffer: VkBuffer,
        (image, layout): (VkImage, VkImageLayout),
        regions: &[VkBufferImageCopy2],
    ) {
        let info = VkCopyBufferToImageInfo2 {
            sType: VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            pNext: null(),
            srcBuffer: buffer,
            dstImage: image,
            dstImageLayout: layout,
            regionCount: regions.len() as u32,
            pRegions: regions.as_ptr(),
        };
        unsafe { (self.dev.cmd_copy_buffer_to_image2)(cmd, &info) };
    }
}

#[derive(Default)]
pub struct SubmitBatch {
    pub waits: SmallVec<[VkSemaphoreSubmitInfo; 4]>,
    pub cmds: SmallVec<[VkCommandBufferSubmitInfo; 4]>,
    pub signals: SmallVec<[VkSemaphoreSubmitInfo; 2]>,
}

#[derive(Clone, Copy, Default)]
pub struct Submission<'a> {
    pub waits: &'a [VkSemaphoreSubmitInfo],
    pub cmds: &'a [VkCommandBufferSubmitInfo],
    pub signals: &'a [VkSemaphoreSubmitInfo],
}

impl VkSemaphoreSubmitInfo {
    pub fn point(semaphore: VkSemaphore, value: u64) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: null(),
            semaphore,
            value,
            stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            deviceIndex: 0,
        }
    }
}

impl VkCommandBufferSubmitInfo {
    pub fn command(command_buffer: VkCommandBuffer) -> Self {
        Self {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: null(),
            commandBuffer: command_buffer,
            deviceMask: 0,
        }
    }
}

impl SubmitBatch {
    pub fn new(
        cmds: &[VkCommandBuffer],
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        card_waits: &[(VkSemaphore, u64)],
    ) -> Self {
        let point = |&(s, v)| VkSemaphoreSubmitInfo::point(s, v);
        Self {
            waits: waits.iter().map(super::labels::wait).chain(card_waits.iter().map(point)).collect(),
            cmds: cmds.iter().copied().map(VkCommandBufferSubmitInfo::command).collect(),
            signals: signals.iter().map(point).collect(),
        }
    }

    pub fn view(&self) -> Submission<'_> {
        Submission { waits: &self.waits, cmds: &self.cmds, signals: &self.signals }
    }
}

impl Submission<'_> {
    pub(super) fn raw(&self) -> VkSubmitInfo2 {
        VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: null(),
            flags: 0,
            waitSemaphoreInfoCount: self.waits.len() as u32,
            pWaitSemaphoreInfos: self.waits.as_ptr(),
            commandBufferInfoCount: self.cmds.len() as u32,
            pCommandBufferInfos: self.cmds.as_ptr(),
            signalSemaphoreInfoCount: self.signals.len() as u32,
            pSignalSemaphoreInfos: self.signals.as_ptr(),
        }
    }
}

impl VkQueueHandle {
    pub(super) fn issue(
        ctx: &VkContext,
        queue: &pengvin_probe::MutexGuard<'_, VkQueue>,
        submits: &[Submission<'_>],
        fence: VkFence,
        signal: Option<(VkSemaphore, u64)>,
    ) -> VkResult {
        let mut raw: SmallVec<[_; 4]> = submits.iter().map(Submission::raw).collect();
        let mut signals;
        if let Some((semaphore, value)) = signal {
            let index = submits.iter().rposition(|s| !s.cmds.is_empty()).unwrap();
            let last = submits[index];
            signals = SmallVec::<[_; 4]>::from_slice(last.signals);
            signals.push(VkSemaphoreSubmitInfo::point(semaphore, value));
            raw[index] = Submission { signals: &signals, ..last }.raw();
        }
        super::sent::note(**queue, submits);
        let frame = super::reflex::submission();
        if let Some(frame) = &frame {
            raw.iter_mut().for_each(|submit| submit.pNext = std::ptr::from_ref(frame).cast());
        }
        super::sent::submit(|| ctx.queue_by_handle(**queue), submits, signal, "submit", || {
            let send = |batch: &[VkSubmitInfo2], fence| {
                super::stalls::timed(super::stalls::Call::Submit, || unsafe { (ctx.dev.queue_submit2)(**queue, batch.len() as u32, batch.as_ptr(), fence) })
            };
            // Only while frames are generated: without them there is no pair to even out.
            let cuts = ctx.driver_id == VK_DRIVER_ID_MESA_RADV
                && !raw.is_empty()
                && super::dlssg::frame_catch_up()
                && super::dlssg::serving()
                && ctx.queue_by_handle(**queue).is_some_and(|q| ctx.is_graphics_queue(q.family(), q.index()));
            let Some(backlog) = cuts.then(|| ctx.backlog()).flatten() else { return send(&raw, fence) };
            let lock = || backlog.lock().unwrap_or_else(|e| e.into_inner());
            // Not held during the calls: the pacing thread looks at it at each present.
            let (plan, done) = lock().plan(ctx, &raw);
            let last = raw.last_mut().unwrap();
            // SAFETY: the infos of a submission just made from slices that are still borrowed.
            let own = unsafe { std::slice::from_raw_parts(last.pSignalSemaphoreInfos, last.signalSemaphoreInfoCount as usize) };
            let mut signals = SmallVec::<[_; 4]>::from_slice(own);
            signals.push(done);
            last.signalSemaphoreInfoCount = signals.len() as u32;
            last.pSignalSemaphoreInfos = signals.as_ptr();
            let began = std::time::Instant::now();
            if plan.cuts() {
                // A call each: the driver joins the submissions of one call. The caller holds the queue throughout.
                let all = plan.apply(&raw);
                for (k, piece) in all.iter().enumerate() {
                    let sent = send(std::slice::from_ref(piece), if k + 1 == all.len() { fence } else { VK_NULL_HANDLE });
                    if sent != VK_SUCCESS {
                        return sent;
                    }
                }
            } else {
                let sent = send(&raw, fence);
                if sent != VK_SUCCESS {
                    return sent;
                }
            }
            lock().sent(&plan, began.elapsed());
            VK_SUCCESS
        })
    }

    pub(super) fn submit_copy(
        &self,
        send: PFN_vkQueueSubmit2,
        cmd: VkCommandBuffer,
        waits: &[(VkSemaphore, u64)],
        done: (VkSemaphore, u64),
    ) -> Result<(), VkResult> {
        let waits: SmallVec<[_; 8]> = waits.iter().map(|&(s, v)| VkSemaphoreSubmitInfo::point(s, v)).collect();
        let batch = Submission {
            waits: &waits,
            cmds: &[VkCommandBufferSubmitInfo::command(cmd)],
            signals: &[VkSemaphoreSubmitInfo::point(done.0, done.1)],
        };
        let queue = self.lock();
        let sent = super::sent::submit(|| Some(self), &[batch], None, "copy", || unsafe {
            send(*queue, 1, &batch.raw(), VK_NULL_HANDLE)
        });
        if sent != VK_SUCCESS {
            return Err(sent);
        }
        super::probe::submitted_batches(*queue, self.family(), self.index(), &[batch]);
        Ok(())
    }
}

pub(crate) struct Timestamps {
    pub(crate) ctx: &'static VkContext,
    pub(crate) raw: VkQueryPool,
    count: u32,
}

impl Timestamps {
    pub(crate) fn new(ctx: &'static VkContext, count: u32) -> Result<Self, VkError> {
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_TIMESTAMP,
            queryCount: count,
            pipelineStatistics: 0,
        };
        let raw = VkError::output("vkCreateQueryPool(timestamp)", |out| unsafe {
            (ctx.dev.create_query_pool)(ctx.device, &info, null(), out)
        })?;
        Ok(Self { ctx, raw, count })
    }

    pub(crate) fn reset(&mut self, reset: PFN_vkResetQueryPool) {
        unsafe { reset(self.ctx.device, self.raw, 0, self.count) };
    }

    pub(crate) fn read(&self, first: u32, stamps: &mut [u64], flags: VkFlags) -> VkResult {
        assert!(first <= self.count && stamps.len() <= (self.count - first) as usize);
        unsafe {
            (self.ctx.dev.get_query_pool_results)(
                self.ctx.device, self.raw, first, stamps.len() as u32, size_of_val(stamps),
                stamps.as_mut_ptr().cast(), size_of::<u64>() as u64, VK_QUERY_RESULT_64_BIT | flags,
            )
        }
    }
}

impl Drop for Timestamps {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_query_pool)(self.ctx.device, self.raw, null()) };
    }
}

pub(super) struct CommandPool<'a> {
    ctx: &'a VkContext,
    raw: VkCommandPool,
}

impl Drop for CommandPool<'_> {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_command_pool)(self.ctx.device, self.raw, null()) };
    }
}

pub(super) struct Fence<'a> {
    pub(super) ctx: &'a VkContext,
    pub raw: VkFence,
}

impl Drop for Fence<'_> {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_fence)(self.ctx.device, self.raw, null()) };
    }
}

impl VkContext {
    pub(super) fn fence(&self) -> Result<Fence<'_>, VkError> {
        let info = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: null(), flags: 0 };
        let raw = VkError::output("vkCreateFence", |out| unsafe {
            (self.dev.create_fence)(self.device, &info, null(), out)
        })?;
        Ok(Fence { ctx: self, raw })
    }

    pub(super) fn commands<const N: usize>(
        &self, queue: &VkQueueHandle, flags: VkFlags,
    ) -> Result<(CommandPool<'_>, [VkCommandBuffer; N]), VkError> {
        let pool_info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: null(),
            flags,
            queueFamilyIndex: queue.family(),
        };
        let raw = VkError::output("vkCreateCommandPool", |out| unsafe {
            (self.dev.create_command_pool)(self.device, &pool_info, null(), out)
        })?;
        let pool = CommandPool { ctx: self, raw };
        let alloc = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: null(),
            commandPool: raw,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: N as u32,
        };
        let mut cmds = [0; N];
        VkError::check("vkAllocateCommandBuffers", unsafe {
            (self.dev.allocate_command_buffers)(self.device, &alloc, cmds.as_mut_ptr())
        })?;
        Ok((pool, cmds))
    }

    pub fn begin_commands(&self, cmd: VkCommandBuffer, flags: VkFlags) -> Result<(), VkError> {
        let info = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: null(),
            flags: usage(flags),
            pInheritanceInfo: null(),
        };
        VkError::check("vkBeginCommandBuffer", unsafe { (self.dev.begin_command_buffer)(cmd, &info) })
    }
}

pengvin_core::switch!(PLAIN_COMMANDS = "dev.gpu.plain_commands", Nvidia, Live,
    "Our own command buffers begin as ones that may be sent again, which the driver leaves out of the analysis one of its threads spins on.");

pub(crate) fn usage(flags: VkFlags) -> VkFlags {
    if PLAIN_COMMANDS.on() { flags | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT } else { flags }
}

struct Recording<'a> {
    pool: CommandPool<'a>,
    cmd: VkCommandBuffer,
    fence: Fence<'a>,
}

#[must_use]
pub struct Submitted<'a, T>(ManuallyDrop<(Recording<'a>, T)>);

impl<T> Submitted<'_, T> {
    fn complete(self, result: Result<(), VkError>) -> Result<T, VkError> {
        match result {
            Ok(()) => Ok(ManuallyDrop::into_inner(self.0).1),
            Err(why) => {
                if matches!(why, VkError::Vulkan(_, VK_ERROR_DEVICE_LOST)) {
                    drop(ManuallyDrop::into_inner(self.0));
                }
                Err(why)
            }
        }
    }

    pub fn wait(self) -> Result<T, VkError> {
        let (cmd, _) = &*self.0;
        let result = cmd.pool.ctx.wait_fence(cmd.fence.raw);
        self.complete(result)
    }

    pub fn wait_for(self, mut ns: u64, mut retry: impl FnMut() -> Option<u64>) -> Result<T, VkError> {
        let (cmd, _) = &*self.0;
        let ctx = cmd.pool.ctx;
        loop {
            let result = unsafe { (ctx.dev.wait_for_fences)(ctx.device, 1, &cmd.fence.raw, VK_TRUE, ns) };
            if result == VK_TIMEOUT && let Some(next) = retry() {
                ns = next;
                continue;
            }
            return self.complete(VkError::check("vkWaitForFences", result));
        }
    }
}

impl<'a> Recording<'a> {
    fn record<T>(
        ctx: &'a VkContext,
        queue: &VkQueueHandle,
        record: impl FnOnce(VkCommandBuffer) -> Result<T, VkError>,
    ) -> Result<(Self, T), VkError> {
        let (pool, [cmd]) = ctx.commands(queue, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT)?;
        ctx.begin_commands(cmd, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)?;
        let held = record(cmd)?;
        VkError::check("vkEndCommandBuffer", unsafe { (ctx.dev.end_command_buffer)(cmd) })?;
        Ok((Self { pool, cmd, fence: ctx.fence()? }, held))
    }

    fn send<T>(
        self,
        queue: &VkQueueHandle,
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        held: T,
    ) -> Result<Submitted<'a, T>, VkError> {
        let batch = SubmitBatch::new(&[self.cmd], waits, signals, &[]);
        queue.submit2(self.pool.ctx, batch.view(), self.fence.raw)?;
        Ok(Submitted(ManuallyDrop::new((self, held))))
    }
}

impl VkContext {
    pub fn send_once<T>(
        &self,
        queue: &VkQueueHandle,
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        record: impl FnOnce(VkCommandBuffer) -> Result<T, VkError>,
    ) -> Result<Submitted<'_, T>, VkError> {
        let (task, held) = Recording::record(self, queue, record)?;
        task.send(queue, waits, signals, held)
    }

    pub fn submit_one_shot<T>(
        &self,
        queue: &VkQueueHandle,
        record: impl FnOnce(VkCommandBuffer) -> Result<T, VkError>,
    ) -> Result<T, VkError> {
        let (task, held) = Recording::record(self, queue, record)?;
        self.with_title_submission(|_, waits| task.send(queue, waits, &[], held)?.wait())
    }
}

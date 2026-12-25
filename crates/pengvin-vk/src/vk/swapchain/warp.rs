use super::*;
use crate::vk::{compose::warp::Warp, dlssg, shown};
use std::time::{Duration, Instant};

pub(super) struct Refresh {
    slot: FrameSlot,
    _pool: CommandPool<'static>,
    period: Duration,
    deadline: Option<Instant>,
}

impl Refresh {
    pub(super) fn new(
        ctx: &'static VkContext,
        chain: &Chain,
        mode: u32,
        timing: bool,
    ) -> Option<Self> {
        if !matches!(mode, VK_PRESENT_MODE_MAILBOX_KHR | VK_PRESENT_MODE_IMMEDIATE_KHR) {
            return None;
        }
        let period = timing
            .then(|| shown::refresh_period(&shown::presenting(), ctx, chain.raw))
            .flatten()
            .or_else(|| {
                let hz = crate::pacing::policy().fixed_refresh_hz().or_else(|| {
                    let screens = pengvin_linux::drm::connected_connectors();
                    let [screen] = screens.as_slice() else { return None };
                    screen.refresh_hz
                })?;
                (hz > 0).then(|| Duration::from_secs_f64(1.0 / f64::from(hz)))
            })?;
        if !(Duration::from_millis(1)..=Duration::from_millis(33)).contains(&period) {
            return None;
        }
        let (pool, [cmd]) = ctx
            .commands(ctx.graphics_queue(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT)
            .ok()?;
        Some(Self { slot: FrameSlot::new(ctx, cmd).ok()?, _pool: pool, period, deadline: None })
    }

    fn present(
        &mut self,
        ctx: &'static VkContext,
        chain: &Chain,
        images: &[Backbuffer],
        composer: &Composer,
        warp: &mut Warp,
        delta: [f32; 2],
    ) -> Result<(), VkError> {
        let slot = &mut self.slot;
        let fence = slot.fence.raw;
        if slot.pending.is_some() && !ctx.wait_fence_for(fence, 0)? {
            return Ok(());
        }
        let Some(_guard) = shown::try_presenting() else { return Ok(()) };
        let graphics = ctx.graphics_queue();
        let Some(queue) = graphics.try_lock() else { return Ok(()) };
        let mut index = 0;
        let acquire = unsafe {
            (ctx.dev.acquire_next_image_khr.unwrap())(
                ctx.device,
                chain.raw,
                0,
                slot.acquired,
                VK_NULL_HANDLE,
                &mut index,
            )
        };
        match acquire {
            VK_TIMEOUT | VK_NOT_READY => return Ok(()),
            VK_SUCCESS | VK_SUBOPTIMAL_KHR => {}
            result => return Err(VkError::Vulkan("vkAcquireNextImageKHR(warp)", result)),
        }
        let target = &images[index as usize];
        let cmd = slot.cmd;
        VkError::check("vkResetCommandBuffer(warp)", unsafe {
            (ctx.dev.reset_command_buffer)(cmd, 0)
        })?;
        ctx.begin_commands(cmd, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)?;
        warp.draw(composer, cmd, (target.image, target.view), delta);
        VkError::check("vkEndCommandBuffer(warp)", unsafe { (ctx.dev.end_command_buffer)(cmd) })?;
        let mut batch =
            crate::vk::SubmitBatch::new(&[cmd], &[(slot.acquired, 0)], &[(target.done, 0)], &[]);
        batch.waits[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkError::check("vkResetFences(warp)", unsafe {
            (ctx.dev.reset_fences)(ctx.device, 1, &fence)
        })?;
        VkError::check(
            "vkQueueSubmit2(warp)",
            graphics.deliver(ctx, &queue, &[batch.view()], fence, None),
        )?;
        slot.pending = Some(Vec::new());
        slot.depth = warp.depth();
        let present = VkPresentInfoKHR {
            sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            pNext: std::ptr::null(),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &target.done,
            swapchainCount: 1,
            pSwapchains: &chain.raw,
            pImageIndices: &index,
            pResults: std::ptr::null_mut(),
        };
        let result = unsafe { (ctx.dev.queue_present_khr.unwrap())(*queue, &present) };
        VkError::check("vkQueuePresentKHR(warp)", result)
    }
}

impl SwapchainPresenter {
    pub fn start_refreshes(&mut self) -> Option<Instant> {
        let active = self.active.as_mut()?;
        active.warp.as_ref()?.ready()?;
        let refresh = active.refresh.as_mut()?;
        let next = Instant::now() + refresh.period;
        refresh.deadline = Some(next);
        Some(next)
    }

    pub fn refresh_camera(&mut self) -> Option<Instant> {
        if self.needs_recreate
            || self.seen_resize_gen != LIVE_RESIZE_GEN.load(Ordering::Acquire)
            || !dlssg::warp_enabled()
            || pengvin_win32::psm::ending()
        {
            return None;
        }
        let active = self.active.as_mut()?;
        let warp = active.warp.as_mut()?;
        let refresh = active.refresh.as_mut()?;
        let due = refresh.deadline?;
        let now = Instant::now();
        if due > now {
            return Some(due);
        }
        let delta = warp.latest()?;
        refresh.deadline = Some(if due + refresh.period > now {
            due + refresh.period
        } else {
            now + refresh.period
        });
        let last = &self.frames[(self.frame_index + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT];
        if let Some(delta) = delta
            && last.pending.is_some()
            && self.ctx.wait_fence_for(last.fence.raw, 0).ok()?
            && let Err(why) = refresh.present(
                self.ctx,
                &active.chain,
                &active.images,
                &active.composer,
                warp,
                delta,
            )
        {
            if matches!(why, VkError::Vulkan(_, VK_ERROR_DEVICE_LOST)) {
                crate::console_side::report_failure("VK_ERROR_DEVICE_LOST during Frame Warp", true);
            }
            tracing::warn!(%why, "Frame Warp: refreshing the surface");
            self.needs_recreate = true;
            return None;
        }
        refresh.deadline
    }
}

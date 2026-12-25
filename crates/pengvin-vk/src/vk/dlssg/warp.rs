use super::*;
use pengvin_win32::look::Origin;

pub(super) static RECORDING: AtomicBool = AtomicBool::new(false);
pub(super) static DEPTH: Mutex<Ring<OwnImage, (Prepare, Origin)>> = Mutex::new(Ring::new());

pub(in crate::vk) struct WarpInput {
    pub depth: Arc<OwnImage>,
    pub values: Prepare,
    pub origin: Origin,
    pub ready: (VkSemaphore, u64),
}

pub(in crate::vk) fn warp_enabled() -> bool {
    pengvin_win32::look::enabled() && !super::super::dlssnr::enabled()
}

pub(super) fn prepare_warp(
    cmd: VkCommandBuffer,
    depth: &crate::upscaler::Image,
    values: Prepare,
    origin: Option<Origin>,
) {
    let Some(origin) = origin else { return };
    let Some(ctx) = crate::console_side::made_context() else { return };
    let Some((format, aspect)) = input_format(&depth.description) else { return };
    let turn = crate::console_side::turn(cmd);
    let size = values.render;
    if turn == 0
        || values.reset
        || size.contains(&0)
        || size[0] > depth.description[2]
        || size[1] > depth.description[3]
    {
        return;
    }
    let mut ring = lock(&DEPTH);
    let image = ring.prepare(
        crate::frame::current(),
        (values, origin),
        |copy| copy.fits(size, format),
        || {
            OwnImage::new(
                ctx,
                size,
                format,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                aspect,
                "frame warp depth",
            )
        },
        drop,
    );
    let image = match image {
        Ok(image) => image,
        Err(why) => {
            once!(warn, %why, "Frame Warp: unable to retain depth");
            return;
        }
    };
    ring.frames.last_mut().unwrap().producer = Some((cmd, turn));
    RECORDING.store(true, Ordering::Release);
    drop(ring);
    crate::console_side::hold(cmd, Arc::clone(&image));
    let dst = (
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
    );
    let read = (
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    );
    let discard = (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    let transition =
        |from, to| VkImageMemoryBarrier2::transition(image.image, image.range(), from, to);
    let layers = VkImageSubresourceLayers::single(aspect, 0, 0);
    let region = VkImageCopy2::whole(layers, layers, [size[0], size[1], 1]);
    let before = VkMemoryBarrier2::between(
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
        (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
    );
    let after = VkMemoryBarrier2::between(
        (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
    );
    unsafe {
        ctx.barriers(cmd, &[before], &[], &[transition(discard, dst)]);
        ctx.copy_image(
            cmd,
            (depth.image, VK_IMAGE_LAYOUT_GENERAL),
            (image.image, dst.0),
            &[region],
        );
        ctx.barriers(cmd, &[after], &[], &[transition(dst, read)]);
    }
}

pub(in crate::vk) fn take_warp(frame: u64) -> Option<WarpInput> {
    let (depth, (values, origin), ready) = lock(&DEPTH).take(frame)?;
    Some(WarpInput { depth, values, origin, ready })
}

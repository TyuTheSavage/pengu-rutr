//! The title's motion vectors for DLSSNR-AMD, kept apart from frame generation's inputs: DLSSNR-AMD also runs with
//! frame generation off and while a menu is open.
use super::*;
use crate::vk::dlssnr;

pub(super) static RECORDING: AtomicBool = AtomicBool::new(false);
pub(super) static MOTION: Mutex<Ring<OwnImage, Vectors>> = Mutex::new(Ring::new());

#[derive(Clone, Copy)]
pub(super) struct Vectors {
    scale: [f32; 2],
    reset: bool,
}

pub(in crate::vk) struct TitleMotion {
    /// In GENERAL, as large as the title's rendering.
    pub image: Arc<OwnImage>,
    /// Takes a vector to a fraction of the picture.
    pub scale: [f32; 2],
    /// The title started its own history over with this frame.
    pub reset: bool,
    pub ready: (VkSemaphore, u64),
}

/// `TitleMotion::scale`, for vectors DLSSNR-AMD can follow: at the render resolution and without the jitter.
fn scale(render: [u32; 2], held: [u32; 2], motion_scale: [f32; 2], flags: u32) -> Option<[f32; 2]> {
    let unlike = FFX_DISPLAY_RESOLUTION_MOTION_VECTORS | FFX_MOTION_VECTORS_JITTER_CANCELLATION;
    let whole = (0..2).all(|i| (1..=held[i]).contains(&render[i]) && motion_scale[i].is_finite());
    (flags & unlike == 0 && whole)
        .then(|| std::array::from_fn(|i| motion_scale[i] / render[i] as f32))
}

/// Copies the motion vectors the title gave its upscaler, as `prepare` does for frame generation.
pub fn prepare_motion(
    cmd: VkCommandBuffer,
    motion: &crate::upscaler::Image,
    render: [u32; 2],
    motion_scale: [f32; 2],
    flags: u32,
    reset: bool,
) {
    if !dlssnr::takes_motion() {
        let mut ring = lock(&MOTION);
        if ring.slots.iter().any(Option::is_some) {
            RECORDING.store(false, Ordering::Release);
            *ring = Ring::new();
        }
        return;
    }
    let Some(ctx) = crate::console_side::made_context() else {
        return;
    };
    let held = [motion.description[2], motion.description[3]];
    let (Some((format, VK_IMAGE_ASPECT_COLOR_BIT)), Some(scale)) = (
        input_format(&motion.description),
        scale(render, held, motion_scale, flags),
    ) else {
        once!(warn, motion = ?motion.description, ?render, ?motion_scale, flags,
            "DLSSNR-AMD: the title's motion vectors are of a kind not used; motion is estimated");
        return;
    };
    let turn = crate::console_side::turn(cmd);
    if turn == 0 {
        return;
    }
    let mut ring = lock(&MOTION);
    let image = ring.prepare(
        crate::frame::current(),
        Vectors { scale, reset },
        |copy| copy.fits(render, format),
        || {
            let usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            OwnImage::new(
                ctx,
                render,
                format,
                usage,
                VK_IMAGE_ASPECT_COLOR_BIT,
                "DLSSNR-AMD motion vectors",
            )
        },
        drop,
    );
    let image = match image {
        Ok(image) => image,
        Err(why) => {
            once!(warn, %why, "DLSSNR-AMD: the title's motion vectors could not be kept; motion is estimated");
            return;
        }
    };
    let Some(frame) = ring.frames.last_mut() else {
        return;
    };
    frame.producer = Some((cmd, turn));
    RECORDING.store(true, Ordering::Release);
    drop(ring);
    crate::console_side::hold(cmd, Arc::clone(&image));
    barrier(
        ctx,
        cmd,
        &[image_barrier(
            image.image,
            image.range(),
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
        )],
    );
    copy(
        ctx,
        cmd,
        motion.image,
        image.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        render,
    );
    barrier(ctx, cmd, &[]);
}

pub(in crate::vk) fn take_motion(title_frame: u64) -> Option<TitleMotion> {
    let (image, Vectors { scale, reset }, ready) = lock(&MOTION).take(title_frame)?;
    Some(TitleMotion {
        image,
        scale,
        reset,
        ready,
    })
}

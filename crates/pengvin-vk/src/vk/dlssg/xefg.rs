use super::*;
mod bridge;
mod compute;
mod flow;
mod programs;
pub use bridge::factory_address;
pub use programs::{ARCHIVE, ARCHIVE_SHA, DLL, DLL_SHA, extract, install, verify_dll};

#[derive(Debug, Clone)]
pub struct Asked {
    pub folder: PathBuf,
    pub enabled: bool,
    pub shown: Shown,
}

static FAILED: AtomicBool = AtomicBool::new(false);

pub fn available() -> bool {
    programs::library().is_some() && !FAILED.load(Ordering::Acquire)
}

pub(super) fn failed(why: &str) {
    turn_off(&FAILED, "XeFG", why);
}

pub(super) struct Engine {
    model: bridge::Model,
    compute: compute::Compute,
    color: OwnImage,
    previous: Option<(Arc<Inputs>, Prepare)>,
    held: Vec<Option<Arc<Inputs>>>,
    render: [u32; 2],
    flags: u32,
}

fn flags(upscaler: u32) -> u32 {
    u32::from(upscaler & FFX_DEPTH_INVERTED != 0)
        | (u32::from(upscaler & FFX_MOTION_VECTORS_JITTER_CANCELLATION != 0) << 4)
}

// Both images rotate between the current input and history after each frame.
pub(in crate::vk) fn scene_image(ctx: &'static VkContext, size: [u32; 2], format: VkFormat, drawn_into: bool) -> Result<OwnImage, String> {
    let mut usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if drawn_into {
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    OwnImage::new(ctx, size, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, "XeFG scene")
}

impl Engine {
    pub(super) fn new(
        ctx: &'static VkContext,
        size: [u32; 2],
        (format, drawn_into): (VkFormat, bool),
        output: VkFormat,
        render: [u32; 2],
        upscaler: u32,
        slots: usize,
    ) -> Result<Self, String> {
        let hdr = format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        let flags = flags(upscaler);
        let pci = ctx
            .extensions
            .xefg
            .ok_or("XeFG unavailable on this Vulkan device")?;
        let color = scene_image(ctx, size, format, drawn_into)?;
        let model = bridge::Model::new(pci, size, render, if hdr { 24 } else { 28 }, flags)?;
        Ok(Self {
            model,
            compute: compute::Compute::new(ctx, hdr, output == VK_FORMAT_B8G8R8A8_UNORM),
            color,
            previous: None,
            held: vec![None; slots],
            render,
            flags,
        })
    }
    pub(super) fn fits(&self, render: [u32; 2], upscaler: u32) -> bool {
        self.render == render && self.flags == flags(upscaler)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate(
        &mut self,
        cmd: VkCommandBuffer,
        g: &Generation,
        back: &OwnImage,
        out: &OwnImage,
        count: usize,
        pen: &Pen,
        emit: impl FnMut(),
    ) -> Result<(), String> {
        let (prev, v) = self.previous.as_ref().ok_or("XeFG has no previous frame")?;
        let Some((mut ops, tensors)) = self.model.run(v, &g.values)? else {
            return Ok(());
        };
        self.compute.record(
            cmd,
            [
                0,
                self.color.view,
                prev.depth.view,
                prev.motion.view,
                back.view,
                g.inputs.depth.view,
                g.inputs.motion.view,
                out.view,
            ],
            &mut ops,
            tensors,
            count,
            pen,
            emit,
        )?;
        self.model.recycle(ops);
        Ok(())
    }
    pub(super) fn remember(&mut self, slot: usize, g: &Generation, back: &mut OwnImage) {
        std::mem::swap(back, &mut self.color);
        self.held[slot] = self
            .previous
            .replace((Arc::clone(&g.inputs), g.values))
            .map(|(i, _)| i);
    }
}

//! The adapter consumes an 8-bit sRGB image. Keep the original HDR10 scene
//! alongside it and apply only the network's change in linear light.

use super::super::compute::Storage;
use super::super::dlssg::{COLOUR, OwnImage, barrier, blit, image_barrier};
use super::super::hdr_settings;
use super::super::{VkContext, ffi::*};

type Pass = Storage<2, 0, 1, 1>;

pub(in crate::vk) struct Conversion {
    ctx: &'static VkContext,
    scene: OwnImage,
    proxy: OwnImage,
    input: Pass,
    restore: Pass,
    white: f32,
}

impl Conversion {
    pub(in crate::vk) fn new(ctx: &'static VkContext, extent: VkExtent2D) -> Result<Self, String> {
        let image = |format, label| {
            OwnImage::new(
                ctx,
                [extent.width, extent.height],
                format,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                    | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_STORAGE_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
                label,
            )
        };
        let pass = |bytes, label| Pass::new(ctx, bytes, label).map_err(|why| why.to_string());
        Ok(Self {
            ctx,
            scene: image(VK_FORMAT_A2B10G10R10_UNORM_PACK32, "neural HDR10 scene")?,
            proxy: image(VK_FORMAT_R8G8B8A8_UNORM, "neural SDR input")?,
            input: pass(
                include_bytes!(concat!(env!("OUT_DIR"), "/neural_input.raw.spv")),
                "neural input",
            )?,
            restore: pass(
                include_bytes!(concat!(env!("OUT_DIR"), "/neural_restore.raw.spv")),
                "neural HDR10 restore",
            )?,
            white: hdr_settings::settings().ui_white / 100.0,
        })
    }

    fn run(&self, cmd: VkCommandBuffer, pass: &Pass, from: &OwnImage, to: &OwnImage) {
        let [w, h] = from.size;
        // SAFETY: both full-size views are in GENERAL and remain alive through submission.
        unsafe {
            pass.dispatch(
                cmd,
                [from.view, to.view],
                [],
                [self.white.to_bits()],
                [w.div_ceil(8), h.div_ceil(8), 1],
            );
        }
    }

    pub(in crate::vk) fn prepare(&self, cmd: VkCommandBuffer, image: VkImage) -> VkImage {
        let read = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        let general = VK_IMAGE_LAYOUT_GENERAL;
        let present = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier(
            self.ctx,
            cmd,
            &[
                image_barrier(image, COLOUR, present, read),
                image_barrier(self.scene.image, COLOUR, VK_IMAGE_LAYOUT_UNDEFINED, general),
                image_barrier(self.proxy.image, COLOUR, VK_IMAGE_LAYOUT_UNDEFINED, general),
            ],
        );
        // The surface can have either packed channel order.
        blit(
            self.ctx,
            cmd,
            (image, read),
            (self.scene.image, general),
            self.scene.size,
        );
        barrier(
            self.ctx,
            cmd,
            &[image_barrier(image, COLOUR, read, present)],
        );
        self.run(cmd, &self.input, &self.scene, &self.proxy);
        barrier(
            self.ctx,
            cmd,
            &[image_barrier(self.proxy.image, COLOUR, general, present)],
        );
        self.proxy.image
    }

    pub(in crate::vk) fn finish(&self, cmd: VkCommandBuffer, image: VkImage, applied: bool) {
        if !applied {
            return;
        }
        let write = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        let general = VK_IMAGE_LAYOUT_GENERAL;
        let present = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier(
            self.ctx,
            cmd,
            &[image_barrier(self.proxy.image, COLOUR, present, general)],
        );
        self.run(cmd, &self.restore, &self.proxy, &self.scene);
        barrier(
            self.ctx,
            cmd,
            &[image_barrier(image, COLOUR, present, write)],
        );
        blit(
            self.ctx,
            cmd,
            (self.scene.image, general),
            (image, write),
            self.scene.size,
        );
        barrier(
            self.ctx,
            cmd,
            &[image_barrier(image, COLOUR, write, present)],
        );
    }
}

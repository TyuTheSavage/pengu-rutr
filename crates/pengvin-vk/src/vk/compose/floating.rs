use super::*;
use std::sync::Arc;

// Each title UI target owns its generated images. They follow its GPU
// lifetime and reuse rules, including when presentation trails recording.
#[derive(Default)]
pub(crate) struct Generated {
    images: Vec<Arc<Target>>,
    presented: [Option<(u64, usize)>; 6],
}

pub struct Motion {
    images: Vec<Arc<Target>>,
}

struct Target {
    ctx: &'static VkContext,
    image: NativeImage,
    color: VkImageView,
}

impl Drop for Target {
    fn drop(&mut self) {
        // SAFETY: this view belongs to the target and is released before its image.
        unsafe {
            (self.ctx.dev.destroy_image_view)(self.ctx.device, self.color, std::ptr::null());
        }
    }
}

impl Motion {
    pub fn allocate(ctx: &'static VkContext, ui: &NativeImage, count: usize) -> Option<Self> {
        let mut pool = ui
            .generated_hud
            .get_or_init(Default::default)
            .lock()
            .unwrap();
        while pool.images.len() < count {
            let mut desc = super::super::image::NativeImageDesc::tex2d(
                ui.desc.dxgi_format,
                ui.desc.width,
                ui.desc.height,
                1,
            );
            desc.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            let image = NativeImage::create(ctx, desc).ok()?;
            // NativeImage restricts default_view to sampling. Rendering into
            // that view can silently discard the entire generated HUD.
            let color = image
                .create_custom_view(
                    VK_IMAGE_VIEW_TYPE_2D,
                    image.format_info.vk_format,
                    VkComponentMapping::default(),
                    COLOR,
                )
                .ok()?;
            pool.images.push(Arc::new(Target { ctx, image, color }));
        }
        Some(Self {
            images: pool.images[..count].to_vec(),
        })
    }

    pub fn phases(&self) -> usize {
        self.images.len()
    }

    // Before the first moving draw, preserve all earlier HUD draws, including
    // the title's clear. Later draws are issued to all targets in title order.
    pub fn start(&self, ctx: &VkContext, cmd: VkCommandBuffer, source: VkImage) {
        for target in &self.images {
            let image = &target.image;
            let general = (
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
            );
            let extent = VkExtent2D {
                width: image.desc.width,
                height: image.desc.height,
            };
            copy_shown(
                ctx,
                cmd,
                (source, VK_IMAGE_LAYOUT_GENERAL),
                (image.image, general),
                extent,
            );
        }
    }

    pub fn targets(&self) -> impl Iterator<Item = (VkImageView, f32)> + '_ {
        let count = self.images.len();
        self.images
            .iter()
            .enumerate()
            .map(move |(i, target)| (target.color, (count - i) as f32 / (count + 1) as f32))
    }

    pub(super) fn at(&self, remaining: f32) -> Option<&NativeImage> {
        self.targets()
            .position(|(_, t)| t == remaining)
            .map(|i| &self.images[i].image)
    }

    pub(super) fn draw(
        &self,
        composer: &Composer,
        cmd: VkCommandBuffer,
        onto: usize,
        plane: &Plane,
        placed: &Placed,
        remaining: f32,
    ) {
        let image = self.at(remaining).unwrap_or(plane.image);
        composer.draw_plane(cmd, onto, true, &Plane { image, ..*plane }, placed);
    }
}

pub fn publish(ui: &NativeImage, frame: u64, count: usize) {
    if let Some(pool) = ui.generated_hud.get() {
        let mut pool = pool.lock().unwrap();
        let slot = frame as usize % pool.presented.len();
        pool.presented[slot] = Some((frame, count));
    }
}

pub(crate) fn prepared_count(frame: u64, ui: &NativeImage) -> Option<usize> {
    let pool = ui.generated_hud.get()?.lock().unwrap();
    let (tag, count) = pool.presented[frame as usize % pool.presented.len()]?;
    (frame == tag && count > 0).then_some(count)
}

pub(super) fn motion(frame: u64, ui: &NativeImage) -> Option<Motion> {
    let pool = ui.generated_hud.get()?.lock().unwrap();
    let (tag, count) = pool.presented[frame as usize % pool.presented.len()]?;
    if frame != tag || count == 0 {
        return None;
    }
    Some(Motion {
        images: pool.images.get(..count)?.to_vec(),
    })
}

use std::sync::{Arc, OnceLock};

use crate::d3d12x::{backend, sync};
use crate::vk::NativeImage;
use crate::vk::compute::Storage;
use crate::vk::ffi::*;

const GROUP: u32 = 8;
const TILE: u32 = 16;
const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/thin.raw.spv"));

type Pass = Storage<3, 0, 2, 2>;

#[derive(Clone)]
pub(super) struct Mask {
    image: Arc<NativeImage>,
    view: VkImageView,
    channel: u32,
    skipped: Option<Arc<NativeImage>>,
}

impl Mask {
    pub(super) fn of(image: Arc<NativeImage>, size: [u32; 2]) -> Option<Self> {
        const INTEGERS: [u32; 3] = [17, 36, 50];
        const STENCIL: u32 = 62;
        let d = &image.desc;
        if [d.width, d.height] != size || d.samples > 1 || image.effective_usage & VK_IMAGE_USAGE_SAMPLED_BIT == 0 {
            return None;
        }
        let (view, channel) = match image.stencil_view {
            Some(view) => (view, 0),
            None if d.dxgi_format == STENCIL => (image.default_view, 0),
            None if INTEGERS.contains(&d.dxgi_format) => (image.default_view, 1),
            None => return None,
        };
        (view != 0).then_some(Self { image, view, channel, skipped: None })
    }

    pub(super) fn skipping(mut self, tiles: Option<Arc<NativeImage>>) -> Self {
        const INTEGERS: [u32; 3] = [42, 57, 62];
        self.skipped = tiles.filter(|tiles| {
            let d = &tiles.desc;
            let covers = d.width * TILE >= self.image.desc.width && d.height * TILE >= self.image.desc.height;
            covers && d.samples <= 1 && INTEGERS.contains(&d.dxgi_format) && tiles.default_view != 0
                && tiles.effective_usage & VK_IMAGE_USAGE_SAMPLED_BIT != 0
        });
        self
    }
}

pub(super) fn clear(cmd: VkCommandBuffer, mask: &Mask, light: VkImageView, held: &Arc<NativeImage>) -> Result<(), String> {
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let pass = PASS
        .get_or_init(|| Storage::new(ctx, SPV, "light in thin surfaces").map_err(|why| why.to_string()))
        .as_ref()
        .map_err(Clone::clone)?;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let format = mask.image.desc.dxgi_format;
        tracing::info!(format, channel = mask.channel, skips = mask.skipped.is_some(), "ray regeneration: light in thin surfaces cleared by the title's mask");
    });
    let groups = [held.desc.width.div_ceil(GROUP), held.desc.height.div_ceil(GROUP), 1];
    sync::memory_barrier(cmd);
    let skipped = mask.skipped.as_ref().map_or(mask.view, |tiles| tiles.default_view);
    unsafe { pass.dispatch(cmd, [mask.view, skipped, light], [], [mask.channel, mask.skipped.is_some().into()], groups) };
    sync::memory_barrier(cmd);
    sync::hold(cmd, (Arc::clone(&mask.image), mask.skipped.clone(), Arc::clone(held)));
    Ok(())
}

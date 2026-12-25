//! FidelityFX's FSR 3.1 fallback output and XeSS's are FP16, while the title's after image is RGB9E5. Vulkan lists
//! `E5B9G9R9_UFLOAT_PACK32` without `BLIT_DST` (and without storage or color-attachment support), so the
//! `vkCmdBlitImage2` cannot legally write it. Pack the values in a compute pass that writes the words through an
//! R32_UINT view of the title's image. An image without such a view gets them by a copy from an owned R32_UINT one.

use std::sync::{Arc, OnceLock};

use super::{DXGI_R32_UINT, own_image};
use crate::d3d12x::backend;
use crate::d3d12x::sync;
use crate::vk::NativeImage;
use crate::vk::compute::Storage;
use crate::vk::ffi::*;

const GROUP: u32 = 8;
const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/e5b9.raw.spv"));

/// Where the packed words go.
pub(crate) struct Packed {
    target: Arc<NativeImage>,
    view: VkImageView,
    /// The image of ours that `view` is of, when the title's cannot be written as words.
    own: Option<Arc<NativeImage>>,
}

impl Packed {
    pub(crate) fn new(target: &Arc<NativeImage>) -> Result<Self, String> {
        let target = target.clone();
        if let Some(view) = words(&target) {
            return Ok(Self { target, view, own: None });
        }
        let own = own_image(target.desc.width, target.desc.height, DXGI_R32_UINT, "the packed RGB9E5 output")
            .ok_or("no image for packing RGB9E5")?;
        let view = own.typed_storage_view().map_err(|e| format!("packed view: {e}"))?;
        Ok(Self { target, view, own: Some(own) })
    }
}

/// `image` as a storage image of its 32-bit words.
fn words(image: &NativeImage) -> Option<VkImageView> {
    (image.desc.image_type == VK_IMAGE_TYPE_2D && image.desc.samples <= 1 && image.allows_view_format(VK_FORMAT_R32_UINT))
        .then(|| image.storage_view(0, 0).ok())
        .flatten()
}

pub(crate) fn record(cmd: VkCommandBuffer, source: &Arc<NativeImage>, packed: &Packed) -> Result<(), String> {
    let source_view = source
        .typed_storage_view()
        .map_err(|e| format!("source view: {e}"))?;
    let Packed { target, view, own } = packed;
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    static PASS: OnceLock<Result<Storage<2, 0, 0>, String>> = OnceLock::new();
    let pass = PASS.get_or_init(|| {
        Storage::new(ctx, SPV, "upscaler output packed as RGB9E5").map_err(|e| e.to_string())
    }).as_ref().map_err(Clone::clone)?;
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        tracing::info!(
            direct = own.is_none(),
            "upscaling: the title's RGB9E5 output is packed on the card (its format has no blit destination)"
        );
    }
    sync::memory_barrier(cmd);
    let (w, h) = (target.desc.width, target.desc.height);
    unsafe { pass.dispatch(cmd, [source_view, *view], [], [], [w.div_ceil(GROUP), h.div_ceil(GROUP), 1]) };
    if let Some(own) = own {
        sync::memory_barrier(cmd);
        let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
        let region = VkImageCopy2::whole(layers, layers, [w, h, 1]);
        unsafe { ctx.copy_image(cmd, (own.image, VK_IMAGE_LAYOUT_GENERAL), (target.image, VK_IMAGE_LAYOUT_GENERAL), &[region]) };
    }
    sync::hold(cmd, (source.clone(), target.clone(), own.clone()));
    Ok(())
}

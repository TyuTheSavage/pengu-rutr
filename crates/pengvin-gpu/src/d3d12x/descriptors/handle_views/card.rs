use std::sync::Arc;

use super::HandleView;
use super::seam::HandleViews;
use super::native::NativeViews;
use crate::d3d12x::slot_map::{self, HandleSlot};
use crate::d3d12x::backend::d3d12_swizzle_to_vk;
use crate::d3d12x::descriptors::{ImageSlotWords, create_view};
use crate::d3d12x::descriptors::indexed::IndexedDescriptors;
use crate::d3d12x::host_textures::{HostTexture, PreparedView};
use crate::d3d12x::host_textures::send::ShowSeam;
use crate::d3d12x::textures::{ImageViewKey, view_mapping};
use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, dxgi_format_info, view_format, view_usage};

pub(crate) enum Card {
    Indexed(&'static VkContext, Arc<IndexedDescriptors>),
    Native(Box<NativeViews>),
}

impl Card {
    pub(super) fn native(&self) -> Option<&NativeViews> {
        match self {
            Self::Native(native) => Some(native),
            Self::Indexed(..) => None,
        }
    }

    fn ctx(&self) -> &'static VkContext {
        match self {
            Self::Indexed(ctx, _) => ctx,
            Self::Native(native) => native.ctx,
        }
    }

    pub(super) fn prepare(&self, image: &NativeImage, key: &ImageViewKey) -> Option<PreparedView> {
        let view = sampled_view(self.ctx(), image, key)?;
        Some(PreparedView { view, words: self.native().and_then(|n| n.words(view)) })
    }

    pub(super) fn placeholder(&self, key: &ImageViewKey) -> Option<PreparedView> {
        match self {
            Self::Native(native) => native.placeholder(key),
            Self::Indexed(_, slots) => {
                let format = dxgi_format_info(key.dxgi_format).map_or(0, |f| f.vk_format);
                let view = slots.placeholder(*key, format, 1)?;
                Some(PreparedView { view, words: None })
            }
        }
    }

    pub(super) fn slotted(&self, made: PreparedView, key: &ImageViewKey, extent: [u32; 3]) -> Option<PreparedView> {
        let Self::Native(native) = self else {
            return Some(made);
        };
        let slotted = native.slotted(made, key, extent);
        if slotted.is_none() {
            self.destroy(made);
        }
        slotted
    }

    pub(super) fn publish(
        &self,
        host: PreparedView,
        first: u32,
        view: &HandleView,
        at: u64,
        write: impl FnOnce(ImageSlotWords, &mut dyn FnMut(&mut dyn FnMut())) -> [u32; 8],
    ) -> Option<[u32; 8]> {
        match self {
            Self::Native(_) => {
                let slot = HandleSlot { words: host.words?, view: host.view, first };
                Some(write(ImageSlotWords { slot: slot.words }, &mut |store| {
                    slot_map::publish_handle_view(at, slot, view.handle, store);
                }))
            }
            Self::Indexed(_, slots) => {
                let format = dxgi_format_info(view.key.dxgi_format).map_or(0, |f| f.vk_format);
                let words = slots.sampled_image_slot(
                    host.view, view.key, format, view.desc.sample_count.max(1), view.extent(),
                )?;
                Some(write(words, &mut |store| {
                    store_words(&words.slot, || slot_map::cleared(at, store))
                }))
            }
        }
    }

    pub(super) fn destroy(&self, prepared: PreparedView) {
        if let Some(native) = self.native() && native.recycle(prepared) {
            return;
        }
        let ctx = self.ctx();
        crate::d3d12x::descriptors::indexed::heap::unviewed(prepared.view);
        // SAFETY: a view made here, which no slot holds and no list reads any more.
        unsafe { (ctx.dev.destroy_image_view)(ctx.device, prepared.view, std::ptr::null()) };
    }
}

pub(crate) fn store_words(words: &[u32; 8], clear_and_store: impl FnOnce()) {
    crate::d3d12x::release_slots::unrecord(words);
    clear_and_store();
}

impl ShowSeam for &HandleViews {
    fn shows(
        &mut self,
        handle: u64,
        first: u32,
        texture: &Arc<HostTexture>,
        order: u64,
        pending: bool,
    ) {
        self.changes(std::iter::once((handle, Some((first, texture, order)))), pending);
    }

    fn shows_batch(&mut self, shows: &[crate::d3d12x::host_textures::send::Show], pending: bool) {
        self.changes(shows.iter().map(|s| (s.handle, Some((s.first, &s.texture, s.order)))), pending);
    }
}

pub(super) fn sampled_view(
    ctx: &'static VkContext,
    image: &NativeImage,
    key: &ImageViewKey,
) -> Option<VkImageView> {
    let stencil = key.is_stencil();
    let (format, aspect) = view_format(&image.format_info, key.dxgi_format, false, stencil);
    if !image.allows_view_format(format) {
        return None;
    }
    let mips = image.desc.mip_levels.max(1);
    let layers = if image.desc.image_type == VK_IMAGE_TYPE_3D {
        1
    } else {
        image.desc.array_layers.max(1)
    };
    let base_mip = key.base_mip.min(mips - 1);
    let base_layer = key.base_layer.min(layers - 1);
    let mut layer_count = key.layer_count.max(1).min(layers - base_layer);
    match key.view_type {
        VK_IMAGE_VIEW_TYPE_CUBE => layer_count = 6,
        VK_IMAGE_VIEW_TYPE_CUBE_ARRAY => layer_count = layer_count / 6 * 6,
        _ => {}
    }
    if layer_count == 0 || base_layer + layer_count > layers {
        return None;
    }
    let swizzle = d3d12_swizzle_to_vk(view_mapping(&image.format_info, key, false, stencil));
    let info = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        image: image.image,
        viewType: key.view_type,
        format,
        components: VkComponentMapping {
            r: swizzle.r,
            g: swizzle.g,
            b: swizzle.b,
            a: swizzle.a,
        },
        subresourceRange: VkImageSubresourceRange {
            aspectMask: aspect,
            baseMipLevel: base_mip,
            levelCount: key.mip_count.max(1).min(mips - base_mip),
            baseArrayLayer: base_layer,
            layerCount: layer_count,
        },
    };
    let usage = view_usage(ctx, format, VK_IMAGE_USAGE_SAMPLED_BIT, image.linear);
    create_view(ctx, info, Some(usage), f32::from_bits(key.min_lod)).ok()
}

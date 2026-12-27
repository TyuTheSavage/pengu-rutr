use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use pengvin_shader::indexed_abi::{
    HEAP_SAMPLER_BASE, IMG_ATOMIC_NUMBER_WORD, IMG_NUMBER_WORD, IMAGE_NUMBER_MASK, IMAGE_NUMBER_STAMP, SAMP_NUMBER_SHIFT,
};

use super::LITERAL_SAMPLERS;
use crate::d3d12x::descriptors::mirror;
use crate::vk::ffi::*;
use crate::vk::{SamplerDesc, VkContext};

const NONE: u32 = u32::MAX;
const SAMPLERS: u32 = 1 << 12;
const LITERALS_AT: u32 = SAMPLERS - LITERAL_SAMPLERS;

/// The number that reads as nothing, or [`NONE`] where descriptors carry no numbers.
static NULL: AtomicU32 = AtomicU32::new(NONE);
static WIDE_ATOMICS: AtomicBool = AtomicBool::new(false);

pub(crate) fn given() -> bool {
    NULL.load(Relaxed) != NONE
}

pub(crate) fn wide_atomics() -> bool {
    WIDE_ATOMICS.load(Relaxed)
}

pub(super) fn null() -> u32 {
    NULL.load(Relaxed) & IMAGE_NUMBER_MASK
}

pub(super) fn is_number(word: u32) -> bool {
    word == 0 || given() && word.min(word ^ IMAGE_NUMBER_STAMP) <= IMAGE_NUMBER_MASK
}

pub(crate) fn literal(slot: u32) -> u32 {
    if mirror::is_open() { HEAP_SAMPLER_BASE + slot } else { (LITERALS_AT + slot) << 20 }
}

pub(crate) fn null_words() -> [u32; 8] {
    let mut words = [0; 8];
    if given() {
        words[IMG_NUMBER_WORD] = null();
        words[IMG_ATOMIC_NUMBER_WORD] = null();
    }
    words
}

pub(super) enum Numbers {
    Driver(&'static VkContext, PFN_vkGetImageViewHandleNVX),
    Heap,
    Joined,
    Title,
}

impl Numbers {
    pub(super) fn new(ctx: &'static VkContext, heap: bool, joined: bool) -> Option<Self> {
        let nvk = ctx.driver_id == VK_DRIVER_ID_MESA_NVK;
        let numbers = if heap {
            Self::Heap
        } else if joined {
            Self::Joined
        } else {
            let get = ctx.dev.get_image_view_handle_nvx.filter(|_| ctx.extensions.image_numbers)?;
            if ctx.descriptors().heap().is_some() { Self::Title } else { Self::Driver(ctx, get) }
        };
        WIDE_ATOMICS.store(!heap && nvk, Relaxed);
        // NVK keeps the first header of its table for this; NVIDIA's driver writes the last number.
        let null = match numbers {
            Self::Title => NONE,
            _ if heap || joined || nvk => 0,
            _ => IMAGE_NUMBER_MASK,
        };
        NULL.store(null, Relaxed);
        Some(numbers)
    }

    pub(super) fn image(&self, view: VkImageView, storage: bool, slot: u32, joined: u32) -> u32 {
        let (ctx, get) = match self {
            Self::Driver(ctx, get) => (ctx, get),
            Self::Joined => return joined & IMAGE_NUMBER_MASK,
            Self::Heap | Self::Title => return super::heap::place(storage, slot),
        };
        let kind = if storage { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE } else { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE };
        match ask(ctx, *get, view, kind, VK_NULL_HANDLE) & IMAGE_NUMBER_MASK {
            0 => null(),
            number => number | IMAGE_NUMBER_STAMP,
        }
    }

    pub(super) fn place_literal(&self, slot: u32, desc: &SamplerDesc) -> bool {
        match self {
            Self::Driver(ctx, _) if ctx.driver_id == VK_DRIVER_ID_MESA_NVK => ctx
                .place_sampler(desc, LITERALS_AT + slot)
                .inspect_err(|why| tracing::error!(%why, slot, "a program's own sampler has no number"))
                .is_ok(),
            _ => true,
        }
    }

    pub(super) fn sampler(&self, any: VkImageView, sampler: VkSampler, slot: u32) -> u32 {
        let number = match self {
            Self::Driver(ctx, get) => ask(ctx, *get, any, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler) >> 20,
            Self::Heap | Self::Joined | Self::Title => slot,
        };
        number << SAMP_NUMBER_SHIFT
    }
}

fn ask(ctx: &VkContext, get: PFN_vkGetImageViewHandleNVX, view: VkImageView, kind: VkDescriptorType, sampler: VkSampler) -> u32 {
    let info = VkImageViewHandleInfoNVX {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
        pNext: std::ptr::null(),
        imageView: view,
        descriptorType: kind,
        sampler,
    };
    // SAFETY: a live view of this device, with the sampler only where the kind takes one.
    unsafe { get(ctx.device, &info) }
}

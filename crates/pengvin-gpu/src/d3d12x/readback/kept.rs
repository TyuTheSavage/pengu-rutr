use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::d3d12x::backend::VkBackend;
use crate::resource::ConsoleLinearLayout;
use crate::vk::compute::Storage;
use crate::vk::ffi::*;
use crate::vk::{NativeImage, VkBufferAlloc};

pengvin_core::switch!(pub(super) COPY_CHANGED_ROWS = "dev.gpu.copy_changed_rows", Nvidia, Live,
    "Images the title may read are compared on the card with what it was last given, and only what changed crosses to RAM.");

const GROUP: u32 = 8;
const MOST: u64 = 64 << 20;

static HELD: AtomicU64 = AtomicU64::new(0);

pub(super) struct Kept {
    buffer: VkBufferAlloc,
    told: VkBufferAlloc,
    given: AtomicBool,
}

impl Drop for Kept {
    fn drop(&mut self) {
        HELD.fetch_sub(self.buffer.size, Ordering::Relaxed);
    }
}

impl Kept {
    pub(super) fn of(vk: &'static VkBackend, image: &NativeImage, layout: &ConsoleLinearLayout) -> Option<Arc<Self>> {
        if !fits(layout) || image.storage_view_for_retile(0).is_err() || pass(vk, layout.element_bytes).is_none() {
            return None;
        }
        let size = layout.buffer_bytes;
        if HELD.fetch_add(size, Ordering::Relaxed) + size > MOST {
            HELD.fetch_sub(size, Ordering::Relaxed);
            return None;
        }
        let make = |bytes, memory| vk.ctx.create_shared_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, memory, true).ok();
        let made = make(size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .zip(make(4, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
            .filter(|(_, told)| !told.mapped.is_null());
        let Some((buffer, told)) = made else {
            HELD.fetch_sub(size, Ordering::Relaxed);
            return None;
        };
        // SAFETY: four mapped bytes no card work reaches yet.
        unsafe { told.mapped.cast::<u32>().write_volatile(0) };
        HELD.fetch_add(buffer.size.wrapping_sub(size), Ordering::Relaxed);
        Some(Arc::new(Self { buffer, told, given: AtomicBool::new(false) }))
    }

    pub(super) fn told(&self) -> bool {
        // SAFETY: the mapping lives as long as `self`; the card only ever stores one here.
        unsafe { self.told.mapped.cast::<u32>().read_volatile() != 0 }
    }

    pub(super) fn sent(&self) {
        self.given.store(true, Ordering::Release);
    }

    pub(super) fn record(
        &self,
        vk: &'static VkBackend,
        cmd: VkCommandBuffer,
        image: &NativeImage,
        layout: &ConsoleLinearLayout,
        title: u64,
        all: bool,
        audit: bool,
    ) -> bool {
        let (Some(pass), Ok(view)) = (pass(vk, layout.element_bytes), image.storage_view_for_retile(0)) else {
            return false;
        };
        let halves = |at: u64| [at as u32, (at >> 32) as u32];
        let [kept_lo, kept_hi] = halves(self.buffer.device_address);
        let [title_lo, title_hi] = halves(title);
        let all = all || !self.given.load(Ordering::Acquire);
        let [told_lo, told_hi] = halves(if audit && !all { self.told.device_address } else { 0 });
        let [width, height, pitch] = [layout.width, layout.height, layout.pitch_bytes as u32];
        let words = [kept_lo, kept_hi, title_lo, title_hi, width, height, pitch, u32::from(all), told_lo, told_hi];
        let across = layout.width.div_ceil(packed(layout.element_bytes));
        // SAFETY: `cmd` records outside a render pass; the image is in `VK_IMAGE_LAYOUT_GENERAL`, and it, the buffer and
        // the title's range are held until the list has run.
        unsafe { pass.dispatch(cmd, [view], [], words, [across.div_ceil(GROUP), layout.height.div_ceil(GROUP), 1]) };
        true
    }
}

fn packed(element: u32) -> u32 {
    (4 / element.max(1)).max(1)
}

fn fits(layout: &ConsoleLinearLayout) -> bool {
    layout.pitch_bytes.is_multiple_of(4)
        && u32::try_from(layout.pitch_bytes).is_ok()
        && layout.width.is_multiple_of(packed(layout.element_bytes))
}

fn pass(vk: &'static VkBackend, element: u32) -> Option<&'static Storage<1, 0, 10>> {
    static PASSES: [OnceLock<Option<Storage<1, 0, 10>>>; 5] = [const { OnceLock::new() }; 5];
    macro_rules! code {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".raw.spv")).as_slice()
        };
    }
    let (slot, code) = match element {
        1 => (0, code!("changed_rows_1")),
        2 => (1, code!("changed_rows_2")),
        4 => (2, code!("changed_rows_4")),
        8 => (3, code!("changed_rows_8")),
        16 => (4, code!("changed_rows_16")),
        _ => return None,
    };
    PASSES[slot]
        .get_or_init(|| {
            Storage::new(vk.ctx, code, "an image's changed rows given to the title")
                .inspect_err(|error| tracing::warn!(?error, "images the title may read are copied to it whole"))
                .ok()
        })
        .as_ref()
}

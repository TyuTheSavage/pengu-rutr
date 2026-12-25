macro_rules! builtin {
    ($name:literal) => {
        $crate::vk::shader_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".raw.spv")))
    };
}

pub mod anti_lag;
pub mod arena;
pub(crate) mod card_clock;
mod commands;
pub(crate) use commands::Timestamps;
pub use commands::{Submission, SubmitBatch, Submitted};
pub mod compose;
pub mod compute;
pub mod context;
pub mod descriptors;
pub mod generated;
pub mod dlssg;
pub mod dlssnr;
pub mod feed;
pub mod ffi;
pub mod frame_pacer;
pub mod framegen;
pub(crate) mod ftz_probe;
mod graphics;
pub mod harness;
#[cfg(test)]
mod recode_diff_tests;
pub mod hdr_surface;
pub mod hdr_settings;
pub mod host;
pub mod image;
pub mod in_order;
pub mod labels;
mod layout;
pub mod memory;
pub mod ngx;
pub mod probe;
#[cfg(feature = "frame-work")]
pub mod recorded;
pub mod provider;
mod sparse_image;
pub mod retile;
pub(crate) mod shown;
mod smem_shadow;
pub mod swapchain;
pub mod tape;
pub mod texture_heap;
pub mod trail;

#[cfg(test)]
mod instructions;
#[cfg(test)]
mod native_mix_tests;
#[cfg(test)]
mod tests;

use std::fmt;

pub fn shader_words(bytes: &[u8]) -> Vec<u32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}

pub use context::{VkBufferAlloc, VkContext, VkExtensions, VkQueueHandle};
pub use descriptors::{DescriptorExtractor, SamplerDesc};
pub use ffi::VkResult;
pub use hdr_settings::{HdrSettings, settings as hdr_settings};
pub use hdr_surface::probe_hdr10_surface;
pub use image::{
    FormatInfo, FormatSupport, NativeImage, NativeImageDesc, SharedMemoryHeap, dxgi_format_info,
    dxgi_format_info_for, dxgi_to_vk_format, dxgi_to_vk_format_for,
};
pub use retile::{
    ElementSize, GpuRetiler, RetileDim, RetileParams, cmd_transition_image, extract_flips_table,
    generate_retile_spirv,
};
pub use compose::{Composer, Plane};
pub use swapchain::SwapchainPresenter;

use std::sync::OnceLock;

pub type DeviceObserver = fn(&context::Adapter, String);

pub(super) static OPENED: OnceLock<DeviceObserver> = OnceLock::new();

pub fn observe_device(observer: DeviceObserver) {
    let _ = OPENED.set(observer);
}

static PHYSICAL_DEVICE: OnceLock<fn(u32, u32, &str)> = OnceLock::new();

/// Reports the physical device the backend opens, for the benchmark to name the card the title ran on.
pub fn on_physical_device_selected(report: fn(u32, u32, &str)) {
    let _ = PHYSICAL_DEVICE.set(report);
}

pub(crate) fn report_physical_device(vendor: u32, device: u32, name: &str) {
    if let Some(report) = PHYSICAL_DEVICE.get() {
        report(vendor, device, name);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkError {
    Loader(String),
    Vulkan(&'static str, VkResult),
    Unsupported(String),
    InvalidArgument(String),
}

impl VkError {
    pub(super) fn enumerate<T: Default>(
        op: &'static str,
        mut read: impl FnMut(&mut u32, *mut T) -> VkResult,
    ) -> Result<Vec<T>, Self> {
        let mut items = Vec::new();
        for _ in 0..8 {
            let mut count = 0;
            Self::check(op, read(&mut count, std::ptr::null_mut()))?;
            items.resize_with(count as usize, T::default);
            if count == 0 {
                return Ok(items);
            }
            let status = read(&mut count, items.as_mut_ptr());
            if status != ffi::VK_INCOMPLETE {
                Self::check(op, status)?;
                items.truncate(count as usize);
                return Ok(items);
            }
        }
        Err(Self::Vulkan(op, ffi::VK_INCOMPLETE))
    }

    pub(crate) fn output<T: Default>(op: &'static str, call: impl FnOnce(&mut T) -> VkResult) -> Result<T, Self> {
        let mut value = T::default();
        Self::check(op, call(&mut value))?;
        Ok(value)
    }

    #[inline]
    pub fn check(op: &'static str, result: VkResult) -> Result<(), Self> {
        if result == ffi::VK_SUCCESS {
            Ok(())
        } else {
            Err(Self::Vulkan(op, result))
        }
    }
}

impl fmt::Display for VkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(msg) => write!(f, "Vulkan loader error: {msg}"),
            Self::Vulkan(op, code) => write!(f, "{op} failed with VkResult({code})"),
            Self::Unsupported(msg) => write!(f, "Vulkan unsupported: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "Vulkan invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for VkError {}

impl VkContext {
    #[inline]
    pub fn sampled_image_tsharp(
        &self,
        view: ffi::VkImageView,
        layout: ffi::VkImageLayout,
    ) -> [u32; 8] {
        self.descriptors().sampled_image_tsharp(view, layout)
    }

    #[inline]
    pub fn storage_image_tsharp(
        &self,
        view: ffi::VkImageView,
        layout: ffi::VkImageLayout,
    ) -> [u32; 8] {
        self.descriptors().storage_image_tsharp(view, layout)
    }

    #[inline]
    pub fn sampler_ssharp(&self, info: &SamplerDesc) -> Result<(ffi::VkSampler, [u32; 4]), VkError> {
        self.descriptors().sampler_ssharp(info)
    }
}

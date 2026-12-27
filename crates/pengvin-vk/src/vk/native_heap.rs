use pengvin_shader::indexed_abi::{HEADER_MARK, HEADER_STAMP};
use pengvin_shader::spirv::NvkFeatures;

use super::VkError;
use super::ffi::{PFN_vkGetDeviceProcAddr, VkDevice, VkImageView, VkResult, VkSampler, load_device_fn};

pub type Header = [u32; 8];

pub const SAMPLERS: u32 = 4096;
pub const LOWEST_HEAP: usize = 32 << 20;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ImageHeaders {
    headers: [Header; 2],
    indices: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SamplerHeader {
    header: Header,
    index: u32,
}

type BindResources = unsafe extern "system" fn(VkDevice, u64, u64, u64) -> VkResult;
type BindSamplers = unsafe extern "system" fn(VkDevice, u64, u64, *mut *mut Header) -> VkResult;
type GetImageHeaders = unsafe extern "system" fn(VkDevice, VkImageView, *mut ImageHeaders);
type GetSamplerHeader = unsafe extern "system" fn(VkDevice, VkSampler, *mut SamplerHeader);
type PlaceSampler = unsafe extern "system" fn(VkDevice, VkSampler, u32) -> VkResult;

fn stamped(mut header: Header, index: u32) -> Header {
    if header == [0; 8] {
        return header;
    }
    for (word, from, bits, to) in HEADER_STAMP {
        let mask = (1 << bits) - 1;
        header[word] = header[word] & !(mask << from) | (index >> to & mask) << from;
    }
    header[HEADER_MARK] |= 1 << 31;
    header
}

pub struct NativeHeap {
    device: VkDevice,
    bind_resources: BindResources,
    bind_samplers: BindSamplers,
    get_image_headers: GetImageHeaders,
    sampler_header: GetSamplerHeader,
    place_sampler: PlaceSampler,
}

impl NativeHeap {
    pub(super) fn load(get: PFN_vkGetDeviceProcAddr, device: VkDevice) -> Option<Self> {
        type Features = unsafe extern "system" fn(VkDevice) -> u32;
        // SAFETY: the driver answers these names only with functions of these shapes.
        unsafe {
            let features = load_device_fn::<Features>(get, device, c"vkGetNvkFeaturesPENGVIN")?(device);
            if !NvkFeatures(features).has(NvkFeatures::TEXTURE_MIRROR) {
                return None;
            }
            Some(Self {
                device,
                bind_resources: load_device_fn(get, device, c"vkBindResourceHeapPENGVIN")?,
                bind_samplers: load_device_fn(get, device, c"vkBindSamplerHeapPENGVIN")?,
                get_image_headers: load_device_fn(get, device, c"vkGetImageHeadersPENGVIN")?,
                sampler_header: load_device_fn(get, device, c"vkGetSamplerHeaderPENGVIN")?,
                place_sampler: load_device_fn(get, device, c"vkPlaceSamplerPENGVIN")?,
            })
        }
    }

    pub fn bind_resources(&self, start: u64, bytes: u64, window: u64) -> Result<(), VkError> {
        VkError::check("vkBindResourceHeapPENGVIN", unsafe {
            (self.bind_resources)(self.device, start, bytes, window)
        })
    }

    pub fn bind_samplers(&self, start: u64, bytes: u64) -> Result<*mut Header, VkError> {
        let mut map = std::ptr::null_mut();
        VkError::check("vkBindSamplerHeapPENGVIN", unsafe {
            (self.bind_samplers)(self.device, start, bytes, &mut map)
        })?;
        Ok(map)
    }

    fn image_headers(&self, view: VkImageView) -> ImageHeaders {
        let mut out = ImageHeaders::default();
        unsafe { (self.get_image_headers)(self.device, view, &mut out) };
        out
    }

    pub fn image(&self, view: VkImageView, storage: bool) -> Header {
        let ImageHeaders { headers, indices } = self.image_headers(view);
        stamped(headers[usize::from(storage)], indices[usize::from(storage)])
    }

    pub fn written_image(&self, view: VkImageView, atomics: VkImageView) -> Header {
        stamped(self.image_headers(view).headers[1], self.image_headers(atomics).indices[1])
    }

    pub fn sampler(&self, sampler: VkSampler) -> Header {
        let mut out = SamplerHeader::default();
        unsafe { (self.sampler_header)(self.device, sampler, &mut out) };
        out.header
    }

    pub fn place_sampler(&self, sampler: VkSampler, index: u32) -> Result<(), VkError> {
        VkError::check("vkPlaceSamplerPENGVIN", unsafe {
            (self.place_sampler)(self.device, sampler, index)
        })
    }
}

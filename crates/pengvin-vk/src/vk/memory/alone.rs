use super::*;
use crate::vk::ffi::{
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, VkImage,
    VkImageMemoryRequirementsInfo2, VkMemoryDedicatedAllocateInfo, VkMemoryDedicatedRequirements, VkMemoryRequirements2,
};

pengvin_core::switch!(
    pub(super) TARGETS_ALONE = "dev.gpu.targets_alone", NvidiaAndNvk, Launch,
    "Gives each render target memory of its own: 2 MiB pages on NVIDIA's driver, compression on NVK."
);

pengvin_core::switch!(
    COMPRESSED_DEPTH = "dev.gpu.compressed_depth", NvidiaAndNvk, Launch,
    "Gives depth memory of its own on every card where NVK compresses it, also on those too small to do so for all render targets."
);
pengvin_core::switch!(
    COMPRESSED_ON_12_GB = "dev.gpu.compressed_on_12_gb", NvidiaAndNvk, Launch,
    "Gives render targets memory of their own on 12 GB cards too, where NVK compresses them. Off, only from 14 GiB up."
);

const TWELVE_GB: std::ops::Range<u64> = 11 << 10..14 << 10;

pub(super) fn compresses_on_12_gb(ctx: &VkContext, local_mib: u64) -> bool {
    TARGETS_ALONE.on() && COMPRESSED_ON_12_GB.on() && ctx.host().compresses_alone() && TWELVE_GB.contains(&local_mib)
}

pub fn compresses_depth(ctx: &VkContext) -> bool {
    TARGETS_ALONE.on() && COMPRESSED_DEPTH.on() && ctx.host().compresses_alone()
}

pub(super) const BLOCK: u64 = u64::MAX - 1;
const LEAST: u64 = 1 << 20;

pub fn allocate_alone(ctx: &'static VkContext, image: VkImage, reqs: &VkMemoryRequirements, what: ImageUse) -> Option<Allocation> {
    if !TARGETS_ALONE.on() || what == ImageUse::Sampled || reqs.size < LEAST {
        return None;
    }
    let kind = card_only_type(ctx, reqs.memoryTypeBits)?;
    let heap = heap(ctx);
    let depth = what == ImageUse::Depth && compresses_depth(ctx);
    if heap.title.is_some() && !depth && !targets_on_card(ctx) || !prefers(ctx, image) || !ctx.device_local_fits(kind, reqs.size) {
        return None;
    }
    let alone = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: std::ptr::null(),
        image,
        buffer: VK_NULL_HANDLE,
    };
    let info = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const alone).cast(),
        allocationSize: reqs.size,
        memoryTypeIndex: kind,
    };
    let mut memory = VK_NULL_HANDLE;
    crate::footprint::site(crate::footprint::Site::ImageBlock);
    if unsafe { (ctx.dev.allocate_memory)(ctx.device, &info, std::ptr::null(), &mut memory) } != VK_SUCCESS {
        return None;
    }
    let allocation = Allocation {
        memory,
        offset: 0,
        size: reqs.size,
        memory_type: kind,
        address: 0,
        window: 0,
        block: BLOCK,
        unknown: Vec::new(),
        zeroed: false,
        aliasable: false,
        used_for: None,
        target_in_ram: false,
    };
    Some(heap.counted(allocation, what))
}

fn prefers(ctx: &VkContext, image: VkImage) -> bool {
    let info = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: std::ptr::null(),
        image,
    };
    let mut alone = VkMemoryDedicatedRequirements {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        pNext: std::ptr::null_mut(),
        prefersDedicatedAllocation: 0,
        requiresDedicatedAllocation: 0,
    };
    let mut reqs = VkMemoryRequirements2 {
        sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        pNext: (&raw mut alone).cast(),
        memoryRequirements: VkMemoryRequirements::default(),
    };
    unsafe { (ctx.dev.get_image_memory_requirements2)(ctx.device, &info, &mut reqs) };
    alone.prefersDedicatedAllocation != 0
}

impl Heap {
    pub(super) fn free_alone(&self, allocation: &Allocation) {
        unsafe { (self.ctx.dev.free_memory)(self.ctx.device, allocation.memory, std::ptr::null()) };
    }
}

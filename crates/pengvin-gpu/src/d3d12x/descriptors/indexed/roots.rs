use std::ptr::null;

use pengvin_shader::spirv::{MOST_CONSTANT_BYTES, ROOT_BINDINGS, ROOT_SET, ROOTS_PER_KIND};

use super::heap::Heap;
use crate::vk::{VkBufferAlloc, VkContext, VkError, ffi::*};

pengvin_core::switch!(pub(crate) ROOT_BUFFERS = "dev.gpu.root_buffers", Never, Launch, "Shaders read the title's constants and structured buffers through bindings of the card, not through addresses.");
pengvin_core::switch!(pub(crate) VIEW_FACTS = "dev.gpu.view_facts", Never, Launch, "Shaders trust what the title's programs say of each buffer and image, and stop asking the descriptor.");

pub(crate) const CONSTANT_ALIGN: u64 = 64;
pub(crate) const BUFFER_ALIGN: u64 = 16;

pub(crate) struct Roots {
    ctx: &'static VkContext,
    pub(super) layout: VkDescriptorSetLayout,
    push: Option<PFN_vkCmdPushDescriptorSetKHR>,
    heap: Option<&'static Heap>,
    zeros: VkBufferAlloc,
}

const fn kind(binding: u32) -> VkDescriptorType {
    if binding < ROOTS_PER_KIND { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER } else { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
}

impl Roots {
    pub(super) fn in_heap(ctx: &'static VkContext, heap: &'static Heap) -> Result<Self, VkError> {
        Ok(Self { ctx, layout: VK_NULL_HANDLE, push: None, heap: Some(heap), zeros: zeros(ctx)? })
    }

    pub(super) fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let limits = &ctx.properties.limits;
        let push = ctx.dev.cmd_push_descriptor_set_khr.filter(|_| ctx.extensions.push_descriptor)
            .ok_or_else(|| VkError::Unsupported("VK_KHR_push_descriptor".into()))?;
        if limits.max_bound_descriptor_sets <= ROOT_SET
            || limits.min_uniform_buffer_offset_alignment > CONSTANT_ALIGN
            || limits.min_storage_buffer_offset_alignment > BUFFER_ALIGN
            || limits.max_uniform_buffer_range < MOST_CONSTANT_BYTES
            || limits.max_per_stage_descriptor_uniform_buffers <= ROOTS_PER_KIND
            || limits.max_per_stage_descriptor_storage_buffers < ROOTS_PER_KIND
        {
            return Err(VkError::Unsupported("root buffer limits".into()));
        }
        let bindings: Vec<_> = (0..ROOT_BINDINGS)
            .map(|binding| VkDescriptorSetLayoutBinding {
                binding,
                descriptorType: kind(binding),
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            })
            .collect();
        let zeros = zeros(ctx)?;
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut layout = VK_NULL_HANDLE;
        VkError::check("vkCreateDescriptorSetLayout(roots)", unsafe {
            (ctx.dev.create_descriptor_set_layout)(ctx.device, &info, null(), &mut layout)
        })?;
        Ok(Self { ctx, layout, push: Some(push), heap: None, zeros })
    }

    pub(crate) fn heap(&self) -> Option<&'static Heap> {
        self.heap
    }

    pub(crate) fn nothing_at(&self) -> u64 {
        self.zeros.device_address
    }

    pub(crate) fn nothing(&self) -> VkDescriptorBufferInfo {
        VkDescriptorBufferInfo { buffer: self.zeros.buffer, offset: 0, range: u64::from(MOST_CONSTANT_BYTES) }
    }

    pub(crate) fn write(binding: u8, buffer: &VkDescriptorBufferInfo) -> VkWriteDescriptorSet {
        super::descriptor(VK_NULL_HANDLE, binding.into(), 0, kind(binding.into()), null(), buffer)
    }

    pub(crate) fn push(&self, cmd: VkCommandBuffer, bind_point: u32, layout: VkPipelineLayout, writes: &[VkWriteDescriptorSet]) {
        // SAFETY: `cmd` is recording and `layout` has this set at `ROOT_SET`.
        if let Some(push) = self.push {
            unsafe { push(cmd, bind_point, layout, ROOT_SET, writes.len() as u32, writes.as_ptr()) };
        }
    }
}

fn zeros(ctx: &'static VkContext) -> Result<VkBufferAlloc, VkError> {
    let zeros = ctx.create_shared_buffer(
        u64::from(MOST_CONSTANT_BYTES),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true,
    )?;
    // SAFETY: the buffer is mapped whole and no card work names it yet.
    unsafe { zeros.mapped.write_bytes(0, MOST_CONSTANT_BYTES as usize) };
    Ok(zeros)
}

impl Drop for Roots {
    fn drop(&mut self) {
        // SAFETY: the layout is this table's own and the device outlives it.
        unsafe { (self.ctx.dev.destroy_descriptor_set_layout)(self.ctx.device, self.layout, null()) };
    }
}

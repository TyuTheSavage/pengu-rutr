use std::ptr::null;

use pengvin_shader::spirv::texel;

use crate::vk::{VkContext, VkError, ffi::*};

pub(super) struct Table {
    ctx: &'static VkContext,
    pub(super) layout: VkDescriptorSetLayout,
    pool: VkDescriptorPool,
    pub(super) set: VkDescriptorSet,
    views: Vec<VkBufferView>,
    destroy: PFN_vkDestroyBufferView,
}

impl Table {
    pub(super) fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let mut counts = [0u32; 3];
        for window in texel::windows() {
            counts[window.class as usize] += window.count();
        }
        let reads = counts.iter().sum::<u32>();
        let writes = counts[1] + counts[2];
        let total = reads + writes;
        let limits = &ctx.properties.limits;
        let indexed = &ctx.descriptor_indexing.limits;
        let sampled = super::image_slots(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, u32::MAX) + reads;
        let storage = super::image_slots(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, u32::MAX) + writes;
        let all = sampled + storage + 1;
        if !ctx.descriptor_indexing.texel_buffers
            || limits.max_texel_buffer_elements < 1 << texel::LOG_TEXELS
            || limits.max_bound_descriptor_sets <= texel::SET
            || limits.max_per_stage_descriptor_sampled_images < reads
            || limits.max_descriptor_set_sampled_images < reads
            || limits.max_per_stage_descriptor_storage_images < writes
            || limits.max_descriptor_set_storage_images < writes
            || indexed.max_per_stage_descriptor_update_after_bind_storage_images < storage
            || indexed.max_descriptor_set_update_after_bind_storage_images < storage
            || limits.max_per_stage_resources < total
            || indexed.max_per_stage_descriptor_update_after_bind_sampled_images < sampled
            || indexed.max_descriptor_set_update_after_bind_sampled_images < sampled
            || indexed.max_per_stage_update_after_bind_resources < all
            || crate::um::SPACE != (texel::START as usize, texel::END as usize)
        {
            return Err(VkError::Unsupported("texel buffer address windows".into()));
        }
        let proc = ctx.inst.get_device_proc_addr;
        let device = ctx.device;
        let create = unsafe { load_device_fn::<PFN_vkCreateBufferView>(proc, device, c"vkCreateBufferView") }
            .ok_or_else(|| VkError::Unsupported("vkCreateBufferView".into()))?;
        let destroy = unsafe { load_device_fn::<PFN_vkDestroyBufferView>(proc, device, c"vkDestroyBufferView") }
            .ok_or_else(|| VkError::Unsupported("vkDestroyBufferView".into()))?;
        let mut table = Self {
            ctx,
            layout: VK_NULL_HANDLE,
            pool: VK_NULL_HANDLE,
            set: VK_NULL_HANDLE,
            views: Vec::with_capacity(reads as usize),
            destroy,
        };
        let bindings: [_; 5] = std::array::from_fn(|i| VkDescriptorSetLayoutBinding {
            binding: i as u32,
            descriptorType: if i < 3 { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER } else { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER },
            descriptorCount: counts[if i < 3 { i } else { i - 2 }],
            stageFlags: VK_SHADER_STAGE_ALL,
            pImmutableSamplers: null(),
        });
        let layout = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        VkError::check("vkCreateDescriptorSetLayout(texels)", unsafe {
            (ctx.dev.create_descriptor_set_layout)(device, &layout, null(), &mut table.layout)
        })?;
        let sizes = [
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, descriptorCount: reads },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, descriptorCount: writes },
        ];
        let pool = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        VkError::check("vkCreateDescriptorPool(texels)", unsafe {
            (ctx.dev.create_descriptor_pool)(device, &pool, null(), &mut table.pool)
        })?;
        table.set = super::allocate_set(ctx, table.pool, table.layout)?;
        for binding in &bindings[..3] {
            let first = table.views.len();
            for window in texel::windows().filter(|w| w.class == binding.binding) {
                let mut properties = VkFormatProperties::default();
                unsafe { (ctx.inst.get_physical_device_format_properties)(ctx.physical_device, window.vk_format, &mut properties) };
                let required = VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT
                    | if window.class == 0 { 0 } else { VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT };
                if properties.bufferFeatures & required != required {
                    return Err(VkError::Unsupported(format!("texel buffer format {}", window.vk_format)));
                }
                for k in 0..window.count() {
                    let at = texel::START + u64::from(k) * window.bytes();
                    let range = window.bytes().min(texel::END - at);
                    let (buffer, offset) = crate::um::identity_buffer_at(at, range)
                        .ok_or_else(|| VkError::Unsupported(format!("no buffer at {at:#x} for {range} bytes")))?;
                    let info = VkBufferViewCreateInfo {
                        sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
                        pNext: null(),
                        flags: 0,
                        buffer,
                        format: window.vk_format,
                        offset,
                        range,
                    };
                    let mut view = VK_NULL_HANDLE;
                    VkError::check("vkCreateBufferView(texels)", unsafe { create(device, &info, null(), &mut view) })?;
                    table.views.push(view);
                }
            }
            let mut write = super::descriptor(table.set, binding.binding, 0, binding.descriptorType, null(), null());
            write.descriptorCount = binding.descriptorCount;
            write.pTexelBufferView = table.views[first..].as_ptr();
            unsafe { (ctx.dev.update_descriptor_sets)(device, 1, &write, 0, null()) };
            if binding.binding != 0 {
                write.dstBinding = binding.binding + 2;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                unsafe { (ctx.dev.update_descriptor_sets)(device, 1, &write, 0, null()) };
            }
        }
        Ok(table)
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        let ctx = self.ctx;
        unsafe {
            (ctx.dev.destroy_descriptor_pool)(ctx.device, self.pool, null());
            (ctx.dev.destroy_descriptor_set_layout)(ctx.device, self.layout, null());
            for view in self.views.drain(..) {
                (self.destroy)(ctx.device, view, null());
            }
        }
    }
}

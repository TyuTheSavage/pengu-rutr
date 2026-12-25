use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::{VkBufferAlloc, VkContext, VkError};
use pengvin_shader::spirv::indexed_abi::{BINDING_GLOBALS, RuntimeGlobals};

/// A rebased title's memory: one arena, title address `a` at byte `a` of it, and the uniform with the arena's
/// device address that the translated shaders read at set 0. Holds what `new` has made so far, so that dropping it
/// after a failed step frees exactly that.
pub struct Arena {
    ctx: &'static VkContext,
    arena: Option<VkBufferAlloc>,
    globals: Option<VkBufferAlloc>,
    pub layout: VkDescriptorSetLayout,
    pool: VkDescriptorPool,
    pub set: VkDescriptorSet,
}

impl Arena {
    pub fn new(
        ctx: &'static VkContext,
        runs: &[(u64, &[u8])],
        space: u64,
        stages: VkFlags,
        arrays: &[(u32, VkDescriptorType, u32)],
    ) -> Result<Self, VkError> {
        let mut arena = Self {
            ctx,
            arena: None,
            globals: None,
            layout: VK_NULL_HANDLE,
            pool: VK_NULL_HANDLE,
            set: VK_NULL_HANDLE,
        };
        let size = runs
            .iter()
            .map(|&(at, bytes)| at + bytes.len() as u64)
            .fold(space, u64::max);
        let coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let arena_gpu_va = arena.arena.insert(ctx.create_buffer(
            size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            coherent,
            true,
        )?).device_address;
        let mapped = arena.mapped();
        let globals = arena.globals.insert(ctx.create_buffer(
            size_of::<RuntimeGlobals>() as u64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            coherent,
            false,
        )?);
        unsafe {
            mapped.write_bytes(0, size as usize);
            for &(at, bytes) in runs {
                mapped
                    .add(at as usize)
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            globals
                .mapped
                .cast::<RuntimeGlobals>()
                .write(RuntimeGlobals {
                    arena_gpu_va,
                    space_size: size,
                    ..RuntimeGlobals::default()
                });
        }
        let bindings: Vec<VkDescriptorSetLayoutBinding> =
            std::iter::once((BINDING_GLOBALS, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1))
                .chain(arrays.iter().copied())
                .map(|(binding, kind, count)| VkDescriptorSetLayoutBinding {
                    binding,
                    descriptorType: kind,
                    descriptorCount: count,
                    stageFlags: stages,
                    pImmutableSamplers: std::ptr::null(),
                })
                .collect();
        let late = !arrays.is_empty();
        let bound = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
        let flags: Vec<_> = (0..bindings.len()).map(|k| if k == 0 { 0 } else { bound }).collect();
        let flags_info = VkDescriptorSetLayoutBindingFlagsCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            pNext: std::ptr::null(),
            bindingCount: flags.len() as u32,
            pBindingFlags: flags.as_ptr(),
        };
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: if late { (&raw const flags_info).cast() } else { std::ptr::null() },
            flags: if late { VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT } else { 0 },
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        VkError::check("vkCreateDescriptorSetLayout", unsafe {
            (ctx.dev.create_descriptor_set_layout)(
                ctx.device,
                &info,
                std::ptr::null(),
                &mut arena.layout,
            )
        })?;
        let sizes: Vec<VkDescriptorPoolSize> = bindings
            .iter()
            .map(|b| VkDescriptorPoolSize { r#type: b.descriptorType, descriptorCount: b.descriptorCount })
            .collect();
        let info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: if late { VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT } else { 0 },
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        VkError::check("vkCreateDescriptorPool", unsafe {
            (ctx.dev.create_descriptor_pool)(ctx.device, &info, std::ptr::null(), &mut arena.pool)
        })?;
        let info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            descriptorPool: arena.pool,
            descriptorSetCount: 1,
            pSetLayouts: &arena.layout,
        };
        VkError::check("vkAllocateDescriptorSets", unsafe {
            (ctx.dev.allocate_descriptor_sets)(ctx.device, &info, &mut arena.set)
        })?;
        let globals = arena.globals.as_ref().unwrap();
        let buffer = VkDescriptorBufferInfo {
            buffer: globals.buffer,
            offset: 0,
            range: globals.size,
        };
        let write = VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: arena.set,
            dstBinding: BINDING_GLOBALS,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            pImageInfo: std::ptr::null(),
            pBufferInfo: &buffer,
            pTexelBufferView: std::ptr::null(),
        };
        unsafe { (ctx.dev.update_descriptor_sets)(ctx.device, 1, &write, 0, std::ptr::null()) };
        Ok(arena)
    }

    pub fn mapped(&self) -> *mut u8 {
        self.arena.as_ref().unwrap().mapped
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        let ctx = self.ctx;
        // Vulkan ignores a null pool or layout, what a failed `new` leaves; the pool frees its set.
        unsafe {
            (ctx.dev.destroy_descriptor_pool)(ctx.device, self.pool, std::ptr::null());
            (ctx.dev.destroy_descriptor_set_layout)(ctx.device, self.layout, std::ptr::null());
        }
    }
}

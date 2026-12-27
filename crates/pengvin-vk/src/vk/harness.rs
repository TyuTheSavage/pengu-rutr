use std::ffi::c_void;

use pengvin_shader::harness::PUSH_DWORDS;

use super::compute::Compute;
use super::graphics::{self, Pass};
use ash::vk;
use super::context::{PipelineLayout, PushLayout, VkBufferAlloc, VkContext};
use super::image::{NativeImage, NativeImageDesc};
use super::ffi::*;
use super::VkError;

pub struct Runner {
    ctx: &'static VkContext,
    layout: PipelineLayout<'static>,
    on_cpu: pengvin_probe::Mutex<std::collections::HashMap<VkDeviceMemory, usize>>,
}

pub struct Native(Compute);

pub struct Background {
    memory: VkDeviceMemory,
    block: u64,
}

pub struct Scattered {
    pub base: u64,
    pub slice: usize,
    pub span: u64,
    pub count: usize,
}

unsafe impl Send for Scattered {}
unsafe impl Sync for Scattered {}

impl Scattered {
    pub fn at(&self, k: usize) -> u64 {
        self.base + k as u64 * self.span
    }

    #[allow(clippy::mut_from_ref)]
    pub fn slot(&self, k: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.at(k) as *mut u8, self.slice) }
    }
}

impl Runner {
    pub fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        Self::with_set_layouts(ctx, &[])
    }

    pub fn with_set_layouts(ctx: &'static VkContext, sets: &[VkDescriptorSetLayout]) -> Result<Self, VkError> {
        let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 256 };
        let layout = ctx.pipeline_layout(sets, &[range])?;
        Ok(Self { ctx, layout, on_cpu: Default::default() })
    }

    pub fn context(&self) -> &'static VkContext {
        self.ctx
    }

    pub fn pipeline(&self, spirv: &[u32], wave64: bool) -> Result<VkPipeline, VkError> {
        self.build(spirv, if wave64 { 64 } else { 32 }, self.layout.raw, 0)
    }

    pub fn pipeline_for_target(
        &self,
        spirv: &[u32],
        wave64: bool,
        target: &pengvin_shader::Target,
    ) -> Result<VkPipeline, VkError> {
        self.pipeline_with(spirv, wave64, target, 0)
    }

    pub fn pipeline_with(
        &self,
        spirv: &[u32],
        wave64: bool,
        target: &pengvin_shader::Target,
        flags: VkFlags,
    ) -> Result<VkPipeline, VkError> {
        self.build(spirv, super::host::wave_lanes(wave64, target.wave64), self.layout.raw, flags)
    }

    fn build(&self, spirv: &[u32], lanes: u32, layout: VkPipelineLayout, flags: VkFlags) -> Result<VkPipeline, VkError> {
        let size = self.ctx.subgroup(VK_SHADER_STAGE_COMPUTE_BIT, lanes);
        if size.is_none() && !self.ctx.subgroups.fixed(lanes) {
            return Err(VkError::Unsupported(format!("compute subgroups of {lanes} lanes")));
        }
        self.ctx.compute_variant(spirv, layout, VK_NULL_HANDLE, flags, size)
    }

    fn inputs(&self, seen: &[Seen], stages: VkFlags) -> Result<PushLayout, VkError> {
        let bindings: Vec<_> = seen.iter().map(|s| VkDescriptorSetLayoutBinding {
            binding: s.binding,
            descriptorType: s.held.kind(),
            descriptorCount: 1,
            stageFlags: stages,
            pImmutableSamplers: std::ptr::null(),
        }).collect();
        self.ctx.push_layout(&bindings, &[])
    }

    pub fn native(&self, spirv: &[u32], lanes: u32, seen: &[Seen]) -> Result<Native, VkError> {
        let layout = self.inputs(seen, VK_SHADER_STAGE_COMPUTE_BIT)?;
        let pipeline = self.build(spirv, lanes, layout.raw, 0)?;
        Ok(Native(Compute { layout, pipeline }))
    }

    pub fn dispatch_native(&self, native: &Native, seen: &[Seen], groups: [u32; 3]) -> Result<(), VkError> {
        self.ctx.submit_one_shot(self.ctx.compute_queue(), |cmd| self.record_native(cmd, native, seen, groups))
    }

    pub fn record_native(&self, cmd: VkCommandBuffer, native: &Native, seen: &[Seen], groups: [u32; 3]) -> Result<(), VkError> {
        let held = described(seen);
        let writes = written(seen, &held);
        unsafe { native.0.dispatch(cmd, &writes, &[], groups) };
        Ok(())
    }

    pub fn time_title(
        &self,
        pipeline: VkPipeline,
        push: &[u32; 64],
        groups: [u32; 3],
        warmup: u32,
        iters: u32,
    ) -> Result<Vec<f64>, VkError> {
        self.time_compute(warmup, iters, |cmd| {
            self.record_title(cmd, pipeline, push, groups);
        })
    }

    pub fn time_native(
        &self,
        native: &Native,
        seen: &[Seen],
        groups: [u32; 3],
        warmup: u32,
        iters: u32,
    ) -> Result<Vec<f64>, VkError> {
        let held = described(seen);
        let writes = written(seen, &held);
        self.time_compute(warmup, iters, |cmd| unsafe { native.0.dispatch(cmd, &writes, &[], groups) })
    }

    fn time_compute(
        &self,
        warmup: u32,
        iters: u32,
        emit: impl FnMut(VkCommandBuffer),
    ) -> Result<Vec<f64>, VkError> {
        if iters == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.ctx;
        if ctx.timestamp_bits(ctx.compute_queue().family()) == 0 || ctx.properties.limits.timestamp_period <= 0.0 {
            return Err(VkError::Unsupported(
                "compute queue does not support timestamps".into(),
            ));
        }
        let barrier = VkMemoryBarrier2::between(
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
        );
        self.time_passes(
            ctx.compute_queue(), warmup, iters, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            |_| {}, emit, |cmd| unsafe { ctx.barriers(cmd, &[barrier], &[], &[]) },
        )
    }

    fn time_passes(
        &self, queue: &super::VkQueueHandle, warmup: u32, iters: u32, end: VkFlags64,
        prepare: impl FnOnce(VkCommandBuffer), mut pass: impl FnMut(VkCommandBuffer),
        after: impl Fn(VkCommandBuffer),
    ) -> Result<Vec<f64>, VkError> {
        let ctx = self.ctx;
        let count = iters.checked_mul(2).ok_or_else(|| VkError::InvalidArgument("too many timing iterations".into()))?;
        let pool = super::Timestamps::new(ctx, count)?;
        let pool = ctx.submit_one_shot(queue, |cmd| {
            prepare(cmd);
            unsafe { (ctx.dev.cmd_reset_query_pool)(cmd, pool.raw, 0, count) };
            for _ in 0..warmup {
                pass(cmd);
                after(cmd);
            }
            for i in 0..iters {
                unsafe { (ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool.raw, 2 * i) };
                pass(cmd);
                unsafe { (ctx.dev.cmd_write_timestamp2)(cmd, end, pool.raw, 2 * i + 1) };
                after(cmd);
            }
            Ok(pool)
        })?;
        let mut stamps = vec![0; count as usize];
        VkError::check("vkGetQueryPoolResults(timestamp)", pool.read(0, &mut stamps, VK_QUERY_RESULT_WAIT_BIT))?;
        let period = f64::from(ctx.properties.limits.timestamp_period);
        let bits = ctx.timestamp_bits(queue.family());
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        Ok(stamps.as_chunks::<2>().0.iter()
            .map(|[start, end]| (end.wrapping_sub(*start) & mask) as f64 * period)
            .collect())
    }

    pub fn destroy_native(&self, native: Native) {
        drop(native);
    }

    pub fn bound_buffer(&self, bytes: usize) -> Result<VkBufferAlloc, VkError> {
        self.ctx.create_buffer(
            bytes.max(64) as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            false,
        )
    }

    pub fn texel_view(&self, buffer: &VkBufferAlloc, format: VkFormat, offset: u64, range: u64) -> Result<VkBufferView, VkError> {
        let ctx = self.ctx;
        let create: PFN_vkCreateBufferView = unsafe { load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkCreateBufferView") }
            .ok_or_else(|| VkError::Unsupported("vkCreateBufferView".into()))?;
        let info = VkBufferViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            buffer: buffer.buffer,
            format,
            offset,
            range,
        };
        let mut view = VK_NULL_HANDLE;
        VkError::check("vkCreateBufferView(harness)", unsafe { create(ctx.device, &info, std::ptr::null(), &mut view) })?;
        Ok(view)
    }

    pub fn destroy_texel_view(&self, view: VkBufferView) {
        let ctx = self.ctx;
        if let Some(destroy) = unsafe { load_device_fn::<PFN_vkDestroyBufferView>(ctx.inst.get_device_proc_addr, ctx.device, c"vkDestroyBufferView") } {
            unsafe { destroy(ctx.device, view, std::ptr::null()) };
        }
    }

    pub fn destroy(&self, pipeline: VkPipeline) {
        unsafe { (self.ctx.dev.destroy_pipeline)(self.ctx.device, pipeline, std::ptr::null()) };
    }

    pub fn buffer(&self, bytes: usize) -> Result<VkBufferAlloc, VkError> {
        self.ctx.create_buffer(
            bytes.max(64) as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
        )
    }

    pub fn dispatch(&self, pipeline: VkPipeline, push: &[u32; PUSH_DWORDS as usize], waves: u32) -> Result<(), VkError> {
        let ctx = self.ctx;
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            unsafe {
                (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                (ctx.dev.cmd_push_constants)(cmd, self.layout.raw, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * PUSH_DWORDS, push.as_ptr().cast());
                (ctx.dev.cmd_dispatch)(cmd, waves, 1, 1);
            }
            Ok(())
        })
    }

    /// Runs `pipeline` once; its writes are visible to the host when this returns.
    pub fn dispatch_title(&self, pipeline: VkPipeline, push: &[u32; 64], groups: [u32; 3]) -> Result<(), VkError> {
        let ctx = self.ctx;
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            self.record_title(cmd, pipeline, push, groups);
            ctx.compute_to_host(cmd);
            Ok(())
        })
    }

    pub fn dispatch_title_readback(
        &self,
        pipeline: VkPipeline,
        push: &[u32; 64],
        groups: [u32; 3],
        set: VkDescriptorSet,
    ) -> Result<(), VkError> {
        let ctx = self.ctx;
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            unsafe {
                (ctx.dev.cmd_bind_descriptor_sets)(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.layout.raw, 0, 1, &set, 0, std::ptr::null(),
                );
            }
            self.record_title(cmd, pipeline, push, groups);
            ctx.compute_to_host(cmd);
            Ok(())
        })
    }

    fn record_title(&self, cmd: VkCommandBuffer, pipeline: VkPipeline, push: &[u32; 64], groups: [u32; 3]) {
        let ctx = self.ctx;
        unsafe {
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (ctx.dev.cmd_push_constants)(cmd, self.layout.raw, VK_SHADER_STAGE_COMPUTE_BIT, 0, 256, push.as_ptr().cast());
            (ctx.dev.cmd_dispatch)(cmd, groups[0], groups[1], groups[2]);
        }
    }

    pub fn place(&self, runs: &[(u64, Vec<u8>)]) -> Result<(), VkError> {
        let memory = self.exportable(runs.iter().map(|r| r.1.len()).sum::<usize>().max(4096))?;
        let mut offset = 0u64;
        for (at, bytes) in runs {
            self.show(memory, offset, bytes.len(), *at)?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), *at as *mut u8, bytes.len()) };
            offset += bytes.len() as u64;
        }
        Ok(())
    }

    pub fn unplace(&self, at: u64, len: usize) -> Result<(), VkError> {
        if self.ctx.on_cpu() {
            return match unsafe { libc::munmap(at as *mut c_void, len) } {
                0 => Ok(()),
                _ => Err(VkError::InvalidArgument(format!("munmap at {at:#x}: {}", std::io::Error::last_os_error()))),
            };
        }
        let anchor = self.ctx.um_anchor()?;
        self.ctx.alias_unmap(anchor, at as *mut c_void, len as u64, 0)?;
        self.ctx.alias_bind(None, 0, len as u64, at as *mut c_void)
    }

    pub fn declare(&self, space: (u64, u64)) -> Result<(), VkError> {
        if self.ctx.on_cpu() {
            return Ok(());
        }
        self.ctx.declare_identity_space(space.0 as usize, (space.1 - space.0) as usize, false).map(|_| ())
    }

    pub fn declare_with_bvh64(&self, space: (u64, u64)) -> Result<bool, VkError> {
        if self.ctx.on_cpu() {
            return Ok(false);
        }
        self.ctx.declare_identity_space(space.0 as usize, (space.1 - space.0) as usize, true)
    }

    fn exportable(&self, bytes: usize) -> Result<VkDeviceMemory, VkError> {
        let ctx = self.ctx;
        let kind = ctx
            .find_memory_type(
                u32::MAX,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            )
            .ok_or_else(|| VkError::Unsupported("host-visible memory".into()))?;
        let export = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const export).cast(),
            allocationSize: bytes as u64,
            memoryTypeIndex: kind,
        };
        let mut memory = VK_NULL_HANDLE;
        VkError::check("vkAllocateMemory(harness)", unsafe {
            (ctx.dev.allocate_memory)(ctx.device, &info, std::ptr::null(), &mut memory)
        })?;
        if ctx.on_cpu() {
            let mut mapped = std::ptr::null_mut();
            VkError::check("vkMapMemory(harness)", unsafe {
                (ctx.dev.map_memory)(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mut mapped)
            })?;
            self.on_cpu.lock().unwrap().insert(memory, mapped as usize);
        }
        Ok(memory)
    }

    fn show(&self, memory: VkDeviceMemory, offset: u64, len: usize, at: u64) -> Result<(), VkError> {
        if let Some(&mapped) = self.on_cpu.lock().unwrap().get(&memory) {
            let again = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
            let from = (mapped + offset as usize) as *mut c_void;
            let shown = unsafe { libc::mremap(from, 0, len.next_multiple_of(4096), again, at as *mut c_void) };
            return if shown as u64 == at {
                Ok(())
            } else {
                Err(VkError::InvalidArgument(format!("memory at {at:#x}: {}", std::io::Error::last_os_error())))
            };
        }
        let out = self.ctx.alias_map(memory, offset, len as u64, at as *mut c_void, 0, VK_MEMORY_ALIAS_READ_WRITE_RADV)?;
        if out as u64 != at {
            return Err(VkError::InvalidArgument(format!("memory asked at {at:#x} landed at {:#x}", out as u64)));
        }
        // The tag reaches the CPU only in ABI 2; without this the card's walks read nothing
        // (`0x5a5a_5a5a`) at a range the harness placed here.
        self.ctx.alias_bind(Some(memory), offset, len as u64, at as *mut c_void)
    }

    pub fn repeat(&self, block: &[u8], span: (u64, u64), hole: (u64, u64)) -> Result<Background, VkError> {
        let memory = self.exportable(block.len())?;
        let mut at = span.0;
        let mut filled = false;
        while at < span.1 {
            if at < hole.0 || at >= hole.1 {
                self.show(memory, 0, block.len(), at)?;
                if !filled {
                    unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), at as *mut u8, block.len()) };
                    filled = true;
                }
            }
            at += block.len() as u64;
        }
        Ok(Background { memory, block: block.len() as u64 })
    }

    pub fn scatter(&self, base: u64, count: usize, slice: usize, span: u64, background: &Background) -> Result<Scattered, VkError> {
        let memory = self.exportable(count * slice)?;
        for k in 0..count {
            let at = base + k as u64 * span;
            self.show(memory, (k * slice) as u64, slice, at)?;
            let mut pad = at + slice as u64;
            let end = at + span;
            while pad < end {
                let offset = pad % background.block;
                let len = (background.block - offset).min(end - pad);
                self.show(background.memory, offset, len as usize, pad)?;
                pad += len;
            }
        }
        Ok(Scattered { base, slice, span, count })
    }

}

pub const STAGE_TASK: VkFlags = 0x40;
pub const STAGE_MESH: VkFlags = 0x80;
pub const SAMPLED: VkImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

pub struct Shader<'a> {
    pub stage: VkFlags,
    pub lanes: Option<u32>,
    pub words: &'a [u32],
}

pub struct Canvas {
    ctx: &'static VkContext,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    kinds: Vec<Sampled>,
    colours: Vec<NativeImage>,
    depth: Option<NativeImage>,
    views: Vec<VkImageView>,
    back: Vec<VkBufferAlloc>,
}

#[cfg(test)]
impl Canvas {
    pub(super) fn colour(&self) -> (VkImage, VkImageView) {
        (self.colours[0].image, self.views[0])
    }

    pub(super) fn capture(&self, draw: impl FnOnce(VkCommandBuffer, VkImage, VkImageView, VkExtent2D)) -> Vec<u8> {
        let (image, view) = self.colour();
        let extent = VkExtent2D { width: self.width, height: self.height };
        let back = &self.back[0];
        self.ctx.submit_one_shot(self.ctx.graphics_queue(), |cmd| {
            draw(cmd, image, view, extent);
            let region = VkBufferImageCopy2::packed(
                0, VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0), [self.width, self.height, 1],
            );
            unsafe { self.ctx.image_to_buffer(cmd, (image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), back.buffer, &[region]) };
            self.ctx.copy_to_host(cmd);
            Ok(())
        }).unwrap();
        unsafe { std::slice::from_raw_parts(back.mapped, back.size as usize) }.to_vec()
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        for &view in &self.views {
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) };
        }
    }
}

#[derive(Clone, Copy)]
pub enum Call {
    Vertices { count: u32, instances: u32 },
    Mesh([u32; 3]),
}

pub enum Held<'a> {
    Uniform(&'a VkBufferAlloc),
    Storage(&'a VkBufferAlloc),
    Image(VkImageView),
    Written(VkImageView),
    Sampler(VkSampler),
    Texels(VkBufferView),
    WrittenTexels(VkBufferView),
    AccelerationStructure(VkAccelerationStructureKHR),
}

pub struct Seen<'a> {
    pub binding: u32,
    pub held: Held<'a>,
}

impl Held<'_> {
    fn kind(&self) -> VkDescriptorType {
        match self {
            Held::Uniform(_) => VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            Held::Storage(_) => VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            Held::Image(_) => VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            Held::Written(_) => VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            Held::Sampler(_) => VK_DESCRIPTOR_TYPE_SAMPLER,
            Held::Texels(_) => VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            Held::WrittenTexels(_) => VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            Held::AccelerationStructure(_) => VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        }
    }
}

struct Described {
    buffers: Vec<VkDescriptorBufferInfo>,
    images: Vec<VkDescriptorImageInfo>,
    views: Vec<VkBufferView>,
    _as_handles: Box<[VkAccelerationStructureKHR]>,
    as_writes: Box<[VkWriteDescriptorSetAccelerationStructureKHR]>,
}

fn described(seen: &[Seen]) -> Described {
    let buffers = seen
        .iter()
        .map(|s| match s.held {
            Held::Uniform(b) | Held::Storage(b) => VkDescriptorBufferInfo { buffer: b.buffer, offset: 0, range: b.size },
            _ => VkDescriptorBufferInfo { buffer: VK_NULL_HANDLE, offset: 0, range: 0 },
        })
        .collect();
    let images = seen
        .iter()
        .map(|s| match s.held {
            Held::Image(view) => VkDescriptorImageInfo { sampler: VK_NULL_HANDLE, imageView: view, imageLayout: SAMPLED },
            Held::Written(view) => VkDescriptorImageInfo { sampler: VK_NULL_HANDLE, imageView: view, imageLayout: VK_IMAGE_LAYOUT_GENERAL },
            Held::Sampler(sampler) => VkDescriptorImageInfo { sampler, imageView: VK_NULL_HANDLE, imageLayout: VK_IMAGE_LAYOUT_UNDEFINED },
            _ => VkDescriptorImageInfo { sampler: VK_NULL_HANDLE, imageView: VK_NULL_HANDLE, imageLayout: VK_IMAGE_LAYOUT_UNDEFINED },
        })
        .collect();
    let views = seen
        .iter()
        .map(|s| match s.held {
            Held::Texels(view) | Held::WrittenTexels(view) => view,
            _ => VK_NULL_HANDLE,
        })
        .collect();
    let as_handles: Box<[VkAccelerationStructureKHR]> = seen
        .iter()
        .map(|s| match s.held {
            Held::AccelerationStructure(handle) => handle,
            _ => VK_NULL_HANDLE,
        })
        .collect();
    let as_writes: Box<[VkWriteDescriptorSetAccelerationStructureKHR]> = (0..seen.len())
        .map(|k| VkWriteDescriptorSetAccelerationStructureKHR {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            pNext: std::ptr::null(),
            accelerationStructureCount: 1,
            pAccelerationStructures: &as_handles[k],
        })
        .collect();
    Described { buffers, images, views, _as_handles: as_handles, as_writes }
}

fn written(seen: &[Seen], held: &Described) -> Vec<VkWriteDescriptorSet> {
    seen.iter()
        .enumerate()
        .map(|(k, s)| {
            let is_as = matches!(s.held, Held::AccelerationStructure(_));
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: if is_as { (&raw const held.as_writes[k]).cast() } else { std::ptr::null() },
                dstSet: VK_NULL_HANDLE,
                dstBinding: s.binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: s.held.kind(),
                pImageInfo: &held.images[k],
                pBufferInfo: &held.buffers[k],
                pTexelBufferView: &held.views[k],
            }
        })
        .collect()
}

enum DrawInputs {
    Title(PipelineLayout<'static>, VkDescriptorSet),
    Native(PushLayout),
}

impl DrawInputs {
    fn title(ctx: &'static VkContext, sets: &[VkDescriptorSetLayout], set: VkDescriptorSet) -> Result<Self, VkError> {
        let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_ALL, offset: 0, size: 256 };
        Ok(Self::Title(ctx.pipeline_layout(sets, &[range])?, set))
    }

    fn layout(&self) -> &PipelineLayout<'static> {
        match self {
            Self::Title(layout, _) => layout,
            Self::Native(layout) => layout,
        }
    }

    unsafe fn bind(&self, cmd: VkCommandBuffer, writes: &[VkWriteDescriptorSet]) {
        match self {
            Self::Title(layout, set) if *set != VK_NULL_HANDLE => unsafe {
                (layout.ctx.dev.cmd_bind_descriptor_sets)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout.raw, 0, 1, set, 0, std::ptr::null());
            },
            Self::Native(layout) if !writes.is_empty() => unsafe { layout.write(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, writes) },
            _ => {}
        }
    }
}

pub struct Drawn {
    pub pipeline: VkPipeline,
    inputs: DrawInputs,
}

impl Drawn {
    pub fn with_stencil(
        ctx: &'static VkContext,
        stages: &[Shader],
        colours: &[NativeImage],
        depth: &NativeImage,
        compare: u32,
        reference: u32,
    ) -> Result<Self, VkError> {
        let pass = Pass::Scene {
            depth: depth.format_info.vk_format,
            compare,
            stencil: Some(reference),
            samples: 1,
        };
        let inputs = DrawInputs::title(ctx, &[], VK_NULL_HANDLE)?;
        Self::build(inputs, stages, stages.iter().map(|s| s.lanes), colours, pass)
    }

    fn build(
        inputs: DrawInputs,
        stages: &[Shader],
        sizes: impl Iterator<Item = Option<u32>>,
        colours: &[NativeImage],
        pass: Pass,
    ) -> Result<Self, VkError> {
        let layout = inputs.layout();
        let mut groups: Vec<_> = sizes.map(|n| n.map(|n| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(n)
        })).collect();
        let modules: Vec<_> = stages.iter().map(|s| layout.ctx.shader(s.words)).collect::<Result<_, _>>()?;
        let stages: Vec<_> = stages.iter().zip(&modules).zip(&mut groups).map(|((s, module), group)| {
            let stage = graphics::stage(s.stage, module.raw);
            match group {
                Some(g) => stage.push_next(g),
                None => stage,
            }
        }).collect();
        let formats: Vec<_> = colours.iter().map(|c| vk::Format::from_raw(c.format_info.vk_format as i32)).collect();
        let pipeline = layout.graphics(&stages, &formats, pass)?;
        Ok(Self { pipeline, inputs })
    }

    pub fn layout(&self) -> VkPipelineLayout {
        self.inputs.layout().raw
    }
}

impl Drop for Drawn {
    fn drop(&mut self) {
        let ctx = self.inputs.layout().ctx;
        unsafe { (ctx.dev.destroy_pipeline)(ctx.device, self.pipeline, std::ptr::null()) };
    }
}

type DrawMeshTasks = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);

#[derive(Clone, Copy, PartialEq)]
enum Sampled {
    Float,
    Unsigned,
    Signed,
}

impl Sampled {
    fn of(dxgi: u32) -> Self {
        match dxgi {
            3 | 12 | 30 | 42 => Sampled::Unsigned,
            4 | 14 => Sampled::Signed,
            _ => Sampled::Float,
        }
    }
}

fn every_sample(kind: Sampled, width: u32, samples: u32) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 41, 0];
    let mut op = |code: u32, args: &[u32]| {
        w.push(((args.len() as u32 + 1) << 16) | code);
        w.extend_from_slice(args);
    };
    let sampled = match kind {
        Sampled::Float => 5,
        Sampled::Unsigned => 3,
        Sampled::Signed => 4,
    };
    op(17, &[1]);
    op(14, &[0, 1]);
    op(15, &[5, 23, 0x6e69_616d, 0, 19]);
    op(16, &[23, 17, 64, 1, 1]);
    op(71, &[19, 11, 28]);
    op(71, &[13, 34, 0]);
    op(71, &[13, 33, 0]);
    op(71, &[17, 34, 0]);
    op(71, &[17, 33, 1]);
    op(71, &[14, 6, 16]);
    op(71, &[15, 2]);
    op(72, &[15, 0, 35, 0]);
    op(19, &[1]);
    op(33, &[2, 1]);
    op(21, &[3, 32, 0]);
    op(21, &[4, 32, 1]);
    op(22, &[5, 32]);
    let vector = if kind == Sampled::Unsigned { 8 } else { 7 };
    if vector == 7 {
        op(23, &[7, sampled, 4]);
    }
    op(23, &[8, 3, 4]);
    op(23, &[9, 3, 3]);
    op(23, &[10, 4, 2]);
    op(25, &[11, sampled, 1, 0, 0, 1, 1, 0]);
    op(32, &[12, 0, 11]);
    op(59, &[12, 13, 0]);
    op(29, &[14, 8]);
    op(30, &[15, 14]);
    op(32, &[16, 12, 15]);
    op(59, &[16, 17, 12]);
    op(32, &[18, 1, 9]);
    op(59, &[18, 19, 1]);
    op(32, &[20, 12, 8]);
    op(43, &[3, 21, 0]);
    op(43, &[3, 22, width]);
    op(43, &[3, 37, samples]);
    op(54, &[1, 23, 0, 2]);
    op(248, &[24]);
    op(61, &[9, 25, 19]);
    op(81, &[3, 26, 25, 0]);
    op(81, &[3, 27, 25, 1]);
    op(137, &[3, 28, 26, 22]);
    op(134, &[3, 29, 26, 22]);
    op(124, &[4, 30, 28]);
    op(124, &[4, 31, 29]);
    op(80, &[10, 32, 30, 31]);
    op(124, &[4, 33, 27]);
    op(61, &[11, 34, 13]);
    op(95, &[vector, 35, 34, 32, 0x40, 33]);
    let stored = if kind == Sampled::Unsigned {
        35
    } else {
        op(124, &[8, 36, 35]);
        36
    };
    op(132, &[3, 38, 26, 37]);
    op(128, &[3, 39, 38, 27]);
    op(65, &[20, 40, 17, 21, 39]);
    op(62, &[40, stored]);
    op(253, &[]);
    op(56, &[]);
    w
}

impl Runner {
    pub fn canvas(&self, colours: &[u32], depth: Option<u32>, width: u32, height: u32) -> Result<Canvas, VkError> {
        self.sampled_canvas(colours, depth, width, height, 1)
    }

    pub fn sampled_canvas(&self, colours: &[u32], depth: Option<u32>, width: u32, height: u32, samples: u32) -> Result<Canvas, VkError> {
        let ctx = self.ctx;
        let samples = samples.max(1);
        let kinds = colours.iter().map(|&f| Sampled::of(f)).chain(depth.map(|_| Sampled::Float)).collect();
        let mut canvas = Canvas { ctx, width, height, samples, kinds, colours: Vec::new(), depth: None, views: Vec::new(), back: Vec::new() };
        let whole = |aspect: VkFlags| VkImageSubresourceRange::whole(aspect, 1, 1);
        let back = |element: u32| {
            if samples > 1 {
                self.bound_buffer((width * height * samples * 16) as usize)
            } else {
                self.read_back(u64::from(width * height * element))
            }
        };
        for &format in colours {
            let image = NativeImage::create(ctx, NativeImageDesc { samples, ..NativeImageDesc::render_target(format, width, height) })?;
            canvas.back.push(back(image.format_info.element_bytes)?);
            canvas.views.push(image.create_custom_view(
                VK_IMAGE_VIEW_TYPE_2D,
                image.format_info.vk_format,
                VkComponentMapping::default(),
                whole(VK_IMAGE_ASPECT_COLOR_BIT),
            )?);
            canvas.colours.push(image);
        }
        if let Some(format) = depth {
            let image = NativeImage::create(ctx, NativeImageDesc { samples, ..NativeImageDesc::depth_stencil(format, width, height) })?;
            canvas.back.push(back(4)?);
            canvas.views.push(image.create_custom_view(
                VK_IMAGE_VIEW_TYPE_2D,
                image.format_info.vk_format,
                VkComponentMapping::default(),
                whole(image.format_info.aspect_mask()),
            )?);
            canvas.depth = Some(image);
        }
        Ok(canvas)
    }

    fn read_back(&self, bytes: u64) -> Result<VkBufferAlloc, VkError> {
        self.ctx.create_buffer(
            bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            false,
        )
    }

    pub fn texture(&self, desc: NativeImageDesc, texels: &[u8]) -> Result<NativeImage, VkError> {
        self.upload(desc, texels, false)
    }

    pub fn written(&self, desc: NativeImageDesc, texels: &[u8]) -> Result<NativeImage, VkError> {
        self.upload(desc, texels, true)
    }

    fn upload(&self, desc: NativeImageDesc, texels: &[u8], storage: bool) -> Result<NativeImage, VkError> {
        let ctx = self.ctx;
        let (queue, layout, stage, access) = if storage {
            (
                ctx.compute_queue(),
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            )
        } else {
            (ctx.graphics_queue(), SAMPLED, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)
        };
        let image = NativeImage::create(ctx, desc)?;
        let aspect = image.format_info.aspect_mask();
        let staging = self.read_back(texels.len().max(64) as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(texels.as_ptr(), staging.mapped, texels.len()) };
        let element = u64::from(image.format_info.element_bytes);
        let mut regions = Vec::new();
        let mut offset = 0u64;
        for mip in 0..desc.mip_levels {
            let (w, h, d) = image.mip_extent(mip);
            regions.push(VkBufferImageCopy2::packed(
                offset,
                VkImageSubresourceLayers {
                    aspectMask: aspect,
                    mipLevel: mip,
                    baseArrayLayer: 0,
                    layerCount: desc.array_layers,
                },
                [w, h, d],
            ));
            offset += u64::from(w) * u64::from(h) * u64::from(d) * u64::from(desc.array_layers) * element;
        }
        if offset as usize > texels.len() {
            return Err(VkError::InvalidArgument(format!("a texture of {offset} bytes given {}", texels.len())));
        }
        let copied = ctx.submit_one_shot(queue, |cmd| {
            super::cmd_transition_image(
                ctx,
                cmd,
                image.image,
                aspect,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
            );
            unsafe { ctx.buffer_to_image(cmd, staging.buffer, (image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), &regions) };
            super::cmd_transition_image(
                ctx,
                cmd,
                image.image,
                aspect,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                layout,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                stage,
                access,
            );
            Ok(())
        });
        copied.map(|()| image)
    }

    pub fn read_image(&self, image: &NativeImage) -> Result<Vec<u8>, VkError> {
        let ctx = self.ctx;
        let (w, h, d) = image.mip_extent(0);
        let bytes = u64::from(w) * u64::from(h) * u64::from(d) * u64::from(image.format_info.element_bytes);
        let back = self.read_back(bytes)?;
        let aspect = image.format_info.aspect_mask();
        let copied = ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            super::cmd_transition_image(
                ctx,
                cmd,
                image.image,
                aspect,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            let region = VkBufferImageCopy2::packed(0, VkImageSubresourceLayers::single(aspect, 0, 0), [w, h, d]);
            unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_GENERAL), back.buffer, &[region]) };
            ctx.copy_to_host(cmd);
            Ok(())
        });
        let out = copied.map(|()| unsafe { std::slice::from_raw_parts(back.mapped, bytes as usize) }.to_vec());
        out
    }

    pub fn drawn_title(&self, stages: &[Shader], canvas: &Canvas) -> Result<Drawn, VkError> {
        self.title_inputs(stages, canvas, &[], VK_NULL_HANDLE)
    }

    /// A title draw whose shaders read set 0, such as the globals of a rebased title: `layout` and `set` stay the
    /// caller's, and every draw binds `set`.
    pub fn drawn_title_bound(
        &self,
        stages: &[Shader],
        canvas: &Canvas,
        layout: VkDescriptorSetLayout,
        set: VkDescriptorSet,
    ) -> Result<Drawn, VkError> {
        self.title_inputs(stages, canvas, &[layout], set)
    }

    fn title_inputs(&self, stages: &[Shader], canvas: &Canvas, sets: &[VkDescriptorSetLayout], set: VkDescriptorSet) -> Result<Drawn, VkError> {
        self.drawn(stages, canvas, DrawInputs::title(self.ctx, sets, set)?)
    }

    pub fn drawn_native(&self, stages: &[Shader], canvas: &Canvas, seen: &[Seen]) -> Result<Drawn, VkError> {
        let layout = self.inputs(seen, VK_SHADER_STAGE_ALL)?;
        self.drawn(stages, canvas, DrawInputs::Native(layout))
    }

    fn drawn(&self, stages: &[Shader], canvas: &Canvas, inputs: DrawInputs) -> Result<Drawn, VkError> {
        let pass = Pass::Scene {
            depth: canvas.depth.as_ref().map_or(VK_FORMAT_UNDEFINED, |d| d.format_info.vk_format),
            compare: VK_COMPARE_OP_LESS,
            stencil: None,
            samples: canvas.samples,
        };
        let sizes = stages.iter().map(|s| s.lanes.and_then(|n| self.ctx.subgroups.required(s.stage, n)));
        Drawn::build(inputs, stages, sizes, &canvas.colours, pass)
    }

    pub fn destroy_drawn(&self, drawn: Drawn) {
        drop(drawn);
    }

    /// GPU time of `draws`, a list of title mesh draws, in ns: each of `iters` passes clears the depth canvas and
    /// records every draw in one render pass between two timestamps, after `warmup` untimed passes.
    pub fn time_title_draws(
        &self,
        drawn: &Drawn,
        canvas: &Canvas,
        draws: &[([u32; 64], [u32; 3])],
        warmup: u32,
        iters: u32,
    ) -> Result<Vec<f64>, VkError> {
        let ctx = self.ctx;
        let mesh_tasks: DrawMeshTasks = unsafe { load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkCmdDrawMeshTasksEXT") }
            .ok_or_else(|| VkError::Unsupported("mesh shaders".into()))?;
        if ctx.timestamp_bits(ctx.graphics_queue().family()) == 0 || ctx.properties.limits.timestamp_period <= 0.0 {
            return Err(VkError::Unsupported("graphics queue does not support timestamps".into()));
        }
        if iters == 0 || !canvas.colours.is_empty() || canvas.depth.is_none() || canvas.samples > 1 {
            return Err(VkError::InvalidArgument("timing needs iterations and a single-sample depth-only canvas".into()));
        }
        let depth = canvas.depth.as_ref().unwrap();
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: canvas.width, height: canvas.height } };
        let turned = VkViewport { x: 0.0, y: canvas.height as f32, width: canvas.width as f32, height: -(canvas.height as f32), minDepth: 0.0, maxDepth: 1.0 };
        let attachment = VkRenderingAttachmentInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            pNext: std::ptr::null(),
            imageView: canvas.views[0],
            imageLayout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            resolveMode: VK_RESOLVE_MODE_NONE,
            resolveImageView: VK_NULL_HANDLE,
            resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            clearValue: VkClearValue { color: VkClearColorValue { float32: [1.0, 0.0, 0.0, 0.0] } },
        };
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderArea: area,
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: 0,
            pColorAttachments: std::ptr::null(),
            pDepthAttachment: &attachment,
            pStencilAttachment: std::ptr::null(),
        };
        let barrier = VkMemoryBarrier2::between(
            (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
        );
        let pass = |cmd: VkCommandBuffer| unsafe {
            (ctx.dev.cmd_begin_rendering)(cmd, &rendering);
            (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &turned);
            (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawn.pipeline);
            drawn.inputs.bind(cmd, &[]);
            for (push, [x, y, z]) in draws {
                (ctx.dev.cmd_push_constants)(cmd, drawn.layout(), VK_SHADER_STAGE_ALL, 0, 256, push.as_ptr().cast());
                mesh_tasks(cmd, *x, *y, *z);
            }
            (ctx.dev.cmd_end_rendering)(cmd);
            ctx.barriers(cmd, &[barrier], &[], &[]);
        };
        let prepare = |cmd| {
            super::cmd_transition_image(
                ctx,
                cmd,
                depth.image,
                depth.format_info.aspect_mask(),
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            );
        };
        self.time_passes(ctx.graphics_queue(), warmup, iters, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, prepare, pass, |_| {})
    }

    pub fn draw(&self, drawn: &Drawn, canvas: &Canvas, push: Option<&[u32; 64]>, seen: &[Seen], call: &Call) -> Result<Vec<Vec<u8>>, VkError> {
        let ctx = self.ctx;
        let mesh_tasks: Option<DrawMeshTasks> = unsafe { load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkCmdDrawMeshTasksEXT") };
        if matches!(call, Call::Mesh(_)) && mesh_tasks.is_none() {
            return Err(VkError::Unsupported("mesh shaders".into()));
        }
        let held = described(seen);
        let writes = written(seen, &held);
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: canvas.width, height: canvas.height } };
        let turned = VkViewport { x: 0.0, y: canvas.height as f32, width: canvas.width as f32, height: -(canvas.height as f32), minDepth: 0.0, maxDepth: 1.0 };
        let attachment = |view: VkImageView, layout: VkImageLayout, clear: f32| VkRenderingAttachmentInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            pNext: std::ptr::null(),
            imageView: view,
            imageLayout: layout,
            resolveMode: VK_RESOLVE_MODE_NONE,
            resolveImageView: VK_NULL_HANDLE,
            resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            clearValue: VkClearValue { color: VkClearColorValue { float32: [clear, 0.0, 0.0, 0.0] } },
        };
        let colours: Vec<VkRenderingAttachmentInfo> =
            canvas.views[..canvas.colours.len()].iter().map(|&view| attachment(view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0.0)).collect();
        let depth = canvas.depth.as_ref().map(|_| attachment(canvas.views[canvas.colours.len()], VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1.0));
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderArea: area,
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: colours.len() as u32,
            pColorAttachments: colours.as_ptr(),
            pDepthAttachment: depth.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            pStencilAttachment: std::ptr::null(),
        };
        let all: Vec<(&NativeImage, VkFlags, VkImageLayout, &VkBufferAlloc)> = canvas
            .colours
            .iter()
            .map(|c| (c, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL))
            .chain(canvas.depth.iter().map(|d| (d, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)))
            .zip(&canvas.back)
            .map(|((image, aspect, layout), back)| (image, aspect, layout, back))
            .collect();
        if canvas.samples > 1 && !(canvas.width * canvas.height).is_multiple_of(64) {
            return Err(VkError::InvalidArgument(format!("multisampled targets of {}x{} texels, not a multiple of 64", canvas.width, canvas.height)));
        }
        let mut fetches: Vec<(Native, Vec<Seen>)> = Vec::new();
        for (k, (&(_, _, _, back), &kind)) in all.iter().zip(&canvas.kinds).enumerate().filter(|_| canvas.samples > 1) {
            let seen = vec![Seen { binding: 0, held: Held::Image(canvas.views[k]) }, Seen { binding: 1, held: Held::Storage(back) }];
            let native = self.native(&every_sample(kind, canvas.width, canvas.samples), 64, &seen)?;
            fetches.push((native, seen));
        }
        let drawn = ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            for &(image, _, layout, _) in &all {
                super::cmd_transition_image(
                    ctx,
                    cmd,
                    image.image,
                    image.format_info.aspect_mask(),
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    layout,
                    VK_PIPELINE_STAGE_2_NONE,
                    VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                );
            }
            unsafe {
                (ctx.dev.cmd_begin_rendering)(cmd, &rendering);
                (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &turned);
                (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
                (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawn.pipeline);
                if let Some(push) = push {
                    (ctx.dev.cmd_push_constants)(cmd, drawn.layout(), VK_SHADER_STAGE_ALL, 0, 256, push.as_ptr().cast());
                }
                drawn.inputs.bind(cmd, &writes);
                match (*call, mesh_tasks) {
                    (Call::Vertices { count, instances }, _) => (ctx.dev.cmd_draw)(cmd, count, instances, 0, 0),
                    (Call::Mesh([x, y, z]), Some(f)) => f(cmd, x, y, z),
                    (Call::Mesh(_), None) => {}
                }
                (ctx.dev.cmd_end_rendering)(cmd);
            }
            if !fetches.is_empty() {
                for &(image, _, layout, _) in &all {
                    super::cmd_transition_image(
                        ctx,
                        cmd,
                        image.image,
                        image.format_info.aspect_mask(),
                        layout,
                        SAMPLED,
                        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                        VK_ACCESS_2_MEMORY_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    );
                }
                for (native, seen) in &fetches {
                    self.record_native(cmd, native, seen, [canvas.width * canvas.height / 64, canvas.samples, 1])?;
                }
                ctx.compute_to_host(cmd);
                return Ok(());
            }
            for &(image, aspect, layout, back) in &all {
                super::cmd_transition_image(
                    ctx,
                    cmd,
                    image.image,
                    image.format_info.aspect_mask(),
                    layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                    VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                );
                let region = VkBufferImageCopy2::packed(
                    0,
                    VkImageSubresourceLayers::single(aspect, 0, 0),
                    [canvas.width, canvas.height, 1],
                );
                unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), back.buffer, &[region]) };
            }
            ctx.copy_to_host(cmd);
            Ok(())
        });
        drawn?;
        Ok(canvas.back.iter().map(|b| unsafe { std::slice::from_raw_parts(b.mapped, b.size as usize) }.to_vec()).collect())
    }
}

use std::ptr::null;

use smallvec::SmallVec;

use once_cell::sync::OnceCell;
use super::context::{PipelineLayout, PushLayout, VkContext};
use super::ffi::*;
use super::{VkError, probe, shader_words};

pub struct Pipeline<'ctx> {
    ctx: &'ctx VkContext,
    pub raw: VkPipeline,
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_pipeline)(self.ctx.device, self.raw, null()) };
    }
}

impl<'ctx> PipelineLayout<'ctx> {
    pub fn uncached(&self, words: &[u32]) -> Result<Pipeline<'ctx>, VkError> {
        let raw = self.ctx.compute_variant(words, self.raw, VK_NULL_HANDLE, 0, None)?;
        Ok(Pipeline { ctx: self.ctx, raw })
    }

    fn compute(&self, words: &[u32]) -> Result<VkPipeline, VkError> {
        self.ctx.compute_variant(words, self.raw, self.ctx.pipeline_cache(), 0, None)
    }
}

impl std::borrow::Borrow<PipelineLayout<'static>> for PushLayout {
    fn borrow(&self) -> &PipelineLayout<'static> {
        self
    }
}

pub struct Kernels<const N: usize, L = PipelineLayout<'static>> {
    slots: [OnceCell<Pipeline<'static>>; N],
    pub(super) layout: L,
}

impl<const N: usize, L: std::borrow::Borrow<PipelineLayout<'static>>> Kernels<N, L> {
    pub fn new(layout: L) -> Self {
        Self { slots: [const { OnceCell::new() }; N], layout }
    }

    pub fn get(&self, slot: usize, shader: impl FnOnce() -> (Vec<u32>, &'static str)) -> Result<VkPipeline, VkError> {
        let pipe = self.slots[slot].get_or_try_init(|| {
            let layout = self.layout.borrow();
            let (words, label) = shader();
            super::warps::name(&words, label);
            let raw = layout.compute(&words)?;
            probe::ours(label, false, raw, true);
            Ok::<_, VkError>(Pipeline { ctx: layout.ctx, raw })
        })?;
        Ok(pipe.raw)
    }
}

impl<const N: usize> Kernels<N> {
    pub unsafe fn dispatch<T>(&self, cmd: VkCommandBuffer, pipeline: VkPipeline, args: &T, groups: [u32; 3]) {
        let dev = &self.layout.ctx.dev;
        unsafe {
            (dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (dev.cmd_push_constants)(cmd, self.layout.raw, VK_SHADER_STAGE_COMPUTE_BIT, 0, size_of::<T>() as u32, std::ptr::from_ref(args).cast());
            (dev.cmd_dispatch)(cmd, groups[0], groups[1], groups[2]);
        }
    }
}

pub(super) struct Compute {
    pub layout: PushLayout,
    pub pipeline: VkPipeline,
}

impl Drop for Compute {
    fn drop(&mut self) {
        let ctx = self.layout.ctx;
        unsafe { (ctx.dev.destroy_pipeline)(ctx.device, self.pipeline, null()) };
    }
}

impl Compute {
    pub fn new(layout: PushLayout, words: &[u32]) -> Result<Self, VkError> {
        let pipeline = layout.compute(words)?;
        Ok(Self { layout, pipeline })
    }

    pub unsafe fn dispatch(&self, cmd: VkCommandBuffer, writes: &[VkWriteDescriptorSet], constants: &[u32], groups: [u32; 3]) {
        let dev = &self.layout.ctx.dev;
        unsafe {
            (dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline);
            self.layout.write(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, writes);
            if !constants.is_empty() {
                (dev.cmd_push_constants)(cmd, self.layout.raw, VK_SHADER_STAGE_COMPUTE_BIT, 0, size_of_val(constants) as u32, constants.as_ptr().cast());
            }
            (dev.cmd_dispatch)(cmd, groups[0], groups[1], groups[2]);
        }
    }
}

/// The first `SAMPLED` image bindings are read-only sampled images.
pub struct Storage<const IMAGES: usize, const BUFFERS: usize, const WORDS: usize, const SAMPLED: usize = 0>(Compute);

impl<const I: usize, const B: usize, const W: usize, const S: usize> Storage<I, B, W, S> {
    fn kind(index: usize) -> VkDescriptorType {
        if index < S {
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        } else if index < I {
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        } else {
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        }
    }

    pub fn new(ctx: &'static VkContext, shader: &[u8], label: &str) -> Result<Self, VkError> {
        const { assert!(S <= I) }
        let bindings: Vec<_> = (0..I + B).map(|n| VkDescriptorSetLayoutBinding {
            binding: n as u32,
            descriptorType: Self::kind(n),
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: null(),
        }).collect();
        let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: (W * 4) as u32 };
        let layout = ctx.push_layout(&bindings, (W != 0).then_some(range).as_slice())?;
        let words = shader_words(shader);
        super::warps::name(&words, label);
        let pass = Compute::new(layout, &words)?;
        probe::ours(label, false, pass.pipeline, true);
        Ok(Self(pass))
    }

    pub unsafe fn dispatch(&self, cmd: VkCommandBuffer, views: [VkImageView; I], buffers: [VkBuffer; B], constants: [u32; W], groups: [u32; 3]) {
        let images = views.map(|view| VkDescriptorImageInfo { sampler: VK_NULL_HANDLE, imageView: view, imageLayout: VK_IMAGE_LAYOUT_GENERAL });
        let buffers = buffers.map(|buffer| VkDescriptorBufferInfo { buffer, offset: 0, range: VK_WHOLE_SIZE });
        let writes: SmallVec<[_; 6]> = (0..I + B).map(|n| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: null(),
            dstSet: VK_NULL_HANDLE,
            dstBinding: n as u32,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: Self::kind(n),
            pImageInfo: if n < I { &images[n] } else { null() },
            pBufferInfo: if n < I { null() } else { &buffers[n - I] },
            pTexelBufferView: null(),
        }).collect();
        unsafe { self.0.dispatch(cmd, &writes, &constants, groups) };
    }
}

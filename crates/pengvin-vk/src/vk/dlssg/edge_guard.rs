//! Opt-in correction for the paced FSR SDR midpoint, before HUD composition.
use super::*;
use std::ptr::null;

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq)]
struct Depth {
    active: [u32; 2],
    near_over_far: f32,
    inverted: u32,
}

impl Depth {
    fn checked(
        format: VkFormat,
        aspect: VkFlags,
        allocated: [u32; 2],
        v: &Prepare,
    ) -> Option<Self> {
        // These are the single-aspect views made by prepare, including the
        // depth-only view of a combined depth/stencil allocation.
        if !matches!(
            (format, aspect),
            (VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT)
                | (
                    VK_FORMAT_D32_SFLOAT | VK_FORMAT_D32_SFLOAT_S8_UINT,
                    VK_IMAGE_ASPECT_DEPTH_BIT
                )
        ) || (0..2).any(|i| v.render[i] == 0 || v.render[i] > allocated[i])
        {
            return None;
        }

        // FFX can swap the planes for reverse Z. The flag determines
        // which end of device depth is near. Allow a zero far
        // placeholder only with an explicitly infinite projection.
        let infinite = v.upscaler_flags & FFX_DEPTH_INFINITE != 0;
        if [v.near, v.far]
            .iter()
            .any(|&d| d.is_nan() || d < 0. || (!infinite && d == 0.))
        {
            return None;
        }
        let (near, far) = planes(v.near, v.far)?;
        if near == far {
            return None;
        }
        Some(Self {
            active: v.render,
            near_over_far: if infinite { 0. } else { near / far },
            inverted: u32::from(v.upscaler_flags & FFX_DEPTH_INVERTED != 0),
        })
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub(super) struct Params {
    active: [u32; 2],
    scale: [f32; 2],
    depth: Depth,
    correction: u32, // edge_guard.comp: 0 light-only test control, 1 standard, 2 adaptive
    old_scale: [f32; 2],
}
const PUSH: u32 = size_of::<Params>() as u32;
const _: () = assert!(PUSH == 44);

impl Params {
    pub(super) fn new(size: [u32; 2], inputs: &Inputs, v: &Prepare) -> Option<Self> {
        let motion = &inputs.motion;
        if motion.format != VK_FORMAT_R16G16_SFLOAT {
            return None;
        }
        let mut params = Self::checked(
            size,
            motion.size,
            v.render,
            v.upscaler_flags,
            v.motion_scale,
        )?;
        // Leave FSR untouched if we cannot establish surface agreement.
        let d = &inputs.depth;
        params.depth = Depth::checked(d.format, d.aspect, d.size, v)?;
        params.correction = 1;
        Some(params)
    }

    fn checked(
        size: [u32; 2],
        allocated: [u32; 2],
        render: [u32; 2],
        flags: u32,
        scale: [f32; 2],
    ) -> Option<Self> {
        let active = if flags & FFX_DISPLAY_RESOLUTION_MOTION_VECTORS != 0 {
            size
        } else {
            render
        };
        if (0..2).any(|i| {
            active[i] == 0 || active[i] > allocated[i] || !scale[i].is_finite() || scale[i] == 0.
        }) {
            return None;
        }
        Some(Self {
            active,
            scale: std::array::from_fn(|i| scale[i] / active[i] as f32),
            depth: Depth::default(),
            correction: 0,
            old_scale: [0.; 2],
        })
    }
}

const TYPES: [VkDescriptorType; 5] = [
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
];

mod history;
use history::History;

pub(super) struct Pipeline {
    history: Option<History>,
    ctx: &'static VkContext,
    set: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

impl Pipeline {
    pub(super) fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        if !ctx.extensions.push_descriptor || ctx.dev.cmd_push_descriptor_set_khr.is_none() {
            return Err(VkError::Unsupported("push descriptors unavailable".into()));
        }
        let mut p = Self {
            history: None,
            ctx,
            set: 0,
            layout: 0,
            pipeline: 0,
        };
        let vk = &ctx.dev;
        let dev = ctx.device;
        let bindings: [_; TYPES.len()] = std::array::from_fn(|i| VkDescriptorSetLayoutBinding {
            binding: i as u32,
            descriptorType: TYPES[i],
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: null(),
        });
        // SAFETY: the descriptions and their arrays are live for each synchronous
        // creation. Drop owns all successfully created handles, including on error.
        let set = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        VkError::check("FSR edge guard descriptor layout", unsafe {
            (vk.create_descriptor_set_layout)(dev, &set, null(), &mut p.set)
        })?;
        let push = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: PUSH,
        };
        let layout = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &p.set,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &push,
        };
        VkError::check("FSR edge guard pipeline layout", unsafe {
            (vk.create_pipeline_layout)(dev, &layout, null(), &mut p.layout)
        })?;
        let code = builtin!("edge_guard");
        let module_info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            codeSize: code.len() * 4,
            pCode: code.as_ptr(),
        };
        let mut module = 0;
        VkError::check("FSR edge guard shader", unsafe {
            (vk.create_shader_module)(dev, &module_info, null(), &mut module)
        })?;
        let stage = VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: null(),
        };
        let compute = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            stage,
            layout: p.layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let status = unsafe {
            (vk.create_compute_pipelines)(
                dev,
                ctx.pipeline_cache(),
                1,
                &compute,
                null(),
                &mut p.pipeline,
            )
        };
        unsafe { (vk.destroy_shader_module)(dev, module, null()) };
        VkError::check("FSR edge guard pipeline", status)?;
        Ok(p)
    }

    pub(super) fn enable_history(&mut self, slots: usize) {
        self.history = Some(History::new(slots));
    }

    pub(super) fn release(&mut self, slot: usize) {
        if let Some(h) = &mut self.history {
            h.release(slot);
        }
    }

    pub(super) fn discard(&mut self) {
        if let Some(h) = &mut self.history {
            h.discard();
        }
    }

    pub(super) fn record_frame(
        &mut self,
        cmd: VkCommandBuffer,
        out: &OwnImage,
        real: &OwnImage,
        inputs: &Inputs,
        mut params: Params,
        frame: u64,
    ) {
        if let Some(h) = self.history.as_mut() {
            h.pending = Some((frame, params));
            if let Some(scale) = h.scale(frame, params) {
                params.old_scale = scale;
                params.correction = 2;
            }
        }
        self.record(cmd, out, real, inputs, params);
    }

    pub(super) fn finish(&mut self, slot: usize, inputs: &Arc<Inputs>) {
        if let Some(h) = &mut self.history {
            h.finish(slot, inputs);
        }
    }

    fn record(
        &self,
        cmd: VkCommandBuffer,
        out: &OwnImage,
        real: &OwnImage,
        inputs: &Inputs,
        params: Params,
    ) {
        let vk = &self.ctx.dev;
        let Some(bind) = vk.cmd_push_descriptor_set_khr else {
            return;
        };
        // Bind a valid view even on the first frame, after a cut and in Standard.
        let previous = self
            .history
            .as_ref()
            .filter(|_| params.correction == 2)
            .and_then(|h| h.inputs.as_ref())
            .map_or(inputs.motion.view, |i| i.motion.view);
        let views = [
            out.view,
            real.view,
            inputs.motion.view,
            inputs.depth.view,
            previous,
        ]
        .map(|view| VkDescriptorImageInfo {
            sampler: 0,
            imageView: view,
            imageLayout: VK_IMAGE_LAYOUT_GENERAL,
        });
        let writes: [_; TYPES.len()] = std::array::from_fn(|i| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: null(),
            dstSet: 0,
            dstBinding: i as u32,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: TYPES[i],
            pImageInfo: &views[i],
            pBufferInfo: null(),
            pTexelBufferView: null(),
        });
        // SAFETY: the presenter retains all images through submission (and previous inputs
        // until the consuming slot's fence signals). All are in GENERAL; only out is written.
        unsafe {
            (vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline);
            bind(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.layout,
                0,
                writes.len() as u32,
                writes.as_ptr(),
            );
            (vk.cmd_push_constants)(
                cmd,
                self.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                PUSH,
                (&raw const params).cast(),
            );
            (vk.cmd_dispatch)(cmd, out.size[0].div_ceil(8), out.size[1].div_ceil(8), 1);
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let dev = self.ctx.device;
        let vk = &self.ctx.dev;
        // SAFETY: GPU queues that used this pipeline are idle before drop.
        unsafe {
            (vk.destroy_pipeline)(dev, self.pipeline, null());
            (vk.destroy_pipeline_layout)(dev, self.layout, null());
            (vk.destroy_descriptor_set_layout)(dev, self.set, null());
        }
    }
}

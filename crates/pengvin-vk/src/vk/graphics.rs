use super::VkError;
use super::context::{PipelineLayout, PushLayout};
use super::ffi::*;
use ash::vk::{self, Handle};
use smallvec::SmallVec;

pub(super) fn stage(
    kind: VkFlags,
    module: VkShaderModule,
) -> vk::PipelineShaderStageCreateInfo<'static> {
    vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::from_raw(kind))
        .module(vk::ShaderModule::from_raw(module))
        .name(c"main")
}

pub(super) enum Pass {
    Screen {
        over: bool,
    },
    Scene {
        depth: VkFormat,
        compare: u32,
        stencil: Option<u32>,
        samples: u32,
    },
    /// Depth, or one bit of stencil.
    Planes {
        format: VkFormat,
        bit: Option<u32>,
    },
}

impl PipelineLayout<'_> {
    pub(super) fn graphics(
        &self,
        stages: &[vk::PipelineShaderStageCreateInfo<'_>],
        colours: &[vk::Format],
        pass: Pass,
    ) -> Result<VkPipeline, VkError> {
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(colours);
        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut colour = vk::PipelineColorBlendAttachmentState::default()
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let (topology, front, samples) = match pass {
            Pass::Screen { over } => {
                colour = colour
                    .blend_enable(over)
                    .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
                (
                    vk::PrimitiveTopology::TRIANGLE_STRIP,
                    vk::FrontFace::COUNTER_CLOCKWISE,
                    1,
                )
            }
            Pass::Scene {
                depth: format,
                compare,
                stencil,
                samples,
            } => {
                let enabled = format != VK_FORMAT_UNDEFINED;
                let format = vk::Format::from_raw(format as i32);
                rendering = rendering.depth_attachment_format(format);
                depth = depth
                    .depth_test_enable(enabled)
                    .depth_write_enable(enabled)
                    .depth_compare_op(vk::CompareOp::from_raw(compare as i32))
                    .max_depth_bounds(1.0);
                if let Some(reference) = stencil {
                    let face = vk::StencilOpState::default()
                        .pass_op(vk::StencilOp::REPLACE)
                        .compare_op(vk::CompareOp::ALWAYS)
                        .compare_mask(255)
                        .write_mask(255)
                        .reference(reference);
                    depth = depth.stencil_test_enable(true).front(face).back(face);
                    rendering = rendering.stencil_attachment_format(format);
                }
                (
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    vk::FrontFace::CLOCKWISE,
                    samples,
                )
            }
            Pass::Planes { format, bit } => {
                let format = vk::Format::from_raw(format as i32);
                rendering = rendering
                    .depth_attachment_format(format)
                    .stencil_attachment_format(format);
                depth = match bit {
                    None => depth
                        .depth_test_enable(true)
                        .depth_write_enable(true)
                        .depth_compare_op(vk::CompareOp::ALWAYS),
                    Some(bit) => {
                        let face = vk::StencilOpState::default()
                            .pass_op(vk::StencilOp::REPLACE)
                            .compare_op(vk::CompareOp::ALWAYS)
                            .write_mask(bit)
                            .reference(255);
                        depth.stencil_test_enable(true).front(face).back(face)
                    }
                };
                (
                    vk::PrimitiveTopology::TRIANGLE_STRIP,
                    vk::FrontFace::CLOCKWISE,
                    1,
                )
            }
        };
        let attachments = SmallVec::<[_; 8]>::from_elem(colour, colours.len());
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .front_face(front)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(samples));
        let vertex = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .layout(vk::PipelineLayout::from_raw(self.raw))
            .base_pipeline_index(-1)
            .stages(stages)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .push_next(&mut rendering);
        if !stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT)
        {
            info = info
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly);
        }
        if matches!(pass, Pass::Scene { .. } | Pass::Planes { .. }) {
            info = info.depth_stencil_state(&depth);
        }
        let mut pipeline = VK_NULL_HANDLE;
        let result = unsafe {
            (self.ctx.dev.create_graphics_pipelines)(
                self.ctx.device,
                VK_NULL_HANDLE,
                1,
                &info,
                std::ptr::null(),
                &mut pipeline,
            )
        };
        VkError::check("vkCreateGraphicsPipelines", result)?;
        if pipeline == VK_NULL_HANDLE {
            return Err(VkError::Vulkan("vkCreateGraphicsPipelines", result));
        }
        Ok(pipeline)
    }
}

impl PushLayout {
    pub(super) fn screen_pipeline<const N: usize>(
        &self,
        vertex: VkShaderModule,
        fragment: &[u32],
        constants: [u32; N],
        over: bool,
        format: VkFormat,
        name: &str,
    ) -> Result<VkPipeline, VkError> {
        super::warps::name(fragment, name);
        let fragment = self.ctx.shader(fragment)?;
        let entries: [_; N] = std::array::from_fn(|i| vk::SpecializationMapEntry {
            constant_id: i as u32,
            offset: (i * size_of::<u32>()) as u32,
            size: size_of::<u32>(),
        });
        let constants = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(bytemuck::cast_slice(&constants));
        let mut pixel = stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment.raw);
        if N != 0 {
            pixel = pixel.specialization_info(&constants);
        }
        let pipeline = self.graphics(
            &[stage(VK_SHADER_STAGE_VERTEX_BIT, vertex), pixel],
            &[vk::Format::from_raw(format as i32)],
            Pass::Screen { over },
        )?;
        super::probe::ours(name, true, pipeline, true);
        Ok(pipeline)
    }
}

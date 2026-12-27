use std::ptr::null;
use std::sync::OnceLock;

use super::context::PushLayout;
use super::ffi::*;
use super::graphics::{self, Pass};
use super::{VkContext, VkError};
use ash::vk;

pub const FORMAT: VkFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

/// Writes depth and stencil from color images. Stencil is cleared and set one bit at a time, because NVIDIA's drivers offer no stencil export.
pub struct Planes {
    layout: PushLayout,
    depth: VkPipeline,
    bits: [VkPipeline; 8],
}

impl Planes {
    fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let bindings = [0, 1].map(|binding| VkDescriptorSetLayoutBinding {
            binding,
            descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
            pImmutableSamplers: null(),
        });
        let layout = ctx.push_layout(&bindings, &[])?;
        let vertex = ctx.shader(&builtin!("warp_vertex"))?;
        let make = |fragment: &[u32], bit: Option<u32>| {
            let fragment = ctx.shader(fragment)?;
            let value = bit.unwrap_or(0).to_ne_bytes();
            let entries = [vk::SpecializationMapEntry {
                constant_id: 0,
                offset: 0,
                size: size_of::<u32>(),
            }];
            let constant = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&value);
            let pixel = graphics::stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment.raw)
                .specialization_info(&constant);
            layout.graphics(
                &[
                    graphics::stage(VK_SHADER_STAGE_VERTEX_BIT, vertex.raw),
                    pixel,
                ],
                &[],
                Pass::Planes {
                    format: FORMAT,
                    bit,
                },
            )
        };
        let depth = make(&builtin!("depth_plane"), None)?;
        let mut bits = [VK_NULL_HANDLE; 8];
        for (k, pipeline) in bits.iter_mut().enumerate() {
            *pipeline = make(&builtin!("stencil_plane"), Some(1 << k))?;
        }
        Ok(Self {
            layout,
            depth,
            bits,
        })
    }

    /// `from` are the views of the depth and the stencil to write. A plane without one keeps what it has.
    pub fn draw(
        &self,
        cmd: VkCommandBuffer,
        onto: VkImageView,
        extent: VkExtent2D,
        from: [Option<VkImageView>; 2],
    ) {
        let ctx = self.layout.ctx;
        let area = VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent,
        };
        let viewport = VkViewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            minDepth: 0.0,
            maxDepth: 1.0,
        };
        let attachment = |view: Option<VkImageView>, replaced| VkRenderingAttachmentInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            pNext: null(),
            imageView: onto,
            imageLayout: VK_IMAGE_LAYOUT_GENERAL,
            resolveMode: VK_RESOLVE_MODE_NONE,
            resolveImageView: VK_NULL_HANDLE,
            resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            loadOp: if view.is_some() {
                replaced
            } else {
                VK_ATTACHMENT_LOAD_OP_LOAD
            },
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            clearValue: VkClearValue::default(),
        };
        let depth = attachment(from[0], VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        let stencil = attachment(from[1], VK_ATTACHMENT_LOAD_OP_CLEAR);
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: null(),
            flags: 0,
            renderArea: area,
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: 0,
            pColorAttachments: null(),
            pDepthAttachment: &depth,
            pStencilAttachment: &stencil,
        };
        let bind = |binding, view| {
            let image = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                imageView: view,
                imageLayout: VK_IMAGE_LAYOUT_GENERAL,
            };
            let write = VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: null(),
                dstSet: VK_NULL_HANDLE,
                dstBinding: binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                pImageInfo: &image,
                pBufferInfo: null(),
                pTexelBufferView: null(),
            };
            unsafe {
                self.layout
                    .write(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, &[write])
            };
        };
        let draw = |pipeline| unsafe {
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            (ctx.dev.cmd_draw)(cmd, 4, 1, 0, 0);
        };
        unsafe {
            (ctx.dev.cmd_begin_rendering)(cmd, &rendering);
            (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
            (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &viewport);
        }
        if let Some(view) = from[0] {
            bind(0, view);
            draw(self.depth);
        }
        if let Some(view) = from[1] {
            bind(1, view);
            self.bits.into_iter().for_each(draw);
        }
        unsafe { (ctx.dev.cmd_end_rendering)(cmd) };
    }
}

pub fn of(ctx: &'static VkContext) -> Option<&'static Planes> {
    static PLANES: OnceLock<Option<Planes>> = OnceLock::new();
    PLANES
        .get_or_init(|| {
            Planes::new(ctx)
                .inspect_err(|why| tracing::warn!(?why, "depth and stencil are copied, not drawn"))
                .ok()
        })
        .as_ref()
}

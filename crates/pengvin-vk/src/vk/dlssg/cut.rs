use super::*;
use crate::vk::context::PushLayout;
use crate::vk::{VkBufferAlloc, VkError};
use std::ptr::null;

const NGX_RESOURCE_VK_TYPE_BUFFER: u32 = 1;
const BYTES: u32 = 16;

#[repr(C)]
pub(super) struct BufferResource {
    buffer: VkBuffer,
    bytes: u32,
    unused: [u32; 9],
    kind: u32,
    read_write: bool,
}

const _: () = assert!(size_of::<BufferResource>() == size_of::<Resource>());
const _: () =
    assert!(std::mem::offset_of!(BufferResource, kind) == std::mem::offset_of!(Resource, kind));
const _: () = assert!(
    std::mem::offset_of!(BufferResource, read_write) == std::mem::offset_of!(Resource, read_write)
);

pub(super) struct Cut {
    layout: PushLayout,
    word: VkBufferAlloc,
    pipeline: VkPipeline,
}

impl Cut {
    pub(super) fn new(ctx: &'static VkContext, format: VkFormat) -> Result<Self, VkError> {
        let bindings = [
            binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
            binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
        ];
        let layout = ctx.push_layout(&bindings, &[])?;
        let word = ctx.create_buffer(
            u64::from(BYTES),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false,
        )?;
        let mut cut = Self { layout, word, pipeline: VK_NULL_HANDLE };
        let vertex = ctx.shader(&builtin!("cut_vertex"))?;
        cut.pipeline = cut.layout.screen_pipeline(
            vertex.raw,
            &builtin!("cut_pixel"),
            [],
            false,
            format,
            "the rendered frame in a generated frame's place at a scene cut",
        )?;
        Ok(cut)
    }

    pub(super) fn resource(&self) -> Option<BufferResource> {
        Some(BufferResource {
            buffer: self.word.buffer,
            bytes: BYTES,
            unused: [0; 9],
            kind: NGX_RESOURCE_VK_TYPE_BUFFER,
            read_write: true,
        })
    }

    pub(super) fn clear(&self, cmd: VkCommandBuffer) {
        unsafe { (self.layout.ctx.dev.cmd_fill_buffer)(cmd, self.word.buffer, 0, u64::from(BYTES), 0) };
    }

    pub(super) fn record(
        &self,
        cmd: VkCommandBuffer,
        real: (VkImageView, VkImageLayout),
        generated: &OwnImage,
    ) {
        let word = &self.word;
        let ctx = self.layout.ctx;
        let extent = VkExtent2D {
            width: generated.size[0],
            height: generated.size[1],
        };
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
        let attachment = VkRenderingAttachmentInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            pNext: null(),
            imageView: generated.view,
            imageLayout: VK_IMAGE_LAYOUT_GENERAL,
            resolveMode: VK_RESOLVE_MODE_NONE,
            resolveImageView: VK_NULL_HANDLE,
            resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            loadOp: VK_ATTACHMENT_LOAD_OP_LOAD,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            clearValue: VkClearValue::default(),
        };
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: null(),
            flags: 0,
            renderArea: area,
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: 1,
            pColorAttachments: &attachment,
            pDepthAttachment: null(),
            pStencilAttachment: null(),
        };
        let uniform = VkDescriptorBufferInfo {
            buffer: word.buffer,
            offset: 0,
            range: u64::from(BYTES),
        };
        let image = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            imageView: real.0,
            imageLayout: real.1,
        };
        let write =
            |binding,
             descriptor,
             image: *const VkDescriptorImageInfo,
             buffer: *const VkDescriptorBufferInfo| VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: null(),
                dstSet: VK_NULL_HANDLE,
                dstBinding: binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: descriptor,
                pImageInfo: image,
                pBufferInfo: buffer,
                pTexelBufferView: null(),
            };
        let writes = [
            write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, null(), &uniform),
            write(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &image, null()),
        ];
        barrier(ctx, cmd, &[]);
        unsafe {
            (ctx.dev.cmd_begin_rendering)(cmd, &rendering);
            (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
            (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &viewport);
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipeline);
            self.layout.write(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, &writes);
            (ctx.dev.cmd_draw)(cmd, 4, 1, 0, 0);
            (ctx.dev.cmd_end_rendering)(cmd);
        }
        barrier(ctx, cmd, &[]);
    }
}

impl Drop for Cut {
    fn drop(&mut self) {
        let ctx = self.layout.ctx;
        if self.pipeline != VK_NULL_HANDLE {
            unsafe { (ctx.dev.destroy_pipeline)(ctx.device, self.pipeline, null()) };
        }
    }
}

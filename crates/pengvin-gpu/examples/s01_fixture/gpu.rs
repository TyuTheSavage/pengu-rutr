//! Vulkan attachments and pipeline setup shared by the pixel audit examples.
use std::cell::{Ref, RefCell};

use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::{Drawn, Shader, STAGE_MESH};
use pengvin_gpu::vk::{
    NativeImage, NativeImageDesc, VkBufferAlloc, VkContext, VkError, cmd_transition_image,
};

#[path = "../support/spirv.rs"]
mod spv;

pub(super) const SPACE_BASE: u64 = 0x1000_0000;
pub(super) const ARGUMENTS: u64 = SPACE_BASE + 0x30000;
pub(super) const FORMATS: [u32; 6] = [29, 28, 28, 28, 34, 28];

#[repr(C)]
struct IndirectInfo {
    pub(super) kind: u32,
    pub(super) next: *const std::ffi::c_void,
    pub(super) address: u64,
    pub(super) size: u64,
    pub(super) stride: u64,
    pub(super) flags: u32,
    pub(super) draw_count: u32,
}
type Indirect = unsafe extern "system" fn(VkCommandBuffer, *const IndirectInfo);
pub(super) type Pipeline = Drawn;

pub(super) struct Targets {
    pub(super) ctx: &'static VkContext,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) colours: Vec<NativeImage>,
    pub(super) depth: NativeImage,
    pub(super) views: Vec<VkImageView>,
}

impl Targets {
    pub(super) fn area(&self) -> VkRect2D {
        VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent: VkExtent2D {
                width: self.width,
                height: self.height,
            },
        }
    }

    pub(super) fn new(ctx: &'static VkContext, width: u32, height: u32) -> Self {
        let colours: Vec<_> = FORMATS
            .iter()
            .map(|&f| {
                NativeImage::create(ctx, NativeImageDesc::render_target(f, width, height)).unwrap()
            })
            .collect();
        let depth =
            NativeImage::create(ctx, NativeImageDesc::depth_stencil(20, width, height)).unwrap();
        // The default image views have sampled-only usage.
        let views = colours
            .iter()
            .map(|img| {
                img.create_custom_view(
                    VK_IMAGE_VIEW_TYPE_2D,
                    img.format_info.vk_format,
                    VkComponentMapping::default(),
                    VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1),
                )
                .unwrap()
            })
            .collect();
        Self {
            ctx,
            width,
            height,
            colours,
            depth,
            views,
        }
    }

    pub(super) fn transition(&self, ctx: &VkContext, cmd: VkCommandBuffer, to_copy: bool) {
        for img in self.colours.iter().chain([&self.depth]) {
            let layout = if img.format_info.is_depth_stencil() {
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            } else {
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            };
            let gfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
            let write = VK_ACCESS_2_MEMORY_WRITE_BIT;
            if to_copy {
                cmd_transition_image(
                    ctx,
                    cmd,
                    img.image,
                    img.format_info.aspect_mask(),
                    layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    gfx,
                    write,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                );
            } else {
                // A previous iteration may still be reading these images.
                cmd_transition_image(
                    ctx,
                    cmd,
                    img.image,
                    img.format_info.aspect_mask(),
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    layout,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | write,
                    gfx,
                    VK_ACCESS_2_MEMORY_READ_BIT | write,
                );
            }
        }
    }

    pub(super) fn copy(&self, ctx: &VkContext, cmd: VkCommandBuffer, back: VkBuffer, base: u64) {
        self.transition(ctx, cmd, true);
        let plane = u64::from(self.width) * u64::from(self.height) * 4;
        for (i, (image, aspect)) in self
            .colours
            .iter()
            .map(|im| (im, VK_IMAGE_ASPECT_COLOR_BIT))
            .chain([
                (&self.depth, VK_IMAGE_ASPECT_DEPTH_BIT),
                (&self.depth, VK_IMAGE_ASPECT_STENCIL_BIT),
            ])
            .enumerate()
        {
            let region = VkBufferImageCopy2::packed(
                base + i as u64 * plane,
                VkImageSubresourceLayers::single(aspect, 0, 0),
                [self.width, self.height, 1],
            );
            unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), back, &[region]) };
        }
    }
}

impl Drop for Targets {
    fn drop(&mut self) {
        for &view in &self.views {
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) }
        }
    }
}

pub(super) struct Readback {
    ctx: &'static VkContext,
    buffer: RefCell<Option<VkBufferAlloc>>,
}

impl Readback {
    pub(super) fn new(ctx: &'static VkContext) -> Self {
        Self {
            ctx,
            buffer: RefCell::new(None),
        }
    }

    pub(super) fn at_least(&self, bytes: u64) -> Result<Ref<'_, VkBufferAlloc>, VkError> {
        let mut slot = self.buffer.borrow_mut();
        if slot.as_ref().is_none_or(|b| b.size < bytes) {
            *slot = None;
            let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let make = |props| self.ctx.create_buffer(bytes, usage, props, false);
            *slot = Some(make(host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT).or_else(|_| make(host))?);
        }
        drop(slot);
        Ok(Ref::map(self.buffer.borrow(), |b| b.as_ref().unwrap()))
    }
}

pub(super) struct Queries {
    ctx: &'static VkContext,
    pub(super) pool: VkQueryPool,
    count: u32,
}

impl Queries {
    pub(super) fn new(
        ctx: &'static VkContext,
        kind: u32,
        count: u32,
        statistics: VkFlags,
    ) -> Result<Self, VkError> {
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            queryType: kind,
            queryCount: count,
            pipelineStatistics: statistics,
        };
        let mut pool = VK_NULL_HANDLE;
        VkError::check("vkCreateQueryPool", unsafe {
            (ctx.dev.create_query_pool)(ctx.device, &info, std::ptr::null(), &mut pool)
        })?;
        Ok(Self { ctx, pool, count })
    }

    pub(super) fn reset(&self, cmd: VkCommandBuffer) {
        unsafe { (self.ctx.dev.cmd_reset_query_pool)(cmd, self.pool, 0, self.count) };
    }

    pub(super) fn read(&self, out: &mut [u64], stride: u64) -> Result<(), VkError> {
        let flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
        let (ctx, size) = (self.ctx, std::mem::size_of_val(out));
        VkError::check("vkGetQueryPoolResults", unsafe {
            (ctx.dev.get_query_pool_results)(ctx.device, self.pool, 0, self.count, size, out.as_mut_ptr().cast(), stride, flags)
        })
    }
}

impl Drop for Queries {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_query_pool)(self.ctx.device, self.pool, std::ptr::null()) };
    }
}

pub(super) struct Draw<'a> {
    pub(super) pipeline: &'a Pipeline,
    pub(super) area: VkRect2D,
    pub(super) push: [u32; 64],
    pub(super) mask: u8,
    pub(super) draws: u32,
}

pub(super) struct Commands {
    pub(super) ctx: &'static VkContext,
    set_mask: PFN_vkCmdSetQuadMaskPENGVIN,
    indirect: Indirect,
    pub(super) readback: Readback,
}

impl Commands {
    pub(super) fn new(ctx: &'static VkContext) -> Result<Self, &'static str> {
        let find = ctx.inst.get_device_proc_addr;
        unsafe {
            Ok(Self {
                ctx,
                readback: Readback::new(ctx),
                set_mask: load_device_fn(find, ctx.device, c"vkCmdSetQuadMaskPENGVIN")
                    .ok_or("hardware quad mask unavailable")?,
                indirect: load_device_fn(find, ctx.device, c"vkCmdDrawMeshTasksIndirect2EXT")
                    .ok_or("indirect mesh unavailable")?,
            })
        }
    }

    pub(super) fn render<'a>(
        &self,
        cmd: VkCommandBuffer,
        targets: &Targets,
        depth_clear: f32,
        stencil: u32,
        calls: impl IntoIterator<Item = Draw<'a>>,
    ) {
        let ctx = self.ctx;
        let att =
            |view: VkImageView, layout: VkImageLayout, clear: [f32; 4]| VkRenderingAttachmentInfo {
                sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                pNext: std::ptr::null(),
                imageView: view,
                imageLayout: layout,
                resolveMode: VK_RESOLVE_MODE_NONE,
                resolveImageView: VK_NULL_HANDLE,
                resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
                storeOp: VK_ATTACHMENT_STORE_OP_STORE,
                clearValue: VkClearValue {
                    color: VkClearColorValue { float32: clear },
                },
            };
        let colours: [VkRenderingAttachmentInfo; FORMATS.len()] = std::array::from_fn(|i| {
            att(
                targets.views[i],
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                [0.; 4],
            )
        });
        let depth = att(
            targets.depth.dsv_view.unwrap(),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            [depth_clear, f32::from_bits(stencil), 0., 0.],
        );
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderArea: targets.area(),
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: colours.len() as u32,
            pColorAttachments: colours.as_ptr(),
            pDepthAttachment: &depth,
            pStencilAttachment: &depth,
        };

        let args = IndirectInfo {
            kind: 1_000_318_009, // VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR
            next: std::ptr::null(),
            address: pengvin_gpu::um::to_gpu_va(ARGUMENTS),
            size: 12,
            stride: 12,
            flags: 8, // VK_ADDRESS_COMMAND_UNKNOWN_STORAGE_BUFFER_USAGE_BIT_KHR
            draw_count: 1,
        };
        unsafe {
            (ctx.dev.cmd_begin_rendering)(cmd, &rendering);
            for Draw {
                pipeline,
                area,
                push,
                mask,
                draws,
            } in calls
            {
                let vp = VkViewport {
                    x: area.offset.x as f32,
                    y: area.offset.y as f32 + area.extent.height as f32,
                    width: area.extent.width as f32,
                    height: -(area.extent.height as f32),
                    minDepth: 0.0,
                    maxDepth: 1.0,
                };
                let samples = (0..4).fold(0u64, |m, k| {
                    if mask & (1 << k) == 0 {
                        m
                    } else {
                        m | (0xffffu64 << (16 * k))
                    }
                });
                (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &vp);
                (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
                (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline);
                (self.set_mask)(cmd, samples);
                (ctx.dev.cmd_push_constants)(
                    cmd,
                    pipeline.layout(),
                    VK_SHADER_STAGE_ALL,
                    0,
                    256,
                    push.as_ptr().cast(),
                );
                for _ in 0..draws {
                    (self.indirect)(cmd, &args);
                }
            }
            (ctx.dev.cmd_end_rendering)(cmd);
        }
    }
}

pub(super) fn production(dir: &std::path::Path, stage: &str) -> Vec<u32> {
    let bytes =
        std::fs::read(dir.join(format!("production-{stage}.spv"))).expect("production export");
    spv::words(&bytes)
}

pub(super) fn sha256(words: &[u32]) -> String {
    spv::sha256(&spv::bytes(words))
}

pub(super) fn build_pipeline(
    ctx: &'static VkContext,
    targets: &Targets,
    ms_words: &[u32],
    ps_words: &[u32],
    depth_compare: u32,
    stencil_reference: u32,
) -> Result<Pipeline, VkError> {
    let stages = [
        Shader { stage: STAGE_MESH, lanes: Some(64), words: ms_words },
        Shader { stage: VK_SHADER_STAGE_FRAGMENT_BIT, lanes: Some(64), words: ps_words },
    ];
    Drawn::with_stencil(ctx, &stages, &targets.colours, &targets.depth, depth_compare, stencil_reference)
}

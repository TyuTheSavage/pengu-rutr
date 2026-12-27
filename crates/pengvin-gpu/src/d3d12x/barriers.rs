//! Every image stays in `GENERAL`: barriers become Synchronization2 memory dependencies.

use crate::d3d12x::backend::{
    self, QueueKind, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_INDEX_READ_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_2_MEMORY_READ_BIT,
    VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_NONE, VK_ACCESS_2_SHADER_READ_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_UNIFORM_READ_BIT,
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT, VK_PIPELINE_STAGE_2_COPY_BIT,
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_NONE,
    VK_PIPELINE_STAGE_2_RESOLVE_BIT, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
    VkAccessFlags2,
    VkClearColorValue, VkCommandBuffer, VkDependencyInfo, VkImageLayout, VkImageMemoryBarrier2,
    VkImageSubresourceRange, VkMemoryBarrier2, VkPipelineStageFlags2,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
};
use crate::object::This;
use crate::settings::DiscardZero;
use super::frame::pass::{Ask, CARD, EVERYTHING, SHADING};
use crate::vk::ffi::pass::{Stale, Units};
use crate::vk::ffi::{
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
};

pub(super) type Asks = smallvec::SmallVec<[Ask; 4]>;
pub(crate) type Masks = (VkPipelineStageFlags2, VkAccessFlags2, VkPipelineStageFlags2, VkAccessFlags2);

fn exact() -> bool {
    pengvin_core::gpu::nvidia::plan().is_some()
}

pub(crate) const STATE_COMMON: u32 = 0;
pub(crate) const STATE_VERTEX_AND_CBV: u32 = 0x1;
pub(crate) const STATE_INDEX_BUFFER: u32 = 0x2;
pub(crate) const STATE_RENDER_TARGET: u32 = 0x4;
pub(crate) const STATE_UNORDERED_ACCESS: u32 = 0x8;
pub(crate) const STATE_DEPTH_WRITE: u32 = 0x10;
pub(crate) const STATE_DEPTH_READ: u32 = 0x20;
pub(crate) const STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub(crate) const STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const STATE_STREAM_OUT: u32 = 0x100;
pub(crate) const STATE_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const STATE_COPY_DEST: u32 = 0x400;
pub(crate) const STATE_COPY_SOURCE: u32 = 0x800;
pub(crate) const STATE_RESOLVE_DEST: u32 = 0x1000;
pub(crate) const STATE_RESOLVE_SOURCE: u32 = 0x2000;
pub(crate) const STATE_RT_ACCELERATION_STRUCTURE: u32 = 0x40_0000;

#[cfg(test)]
pub(crate) fn state_to_vk(state: u32) -> (VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout) {
    state_to_vk_for(state, crate::host_rt::active())
}

fn state_to_vk_for(
    state: u32,
    host_rt: bool,
) -> (VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout) {
    if state == STATE_COMMON {
        return (
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
        );
    }

    let mut stage = VK_PIPELINE_STAGE_2_NONE;
    let mut access = VK_ACCESS_2_NONE;

    if state & STATE_VERTEX_AND_CBV != 0 {
        stage |= VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
            | PRE_RASTERIZATION
            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        access |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT;
    }
    if state & STATE_INDEX_BUFFER != 0 {
        stage |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
        access |= VK_ACCESS_2_INDEX_READ_BIT;
    }
    if state & STATE_RENDER_TARGET != 0 {
        stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if state & STATE_UNORDERED_ACCESS != 0 {
        stage |= PRE_RASTERIZATION
            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    }
    if state & STATE_DEPTH_WRITE != 0 {
        stage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if state & STATE_DEPTH_READ != 0 {
        stage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if state & STATE_NON_PIXEL_SHADER_RESOURCE != 0 {
        stage |= PRE_RASTERIZATION | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        access |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
        if host_rt {
            stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        }
    }
    if state & STATE_PIXEL_SHADER_RESOURCE != 0 {
        stage |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        access |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    }
    if state & STATE_INDIRECT_ARGUMENT != 0 {
        stage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        access |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    if state & STATE_COPY_DEST != 0 {
        stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if state & STATE_COPY_SOURCE != 0 {
        stage |= VK_PIPELINE_STAGE_2_COPY_BIT;
        access |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    if state & STATE_RESOLVE_DEST != 0 {
        stage |= VK_PIPELINE_STAGE_2_RESOLVE_BIT;
        access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if state & STATE_RESOLVE_SOURCE != 0 {
        stage |= VK_PIPELINE_STAGE_2_RESOLVE_BIT;
        access |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    if state & STATE_RT_ACCELERATION_STRUCTURE != 0 {
        stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        access |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        if host_rt {
            stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            access |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        }
    }
    if state & STATE_STREAM_OUT != 0 {
        stage |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        access |= VK_ACCESS_2_MEMORY_WRITE_BIT;
    }

    if stage == VK_PIPELINE_STAGE_2_NONE {
        stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }

    let layout = if state & STATE_RENDER_TARGET != 0 {
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
    } else if state & STATE_DEPTH_WRITE != 0 {
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else if state & STATE_UNORDERED_ACCESS != 0 {
        VK_IMAGE_LAYOUT_GENERAL
    } else if state & (STATE_COPY_DEST | STATE_RESOLVE_DEST) != 0 {
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
    } else if state & (STATE_COPY_SOURCE | STATE_RESOLVE_SOURCE) != 0 {
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
    } else if state & STATE_DEPTH_READ != 0 {
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else if state & (STATE_PIXEL_SHADER_RESOURCE | STATE_NON_PIXEL_SHADER_RESOURCE) != 0 {
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    } else {
        VK_IMAGE_LAYOUT_GENERAL
    };

    (stage, access, layout)
}

pub(crate) fn emit(cmd: VkCommandBuffer, src_stage: VkPipelineStageFlags2, src_access: VkAccessFlags2, dst_stage: VkPipelineStageFlags2, dst_access: VkAccessFlags2) {
    let mem = VkMemoryBarrier2::between((src_stage, src_access), (dst_stage, dst_access));
    emit_dependency(cmd, Some(mem), &[]);
}

pub(crate) fn emit_images(cmd: VkCommandBuffer, images: &[VkImageMemoryBarrier2]) {
    emit_dependency(cmd, None, images);
}

pub(crate) fn image_barrier(
    src_stage: VkPipelineStageFlags2,
    src_access: VkAccessFlags2,
    dst_stage: VkPipelineStageFlags2,
    dst_access: VkAccessFlags2,
    image: u64,
    subresource_range: VkImageSubresourceRange,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2::transition(
        image,
        subresource_range,
        (VK_IMAGE_LAYOUT_GENERAL, src_stage, src_access),
        (VK_IMAGE_LAYOUT_GENERAL, dst_stage, dst_access),
    )
}

fn emit_dependency(
    cmd: VkCommandBuffer,
    mem: Option<VkMemoryBarrier2>,
    images: &[VkImageMemoryBarrier2],
) {
    if cmd == 0 || (mem.is_none() && images.is_empty()) {
        return;
    }
    let Some(vk) = backend::get() else {
        return;
    };
    unsafe { vk.ctx.barriers(cmd, mem.as_slice(), &[], images) };
}

/// Stage groups with work recorded since the last flushing barrier; starts `ALL` per command buffer since earlier work on the queue may be in flight.
/// `SHADER_WRITE` clears only via a global `VkMemoryBarrier2` carrying a shader write access (RADV `l2_wb_pending`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "frame-work", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct DirtyStages(u16);

impl DirtyStages {
    const GFX_EXEC: u16 = 1 << 0;
    const CS_EXEC: u16 = 1 << 1;
    const SHADER_WRITE: u16 = 1 << 2;

    pub(crate) const GFX_SHADERS: u16 = Self::GFX_EXEC | Self::SHADER_WRITE;
    pub(crate) const COMPUTE: u16 = Self::CS_EXEC | Self::SHADER_WRITE;
    pub(crate) const COLOR_ATT: u16 = 1 << 3;
    pub(crate) const DEPTH_ATT: u16 = 1 << 4;
    pub(crate) const TRANSFER: u16 = 1 << 5;
    pub(crate) const DRAWN_STORAGE: u16 = 1 << 6;
    /// A transfer that reads or writes buffer memory (buffer copies, buffer-image copies,
    /// fills, readbacks, `WriteBufferImmediate`, markers, and GPU timestamps), as opposed to
    /// image-only clears/copies/blits/resolves.
    pub(crate) const BUF_TRANSFER: u16 = 1 << 7;
    /// Work since the last barrier towards the host; only [`Self::show_host`] clears it.
    const UNSEEN: u16 = 1 << 8;

    #[cfg(test)]
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const ALL: Self = Self(
        Self::GFX_SHADERS
            | Self::COMPUTE
            | Self::COLOR_ATT
            | Self::DEPTH_ATT
            | Self::TRANSFER
            | Self::BUF_TRANSFER
            | Self::UNSEEN,
    );

    const SHADER_WRITE_ACCESS: VkAccessFlags2 = VK_ACCESS_2_SHADER_WRITE_BIT
        | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        | VK_ACCESS_2_MEMORY_WRITE_BIT;

    #[inline]
    pub(crate) fn mark(&mut self, bits: u16) {
        self.0 |= bits | Self::UNSEEN;
    }

    /// Whether the host may not see all the card's writes yet; from now on it does.
    pub(crate) fn show_host(&mut self) -> bool {
        let unseen = self.0 & Self::UNSEEN != 0;
        self.0 &= !Self::UNSEEN;
        unseen
    }

    #[inline]
    pub(crate) fn mark_all(&mut self) {
        self.0 |= Self::ALL.0;
    }

    #[inline]
    pub(crate) fn clear_all(&mut self) {
        self.0 &= Self::UNSEEN;
    }

    pub(crate) fn prune(
        self,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) -> Option<(
        VkPipelineStageFlags2,
        VkAccessFlags2,
        VkPipelineStageFlags2,
        VkAccessFlags2,
    )> {
        self.prune_inner(src_stage, src_access, dst_stage, dst_access, true)
    }

    /// Per-image barriers do not set RADV's `l2_wb_pending`, so shader stages are pruned by `GFX_EXEC`/`CS_EXEC` only.
    pub(crate) fn prune_image(
        self,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) -> Option<(
        VkPipelineStageFlags2,
        VkAccessFlags2,
        VkPipelineStageFlags2,
        VkAccessFlags2,
    )> {
        self.prune_inner(src_stage, src_access, dst_stage, dst_access, false)
    }

    fn prune_inner(
        self,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
        for_global_mem: bool,
    ) -> Option<(
        VkPipelineStageFlags2,
        VkAccessFlags2,
        VkPipelineStageFlags2,
        VkAccessFlags2,
    )> {
        if exact() || src_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT != 0 {
            return Some((src_stage, src_access, dst_stage, dst_access));
        }

        let (mut ss, mut sa) = (src_stage, src_access);
        let need_l2_wb_mark =
            for_global_mem && self.0 & Self::SHADER_WRITE != 0 && sa & Self::SHADER_WRITE_ACCESS != 0;
        let has_cs_stage = ss & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT != 0;
        let cs_exec = self.0 & Self::CS_EXEC != 0;
        let gfx_exec = self.0 & Self::GFX_EXEC != 0;

        // If a global `VkMemoryBarrier2` is still needed to arm RADV's `l2_wb_pending`, keep COMPUTE_SHADER_BIT rather than re-emit PS_PARTIAL_FLUSH.
        let cs_needed = cs_exec || (need_l2_wb_mark && !gfx_exec && has_cs_stage);
        let gfx_needed = gfx_exec || (need_l2_wb_mark && !cs_needed);

        if !gfx_needed {
            ss &= !(PRE_RASTERIZATION
                | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
                | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT);
            sa &= !(VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT);
            if ss & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT != 0 {
                ss &= !VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
                if self.0 & Self::COLOR_ATT != 0 {
                    ss |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                }
                if self.0 & Self::DEPTH_ATT != 0 {
                    ss |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                }
            }
        }
        if !cs_needed {
            ss &= !VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        }
        if !gfx_needed && !cs_needed {
            ss &= !VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            sa &= !(VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT
                | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                | VK_ACCESS_2_UNIFORM_READ_BIT
                | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        }
        if self.0 & Self::COLOR_ATT == 0 {
            ss &= !VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            sa &= !(VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        }
        if self.0 & Self::DEPTH_ATT == 0 {
            ss &= !(VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT);
            sa &= !(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }
        if self.0 & Self::TRANSFER == 0 {
            ss &= !(VK_PIPELINE_STAGE_2_COPY_BIT
                | VK_PIPELINE_STAGE_2_CLEAR_BIT
                | VK_PIPELINE_STAGE_2_RESOLVE_BIT
                | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
            sa &= !(VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }

        if ss == VK_PIPELINE_STAGE_2_NONE {
            sa = VK_ACCESS_2_NONE;
            if dst_access == VK_ACCESS_2_NONE && dst_stage & PFP_DST_STAGES == 0 {
                return None;
            }
        }

        Some((ss, sa, dst_stage, dst_access))
    }

    pub(crate) fn update_after_emit(
        &mut self,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
    ) {
        let flushes_shader_writes = src_access & Self::SHADER_WRITE_ACCESS != 0;
        if src_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT != 0 {
            self.0 &= !(Self::GFX_EXEC | Self::CS_EXEC | Self::DRAWN_STORAGE);
            if flushes_shader_writes {
                self.0 &= !Self::SHADER_WRITE;
            }
            if src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0 {
                self.0 &= !(Self::TRANSFER | Self::BUF_TRANSFER);
            }
            if src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) != 0 {
                self.0 &= !Self::COLOR_ATT;
            }
            if src_access & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) != 0 {
                self.0 &= !Self::DEPTH_ATT;
            }
            return;
        }
        let gfx_drained = (src_stage & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT != 0)
            || (src_stage & PRE_RASTERIZATION != 0
                && src_stage & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT != 0);
        let cs_drained = src_stage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT != 0;
        if gfx_drained {
            self.0 &= !(Self::GFX_EXEC | Self::DRAWN_STORAGE);
        }
        if cs_drained {
            self.0 &= !Self::CS_EXEC;
        }
        // RADV's `l2_wb_pending` is command-buffer-wide: once every writing shader stage retired, a global barrier with a shader write access covers all prior shader writes.
        if flushes_shader_writes
            && (gfx_drained || cs_drained)
            && self.0 & (Self::GFX_EXEC | Self::CS_EXEC) == 0
        {
            self.0 &= !Self::SHADER_WRITE;
        }
        if src_stage
            & (VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
            != 0
            && src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT != 0
        {
            self.0 &= !Self::COLOR_ATT;
        }
        if src_stage
            & (VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
            != 0
            && src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT != 0
        {
            self.0 &= !Self::DEPTH_ATT;
        }
        if (src_stage & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
            || (src_stage & VK_PIPELINE_STAGE_2_COPY_BIT != 0
                && src_stage & VK_PIPELINE_STAGE_2_CLEAR_BIT != 0))
            && src_access & (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) != 0
        {
            self.0 &= !(Self::TRANSFER | Self::BUF_TRANSFER);
        }
    }

    /// Per-image barriers do not set `l2_wb_pending` or flush other non-coherent images, so write bits stay dirty until a global barrier.
    pub(crate) fn update_after_image_emit(&mut self, src_stage: VkPipelineStageFlags2) {
        if src_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT != 0 {
            self.0 &= !(Self::GFX_EXEC | Self::CS_EXEC | Self::DRAWN_STORAGE);
            return;
        }
        let gfx_drained = (src_stage & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT != 0)
            || (src_stage & PRE_RASTERIZATION != 0
                && src_stage & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT != 0);
        if gfx_drained {
            self.0 &= !(Self::GFX_EXEC | Self::DRAWN_STORAGE);
        }
        if src_stage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT != 0 {
            self.0 &= !Self::CS_EXEC;
        }
    }

    pub(crate) fn prune_and_update(
        &mut self,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) -> Option<(
        VkPipelineStageFlags2,
        VkAccessFlags2,
        VkPipelineStageFlags2,
        VkAccessFlags2,
    )> {
        let (ss, sa, ds, da) = self.prune(src_stage, src_access, dst_stage, dst_access)?;
        self.update_after_emit(ss, sa);
        Some((ss, sa, ds, da))
    }
}

static RECORDS: pengvin_core::cuts::Cut = pengvin_core::cuts::Cut::new(26);

pub(crate) fn register_cuts() {
    RECORDS.register("barriers-records");
}

const RECORD_SRC_STAGES: VkPipelineStageFlags2 = PRE_RASTERIZATION
    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
    | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
    | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

const RECORD_SRC_WRITES: VkAccessFlags2 = VK_ACCESS_2_SHADER_WRITE_BIT
    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    | VK_ACCESS_2_TRANSFER_WRITE_BIT;

const RECORD_DST_STAGE: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
const RECORD_DST_READS: VkAccessFlags2 = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

/// Computes the narrowed barrier before internal indirect-record packing compute dispatches.
/// Indirect argument buffers are written by shader UAVs or buffer transfers, never by color/depth
/// attachments or image-only transfers/clears, so CB/DB/metadata flushes are skipped and
/// `COLOR_ATT`/`DEPTH_ATT`/image-only `TRANSFER` stay dirty.
fn before_records_pruned(dirty: DirtyStages) -> Option<Masks> {
    let drawn = !RECORDS.on() || dirty.0 & DirtyStages::DRAWN_STORAGE != 0;
    let (mut stages, mut writes) = (RECORD_SRC_STAGES, RECORD_SRC_WRITES);
    if !drawn {
        stages &= !(PRE_RASTERIZATION | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    }
    if dirty.0 & DirtyStages::BUF_TRANSFER == 0 {
        stages &= !VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        writes &= !VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    let masks = dirty.prune(
        stages,
        writes,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    )?;
    if masks.0 != VK_PIPELINE_STAGE_2_NONE || masks.1 != VK_ACCESS_2_NONE {
        return Some(masks);
    }
    (!drawn).then_some((VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_NONE, masks.2, masks.3))
}

#[cfg(test)]
fn before_records_masks(dirty: &mut DirtyStages) -> Option<Masks> {
    let masks = before_records_pruned(*dirty)?;
    dirty.update_after_emit(masks.0, masks.1);
    Some(masks)
}

pub(crate) fn before_records(cmd: VkCommandBuffer, dirty: &mut DirtyStages) {
    if exact() {
        return emit(
            cmd,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_WRITE_BIT,
            RECORD_DST_STAGE,
            RECORD_DST_READS,
        );
    }
    let Some((ss, sa, ds, da)) = before_records_pruned(*dirty) else {
        return;
    };
    if cmd != 0
        && sa & VK_ACCESS_2_TRANSFER_WRITE_BIT == 0
        && let Some(scope_dep) = backend::initialized()
            .filter(|vk| vk.ctx.host().generation() == Some(pengvin_shader::HostGfx::Gfx10_3))
            .and_then(|vk| vk.fns.cmd_buffer_scope_dep)
    {
        let barrier = VkMemoryBarrier2::between((ss, sa), (ds, da));
        let dep = VkDependencyInfo {
            sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: std::ptr::null(),
            dependencyFlags: 0,
            memoryBarrierCount: 1,
            pMemoryBarriers: &barrier,
            bufferMemoryBarrierCount: 0,
            pBufferMemoryBarriers: std::ptr::null(),
            imageMemoryBarrierCount: 0,
            pImageMemoryBarriers: std::ptr::null(),
        };
        if unsafe { scope_dep(cmd, &dep) } != 0 {
            dirty.update_after_image_emit(ss);
            return;
        }
    }
    dirty.update_after_emit(ss, sa);
    emit(cmd, ss, sa, ds, da);
}

pub(crate) fn order_attachments(cmd: VkCommandBuffer) {
    let stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
        | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    let writes = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    let reads = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    emit(cmd, stages, writes, stages, reads | writes);
}

pub(crate) fn full_barrier(cmd: VkCommandBuffer) {
    emit(
        cmd,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
}

pub(crate) fn uav_pre_clear_masks(
    queue: QueueKind,
) -> (
    VkPipelineStageFlags2,
    VkAccessFlags2,
    VkPipelineStageFlags2,
    VkAccessFlags2,
) {
    let (src_stage, src_access) = mask_for_queue(
        queue,
        PRE_RASTERIZATION
            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | VK_ACCESS_2_SHADER_READ_BIT
            | VK_ACCESS_2_TRANSFER_READ_BIT
            | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
    let (dst_stage, dst_access) = mask_for_queue(
        queue,
        VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
    (src_stage, src_access, dst_stage, dst_access)
}

pub(crate) fn uav_pre_clear_barrier(
    cmd: VkCommandBuffer,
    queue: QueueKind,
    dirty: &mut DirtyStages,
) {
    let (src_stage, src_access, dst_stage, dst_access) = uav_pre_clear_masks(queue);
    if let Some((ss, sa, ds, da)) = dirty.prune_and_update(src_stage, src_access, dst_stage, dst_access) {
        emit(cmd, ss, sa, ds, da);
    }
}

pub(crate) fn uav_clear_masks(
    queue: QueueKind,
) -> (
    VkPipelineStageFlags2,
    VkAccessFlags2,
    VkPipelineStageFlags2,
    VkAccessFlags2,
) {
    let (src_stage, src_access) = mask_for_queue(
        queue,
        VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
    let (dst_stage, dst_access) = mask_for_queue(
        queue,
        PRE_RASTERIZATION
            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | VK_ACCESS_2_TRANSFER_READ_BIT
            | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT,
    );
    (src_stage, src_access, dst_stage, dst_access)
}

pub(crate) fn uav_clear_barrier(cmd: VkCommandBuffer, queue: QueueKind, dirty: &mut DirtyStages) {
    let (src_stage, src_access, dst_stage, dst_access) = uav_clear_masks(queue);
    if let Some((ss, sa, ds, da)) = dirty.prune_and_update(src_stage, src_access, dst_stage, dst_access) {
        emit(cmd, ss, sa, ds, da);
    }
}

/// Per-image barrier so RADV uses per-image L2 coherency (avoids `AC_BARRIER_INV_L2`/`INV_SMEM` on GFX12).
pub(crate) fn uav_clear_image_barrier(
    cmd: VkCommandBuffer,
    queue: QueueKind,
    image: u64,
    range: VkImageSubresourceRange,
    dirty: &mut DirtyStages,
) {
    if exact() {
        return uav_clear_barrier(cmd, queue, dirty);
    }
    let (src_stage, src_access, dst_stage, dst_access) = uav_clear_masks(queue);
    if let Some((ss, sa, ds, da)) = dirty.prune_image(src_stage, src_access, dst_stage, dst_access) {
        dirty.update_after_image_emit(ss);
        let img = image_barrier(ss, sa, ds, da, image, range);
        emit_images(cmd, &[img]);
    }
}

/// Offsets within `D3D12_TEXTURE_BARRIER`: the words are sync/access/layout, then the resource at 24 and flags at 56.
const TEXTURE_BARRIER_RESOURCE: usize = 24;
const TEXTURE_BARRIER_FLAGS: usize = 56;
const TEXTURE_BARRIER_LAYOUT_AFTER: usize = 20;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3d12TransitionBarrier {
    pub resource: This,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3d12ResourceBarrier {
    pub ty: u32,    // 0 = TRANSITION, 1 = ALIASING, 2 = UAV
    pub flags: u32, // 0 = NONE, 1 = BEGIN_ONLY, 2 = END_ONLY
    pub transition: D3d12TransitionBarrier,
}

const GRAPHICS_ONLY_STAGES: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
    | PRE_RASTERIZATION
    | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT
    | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT
    | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
    | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

const GRAPHICS_ONLY_ACCESS: VkAccessFlags2 = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT
    | VK_ACCESS_2_INDEX_READ_BIT
    | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
    | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

const COMPUTE_STAGES: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
    | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
    | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;

const COMPUTE_ACCESS_BASE: VkAccessFlags2 = VK_ACCESS_2_UNIFORM_READ_BIT
    | VK_ACCESS_2_SHADER_READ_BIT
    | VK_ACCESS_2_SHADER_WRITE_BIT
    | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;

const WRITE_ACCESS_BITS_BASE: VkAccessFlags2 = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
    | VK_ACCESS_2_SHADER_WRITE_BIT
    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    | VK_ACCESS_2_TRANSFER_WRITE_BIT
    | VK_ACCESS_2_MEMORY_WRITE_BIT;

#[inline]
fn compute_access_for(host_rt: bool) -> VkAccessFlags2 {
    if host_rt {
        COMPUTE_ACCESS_BASE
            | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
            | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
    } else {
        COMPUTE_ACCESS_BASE
    }
}

#[cfg(test)]
#[inline]
fn compute_access() -> VkAccessFlags2 {
    compute_access_for(crate::host_rt::active())
}

#[inline]
fn write_access_bits_for(host_rt: bool) -> VkAccessFlags2 {
    if host_rt {
        WRITE_ACCESS_BITS_BASE | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
    } else {
        WRITE_ACCESS_BITS_BASE
    }
}

#[cfg(test)]
#[inline]
fn write_access_bits() -> VkAccessFlags2 {
    write_access_bits_for(crate::host_rt::active())
}

#[inline]
fn uav_state_for(host_rt: bool) -> (VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout) {
    let mut uav = state_to_vk_for(STATE_UNORDERED_ACCESS, host_rt);
    if host_rt {
        uav.0 |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        uav.1 |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
            | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    }
    uav
}

/// Destination accesses coherent through GL2 on GFX10+ (RADV's `through_l2`); others (CP indirect/index/transfer/host) must stay visible so deferred L2 writebacks flush first.
const THROUGH_L2_ACCESS: VkAccessFlags2 = VK_ACCESS_2_SHADER_READ_BIT
    | VK_ACCESS_2_SHADER_WRITE_BIT
    | VK_ACCESS_2_UNIFORM_READ_BIT
    | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT
    | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
    | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

const PFP_DST_STAGES: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
    | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT
    | VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;

/// Widens to `ALL_COMMANDS_BIT` when all stages mask away; adds `MEMORY_WRITE_BIT` (src) when a write is stripped, `MEMORY_READ_BIT` (dst) when stages widen or accesses are stripped.
pub(crate) fn mask_for_queue(
    queue: QueueKind,
    stage: VkPipelineStageFlags2,
    access: VkAccessFlags2,
    fallback_access: VkAccessFlags2,
) -> (VkPipelineStageFlags2, VkAccessFlags2) {
    widen(queue, stage, access, fallback_access, crate::host_rt::active())
}

#[inline]
fn restrict(queue: QueueKind, stage: u64, access: u64, rt: bool) -> (u64, u64) {
    match queue {
        QueueKind::Graphics => (stage, access),
        QueueKind::Compute => (stage & !GRAPHICS_ONLY_STAGES, access & !GRAPHICS_ONLY_ACCESS),
        QueueKind::Transfer => (
            stage & !(GRAPHICS_ONLY_STAGES | COMPUTE_STAGES),
            access & !(GRAPHICS_ONLY_ACCESS | compute_access_for(rt)),
        ),
    }
}

#[inline]
fn widen(queue: QueueKind, stage: u64, access: u64, fallback_access: u64, rt: bool) -> (u64, u64) {
    let (mut masked_stage, mut masked_access) = restrict(queue, stage, access, rt);
    let stage_widened = stage != VK_PIPELINE_STAGE_2_NONE && masked_stage == VK_PIPELINE_STAGE_2_NONE;
    if stage_widened {
        masked_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    let stripped_access = access & !masked_access;
    if fallback_access == VK_ACCESS_2_MEMORY_WRITE_BIT {
        if stripped_access & write_access_bits_for(rt) != 0 {
            masked_access |= fallback_access;
        }
    } else if stage_widened || stripped_access != 0 {
        masked_access |= fallback_access;
    }
    (masked_stage, masked_access)
}

#[inline]
pub(super) fn resource_scope(queue: QueueKind, rt: bool, kind: u32, before: u32, after: u32) -> [u64; 4] {
    let ((ss, sa, _), (ds, da, _)) = match kind {
        0 => (state_to_vk_for(before, rt), state_to_vk_for(after, rt)),
        2 => {
            let uav = uav_state_for(rt);
            (uav, uav)
        }
        _ => {
            let common = state_to_vk_for(STATE_COMMON, rt);
            (common, common)
        }
    };
    let (ss, mut sa) = widen(queue, ss, sa, VK_ACCESS_2_MEMORY_WRITE_BIT, rt);
    let (ds, mut da) = widen(queue, ds, da, VK_ACCESS_2_MEMORY_READ_BIT, rt);
    if !exact() && kind == 0 && before != STATE_COMMON && sa != VK_ACCESS_2_NONE && (sa & write_access_bits_for(rt)) == 0 {
        sa = VK_ACCESS_2_NONE;
        da &= !THROUGH_L2_ACCESS;
    }
    [ss, sa, ds, da]
}

pub(super) fn record_resource_barriers(
    cmd: VkCommandBuffer,
    queue: QueueKind,
    barriers: &[D3d12ResourceBarrier],
    dirty: &mut DirtyStages,
    #[cfg(feature = "frame-work")] work: Option<&mut super::work::List>,
) {
    gather(cmd, dirty, #[cfg(feature = "frame-work")] work, |gathered| {
        for b in barriers {
            if b.flags == 1 {
                continue;
            }
            let (before, after) = if b.ty == 0 {
                (b.transition.state_before, b.transition.state_after)
            } else {
                (0, 0)
            };
            let [ss, sa, ds, da] = resource_scope(queue, crate::host_rt::active(), b.ty, before, after);
            let transition = b.ty == 0 && before != STATE_COMMON;
            if gathered.has_buffer_scope() && (transition || b.ty == 2) && title_buffer(b.transition.resource) {
                gathered.buffer((ss, sa, ds, da));
            } else if transition {
                gathered.texture(b.transition.resource, (ss, sa, ds, da));
            } else {
                gathered.global((ss, sa, ds, da));
            }
        }
        true
    });
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3d12BarrierGroup {
    pub ty: u32, // 0 = GLOBAL, 1 = TEXTURE, 2 = BUFFER
    pub count: u32,
    pub ptr: *const u8,
}

pub(crate) const GLOBAL_BARRIER_BYTES: usize = 16;
pub(crate) const TEXTURE_BARRIER_BYTES: usize = 64;
pub(crate) const BUFFER_BARRIER_BYTES: usize = 40;

const BUFFER_BARRIER_RESOURCE: usize = 16;
const BUFFER_BARRIER_OFFSET: usize = 24;
const BUFFER_BARRIER_SIZE: usize = 32;
const TEXTURE_BARRIER_LAYOUT_BEFORE: usize = 16;
const LAYOUT_UNDEFINED: u32 = u32::MAX;
const LAYOUT_RENDER_TARGET: u32 = 2;
const LAYOUT_COPY_DEST: u32 = 8;

/// Each texture these transitions take out of being drawn or copied into.
pub(crate) fn left_by_states(barriers: &[D3d12ResourceBarrier], mut left: impl FnMut(This)) {
    for b in barriers {
        let t = &b.transition;
        if b.ty == 0 && b.flags != 1 && matches!(t.state_before, STATE_RENDER_TARGET | STATE_COPY_DEST) && t.state_after != t.state_before {
            left(t.resource);
        }
    }
}

/// [`left_by_states`] for the barriers that name layouts.
pub(crate) fn left_by_groups(groups: &[D3d12BarrierGroup], mut left: impl FnMut(This)) {
    for g in groups.iter().filter(|g| g.ty == 1 && !g.ptr.is_null()) {
        for k in 0..g.count as usize {
            // SAFETY: the title passes `count` texture barriers of `TEXTURE_BARRIER_BYTES` each.
            let (before, after, res) = unsafe {
                let entry = g.ptr.add(k * TEXTURE_BARRIER_BYTES);
                (
                    entry.add(TEXTURE_BARRIER_LAYOUT_BEFORE).cast::<u32>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_LAYOUT_AFTER).cast::<u32>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned(),
                )
            };
            if matches!(before, LAYOUT_RENDER_TARGET | LAYOUT_COPY_DEST) && after != before {
                left(res);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PausedPass<'a> {
    pub color_fallback: bool,
    pub depth_fallback: bool,
    pub images: &'a [(u64, VkImageSubresourceRange, bool)],
}

/// Giving RADV the `VkImage` lets `radv_image_is_l2_coherent` skip full-L2 writeback+invalidate (all images on GFX12, pipe-aligned on GFX10/11).
fn texture_image_barrier_eligible(
    before_access: VkAccessFlags2,
    after_access: VkAccessFlags2,
    aspect: u32,
    allow_uav: bool,
    shared_shadow: bool,
) -> bool {
    // A copy to D16 can be followed by a storage read on R16 with no depth pass
    // between them. An image barrier on the D16 alone cannot cover the alias.
    if shared_shadow && before_access & (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) != 0 {
        return false;
    }
    const SHADER_WRITES: VkAccessFlags2 =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    const ATT_READS: VkAccessFlags2 =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    // If a shader wrote a texture (possibly through a depth/stencil twin) and the destination reads
    // it as an attachment, keep it on VkMemoryBarrier2 so RADV's dst CB/DB flush stays active even
    // when the attachment image lacks VK_IMAGE_USAGE_STORAGE_BIT.
    if before_access & SHADER_WRITES != 0 && after_access & ATT_READS != 0 {
        return false;
    }
    // Only pass images that actually have VK_IMAGE_USAGE_STORAGE_BIT for SHADER_WRITE barriers:
    // otherwise RADV treats a non-storage image with SHADER_WRITE as a meta op and emits an extra
    // CB/DB flush.
    if before_access & SHADER_WRITES != 0 && (aspect != VK_IMAGE_ASPECT_COLOR_BIT || !allow_uav) {
        return false;
    }
    true
}

#[derive(Clone, Copy)]
struct Texture {
    image: u64,
    range: VkImageSubresourceRange,
    allow_uav: bool,
    shared_shadow: bool,
}

const TEX_CACHE_SLOTS: usize = 64;

thread_local! {
    static TEX_CACHE: std::cell::RefCell<[Option<(crate::resource::Made, u64, Option<Texture>)>; TEX_CACHE_SLOTS]> =
        const { std::cell::RefCell::new([None; TEX_CACHE_SLOTS]) };
}

fn texture_from_native(made: &crate::resource::Made, found: Option<(backend::NativeImageHandle, crate::resource::ResourceDesc, bool)>) -> Option<Texture> {
    let (native, _, shared_shadow) = found?;
    if native.image == 0 {
        return None;
    }
    let layer_count = if made.desc.dimension == 4 { 1 } else { native.array_layers.max(1) };
    Some(Texture {
        image: native.image,
        range: VkImageSubresourceRange::whole(
            backend::vk_format_aspect(native.format),
            native.mip_levels.max(1),
            layer_count,
        ),
        allow_uav: made.desc.flags & 0x4 != 0,
        shared_shadow,
    })
}

fn title_buffer(res: This) -> bool {
    crate::resource::made(res).is_some_and(|made| made.desc.dimension == 1 && made.desc.width != 0)
}

fn texture(res: This) -> Option<Texture> {
    let made = crate::resource::made(res)?;
    if made.desc.dimension < 2 {
        return None;
    }
    if backend::texture_sweep_policy().is_some() {
        return texture_from_native(&made, super::textures::lookup_with_shadow_gen(&made).0);
    }
    let slot = (((made.address >> 12) ^ (made.address >> 18)) as usize) & (TEX_CACHE_SLOTS - 1);
    let gen_now = super::textures::store_gen();
    if let Some(hit) = TEX_CACHE.with(|cache| {
        if let Some((k, g, cached)) = cache.borrow()[slot]
            && g == gen_now
            && k == made
        {
            return Some(cached);
        }
        None
    }) {
        return hit;
    }
    let (found, seen_gen) = super::textures::lookup_with_shadow_gen(&made);
    let result = texture_from_native(&made, found);
    TEX_CACHE.with(|cache| {
        cache.borrow_mut()[slot] = Some((made, seen_gen, result));
    });
    result
}

const NO_MASKS: Masks = (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);

const IMAGE_BLIND_DST_ACCESS: VkAccessFlags2 =
    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

const TEXTURES_KEPT: usize = 32;

fn image_blind((_, src_access, _, dst_access): Masks) -> bool {
    src_access == VK_ACCESS_2_NONE && dst_access & !IMAGE_BLIND_DST_ACCESS == 0
}

struct Scratch {
    images: Vec<VkImageMemoryBarrier2>,
    textures: Vec<(usize, Option<Texture>, Option<usize>)>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> =
        const { std::cell::RefCell::new(Scratch { images: Vec::new(), textures: Vec::new() }) };
}

struct Gather<'a> {
    #[cfg(feature = "frame-work")]
    work: Option<&'a mut super::work::List>,
    cmd: VkCommandBuffer,
    snap: DirtyStages,
    unlooked: bool,
    mem: Option<Masks>,
    buf_mem: Option<Masks>,
    buffer_scope: Option<backend::BufferScope>,
    buffer_scope_dep: Option<backend::BufferScopeDep>,
    img_ss: VkPipelineStageFlags2,
    images: &'a mut Vec<VkImageMemoryBarrier2>,
    textures: &'a mut Vec<(usize, Option<Texture>, Option<usize>)>,
}

fn merge_masks(slot: &mut Option<Masks>, (ss, sa, ds, da): Masks) {
    let mem = slot.get_or_insert(NO_MASKS);
    mem.0 |= ss;
    mem.1 |= sa;
    mem.2 |= ds;
    mem.3 |= da;
}

fn same_subresource_range(a: &VkImageSubresourceRange, b: &VkImageSubresourceRange) -> bool {
    a.aspectMask == b.aspectMask
        && a.baseMipLevel == b.baseMipLevel
        && a.levelCount == b.levelCount
        && a.baseArrayLayer == b.baseArrayLayer
        && a.layerCount == b.layerCount
}

fn span_covers(outer_base: u32, outer_count: u32, inner_base: u32, inner_count: u32) -> bool {
    if outer_base > inner_base {
        return false;
    }
    if outer_count == u32::MAX {
        return true;
    }
    if inner_count == u32::MAX {
        return false;
    }
    u64::from(inner_base) + u64::from(inner_count) <= u64::from(outer_base) + u64::from(outer_count)
}

fn subresource_range_covers(outer: &VkImageSubresourceRange, inner: &VkImageSubresourceRange) -> bool {
    outer.aspectMask & inner.aspectMask == inner.aspectMask
        && span_covers(outer.baseMipLevel, outer.levelCount, inner.baseMipLevel, inner.levelCount)
        && span_covers(outer.baseArrayLayer, outer.layerCount, inner.baseArrayLayer, inner.layerCount)
}

fn is_plain_image_barrier(b: &VkImageMemoryBarrier2) -> bool {
    b.oldLayout == VK_IMAGE_LAYOUT_GENERAL
        && b.newLayout == VK_IMAGE_LAYOUT_GENERAL
        && b.srcQueueFamilyIndex == b.dstQueueFamilyIndex
}

fn masks_cover(
    outer_ss: VkPipelineStageFlags2,
    outer_sa: VkAccessFlags2,
    outer_ds: VkPipelineStageFlags2,
    outer_da: VkAccessFlags2,
    inner: &VkImageMemoryBarrier2,
) -> bool {
    (outer_ss & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT != 0 || outer_ss & inner.srcStageMask == inner.srcStageMask)
        && (outer_ds & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT != 0 || outer_ds & inner.dstStageMask == inner.dstStageMask)
        && outer_sa & inner.srcAccessMask == inner.srcAccessMask
        && outer_da & inner.dstAccessMask == inner.dstAccessMask
}

fn image_barrier_covers(outer: &VkImageMemoryBarrier2, inner: &VkImageMemoryBarrier2) -> bool {
    is_plain_image_barrier(outer)
        && is_plain_image_barrier(inner)
        && outer.image == inner.image
        && outer.srcQueueFamilyIndex == inner.srcQueueFamilyIndex
        && subresource_range_covers(&outer.subresourceRange, &inner.subresourceRange)
        && masks_cover(
            outer.srcStageMask,
            outer.srcAccessMask,
            outer.dstStageMask,
            outer.dstAccessMask,
            inner,
        )
}

/// Deduplicates, merges same-range `GENERAL -> GENERAL` image barriers, and drops entries
/// already covered by `global` or by another `GENERAL -> GENERAL` barrier on a covering range.
/// Layout transitions (e.g. `UNDEFINED -> GENERAL` resets) and queue-family transfers stay intact.
fn dedup_and_subsume_images(images: &mut Vec<VkImageMemoryBarrier2>, global: Option<&VkMemoryBarrier2>) {
    if images.is_empty() {
        return;
    }
    if let Some(g) = global {
        images.retain(|img| {
            !(is_plain_image_barrier(img)
                && masks_cover(g.srcStageMask, g.srcAccessMask, g.dstStageMask, g.dstAccessMask, img))
        });
    }
    if images.len() <= 1 {
        return;
    }
    // 1. Merge plain barriers targeting the exact same image, range, and queue family.
    let mut write = 0usize;
    for read in 0..images.len() {
        let cur = images[read];
        let mut merged = false;
        if is_plain_image_barrier(&cur) {
            for prev in &mut images[..write] {
                if is_plain_image_barrier(prev)
                    && prev.image == cur.image
                    && prev.srcQueueFamilyIndex == cur.srcQueueFamilyIndex
                    && same_subresource_range(&prev.subresourceRange, &cur.subresourceRange)
                {
                    prev.srcStageMask |= cur.srcStageMask;
                    prev.srcAccessMask |= cur.srcAccessMask;
                    prev.dstStageMask |= cur.dstStageMask;
                    prev.dstAccessMask |= cur.dstAccessMask;
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            images[write] = cur;
            write += 1;
        }
    }
    images.truncate(write);
    if images.len() <= 1 {
        return;
    }
    // 2. Drop plain barriers whose range and all four masks are covered by another plain barrier.
    //    Checking kept entries `[..keep]` and unvisited entries `[i+1..]` avoids aliasing moved slots.
    let len = images.len();
    let mut keep = 0usize;
    for i in 0..len {
        let cur = images[i];
        let covered = is_plain_image_barrier(&cur)
            && (images[..keep].iter().any(|other| image_barrier_covers(other, &cur))
                || images[i + 1..].iter().any(|other| {
                    image_barrier_covers(other, &cur) && !image_barrier_covers(&cur, other)
                }));
        if !covered {
            images[keep] = cur;
            keep += 1;
        }
    }
    images.truncate(keep);
}

impl Gather<'_> {
    fn has_buffer_scope(&self) -> bool {
        self.buffer_scope.is_some() || self.buffer_scope_dep.is_some()
    }

    fn global(&mut self, masks: Masks) {
        self.buffer_scope = None;
        merge_masks(&mut self.mem, masks);
    }

    fn buffer(&mut self, masks: Masks) {
        if self.has_buffer_scope() {
            merge_masks(&mut self.buf_mem, masks);
        } else {
            merge_masks(&mut self.mem, masks);
        }
    }

    fn texture(&mut self, res: This, masks: Masks) {
        self.buffer_scope = None;
        if self.cmd == 0 || res.is_null() || exact() || (self.unlooked && image_blind(masks)) {
            self.global(masks);
            return;
        }
        let key = res as usize;
        let slot = match self.textures.iter().position(|t| t.0 == key) {
            Some(k) => Some(k),
            None if self.textures.len() < TEXTURES_KEPT => {
                self.textures.push((key, texture(res), None));
                Some(self.textures.len() - 1)
            }
            None => None,
        };
        let (found, into) = match slot {
            Some(k) => (self.textures[k].1, self.textures[k].2),
            None => (texture(res), None),
        };
        match found.filter(|t| {
            texture_image_barrier_eligible(masks.1, masks.3, t.range.aspectMask, t.allow_uav, t.shared_shadow)
        }) {
            Some(t) => {
                let at = self.image(masks, t.image, t.range, into);
                if let (Some(k), Some(at)) = (slot, at) {
                    self.textures[k].2 = Some(at);
                }
            }
            None => self.global(masks),
        }
    }

    fn image(&mut self, (bs, ba, bd, bda): Masks, image: u64, range: VkImageSubresourceRange, into: Option<usize>) -> Option<usize> {
        self.buffer_scope = None;
        if exact() {
            self.global((bs, ba, bd, bda));
            return None;
        }
        let pruned = self.snap.prune_image(bs, ba, bd, bda);
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            log.prune(self.cmd, self.snap, true, [bs, ba, bd, bda], pruned);
        }
        let (ss, sa, ds, da) = pruned?;
        self.img_ss |= ss;
        if let Some(at) = into
            && let Some(b) = self.images.get_mut(at)
        {
            b.srcStageMask |= ss;
            b.srcAccessMask |= sa;
            b.dstStageMask |= ds;
            b.dstAccessMask |= da;
            return Some(at);
        }
        self.images.push(image_barrier(ss, sa, ds, da, image, range));
        Some(self.images.len() - 1)
    }

    /// A reset discard's `UNDEFINED -> GENERAL` barrier, in the title's own scopes and never pruned: RADV resets the
    /// image's DCC keys in the transition, which must happen whatever is dirty.
    fn reset(&mut self, (ss, sa, ds, da): Masks, image: u64, range: VkImageSubresourceRange) {
        self.buffer_scope = None;
        self.img_ss |= ss;
        self.images.push(VkImageMemoryBarrier2 { oldLayout: VK_IMAGE_LAYOUT_UNDEFINED, ..image_barrier(ss, sa, ds, da, image, range) });
    }

    fn emit(mut self, dirty: &mut DirtyStages) {
        let can_use_dep = self.buffer_scope_dep.is_some()
            && self.buf_mem.is_some()
            && self.mem.is_none_or(|(_, sa, _, da)| sa == VK_ACCESS_2_NONE && da == VK_ACCESS_2_NONE);
        let can_use_single = self.buffer_scope.is_some()
            && self.buf_mem.is_some()
            && self.mem.is_none()
            && self.images.is_empty();
        if !can_use_dep
            && !can_use_single
            && let Some(bm) = self.buf_mem.take()
        {
            merge_masks(&mut self.mem, bm);
        }
        let pruned_mem = self.mem.and_then(|(ss, sa, ds, da)| self.snap.prune(ss, sa, ds, da));
        #[cfg(feature = "frame-work")]
        if let (Some(log), Some((ss, sa, ds, da))) = (&mut self.work, self.mem) {
            log.prune(self.cmd, self.snap, false, [ss, sa, ds, da], pruned_mem);
        }
        let mem = pruned_mem.map(|(ss, sa, ds, da)| VkMemoryBarrier2::between((ss, sa), (ds, da)));
        let pruned_buf = self.buf_mem.and_then(|(ss, sa, ds, da)| {
            let (ss, sa) = if exact() || self.snap.0 & DirtyStages::BUF_TRANSFER != 0 {
                (ss, sa)
            } else {
                (
                    ss & !(VK_PIPELINE_STAGE_2_COPY_BIT
                        | VK_PIPELINE_STAGE_2_CLEAR_BIT
                        | VK_PIPELINE_STAGE_2_RESOLVE_BIT
                        | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT),
                    sa & !(VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT),
                )
            };
            self.snap.prune(ss, sa, ds, da)
        });
        #[cfg(feature = "frame-work")]
        if let (Some(log), Some((ss, sa, ds, da))) = (&mut self.work, self.buf_mem) {
            log.prune(self.cmd, self.snap, false, [ss, sa, ds, da], pruned_buf);
        }
        let buf_mem = pruned_buf.map(|(ss, sa, ds, da)| VkMemoryBarrier2::between((ss, sa), (ds, da)));
        if mem.is_none() && buf_mem.is_none() && self.images.is_empty() {
            return;
        }
        if let Some(bm) = buf_mem {
            if let Some(scope_dep) = self.buffer_scope_dep {
                dedup_and_subsume_images(self.images, mem.as_ref());
                let mut mems = [bm, bm];
                let mem_count = if let Some(m) = mem {
                    mems[1] = m;
                    2
                } else {
                    1
                };
                let dep = VkDependencyInfo {
                    sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    pNext: std::ptr::null(),
                    dependencyFlags: 0,
                    memoryBarrierCount: mem_count,
                    pMemoryBarriers: mems.as_ptr(),
                    bufferMemoryBarrierCount: 0,
                    pBufferMemoryBarriers: std::ptr::null(),
                    imageMemoryBarrierCount: self.images.len() as u32,
                    pImageMemoryBarriers: self.images.as_ptr(),
                };
                if unsafe { scope_dep(self.cmd, &dep) } != 0 {
                    // Narrowed buffer scope skips L2 invalidation for other non-coherent images,
                    // so keep SHADER_WRITE dirty until a regular global barrier runs.
                    let mut ss = bm.srcStageMask | self.img_ss;
                    if let Some(m) = mem {
                        ss |= m.srcStageMask;
                    }
                    dirty.update_after_image_emit(ss);
                    return;
                }
            } else if let Some(scope) = self.buffer_scope
                && self.images.is_empty()
                && mem.is_none()
                && unsafe { scope(self.cmd, &bm) } != 0
            {
                dirty.update_after_image_emit(bm.srcStageMask);
                return;
            }
            // Driver declined the narrowed buffer scope: fall back to a regular memory barrier.
            let combined = match mem {
                Some(mut m) => {
                    m.srcStageMask |= bm.srcStageMask;
                    m.srcAccessMask |= bm.srcAccessMask;
                    m.dstStageMask |= bm.dstStageMask;
                    m.dstAccessMask |= bm.dstAccessMask;
                    m
                }
                None => bm,
            };
            dedup_and_subsume_images(self.images, Some(&combined));
            dirty.update_after_emit(combined.srcStageMask, combined.srcAccessMask);
            if self.img_ss != VK_PIPELINE_STAGE_2_NONE {
                dirty.update_after_image_emit(self.img_ss);
            }
            emit_dependency(self.cmd, Some(combined), self.images);
            return;
        }
        dedup_and_subsume_images(self.images, mem.as_ref());
        if let Some(m) = &mem {
            dirty.update_after_emit(m.srcStageMask, m.srcAccessMask);
        }
        if self.img_ss != VK_PIPELINE_STAGE_2_NONE {
            dirty.update_after_image_emit(self.img_ss);
        }
        emit_dependency(self.cmd, mem, self.images);
    }
}

fn gather(
    cmd: VkCommandBuffer,
    dirty: &mut DirtyStages,
    #[cfg(feature = "frame-work")] work: Option<&mut super::work::List>,
    fill: impl FnOnce(&mut Gather<'_>) -> bool,
) -> bool {
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.images.clear();
        scratch.textures.clear();
        let host = backend::initialized().filter(|_| cmd != 0);
        let buffer_scope = host
            .filter(|vk| vk.ctx.host().gfx11_0())
            .and_then(|vk| vk.fns.cmd_buffer_scope);
        let buffer_scope_dep = host
            .filter(|vk| vk.ctx.host().generation() == Some(pengvin_shader::HostGfx::Gfx10_3))
            .and_then(|vk| vk.fns.cmd_buffer_scope_dep);
        let mut gathered = Gather {
            #[cfg(feature = "frame-work")]
            work,
            cmd,
            snap: *dirty,
            unlooked: backend::texture_sweep_policy().is_none(),
            mem: None,
            buf_mem: None,
            buffer_scope,
            buffer_scope_dep,
            img_ss: VK_PIPELINE_STAGE_2_NONE,
            images: &mut scratch.images,
            textures: &mut scratch.textures,
        };
        if !fill(&mut gathered) {
            return false;
        }
        gathered.emit(dirty);
        true
    })
}

/// `D3D12_BARRIER_SUBRESOURCE_RANGE` starts at 32 in `D3D12_TEXTURE_BARRIER`: six words.
const TEXTURE_BARRIER_SUBRESOURCES: usize = 32;
const TEXTURE_BARRIER_FLAG_DISCARD: u32 = 0x1;
const ALL_SUBRESOURCES: u32 = 0xffff_ffff;

fn barrier_subresources(words: [u32; 6], mips: u32, layers: u32) -> Option<(u32, u32, u32, u32)> {
    let [index_or_first_mip, num_mips, first_layer, num_layers, first_plane, num_planes] = words;
    if mips == 0 || layers == 0 {
        return None;
    }
    if num_mips == 0 {
        if index_or_first_mip == ALL_SUBRESOURCES {
            return Some((0, mips, 0, layers));
        }
        let (mip, slice) = (index_or_first_mip % mips, index_or_first_mip / mips);
        return (slice < layers).then_some((mip, 1, slice, 1));
    }
    if first_plane != 0 || num_planes == 0 || index_or_first_mip >= mips || first_layer >= layers {
        return None;
    }
    let level_count = num_mips.min(mips - index_or_first_mip);
    let layer_count = num_layers.max(1).min(layers - first_layer);
    Some((index_or_first_mip, level_count, first_layer, layer_count))
}

fn taken_up(groups: &[D3d12BarrierGroup]) -> Vec<VkImageMemoryBarrier2> {
    let mut out = Vec::new();
    each_taken_up(groups, |barrier, _| out.push(barrier));
    out
}

fn each_taken_up(groups: &[D3d12BarrierGroup], mut each: impl FnMut(VkImageMemoryBarrier2, This)) {
    for g in groups.iter().filter(|g| g.ty == 1 && !g.ptr.is_null() && g.count <= MOST_READ) {
        for k in 0..g.count as usize {
            let (before, after, flags, words, res) = unsafe {
                let entry = g.ptr.add(k * TEXTURE_BARRIER_BYTES);
                (
                    entry.add(TEXTURE_BARRIER_LAYOUT_BEFORE).cast::<u32>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_LAYOUT_AFTER).cast::<u32>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_FLAGS).cast::<u32>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_SUBRESOURCES).cast::<[u32; 6]>().read_unaligned(),
                    entry.add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned(),
                )
            };
            if after == LAYOUT_UNDEFINED || before != LAYOUT_UNDEFINED && flags & TEXTURE_BARRIER_FLAG_DISCARD == 0 {
                continue;
            }
            let Some(handle) = crate::resource::made(res).and_then(|made| super::textures::taken_up(&made)) else {
                continue;
            };
            let (mips, layers) = (handle.mip_levels, handle.array_layers);
            let Some((base_mip_level, level_count, base_array_layer, layer_count)) = barrier_subresources(words, mips, layers) else {
                continue;
            };
            let barrier = VkImageMemoryBarrier2 {
                oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                ..image_barrier(
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    handle.image,
                    VkImageSubresourceRange {
                        aspectMask: backend::vk_format_aspect(handle.format),
                        baseMipLevel: base_mip_level,
                        levelCount: level_count,
                        baseArrayLayer: base_array_layer,
                        layerCount: layer_count,
                    },
                )
            };
            each(barrier, res);
        }
    }
}

struct Discard {
    /// The title's `D3D12_TEXTURE_BARRIER` it came from.
    entry: usize,
    image: u64,
    range: VkImageSubresourceRange,
    native: std::sync::Arc<crate::vk::NativeImage>,
    layout_after: u32,
    /// What `dev.discard_zero` does with it, and the class table's row for its class.
    act: super::discard_zero::Act,
    row: Option<(u32, bool)>,
}

impl Discard {
    fn mips_layers(&self) -> (u32, u32, u32, u32) {
        let r = self.range;
        (r.baseMipLevel, r.levelCount, r.baseArrayLayer, r.layerCount)
    }

    fn join(&mut self, other: &Self) -> bool {
        if !std::sync::Arc::ptr_eq(&self.native, &other.native) || self.layout_after != other.layout_after || self.act != other.act {
            return false;
        }
        let (m, levels, a, layers) = self.mips_layers();
        let (n, more, b, count) = other.mips_layers();
        if (a, layers) == (b, count) && (m + levels == n || n + more == m) {
            self.range.baseMipLevel = m.min(n);
            self.range.levelCount += more;
        } else if (m, levels) == (n, more) && (a + layers == b || b + count == a) {
            self.range.baseArrayLayer = a.min(b);
            self.range.layerCount += count;
        } else {
            return false;
        }
        true
    }
}

/// The mode discards are zeroed in, and whether the ones it skips still reset their DCC keys (`Act::Reset`).
fn effective_discard_mode() -> (DiscardZero, bool) {
    let discard = &crate::settings::settings().discard;
    let amd = backend::get().and_then(|vk| vk.ctx.host().generation());
    (discard.zero, super::discard_zero::resets_skipped(amd))
}

fn discard_target(entry: *const u8, discard_mode: DiscardZero, reset: bool) -> Option<Discard> {
    let res = unsafe { entry.add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned() };
    let made = crate::resource::made(res)?;
    if made.desc.dimension < 2 {
        return None;
    }
    let (handle, image) = super::textures::lookup_kept(&made)?;
    if handle.image == 0 || image.image != handle.image {
        return None;
    }
    let f = &image.format_info;
    if f.is_depth_stencil() || f.is_compressed || backend::vk_format_aspect(handle.format) != VK_IMAGE_ASPECT_COLOR_BIT {
        return None;
    }
    if image.effective_usage & crate::vk::ffi::VK_IMAGE_USAGE_TRANSFER_DST_BIT == 0 {
        return None;
    }
    let title = backend::VkBackend::native_image_desc(&made.desc)?;
    let (mips, layers) = (handle.mip_levels, handle.array_layers);
    if (mips, layers) != (title.mip_levels, title.array_layers) {
        return None;
    }
    let words: [u32; 6] = std::array::from_fn(|i| unsafe {
        entry.add(TEXTURE_BARRIER_SUBRESOURCES + 4 * i).cast::<u32>().read_unaligned()
    });
    let (base_mip_level, level_count, base_array_layer, layer_count) =
        barrier_subresources(words, mips, layers)?;
    let layout_after = unsafe { entry.add(TEXTURE_BARRIER_LAYOUT_AFTER).cast::<u32>().read_unaligned() };
    let (act, row) = super::discard_zero::act(&image, layout_after, discard_mode);
    let act = if reset && act == super::discard_zero::Act::Skip { super::discard_zero::Act::Reset } else { act };
    Some(Discard {
        entry: entry as usize,
        image: handle.image,
        range: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: base_mip_level,
            levelCount: level_count,
            baseArrayLayer: base_array_layer,
            layerCount: layer_count,
        },
        native: image,
        layout_after,
        act,
        row,
    })
}

/// The discards the call zeroes (or poisons), and under `dev.discard_tally` those `need` leaves alone too.
fn discards(groups: &[D3d12BarrierGroup], queue: QueueKind, discard_mode: DiscardZero, reset: bool) -> (Vec<Discard>, Vec<Discard>) {
    let mut out: Vec<Discard> = Vec::new();
    let mut skipped = Vec::new();
    let tally = super::discard_zero::tally_on();
    let batch = !tally;
    for g in groups {
        if g.ty != 1 || g.ptr.is_null() || g.count == 0 || g.count > MOST_READ {
            continue;
        }
        for k in 0..g.count as usize {
            // SAFETY: the title passes `count` texture barriers of `TEXTURE_BARRIER_BYTES` each.
            let entry = unsafe { g.ptr.add(k * TEXTURE_BARRIER_BYTES) };
            if unsafe { entry.add(TEXTURE_BARRIER_FLAGS).cast::<u32>().read_unaligned() } & TEXTURE_BARRIER_FLAG_DISCARD == 0 {
                continue;
            }
            if queue != QueueKind::Transfer
                && let Some(d) = discard_target(entry, discard_mode, reset)
            {
                if d.act == super::discard_zero::Act::Skip {
                    if tally { skipped.push(d); }
                } else if !batch || d.act == super::discard_zero::Act::Reset || !out.last_mut().is_some_and(|prior| prior.join(&d)) {
                    out.push(d);
                }
            }
        }
    }
    (out, skipped)
}

fn clear_discards(cmd: VkCommandBuffer, discards: &[Discard], dirty: &mut DirtyStages, cleared: &mut Vec<u64>) {
    let Some(vk) = backend::get() else {
        return;
    };
    let zero = VkClearColorValue { uint32: [0; 4] };
    let poison = VkClearColorValue { float32: [super::discard_zero::POISON; 4] };
    let (mut src_stage, mut src_access) = (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT);
    for (i, d) in discards.iter().enumerate() {
        if i > 0 {
            emit(
                cmd,
                VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
            );
        }
        let to_general = VkImageMemoryBarrier2 {
            oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            ..image_barrier(src_stage, src_access, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, d.image, d.range)
        };
        emit_images(cmd, &[to_general]);
        (src_stage, src_access) = (VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        let value = if d.act == super::discard_zero::Act::Poison { &poison } else { &zero };
        unsafe { (vk.ctx.dev.cmd_clear_color_image)(cmd, d.image, VK_IMAGE_LAYOUT_GENERAL, value, 1, &d.range) };
        cleared.push(d.image);
    }
    close_zeroing(cmd, dirty, false);
}

/// What every zeroing ends with: the writes of its clears and fills are done before anything recorded after it.
fn close_zeroing(cmd: VkCommandBuffer, dirty: &mut DirtyStages, wrote_buffer: bool) {
    dirty.mark(if wrote_buffer {
        DirtyStages::TRANSFER | DirtyStages::BUF_TRANSFER
    } else {
        DirtyStages::TRANSFER
    });
    if let Some((ss, sa, ds, da)) = dirty.prune_and_update(
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    ) {
        emit(cmd, ss, sa, ds, da);
    }
}

#[inline]
pub(super) fn enhanced_scope(queue: QueueKind, rt: bool, masks: [u32; 4]) -> Option<[u64; 4]> {
    let [ss, ds, sa, da] = masks;
    if ss == 0 || ds == 0 {
        return None;
    }
    let (bs, mut ba) = restrict(queue, enhanced_stages(ss, sa)?, enhanced_access(sa)?, rt);
    let (ds, mut da) = restrict(queue, enhanced_stages(ds, da)?, enhanced_access(da)?, rt);
    if bs == VK_PIPELINE_STAGE_2_NONE || ds == VK_PIPELINE_STAGE_2_NONE {
        return None;
    }
    if !exact() && sa != ACCESS_NO_ACCESS && ba != VK_ACCESS_2_NONE && (ba & write_access_bits_for(rt)) == 0 {
        ba = VK_ACCESS_2_NONE;
        da &= !THROUGH_L2_ACCESS;
    }
    Some([bs, ba, ds, da])
}

pub(super) fn record_barrier_groups(
    cmd: VkCommandBuffer,
    groups: &[D3d12BarrierGroup],
    queue: QueueKind,
    paused: PausedPass<'_>,
    dirty: &mut DirtyStages,
    cleared: &mut Vec<u64>,
    #[cfg(feature = "frame-work")] work: Option<&mut super::work::List>,
) {
    if !groups.iter().any(|g| g.count != 0 && !g.ptr.is_null()) {
        return;
    }
    if cmd != 0 && crate::vk::shared_targets::any() {
        let taken = taken_up(groups);
        if !taken.is_empty() {
            let all = VkMemoryBarrier2::between(
                (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
            );
            emit_dependency(cmd, Some(all), &taken);
            dirty.clear_all();
        }
    }
    let (discard_mode, reset) = effective_discard_mode();
    let (discards, skipped) = if cmd != 0 { discards(groups, queue, discard_mode, reset) } else { (Vec::new(), Vec::new()) };
    if discards.is_empty() && !skipped.is_empty() {
        tally(&[], &skipped, &[], (0, 0));
    }
    // A call whose discards only reset keeps its precise barriers: each reset texture's goes from UNDEFINED.
    if discards.iter().all(|d| d.act == super::discard_zero::Act::Reset) {
        let precise = gather(cmd, dirty, #[cfg(feature = "frame-work")] work, |gathered| {
            for g in groups {
                if g.ptr.is_null() || g.count == 0 {
                    continue;
                }
                let stride = match g.ty {
                    0 => GLOBAL_BARRIER_BYTES,
                    1 => TEXTURE_BARRIER_BYTES,
                    2 => BUFFER_BARRIER_BYTES,
                    _ => return false,
                };
                if g.count > MOST_READ {
                    return false;
                }
                for k in 0..g.count as usize {
                    // SAFETY: the title passes groups of `count` barriers of `stride` bytes.
                    let entry_ptr = unsafe { g.ptr.add(k * stride) };
                    let masks = unsafe { entry_ptr.cast::<[u32; 4]>().read_unaligned() };
                    let Some([bs, ba, ds, da]) = enhanced_scope(queue, crate::host_rt::active(), masks) else {
                        return false;
                    };
                    if g.ty == 1
                        && let Some(d) = discards.iter().find(|d| d.entry == entry_ptr as usize)
                    {
                        gathered.reset((bs, ba, ds, da), d.image, d.range);
                    } else if g.ty == 1 {
                        let res = unsafe { entry_ptr.add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned() };
                        gathered.texture(res, (bs, ba, ds, da));
                    } else if g.ty == 2 && gathered.has_buffer_scope()
                        && title_buffer(unsafe { entry_ptr.add(BUFFER_BARRIER_RESOURCE).cast::<This>().read_unaligned() })
                    {
                        gathered.buffer((bs, ba, ds, da));
                    } else {
                        gathered.global((bs, ba, ds, da));
                    }
                }
            }
            for &(image, range, is_depth) in paused.images {
                let masks = if is_depth {
                    let depth_stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                    (
                        depth_stages,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        depth_stages,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                            | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    )
                } else {
                    (
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                            | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    )
                };
                gathered.image(masks, image, range, None);
            }
            if paused.color_fallback || paused.depth_fallback {
                let (ss, sa, ds, da) = gathered.mem.unwrap_or(NO_MASKS);
                gathered.mem = Some(with_paused_pass(ss, sa, ds, da, paused.color_fallback, paused.depth_fallback));
            }
            true
        });
        if precise {
            if super::discard_zero::tally_on() && !discards.is_empty() {
                tally(&discards, &skipped, &[], (0, 0));
            }
            return;
        }
    }
    if discards.is_empty() {
        full_barrier(cmd);
        dirty.clear_all();
        return;
    }
    let gfx12 = discard_mode != DiscardZero::Each
        && backend::get().is_some_and(|vk| vk.host_gfx == pengvin_shader::HostGfx::Gfx12);
    // A poisoned range goes by a clear: its value is then right in every format.
    let spans: Vec<Option<(u64, u64)>> = discards
        .iter()
        .map(|d| if d.act == super::discard_zero::Act::Poison { None } else { fill_span(d, gfx12) })
        .collect();
    let filled = zero_discards_filled(cmd, &discards, &spans, dirty, cleared);
    if super::discard_zero::tally_on() {
        tally(&discards, &skipped, &spans, filled);
    }
}

fn tally(discards: &[Discard], skipped: &[Discard], spans: &[Option<(u64, u64)>], (fills, fill_bytes): (u64, u64)) {
    let seen: Vec<super::discard_zero::Seen<'_>> = discards
        .iter()
        .enumerate()
        .map(|(i, d)| (d, spans.get(i).is_some_and(Option::is_some)))
        .chain(skipped.iter().map(|d| (d, false)))
        .map(|(d, filled)| super::discard_zero::Seen { image: &d.native, range: d.mips_layers(), act: d.act, row: d.row, filled, layout_after: d.layout_after })
        .collect();
    let reset = discards.iter().filter(|d| d.act == super::discard_zero::Act::Reset).count() as u64;
    let clears = discards.len() as u64 - reset - spans.iter().filter(|s| s.is_some()).count() as u64;
    super::discard_zero::seen(&seen, fills, fill_bytes, clears);
}

/// The bytes at title addresses `fill` and `need` zero `d` through, `None` where it is cleared. Only on a GFX12 host:
/// there the driver keeps nothing but texels in a colour image's binding (no DCC keys, CMASK or FMASK), so zero bytes
/// are zero texels in every mip and layer whatever the tiling.
fn fill_span(d: &Discard, gfx12: bool) -> Option<(u64, u64)> {
    if !gfx12 {
        return None;
    }
    let at = super::discard_zero::host_span(&d.native).filter(|span| span.0 == 0).map(|span| span.1);
    let desc = &d.native.desc;
    let whole = d.mips_layers() == (0, desc.mip_levels, 0, desc.array_layers);
    let (start, end) = super::discard_zero::fill_span(whole, at, d.native.memory_size)?;
    let bytes = end - start;
    (crate::um::mapped(start as usize, bytes as usize) && crate::um::transfer_buffer_at(start, bytes).is_some()).then_some((start, end))
}

/// `fill` and `need`: every range `fill_span` takes is zeroed through its bytes at the title address: the spans
/// sorted, touching and overlapping ones made one, one `vkCmdFillBuffer` of zero each, behind the call's full barrier
/// and with no barrier between them (they write one value). The other ranges are cleared (to zero, or to the poison),
/// in runs: a run is ranges whose bindings are known and share no byte with each other, and the first run also shares
/// none with a fill, so its `UNDEFINED -> GENERAL` barriers ride on the full barrier and its clears follow the fills
/// with nothing between; a range whose binding is unknown, or meets a fill or a range of the run so far, starts the
/// next run behind a dependency on every fill and clear before it. The same closing dependency as `each` follows.
/// Returns the fills made and their bytes.
fn zero_discards_filled(cmd: VkCommandBuffer, discards: &[Discard], spans: &[Option<(u64, u64)>], dirty: &mut DirtyStages, cleared: &mut Vec<u64>) -> (u64, u64) {
    let Some(vk) = backend::get() else {
        full_barrier(cmd);
        dirty.clear_all();
        return (0, 0);
    };
    let fits = |start: u64, end: u64| crate::um::transfer_buffer_at(start, end - start).is_some();
    let fills = super::discard_zero::merged(spans.iter().flatten().copied().collect(), fits);
    let buffers: Option<Vec<(u64, u64, u64)>> = fills
        .iter()
        .map(|&(start, end)| crate::um::transfer_buffer_at(start, end - start).map(|(buffer, offset)| (buffer, offset, end - start)))
        .collect();
    // `fill_span` found a buffer for every span and `merged` joins only what one buffer takes: without them, as `each`.
    let Some(buffers) = buffers else {
        full_barrier(cmd);
        dirty.clear_all();
        clear_discards(cmd, discards, dirty, cleared);
        return (0, 0);
    };
    let rest: Vec<&Discard> = discards.iter().zip(spans).filter(|(_, span)| span.is_none()).map(|(d, _)| d).collect();
    // A binding that meets a fill is as good as unknown: its range waits for the fills in a run of its own.
    let bindings: Vec<Option<(u64, u64, u64)>> = rest
        .iter()
        .map(|d| super::discard_zero::host_span(&d.native).filter(|&b| !fills.iter().any(|&(start, end)| super::discard_zero::meet(Some(b), Some((0, start, end))))))
        .collect();
    let runs = super::discard_zero::runs_apart(rest.len(), |j, k| super::discard_zero::meet(bindings[j], bindings[k]));
    let beside = runs.first().is_some_and(|run| bindings[run.start].is_some());
    let to_general = |d: &Discard, stage: VkPipelineStageFlags2, access: VkAccessFlags2| VkImageMemoryBarrier2 {
        oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        ..image_barrier(stage, access, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, d.image, d.range)
    };
    let full = VkMemoryBarrier2::between(
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
    );
    let first: Vec<VkImageMemoryBarrier2> = if beside {
        rest[runs[0].clone()].iter().map(|d| to_general(d, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT)).collect()
    } else {
        Vec::new()
    };
    emit_dependency(cmd, Some(full), &first);
    dirty.clear_all();
    for &(buffer, offset, bytes) in &buffers {
        // SAFETY: `cmd` is open outside a render pass; `offset..offset + bytes` lies in the identity buffer, both multiples of four.
        unsafe { (vk.ctx.dev.cmd_fill_buffer)(cmd, buffer, offset, bytes, 0) };
    }
    for (d, _) in discards.iter().zip(spans).filter(|(_, span)| span.is_some()) {
        cleared.push(d.image);
    }
    let zero = VkClearColorValue { uint32: [0; 4] };
    let poison = VkClearColorValue { float32: [super::discard_zero::POISON; 4] };
    for (k, run) in runs.into_iter().enumerate() {
        if k > 0 || !beside {
            let after = VkMemoryBarrier2::between(
                (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            );
            let images: Vec<VkImageMemoryBarrier2> =
                rest[run.clone()].iter().map(|d| to_general(d, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT)).collect();
            emit_dependency(cmd, Some(after), &images);
        }
        // A reset range is done by its barrier above: the title writes every texel before it reads one.
        for d in rest[run].iter().filter(|d| d.act != super::discard_zero::Act::Reset) {
            let value = if d.act == super::discard_zero::Act::Poison { &poison } else { &zero };
            // SAFETY: `cmd` is open outside a render pass; the image is live and in GENERAL after the barrier above.
            unsafe { (vk.ctx.dev.cmd_clear_color_image)(cmd, d.image, VK_IMAGE_LAYOUT_GENERAL, value, 1, &d.range) };
            cleared.push(d.image);
        }
    }
    close_zeroing(cmd, dirty, !buffers.is_empty());
    (fills.len() as u64, buffers.iter().map(|b| b.2).sum())
}

fn all_stale() -> Stale {
    Stale::TEXTURE.with(Stale::DATA).with(Stale::CONSTANT).with(Stale::INDIRECT)
}

fn units_in(bits: u32, of: &[(u32, Units)]) -> Units {
    of.iter().filter(|(bit, _)| bits & bit != 0).fold(Units::NONE, |all, (_, units)| all.with(*units))
}

fn state_units(state: u32) -> Units {
    const OF: [(u32, Units); 10] = [
        (STATE_VERTEX_AND_CBV, Units(Units::FRONT.0 | SHADING.0)),
        (STATE_INDEX_BUFFER | STATE_INDIRECT_ARGUMENT, Units::FRONT),
        (STATE_RENDER_TARGET, Units::COLOR),
        (STATE_UNORDERED_ACCESS, Units(SHADING.0 | Units::BUILD.0)),
        (STATE_DEPTH_WRITE | STATE_DEPTH_READ, Units::DEPTH),
        (STATE_NON_PIXEL_SHADER_RESOURCE, Units(Units::GEOMETRY.0 | Units::COMPUTE.0 | Units::BUILD.0)),
        (STATE_PIXEL_SHADER_RESOURCE, Units::PIXEL),
        (STATE_STREAM_OUT, Units::GEOMETRY),
        (STATE_COPY_DEST | STATE_COPY_SOURCE | STATE_RESOLVE_DEST | STATE_RESOLVE_SOURCE, Units::COPY),
        (STATE_RT_ACCELERATION_STRUCTURE, Units(SHADING.0 | Units::BUILD.0)),
    ];
    let named = units_in(state, &OF);
    if named.is_empty() { CARD } else { named }
}

fn state_stale(state: u32, buffer: bool) -> Stale {
    if state == STATE_COMMON {
        return all_stale();
    }
    let mut stale = Stale::NONE;
    if state & STATE_VERTEX_AND_CBV != 0 {
        stale = stale.with(Stale::CONSTANT).with(Stale::DATA);
    }
    if state & (STATE_UNORDERED_ACCESS | STATE_RT_ACCELERATION_STRUCTURE) != 0 {
        stale = stale.with(Stale::DATA);
    }
    if state & (STATE_PIXEL_SHADER_RESOURCE | STATE_NON_PIXEL_SHADER_RESOURCE) != 0 {
        stale = stale.with(shown(buffer));
    }
    if state & STATE_INDIRECT_ARGUMENT != 0 {
        stale = stale.with(Stale::INDIRECT);
    }
    stale
}

fn shown(buffer: bool) -> Stale {
    let read = Stale::TEXTURE.with(Stale::DATA);
    if buffer { read.with(Stale::CONSTANT) } else { read }
}

fn sync_units(sync: u32, access: u32) -> Units {
    const EVERY: u32 = 0x1;
    const SYNCS: [(u32, Units); 12] = [
        (0x2, Units::DRAWS),
        (0x4 | 0x800, Units::FRONT),
        (0x8, Units(Units::FRONT.0 | Units::GEOMETRY.0)),
        (0x10, Units::PIXEL),
        (0x20, Units::DEPTH),
        (0x40, Units::COLOR),
        (0x80, Units::COMPUTE),
        (0x200 | 0x400, Units::COPY),
        (0x1000, SHADING),
        (0x2000, Units(Units::GEOMETRY.0 | Units::COMPUTE.0)),
        (0x8000, Units(Units::COPY.0 | Units::COMPUTE.0)),
        (0x100 | 0x4000 | 0x80_0000 | 0x100_0000, Units(SHADING.0 | Units::BUILD.0)),
    ];
    const ACCESSES: [(u32, Units); 9] = [
        (ACCESS_VERTEX_BUFFER, Units(Units::FRONT.0 | Units::GEOMETRY.0)),
        (ACCESS_CONSTANT_BUFFER, SHADING),
        (ACCESS_INDEX_BUFFER | ACCESS_INDIRECT_ARGUMENT, Units::FRONT),
        (ACCESS_RENDER_TARGET, Units::COLOR),
        (ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, Units(SHADING.0 | Units::BUILD.0)),
        (ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, Units::DEPTH),
        (ACCESS_STREAM_OUTPUT, Units::GEOMETRY),
        (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_DEST | ACCESS_RESOLVE_SOURCE, Units::COPY),
        (ACCESS_STRUCTURE_READ | ACCESS_STRUCTURE_WRITE, Units(SHADING.0 | Units::BUILD.0)),
    ];
    let known = |bits: u32, of: &[(u32, Units)]| bits & !of.iter().fold(0, |all, (bit, _)| all | bit) == 0;
    let by_sync = if sync == 0 || sync & EVERY != 0 || !known(sync, &SYNCS) { CARD } else { units_in(sync, &SYNCS) };
    let by_access = if access == 0 || access == ACCESS_NO_ACCESS || !known(access, &ACCESSES) { CARD } else { units_in(access, &ACCESSES) };
    let both = Units(by_sync.0 & by_access.0);
    if both.is_empty() { by_sync } else { both }
}

fn access_stale(access: u32, buffer: bool) -> Stale {
    const PLAIN: u32 = ACCESS_INDEX_BUFFER
        | ACCESS_RENDER_TARGET
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_STREAM_OUTPUT
        | ACCESS_COPY_DEST
        | ACCESS_COPY_SOURCE
        | ACCESS_RESOLVE_DEST
        | ACCESS_RESOLVE_SOURCE;
    if access == ACCESS_NO_ACCESS {
        return Stale::NONE;
    }
    let of = [
        (ACCESS_VERTEX_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_STRUCTURE_READ | ACCESS_STRUCTURE_WRITE, Stale::DATA),
        (ACCESS_CONSTANT_BUFFER, Stale::CONSTANT.with(Stale::DATA)),
        (ACCESS_SHADER_RESOURCE, shown(buffer)),
        (ACCESS_INDIRECT_ARGUMENT, Stale::INDIRECT),
    ];
    let known = of.iter().fold(PLAIN, |all, (bit, _)| all | bit);
    if access == 0 || access & !known != 0 {
        return all_stale();
    }
    of.iter().filter(|(bit, _)| access & bit != 0).fold(Stale::NONE, |all, (_, stale)| all.with(*stale))
}

fn push_ask(asks: &mut Asks, ask: Ask) {
    if !asks.contains(&ask) {
        asks.push(ask);
    }
}

fn held_by(res: This) -> (Option<(u64, u64)>, bool) {
    crate::resource::made(res).map_or((None, true), |made| (super::textures::memory_of_resource(&made), made.desc.dimension < 2))
}

pub(super) fn asks_of_resources(barriers: &[D3d12ResourceBarrier], asks: &mut Asks) {
    for b in barriers.iter().filter(|b| b.flags != 1) {
        match b.ty {
            0 => {
                let (memory, buffer) = held_by(b.transition.resource);
                push_ask(asks, Ask {
                    from: state_units(b.transition.state_before),
                    to: state_units(b.transition.state_after),
                    stale: state_stale(b.transition.state_after, buffer),
                    memory: memory.or(Some(EVERYTHING)),
                });
            }
            2 => {
                let units = state_units(STATE_UNORDERED_ACCESS);
                let memory = if b.transition.resource.is_null() { None } else { held_by(b.transition.resource).0 };
                push_ask(asks, Ask { from: units, to: units, stale: Stale::DATA, memory });
            }
            _ => {
                let named: [This; 2] = unsafe { std::ptr::from_ref(&b.transition).cast::<[This; 2]>().read_unaligned() };
                let [before, after] = named.map(|res| if res.is_null() { None } else { held_by(res).0 });
                let any = |memory| Ask { from: CARD, to: CARD, stale: all_stale(), memory: Some(memory) };
                if before.is_none() && after.is_none() {
                    push_ask(asks, any(EVERYTHING));
                }
                before.into_iter().chain(after).for_each(|memory| push_ask(asks, any(memory)));
            }
        }
    }
}

pub(super) fn asks_of_groups(groups: &[D3d12BarrierGroup], asks: &mut Asks) -> bool {
    let mut read = true;
    for g in groups.iter().filter(|g| g.count != 0 && !g.ptr.is_null()) {
        let stride = match g.ty {
            0 => GLOBAL_BARRIER_BYTES,
            1 => TEXTURE_BARRIER_BYTES,
            2 => BUFFER_BARRIER_BYTES,
            _ => 0,
        };
        if stride == 0 || g.count > MOST_READ {
            read = false;
            continue;
        }
        for k in 0..g.count as usize {
            let entry = unsafe { g.ptr.add(k * stride) };
            let [sync_before, sync_after, before, after] = unsafe { entry.cast::<[u32; 4]>().read_unaligned() };
            let (memory, buffer) = match g.ty {
                0 if before == ACCESS_UNORDERED_ACCESS && after == ACCESS_UNORDERED_ACCESS => (None, true),
                0 => (Some(EVERYTHING), true),
                1 => {
                    let (memory, buffer) = held_by(unsafe { entry.add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned() });
                    (memory.or(Some(EVERYTHING)), buffer)
                }
                _ => {
                    let (res, offset, size) = unsafe {
                        (
                            entry.add(BUFFER_BARRIER_RESOURCE).cast::<This>().read_unaligned(),
                            entry.add(BUFFER_BARRIER_OFFSET).cast::<u64>().read_unaligned(),
                            entry.add(BUFFER_BARRIER_SIZE).cast::<u64>().read_unaligned(),
                        )
                    };
                    let part = held_by(res).0.map(|(start, end)| {
                        let from = start.saturating_add(offset).min(end);
                        let to = if size == 0 { end } else { from.saturating_add(size).min(end) };
                        if from < to { (from, to) } else { (start, end) }
                    });
                    (part.or(Some(EVERYTHING)), true)
                }
            };
            push_ask(asks, Ask {
                from: sync_units(sync_before, before),
                to: sync_units(sync_after, after),
                stale: if sync_after == 0 && after != ACCESS_NO_ACCESS { all_stale() } else { access_stale(after, buffer) },
                memory,
            });
        }
    }
    read
}

pub(super) struct Wipe {
    pub(super) image: u64,
    pub(super) range: VkImageSubresourceRange,
    pub(super) value: Option<VkClearColorValue>,
    pub(super) memory: Option<(u64, u64)>,
    pub(super) whole: bool,
}

impl Wipe {
    fn started_over(barrier: &VkImageMemoryBarrier2, res: This) -> Option<Self> {
        let range = barrier.subresourceRange;
        let memory = crate::resource::made(res).as_ref().and_then(super::textures::memory_of_resource);
        let depth = range.aspectMask & crate::vk::ffi::VK_IMAGE_ASPECT_DEPTH_BIT != 0;
        depth.then_some(Self { image: barrier.image, range, value: None, memory, whole: false })
    }

    pub(super) fn begin(&self, cmd: VkCommandBuffer) {
        const NOTHING: (VkPipelineStageFlags2, VkAccessFlags2) = (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
        let ((ss, sa), (ds, da)) = (NOTHING, NOTHING);
        emit_images(cmd, &[VkImageMemoryBarrier2 { oldLayout: VK_IMAGE_LAYOUT_UNDEFINED, ..image_barrier(ss, sa, ds, da, self.image, self.range) }]);
    }

    fn of(discard: &Discard) -> Self {
        let made = crate::resource::made(unsafe { (discard.entry as *const u8).add(TEXTURE_BARRIER_RESOURCE).cast::<This>().read_unaligned() });
        let memory = made.as_ref().and_then(super::textures::memory_of_resource);
        let shared = made.as_ref().is_none_or(|made| super::textures::lookup_with_shadow_gen(made).0.is_none_or(|(_, _, shared)| shared));
        let whole = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, discard.native.desc.mip_levels, discard.native.desc.array_layers);
        let covers = (whole.levelCount, whole.layerCount) == (discard.range.levelCount, discard.range.layerCount);
        Self {
            image: discard.image,
            range: discard.range,
            value: Some(match discard.act {
                super::discard_zero::Act::Poison => VkClearColorValue { float32: [super::discard_zero::POISON; 4] },
                _ => VkClearColorValue { uint32: [0; 4] },
            }),
            memory,
            whole: covers && !shared,
        }
    }
}

pub(super) enum Contents {
    Kept,
    Wiped(Vec<Wipe>),
    Recorded,
}

pub(super) fn contents(groups: &[D3d12BarrierGroup], queue: QueueKind) -> Contents {
    let mut wipes = Vec::new();
    if crate::vk::shared_targets::any() {
        let nvk = backend::get().is_some_and(|vk| vk.ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_NVK);
        let mut any = false;
        each_taken_up(groups, |barrier, res| {
            any = true;
            wipes.extend(Wipe::started_over(&barrier, res));
        });
        if any && !nvk {
            return Contents::Recorded;
        }
    }
    let discarded = groups.iter().filter(|g| g.ty == 1 && !g.ptr.is_null() && g.count <= MOST_READ).any(|g| {
        (0..g.count as usize).any(|k| {
            let flags = unsafe { g.ptr.add(k * TEXTURE_BARRIER_BYTES + TEXTURE_BARRIER_FLAGS).cast::<u32>().read_unaligned() };
            flags & TEXTURE_BARRIER_FLAG_DISCARD != 0
        })
    });
    let started_over = |wipes: Vec<Wipe>| if wipes.is_empty() { Contents::Kept } else { Contents::Wiped(wipes) };
    if !discarded {
        return started_over(wipes);
    }
    let (mode, reset) = effective_discard_mode();
    let (zeroed, skipped) = discards(groups, queue, mode, reset);
    if zeroed.is_empty() && skipped.is_empty() {
        return started_over(wipes);
    }
    if super::discard_zero::tally_on() || zeroed.iter().any(|discard| discard.act == super::discard_zero::Act::Reset) {
        return Contents::Recorded;
    }
    wipes.extend(zeroed.iter().map(Wipe::of));
    started_over(wipes)
}

fn with_paused_pass(
    mut src_stage: VkPipelineStageFlags2,
    mut src_access: VkAccessFlags2,
    mut dst_stage: VkPipelineStageFlags2,
    mut dst_access: VkAccessFlags2,
    paused_color: bool,
    paused_depth: bool,
) -> (VkPipelineStageFlags2, VkAccessFlags2, VkPipelineStageFlags2, VkAccessFlags2) {
    if paused_color {
        src_stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        dst_stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        dst_access |=
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if paused_depth {
        let depth_stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        src_stage |= depth_stages;
        src_access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_stage |= depth_stages;
        dst_access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    (src_stage, src_access, dst_stage, dst_access)
}

const PRE_RASTERIZATION: VkPipelineStageFlags2 = 1 << 38;

const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_STREAM_OUTPUT: u32 = 0x100;
const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
const ACCESS_COPY_DEST: u32 = 0x400;
const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_STRUCTURE_READ: u32 = 0x4000;
const ACCESS_STRUCTURE_WRITE: u32 = 0x8000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

fn enhanced_stages(sync: u32, access: u32) -> Option<VkPipelineStageFlags2> {
    const DRAW: u32 = 0x2;
    const INDEX_INPUT: u32 = 0x4;
    const VERTEX_SHADING: u32 = 0x8;
    const PIXEL_SHADING: u32 = 0x10;
    const DEPTH_STENCIL: u32 = 0x20;
    const RENDER_TARGET: u32 = 0x40;
    const COMPUTE_SHADING: u32 = 0x80;
    const COPY: u32 = 0x200;
    const RESOLVE: u32 = 0x400;
    const EXECUTE_INDIRECT: u32 = 0x800;
    const ALL_SHADING: u32 = 0x1000;
    const NON_PIXEL_SHADING: u32 = 0x2000;
    const CLEAR_UAV: u32 = 0x8000;
    const KNOWN: u32 = DRAW
        | INDEX_INPUT
        | VERTEX_SHADING
        | PIXEL_SHADING
        | DEPTH_STENCIL
        | RENDER_TARGET
        | COMPUTE_SHADING
        | COPY
        | RESOLVE
        | EXECUTE_INDIRECT
        | ALL_SHADING
        | NON_PIXEL_SHADING
        | CLEAR_UAV;

    if sync & !KNOWN != 0 {
        return None;
    }
    let mut stages = VK_PIPELINE_STAGE_2_NONE;
    if sync & DRAW != 0 {
        stages |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    }
    if sync & INDEX_INPUT != 0 {
        stages |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
    }
    if sync & (VERTEX_SHADING | ALL_SHADING | NON_PIXEL_SHADING) != 0 {
        stages |= PRE_RASTERIZATION;
        if access != ACCESS_NO_ACCESS && access & ACCESS_VERTEX_BUFFER != 0 {
            stages |= VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
        }
    }
    if sync & (PIXEL_SHADING | ALL_SHADING) != 0 {
        stages |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    }
    if sync & DEPTH_STENCIL != 0 {
        stages |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    }
    if sync & RENDER_TARGET != 0 {
        stages |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    if sync & (COMPUTE_SHADING | ALL_SHADING | NON_PIXEL_SHADING) != 0 {
        stages |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    if sync & COPY != 0 {
        stages |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    }
    if sync & RESOLVE != 0 {
        stages |= VK_PIPELINE_STAGE_2_RESOLVE_BIT;
    }
    if sync & EXECUTE_INDIRECT != 0 {
        stages |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    }
    if sync & CLEAR_UAV != 0 {
        stages |= VK_PIPELINE_STAGE_2_CLEAR_BIT
            | VK_PIPELINE_STAGE_2_COPY_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    Some(stages)
}

fn enhanced_access(access: u32) -> Option<VkAccessFlags2> {
    const KNOWN: u32 = ACCESS_VERTEX_BUFFER
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_INDEX_BUFFER
        | ACCESS_RENDER_TARGET
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_SHADER_RESOURCE
        | ACCESS_INDIRECT_ARGUMENT
        | ACCESS_COPY_DEST
        | ACCESS_COPY_SOURCE
        | ACCESS_RESOLVE_DEST
        | ACCESS_RESOLVE_SOURCE;

    if access == ACCESS_NO_ACCESS {
        return Some(VK_ACCESS_2_NONE);
    }
    if access == 0 || access & !KNOWN != 0 {
        return None;
    }
    let mut flags = VK_ACCESS_2_NONE;
    if access & ACCESS_VERTEX_BUFFER != 0 {
        flags |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
    }
    if access & ACCESS_CONSTANT_BUFFER != 0 {
        flags |= VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    }
    if access & ACCESS_INDEX_BUFFER != 0 {
        flags |= VK_ACCESS_2_INDEX_READ_BIT;
    }
    if access & ACCESS_RENDER_TARGET != 0 {
        flags |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0 {
        flags |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    }
    if access & ACCESS_DEPTH_STENCIL_WRITE != 0 {
        flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if access & ACCESS_DEPTH_STENCIL_READ != 0 {
        flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if access & ACCESS_SHADER_RESOURCE != 0 {
        flags |= VK_ACCESS_2_SHADER_READ_BIT;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        flags |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    if access & (ACCESS_COPY_DEST | ACCESS_RESOLVE_DEST) != 0 {
        flags |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if access & (ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE) != 0 {
        flags |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    Some(flags)
}

#[cfg(test)]
pub(crate) fn enhanced_dependency(
    words: &[[u32; 7]],
    queue: QueueKind,
) -> Option<(
    VkPipelineStageFlags2,
    VkAccessFlags2,
    VkPipelineStageFlags2,
    VkAccessFlags2,
)> {
    let (mut src_stage, mut src_access, mut dst_stage, mut dst_access) = (
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE,
    );
    let mut had_no_access_before = false;
    let mask_queue = |stages: VkPipelineStageFlags2, access: VkAccessFlags2| match queue {
        QueueKind::Graphics => (stages, access),
        QueueKind::Compute => (stages & !GRAPHICS_ONLY_STAGES, access & !GRAPHICS_ONLY_ACCESS),
        QueueKind::Transfer => (
            stages & !(GRAPHICS_ONLY_STAGES | COMPUTE_STAGES),
            access & !(GRAPHICS_ONLY_ACCESS | compute_access()),
        ),
    };
    for &[ty, sync_before, sync_after, access_before, access_after, ..] in words {
        if ty > 2 || sync_before == 0 || sync_after == 0 {
            return None;
        }
        if access_before == ACCESS_NO_ACCESS {
            had_no_access_before = true;
        }
        let raw_before_access = enhanced_access(access_before)?;
        let raw_after_access = enhanced_access(access_after)?;
        let (before_stage, before_access) =
            mask_queue(enhanced_stages(sync_before, access_before)?, raw_before_access);
        let (after_stage, after_access) =
            mask_queue(enhanced_stages(sync_after, access_after)?, raw_after_access);
        if before_stage == VK_PIPELINE_STAGE_2_NONE || after_stage == VK_PIPELINE_STAGE_2_NONE {
            return None;
        }
        src_stage |= before_stage;
        src_access |= before_access;
        dst_stage |= after_stage;
        dst_access |= after_access;
    }

    // Pure read-only sources (WAR / RAR) dirty no cache: drop `src_access` and L2-coherent destination accesses so RADV emits only the execution dependency;
    // keep non-through-L2 destinations (indirect, index, transfer) so deferred GL2 writebacks still flush.
    if !had_no_access_before && src_access != VK_ACCESS_2_NONE && (src_access & write_access_bits()) == 0 {
        src_access = VK_ACCESS_2_NONE;
        dst_access &= !THROUGH_L2_ACCESS;
    }

    Some((src_stage, src_access, dst_stage, dst_access))
}

pub(crate) const MOST_READ: u32 = 4096;

#[cfg(test)]
mod tests {
    use super::*;

    const SHADING: VkPipelineStageFlags2 = PRE_RASTERIZATION | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const UAV: VkAccessFlags2 = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    #[test]
    fn shader_scopes_make_the_dependency_they_name() {
        assert_eq!(
            enhanced_dependency(&[[2, 0x1000, 0x1000, 0x10, 0x10, 0, 0]], QueueKind::Graphics),
            Some((SHADING, UAV, SHADING, UAV))
        );
        assert_eq!(
            enhanced_dependency(&[[1, 0x80, 0x10, 0x10, 0x80, 3, 6]], QueueKind::Graphics),
            Some((
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                UAV,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT
            ))
        );
        let two = enhanced_dependency(
            &[[2, 0x80, 0x80, 0x10, 0x10, 0, 0], [0, 0x8, 0x10, 0x10, 0x2, 0, 0]],
            QueueKind::Graphics,
        )
        .unwrap();
        assert_eq!(two.0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | PRE_RASTERIZATION);
        assert_eq!(two.3, UAV | VK_ACCESS_2_UNIFORM_READ_BIT);
    }

    #[test]
    fn non_shader_enhanced_scopes_translate_precisely() {
        assert_eq!(
            enhanced_dependency(&[[2, 0x1000, 0x800, 0x10, 0x200, 0, 0]], QueueKind::Graphics),
            Some((
                SHADING,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
            ))
        );
        assert_eq!(
            enhanced_dependency(&[[1, 0x40, 0x1000, 0x8, 0x80, 2, 6]], QueueKind::Graphics),
            Some((
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                SHADING,
                VK_ACCESS_2_SHADER_READ_BIT
            ))
        );
        assert_eq!(
            enhanced_dependency(&[[1, 0x1000, 0x200, 0x10, 0x800, 3, 7]], QueueKind::Graphics),
            Some((
                SHADING,
                UAV,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT
            ))
        );
        assert_eq!(
            enhanced_dependency(&[[1, 0x20, 0x1000, 0x20, 0x80, 4, 6]], QueueKind::Graphics),
            Some((
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                SHADING,
                VK_ACCESS_2_SHADER_READ_BIT
            ))
        );
    }

    #[test]
    fn dirty_stages_prunes_already_drained_stages_and_preserves_non_l2_acquires() {
        let mut d = DirtyStages::ALL;
        let first = d.prune_and_update(SHADING, UAV, SHADING, UAV).unwrap();
        assert_eq!(first, (SHADING, UAV, SHADING, UAV));
        d.mark(DirtyStages::COMPUTE);
        let second = d.prune_and_update(SHADING, UAV, SHADING, UAV).unwrap();
        assert_eq!(
            second,
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, UAV, SHADING, UAV)
        );
        assert_eq!(
            d.prune_and_update(SHADING, VK_ACCESS_2_NONE, SHADING, VK_ACCESS_2_NONE),
            None
        );
        let ind = d
            .prune_and_update(
                SHADING,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            )
            .unwrap();
        assert_eq!(
            ind,
            (
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
            )
        );
    }

    #[test]
    fn dirty_stages_keeps_write_bits_across_war_and_image_barriers() {
        let mut d = DirtyStages::NONE;
        d.mark(DirtyStages::COMPUTE);
        let war = d
            .prune_and_update(SHADING, VK_ACCESS_2_NONE, SHADING, VK_ACCESS_2_NONE)
            .unwrap();
        assert_eq!(
            war,
            (
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_NONE,
                SHADING,
                VK_ACCESS_2_NONE
            )
        );
        assert_eq!(
            d.prune_and_update(SHADING, VK_ACCESS_2_NONE, SHADING, VK_ACCESS_2_NONE),
            None
        );
        // A buffer UAV -> ExecuteIndirect after this must still emit COMPUTE + UAV so RADV sets `l2_wb_pending` and flushes GL2 before CP PFP reads.
        let ind = d
            .prune_and_update(
                SHADING,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            )
            .unwrap();
        assert_eq!(
            ind,
            (
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
            )
        );

        let mut d = DirtyStages::NONE;
        d.mark(DirtyStages::GFX_SHADERS);
        let (img_ss, _, _, _) = d
            .prune_image(SHADING, UAV, SHADING, VK_ACCESS_2_SHADER_READ_BIT)
            .unwrap();
        assert_eq!(
            img_ss,
            PRE_RASTERIZATION | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
        );
        d.update_after_image_emit(img_ss);
        d.mark(DirtyStages::COMPUTE);
        let (img_ss2, _, _, _) = d
            .prune_image(SHADING, UAV, SHADING, VK_ACCESS_2_SHADER_READ_BIT)
            .unwrap();
        assert_eq!(img_ss2, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        d.update_after_image_emit(img_ss2);
        let ind = d
            .prune_and_update(
                SHADING,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            )
            .unwrap();
        assert_eq!(
            ind,
            (
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                UAV,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
            )
        );
    }

    #[test]
    fn copied_depth_needs_a_memory_barrier_for_access_through_shared_storage() {
        let aspect = backend::VK_IMAGE_ASPECT_DEPTH_BIT;
        let copy = state_to_vk(STATE_COPY_DEST).1;
        let storage = state_to_vk(STATE_UNORDERED_ACCESS).1;
        assert!(!texture_image_barrier_eligible(copy, storage, aspect, true, true));
        assert!(texture_image_barrier_eligible(copy, storage, aspect, true, false));
        assert!(!texture_image_barrier_eligible(
            enhanced_access(ACCESS_COPY_DEST).unwrap(),
            enhanced_access(ACCESS_UNORDERED_ACCESS).unwrap(),
            aspect,
            true,
            true,
        ));
    }

    #[test]
    fn before_records_masks_excludes_color_and_depth_attachments() {
        let mut dirty = DirtyStages::ALL;
        let (ss, sa, ds, da) = before_records_masks(&mut dirty).expect("ALL should emit");
        assert_eq!(ss & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
        assert_eq!(ss & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0);
        assert_eq!(ss & (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT), 0);
        assert_eq!(sa & (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT), 0);
        assert_eq!(ds, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        assert_eq!(da, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        // Color and depth dirty bits must remain set for later attachment barriers.
        assert_ne!(dirty.0 & DirtyStages::COLOR_ATT, 0);
        assert_ne!(dirty.0 & DirtyStages::DEPTH_ATT, 0);
        assert_eq!(ss & (PRE_RASTERIZATION | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT), 0);
        assert_eq!(dirty.0 & (DirtyStages::CS_EXEC | DirtyStages::TRANSFER), 0);
        assert_ne!(dirty.0 & DirtyStages::GFX_EXEC, 0);

        let mut drawn = DirtyStages::ALL;
        drawn.mark(DirtyStages::DRAWN_STORAGE);
        let (ss, ..) = before_records_masks(&mut drawn).expect("a draw that wrote storage is waited for");
        assert_ne!(ss & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0);
        assert_eq!(drawn.0 & (DirtyStages::GFX_SHADERS | DirtyStages::COMPUTE | DirtyStages::TRANSFER | DirtyStages::DRAWN_STORAGE), 0);

        // A color-only dirty state requires no buffer barrier before record packing.
        let mut color_only = DirtyStages::NONE;
        color_only.mark(DirtyStages::COLOR_ATT | DirtyStages::DEPTH_ATT);
        let (ss, sa, ..) = before_records_masks(&mut color_only).unwrap();
        assert_eq!((ss, sa), (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_NONE));
        assert_ne!(color_only.0 & DirtyStages::COLOR_ATT, 0);
        assert_ne!(color_only.0 & DirtyStages::DEPTH_ATT, 0);

        // Image-only transfer clears/copies do not write indirect argument buffers and must stay dirty.
        let mut image_transfer = DirtyStages::NONE;
        image_transfer.mark(DirtyStages::TRANSFER);
        let (ss, sa, ..) = before_records_masks(&mut image_transfer).unwrap();
        assert_eq!((ss, sa), (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_NONE));
        assert_ne!(image_transfer.0 & DirtyStages::TRANSFER, 0);

        // Buffer-writing transfers must flush before record packing and clear BUF_TRANSFER.
        let mut buf_transfer = DirtyStages::NONE;
        buf_transfer.mark(DirtyStages::TRANSFER | DirtyStages::BUF_TRANSFER);
        let (ss, sa, _, _) = before_records_masks(&mut buf_transfer).expect("BUF_TRANSFER must emit");
        assert_ne!(ss & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0);
        assert_ne!(sa & VK_ACCESS_2_TRANSFER_WRITE_BIT, 0);
        assert_eq!(buf_transfer.0 & DirtyStages::BUF_TRANSFER, 0);
    }

    #[test]
    fn dedup_and_subsume_images_merges_same_range_and_drops_covered_barriers() {
        let cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        let ps = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        let all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        let whole = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 4, 2);
        let mip1 = VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 1,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        let mips_0_2 = VkImageSubresourceRange { levelCount: 2, ..whole };
        let mips_1_2 = VkImageSubresourceRange { baseMipLevel: 1, levelCount: 2, ..whole };

        // 1. Same image, same range, same GENERAL->GENERAL: merges all four masks into one entry.
        let mut imgs = vec![
            image_barrier(cs, VK_ACCESS_2_SHADER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 7, mip1),
            image_barrier(cs, VK_ACCESS_2_SHADER_READ_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1),
        ];
        dedup_and_subsume_images(&mut imgs, None);
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].srcAccessMask, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);
        assert_eq!(imgs[0].dstAccessMask, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);

        // 2. Wider range covering narrower range with covering masks drops the narrower entry;
        //    wider range with weaker masks keeps both.
        let mut imgs = vec![
            image_barrier(cs, UAV, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1),
            image_barrier(all, UAV, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, whole),
        ];
        dedup_and_subsume_images(&mut imgs, None);
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].subresourceRange.levelCount, 4);

        let mut imgs = vec![
            image_barrier(cs, VK_ACCESS_2_SHADER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1),
            image_barrier(cs, VK_ACCESS_2_SHADER_READ_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, whole),
        ];
        dedup_and_subsume_images(&mut imgs, None);
        assert_eq!(imgs.len(), 2, "weaker wider barrier must not subsume stronger narrow barrier");

        // 3. Global VkMemoryBarrier2 subsumes covered GENERAL->GENERAL image barriers only.
        let global = VkMemoryBarrier2::between(
            (all, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT),
            (ps, VK_ACCESS_2_SHADER_READ_BIT),
        );
        let reset = VkImageMemoryBarrier2 {
            oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            ..image_barrier(cs, VK_ACCESS_2_SHADER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1)
        };
        let qfot = VkImageMemoryBarrier2 {
            srcQueueFamilyIndex: 0,
            dstQueueFamilyIndex: 1,
            ..image_barrier(cs, VK_ACCESS_2_SHADER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 8, mip1)
        };
        let mut imgs = vec![
            image_barrier(cs, VK_ACCESS_2_SHADER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1),
            image_barrier(cs, VK_ACCESS_2_TRANSFER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 9, mip1),
            reset,
            qfot,
        ];
        dedup_and_subsume_images(&mut imgs, Some(&global));
        assert_eq!(imgs.len(), 3, "only the covered plain barrier drops; uncovered access, reset, and QFOT stay");
        assert_eq!(imgs[0].image, 9);
        assert_eq!(imgs[1].oldLayout, VK_IMAGE_LAYOUT_UNDEFINED);
        assert_eq!(imgs[2].srcQueueFamilyIndex, 0);
        assert_eq!(imgs[2].dstQueueFamilyIndex, 1);

        // 4. Partially overlapping ranges and non-plain barriers never merge or subsume each other.
        let mut imgs = vec![
            image_barrier(cs, UAV, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mips_0_2),
            image_barrier(cs, UAV, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mips_1_2),
            reset,
            image_barrier(cs, VK_ACCESS_2_TRANSFER_WRITE_BIT, ps, VK_ACCESS_2_SHADER_READ_BIT, 7, mip1),
        ];
        dedup_and_subsume_images(&mut imgs, None);
        assert_eq!(imgs.len(), 4, "overlapping ranges and UNDEFINED->GENERAL resets stay separate");
    }
}

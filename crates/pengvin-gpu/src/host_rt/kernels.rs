use crate::vk::compute::Kernels;

use crate::vk::context::VkContext;
use crate::vk::ffi::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DecodeQuant24Args {
    pub src_vb: u64,
    pub dst_vb: u64,
    pub vertex_count: u32,
    pub src_stride: u32,
    /// The vertices from here on are not read: they become NaN ones.
    pub readable: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<DecodeQuant24Args>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DecodeMeshletIbArgs {
    pub src_ib: u64,
    pub dst_ib: u64,
    pub tri_count: u32,
    pub vertex_count: u32,
    pub flip_winding: u32,
    /// How many bytes may be read from the dword `src_ib` is in.
    pub src_bytes: u32,
}
const _: () = assert!(size_of::<DecodeMeshletIbArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemapInstancesArgs {
    pub src_va: u64,
    pub dst_va: u64,
    pub table_va: u64,
    pub stats_va: u64,
    pub num_instances: u32,
    pub table_mask: u32,
    /// Non-zero: unmapped valid BLAS VAs pass through (in-place host structure); zero: they are zeroed as misses.
    pub passthrough_unmapped: u32,
    pub near_radius: u32,
    pub room: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<RemapInstancesArgs>() == 56);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemapStats {
    pub resolved: u32,
    pub misses: u32,
    pub sanitized: u32,
    pub missing: u32,
    pub first_missing: Option<(u32, u64)>,
    pub left_named: u32,
}

impl RemapStats {
    pub fn from_words(w: &[u32; REMAP_STATS_WORDS]) -> Self {
        let missing = w[REMAP_STAT_MISSING];
        Self {
            resolved: w[REMAP_STAT_RESOLVED],
            misses: w[REMAP_STAT_MISSES],
            sanitized: w[REMAP_STAT_SANITIZED],
            missing,
            first_missing: (missing != 0).then(|| {
                (
                    w[REMAP_STAT_FIRST_INDEX],
                    u64::from(w[REMAP_STAT_FIRST_BLAS_LO])
                        | (u64::from(w[REMAP_STAT_FIRST_BLAS_HI]) << 32),
                )
            }),
            left_named: w[REMAP_STAT_LEFT_NAMED],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyDwordsArgs {
    pub src_va: u64,
    pub dst_va: u64,
    pub count: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<CopyDwordsArgs>() == 24);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VertexExtremesArgs {
    pub src_vb: u64,
    pub dst: u64,
    pub vertex_count: u32,
    pub stride: u32,
}
const _: () = assert!(size_of::<VertexExtremesArgs>() == 24);

include!("prep.rs");

pub struct HostRtPipelines(Kernels<{ PrepKernel::ALL.len() }>);

impl HostRtPipelines {
    pub fn new(ctx: &'static VkContext) -> Result<Self, String> {
        let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 64 };
        let layout = ctx.pipeline_layout(&[], &[range]).map_err(|error| format!("host_rt: {error}"))?;
        Ok(Self(Kernels::new(layout)))
    }

    pub fn pipeline(&self, kernel: PrepKernel) -> Result<VkPipeline, String> {
        self.0.get(kernel as usize, || kernel.module()).map_err(|error| format!("host_rt: {error}"))
    }

    pub fn dispatch<T>(
        &self,
        cmd: VkCommandBuffer,
        kernel: PrepKernel,
        args: &T,
        groups: u32,
    ) -> Result<(), String> {
        if groups != 0 {
            self.dispatch_pipeline(cmd, self.pipeline(kernel)?, args, groups);
        }
        Ok(())
    }

    pub fn dispatch_pipeline<T>(&self, cmd: VkCommandBuffer, pipe: VkPipeline, args: &T, groups: u32) {
        if groups == 0 {
            return;
        }
        self.dispatch_grid(cmd, pipe, args, groups, 1);
    }

    pub(super) fn dispatch_grid<T>(
        &self,
        cmd: VkCommandBuffer,
        pipe: VkPipeline,
        args: &T,
        groups: u32,
        rows: u32,
    ) {
        unsafe { self.0.dispatch(cmd, pipe, args, [groups, rows, 1]) };
    }
}

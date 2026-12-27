use super::{CompilePolicy, HeadroomRule};
use crate::vk::ffi::{VK_DRIVER_ID_MESA_NVK, VK_DRIVER_ID_MESA_RADV, VK_DRIVER_ID_NVIDIA_PROPRIETARY};

pub(super) mod nvidia;
mod nvk;
pub(super) mod other;
mod radv;

#[derive(Clone, Copy)]
enum Driver {
    Radv,
    Nvidia,
    Nvk,
    Other,
}

impl Driver {
    const fn of(driver_id: u32) -> Self {
        match driver_id {
            VK_DRIVER_ID_MESA_RADV => Self::Radv,
            VK_DRIVER_ID_NVIDIA_PROPRIETARY => Self::Nvidia,
            VK_DRIVER_ID_MESA_NVK => Self::Nvk,
            _ => Self::Other,
        }
    }
}

/// The choices each driver answers in its own file, always in full: `..` would hide a missing answer.
pub(super) struct DriverRules {
    /// The driver's WSI understands `VkSwapchainImagesListedByUsePENGVIN` (patches/mesa.patch).
    pub lists_swapchain_images_by_use: bool,
    pub headroom: HeadroomRule,
    pub mesh_batches: super::MeshBatches,
    pub spills_to_system_only_memory: bool,
    /// Which features may turn on `VK_KHR_shader_quad_control`; the card still has to qualify.
    pub quad_control: super::QuadControlUses,
    pub spills_textures_on_budget: bool,
    /// Residency never moves a buffer that shaders write to RAM.
    pub keeps_written_buffers: bool,
    pub compile: CompilePolicy,
    /// The card can use the title's RAM itself, imported into the arena.
    pub imports_title_memory: bool,
    /// The most queues to take from a compute-only family while the title's memory is copied to the card, then while it is shared.
    pub compute_queues: [u32; 2],
    /// Measure whether 32-bit denormals are flushed when the driver reports neither mode.
    pub probes_f32_flush: bool,
    /// The driver can run the neural reconstruction network (the card still has to qualify).
    pub neural_reconstruction: bool,
    pub shader: ShaderRules,
    /// Import the dense title heap from RAM through a dma-buf (`VK_EXT_external_memory_dma_buf`).
    pub imports_dma_buf_heap: bool,
}

/// The part of `ShaderFacts` that no Vulkan property reports.
pub(super) struct ShaderRules {
    pub pack_half_not_rtz: bool,
    pub uniform_mesh_outputs: bool,
    pub guarded_lane_shuffle: bool,
    pub widen_rcp_f16: bool,
    pub nvidia_shapes: bool,
    pub compute_ssa: bool,
    pub keeps_nan_payloads: bool,
    pub split_utof: bool,
    pub log2: bool,
    pub abs_as_select: bool,
    pub constant_phi_as_select: bool,
}

pub(super) const fn rules(driver_id: u32) -> &'static DriverRules {
    match Driver::of(driver_id) {
        Driver::Radv => &radv::RULES,
        Driver::Nvidia => &nvidia::RULES,
        Driver::Nvk => &nvk::RULES,
        Driver::Other => &other::RULES,
    }
}

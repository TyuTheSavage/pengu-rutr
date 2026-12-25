//! The ray-tracing parts the menu's Custom mode switches one at a time. Each part's ray-query programs read one
//! word before they trace: while the part's bit is set, they see no TLAS and their rays miss. The bit is read on
//! the card every dispatch, so a switch applies at once and builds nothing.
//!
//! Programs that only shade or filter what another part's rays hit (`DeferredGather`, `RaytraceShadows`,
//! `GatherAlphaVBuffer`) follow those rays and have no part; neither do `CollisionRaytraced` and
//! `ComputeClosestDepth`, which are not lighting.

use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Reflections,
    /// Screen probes and the irradiance cache: global illumination.
    Lighting,
    Shadows,
}

impl Part {
    pub const ALL: [Self; 3] = [Self::Reflections, Self::Lighting, Self::Shadows];

    pub const fn bit(self) -> u32 {
        1 << self as u32
    }
}

/// The title's ray-query compute programs by `pengvin_shader::spirv::program_id`, from the census of its shipped
/// programs.
const PROGRAMS: [(u32, Part); 54] = [
    (0xc778b5f2, Part::Lighting), // CS_IrradianceCache_GatherVBuffer_WithFar_cc76bb5a_Wrapped
    (0xc4ec295b, Part::Lighting), // CS_IrradianceCache_GatherVBuffer_cc76bb5a_Wrapped
    (0x1793168f, Part::Lighting), // CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774_Wrapped
    (0x8f007738, Part::Lighting), // CS_IrradianceCache_ShadowTrace_ad5ad774_Wrapped
    (0xcfd143c2, Part::Lighting), // CS_Primary_GatherVBuffer_WithFar_cc76bb5a_Wrapped
    (0x48e74237, Part::Lighting), // CS_Primary_GatherVBuffer_cc76bb5a_Wrapped
    (0x0fd6e973, Part::Lighting), // CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_1b4df702_Wrapped
    (0xebd6852d, Part::Lighting), // CS_ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_WithFar_1b4df702_Wrapped
    (0xec00f895, Part::Lighting), // CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702_Wrapped
    (0x106be9ce, Part::Lighting), // CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_WithFar_1b4df702_Wrapped
    (0x49feac3c, Part::Lighting), // CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_43a82a92_Wrapped
    (0x7092fb0d, Part::Lighting), // CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92_Wrapped
    (0x62142fc4, Part::Lighting), // CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_WithFar_ff46f98f_Wrapped
    (0x07a72baf, Part::Lighting), // CS_ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_ff46f98f_Wrapped
    (0xe9c1c1e0, Part::Reflections), // CS_PPR_Raytrace_20903719_Wrapped
    (0xf5ac780e, Part::Reflections), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_ca043b62_Wrapped
    (0x75305ff8, Part::Reflections), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_ca043b62_Wrapped
    (0x7aeb02d1, Part::Reflections), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_507353b4_Wrapped
    (0x865495e4, Part::Reflections), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar_507353b4_Wrapped
    (0xa5500c72, Part::Reflections), // CS_RaytraceVBuffer_ShaderBinning_WithFar_cc9d9f89_Wrapped
    (0xc1c10d9b, Part::Reflections), // CS_RaytraceVBuffer_ShaderBinning_cc9d9f89_Wrapped
    (0xb4ced3ec, Part::Shadows), // CS_LaserLightShadowRaytracing_c3ab3042_Wrapped
    (0xc5b209ab, Part::Shadows), // CS_RTDistantLODLightShadow_1f264f64_Wrapped
    (0x6fcc4cb0, Part::Shadows), // CS_RTDistantShadowTrace32_Tiled_d6296256_Wrapped
    (0xc7dcd663, Part::Shadows), // CS_RTDistantShadowTraceLeakPlug32_Tiled_d6296256_Wrapped
    (0x3a87e43f, Part::Shadows), // CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled_d6296256_Wrapped
    (0xddbcf64c, Part::Shadows), // CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled_d6296256_Wrapped
    (0x0dd28ca6, Part::Shadows), // CS_RTShadowTrace32HQFarOnly_e7bb4f6b_Wrapped
    (0x9f5efd21, Part::Shadows), // CS_RTShadowTrace32HQ_0c84ea88_Wrapped
    (0x423ad4fb, Part::Shadows), // CS_RTShadowTrace32HQ_TiledFarOnly_878e50eb_Wrapped
    (0x44d51a6b, Part::Shadows), // CS_RTShadowTrace32HQ_Tiled_bfd3b062_Wrapped
    (0x19b0078c, Part::Shadows), // CS_RTShadowTrace32TemporalHQFarOnly_e7bb4f6b_Wrapped
    (0x87406d32, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_0c84ea88_Wrapped
    (0xddabdcda, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver2RPPFarOnly_e7bb4f6b_Wrapped
    (0x1ecc6bdc, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver2RPP_0c84ea88_Wrapped
    (0x9471e6d4, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver2RPP_TiledFarOnly_878e50eb_Wrapped
    (0xcb27e24b, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled_bfd3b062_Wrapped
    (0x3bdca31b, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver4RPPFarOnly_e7bb4f6b_Wrapped
    (0xed16b197, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver4RPP_0c84ea88_Wrapped
    (0x596b22d4, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver4RPP_TiledFarOnly_878e50eb_Wrapped
    (0xf3824cb5, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver4RPP_Tiled_bfd3b062_Wrapped
    (0x6044bf76, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver8RPPFarOnly_e7bb4f6b_Wrapped
    (0x4625ca4e, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver8RPP_0c84ea88_Wrapped
    (0xb5209f3b, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver8RPP_TiledFarOnly_878e50eb_Wrapped
    (0xc62f8300, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_OneOver8RPP_Tiled_bfd3b062_Wrapped
    (0xf080b0cf, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_TiledFarOnly_878e50eb_Wrapped
    (0x76bc4f8e, Part::Shadows), // CS_RTShadowTrace32TemporalHQ_Tiled_bfd3b062_Wrapped
    (0x4c3d2e6c, Part::Shadows), // CS_TraceShadowRays_Checkerboard_c568be8a_Wrapped
    (0x41bffdc1, Part::Shadows), // CS_TraceShadowRays_Eighth_db2f6be8_Wrapped
    (0xeed669c8, Part::Shadows), // CS_TraceShadowRays_FullAdaptive_ae7b9cf0_Wrapped
    (0x0b6e913a, Part::Shadows), // CS_TraceShadowRays_Full_457a0336_Wrapped
    (0x6f69776b, Part::Shadows), // CS_TraceShadowRays_Fullres_f554d195_Wrapped
    (0x7e3aa9c3, Part::Shadows), // CS_TraceShadowRays_Half_8988d8a5_Wrapped
    (0xfa2d6699, Part::Shadows), // CS_TraceShadowRays_Quarter_2d98e5c6_Wrapped
];

pub(crate) fn part_of(program: u32) -> Option<Part> {
    PROGRAMS.iter().find(|(id, _)| *id == program).map(|&(_, part)| part)
}

pub(crate) struct MenuChoice(AtomicU32);

impl MenuChoice {
    pub(crate) const fn unset() -> Self {
        Self(AtomicU32::new(u32::MAX))
    }

    pub(crate) fn set(&self, value: u32) {
        self.0.store(value, Ordering::Relaxed);
    }

    pub(crate) fn or_launch(&self, launch: impl FnOnce() -> u32) -> u32 {
        match self.0.load(Ordering::Relaxed) {
            u32::MAX => launch(),
            value => value,
        }
    }
}

/// The parts switched off, as the menu last set them.
static OFF: MenuChoice = MenuChoice::unset();

/// Rays of the parts in `mask` (bits of [`Part::bit`]) miss from the next dispatch.
pub fn set_parts_off(mask: u32) {
    OFF.set(mask);
    crate::d3d12x::rq_null_tlas::write_parts_off(mask);
}

pub(crate) fn parts_off() -> u32 {
    OFF.or_launch(|| crate::settings::settings().ray_tracing_parts_off)
}

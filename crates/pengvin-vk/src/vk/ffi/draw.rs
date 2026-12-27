use super::*;
use crate::vk::{VkContext, VkExtensions, host::Refusal};

const DYNAMIC: &str = "Vulkan 1.3, VK_EXT_extended_dynamic_state, or VK_EXT_shader_object";
const DYNAMIC2: &str = "Vulkan 1.3, VK_EXT_extended_dynamic_state2, or VK_EXT_shader_object";
const DYNAMIC3: &str = "VK_EXT_extended_dynamic_state3 or VK_EXT_shader_object";
const ADDRESS: &str = "VK_KHR_device_address_commands";
const COUNT: &str =
    "VK_KHR_device_address_commands with (Vulkan 1.2 or VK_KHR_draw_indirect_count)";
const OBJECT: &str = "VK_EXT_shader_object";
const DEPTH_CLIP: &str = "VK_EXT_depth_clip_enable with VK_EXT_shader_object";

macro_rules! commands {
    (@ty $ty:ty, $provider:expr) => { $ty };
    (@ty $ty:ty) => { Option<$ty> };
    (@set $value:expr, $provider:expr) => { $value };
    (@set $value:expr) => { Some($value) };
    (@get $dev:ident, $load:expr, cmd_push_constants) => { Some($dev.cmd_push_constants) };
    (@get $dev:ident, $load:expr, cmd_draw) => { Some($dev.cmd_draw) };
    (@get $dev:ident, $load:expr, cmd_dispatch) => { Some($dev.cmd_dispatch) };
    (@get $dev:ident, $load:expr, $cached:ident) => { $dev.$cached };
    (@get $dev:ident, $load:expr) => { $load };
    ($($field:ident: $ty:ty = $name:literal $(or $alt:literal)? $(from $cached:ident)? $(if $enabled:ident)? $(=> $provider:expr)?,)+) => {
        pub struct DrawCommands {
            $(pub $field: commands!(@ty $ty $(, $provider)?),)+
        }

        impl DrawCommands {
            #[cfg(feature = "frame-work")]
            pub fn offline<const COLLECT: bool>() -> Self {
                use crate::vk::recorded::{Count, Name};
                Self {
                    $($field: {
                        struct Slot;
                        impl Name for Slot {
                            const NAME: &'static std::ffi::CStr = $name;
                        }
                        commands!(@set <$ty as Count>::offline::<Slot, COLLECT>() $(, $provider)?)
                    },)+
                }
            }

            fn load(
                dev: &VkDeviceFns,
                device: VkDevice,
                proc: PFN_vkGetDeviceProcAddr,
                label: &str,
                caps: &VkExtensions,
            ) -> Result<Self, Refusal> {
                Ok(Self {
                    $($field: {
                        let found: Option<$ty> = commands!(@get dev, {
                            $(if !caps.$enabled { None } else)? {
                                let found = unsafe { load_device_fn(proc, device, $name) }
                                    $(.or_else(|| unsafe { load_device_fn(proc, device, $alt) }))?;
                                #[cfg(feature = "frame-work")]
                                let found = crate::vk::recorded::observe!(found, $name, $ty);
                                found
                            }
                        } $(, $cached)?);
                        let found = crate::vk::tape::laid(found, $name);
                        found$(.ok_or_else(|| Refusal::NoEntry {
                            device: label.to_owned(),
                            entry: $name,
                            provider: $provider,
                        })?)?
                    },)+
                })
            }
        }
    };
}

impl VkContext {
    pub fn draw_commands(&self) -> Result<DrawCommands, Refusal> {
        DrawCommands::load(
            &self.dev,
            self.device,
            self.inst.get_device_proc_addr,
            &self.device_name,
            &self.extensions,
        )
    }

    pub fn module_identifier_fn(&self) -> Option<PFN_vkGetShaderModuleCreateInfoIdentifierEXT> {
        if !self.extensions.shader_module_identifier {
            return None;
        }
        unsafe {
            load_device_fn(
                self.inst.get_device_proc_addr,
                self.device,
                c"vkGetShaderModuleCreateInfoIdentifierEXT",
            )
        }
    }
}

pub type BufferScope = unsafe extern "system" fn(VkCommandBuffer, *const VkMemoryBarrier2) -> u32;
pub type BufferScopeDep =
    unsafe extern "system" fn(VkCommandBuffer, *const VkDependencyInfo) -> u32;
pub type SetValue = unsafe extern "system" fn(VkCommandBuffer, u32);
type SetFaces = unsafe extern "system" fn(VkCommandBuffer, u32, u32);
type SetColors = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const u32);
type SetEquations = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const [u32; 6]);
type ResolveImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    VkImageLayout,
    VkImage,
    VkImageLayout,
    u32,
    *const VkImageResolve,
);
type DrawIndirect = unsafe extern "system" fn(VkCommandBuffer, *const VkDrawIndirect2Info);
type DrawCount = unsafe extern "system" fn(VkCommandBuffer, *const VkDrawIndirectCount2Info);
type CopyRegion = unsafe extern "system" fn(VkCommandBuffer, *const VkCopyDeviceMemoryImageInfo);
type UpdateMemory = unsafe extern "system" fn(
    VkCommandBuffer,
    *const VkDeviceAddressRange,
    u32,
    u64,
    *const c_void,
);
type CopyQueries = unsafe extern "system" fn(
    VkCommandBuffer,
    VkQueryPool,
    u32,
    u32,
    *const VkStridedDeviceAddressRange,
    u32,
    u32,
);

commands! {
    trim_command_pool: unsafe extern "system" fn(VkDevice, VkCommandPool, u32) = c"vkTrimCommandPool" or c"vkTrimCommandPoolKHR" => "Vulkan 1.1 or VK_KHR_maintenance1",

    cmd_push_constants: PFN_vkCmdPushConstants = c"vkCmdPushConstants" from cmd_push_constants => "Vulkan 1.0",
    cmd_push_data: crate::vk::heap::PushDataFn = c"vkCmdPushDataEXT" if descriptor_heap,
    cmd_draw: PFN_vkCmdDraw = c"vkCmdDraw" from cmd_draw => "Vulkan 1.0",
    cmd_dispatch: PFN_vkCmdDispatch = c"vkCmdDispatch" from cmd_dispatch => "Vulkan 1.0",
    cmd_draw_indexed: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, i32, u32) = c"vkCmdDrawIndexed" => "Vulkan 1.0",
    cmd_draw_mesh_tasks_ext: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32) = c"vkCmdDrawMeshTasksEXT",
    cmd_buffer_scope: BufferScope = c"vkCmdBufferScopePENGVIN",
    cmd_buffer_scope_dep: BufferScopeDep = c"vkCmdBufferScopeDepPENGVIN",
    cmd_set_viewport_with_count: unsafe extern "system" fn(VkCommandBuffer, u32, *const VkViewport) = c"vkCmdSetViewportWithCount" or c"vkCmdSetViewportWithCountEXT",
    cmd_set_scissor_with_count: unsafe extern "system" fn(VkCommandBuffer, u32, *const VkRect2D) = c"vkCmdSetScissorWithCount" or c"vkCmdSetScissorWithCountEXT",

    cmd_set_primitive_restart_enable: SetValue = c"vkCmdSetPrimitiveRestartEnable" or c"vkCmdSetPrimitiveRestartEnableEXT" => DYNAMIC2,
    cmd_set_primitive_topology: SetValue = c"vkCmdSetPrimitiveTopology" or c"vkCmdSetPrimitiveTopologyEXT",
    cmd_set_blend_constants: unsafe extern "system" fn(VkCommandBuffer, *const [f32; 4]) = c"vkCmdSetBlendConstants" => "Vulkan 1.0",
    cmd_set_cull_mode: SetValue = c"vkCmdSetCullMode" or c"vkCmdSetCullModeEXT" => DYNAMIC,
    cmd_set_front_face: SetValue = c"vkCmdSetFrontFace" or c"vkCmdSetFrontFaceEXT" => DYNAMIC,
    cmd_set_stencil_reference: SetFaces = c"vkCmdSetStencilReference" => "Vulkan 1.0",
    cmd_set_depth_bounds: unsafe extern "system" fn(VkCommandBuffer, f32, f32) = c"vkCmdSetDepthBounds" => "Vulkan 1.0",
    cmd_set_depth_bounds_test_enable: SetValue = c"vkCmdSetDepthBoundsTestEnable" or c"vkCmdSetDepthBoundsTestEnableEXT",
    cmd_set_depth_bias: unsafe extern "system" fn(VkCommandBuffer, f32, f32, f32) = c"vkCmdSetDepthBias" => "Vulkan 1.0",
    cmd_set_stencil_compare_mask: SetFaces = c"vkCmdSetStencilCompareMask" => "Vulkan 1.0",
    cmd_set_stencil_write_mask: SetFaces = c"vkCmdSetStencilWriteMask" => "Vulkan 1.0",
    cmd_set_stencil_op: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32, u32) = c"vkCmdSetStencilOp" or c"vkCmdSetStencilOpEXT" => DYNAMIC,
    cmd_set_depth_test_enable: SetValue = c"vkCmdSetDepthTestEnable" or c"vkCmdSetDepthTestEnableEXT" => DYNAMIC,
    cmd_set_depth_write_enable: SetValue = c"vkCmdSetDepthWriteEnable" or c"vkCmdSetDepthWriteEnableEXT" => DYNAMIC,
    cmd_set_depth_compare_op: SetValue = c"vkCmdSetDepthCompareOp" or c"vkCmdSetDepthCompareOpEXT" => DYNAMIC,
    cmd_set_stencil_test_enable: SetValue = c"vkCmdSetStencilTestEnable" or c"vkCmdSetStencilTestEnableEXT" => DYNAMIC,
    cmd_set_depth_bias_enable: SetValue = c"vkCmdSetDepthBiasEnable" or c"vkCmdSetDepthBiasEnableEXT" => DYNAMIC2,

    cmd_set_polygon_mode: SetValue = c"vkCmdSetPolygonModeEXT" => DYNAMIC3,
    cmd_set_depth_clamp_enable: SetValue = c"vkCmdSetDepthClampEnableEXT" => DYNAMIC3,
    cmd_set_alpha_to_coverage_enable: SetValue = c"vkCmdSetAlphaToCoverageEnableEXT" => DYNAMIC3,
    cmd_set_logic_op_enable: SetValue = c"vkCmdSetLogicOpEnableEXT" => DYNAMIC3,
    cmd_set_sample_mask: unsafe extern "system" fn(VkCommandBuffer, u32, *const u32) = c"vkCmdSetSampleMaskEXT" => DYNAMIC3,
    cmd_draw_mesh_batch: PFN_vkCmdDrawMeshBatchPENGVIN = c"vkCmdDrawMeshBatchPENGVIN",
    cmd_draw_mesh_table: PFN_vkCmdDrawMeshTablePENGVIN = c"vkCmdDrawMeshTablePENGVIN",
    cmd_set_quad_mask: PFN_vkCmdSetQuadMaskPENGVIN = c"vkCmdSetQuadMaskPENGVIN",
    cmd_shaders_wrote_depth: unsafe extern "system" fn(VkCommandBuffer, VkImage) = c"vkCmdShadersWroteDepthPENGVIN",
    cmd_set_color_blend_enable: SetColors = c"vkCmdSetColorBlendEnableEXT" => DYNAMIC3,
    cmd_set_color_blend_equation: SetEquations = c"vkCmdSetColorBlendEquationEXT" => DYNAMIC3,
    cmd_set_color_write_mask: SetColors = c"vkCmdSetColorWriteMaskEXT" => DYNAMIC3,
    cmd_set_line_width: PFN_vkCmdSetLineWidth = c"vkCmdSetLineWidth" => "Vulkan 1.0",
    cmd_set_rasterizer_discard_enable: SetValue = c"vkCmdSetRasterizerDiscardEnable" or c"vkCmdSetRasterizerDiscardEnableEXT" => DYNAMIC2,
    cmd_set_depth_clip_enable: SetValue = c"vkCmdSetDepthClipEnableEXT" => DEPTH_CLIP,
    cmd_set_conservative_rasterization_mode: SetValue = c"vkCmdSetConservativeRasterizationModeEXT" if conservative_rasterization,
    cmd_set_fragment_shading_rate: PFN_vkCmdSetFragmentShadingRateKHR = c"vkCmdSetFragmentShadingRateKHR" if fragment_shading_rate,

    create_shaders: PFN_vkCreateShadersEXT = c"vkCreateShadersEXT" from create_shaders_ext => OBJECT,
    destroy_shader: PFN_vkDestroyShaderEXT = c"vkDestroyShaderEXT" from destroy_shader_ext => OBJECT,
    get_shader_binary_data: PFN_vkGetShaderBinaryDataEXT = c"vkGetShaderBinaryDataEXT" from get_shader_binary_data_ext => OBJECT,
    cmd_bind_shaders: PFN_vkCmdBindShadersEXT = c"vkCmdBindShadersEXT" from cmd_bind_shaders_ext => OBJECT,
    cmd_set_vertex_input: PFN_vkCmdSetVertexInputEXT = c"vkCmdSetVertexInputEXT" => OBJECT,
    cmd_set_rasterization_samples: SetValue = c"vkCmdSetRasterizationSamplesEXT" => OBJECT,
    cmd_set_logic_op: SetValue = c"vkCmdSetLogicOpEXT" => OBJECT,
    cmd_set_alpha_to_one_enable: SetValue = c"vkCmdSetAlphaToOneEnableEXT" => OBJECT,

    cmd_resolve_image: ResolveImage = c"vkCmdResolveImage" => "Vulkan 1.0",
    cmd_bind_index_buffer3: unsafe extern "system" fn(VkCommandBuffer, *const VkBindIndexBuffer3Info) = c"vkCmdBindIndexBuffer3KHR" => ADDRESS,
    cmd_draw_indirect2: DrawIndirect = c"vkCmdDrawIndirect2KHR" => ADDRESS,
    cmd_draw_indexed_indirect2: DrawIndirect = c"vkCmdDrawIndexedIndirect2KHR" => ADDRESS,
    cmd_draw_indirect_count2: DrawCount = c"vkCmdDrawIndirectCount2KHR" => COUNT,
    cmd_draw_indexed_indirect_count2: DrawCount = c"vkCmdDrawIndexedIndirectCount2KHR" => COUNT,
    cmd_dispatch_indirect2: unsafe extern "system" fn(VkCommandBuffer, *const VkDispatchIndirect2Info) = c"vkCmdDispatchIndirect2KHR" => ADDRESS,
    cmd_dispatch_filled: PFN_vkCmdDispatchFilledPENGVIN = c"vkCmdDispatchFilledPENGVIN",
    cmd_send_filled: PFN_vkCmdSendFilledPENGVIN = c"vkCmdSendFilledPENGVIN",
    keep_commands: super::pass::PFN_vkKeepCommandsPENGVIN = c"vkKeepCommandsPENGVIN",
    play_again: super::pass::PFN_vkPlayAgainPENGVIN = c"vkPlayAgainPENGVIN",
    cmd_begin_piece: super::pass::PFN_vkCmdBeginPiecePENGVIN = c"vkCmdBeginPiecePENGVIN",
    cmd_end_piece: super::pass::PFN_vkCmdEndPiecePENGVIN = c"vkCmdEndPiecePENGVIN",
    change_piece: super::pass::PFN_vkChangePiecePENGVIN = c"vkChangePiecePENGVIN",
    await_passes: super::pass::PFN_vkAwaitPassesPENGVIN = c"vkAwaitPassesPENGVIN",
    cmd_begin_pass: super::pass::PFN_vkCmdBeginPassPENGVIN = c"vkCmdBeginPassPENGVIN",
    cmd_end_pass: super::pass::PFN_vkCmdEndPassPENGVIN = c"vkCmdEndPassPENGVIN",
    cmd_draw_mesh_tasks_indirect2: DrawIndirect = c"vkCmdDrawMeshTasksIndirect2EXT",
    cmd_draw_mesh_tasks_indirect_count2: DrawCount = c"vkCmdDrawMeshTasksIndirectCount2EXT",

    cmd_copy_memory: unsafe extern "system" fn(VkCommandBuffer, *const VkCopyDeviceMemoryInfo) = c"vkCmdCopyMemoryKHR" => ADDRESS,
    cmd_copy_memory_to_image: CopyRegion = c"vkCmdCopyMemoryToImageKHR" => ADDRESS,
    cmd_copy_image_to_memory: CopyRegion = c"vkCmdCopyImageToMemoryKHR" => ADDRESS,
    cmd_update_memory: UpdateMemory = c"vkCmdUpdateMemoryKHR" => ADDRESS,
    cmd_fill_memory: unsafe extern "system" fn(VkCommandBuffer, *const VkDeviceAddressRange, u32, u32) = c"vkCmdFillMemoryKHR" => ADDRESS,
    cmd_write_marker: unsafe extern "system" fn(VkCommandBuffer, *const VkMemoryMarkerInfo) = c"vkCmdWriteMarkerToMemoryAMD" => "VK_KHR_device_address_commands with VK_AMD_buffer_marker",

    reset_query_pool: PFN_vkResetQueryPool = c"vkResetQueryPool" from reset_query_pool => "Vulkan 1.2",
    cmd_begin_query: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32) = c"vkCmdBeginQuery" => "Vulkan 1.0",
    cmd_end_query: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32) = c"vkCmdEndQuery" => "Vulkan 1.0",
    cmd_copy_query_results: CopyQueries = c"vkCmdCopyQueryPoolResultsToMemoryKHR" => ADDRESS,
    cmd_begin_conditional_rendering: unsafe extern "system" fn(VkCommandBuffer, *const VkConditionalRenderingBeginInfo2) = c"vkCmdBeginConditionalRendering2EXT",
    cmd_end_conditional_rendering: unsafe extern "system" fn(VkCommandBuffer) = c"vkCmdEndConditionalRenderingEXT",
}

use super::{DriverRules, ShaderRules};
use crate::vk::context::MAX_FAMILY_QUEUES;
use crate::vk::host::{CompilePolicy, HeadroomRule};

pub(super) const RULES: DriverRules = DriverRules {
    lists_swapchain_images_by_use: true,
    headroom: HeadroomRule {
        share: 32,
        clamp: None,
    },
    mesh_batches: crate::vk::host::MeshBatches::Grid,
    spills_to_system_only_memory: false,
    quad_control: crate::vk::host::QuadControlUses { mesh_multi_draw: true, fragment_quad_derivatives: false },
    spills_textures_on_budget: false,
    keeps_written_buffers: false,
    compile: CompilePolicy {
        shared_compile_gate: false,
        play_concurrency: None,
        precompile_buckets: None,
        precompile_rss_limit: None,
        precompile_heavy_build_bytes: 512 << 20,
        // No RSS checkpoint: a fixed count, nothing charged.
        precompile_heavy_bytes_per_word: 0,
        precompile_heavy_min_bytes: 0,
    },
    imports_title_memory: false,
    compute_queues: [MAX_FAMILY_QUEUES; 2],
    probes_f32_flush: false,
    neural_reconstruction: true,
    shader: ShaderRules {
        pack_half_not_rtz: false,
        uniform_mesh_outputs: false,
        guarded_lane_shuffle: false,
        widen_rcp_f16: false,
        nvidia_shapes: false,
        compute_ssa: false,
        // RADV's conversions are the card's own and keep a NaN's sign and payload.
        keeps_nan_payloads: true,
        split_utof: false,
        // RADV's compiler makes GLSL `Log2` the card's own `v_log_f32`.
        log2: true,
        abs_as_select: false,
        constant_phi_as_select: false,
    },
    imports_dma_buf_heap: true,
};

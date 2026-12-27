use super::{DriverRules, ShaderRules};
use crate::vk::host::{
    CompilePolicy, ConcurrencyCap, HeadroomRule, MIB, PrecompileBuckets, RssWatermark,
};

pub(in crate::vk::host) const RULES: DriverRules = DriverRules {
    lists_swapchain_images_by_use: false,
    // Keep 1/16 of VRAM (clamped to 768 MiB–1 GiB, capped at half the heap) free to avoid driver
    // PCIe migrations and `vkQueueSubmit2` stalls (#13, #259).
    headroom: HeadroomRule {
        share: 16,
        clamp: Some((768 * MIB, 1024 * MIB)),
    },
    mesh_batches: crate::vk::host::MeshBatches::Lanes,
    spills_to_system_only_memory: true,
    quad_control: crate::vk::host::QuadControlUses { mesh_multi_draw: false, fragment_quad_derivatives: true },
    spills_textures_on_budget: true,
    keeps_written_buffers: false,
    compile: CompilePolicy {
        shared_compile_gate: true,
        play_concurrency: Some(ConcurrencyCap {
            thread_divisor: 6,
            min: 2,
            max: 4,
        }),
        precompile_buckets: Some(PrecompileBuckets {
            bucket_mb: [0, 1024, 2500],
            budget_pct: 60,
            small_reserve_mb: 256,
            primitive_geom_mult: 5,
            vertex_geom_mult: 2,
            wave64_pixel_mult: 4,
            wave32_pixel_mult: 2,
            wave64_compute_mult: 4,
            origin_graphics_mult: 2,
            graphics_heavy_weight: 150_000,
            compute_heavy_weight: 200_000,
            graphics_medium_weight: 80_000,
            compute_medium_weight: 120_000,
        }),
        precompile_rss_limit: Some(RssWatermark {
            below_64gib_pct: 65,
            at_least_64gib_pct: 80,
        }),
        // Programs built alone on NVIDIA's driver took the whole step, baseline included, to
        // up to 5,618 MiB RSS: compute 2685 on an RTX 4060 Ti (driver 620.85.02); 182 at
        // 4,844-4,849 MiB on two rigs (#1562). Rounded up to 6 GiB.
        precompile_heavy_build_bytes: 6 << 30,
        // Incremental peak RSS per real SPIR-V word measured alone (`pengvin shaders alone`,
        // cold driver cache) on NVIDIA driver 620.85.02 across 389K-2.04M word compute
        // stages (#1548/#1562): 388,999 -> +281 MiB (757 B/word); 776,190 -> +739 MiB (998);
        // 941,195 -> +1,025 MiB (1,142); 993,295 -> +1,129 MiB (1,192); 1,340,273 -> +1,852
        // MiB (1,449); 1,474,756 -> +1,896 MiB (1,348); 1,561,232 -> +2,189 MiB (1,470);
        // 2,036,072 -> +1,838 MiB (947). `heavy_room` already adds process baseline `base`
        // separately, so charging incremental bytes per word at 1,664 B/word (1.625 KiB/word)
        // keeps +13% headroom above the 1,470 B/word worst case while the live RSS read and
        // checkpoint bound any remaining variance.
        precompile_heavy_bytes_per_word: 1664,
        // A stage of 16,384 words, heavy by its size alone, is 26 MiB at that rate. 64 MiB
        // counts the compiler's own working set for the smallest stages of a heavy job and
        // still lets a worker's worth of them run beside the large ones: 32 are 2 GiB.
        precompile_heavy_min_bytes: 64 << 20,
    },
    imports_title_memory: true,
    // Many channel groups were proved costly on NVIDIA's GSP firmware (#755 U70, the plan
    // `kowalski` made); one for compute saves about 2 ms a frame where memory is shared.
    compute_queues: [0, 1],
    probes_f32_flush: true,
    neural_reconstruction: false,
    shader: ShaderRules {
        pack_half_not_rtz: true,
        uniform_mesh_outputs: true,
        guarded_lane_shuffle: true,
        widen_rcp_f16: true,
        nvidia_shapes: true,
        compute_ssa: false,
        // NVIDIA's conversions give a canonical NaN.
        keeps_nan_payloads: false,
        split_utof: true,
        // NVIDIA's `Log2` misses the `v_log_f32` row of pengvin-shader's `harness/instructions.rs` on
        // the card, so the translation works the logarithm out itself.
        log2: false,
        abs_as_select: true,
        constant_phi_as_select: true,
    },
    imports_dma_buf_heap: false,
};

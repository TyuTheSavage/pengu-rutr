#[allow(unused_macros)]
macro_rules! variants {
    (Mesh, $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            ("", [], None, Plain) => [("", Some(true), ".validation")],
        }
    };
    (Pixel, $emit:ident, $($shader:tt)*) => {
        variants!(Mesh, $emit, $($shader)*)
    };
    (Pixel(Quad, F32), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            ("", [], None, Plain) => [("", Some(true), ".validation")],
            (".quad", ["-DPENGVIN_QUAD_MASK"], None, QuadMask) => [("", Some(true), ".validation")],
        }
    };
    (Mesh(Module, Card), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".module", ["-DPENGVIN_NVK"], None, Plain) => [("", None)],
        }
    };
    (Mesh(Grid, F32), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".rows", [], None, MeshRows) => [("", None)],
        }
    };
    (Mesh(Stream, Card), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".stream", ["-DPENGVIN_NVK"], None, Plain) => [("", None)],
        }
    };
    (Pixel(Module, Card), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".module", ["-DPENGVIN_NVK"], None, Plain) => [("", None)],
        }
    };
    (Compute(Raw, Integer), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".identity.native", ["-DPENGVIN_GFX12"], Some(Wave64::Native), Plain) => [("", None, ".validation")],
        }
    };
    (Compute(Native, Integer), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".identity.native", [], Some(Wave64::Native), Plain) => [("", None, ".validation")],
        }
    };
    (Compute(Module, Card), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".module", ["-DPENGVIN_NVK"], None, Plain) => [("", None)],
        }
    };
    (Compute(Module, Rows), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".module", ["-DPENGVIN_NVK"], None, Plain) => [("", None)],
            (".rows", ["-DPENGVIN_NVK", "-DPENGVIN_ROWS"], None, DispatchRows) => [("", None)],
        }
    };
    (Compute(Raw, F32), $emit:ident, $($shader:tt)*) => {
        $emit! {
            $($shader)*;
            (".identity", [], None, Plain) => [
                ("", Some(false), ".validation"),
                (".ftz", Some(true), ".validation")
            ],
        }
    };
}

shaders! {
    cascade("cascade.mesh", ["-g0"]) {
        stage: Mesh(Grid, F32),
        matches: cascade::matches,
        architectures: &[Architecture::Rdna2, Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: false,
    }
    vehicle("vehicle.mesh", []) {
        stage: Mesh,
        matches: vehicle::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }
    vehicle_skin4("vehicle.mesh", ["-DPENGVIN_SKIN4"]) {
        stage: Mesh,
        matches: vehicle_skin4_gfx103::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }
    vehicle_nodeform("vehicle.mesh", ["-DPENGVIN_NO_DEFORM"]) {
        stage: Mesh,
        matches: vehicle_nodeform_gfx103::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }
    vehicle_gfx103("vehicle.mesh", ["-DPENGVIN_GFX103"]) {
        stage: Mesh,
        matches: vehicle::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    vehicle_skin4_gfx103("vehicle.mesh", ["-DPENGVIN_GFX103", "-DPENGVIN_SKIN4"]) {
        stage: Mesh,
        matches: vehicle_skin4_gfx103::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    vehicle_nodeform_gfx103("vehicle.mesh", ["-DPENGVIN_GFX103", "-DPENGVIN_NO_DEFORM"]) {
        stage: Mesh,
        matches: vehicle_nodeform_gfx103::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    vehicle_pixel("vehicle.frag", []) {
        stage: Pixel,
        matches: vehicle_pixel::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    vehicle_nodeform_pixel("vehicle.frag", ["-DPENGVIN_NO_DEFORM"]) {
        stage: Pixel,
        matches: vehicle_nodeform_pixel::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    vehicle_pixel_gfx12("vehicle.frag", ["-DPENGVIN_GFX12"]) {
        stage: Pixel(Quad, F32),
        matches: vehicle_pixel::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }
    vehicle_nodeform_pixel_gfx12("vehicle.frag", ["-DPENGVIN_GFX12", "-DPENGVIN_NO_DEFORM"]) {
        stage: Pixel(Quad, F32),
        matches: vehicle_nodeform_pixel::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    cloud_density_gfx103("cloud_density.comp", ["-DPENGVIN_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: compute::CLOUDS,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    cloud_density("cloud_density.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::CLOUDS,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    cloud_density_gfx11("cloud_density.comp", ["-DPENGVIN_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::CLOUDS,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    // Selected on no card: the ray_bin_offsets replay times the parallel kernel against it.
    ray_bin_offsets("ray_bin_offsets.comp", []) {
        stage: Compute(Raw, Integer),
        matches: ray_bin_offsets::matches,
        architectures: &[],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }
    ray_bin_offsets_gfx12("ray_bin_offsets.comp", ["-DPARALLEL_TILES"]) {
        stage: Compute(Raw, Integer),
        matches: ray_bin_offsets::matches,
        architectures: &[Architecture::Rdna3, Architecture::Rdna4],
        workgroup_size: [512, 1, 1],
        lds_dwords: 2 * 8 * 64 + 2 * 8,
        uses_raw_desc: true,
        automatic: true,
    }
    ray_bin_offsets_gfx103("ray_bin_offsets.comp", ["-DPENGVIN_GFX103", "-DPARALLEL_TILES"]) {
        stage: Compute(Native, Integer),
        matches: ray_bin_offsets::matches,
        architectures: &[Architecture::Rdna2],
        workgroup_size: [512, 1, 1],
        lds_dwords: 2 * 8 * 64 + 2 * 8,
        uses_raw_desc: true,
        automatic: true,
    }

    radix_scatter("radix_scatter.comp", ["-DAHEAD=16"]) {
        stage: Compute(Raw, F32),
        matches: radix_scatter::matches,
        architectures: &[Architecture::Rdna3, Architecture::Rdna4],
        lds_dwords: 264,
        uses_raw_desc: true,
        automatic: true,
    }

    radix_scatter_gfx103("radix_scatter.comp", ["-DTYPED_BUFFER_GFX103", "-DAHEAD=16"]) {
        stage: Compute(Raw, F32),
        matches: radix_scatter::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 264,
        uses_raw_desc: true,
        automatic: true,
    }

    s13("s13.comp", []) {
        stage: Compute(Raw, F32),
        matches: s13::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    s13_gfx103("s13.comp", ["-DPENGVIN_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: s13::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    fluid_projection("fluid_projection.comp", []) {
        stage: Compute(Raw, F32),
        matches: fluid_projection::matches,
        architectures: &[Architecture::Rdna2, Architecture::Rdna3, Architecture::Rdna4],
        lds_dwords: 216,
        uses_raw_desc: true,
    }

    temporal_resolve_fast("temporal_resolve.comp", ["-DTEMPORAL_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL_FAST,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    temporal_resolve_fast_gfx103("temporal_resolve.comp", ["-DPENGVIN_GFX103", "-DTEMPORAL_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    temporal_resolve_fast_gfx11("temporal_resolve.comp", ["-DPENGVIN_GFX11", "-DTEMPORAL_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL_FAST,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    temporal_resolve("temporal_resolve.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    temporal_resolve_gfx103("temporal_resolve.comp", ["-DPENGVIN_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    temporal_resolve_gfx11("temporal_resolve.comp", ["-DPENGVIN_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::TEMPORAL,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    ped_skinning_gfx103("ped_skinning.comp", ["-DPED_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: compute::SKINNING,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    ped_skinning_gfx11("ped_skinning.comp", ["-DPED_NATIVE_RAW"]) {
        stage: Compute(Raw, F32),
        matches: compute::SKINNING,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    ped_skinning_gfx12("ped_skinning.comp", ["-DPED_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::SKINNING,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    probe_shadow_gfx103("probe_shadow.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::PROBE_SHADOW,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    screen_probes_fast_gfx103("screen_probes.comp", ["-DSCREEN_PROBES_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::SCREEN_PROBES_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    screen_probes_gfx103("screen_probes.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::SCREEN_PROBES,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    probe_gather_primary_fast_gfx103("probe_gather.comp", ["-DPRIMARY", "-DPROBE_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::PROBE_GATHER_PRIMARY_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    probe_gather_cache_fast_gfx103("probe_gather.comp", ["-DPROBE_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::PROBE_GATHER_CACHE_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    ray_binning_fast_gfx103("ray_binning.comp", ["-DRAY_BINNING_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    ray_binning_fast_gfx11("ray_binning.comp", ["-DRAY_BINNING_GFX11", "-DRAY_BINNING_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING_FAST,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    ray_binning_fast_gfx12("ray_binning.comp", ["-DRAY_BINNING_GFX12", "-DRAY_BINNING_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING_FAST,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    ray_binning_gfx103("ray_binning.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    ray_binning_gfx11("ray_binning.comp", ["-DRAY_BINNING_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    ray_binning_gfx12("ray_binning.comp", ["-DRAY_BINNING_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::RAY_BINNING,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    rigid_skinning_velocity_gfx103("rigid_skinning_velocity.comp", ["-DPENGVIN_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: compute::RIGID,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    rigid_skinning_velocity_gfx11("rigid_skinning_velocity.comp", ["-DPENGVIN_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::RIGID,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    rigid_skinning_velocity_gfx12("rigid_skinning_velocity.comp", ["-DPENGVIN_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::RIGID,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    terrain_material("terrain_material.frag", []) {
        stage: Pixel(Quad, F32),
        matches: terrain_material::matches,
        architectures: &[Architecture::Rdna3, Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    terrain_material_gfx103("terrain_material.frag", ["-DPENGVIN_GFX103"]) {
        stage: Pixel(Quad, F32),
        matches: terrain_material::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    deferred_textured_alpha_clip_mesh("deferred_textured_alpha_clip.mesh", []) {
        stage: Mesh,
        matches: deferred_textured_alpha_clip_mesh::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        explicit: true,
    }

    deferred_textured_alpha_clip_pixel("deferred_textured_alpha_clip.frag", []) {
        stage: Pixel,
        matches: deferred_textured_alpha_clip_pixel::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
        explicit: true,
    }

    deferred_textured_alpha_clip_mesh_gfx12("deferred_textured_alpha_clip.mesh", ["-DPENGVIN_GFX12"]) {
        stage: Mesh,
        matches: deferred_textured_alpha_clip_mesh::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        explicit: true,
    }

    deferred_textured_alpha_clip_pixel_gfx12("deferred_textured_alpha_clip.frag", ["-DPENGVIN_GFX12"]) {
        stage: Pixel,
        matches: deferred_textured_alpha_clip_pixel::matches,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
        explicit: true,
    }

    deferred_textured_terrain_normal_tint_mesh("deferred_textured_terrain_normal_tint.mesh", []) {
        stage: Mesh,
        matches: deferred_textured_terrain_normal_tint_mesh::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    final_gather_fast_gfx103("final_gather.comp", ["-DPENGVIN_GFX103", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_transmission_fast_gfx103("final_gather.comp", ["-DPENGVIN_GFX103", "-DFINAL_GATHER_TRANSMISSION", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION_FAST,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_fast_gfx11("final_gather.comp", ["-DPENGVIN_GFX11", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER_FAST,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_transmission_fast_gfx11("final_gather.comp", ["-DPENGVIN_GFX11", "-DFINAL_GATHER_TRANSMISSION", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION_FAST,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_fast_gfx12("final_gather.comp", ["-DPENGVIN_GFX12", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER_FAST,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_transmission_fast_gfx12("final_gather.comp", ["-DPENGVIN_GFX12", "-DFINAL_GATHER_TRANSMISSION", "-DFINAL_GATHER_FAST"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION_FAST,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_gfx103("final_gather.comp", ["-DPENGVIN_GFX103"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_transmission_gfx103("final_gather.comp", ["-DPENGVIN_GFX103", "-DFINAL_GATHER_TRANSMISSION"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_gfx11("final_gather.comp", ["-DPENGVIN_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    final_gather_transmission_gfx11("final_gather.comp", ["-DPENGVIN_GFX11", "-DFINAL_GATHER_TRANSMISSION"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    final_gather_regular_gfx12("final_gather.comp", ["-DPENGVIN_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::GATHER,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_gfx12("final_gather.comp", ["-DPENGVIN_GFX12", "-DFINAL_GATHER_TRANSMISSION"]) {
        stage: Compute(Raw, F32),
        matches: compute::TRANSMISSION,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    irradiance_cache_shade_verify_gfx103("irradiance_cache_shade_verify.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::SHADE_VERIFY,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    irradiance_cache_shade_verify_gfx11("irradiance_cache_shade_verify.comp", ["-DPENGVIN_GFX11"]) {
        stage: Compute(Raw, F32),
        matches: compute::SHADE_VERIFY,
        architectures: &[Architecture::Rdna3],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    irradiance_cache_shade_verify_gfx12("irradiance_cache_shade_verify.comp", ["-DPENGVIN_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::SHADE_VERIFY,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    foliage("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u"]) {
        stage: Pixel(Quad, F32),
        matches: foliage::matches,
        architectures: &[Architecture::Rdna3, Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    foliage_gfx103("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DPENGVIN_GFX103"]) {
        stage: Pixel(Quad, F32),
        matches: foliage::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    animated_foliage("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u"]) {
        stage: Pixel(Quad, F32),
        matches: animated_foliage::matches,
        architectures: &[Architecture::Rdna3, Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    animated_foliage_gfx103("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DPENGVIN_GFX103"]) {
        stage: Pixel(Quad, F32),
        matches: animated_foliage::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        uses_demote: true,
    }

    prop_foliage_deferred_mesh_gfx103("prop_foliage_deferred.mesh", []) {
        stage: Mesh,
        matches: prop_foliage_deferred_mesh_gfx103::matches,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
    }

    prop_foliage_nvk("foliage_meshlets.comp", []) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    prop_foliage_nvk_branches("foliage_meshlets.comp", ["-DBRANCHES"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    prop_foliage_nvk_wind("foliage_meshlets.comp", ["-DWIND"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    prop_foliage_nvk_heap("foliage_meshlets.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    prop_foliage_nvk_heap_branches("foliage_meshlets.comp", ["-DBRANCHES", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    prop_foliage_nvk_heap_wind("foliage_meshlets.comp", ["-DWIND", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::props,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk("foliage_meshlets.comp", ["-DSKINNED"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk_branches("foliage_meshlets.comp", ["-DSKINNED", "-DBRANCHES"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk_wind("foliage_meshlets.comp", ["-DSKINNED", "-DWIND"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk_heap("foliage_meshlets.comp", ["-DSKINNED", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk_heap_branches("foliage_meshlets.comp", ["-DSKINNED", "-DBRANCHES", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    skinned_foliage_nvk_heap_wind("foliage_meshlets.comp", ["-DSKINNED", "-DWIND", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::skinned,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk("foliage_meshlets.comp", ["-DSHADOW"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk_branches("foliage_meshlets.comp", ["-DSHADOW", "-DBRANCHES"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk_wind("foliage_meshlets.comp", ["-DSHADOW", "-DWIND"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk_heap("foliage_meshlets.comp", ["-DSHADOW", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk_heap_branches("foliage_meshlets.comp", ["-DSHADOW", "-DBRANCHES", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shadow_nvk_heap_wind("foliage_meshlets.comp", ["-DSHADOW", "-DWIND", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Stream, Card),
        matches: foliage_meshlets::shadows,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 0,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shade_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DSHADE"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage_shade,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_shade_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DSHADE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage_shade,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_lay_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DLAY"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage_lay,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    foliage_lay_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DLAY", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::foliage_lay,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_shade_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DSHADE"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage_shade,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_shade_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DSHADE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage_shade,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_lay_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DLAY"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage_lay,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    animated_foliage_lay_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DLAY", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::animated_foliage_lay,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_shade_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED", "-DSHADE"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage_shade,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_shade_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED", "-DSHADE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage_shade,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_lay_nvk("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED", "-DLAY"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage_lay,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_foliage_lay_nvk_heap("foliage.frag", ["-DCAMERA=320u", "-DJITTER=192u", "-DMARCHED", "-DLAY", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_foliage_lay,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_shade_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED", "-DSHADE"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage_shade,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_shade_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED", "-DSHADE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage_shade,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_lay_nvk("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED", "-DLAY"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage_lay,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    marched_animated_foliage_lay_nvk_heap("foliage.frag", ["-DCAMERA=384u", "-DJITTER=224u", "-DMARCHED", "-DLAY", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: foliage_pixels::marched_animated_foliage_lay,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        uses_demote: true,
        lays: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    tiled_plain_nvk("tiled_lighting.frag", []) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::PLAIN,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_plain_nvk_heap("tiled_lighting.frag", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::PLAIN,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_plain_nvk("tiled_lighting.frag", ["-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_PLAIN,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_plain_nvk_heap("tiled_lighting.frag", ["-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_PLAIN,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_leaf_nvk("tiled_lighting.frag", ["-DTRANSLUCENT"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::LEAF,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_leaf_nvk_heap("tiled_lighting.frag", ["-DTRANSLUCENT", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::LEAF,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_leaf_nvk("tiled_lighting.frag", ["-DTRANSLUCENT", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_LEAF,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_leaf_nvk_heap("tiled_lighting.frag", ["-DTRANSLUCENT", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_LEAF,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_cloth_nvk("tiled_lighting.frag", ["-DSHEEN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::CLOTH,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_cloth_nvk_heap("tiled_lighting.frag", ["-DSHEEN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::CLOTH,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_cloth_nvk("tiled_lighting.frag", ["-DSHEEN", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_CLOTH,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_cloth_nvk_heap("tiled_lighting.frag", ["-DSHEEN", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_CLOTH,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_lacquer_nvk("tiled_lighting.frag", ["-DLACQUER"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::LACQUER,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_lacquer_nvk_heap("tiled_lighting.frag", ["-DLACQUER", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::LACQUER,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_lacquer_nvk("tiled_lighting.frag", ["-DLACQUER", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_LACQUER,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_lacquer_nvk_heap("tiled_lighting.frag", ["-DLACQUER", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_LACQUER,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_hair_nvk("tiled_lighting.frag", ["-DHAIR", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_HAIR,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_hair_nvk_heap("tiled_lighting.frag", ["-DHAIR", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_HAIR,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_ground_nvk("tiled_lighting.frag", ["-DGLINTS", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GROUND,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_ground_nvk_heap("tiled_lighting.frag", ["-DGLINTS", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GROUND,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_grass_nvk("tiled_lighting.frag", ["-DGLINTS", "-DTRANSLUCENT", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GRASS,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_grass_nvk_heap("tiled_lighting.frag", ["-DGLINTS", "-DTRANSLUCENT", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GRASS,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_plain_nvk("tiled_lighting.frag", ["-DWET"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_PLAIN,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_plain_nvk_heap("tiled_lighting.frag", ["-DWET", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_PLAIN,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_plain_nvk("tiled_lighting.frag", ["-DWET", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_PLAIN,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_plain_nvk_heap("tiled_lighting.frag", ["-DWET", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_PLAIN,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_leaf_nvk("tiled_lighting.frag", ["-DWET", "-DTRANSLUCENT", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_LEAF,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_leaf_nvk_heap("tiled_lighting.frag", ["-DWET", "-DTRANSLUCENT", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_LEAF,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_leaf_nvk("tiled_lighting.frag", ["-DWET", "-DTRANSLUCENT"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_LEAF,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_leaf_nvk_heap("tiled_lighting.frag", ["-DWET", "-DTRANSLUCENT", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_LEAF,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_ground_nvk("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GROUND,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_ground_nvk_heap("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GROUND,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_ground_nvk("tiled_lighting.frag", ["-DWET", "-DGLINTS"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GROUND,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_ground_nvk_heap("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GROUND,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_grass_nvk("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DTRANSLUCENT", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GRASS,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_grass_nvk_heap("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DTRANSLUCENT", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GRASS,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_grass_nvk("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DTRANSLUCENT"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GRASS,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_grass_nvk_heap("tiled_lighting.frag", ["-DWET", "-DGLINTS", "-DTRANSLUCENT", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GRASS,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_grass_nvk("tiled_lighting.frag", ["-DGLINTS", "-DTRANSLUCENT"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::GRASS,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_grass_nvk_heap("tiled_lighting.frag", ["-DGLINTS", "-DTRANSLUCENT", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::GRASS,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_glowing_nvk("tiled_lighting.frag", ["-DEMISSIVE"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::GLOWING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_glowing_nvk_heap("tiled_lighting.frag", ["-DEMISSIVE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::GLOWING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_glowing_nvk("tiled_lighting.frag", ["-DEMISSIVE", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GLOWING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_glowing_nvk_heap("tiled_lighting.frag", ["-DEMISSIVE", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_GLOWING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_glowing_nvk("tiled_lighting.frag", ["-DWET", "-DEMISSIVE", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GLOWING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_glowing_nvk_heap("tiled_lighting.frag", ["-DWET", "-DEMISSIVE", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_GLOWING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_glowing_nvk("tiled_lighting.frag", ["-DWET", "-DEMISSIVE"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GLOWING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_glowing_nvk_heap("tiled_lighting.frag", ["-DWET", "-DEMISSIVE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_GLOWING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_cloth_nvk("tiled_lighting.frag", ["-DWET", "-DSHEEN", "-DSUN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_CLOTH,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_sunlit_wet_cloth_nvk_heap("tiled_lighting.frag", ["-DWET", "-DSHEEN", "-DSUN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::SUNLIT_WET_CLOTH,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_cloth_nvk("tiled_lighting.frag", ["-DWET", "-DSHEEN"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_CLOTH,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    tiled_wet_cloth_nvk_heap("tiled_lighting.frag", ["-DWET", "-DSHEEN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Pixel(Module, Card),
        matches: tiled_lighting::WET_CLOTH,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    irradiance_cache_shade_gfx103("irradiance_cache_shade_verify.comp", ["-DIRRADIANCE_CACHE_SHADE"]) {
        stage: Compute(Raw, F32),
        matches: compute::SHADE,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    irradiance_cache_shade_gfx12("irradiance_cache_shade_verify.comp", ["-DPENGVIN_GFX12", "-DIRRADIANCE_CACHE_SHADE"]) {
        stage: Compute(Raw, F32),
        matches: compute::SHADE,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    primary_shade_gfx103("primary_shade.comp", []) {
        stage: Compute(Raw, F32),
        matches: compute::PRIMARY_SHADE,
        architectures: &[Architecture::Rdna2],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    primary_shade_gfx12("primary_shade.comp", ["-DPENGVIN_GFX12"]) {
        stage: Compute(Raw, F32),
        matches: compute::PRIMARY_SHADE,
        architectures: &[Architecture::Rdna4],
        lds_dwords: 0,
        uses_raw_desc: true,
        automatic: true,
    }

    final_gather_nvk("light_gather.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::GATHER,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x1b6, 0x00c0_0000, 0x1850_0000, 0]],
    }

    final_gather_nvk_heap("light_gather.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::GATHER,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x1b6, 0x00c0_0000, 0x1850_0000, 0]],
    }

    final_gather_transmission_nvk("light_gather.comp", ["-DFINAL_GATHER_TRANSMISSION"]) {
        stage: Compute(Module, Card),
        matches: compute::TRANSMISSION,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x1b6, 0x00c0_0000, 0x1850_0000, 0]],
    }

    final_gather_transmission_nvk_heap("light_gather.comp", ["-DFINAL_GATHER_TRANSMISSION", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::TRANSMISSION,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x1b6, 0x00c0_0000, 0x1850_0000, 0]],
    }

    temporal_resolve_nvk("light_history.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::TEMPORAL,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0]],
    }

    temporal_resolve_nvk_heap("light_history.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::TEMPORAL,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1400_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0]],
    }

    antialias_nvk("antialias.comp", []) {
        stage: Compute(Module, Card),
        matches: antialias::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 600,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    antialias_nvk_heap("antialias.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: antialias::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 600,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    antialias_measuring_nvk("antialias.comp", ["-DSTATS"]) {
        stage: Compute(Module, Card),
        matches: antialias::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 890,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    antialias_measuring_nvk_heap("antialias.comp", ["-DPENGVIN_NVK_HEAP", "-DSTATS"]) {
        stage: Compute(Module, Card),
        matches: antialias::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 890,
        uses_raw_desc: false,
        explicit: true,
        samplers: &[[0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    tiled_sun_shadow_nvk("tiled_sun_shadow.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::TILED_SUN_SHADOW,
        architectures: &[Architecture::Nvk],
        lds_dwords: 4,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0], [0x3092, 0x00c0_0000, 0x1850_0000, 0], [0x1b6, 0x00c0_0000, 0x1400_0000, 0]],
    }

    tiled_sun_shadow_nvk_heap("tiled_sun_shadow.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::TILED_SUN_SHADOW,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 4,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0], [0x3092, 0x00c0_0000, 0x1850_0000, 0], [0x1b6, 0x00c0_0000, 0x1400_0000, 0]],
    }

    tiled_sun_shadow_checkered_nvk("tiled_sun_shadow.comp", ["-DCHECKERED"]) {
        stage: Compute(Module, Card),
        matches: compute::TILED_SUN_SHADOW_CHECKERED,
        architectures: &[Architecture::Nvk],
        lds_dwords: 4,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0], [0x3092, 0x00c0_0000, 0x1850_0000, 0], [0x1b6, 0x00c0_0000, 0x1400_0000, 0]],
    }

    tiled_sun_shadow_checkered_nvk_heap("tiled_sun_shadow.comp", ["-DPENGVIN_NVK_HEAP", "-DCHECKERED"]) {
        stage: Compute(Module, Card),
        matches: compute::TILED_SUN_SHADOW_CHECKERED,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 4,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0], [0x3092, 0x00c0_0000, 0x1850_0000, 0], [0x1b6, 0x00c0_0000, 0x1400_0000, 0]],
    }

    ped_skinning_nvk("ped_skinning.comp", []) {
        stage: Compute(Module, Rows),
        matches: compute::SKINNING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    ped_skinning_nvk_heap("ped_skinning.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Rows),
        matches: compute::SKINNING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    rigid_skinning_velocity_nvk("rigid_skinning_velocity.comp", []) {
        stage: Compute(Module, Rows),
        matches: compute::RIGID,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    rigid_skinning_velocity_nvk_heap("rigid_skinning_velocity.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Rows),
        matches: compute::RIGID,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    s13_nvk("s13.comp", []) {
        stage: Compute(Module, Card),
        matches: s13::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    s13_nvk_heap("s13.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: s13::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    probe_shadow_nvk("probe_shadow.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_SHADOW,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    probe_shadow_nvk_heap("probe_shadow.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_SHADOW,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    screen_probes_fast_nvk("screen_probes.comp", ["-DSCREEN_PROBES_FAST"]) {
        stage: Compute(Module, Card),
        matches: compute::SCREEN_PROBES_FAST,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    screen_probes_fast_nvk_heap("screen_probes.comp", ["-DSCREEN_PROBES_FAST", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::SCREEN_PROBES_FAST,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    screen_probes_nvk("screen_probes.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::SCREEN_PROBES,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    screen_probes_nvk_heap("screen_probes.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::SCREEN_PROBES,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
    }

    probe_gather_primary_fast_nvk("probe_gather.comp", ["-DPRIMARY", "-DPROBE_GATHER_FAST"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_PRIMARY_FAST,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_primary_fast_nvk_heap("probe_gather.comp", ["-DPRIMARY", "-DPROBE_GATHER_FAST", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_PRIMARY_FAST,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_primary_nvk("probe_gather.comp", ["-DPRIMARY"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_PRIMARY,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_primary_nvk_heap("probe_gather.comp", ["-DPRIMARY", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_PRIMARY,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_cache_fast_nvk("probe_gather.comp", ["-DPROBE_GATHER_FAST"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_CACHE_FAST,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_cache_fast_nvk_heap("probe_gather.comp", ["-DPROBE_GATHER_FAST", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_CACHE_FAST,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_cache_nvk("probe_gather.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_CACHE,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    probe_gather_cache_nvk_heap("probe_gather.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PROBE_GATHER_CACHE,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0x92, 0x00c0_0000, 0x1850_0000, 0]],
    }

    ray_binning_fast_nvk("ray_binning.comp", ["-DRAY_BINNING_FAST"]) {
        stage: Compute(Module, Card),
        matches: compute::RAY_BINNING_FAST,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    ray_binning_fast_nvk_heap("ray_binning.comp", ["-DRAY_BINNING_FAST", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::RAY_BINNING_FAST,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    ray_binning_nvk("ray_binning.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::RAY_BINNING,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    ray_binning_nvk_heap("ray_binning.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::RAY_BINNING,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1850_0000, 0], [0x92, 0x00c0_0000, 0x1400_0000, 0]],
    }

    irradiance_cache_shade_nvk("irradiance_cache_shade_verify.comp", ["-DIRRADIANCE_CACHE_SHADE"]) {
        stage: Compute(Module, Card),
        matches: compute::SHADE,
        architectures: &[Architecture::Nvk],
        lds_dwords: 2,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    irradiance_cache_shade_nvk_heap("irradiance_cache_shade_verify.comp", ["-DIRRADIANCE_CACHE_SHADE", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::SHADE,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 2,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    irradiance_cache_shade_verify_nvk("irradiance_cache_shade_verify.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::SHADE_VERIFY,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    irradiance_cache_shade_verify_nvk_heap("irradiance_cache_shade_verify.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::SHADE_VERIFY,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    primary_shade_nvk("primary_shade.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::PRIMARY_SHADE,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    primary_shade_nvk_heap("primary_shade.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::PRIMARY_SHADE,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[
            [0x92, 0x00c0_0000, 0x1450_0000, 0],
            [0x92, 0x00c0_0000, 0x1850_0000, 0],
            [0x1b6, 0x00c0_0000, 0x1850_0000, 0],
            [0, 0x00c0_0000, 0x1450_0000, 0],
            [0, 0x00c0_0000, 0x1850_0000, 0],
            [0x3092, 0x00c0_0000, 0x1850_0000, 0],
            [0x92, 0x00c0_0000, 0x1400_0000, 0],
        ],
    }

    cloud_density_nvk("cloud_density.comp", []) {
        stage: Compute(Module, Card),
        matches: compute::CLOUDS,
        architectures: &[Architecture::Nvk],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0]],
    }

    cloud_density_nvk_heap("cloud_density.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: compute::CLOUDS,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 0,
        uses_raw_desc: false,
        samplers: &[[0, 0x00c0_0000, 0x1450_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0]],
    }

    radix_scatter_nvk("radix_scatter.comp", ["-DAHEAD=16"]) {
        stage: Compute(Module, Card),
        matches: radix_scatter::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 264,
        uses_raw_desc: false,
    }

    radix_scatter_nvk_heap("radix_scatter.comp", ["-DAHEAD=16", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: radix_scatter::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 264,
        uses_raw_desc: false,
    }

    shadow_dilate_nvk("shadow_dilate.comp", []) {
        stage: Compute(Module, Card),
        matches: shadow_dilate::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 2304,
        uses_raw_desc: false,
    }

    shadow_dilate_nvk_heap("shadow_dilate.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: shadow_dilate::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 2304,
        uses_raw_desc: false,
    }

    fluid_projection_nvk("fluid_projection.comp", []) {
        stage: Compute(Module, Card),
        matches: fluid_projection::matches,
        architectures: &[Architecture::Nvk],
        lds_dwords: 216,
        uses_raw_desc: false,
    }

    fluid_projection_nvk_heap("fluid_projection.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: fluid_projection::matches,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 216,
        uses_raw_desc: false,
    }

    transmission_blur_across_nvk("transmission_blur.comp", []) {
        stage: Compute(Module, Card),
        matches: transmission_blur::across,
        architectures: &[Architecture::Nvk],
        lds_dwords: 514,
        uses_raw_desc: false,
    }

    transmission_blur_across_nvk_heap("transmission_blur.comp", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: transmission_blur::across,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 514,
        uses_raw_desc: false,
    }

    transmission_blur_down_nvk("transmission_blur.comp", ["-DDOWN"]) {
        stage: Compute(Module, Card),
        matches: transmission_blur::down,
        architectures: &[Architecture::Nvk],
        lds_dwords: 387,
        uses_raw_desc: false,
    }

    transmission_blur_down_nvk_heap("transmission_blur.comp", ["-DDOWN", "-DPENGVIN_NVK_HEAP"]) {
        stage: Compute(Module, Card),
        matches: transmission_blur::down,
        architectures: &[Architecture::NvkHeap],
        lds_dwords: 387,
        uses_raw_desc: false,
    }

    vehicle_nvk("vehicle.mesh", []) {
        stage: Mesh(Module, Card),
        matches: vehicle::matches,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

    vehicle_nvk_heap("vehicle.mesh", ["-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Module, Card),
        matches: vehicle::matches,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

    vehicle_skin4_nvk("vehicle.mesh", ["-DPENGVIN_SKIN4"]) {
        stage: Mesh(Module, Card),
        matches: vehicle_skin4_gfx103::matches,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

    vehicle_skin4_nvk_heap("vehicle.mesh", ["-DPENGVIN_SKIN4", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Module, Card),
        matches: vehicle_skin4_gfx103::matches,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

    vehicle_nodeform_nvk("vehicle.mesh", ["-DPENGVIN_NO_DEFORM"]) {
        stage: Mesh(Module, Card),
        matches: vehicle_nodeform_gfx103::matches,
        architectures: &[Architecture::Nvk],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

    vehicle_nodeform_nvk_heap("vehicle.mesh", ["-DPENGVIN_NO_DEFORM", "-DPENGVIN_NVK_HEAP"]) {
        stage: Mesh(Module, Card),
        matches: vehicle_nodeform_gfx103::matches,
        architectures: &[Architecture::NvkHeap],
        workgroup_size: [32, 1, 1],
        lds_dwords: 384,
        uses_raw_desc: false,
    }

}

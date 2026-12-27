use pengvin_shader::ShaderOptions;
use pengvin_shader::spirv::MeshTopology;
use sha2::{Digest, Sha256};

const DEFERRED_TEXTURED_TERRAIN_NORMAL_TINT_MS: [u8; 32] = [
    0x68, 0x1f, 0xde, 0xe1, 0x64, 0xae, 0x9a, 0x16, 0x0b, 0x04, 0x6b, 0x5d, 0xed, 0xd5, 0x1b, 0x9b,
    0xd2, 0x10, 0x00, 0xfe, 0xc0, 0x73, 0x17, 0x89, 0xec, 0x99, 0xf7, 0xc5, 0xfd, 0x3c, 0xbc, 0x46,
];

pub(super) fn supported(opts: &ShaderOptions) -> bool {
    let target = &opts.target;
    (target.on_nvk()
        || target.native_lanes()
            && target.declares_f32_flush()
            && target.native_mix_f16
            && target.turns
            && target.f2i_sat)
        && opts.wave64
        && opts.vgprs == 128
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 512
        && opts.workgroup_size == [128, 1, 1]
        && opts.ngg_es_verts == 128
        && opts.mesh_max_vertices == 128
        && opts.mesh_max_primitives == 128
        && opts.mesh_topology == MeshTopology::Triangles
        && !opts.mesh_rows
        && !opts.mesh_statistics
        && opts.payload_bytes == 0
        && opts.vs_pos_format == 0x44
        && opts.vs_clip_cntl == 0x0140_0101
        && opts.vs_out_config == 6
        && opts.ps_in_control == 4
        && opts.ps_input_cntl == [0, 1, 0x402, 0x0308_0003]
        && opts.ps_input_splits.is_empty()
        && opts.pixel_reads.0 == Some([0x37, 0x37, 0x37, 0x37])
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 21_912
        && supported(opts)
        && Sha256::digest(code)[..] == DEFERRED_TEXTURED_TERRAIN_NORMAL_TINT_MS
}

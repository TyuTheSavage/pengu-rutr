use pengvin_shader::ShaderOptions;
use pengvin_shader::spirv::MeshTopology;
use sha2::{Digest, Sha256};

const DEFERRED_TEXTURED_ALPHA_CLIP_MS: [u8; 32] = [
    0x6a, 0x99, 0xa1, 0x15, 0xc9, 0xec, 0xf8, 0xab, 0x05, 0xc9, 0xec, 0xc5, 0x1d, 0xfb, 0xc1, 0xba,
    0xef, 0xdc, 0xfa, 0xbc, 0xd6, 0xbe, 0x37, 0x92, 0x98, 0x2f, 0xaa, 0x81, 0xba, 0xe0, 0x77, 0xfd,
];

pub(super) fn supported(opts: &ShaderOptions) -> bool {
    let target = &opts.target;
    target.native_lanes()
        && target.declares_f32_flush()
        && target.native_mix_f16
        && target.turns
        && target.f2i_sat
        && opts.wave64
        && opts.vgprs == 56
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
        && opts.vs_pos_format == 4
        && opts.vs_clip_cntl == 0
        && opts.vs_out_config == 8
        && opts.ps_in_control == 5
        && opts.ps_input_cntl == [0, 1, 2, 3, 0x0308_0004]
        && opts.ps_input_splits.is_empty()
        && opts.pixel_reads.0 == Some([0x6f, 0x6f, 0x6f, 0x27])
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 4376
        && supported(opts)
        && Sha256::digest(code)[..] == DEFERRED_TEXTURED_ALPHA_CLIP_MS
}

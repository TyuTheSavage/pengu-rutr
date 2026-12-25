use pengvin_shader::ShaderOptions;
use pengvin_shader::spirv::MeshTopology;
use sha2::{Digest, Sha256};

const PROP_FOLIAGE_DEFERRED_MS: [u8; 32] = [
    0x4c, 0x8a, 0x9f, 0xfe, 0xc0, 0xd3, 0xcf, 0x09, 0x7e, 0x32, 0x51, 0xcd, 0xde, 0xb6, 0xc0, 0xd5,
    0x26, 0x4c, 0x81, 0x42, 0x77, 0x9e, 0xdd, 0x13, 0x5e, 0xd4, 0x45, 0x5a, 0x05, 0x51, 0xf3, 0xa9,
];

pub(super) fn supported(opts: &ShaderOptions) -> bool {
    let target = &opts.target;
    target.native_lanes()
        && target.declares_f32_flush()
        && target.native_mix_f16
        && target.turns
        && target.f2i_sat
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
        && opts.vs_pos_format == 4
        && opts.vs_clip_cntl == 0
        && opts.vs_out_config == 0
        && opts.ps_in_control == 0
        && opts.ps_input_cntl.is_empty()
        && opts.ps_input_splits.is_empty()
        && opts.pixel_reads.0 == Some([0x7f, 0x3f, 0x3f, 0x3f])
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 38_616 && supported(opts) && Sha256::digest(code)[..] == PROP_FOLIAGE_DEFERRED_MS
}

use pengvin_shader::ShaderOptions;
use pengvin_shader::spirv::{
    MESH_ROW_COUNT, MESH_ROW_PREFIX, MESH_ROW_WORDS, MeshTopology, mesh_row,
};
use sha2::{Digest, Sha256};

const SKINNED_CASCADE: [u8; 32] = [
    0xb7, 0x39, 0xdc, 0x7b, 0xb7, 0xd1, 0x7d, 0x22, 0xc0, 0xc9, 0x60, 0x47, 0x27, 0x86, 0x4e, 0xdb,
    0x41, 0xe3, 0xd7, 0x47, 0x16, 0xe9, 0x81, 0x86, 0x29, 0x3b, 0x4a, 0x0c, 0xd2, 0x12, 0x99, 0x6e,
];

const _: () = {
    assert!(MESH_ROW_COUNT == 7 && MESH_ROW_WORDS.start == 9 && MESH_ROW_WORDS.end == 15);
    assert!(mesh_row(6).start == 57 && MESH_ROW_PREFIX.start == 23 && MESH_ROW_PREFIX.end == 25);
};

fn matches_abi(code: &[u8], opts: &ShaderOptions) -> bool {
    let target = &opts.target;
    let supported = target.indexed_nvidia()
        || opts.mesh_rows
            && target.native_lanes()
            && !target.uniform_mesh_outputs
            && target.declares_f32_flush();
    code.len() == 3096
        && supported
        && opts.wave64
        && opts.vgprs == 48
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 512
        && opts.workgroup_size == [128, 1, 1]
        && opts.ngg_es_verts == 128
        && opts.mesh_max_vertices == 128
        && opts.mesh_max_primitives == 128
        && opts.mesh_topology == MeshTopology::Triangles
        && !opts.mesh_statistics
        && opts.payload_bytes == 0
        && opts.vs_pos_format == 4
        && opts.vs_clip_cntl == 0
        && opts.vs_out_config == 0
        && opts.ps_in_control == 0
        && opts.ps_input_cntl.is_empty()
        && opts.ps_input_splits.is_empty()
        && opts.pixel_reads.0.unwrap_or_default() == [0; 4]
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    matches_abi(code, opts) && Sha256::digest(code)[..] == SKINNED_CASCADE
}

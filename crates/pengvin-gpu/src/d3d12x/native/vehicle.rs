use pengvin_shader::spirv::MeshTopology;
use pengvin_shader::{ShaderOptions, Wave64};
use sha2::{Digest, Sha256};

const TRANSFORM_SKIN: [u8; 32] = [
    0x62, 0x6e, 0xbf, 0x0a, 0x39, 0xcb, 0xf6, 0xa0, 0x0f, 0x6a, 0x86, 0x61, 0x03, 0x67, 0xc0, 0xaf,
    0xc1, 0xb1, 0x7d, 0x6a, 0xa8, 0x79, 0x0a, 0xcc, 0x95, 0xf1, 0x4b, 0x51, 0xb9, 0x11, 0x1f, 0xe4,
];

pub(super) fn mesh_abi(opts: &ShaderOptions, vgprs: u16) -> bool {
    let target = &opts.target;
    let supported = if opts.target.indexed_nvidia() {
        target.wave64 == Wave64::Paired && !target.mesh_via_compute && !target.storage_input_output16
    } else {
        target.native_lanes() && target.native_mix_f16 && target.turns && target.f2i_sat
    };
    supported
        && opts.wave64
        && opts.vgprs == vgprs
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
        && opts.ps_input_splits.is_empty()
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
}

pub(super) fn matches_abi(opts: &ShaderOptions, vgprs: u16) -> bool {
    mesh_abi(opts, vgprs)
        && opts.vs_out_config == 14
        && opts.ps_in_control == 8
        && opts.ps_input_cntl == [0, 1, 2, 3, 0x404, 0x0308_0005, 0x0308_0006, 0x0308_0007]
        && opts.pixel_reads.0 == Some([0x3f1f, 0x3f0f, 0x1f07, 0x0f07])
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 5656 && matches_abi(opts, 72) && Sha256::digest(code)[..] == TRANSFORM_SKIN
}

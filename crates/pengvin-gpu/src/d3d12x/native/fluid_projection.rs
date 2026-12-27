use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const PROGRAM: [u8; 32] = [
    0x5a, 0x04, 0xec, 0x51, 0x16, 0xf5, 0x7d, 0x82, 0x85, 0x50, 0xb6, 0x41, 0x6f, 0xce, 0xaf, 0xdb,
    0x2c, 0x9f, 0xaa, 0xe1, 0xf8, 0xc4, 0xc3, 0x51, 0xfc, 0x0a, 0x89, 0xa3, 0xa7, 0x4a, 0x71, 0xca,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 768
        && (opts.target.on_nvk()
            || opts.target.native_lanes()
                && opts.target.declares_f32_flush()
                && (opts.target.gfx != pengvin_shader::HostGfx::Gfx11 || opts.target.gfx11_native_buffers))
        && opts.wave64
        && opts.vgprs == 24
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 7
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 1024
        && opts.scratch_bytes == 0
        && opts.workgroup_size == [4, 4, 4]
        && opts.compute_rsrc2 == 0x1138e
        && !opts.vertex_buffer_extents.0
        && opts.table_cbvs.0.is_empty()
        && Sha256::digest(code)[..] == PROGRAM
}

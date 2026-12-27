use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const PROGRAM: [u8; 32] = [
    0x00, 0xc8, 0x7b, 0xa4, 0xa1, 0x27, 0x13, 0x1f, 0x58, 0x88, 0xae, 0xca, 0xc9, 0x22, 0x4d, 0x5c,
    0x58, 0xb0, 0xbf, 0xe0, 0x9a, 0xd3, 0x2f, 0xd7, 0xec, 0x41, 0xd7, 0x00, 0x94, 0x21, 0xe0, 0x8c,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 896
        && (opts.target.on_nvk()
            || opts.target.native_lanes()
                && opts.target.declares_f32_flush()
                && (opts.target.gfx != pengvin_shader::HostGfx::Gfx11 || opts.target.gfx11_native_buffers))
        && !opts.wave64
        && opts.vgprs == 48
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 10
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 2560
        && opts.scratch_bytes == 0
        && opts.workgroup_size == [256, 1, 1]
        && opts.compute_rsrc2 == 0x28094
        && !opts.vertex_buffer_extents.0
        && opts.table_cbvs.0.is_empty()
        && Sha256::digest(code)[..] == PROGRAM
}

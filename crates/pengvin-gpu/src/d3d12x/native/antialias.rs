use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

// SHA-256 of the title's temporal antialiasing (7b1e86f0).
const ANTIALIAS: [u8; 32] = [
    0x76, 0xbb, 0xe6, 0x42, 0x3d, 0xb8, 0xc3, 0xd6, 0x55, 0xae, 0xd3, 0x21, 0xe7, 0x02, 0xa3, 0x68,
    0x46, 0x12, 0x46, 0xde, 0xaf, 0x2a, 0xab, 0x51, 0xf3, 0x9d, 0x35, 0x86, 0xbb, 0xe7, 0xd2, 0xb0,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 7_232
        && opts.target.on_nvk()
        && !opts.wave64
        && opts.vgprs == 96
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 6
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 2560
        && opts.scratch_bytes == 0
        && opts.workgroup_size == [8, 8, 1]
        && opts.compute_rsrc2 == 0x28d8c
        && !opts.vertex_buffer_extents.0
        && Sha256::digest(code)[..] == ANTIALIAS
}

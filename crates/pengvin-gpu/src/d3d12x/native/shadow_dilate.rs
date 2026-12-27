use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const FIVE_BY_FIVE: [u8; 32] = [
    0x42, 0xda, 0x6f, 0x0b, 0xca, 0x70, 0x05, 0x1d, 0x9c, 0xe3, 0xdf, 0x8e, 0xa8, 0x4f, 0x1a, 0x39,
    0xba, 0x29, 0x9c, 0x8f, 0xee, 0x4d, 0xa7, 0x20, 0xe9, 0x1c, 0x51, 0xc8, 0xf2, 0xc6, 0x9b, 0xfd,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 11_968
        && opts.target.on_nvk()
        && opts.wave64
        && opts.vgprs == 40
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 6
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && opts.workgroup_size == [8, 8, 1]
        && opts.compute_rsrc2 == 0xd8c
        && !opts.vertex_buffer_extents.0
        && Sha256::digest(code)[..] == FIVE_BY_FIVE
}

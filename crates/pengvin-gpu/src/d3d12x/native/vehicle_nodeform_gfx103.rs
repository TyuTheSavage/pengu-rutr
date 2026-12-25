use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const TRANSFORM_SKIN_NO_DEFORM: [u8; 32] = [
    0xf1, 0x0a, 0xb3, 0x07, 0x12, 0x0d, 0xde, 0x8a, 0x9d, 0xf5, 0x4c, 0xa6, 0xf2, 0x29, 0xec, 0x6f,
    0xc5, 0x93, 0x27, 0xed, 0x32, 0x0f, 0x5c, 0x7b, 0xae, 0x6c, 0xf2, 0x48, 0x42, 0x05, 0x0e, 0xa9,
];

pub(super) fn matches_abi(opts: &ShaderOptions) -> bool {
    super::vehicle::mesh_abi(opts, 72)
        && (opts.target.indexed_nvidia() || opts.target.declares_f32_flush())
        && opts.vs_out_config == 16
        && opts.ps_in_control == 9
        && opts.ps_input_cntl
            == [
                0,
                1,
                2,
                3,
                0x404,
                0x0308_0005,
                0x0308_0006,
                0x0308_0007,
                0x0308_0008,
            ]
        && opts.pixel_reads.0 == Some([0x1fe1f, 0x1fe0f, 0x1fe07, 0x7e07])
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 5912 && matches_abi(opts) && Sha256::digest(code)[..] == TRANSFORM_SKIN_NO_DEFORM
}

use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const VEHICLE_LIVERY_OFF_NO_DEFORM_PS: [u8; 32] = [
    0x78, 0x18, 0x0a, 0x30, 0x82, 0xa6, 0xad, 0xbb, 0x99, 0x34, 0x44, 0xda, 0x68, 0x94, 0x48, 0x1a,
    0x92, 0xc8, 0x05, 0x7f, 0xd4, 0x78, 0x2b, 0x75, 0x82, 0x11, 0xe8, 0x1e, 0xeb, 0xec, 0xa6, 0x98,
];

pub(super) fn supported(opts: &ShaderOptions) -> bool {
    let target = &opts.target;
    target.native_lanes()
        && target.declares_f32_flush()
        && (!target.quad_mask_word || target.gfx == pengvin_shader::HostGfx::Gfx12)
        && target.native_mix_f16
        && target.turns
        && target.f2i_sat
        && opts.wave64
        && opts.vgprs == 96
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 0
        && opts.ps_input_addr == 0x0000_8802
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
        && opts.ps_input_splits.is_empty()
        && opts.ps_col_format == 0x0044_4444
        && opts.ps_shader_mask == 0x00ff_ffff
        && opts.ps_z_format == 0
        && opts.db_shader_control == 0x10
        && opts.ps_baryc_cntl == 0
        && opts.ps_output_kinds == [0; 8]
        && !opts.ps_per_sample
        && !opts.ps_dual_source
        && opts.table_cbvs.0.is_empty()
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 31_512
        && supported(opts)
        && Sha256::digest(code)[..] == VEHICLE_LIVERY_OFF_NO_DEFORM_PS
}

use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const PROGRAM: [u8; 32] = [
    0xb2, 0x23, 0x23, 0xbf, 0xef, 0x65, 0x4c, 0xaf, 0xd8, 0x2f, 0x80, 0xdc, 0xdf, 0x8b, 0x58, 0x86,
    0xb9, 0xa8, 0x91, 0x95, 0x69, 0xd6, 0x49, 0x8e, 0x95, 0xdd, 0xb4, 0xcc, 0xcc, 0x95, 0xe0, 0x91,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 8664 && matches_interface(opts) && Sha256::digest(code)[..] == PROGRAM
}

pub(super) fn matches_interface(opts: &ShaderOptions) -> bool {
    opts.target.native_lanes()
        && opts.target.declares_f32_flush()
        && (opts.target.gfx != pengvin_shader::HostGfx::Gfx11 || opts.target.gfx11_native_buffers)
        && opts.target.native_mix_f16
        && opts.target.rounds_halves_toward_zero
        && opts.target.f2i_sat
        && opts.target.log2
        && opts.wave64
        && opts.vgprs == 40
        && opts.float_mode == 0xcc
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && opts.ps_input_addr == 0x9802
        && opts.ps_in_control == 7
        && opts.ps_input_cntl == [0, 1, 2, 3, 4, 5, 6]
        && opts.ps_col_format == 0x444
        && opts.ps_shader_mask == 0xfff
        && opts.ps_z_format == 0
        && opts.db_shader_control == 112
        && opts.ps_baryc_cntl == 0
        && opts.ps_output_kinds == [0, 0, 0, 0, 0, 0, 0, 0]
        && !opts.ps_per_sample
        && !opts.ps_dual_source
        && opts.ps_input_splits.is_empty()
        && opts.pixel_offsets.is_none()
        && opts.pixel_reads.0.is_none()
        && !opts.vertex_buffer_extents.0
        && opts.table_cbvs.0.is_empty()
}

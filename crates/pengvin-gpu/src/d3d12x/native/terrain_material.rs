use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const PROGRAM: [u8; 32] = [
    0x1c, 0xfe, 0xef, 0xf2, 0x6f, 0x66, 0x01, 0x32, 0xfe, 0xd7, 0xbf, 0x95, 0x48, 0x42, 0x4d, 0x44,
    0x83, 0xac, 0xe2, 0xaf, 0x7c, 0x86, 0x07, 0x4d, 0x47, 0x7f, 0xaf, 0xbf, 0x16, 0xd3, 0x9a, 0x00,
];

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 2072
        && opts.target.native_lanes()
        && opts.target.declares_f32_flush()
        && (opts.target.gfx != pengvin_shader::HostGfx::Gfx11 || opts.target.gfx11_native_buffers)
        && opts.target.native_mix_f16
        && opts.target.rounds_halves_toward_zero
        && opts.wave64
        && opts.vgprs == 40
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && opts.ps_input_addr == 0x9802
        && opts.ps_in_control == 4
        && opts.ps_input_cntl == [0, 1, 1026, 50855939]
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
        && Sha256::digest(code)[..] == PROGRAM
}

use pengvin_shader::ShaderOptions;
use sha2::{Digest, Sha256};

const DEPTH_BEFORE_SHADER: u32 = 1 << 12;

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Whole,
    Lay,
    Shade,
}

fn part(opts: &ShaderOptions) -> Option<Part> {
    let supported = opts.wave64
        && opts.user_sgpr_count == 17
        && opts.user_sgpr_base == 32
        && opts.ps_input_addr == 0x9802
        && opts.ps_in_control == 7
        && opts.ps_input_cntl == [0, 1, 2, 3, 4, 5, 6]
        && opts.ps_col_format == 0x444
        && opts.ps_shader_mask == 0xfff
        && opts.ps_z_format == 0
        && opts.db_shader_control & !DEPTH_BEFORE_SHADER == 112
        && opts.ps_baryc_cntl == 0
        && opts.ps_output_kinds == [0; 8]
        && !opts.ps_per_sample
        && !opts.ps_dual_source
        && opts.ps_input_splits.is_empty()
        && opts.pixel_offsets.is_none()
        && opts.row_param.is_none();
    supported.then(|| match opts.db_shader_control & DEPTH_BEFORE_SHADER {
        _ if opts.ps_unused_channels == u32::MAX => Part::Lay,
        0 => Part::Whole,
        _ => Part::Shade,
    })
}

fn is(code: &[u8], opts: &ShaderOptions, wanted: Part, (bytes, hash): (usize, [u8; 32])) -> bool {
    code.len() == bytes && part(opts) == Some(wanted) && Sha256::digest(code)[..] == hash
}

const FOLIAGE: (usize, [u8; 32]) = (8664, [
    0xb2, 0x23, 0x23, 0xbf, 0xef, 0x65, 0x4c, 0xaf, 0xd8, 0x2f, 0x80, 0xdc, 0xdf, 0x8b, 0x58, 0x86,
    0xb9, 0xa8, 0x91, 0x95, 0x69, 0xd6, 0x49, 0x8e, 0x95, 0xdd, 0xb4, 0xcc, 0xcc, 0x95, 0xe0, 0x91,
]);

const ANIMATED_FOLIAGE: (usize, [u8; 32]) = (8664, [
    0xee, 0x3c, 0xeb, 0xa3, 0xe0, 0x35, 0xa9, 0x50, 0x80, 0xc3, 0x88, 0x3a, 0x40, 0xae, 0x53, 0x7c,
    0x34, 0xfe, 0xf8, 0x9a, 0x72, 0x38, 0xd7, 0x9f, 0xf5, 0x28, 0xcc, 0x82, 0xd6, 0x4b, 0xdd, 0x58,
]);

const MARCHED_FOLIAGE: (usize, [u8; 32]) = (9880, [
    0x48, 0x6b, 0x33, 0x98, 0x3a, 0x31, 0xec, 0x19, 0x18, 0x09, 0x07, 0xbf, 0x64, 0x50, 0x8b, 0x49,
    0xcc, 0x1e, 0x74, 0x53, 0xa7, 0xc4, 0xdc, 0xb5, 0xed, 0x15, 0xaf, 0xc7, 0x80, 0x61, 0xbf, 0x3f,
]);

const MARCHED_ANIMATED_FOLIAGE: (usize, [u8; 32]) = (9880, [
    0x60, 0x7f, 0xdf, 0x76, 0x29, 0x80, 0x99, 0xe2, 0xf6, 0x2a, 0x2a, 0xd0, 0x91, 0x55, 0x4f, 0x31,
    0x8d, 0x58, 0x66, 0x2c, 0x27, 0x69, 0x74, 0xb9, 0xa1, 0x32, 0x35, 0xb0, 0xf9, 0x5f, 0xdd, 0xe1,
]);

macro_rules! programs {
    ($($name:ident: $program:ident, $part:ident;)*) => {
        $(pub(super) fn $name(code: &[u8], opts: &ShaderOptions) -> bool {
            is(code, opts, Part::$part, $program)
        })*
    };
}

programs! {
    foliage: FOLIAGE, Whole;
    foliage_lay: FOLIAGE, Lay;
    foliage_shade: FOLIAGE, Shade;
    animated_foliage: ANIMATED_FOLIAGE, Whole;
    animated_foliage_lay: ANIMATED_FOLIAGE, Lay;
    animated_foliage_shade: ANIMATED_FOLIAGE, Shade;
    marched_foliage: MARCHED_FOLIAGE, Whole;
    marched_foliage_lay: MARCHED_FOLIAGE, Lay;
    marched_foliage_shade: MARCHED_FOLIAGE, Shade;
    marched_animated_foliage: MARCHED_ANIMATED_FOLIAGE, Whole;
    marched_animated_foliage_lay: MARCHED_ANIMATED_FOLIAGE, Lay;
    marched_animated_foliage_shade: MARCHED_ANIMATED_FOLIAGE, Shade;
}

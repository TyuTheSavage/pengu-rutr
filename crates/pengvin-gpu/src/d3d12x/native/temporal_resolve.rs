use pengvin_shader::{ShaderOptions, ShaderStage};

use super::compute::TEMPORAL;

fn needs_low_gi_fix(code: &[u8], opts: &ShaderOptions) -> bool {
    opts.stage == ShaderStage::Compute && TEMPORAL.recognizes(code, opts)
}

/// Low GI supplies +0 at b3+0x8c (s27). The four taps skip their normal
/// tests, leaving the best similarity (v47) at zero. Multiplying by that
/// zero caps the history age at one even for perfect depth/material matches.
/// Keep the normalized stability in v55 in this case, as in temporal_resolve.comp.
///
/// Only the translator needs the detour. The digest covers the multiply at
/// 0xc14 and the four s_code_end words after s_endpgm. SCC is overwritten
/// by s_andn2_b32 at 0xc20 before its next use.
pub(in crate::d3d12x) fn fix_low_gi(code: &[u8], opts: &ShaderOptions) -> Option<Vec<u8>> {
    if !needs_low_gi_fix(code, opts) {
        return None;
    }

    const MUL: usize = 0xc14;
    const TAIL: usize = 0x1c8c;
    let branch =
        |at: usize, to: usize| 0xbf82_0000u32 | (((to as i32 - at as i32 - 4) / 4) as u16 as u32);
    let mut patched = code.to_vec();
    patched[MUL..MUL + 4].copy_from_slice(&branch(MUL, TAIL).to_le_bytes());
    patched[TAIL..TAIL + 4].copy_from_slice(&0xbf06_801bu32.to_le_bytes()); // s_cmp_eq_u32 s27, 0
    patched[TAIL + 4..TAIL + 8].copy_from_slice(&0xbf85_0001u32.to_le_bytes()); // s_cbranch_scc1 +1
    patched[TAIL + 8..TAIL + 12].copy_from_slice(&code[MUL..MUL + 4]);
    patched[TAIL + 12..TAIL + 16].copy_from_slice(&branch(TAIL + 12, MUL + 4).to_le_bytes());
    Some(patched)
}

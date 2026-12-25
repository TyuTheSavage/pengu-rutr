//! The RT local shadow denoiser's missing 1/9.
//!
//! `CS_DenoiseShadowMaskPoissonDisc` and its `Packed` twin run only with RT local shadows on (the PS5 Pro preset).
//! Each 8x8 tile is one wave64. After the Poisson disc, the lanes of tiles that pass a gate (tile class > 10, no
//! penumbra) sum a stride-2 3x3 neighbourhood of linear shadow (the centre and eight `ds_bpermute` reads, eight
//! `v_add_f32`); the sum is never divided by 9. Then every lane stores `(penumbra << 6) | u32(sqrt(v) * 63 + 0.5)`
//! into the 8-bit atlas, where v is that sum, or for lanes outside the gate their plain 0..1 mean. A lit sum gives
//! sqrt(9) * 63 = 189, which runs out of the six shadow bits into the two penumbra bits, and every reader decodes
//! `& 63`: banded local light shadows. Hufflez's Linux build adds the `* 1/9` in the SPIR-V of the same two programs
//! (`patch_rt_local_shadow_denoise_div9_spirv`).
//!
//! Here the program's own code changes before translation: the sum's last add becomes a branch to a tail in the
//! `s_code_end` padding behind `s_endpgm`, which does that add, multiplies by 1/9 and branches back. Only the
//! summed lanes run it (the gate's `s_cbranch_execz` lands behind the branch). Scaling the shared `* 63` instead
//! would divide the lanes outside the gate by 9 as well: whole tiles near black beside right ones, blocky shadows.
//! Each patch names the program by PengVIn's program id, its code length and every word it replaces: a program
//! that differs in any of them is left as it is. A patched program's pipeline key is that of its patched code, so
//! with the setting on exactly these two programs re-key (and compile once, at first use).

/// 1/9 as f32 bits.
const NINTH: u32 = 0x3DE3_8E39;
/// `s_code_end`: the padding behind `s_endpgm`.
const CODE_END: u32 = 0xBF9F_0000;

/// `s_branch` from `at` to `to`.
const fn branch(at: usize, to: usize) -> u32 {
    0xBF82_0000 | (((to as i32 - (at as i32 + 4)) / 4) as u16 as u32)
}

/// The words of one program's patch: (byte offset, the shipped word, ours).
type Words = [(usize, u32, u32); 5];

/// `add` (`v_add_f32 vN, ..`, the sum's last add, at `at`) moves to a tail at `tail`: `add`, `v_mul_f32 vN, 1/9, vN`
/// (`mul`, its literal after it), `s_branch` back behind `at`.
const fn words(at: usize, add: u32, tail: usize, mul: u32) -> Words {
    [
        (at, add, branch(at, tail)),
        (tail, CODE_END, add),
        (tail + 4, CODE_END, mul),
        (tail + 8, CODE_END, NINTH),
        (tail + 12, CODE_END, branch(tail + 12, at + 4)),
    ]
}

pub(crate) struct Fix {
    pub program: u32,
    pub name: &'static str,
    pub len: usize,
    pub words: Words,
}

/// Offsets read from the shipped programs in shaders.rpf: the last add of the 3x3 sum (+0x27a0 `v_add_f32 v12, v22,
/// v21`; +0x2820 `v_add_f32 v6, v24, v22`), its gate's `execz` target right behind it, and `s_code_end` padding from
/// +0x2808 / +0x2888 up to the data at +0x2830 / +0x28b0.
pub(crate) const FIXES: &[Fix] = &[
    Fix {
        program: 0x75e7_806f,
        name: "CS_DenoiseShadowMaskPoissonDisc_e4fc30f2_Wrapped",
        len: 10496,
        words: words(0x27a0, 0x0618_2B16, 0x2808, 0x1018_18FF),
    },
    Fix {
        program: 0xc2ba_2d31,
        name: "CS_DenoiseShadowMaskPoissonDiscPacked_e4fc30f2_Wrapped",
        len: 10624,
        words: words(0x2820, 0x060C_2D18, 0x2888, 0x100C_0CFF),
    },
];

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    Length(usize),
    Word { at: usize, found: u32 },
}

fn word(code: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(code[at..at + 4].try_into().expect("four bytes"))
}

fn patch(f: &Fix, code: &[u8]) -> Result<Vec<u8>, Refused> {
    if code.len() != f.len {
        return Err(Refused::Length(code.len()));
    }
    if let Some(&(at, _, _)) = f.words.iter().find(|&&(at, old, _)| word(code, at) != old) {
        return Err(Refused::Word { at, found: word(code, at) });
    }
    let mut out = code.to_vec();
    for &(at, _, new) in &f.words {
        out[at..at + 4].copy_from_slice(&new.to_le_bytes());
    }
    Ok(out)
}

pub(crate) fn fix(code: &[u8]) -> Option<(&'static Fix, Result<Vec<u8>, Refused>)> {
    let id = pengvin_shader::spirv::program_id(code);
    let f = FIXES.iter().find(|f| f.program == id)?;
    Some((f, patch(f, code)))
}

/// At compute pipeline creation: patches `code` in place when the setting is on and it is one of [`FIXES`].
pub(crate) fn apply(code: &mut Vec<u8>) {
    match fix(code) {
        None => {}
        Some((f, Ok(patched))) => {
            tracing::info!(program = format_args!("{:08x}", f.program), name = f.name,
                patched = format_args!("{:08x}", pengvin_shader::spirv::program_id(&patched)),
                "RT local shadows: the denoiser's 3x3 sum is divided by 9");
            *code = patched;
        }
        Some((f, Err(why))) => {
            tracing::warn!(program = format_args!("{:08x}", f.program), name = f.name, ?why,
                "RT local shadows: the denoiser is not the code its fix was written for: left as it is");
        }
    }
}

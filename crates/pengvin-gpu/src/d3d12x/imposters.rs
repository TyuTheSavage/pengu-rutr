pengvin_core::switch!(SHARP_TREES = "dev.gpu.sharp_trees", Always, Live, "Draws distant trees at the output's sharpness with an upscaler.");

const PROGRAMS: [u32; 12] = [
    0x205c_ee1f, 0x3191_4883, 0x3435_441a, 0x6ba1_045b, 0x7f0d_8537, 0x8e73_7177,
    0xbd41_a157, 0xbf51_2dbc, 0xe7fc_9b57, 0xf6cc_60e4, 0xf84e_2856, 0xfe52_3973,
];

const STEPS: f32 = 8.0;
const S_MOV_B64_LITERAL: u32 = 0xbe80_04ff;
const DESTINATION: u32 = 0x007f_0000;
const LOD_BIAS: u32 = 0x0000_3fff;
const FILTERS: u32 = 0x00f0_0000;
const BILINEAR: u32 = 0x0050_0000;
const MIP_FILTER: u32 = 0x0c00_0000;

pub(super) fn drawn_by(program: u32) -> bool {
    PROGRAMS.contains(&program)
}

pub fn world_mip_bias() -> f32 {
    if SHARP_TREES.on() { crate::frame::world_mip_bias() } else { 0.0 }
}

pub(super) fn mip_bias() -> i16 {
    (world_mip_bias().clamp(-8.0, 0.0) * STEPS).round() as i16 * (256 / STEPS as i16)
}

pub(super) fn sharpen(program: u32, code: &[u8], mip_bias: i16) -> Option<Vec<u8>> {
    if mip_bias == 0 || !drawn_by(program) {
        return None;
    }
    let (words, _) = code.as_chunks::<4>();
    let sampler = words.windows(2).position(|pair| {
        let [op, word] = [pair[0], pair[1]].map(u32::from_le_bytes);
        op & !DESTINATION == S_MOV_B64_LITERAL
            && word & (FILTERS | LOD_BIAS) == BILINEAR
            && word & MIP_FILTER != 0
    });
    let Some(at) = sampler.map(|op| 4 * (op + 1)) else {
        tracing::warn!(program = format_args!("{program:08x}"), "imposters: the shader's own sampler was not found, it stays unsharpened");
        return None;
    };
    let word = u32::from_le_bytes(words[at / 4]) | (mip_bias as u32 & LOD_BIAS);
    let mut sharpened = code.to_vec();
    sharpened[at..at + 4].copy_from_slice(&word.to_le_bytes());
    Some(sharpened)
}

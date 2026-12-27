//! The binoculars' lens on pictures wider than 16:9.
//!
//! The lens pass bends the picture inside a square as tall as the screen and clamps the pixel to that square before
//! it bends it. At 16:9 the clamp takes the outer 3.6% of each side, which the binoculars' mask covers. At 21:9 and
//! wider the mask, which follows the screen's width, leaves far more of the clamped part in view: each row there
//! repeats one column of the picture, with red and blue taken from others.
//!
//! The square here is as wide as it is at 16:9, and the height counts in the same measure, so the lens stays round
//! and bends each side as it does at 16:9. Up to 16:9 nothing changes.

use pengvin_shader::spirv::program_id;

const PROGRAM: u32 = 0x6142_353b;
/// `s_code_end`: the padding behind `s_endpgm`.
const CODE_END: u32 = 0xbf9f_0000;
const TAIL: usize = 0x35c;

const fn v(reg: u32) -> u32 {
    256 + reg
}

const fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7e00_0000 | dst << 17 | op << 9 | src
}

const fn vop2(op: u32, dst: u32, src: u32, vsrc: u32) -> u32 {
    op << 25 | dst << 17 | vsrc << 9 | src
}

const fn branch(at: usize, to: usize) -> u32 {
    0xbf82_0000 | ((to as i32 - (at as i32 + 4)) / 4) as u16 as u32
}

const FIRST_LANE: u32 = 0x02;
const RCP: u32 = 0x2a;
const MUL: u32 = 0x08;
const MIN: u32 = 0x0f;

/// Byte offset, the title's word, ours. There s8 and s9 are one over the width and the height, v7 is the height and
/// v4 the factor of both halves of the radius. The tail leaves the width's inverse the lens uses in s8, its
/// reciprocal in v9, and the factor of the radius' vertical half in s9, which the title no longer reads.
const WORDS: [(usize, u32, u32); 13] = [
    (0x1c4, vop1(RCP, 9, 8), branch(0x1c4, TAIL)),
    (0x1c8, vop2(MUL, 14, v(2), 4), vop2(MUL, 14, 9, 2)),
    (0x2b8, vop2(MUL, 4, v(2), 4), vop2(MUL, 4, 9, 2)),
    (TAIL, CODE_END, vop2(MUL, 9, 255, 7)),
    (TAIL + 0x04, CODE_END, (16.0f32 / 9.0).to_bits()),
    (TAIL + 0x08, CODE_END, vop1(RCP, 14, 8)),
    (TAIL + 0x0c, CODE_END, vop2(MIN, 9, v(9), 14)),
    (TAIL + 0x10, CODE_END, vop2(MUL, 14, 8, 9)),
    (TAIL + 0x14, CODE_END, vop2(MUL, 14, v(14), 4)),
    (TAIL + 0x18, CODE_END, vop1(FIRST_LANE, 9, v(14))),
    (TAIL + 0x1c, CODE_END, vop1(RCP, 14, v(9))),
    (TAIL + 0x20, CODE_END, vop1(FIRST_LANE, 8, v(14))),
    (TAIL + 0x24, CODE_END, branch(TAIL + 0x24, 0x1c8)),
];

/// Changes the lens pass in place; any other program is left as it is.
pub(super) fn apply(code: &mut [u8]) {
    if program_id(code) != PROGRAM {
        return;
    }
    let holds = |&(at, title, _): &(usize, u32, u32)| code.get(at..at + 4) == Some(&title.to_le_bytes()[..]);
    if !WORDS.iter().all(holds) {
        tracing::warn!("binoculars: the lens is not the code its fix was written for: left as it is");
        return;
    }
    for (at, _, ours) in WORDS {
        code[at..at + 4].copy_from_slice(&ours.to_le_bytes());
    }
}

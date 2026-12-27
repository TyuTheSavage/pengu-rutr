//! The sun at what a traced ray hits. Off screen the title looks it up in the farthest cascade, whose texels are 29 cm
//! wide and whose buildings are shells without window recesses. A recessed pane lies right at the title's bias limit
//! there, so its texels turn lit and shadowed in squares.
//!
//! The title's one filtered lookup also draws those texels as blocks wherever a shadow ends. In reflections four of them,
//! placed and weighted as a cubic B-spline, draw a smooth edge if the player wants it.
use std::borrow::Cow;
use std::sync::OnceLock;

use crate::gfx10::effects::{self, Vgprs};

/// `buffer_load_dword` of the most the sloped bias may be, by cascade.
const CAP: u32 = 0xe030_1130;
/// The programs that shade a hit look the sun up three times, and no other does.
const LOOKUPS: usize = 3;
/// The one of them for what a reflection shows.
const REFLECTED: usize = 1;
/// How far behind the load of the cap the lookup may be, in words.
const REACH: usize = 200;
/// A quarter of the sloped bias comes off the depth, in one `v_fmamk_f32` or as a factor on its own.
const QUARTER: u32 = 0x3e80_0000;
/// In the farthest cascade this adds up to 0.95 m to the bias, in the others under 6 cm.
const MORE: f32 = 1.25;

const SIGN: u32 = 1 << 31;
const LITERAL: u32 = 0xff;

fn first_is_literal(word: u32) -> bool {
    word & 0x1ff == LITERAL
}

/// `image_sample_c_lz`.
fn looks_up(word: u32) -> bool {
    word >> 26 == 0x3c && (word >> 18) & 0x7f == 0x2f
}

/// Whether the literal at `at` is the factor on the sloped bias, or the scale of the atlas, which comes first.
fn scales(words: &[u32], at: usize) -> bool {
    let [before, last] = [words[at - 2], words[at - 1]];
    match words[at] {
        // v_fmamk_f32
        w if w == QUARTER | SIGN => last >> 25 == 0x2c,
        // v_cndmask_b32 or v_mul_f32, then v_cndmask_b32 in its long form
        QUARTER => first_is_literal(last) && (matches!(last >> 25, 0x01 | 0x08) || before >> 16 == 0xd501),
        _ => false,
    }
}

/// Where a program that shades a hit looks the sun up. Empty for every other program.
pub(crate) fn lookups(code: &[u8]) -> Vec<usize> {
    let (raw, _) = code.as_chunks::<4>();
    let load = CAP.to_le_bytes();
    let caps: Vec<usize> = raw.iter().enumerate().filter_map(|(at, word)| (*word == load).then_some(at)).collect();
    if caps.len() == LOOKUPS { caps } else { Vec::new() }
}

static FINEST: OnceLock<()> = OnceLock::new();

/// Has reflections read the finest shadow map at each place off screen too, in every program translated from here on.
pub fn sharpen() {
    let _ = FINEST.set(());
}

static SMOOTH: OnceLock<()> = OnceLock::new();

/// Smooths the edges of shadows in reflections, in every program translated from here on.
pub fn smoothen() {
    let _ = SMOOTH.set(());
}

pub fn shader_key() -> [u8; 2] {
    [FINEST.get().is_some().into(), SMOOTH.get().is_some().into()]
}

/// The title picks the farthest map for all that is off screen.
fn read_finest(words: &mut [u32], cap: usize) -> Option<()> {
    // v_cndmask_b32 picked, FARTHEST, picked, on_screen
    let (at, picked) = (cap.saturating_sub(REACH)..cap).rev().find_map(|at| {
        let (first, second) = (words[at], words[at + 1]);
        let (at, source, own, picked) = if first >> 16 == 0xd501 {
            (at + 1, second & 0x1ff, second >> 9 & 0x1ff, first & 0xff)
        } else if first >> 25 == 1 {
            (at, first & 0x1ff, VGPR | first >> 9 & 0xff, first >> 17 & 0xff)
        } else {
            return None;
        };
        (source == FARTHEST && own == VGPR | picked).then_some((at, VGPR | picked))
    })?;
    words[at] = words[at] & !0x1ff | picked;
    Some(())
}

pub(crate) fn even(code: &mut Cow<'_, [u8]>, caps: Vec<usize>) {
    let (raw, _) = code.as_chunks::<4>();
    let mut words: Vec<u32> = raw.iter().map(|word| u32::from_le_bytes(*word)).collect();
    if FINEST.get().is_some() {
        read_finest(&mut words, caps[REFLECTED]);
    }
    for (which, cap) in caps.into_iter().enumerate() {
        let near = cap + 2..words.len().min(cap + REACH);
        let Some(lookup) = near.clone().find(|&at| looks_up(words[at])) else { continue };
        let factors = || (near.start..lookup).rev().filter(|&at| scales(&words, at));
        let Some(at) = factors().find(|&at| words[at] & SIGN != 0).or_else(|| factors().next()) else { continue };
        words[at] = MORE.to_bits() | words[at] & SIGN;
        if which == REFLECTED && SMOOTH.get().is_some() && let Some(free) = unused(code) {
            smooth(&mut words, lookup, free);
        }
    }
    *code = Cow::Owned(words.iter().flat_map(|word| word.to_le_bytes()).collect());
}

/// The bit of the farthest map.
const FARTHEST: u32 = 0x88;
/// A register among an instruction's sources, and the inline constants used here.
const VGPR: u32 = 0x100;
const HALF: u32 = 240;
const MINUS_HALF: u32 = 241;
const ONE: u32 = 242;
const FOUR: u32 = 246;

/// `image_get_resinfo` of the width
const RESINFO: u32 = 0xf038_0108;
const S_NOP: u32 = 0xbf80_0000;
/// `s_waitcnt vmcnt(0)`
const LOADED: u32 = 0xbf8c_3f70;

fn v_fma_f32(to: u32, a: u32, b: u32, c: u32) -> [u32; 2] {
    [0xd54b_0000 | to, a | b << 9 | c << 18]
}

/// `a * by + plus`
fn v_fma_by(to: u32, a: u32, by: f32, plus: u32) -> [u32; 3] {
    let [op, sources] = v_fma_f32(to, VGPR | a, LITERAL, plus);
    [op, sources, by.to_bits()]
}

/// `a * b + plus`
fn v_fmaak_f32(to: u32, a: u32, b: u32, plus: f32) -> [u32; 2] {
    [0x5a00_0000 | to << 17 | b << 9 | VGPR | a, plus.to_bits()]
}

fn v_mul_f32(to: u32, a: u32, b: u32) -> u32 {
    0x1000_0000 | to << 17 | b << 9 | a
}

fn v_sub_f32(to: u32, a: u32, b: u32) -> u32 {
    0x0800_0000 | to << 17 | b << 9 | a
}

fn v_min_f32(to: u32, a: u32, b: u32) -> u32 {
    0x1e00_0000 | to << 17 | b << 9 | a
}

fn v_max_f32(to: u32, a: u32, b: u32) -> u32 {
    0x2000_0000 | to << 17 | b << 9 | a
}

fn v_mov_b32(to: u32, from: u32) -> u32 {
    0x7e00_0200 | to << 17 | from
}

fn v_cvt_f32_u32(to: u32, from: u32) -> u32 {
    0x7e00_0c00 | to << 17 | VGPR | from
}

fn v_fract_f32(to: u32, from: u32) -> u32 {
    0x7e00_4000 | to << 17 | VGPR | from
}

fn v_rcp_f32(to: u32, from: u32) -> u32 {
    0x7e00_5400 | to << 17 | VGPR | from
}

fn s_branch(from: usize, to: usize) -> Option<u32> {
    let by = i16::try_from(to as i64 - from as i64 - 1).ok()?;
    Some(0xbf82_0000 | u32::from(by as u16))
}

/// Where the two taps along an axis go, and the share of the first.
type Taps = [u32; 3];

/// Places the two taps along an axis for the four texels around `at`. The card's own filter weighs the two texels each
/// one lies between. `past` may be the register of `texels`.
fn place(words: &mut Vec<u32>, at: u32, [texels, texel]: [u32; 2], [first, second, share]: Taps, past: u32) {
    let start = first;
    words.extend(v_fma_f32(start, VGPR | at, VGPR | texels, MINUS_HALF));
    words.push(v_fract_f32(past, start));
    words.push(v_sub_f32(start, VGPR | start, past));
    words.push(v_mul_f32(start, VGPR | start, texel));
    // ((past / 3 - 1/2) past - 1/2) past + 5/6
    words.extend(v_fma_by(share, past, 1.0 / 3.0, MINUS_HALF));
    words.extend(v_fma_f32(share, VGPR | share, VGPR | past, MINUS_HALF));
    words.extend(v_fmaak_f32(share, share, past, 5.0 / 6.0));
    // The exact places are quotients. These are within a hundredth of a texel of them: 3/2 + past² / 5 for the second
    // tap, and 1/2 - (1 - past)² / 5 for the first.
    words.extend([v_mul_f32(second, LITERAL, past), 0.2f32.to_bits()]);
    words.extend(v_fmaak_f32(second, second, past, 1.5));
    words.extend(v_fma_f32(second, VGPR | second, VGPR | texel, VGPR | start));
    words.push(v_sub_f32(past, ONE, past));
    words.push(v_mul_f32(past, VGPR | past, past));
    words.extend(v_fma_by(past, past, -0.2, HALF));
    words.extend(v_fma_f32(first, VGPR | past, VGPR | texel, VGPR | start));
}

/// The vector registers that the program never names, from the lowest: with more of them fewer waves fit on the card.
fn unused(code: &[u8]) -> Option<impl Iterator<Item = u32>> {
    let mut used = Vgprs::NONE;
    for inst in crate::gfx10::decode(code).ok()? {
        let vectors = effects::vgprs(&inst.fields(false), inst.name()?);
        used = used.or(vectors.read).or(vectors.write);
    }
    Some(Vgprs::ALL.minus(used).regs().map(u32::from))
}

/// Keeps `v` so far inside its map that the four texels around it are of that map. The maps lie one above the other.
fn stay(words: &mut Vec<u32>, v: u32, texel: u32, [to, own, edge]: Taps) {
    words.push(v_mul_f32(own, FOUR, v));
    words.push(v_fract_f32(own, own));
    words.extend(v_fma_by(to, own, -0.25, VGPR | v));
    words.extend([v_mul_f32(edge, LITERAL, texel), 1.5f32.to_bits()]);
    words.push(v_max_f32(own, VGPR | edge, own));
    words.push(v_sub_f32(edge, ONE, edge));
    words.push(v_min_f32(own, VGPR | edge, own));
    words.extend(v_fma_by(to, own, 0.25, VGPR | to));
}

/// Puts four taps in place of the lookup at `at`. They go behind the program, which keeps everything else where it is.
fn smooth(words: &mut Vec<u32>, at: usize, mut free: impl Iterator<Item = u32>) -> Option<()> {
    let [op, registers] = [words[at], words[at + 1]];
    let bound = registers & !0xffff;
    let [depth, result] = [registers & 0xff, registers >> 8 & 0xff];
    let ([u, v], len) = match op >> 1 & 3 {
        0 => ([depth + 1, depth + 2], 2),
        1 => ([words[at + 2] & 0xff, words[at + 2] >> 8 & 0xff], 3),
        _ => return None,
    };
    let mut free = || free.next();
    let [texels, texel] = [free()?, free()?];
    let (x, y) = ([free()?, free()?, free()?], [free()?, free()?, free()?]);
    let start = words.len();
    let mut more = vec![v_mov_b32(texels, 0x80), RESINFO, bound & 0x001f_0000 | texels << 8 | texels, LOADED];
    more.push(v_cvt_f32_u32(texels, texels));
    more.push(v_rcp_f32(texel, texels));
    place(&mut more, u, [texels, texel], x, y[1]);
    stay(&mut more, v, texel, y);
    more.push(v_mul_f32(texels, FOUR, texels));
    more.extend([v_mul_f32(texel, LITERAL, texel), 0.25f32.to_bits()]);
    place(&mut more, y[0], [texels, texel], y, texels);

    // Each tap goes where the last ones read no more.
    let taps = [texels, y[0], x[0], x[1]];
    for (tap, (x, y)) in taps.into_iter().zip([(x[0], y[0]), (x[1], y[0]), (x[0], y[1]), (x[1], y[1])]) {
        more.extend([op & !6 | 1 << 1, bound | tap << 8 | depth, x | y << 8]);
    }
    more.push(LOADED);
    let mut mix = |to: u32, [a, b]: [u32; 2], share: u32| {
        more.push(v_sub_f32(a, VGPR | a, b));
        more.extend(v_fma_f32(to, VGPR | a, VGPR | share, VGPR | b));
    };
    mix(taps[1], [taps[0], taps[1]], x[2]);
    mix(taps[3], [taps[2], taps[3]], x[2]);
    mix(result, [taps[1], taps[3]], y[2]);
    more.push(s_branch(start + more.len(), at + len)?);

    words[at] = s_branch(at, start)?;
    words[at + 1..at + len].fill(S_NOP);
    words.extend(more);
    Some(())
}

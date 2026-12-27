//! The light probes around what a traced ray hits. The title tries the eight of them in turn, takes the light of the
//! first that sees the hit, and leaves the hit without any where none does, so parts of the walls and shop fronts
//! across a street turn black in reflections. Such hits go through the probes again here, and take the first one that
//! the surface faces, or else one from the cells around.
use std::borrow::Cow;

/// The least weight a probe is taken at, 0.01.
const LEAST: u32 = 0x3c23_d70a;
/// The weight that a probe keeps for a hit it does not see, 0.001.
const UNSEEN: u32 = 0x3a83_126f;
/// What it keeps in the rounds here, 1 / 2π, as an inline constant and as a literal. A probe reaches the least weight
/// with it once it is about in front of the surface.
const FACED: (u32, u32) = (0xf8, 0x3e22_f983);
const LITERAL: u32 = 0xff;
/// The scalar registers a weight can be in: the general ones and `vcc`.
const SGPRS: u32 = 108;
/// How far the test at the end of the round is from its jump, and the one for the probe already tried from the
/// round's start, in words.
const NEAR: usize = 24;

fn target(words: &[u32], at: usize) -> Option<usize> {
    (at + 1).checked_add_signed((words[at] & 0xffff) as u16 as i16 as isize)
}

/// One of the `s_branch` family at `from`, or nothing if `to` is out of its reach.
fn jump(op: u32, from: usize, to: usize) -> Option<u32> {
    let by = i16::try_from(to as i64 - from as i64 - 1).ok()?;
    Some(op | u32::from(by as u16))
}

const S_BRANCH: u32 = 0xbf82_0000;
const S_CBRANCH_SCC1: u32 = 0xbf85_0000;

fn only(mut found: impl Iterator<Item = usize>) -> Option<usize> {
    found.next().filter(|_| found.next().is_none())
}

/// Adds the further rounds for the loop over the probes that ends with the weight's literal at `least`.
fn again(words: &mut Vec<u32>, least: usize) -> Option<()> {
    // s_cmp_lt_u32 probe, 8
    let count = *words.get(least + 1)?;
    let probe = count & 0x7f;
    if count != 0xbf0a_8800 | probe {
        return None;
    }
    let end = (least + 2..words.len().min(least + NEAR)).find(|&at| words[at] & 0xffff_0000 == S_CBRANCH_SCC1)?;
    let start = target(words, end).filter(|&start| start + NEAR < least)?;
    // s_and_saveexec of a mask into itself, which leaves out the probe that was tried ahead of the loop
    let tried = only((start..start + NEAR).filter(|&at| {
        let word = words[at];
        matches!(word & 0xff80_ff00, 0xbe80_3c00 | 0xbe80_2400) && word & 0xff == word >> 16 & 0x7f
    }))?;
    // v_max_f32 seen, 0.001, seen
    let unseen = only((start..least).filter(|&at| {
        let word = words[at];
        let source = word & 0x1ff;
        word >> 25 == 0x10
            && word >> 17 & 0xff == word >> 9 & 0xff
            && (source < SGPRS || source == LITERAL && words[at + 1] == UNSEEN)
    }))?;

    // s_bfe_u32, s_lshr_b32 and s_and_b32, which make a step of 0 or 1 along each axis out of the probe's number
    let step = |op: u32| words[start..tried].iter().find(|&&word| word & 0xff80_ffff == op | probe).map(|word| word >> 16 & 0x7f);
    let steps = [step(0x9380_ff00)?, step(0x9000_8200)?, step(0x8700_8100)?];

    let mut near = words[start..=end].to_vec();
    // s_or_saveexec, which leaves none out
    near[tried - start] += 1 << 8;
    match &mut near[unseen - start..] {
        [max, literal, ..] if *max & 0x1ff == LITERAL => *literal = FACED.1,
        [max, ..] => *max = *max & !0x1ff | FACED.0,
        [] => return None,
    }
    // s_mul_i32 by 3 and s_add_i32 of -1, which make the steps -1 and 2
    let mut far = near.clone();
    let wide = steps.into_iter().flat_map(|to| [0x9300_8300 | to << 16 | to, 0x8100_c100 | to << 16 | to]);
    far.splice(tried - start..tried - start, wide);
    let back = far.len() - 1;
    far[back] = jump(S_CBRANCH_SCC1, back, 0)?;
    // The first of the two keeps the lanes it finds nothing for, and goes on to the other with them.
    let nears = near.len();
    near[nears - 1] = jump(S_CBRANCH_SCC1, 0, 2)?;
    near[least + 1 - start] = 0xbf0a_c000 | probe;

    let more = words.len();
    let mut added = Vec::new();
    let mut last = start;
    for round in [near, far] {
        added.extend([count, jump(S_CBRANCH_SCC1, more + added.len() + 1, last)?, 0xbe80_0380 | probe << 16]);
        last = more + added.len();
        added.extend(round);
        added.push(jump(S_BRANCH, more + added.len(), end + 1)?);
    }
    words[end] = jump(S_CBRANCH_SCC1, end, more)?;
    words[least + 1] = 0xbf0a_c000 | probe;
    words.extend(added);
    Some(())
}

pub(crate) fn retry(code: &mut Cow<'_, [u8]>) {
    let (raw, _) = code.as_chunks::<4>();
    let least = LEAST.to_le_bytes();
    let weights: Vec<usize> = (0..raw.len()).filter(|&at| raw[at] == least).collect();
    if weights.is_empty() {
        return;
    }
    let mut words: Vec<u32> = raw.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let end = words.len();
    for weight in weights {
        again(&mut words, weight);
    }
    if words.len() > end {
        *code = Cow::Owned(words.iter().flat_map(|word| word.to_le_bytes()).collect());
    }
}

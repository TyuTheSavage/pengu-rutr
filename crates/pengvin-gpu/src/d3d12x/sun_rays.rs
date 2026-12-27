//! Ray-traced sun shadows from a ray for every pixel, for Ray Reconstruction and AMD Ray Regeneration.
//!
//! The title sorts the screen's 16x16 tiles into three classes and traces a ray for every 2, 4 or 8 pixels in them. It
//! ships the same program with a ray for every pixel, with the same inputs and outputs, and has no setting that picks it.
//! A group of that program covers 32 pixels instead of 64, 128 or 256, so a tile always takes eight groups.
//!
//! With Ray Reconstruction what it writes stays raw: that cleans it better than the title's history and blur do. Taking
//! those out, and other noise every frame, follow Beer RR of larp-more-better. Another upscaler does not clean it, so a
//! second copy keeps the title's history and blur for the frames Ray Reconstruction does not run in. AMD Ray
//! Regeneration takes that copy alone.
use std::path::Path;
use std::sync::OnceLock;

use pengvin_shader::native::NativeProgram;
use pengvin_shader::spirv::program_id;

/// CS_RTShadowTrace32TemporalHQ_Tiled and its TiledFarOnly.
const EVERY_PIXEL: [u32; 2] = [0x76bc_4f8e, 0xf080_b0cf];
/// CS_CopyShadowTileCounts, which writes the groups of every class.
const COUNTS: (u32, usize) = (0xc3fb_d613, 1536);

struct Programs {
    raw: bool,
    traces: [NativeProgram; 2],
    ids: [u32; 2],
    /// The same with the title's history and blur.
    filtered: [NativeProgram; 2],
    filtered_ids: [u32; 2],
}

static PROGRAMS: OnceLock<Programs> = OnceLock::new();

/// Which of [`EVERY_PIXEL`] stands in for a program, by its size and id.
fn stand_in(len: usize, id: impl FnOnce() -> u32) -> Option<usize> {
    let (reduced, at) = match len {
        239_464 => (0xcb27_e24b, 0),
        138_344 => (0xf382_4cb5, 0),
        165_608 => (0xc62f_8300, 0),
        139_368 => (0x9471_e6d4, 1),
        89_000 => (0x596b_22d4, 1),
        115_112 => (0xb520_9f3b, 1),
        _ => return None,
    };
    (id() == reduced).then_some(at)
}

pub fn configure(game: &Path, raw: bool) {
    if PROGRAMS.get().is_some() {
        return;
    }
    match load(game, raw) {
        Ok(programs) => {
            tracing::info!(raw, "the sun's shadows are traced with a ray for every pixel");
            let _ = PROGRAMS.set(programs);
        }
        Err(why) => tracing::warn!(%why, "the sun's shadows keep the title's rays"),
    }
}

fn load(game: &Path, raw: bool) -> Result<Programs, String> {
    let db = super::shipped::Shipped::open(game)?;
    let mut found = [None, None];
    let mut counts = false;
    for k in 0..db.compute_count() {
        let Ok(c) = db.compute(k) else { continue };
        let Ok(program) = pengvin_shader::fspx_compute_slices(c.packet, c.hash, c.code, c.meta, None) else { continue };
        let id = program_id(&program.code);
        if let Some(at) = EVERY_PIXEL.iter().position(|&full| full == id) {
            found[at] = Some(program);
        } else if (id, program.code.len()) == COUNTS {
            counts = eight_groups(&mut program.code.clone());
        }
    }
    let [Some(near), Some(far)] = found else { return Err("shaders.rpf has no program with a ray for every pixel".into()) };
    if !counts {
        return Err("the program that counts the groups is not the known one".into());
    }
    let mut filtered = [near, far];
    let mut traces = filtered.clone();
    // The far trace takes leaves for solid cards, whose shadows look pixelated with a small sun.
    if !small_sun(&mut filtered[0].code) {
        return Err("the trace's two suns are not where they were".into());
    }
    if !raw {
        traces = filtered.clone();
    } else if !traces.iter_mut().all(|trace| leave_raw(&mut trace.code)) {
        return Err("the trace's history or blur is not where it was".into());
    } else if !traces.iter_mut().all(|trace| small_sun(&mut trace.code)) {
        return Err("the trace's two suns are not where they were".into());
    }
    let ids = [&traces, &filtered].map(|kind| [0, 1].map(|at: usize| program_id(&kind[at].code)));
    Ok(Programs { raw, traces, ids: ids[0], filtered, filtered_ids: ids[1] })
}

impl Programs {
    fn shipped_id(&self, id: u32) -> u32 {
        let own = |ids: &[u32; 2]| ids.iter().position(|&own| own == id);
        own(&self.ids).or_else(|| own(&self.filtered_ids)).map_or(id, |at| EVERY_PIXEL[at])
    }
}

/// The id a trace has in the title's files: what is known of a program is known by that one.
pub(super) fn shipped_id(id: u32) -> u32 {
    PROGRAMS.get().map_or(id, |programs| programs.shipped_id(id))
}

/// Whether the program with this id traces a ray for every pixel, enough to show each leaf as its texture draws it. Under
/// AMD Ray Regeneration it keeps the title's cone.
pub(super) fn every_pixel(id: u32) -> bool {
    PROGRAMS.get().filter(|programs| programs.raw).is_some_and(|programs| programs.ids.contains(&id) || programs.filtered_ids.contains(&id))
}

/// The trace that keeps the title's history and blur, for a raw one.
pub(super) fn filtered<C>(raw: &NativeProgram<C>, id: u32) -> Option<NativeProgram> {
    let programs = PROGRAMS.get().filter(|programs| programs.raw)?;
    let at = programs.ids.iter().position(|&own| own == id)?;
    Some(NativeProgram { layout: raw.layout.clone(), ..programs.filtered[at].clone() })
}

pub(super) fn shader_key() -> [u8; 8] {
    PROGRAMS.get().map_or([0; 8], |programs| programs.ids.map(u32::to_le_bytes).concat().try_into().unwrap())
}

pub(super) fn apply(cs: &mut NativeProgram) {
    let Some(programs) = PROGRAMS.get() else { return };
    let len = cs.code.len();
    if len == COUNTS.1 && program_id(&cs.code) == COUNTS.0 {
        eight_groups(&mut cs.code);
    } else if let Some(at) = stand_in(len, || program_id(&cs.code)) {
        let layout = std::mem::take(&mut cs.layout);
        *cs = NativeProgram { layout, ..programs.traces[at].clone() };
    }
}

/// Replaces the words at `at` where they are `from`.
fn swap(code: &mut [u8], at: usize, from: &[u32], to: &[u32]) -> bool {
    let Some(words) = code.get_mut(at..at + from.len() * 4) else { return false };
    let words = words.as_chunks_mut::<4>().0;
    if !words.iter().zip(from).all(|(word, from)| *word == from.to_le_bytes()) {
        return false;
    }
    for (word, to) in words.iter_mut().zip(to) {
        *word = to.to_le_bytes();
    }
    true
}

/// The groups of a tile in the three classes: constants of the title (s8 to s10), here 8.0.
fn eight_groups(code: &mut [u8]) -> bool {
    const LOADS: [u32; 6] = [0xf420_0206, 0xfa00_0010, 0xf420_0246, 0xfa00_0014, 0xf420_0286, 0xfa00_0018];
    let mov = |sgpr: u32| [0xbe80_03ff | sgpr << 16, 8f32.to_bits()];
    let [a, b, c] = [mov(8), mov(9), mov(10)];
    swap(code, 0x170, &LOADS, &[a[0], a[1], b[0], b[1], c[0], c[1]])
}

/// Keeps one frame of history instead of four, stores a blur of no width and draws other random numbers every frame, in
/// each of the trace's three copies.
fn leave_raw(code: &mut [u8]) -> bool {
    const BLUR: u32 = 0x3caa_aaab;
    const FOUR_FRAMES: u32 = 0xf6;
    const ONE_FRAME: u32 = 0xf2;
    let (mut blurs, mut histories) = (0, 0);
    let words = code.as_chunks_mut::<4>().0;
    for at in 1..words.len() {
        let [before, word] = [words[at - 1], words[at]].map(u32::from_le_bytes);
        // v_mul_legacy_f32 vN, 1/48, vM
        if word == BLUR && before >> 25 == 0x07 && before & 0x1ff == 0xff {
            words[at] = 0f32.to_le_bytes();
            blurs += 1;
        }
        // v_cndmask_b32 vN, 4.0, 1.0, sM
        if before >> 16 == 0xd501 && before & 0xff00 == 0 && word & 0x3_ffff == ONE_FRAME << 9 | FOUR_FRAMES {
            words[at] = (word & !0x1ff | ONE_FRAME).to_le_bytes();
            histories += 1;
        }
    }
    (blurs, histories) == (3, 3) && noise_of_every_frame(words) == (3, 6)
}

/// The title takes its random numbers from a table of 128x128 pixels and 8 frames, and always from the first frame in the
/// 8x8 blocks it marks. Ray Reconstruction takes a pattern that stands still for detail and keeps it as dots. Here the
/// frame scrambles the whole index of every pixel: the top 17 bits of its product with the golden ratio, which is as far
/// as the table goes. Returns how often the frame was found, and how often an index is made with it.
fn noise_of_every_frame(words: &mut [[u8; 4]]) -> (usize, usize) {
    const SLICES: u32 = 0x1_c000;
    const GOLDEN: u32 = 0x9e37_79b1;
    const PICK: u32 = 0xd501;
    const OR3: u32 = 0xd772;
    const XOR3: u32 = 0xd578;
    const COLUMN: u32 = 0x7f;
    const ROW: u32 = 0x3f80;
    const NEAR: usize = 20;
    let (mut frames, mut indices) = (0, 0);
    for at in 0..words.len() {
        let word = |i: usize| words.get(i).map_or(0, |&word| u32::from_le_bytes(word));
        let s = word(at) & 0x7f;
        // s_lshl_b32 sN, sN, 14; s_and_b32 sN, sN, 0x1c000; v_cndmask_b32 vM, sN, 0, s0
        let frame = [0x8f00_8e00 | s << 16 | s, 0x8700_ff00 | s << 16 | s, SLICES];
        if (0..3).all(|i| word(at + i) == frame[i]) && word(at + 3) >> 16 == PICK && word(at + 4) == 0x80 << 9 | s {
            // s_mul_i32 sN, sN, GOLDEN; s_lshr_b32 sN, sN, 15; v_cndmask_b32 vM, sN, sN, s0
            let scramble = [0x9300_ff00 | s << 16 | s, GOLDEN, 0x9000_8f00 | s << 16 | s, word(at + 3), s << 9 | s];
            for (word, new) in words[at..].iter_mut().zip(scramble) {
                *word = new.to_le_bytes();
            }
            frames += 1;
            continue;
        }
        // v_or3_b32 of the column, the row and vM
        let before = |k: u32| (1..NEAR.min(at + 1)).any(|i| word(at - i) == k);
        if word(at) >> 16 == OR3 && before(COLUMN) && before(ROW) {
            words[at] = (word(at) & 0xffff | XOR3 << 16).to_le_bytes();
            indices += 1;
        }
    }
    (frames, indices)
}

/// The title has two sizes of the sun and blends them by a mark of the pixel: v_max_f32 vA of two marks, then
/// `base + vA * (small - base)`. Here every pixel takes the small one, which clouds still widen.
fn small_sun(code: &mut [u8]) -> bool {
    const NEAR: usize = 32;
    let words = code.as_chunks_mut::<4>().0;
    let mut found = 0;
    for at in 0..words.len() {
        let word = |i: usize| words.get(at + i).map_or(0, |&word| u32::from_le_bytes(word));
        if word(0) >> 25 != 0x10 || word(0) & 0x100 == 0 {
            continue;
        }
        let mark = word(0) >> 17 & 0xff;
        // v_cmp_lt_f32 sN, 0, vA and v_mac_f32 vB, vA, vC
        let asked = (1..NEAR).any(|i| word(i) >> 16 == 0xd401 && word(i + 1) == (0x100 | mark) << 9 | 0x80);
        let blended = (1..NEAR).any(|i| word(i) >> 25 == 0x1f && word(i) & 0x1ff == 0x100 | mark);
        if asked && blended {
            // v_mov_b32 vA, 1.0
            words[at] = (0x7e00_02f2 | mark << 17).to_le_bytes();
            found += 1;
        }
    }
    found == 6
}

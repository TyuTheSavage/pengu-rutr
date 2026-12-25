//! Ray-traced sun shadows from a ray for every pixel, for AMD Ray Regeneration.
//!
//! The title sorts the screen's 16x16 tiles into three classes and traces a ray for every 2, 4 or 8 pixels in them. It
//! ships the same program with a ray for every pixel, with the same inputs and outputs, and has no setting that picks it.
//! A group of that program covers 32 pixels instead of 64, 128 or 256, so a tile always takes eight groups.
//!
//! The title's own history and blur still clean what it writes.
use std::path::Path;
use std::sync::OnceLock;

use pengvin_shader::native::NativeProgram;
use pengvin_shader::spirv::program_id;

/// CS_RTShadowTrace32TemporalHQ_Tiled and its TiledFarOnly.
const EVERY_PIXEL: [u32; 2] = [0x76bc_4f8e, 0xf080_b0cf];
/// CS_CopyShadowTileCounts, which writes the groups of every class.
const COUNTS: (u32, usize) = (0xc3fb_d613, 1536);

struct Programs {
    traces: [NativeProgram; 2],
    ids: [u32; 2],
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

pub fn configure(game: &Path) {
    if PROGRAMS.get().is_some() {
        return;
    }
    match load(game) {
        Ok(programs) => {
            tracing::info!("the sun's shadows are traced with a ray for every pixel");
            let _ = PROGRAMS.set(programs);
        }
        Err(why) => tracing::warn!(%why, "the sun's shadows keep the title's rays"),
    }
}

fn load(game: &Path) -> Result<Programs, String> {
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
    let mut traces = [near, far];
    // Only narrow the sun on the near trace (which has leaf alpha-testing): TiledFarOnly traces distant foliage as
    // solid cards, where forcing the small sun creates harsh pixelated self-shadows on distant trees.
    if !small_sun(&mut traces[0].code) {
        return Err("the trace's two suns are not where they were".into());
    }
    let ids = [0, 1].map(|at: usize| program_id(&traces[at].code));
    Ok(Programs { traces, ids })
}

impl Programs {
    fn shipped_id(&self, id: u32) -> u32 {
        self.ids.iter().position(|&own| own == id).map_or(id, |at| EVERY_PIXEL[at])
    }
}

/// The id a trace has in the title's files: what is known of a program is known by that one.
pub(super) fn shipped_id(id: u32) -> u32 {
    PROGRAMS.get().map_or(id, |programs| programs.shipped_id(id))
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

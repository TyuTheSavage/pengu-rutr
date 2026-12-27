//! Cut-out surfaces in traced reflections. Rays that run together can meet different meshes, and the title's
//! reflection rays then read every mesh's texture coordinates through the buffer of the first ray's mesh. A poster cut
//! out of its quad comes and goes in runs of pixels that way. Here every mesh among the rays gets its own turn.

struct Program {
    id: u32,
    bytes: usize,
    /// The `v_readfirstlane_b32` that picks the mesh, and the `s_clause` after the coordinates' loads. That one only
    /// groups what follows, so it can go.
    reads: &'static [[usize; 2]],
}

const PROGRAMS: [Program; 2] = [
    Program {
        id: 0xf5ac_780e,
        bytes: 53184,
        reads: &[
            [0x13f0, 0x1514],
            [0x2fb0, 0x30d4],
            [0x4298, 0x43bc],
            [0x5cd8, 0x5df0],
            [0x7698, 0x77b0],
            [0x89dc, 0x8af4],
        ],
    },
    Program { id: 0x7530_5ff8, bytes: 30016, reads: &[[0x1558, 0x167c], [0x2f18, 0x3030]] },
];

/// Scalar registers neither program uses: the rays that take part, and those still waiting for their turn.
const ALL: u32 = 104;
const LEFT: u32 = 105;
const EXEC_LO: u32 = 126;

fn s_mov_b32(to: u32, from: u32) -> u32 {
    0xbe80_0300 | to << 16 | from
}

fn v_cmpx_eq_u32(scalar: u32, vector: u32) -> u32 {
    0x7da4_0000 | vector << 9 | scalar
}

/// Takes the lanes in `exec` off `lanes` and runs those left, if any.
fn s_andn2_wrexec_b32(lanes: u32) -> u32 {
    0xbe80_4700 | lanes << 16 | lanes
}

fn jump(opcode: u32, from: usize, to: usize) -> u32 {
    opcode | u32::from((to as i64 - from as i64 - 1) as i16 as u16)
}
const S_BRANCH: u32 = 0xbf82_0000;
const S_CBRANCH_SCC1: u32 = 0xbf85_0000;

/// The loops go behind the program, which keeps every other instruction and table where it is.
pub(super) fn take_turns(id: u32, code: &[u8]) -> Option<Vec<u8>> {
    let program = PROGRAMS.iter().find(|p| p.id == id && p.bytes == code.len())?;
    let mut words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    for read in program.reads {
        let [start, end] = read.map(|at| at / 4);
        let pick = words[start];
        let (scalar, vector) = (pick >> 17 & 0x7f, pick & 0xff);

        let head = words.len();
        words[start] = jump(S_BRANCH, start, head);
        words.extend([s_mov_b32(ALL, EXEC_LO), s_mov_b32(LEFT, EXEC_LO)]);
        let turn = words.len();
        words.extend([pick, v_cmpx_eq_u32(scalar, vector)]);
        words.push(jump(S_BRANCH, words.len(), start + 1));

        words[end] = jump(S_BRANCH, end, words.len());
        words.push(s_andn2_wrexec_b32(LEFT));
        words.push(jump(S_CBRANCH_SCC1, words.len(), turn));
        words.push(s_mov_b32(EXEC_LO, ALL));
        words.push(jump(S_BRANCH, words.len(), end + 1));
    }
    Some(words.iter().flat_map(|word| word.to_le_bytes()).collect())
}

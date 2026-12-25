use super::*;

pub const ROWS: usize = 256;
pub const WORDS: std::ops::Range<usize> = 8..24;
pub const ROWS_ADDRESS: usize = 8;
pub const ENDS_ADDRESS: usize = 10;
pub const PUSH_WORDS: usize = 12;
pub const TOPS: u32 = 64;
pub const ENDS: u32 = 128;
pub const SHORT: u32 = 1;
pub const SHORT_ROWS: usize = 16;

const LOAD16: u16 = 4;
const ADDC: u16 = 4;
const WIDE: u16 = SHORT_ROWS as u16;
const _: () = assert!(ROWS == SHORT_ROWS * SHORT_ROWS && WORDS.end - WORDS.start == SHORT_ROWS && ENDS == TOPS << SHORT);

fn load(to: u16, from: u16, at: Arg) -> Inst {
    Inst::new(Format::Smem, Code::Console(LOAD16), &[s(to, 16)], &[s(from, 2), at])
}

fn times(d: u16, a: u16, b: Arg) -> Inst {
    Inst::new(Format::Sop2, Code::Console(MUL), &[s(d, 1)], &[s(a, 1), b])
}

fn pick_pair(d: u16, a: u16, b: u16) -> Inst {
    Inst::new(Format::Sop2, Code::Console(SELECT64), &[s(d, 2)], &[s(a, 2), s(b, 2), SCC_BIT])
}

fn narrow(x: u16, ends: u16, row: u16, base: u16) -> Vec<Inst> {
    let mut out = vec![];
    for half in [8, 4, 2, 1] {
        let middle = ends + half - 1;
        out.push(compare("s_cmp_ge_u32", s(x, 1), s(middle, 1)));
        out.push(pick(base, s(middle, 1), s(base, 1)));
        out.extend((0..half / 2).map(|i| match 2 * i + 2 < half {
            true => pick_pair(ends + 2 * i, ends + half + 2 * i, ends + 2 * i),
            false => pick(ends + 2 * i, s(ends + half + 2 * i, 1), s(ends + 2 * i, 1)),
        }));
        out.push(Inst::new(Format::Sop2, Code::Console(ADDC), &[s(row, 1), SCC_BIT], &[s(row, 1), s(row, 1), SCC_BIT]));
    }
    out
}

pub(super) fn mesh(program: &mut Program<'_>) -> Result<(), Refused> {
    let options = program.options;
    if program.card == Card::Rdna2 {
        return Err(Refused::Stage("a table of meshes on this card"));
    }
    let word = |w: usize| FIRST_USER + w as u16;
    let live = program.starts_live();
    if (word(WORDS.end)..FIRST_USER + 32).any(|r| live.has(r)) {
        return Err(Refused::Stage("a user word past those a table gives"));
    }
    let given: Vec<u16> = WORDS.map(word).collect();
    program.user_words(FIRST_USER, &given);
    given.iter().for_each(|&r| program.early.put(r));
    let wave = program.early(1)?;
    let group = program.early(4)?;
    program.input(Source::WaveId, 0, s(wave, 1));
    let sources = [Source::GroupX, Source::GroupY, Source::GroupZ, Source::GroupsX, Source::GroupsY];
    let [x, y, z, nx, ny] = [group, group + 1, group + 2, group + 3, program.early(1)?];
    for (source, r) in sources.into_iter().zip([x, y, z, nx, ny]) {
        program.input(source, 0, s(r, 1));
    }
    let [rows, tops] = [program.early(2)?, program.early(2)?];
    for (to, from) in [(rows, ROWS_ADDRESS), (tops, ENDS_ADDRESS)] {
        for q in 0..2 {
            program.input(Source::PushWord, u32::from(q) + from as u32, s(to + q, 1));
        }
    }
    let ends = word(WORDS.start);
    let [base, row, short] = [program.early(1)?, program.early(1)?, program.early(1)?];
    let start = vec![
        two(AND, short, s(tops, 1), k(SHORT)),
        two(XOR, tops, s(tops, 1), s(short, 1)),
        two(LSHL, base, k(TOPS), s(short, 1)),
        times(z, z, s(ny, 1)),
        two(ADD, y, s(y, 1), s(z, 1)),
        times(y, y, s(nx, 1)),
        two(ADD, x, s(x, 1), s(y, 1)),
        load(ends, tops, s(base, 1)),
        compare("s_cmp_lt_u32", s(x, 1), s(ends + WIDE - 1, 1)),
        jump("s_cbranch_scc1", &[SCC_BIT], 4),
    ];
    let past = vec![compare("s_cmp_eq_u32", s(wave, 1), k(0)), jump("s_cbranch_scc0", &[SCC_BIT], 3)];
    let nothing = vec![mov(s(M0, 1), k(0)), allocate()];
    let mut first = vec![mov(s(base, 1), k(0)), mov(s(row, 1), k(0))];
    first.extend(narrow(x, ends, row, base));
    first.push(compare("s_cmp_lg_u32", s(short, 1), k(0)));
    first.push(jump("s_cbranch_scc1", &[SCC_BIT], 6));
    let mut second = vec![
        two(LSHL, short, s(row, 1), k(6)),
        two(ADD, short, s(short, 1), k(ENDS)),
        load(ends, tops, s(short, 1)),
    ];
    second.extend(narrow(x, ends, row, base));
    let held = rows::held(program);
    let mut last = vec![two(LSHL, row, s(row, 1), k(6))];
    last.extend(held.map(|held| mov(held, s(row, 1))));
    last.extend([
        load(word(WORDS.start), rows, s(row, 1)),
        two(SUB, x, s(x, 1), s(base, 1)),
        times(x, x, k(options.ngg_es_verts)),
        two(LSHL, MESH_INFO, s(wave, 1), k(24)),
        mov(v(GROUP_VERTEX, 1), s(x, 1)),
    ]);
    let blocks = vec![
        block(start, vec![1, 4]),
        block(past, vec![2, 3]),
        block(nothing, vec![3]),
        block(vec![end()], vec![]),
        block(first, vec![5, 6]),
        block(second, vec![6]),
        block(last, vec![7]),
    ];
    put_first(program, blocks);
    program.note("a table of meshes in one draw");
    rows::carry(program, held)
}

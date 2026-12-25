use crate::spirv::{DISPATCH_TABLE, DispatchRow};

use super::*;

const LOAD16: u16 = 4;
const ROW_SHIFT: u32 = (4 * DispatchRow::WORDS as u32).trailing_zeros();

pub(super) fn begin(program: &mut Program<'_>, users: u16, system: &[(Source, u16)]) -> Result<(), Refused> {
    let [columns, lines] = [DispatchRow::COLUMNS as u16, DispatchRow::LINES as u16];
    if users > DispatchRow::USERS as u16 || program.options.user_sgpr_base != 0 || program.options.dispatch_threads {
        return Err(Refused::Stage("a dispatch no row holds"));
    }
    let live = program.starts_live();
    let table = program.early(2)?;
    let [x, y, row] = [program.early(1)?, program.early(1)?, program.early(1)?];
    for half in 0..2u16 {
        program.input(Source::PushWord, DISPATCH_TABLE + u32::from(half), s(table + half, 1));
    }
    for (source, r) in [(Source::GroupX, x), (Source::GroupY, y), (Source::GroupZ, row)] {
        program.input(source, 0, s(r, 1));
    }
    let mut lowest = table.min(x).min(y).min(row);
    let mut place = vec![];
    for &(source, r) in system.iter().filter(|&&(_, r)| live.has(r)) {
        let from = match source {
            Source::GroupX => s(x, 1),
            Source::GroupY => s(y, 1),
            Source::GroupZ => k(0),
            _ => {
                let kept = program.early(1)?;
                program.input(source, 0, s(kept, 1));
                lowest = lowest.min(kept);
                s(kept, 1)
            }
        };
        place.push(mov(s(r, 1), from));
    }
    if lowest < DispatchRow::WORDS as u16 {
        return Err(Refused::Stage("no scalar register is free past a row"));
    }
    let find = vec![
        two(LSHL, row, s(row, 1), k(ROW_SHIFT)),
        Inst::new(Format::Smem, Code::Console(LOAD16), &[s(0, DispatchRow::WORDS as u8)], &[s(table, 2), s(row, 1)]),
        compare("s_cmp_lt_u32", s(x, 1), s(columns, 1)),
        pick(row, s(y, 1), k(u32::MAX)),
        compare("s_cmp_lt_u32", s(row, 1), s(lines, 1)),
        jump("s_cbranch_scc1", &[SCC_BIT], 2),
    ];
    let mut first = vec![block(find, vec![1, 2]), block(vec![end()], vec![])];
    if !place.is_empty() {
        first.push(block(place, vec![3]));
    }
    put_first(program, first);
    program.note("several dispatches in one");
    Ok(())
}

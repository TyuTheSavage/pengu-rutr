use super::*;

pub(super) const SHARES: u32 = 8;
const LANES: u32 = 32;
const GROUPS: [(u32, u32); 2] = [(256, LANES / 4), (24, LANES / SHARES)];
const SAMPLES: usize = 12;
const READ_FIRST: u16 = 2;

fn long(program: &Program<'_>) -> bool {
    let options = program.options;
    if options.wave64
        || options.workgroup_size != [8, 4, 1]
        || options.dispatch_threads
        || program.lds_bytes != 0
    {
        return false;
    }
    let mut samples = 0;
    for b in &program.blocks {
        for x in &b.insts {
            let flags = x.extra.0[1];
            match x.format {
                Format::Barrier | Format::Ds | Format::Global | Format::LdsDirect => return false,
                Format::Mubuf | Format::Mtbuf if flags & (STORE | ATOMIC) != 0 => return false,
                Format::Mimg if flags & ATOMIC != 0 => return false,
                Format::Mimg if b.depth != 0 && flags & STORE == 0 => samples += 1,
                _ => {}
            }
        }
    }
    samples >= SAMPLES
}

fn tells_lanes_apart(program: &Program<'_>) -> Result<bool, Refused> {
    let any = |name: &str, list: &[&str]| list.iter().any(|n| name.starts_with(n));
    Ok(gfx10::decode(program.code)?.iter().any(|i| {
        let name = i.name().unwrap_or_default();
        let crosses = matches!(i.fields(false), gfx10::Fields::Valu(a) if a.dpp.is_some());
        any(name, &["v_mbcnt", "v_bcnt", "s_bcnt"]) || crosses && !any(name, &["v_or_b32", "v_and_b32", "v_mov_b32", "v_min_", "v_max_"])
    }))
}

pub(super) fn cut(program: &mut Program<'_>, system: &[(Source, u16)]) -> Result<(), Refused> {
    let &[(Source::GroupX, group)] = system else { return Ok(()) };
    if !long(program) || tells_lanes_apart(program)? {
        return Ok(());
    }
    let (Ok(share), Ok(lanes), Ok(first)) = (program.early(1), program.early(1), program.early(1)) else { return Ok(()) };
    if !program.inputs.iter().any(|i| i.source == Source::GroupX) {
        program.input(Source::GroupX, 0, s(group, 1));
    }
    let vectors = program.vectors_live();
    for (c, source) in [Source::LocalX, Source::LocalY, Source::LocalZ].into_iter().enumerate() {
        if !vectors.has(c as u16) {
            program.input(source, 0, v(c as u16, 1));
        }
    }
    let mut insts = vec![
        Inst::new(Format::Vop1, Code::Console(READ_FIRST), &[s(share, 1)], &[v(2, 1)]),
        mov(s(lanes, 1), k(LANES)),
    ];
    for (below, count) in GROUPS {
        insts.push(compare("s_cmp_lt_u32", s(group, 1), k(below)));
        insts.push(pick(lanes, k(count), s(lanes, 1)));
    }
    let short = |name, to, a, b| Inst::card(Format::Vop2, name, &[v(to, 1)], &[a, b]);
    insts.push(Inst::new(Format::Sop2, Code::Console(MUL), &[s(first, 1)], &[s(share, 1), s(lanes, 1)]));
    insts.push(two(SUB, lanes, s(lanes, 1), k(LANES + 1)));
    insts.push(Inst::vop3("v_lshl_add_u32", &[v(2, 1)], &[v(1, 1), k(3), v(0, 1)]));
    insts.push(short("v_and_b32", 2, s(lanes, 1), v(2, 1)));
    insts.push(short("v_or_b32", 2, s(first, 1), v(2, 1)));
    insts.push(short("v_and_b32", 0, k(7), v(2, 1)));
    insts.push(short("v_lshrrev_b32", 1, k(3), v(2, 1)));
    if vectors.has(2) {
        insts.push(mov(v(2, 1), k(0)));
    }
    insts.push(compare("s_cmp_lt_u32", s(first, 1), k(LANES)));
    insts.push(jump("s_cbranch_scc1", &[SCC_BIT], 2));
    put_first(program, vec![block(insts, vec![1, 2]), block(vec![end()], vec![])]);
    program.shares = SHARES;
    program.note("waves cut into shares of their pixels");
    Ok(())
}

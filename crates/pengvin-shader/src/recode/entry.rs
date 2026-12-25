mod shares;

use crate::spirv::{DISPATCH_THREADS, MESH_ROW_COUNT, MESH_ROW_PREFIX, MESH_ROW_WORDS, mesh_row};

use super::scalars::{ADD, AND, BFE, LSHL, MUL, OR, SELECT, SELECT64, SUB, XOR};
use super::*;

pub(crate) mod rows;
pub mod table;
mod joined;

const SCC_BIT: Arg = Arg::Reg(SCC, 1);
const LOAD8: u16 = 3;
const VERTEX_COUNT: u32 = 12 | 9 << 16;
const PRIMITIVE_COUNT: u32 = 22 | 9 << 16;
const WAVE: u32 = 24 | 4 << 16;
const ALLOCATE: u32 = 9;

fn two(code: u16, d: u16, a: Arg, b: Arg) -> Inst {
    Inst::new(Format::Sop2, Code::Console(code), &[s(d, 1), SCC_BIT], &[a, b])
}

fn pick(d: u16, a: Arg, b: Arg) -> Inst {
    Inst::new(Format::Sop2, Code::Console(SELECT), &[s(d, 1)], &[a, b, SCC_BIT])
}

fn compare(name: &'static str, a: Arg, b: Arg) -> Inst {
    Inst::card(Format::Sopc, name, &[SCC_BIT], &[a, b])
}

fn jump(name: &'static str, args: &[Arg], to: usize) -> Inst {
    let mut x = Inst::card(Format::Sopp, name, &[], args);
    x.target = Some(to);
    x
}

fn end() -> Inst {
    Inst::card(Format::Sopp, "s_endpgm", &[], &[])
}

fn allocate() -> Inst {
    Inst::card(Format::Sopp, "s_sendmsg", &[], &[s(M0, 1)]).with([ALLOCATE, 0, 0])
}

fn block(insts: Vec<Inst>, next: Vec<usize>) -> Block {
    Block { insts, next, kind: 0, depth: 0 }
}

fn put_first(program: &mut Program<'_>, first: Vec<Block>) {
    let by = first.len();
    for b in &mut program.blocks {
        b.next.iter_mut().for_each(|n| *n += by);
        for x in &mut b.insts {
            if let Some(target) = &mut x.target {
                *target += by;
            }
        }
    }
    program.blocks.splice(0..0, first);
}

impl Program<'_> {
    fn input(&mut self, source: Source, detail: u32, to: Arg) {
        self.inputs.push(Input { source, detail, to });
    }

    fn starts_live(&self) -> live::Set {
        live::entries(&self.blocks, live::back)[0]
    }

    fn vectors_live(&self) -> live::Set {
        live::entries(&self.blocks, |set, x| live::back_vector(set, x, false))[0]
    }

    fn user_words(&mut self, first: u16, except: &[u16]) {
        let live = self.starts_live();
        let base = self.options.user_sgpr_base;
        for i in 0..u16::from(self.options.user_sgpr_count.min(32)) {
            if live.has(first + i) && !except.contains(&(first + i)) {
                self.input(Source::PushWord, base + u32::from(i), s(first + i, 1));
            }
        }
    }
}

pub(crate) fn begin(program: &mut Program<'_>) -> Result<(), Refused> {
    program.early = program.starts_live();
    match program.options.stage {
        ShaderStage::Compute => compute(program)?,
        ShaderStage::Pixel => pixel(program)?,
        ShaderStage::Mesh => mesh(program)?,
        ShaderStage::Vertex => vertex(program)?,
        _ => return Err(Refused::Stage("a stage the title does not send")),
    }
    program.mark_taken();
    Ok(())
}

fn compute(program: &mut Program<'_>) -> Result<(), Refused> {
    let rsrc2 = program.options.compute_rsrc2;
    let users = if rsrc2 != 0 { (rsrc2 >> 1 & 31) as u16 } else { program.options.user_sgpr_count.into() };
    let live = program.starts_live();
    let mut next = users;
    let mut system = vec![];
    let sources = [Source::GroupX, Source::GroupY, Source::GroupZ, Source::WaveInfo];
    for (bit, source) in sources.into_iter().enumerate() {
        if rsrc2 >> (7 + bit) & 1 != 0 {
            system.push((source, next));
            next += 1;
        }
    }
    if program.options.dispatch_rows {
        joined::begin(program, users, &system)?;
    } else {
        let except: Vec<u16> = system.iter().map(|&(_, r)| r).collect();
        program.user_words(0, &except);
        for &(source, r) in &system {
            if live.has(r) {
                program.input(source, 0, s(r, 1));
            }
        }
    }
    let vectors = program.vectors_live();
    let limited = program.options.dispatch_threads;
    let ids = [Source::LocalX, Source::LocalY, Source::LocalZ];
    for (c, source) in ids.into_iter().enumerate() {
        if vectors.has(c as u16) || limited && program.options.workgroup_size[c] > 1 {
            program.input(source, 0, v(c as u16, 1));
        }
    }
    program.vgprs = program.vgprs.max(3);
    if limited {
        part_groups(program, &system)?;
    }
    shares::cut(program, &system)
}

fn part_groups(program: &mut Program<'_>, system: &[(Source, u16)]) -> Result<(), Refused> {
    let mut insts = vec![];
    for (c, source) in [Source::GroupX, Source::GroupY, Source::GroupZ].into_iter().enumerate() {
        let size = program.options.workgroup_size[c].max(1);
        let limit = program.early(1)?;
        program.input(Source::PushWord, DISPATCH_THREADS + c as u32, s(limit, 1));
        let known = system.iter().find(|&&(s, r)| s == source && program.inputs.iter().any(|i| i.to == super::s(r, 1)));
        let group = match known {
            Some(&(_, r)) => r,
            None => {
                let r = program.early(1)?;
                program.input(source, 0, s(r, 1));
                r
            }
        };
        let done = program.early(1)?;
        insts.push(Inst::new(Format::Sop2, Code::Console(MUL), &[s(done, 1)], &[s(group, 1), k(size)]));
        insts.push(two(SUB, limit, s(limit, 1), s(done, 1)));
        let id = if size > 1 { v(c as u16, 1) } else { k(0) };
        let mask = program.exec();
        if size > 1 {
            insts.push(Inst::new(Format::Vopc, Code::Console(0xd4), &[mask], &[s(limit, 1), id]));
        }
    }
    let body = 2;
    insts.push(jump("s_cbranch_execz", &[program.exec()], 1));
    let first = vec![block(insts, vec![body, 1]), block(vec![end()], vec![])];
    put_first(program, first);
    program.blocks[0].insts.last_mut().expect("the branch just made").code = Code::Card("s_cbranch_execnz");
    program.blocks[0].insts.last_mut().expect("the branch just made").target = Some(body);
    program.blocks[0].next = vec![1, body];
    program.note("groups cut to their threads");
    Ok(())
}

fn moved(x: &Inst, mut held: Vec<Option<u16>>) -> Vec<Option<u16>> {
    let copies = x.is(Format::Sop1, 3) || x.is(Format::Sop1, 4) || x.named("s_mov_b32") || x.named("s_mov_b64");
    let from: Vec<Option<u16>> = x.args.first().filter(|_| copies).map_or(vec![], |a| a.sgprs().map(|r| held[usize::from(r)]).collect());
    for d in &x.defs {
        for (j, r) in d.sgprs().enumerate() {
            held[usize::from(r)] = from.get(j).copied().flatten();
        }
    }
    held
}

fn primitive_mask(program: &Program<'_>) -> Result<u16, Refused> {
    let start: Vec<Option<u16>> = (0..V0).map(|r| (r < M0).then_some(r)).collect();
    let both = |a: Vec<Option<u16>>, b: Vec<Option<u16>>| a.into_iter().zip(b).map(|(a, b)| if a == b { a } else { None }).collect();
    let entries = interpolation::forward(&program.blocks, start, moved, both);
    let mut found = None;
    for (b, held) in program.blocks.iter().zip(entries) {
        let Some(mut held) = held else { continue };
        for x in &b.insts {
            if interpolation::wanted(x).is_some() {
                let from = held[usize::from(M0)];
                if from.is_none() || found.is_some() && from != found {
                    return refuse(x.at, "an attribute read through an unknown place");
                }
                found = from;
            }
            held = moved(x, held);
        }
    }
    Ok(found.unwrap_or(program.options.user_sgpr_count.into()))
}

fn pixel(program: &mut Program<'_>) -> Result<(), Refused> {
    let users = primitive_mask(program)?;
    if users != u16::from(program.options.user_sgpr_count) {
        program.note("the place of the attributes taken from the code");
    }
    let row = program.options.row_param.is_some();
    if !row {
        program.user_words(0, &[users]);
    }
    program.input(Source::PrimitiveMask, 0, s(users, 1));
    let mut first = vec![];
    let mut enabled = program.options.ps_input_addr;
    let count = [2, 2, 2, 3, 2, 2, 2].into_iter().enumerate().map(|(i, n)| if enabled >> i & 1 != 0 { n } else { 0 }).sum::<u16>()
        + (enabled >> 7 & 0x1ff).count_ones() as u16;
    if enabled & 0x7f == 0 && program.card != Card::Rdna2 {
        enabled |= 2;
        let exec = program.exec();
        let save = s(program.early(program.lanes().into())?, program.lanes());
        let whole = Code::Console(if program.wave64() { 10 } else { 9 });
        first.extend([mov(save, exec), Inst::new(Format::Sop1, whole, &[exec, SCC_BIT], &[exec])]);
        first.extend((0..count).map(|r| mov(v(r, 1), v(r + 2, 1))));
        first.push(mov(exec, save));
        program.vgprs = program.vgprs.max(count + 2);
    }
    program.vgprs = program.vgprs.max(count);
    program.input(Source::PixelInputs, enabled, Arg::None);
    if row {
        return rows::pixel(program, users, count, first);
    }
    program.blocks[0].insts.splice(0..0, first);
    Ok(())
}

const FIRST_USER: u16 = 8;
const GROUP_VERTEX: u16 = 5;
const MESH_INFO: u16 = 3;
/// Words read before a row's own. A load is of eight words, and of the last row's no more than its own are left before the end of
/// the push constants, where the driver's memory can end as well.
const ROW_LEAD: u16 = 8 - (MESH_ROW_WORDS.end - MESH_ROW_WORDS.start) as u16;

const fn row_start(row: u32) -> u32 {
    4 * (mesh_row(row).start as u32 - ROW_LEAD as u32)
}

fn mesh(program: &mut Program<'_>) -> Result<(), Refused> {
    let options = program.options;
    if options.ngg_es_verts == 0 {
        return Err(Refused::Stage("a mesh the console does not launch as primitives"));
    }
    program.vgprs = program.vgprs.max(GROUP_VERTEX + 4);
    if program.card == Card::Rdna2 {
        if options.mesh_rows {
            return Err(Refused::Stage("several meshes in one draw on this card"));
        }
        program.user_words(FIRST_USER, &[]);
        program.input(Source::MergedWave, 0, s(MESH_INFO, 1));
        program.input(Source::VertexIndex, 0, v(GROUP_VERTEX, 1));
        let first = group_index_everywhere(program)?;
        program.blocks[0].insts.splice(0..0, first);
        return Ok(());
    }
    if options.mesh_table {
        return table::mesh(program);
    }
    let wave = program.early(1)?;
    let group = program.early(4)?;
    program.input(Source::WaveId, 0, s(wave, 1));
    let sources = [Source::GroupX, Source::GroupY, Source::GroupZ, Source::GroupsX, Source::GroupsY];
    let [x, y, z, nx, ny] = [group, group + 1, group + 2, group + 3, program.early(1)?];
    for (source, r) in sources.into_iter().zip([x, y, z, nx, ny]) {
        program.input(source, 0, s(r, 1));
    }
    let product = |d: u16, a: u16, b: Arg| Inst::new(Format::Sop2, Code::Console(MUL), &[s(d, 1)], &[s(a, 1), b]);
    let mut insts = vec![
        product(z, z, s(ny, 1)),
        two(ADD, y, s(y, 1), s(z, 1)),
        product(y, y, s(nx, 1)),
        two(ADD, x, s(x, 1), s(y, 1)),
    ];
    let info = two(LSHL, MESH_INFO, s(wave, 1), k(24));
    if !options.mesh_rows {
        program.user_words(FIRST_USER, &[]);
        insts.push(product(x, x, k(options.ngg_es_verts)));
        insts.push(info);
        insts.push(mov(v(GROUP_VERTEX, 1), s(x, 1)));
        program.blocks[0].insts.splice(0..0, insts);
        return Ok(());
    }
    let live = program.starts_live();
    let rows: Vec<u16> = MESH_ROW_WORDS.map(|w| FIRST_USER + w as u16).filter(|&r| live.has(r)).collect();
    program.user_words(FIRST_USER, &rows);
    let push = program.early(2)?;
    let list = program.early(2)?;
    let ends = program.early(8)?;
    let [base, row] = [program.early(1)?, program.early(1)?];
    program.input(Source::PushAddress, 0, s(push, 2));
    for (i, word) in MESH_ROW_PREFIX.enumerate() {
        program.input(Source::PushWord, word as u32, s(list + i as u16, 1));
    }
    let load = |code: u16, to: Arg, from: Arg, offset: Arg| Inst::new(Format::Smem, Code::Console(code), &[to], &[from, offset]);
    let last = MESH_ROW_COUNT - 1;
    insts.push(load(LOAD8, s(ends, 8), s(list, 2), k(0)));
    insts.push(compare("s_cmp_lt_u32", s(x, 1), s(ends + last as u16, 1)));
    insts.push(jump("s_cbranch_scc1", &[SCC_BIT], 4));
    let empty = vec![compare("s_cmp_eq_u32", s(wave, 1), k(0)), jump("s_cbranch_scc0", &[SCC_BIT], 3)];
    let nothing = vec![mov(s(M0, 1), k(0)), allocate()];
    let mut choose = vec![mov(s(base, 1), k(0)), mov(s(row, 1), k(row_start(0)))];
    for j in 0..last {
        choose.push(compare("s_cmp_ge_u32", s(x, 1), s(ends + j as u16, 1)));
        choose.push(pick(row, k(row_start(j + 1)), s(row, 1)));
        choose.push(pick(base, s(ends + j as u16, 1), s(base, 1)));
    }
    choose.push(two(SUB, x, s(x, 1), s(base, 1)));
    choose.push(product(x, x, k(options.ngg_es_verts)));
    choose.push(load(LOAD8, s(ends, 8), s(push, 2), s(row, 1)));
    for &r in &rows {
        let word = r - FIRST_USER - MESH_ROW_WORDS.start as u16 + ROW_LEAD;
        choose.push(mov(s(r, 1), s(ends + word, 1)));
    }
    choose.push(info);
    choose.push(mov(v(GROUP_VERTEX, 1), s(x, 1)));
    let first = vec![
        block(insts, vec![1, 4]),
        block(empty, vec![2, 3]),
        block(nothing, vec![3]),
        block(vec![end()], vec![]),
        block(choose, vec![5]),
    ];
    put_first(program, first);
    program.note("several meshes in one draw");
    Ok(())
}

fn group_index_everywhere(program: &mut Program<'_>) -> Result<Vec<Inst>, Refused> {
    let options = program.options;
    let [exec, index] = [program.exec(), v(GROUP_VERTEX, 1)];
    let lanes = program.lanes();
    let constant = |value: u64| Arg::Value(value, 4 * lanes);
    let all = constant(if program.wave64() { u64::MAX } else { u32::MAX.into() });
    let saved = s(program.early(lanes.into())?, lanes);
    let temporary = program.early(1)?;
    let mut insts = vec![mov(saved, exec), mov(exec, all)];
    let threads = options.workgroup_size.iter().product::<u32>().max(options.mesh_max_vertices).max(options.mesh_max_primitives);
    if threads > 32 * u32::from(lanes) {
        let zero = v(program.use_scratch(27, 1), 1);
        let at = program.lds_bytes.next_multiple_of(4);
        program.lds_bytes = at + 4;
        let first_lane = if program.wave64() { SELECT64 } else { SELECT };
        insts.extend([
            mov(zero, k(0)),
            two(BFE, temporary, s(MESH_INFO, 1), k(WAVE)),
            Inst::new(Format::Sop2, Code::Console(first_lane), &[exec], &[constant(0), constant(1), SCC_BIT]),
            Inst::card(Format::Ds, "ds_write_b32", &[], &[zero, index]).with([at, 0, 0]),
            Inst::card(Format::Barrier, "barrier", &[], &[]),
            mov(exec, all),
            Inst::card(Format::Ds, "ds_read_b32", &[index], &[zero]).with([at, 0, 0]),
        ]);
    } else {
        insts.push(Inst::vop3("v_readfirstlane_b32", &[s(temporary, 1)], &[index]));
        insts.push(mov(index, s(temporary, 1)));
    }
    if options.ngg_es_verts > 1 {
        let place = [index, k(options.ngg_es_verts)];
        let scale = Inst::new(Format::Vop3, Code::Console(0x169), &place[..1], &place);
        insts.push(Inst { e64: true, ..scale });
    }
    insts.push(mov(exec, saved));
    program.note("group index given to every lane");
    Ok(insts)
}

pub(crate) fn lanes_below(program: &Program<'_>, count: u16) -> Vec<Inst> {
    let exec = program.exec();
    let wide = program.wave64();
    let (mask, pick, bit) = if wide { (scalars::BFM64, SELECT64, 6) } else { (scalars::BFM, SELECT, 5) };
    let ones = if wide { Arg::Value(u64::MAX, 8) } else { k(u32::MAX) };
    vec![
        Inst::new(Format::Sop2, Code::Console(mask), &[exec], &[s(count, 1), k(0)]),
        compare("s_bitcmp1_b32", s(count, 1), k(bit)),
        Inst::new(Format::Sop2, Code::Console(pick), &[exec], &[ones, exec, SCC_BIT]),
    ]
}

fn vertex(program: &mut Program<'_>) -> Result<(), Refused> {
    const BASE_VERTEX: u16 = 2;
    const BASE_INSTANCE: u16 = 3;
    let live = program.starts_live();
    program.user_words(0, &[BASE_VERTEX, BASE_INSTANCE]);
    for (r, source) in [(BASE_VERTEX, Source::BaseVertex), (BASE_INSTANCE, Source::BaseInstance)] {
        if live.has(r) {
            program.input(source, 0, s(r, 1));
        }
    }
    let vectors = program.vectors_live();
    program.vgprs = program.vgprs.max(4);
    for (r, source) in [(0, Source::VertexIndex), (3, Source::InstanceIndex)] {
        if vectors.has(r) {
            program.input(source, 0, v(r, 1));
        }
    }
    let wave = program.early(1)?;
    let group = program.early(1)?;
    let count = program.early(1)?;
    let primitives = program.early(1)?;
    let kept = program.keep(1)?;
    program.input(Source::MergedWave, 0, s(wave, 1));
    program.input(Source::GroupInfo, 0, s(group, 1));
    let primitive = program.use_scratch(24, 1);
    program.input(Source::Primitive, 0, v(primitive, 1));
    let enter = vec![
        two(BFE, count, s(wave, 1), k(WAVE)),
        jump("s_cbranch_scc1", &[SCC_BIT], 2),
    ];
    let reserve = vec![
        two(BFE, count, s(group, 1), k(PRIMITIVE_COUNT)),
        two(LSHL, count, s(count, 1), k(12)),
        two(BFE, group, s(group, 1), k(VERTEX_COUNT)),
        two(OR, M0, s(count, 1), s(group, 1)),
        allocate(),
    ];
    let mut start = vec![
        two(BFE, primitives, s(wave, 1), k(8 | 8 << 16)),
        two(AND, count, s(wave, 1), k(0xff)),
    ];
    start.extend(kept.put(primitives, 1));
    start.extend(lanes_below(program, count));
    let first = vec![block(enter, vec![1, 2]), block(reserve, vec![2]), block(start, vec![3])];
    put_first(program, first);
    let last = program.blocks.len();
    for b in &mut program.blocks {
        if b.insts.last().is_some_and(Inst::ends) {
            b.insts.pop();
            b.insts.push(jump("s_branch", &[], last));
            b.next = vec![last];
        }
    }
    let skip = jump("s_cbranch_execz", &[program.exec()], last);
    program.blocks[2].insts.push(skip);
    program.blocks[2].next.push(last);
    let primitives = if let Kept::Scalar(r) = kept { r } else { 0 };
    let mut close = kept.get(primitives, 1);
    close.extend(lanes_below(program, primitives));
    close.push(jump("s_cbranch_execz", &[program.exec()], last + 2));
    let export = Inst::card(Format::Export, "exp", &[], &[v(primitive, 1), Arg::None, Arg::None, Arg::None])
        .with([1 | 20 << 4 | 1 << 12 | exports::PACKED, 0, 0]);
    program.blocks.push(block(close, vec![last + 1, last + 2]));
    program.blocks.push(block(vec![export], vec![last + 2]));
    program.blocks.push(block(vec![end()], vec![]));
    Ok(())
}

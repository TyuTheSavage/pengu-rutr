use super::live::Set;
use super::*;
use crate::native::PS_INPUT_FLAT;

const PREHEADER: u32 = 1 << 2;
const HEADER: u32 = 1 << 3 | 1 << 5;
const EXIT: u32 = 1 << 4;

const LOAD16: u16 = 4;
const ROUND_MODE: u16 = 0x24;
const DENORMAL_MODE: u16 = 0x25;
const SET_REGISTERS: std::ops::RangeInclusive<u16> = 0x13..=0x15;
const FIRST_LANE: u16 = 2;
const LANES_EQUAL: u16 = 0xd2;
const FIRST_CORNER: u32 = 2;
const PLAIN_ATTRIBUTE: u16 = 2;
const MOST_ATTRIBUTES: usize = 32;

const NO_TARGET: u32 = 9;
const POSITION: u32 = 12;
const PARAMETERS: std::ops::Range<u32> = 32..64;

const MOST_VECTORS: u16 = 256 - 24;
const MESH_ROW: u16 = 23;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Row {
    pub index: u8,
    pub control: u32,
    pub narrows: bool,
}

fn target(x: &Inst) -> u32 {
    x.extra.0[0] >> 4 & 0x3f
}

fn exports(x: &Inst) -> bool {
    x.format == Format::Export
}

fn colors(x: &Inst) -> bool {
    exports(x) && target(x) != NO_TARGET
}

fn same_empty_exit(a: &[Inst], b: &[Inst]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| {
        a.ends() && b.ends() || exports(a) && exports(b) && a.extra.0 == b.extra.0
    })
}

pub fn free_parameter(code: &[u8]) -> Option<u8> {
    let decoded = gfx10::decode(code).ok()?;
    let mut count = 0;
    for i in &decoded {
        if let gfx10::Fields::Exp { target, .. } = i.fields(true)
            && PARAMETERS.contains(&u32::from(target))
        {
            count = count.max(target - PARAMETERS.start as u8 + 1);
        }
    }
    (usize::from(count) < MOST_ATTRIBUTES).then_some(count)
}

pub(super) fn held(program: &mut Program<'_>) -> Option<Arg> {
    program.options.row_param.map(|_| v(program.use_scratch(MESH_ROW, 1), 1))
}

pub(super) fn carry(program: &mut Program<'_>, held: Option<Arg>) -> Result<(), Refused> {
    let (Some(param), Some(held)) = (program.options.row_param, held) else { return Ok(()) };
    let parameter = |x: &Inst| exports(x) && PARAMETERS.contains(&target(x));
    let position = |x: &Inst| exports(x) && target(x) == POSITION;
    let own = program.blocks.iter().flat_map(|b| &b.insts).any(parameter);
    let mut placed = false;
    for b in &mut program.blocks {
        let Some(at) = b.insts.iter().position(|x| if own { parameter(x) } else { position(x) }) else { continue };
        let flags = 1 | (PARAMETERS.start + u32::from(param)) << 4;
        let x = Inst::card(Format::Export, "exp", &[], &[held, Arg::None, Arg::None, Arg::None]).with([flags, 0, 0]);
        let near = b.insts[at].at;
        b.insts.insert(at, x.at(near));
        placed = true;
    }
    if !placed {
        return Err(Refused::Stage("a mesh without vertices"));
    }
    program.note("a mesh's row given to its pixels");
    Ok(())
}

#[derive(Clone, PartialEq)]
struct Lanes {
    inside: Set,
    here: bool,
}

impl Lanes {
    fn has(&self, a: &Arg) -> bool {
        match *a {
            Arg::Reg(r, _) if r == EXEC || r == EXEC + 1 => self.here,
            Arg::Reg(r, n) if r < V0 => (r..r + u16::from(n)).all(|r| self.inside.has(r)),
            Arg::Value(0, _) => true,
            _ => false,
        }
    }

    fn step(mut self, x: &Inst) -> Self {
        let has = |i: usize| x.args.get(i).is_some_and(|a| self.has(a));
        let (saved, run) = match (x.format, x.code) {
            _ if scalars::is_move(x) => (has(0), has(0)),
            (Format::Vopc, _) => (self.here, self.here),
            (Format::Sop2, Code::Console(14 | 15)) => (has(0) || has(1), has(0) || has(1)),
            (Format::Sop2, Code::Console(10 | 11 | 16..=19)) => (has(0) && has(1), has(0) && has(1)),
            (Format::Sop2, Code::Console(20 | 21)) | (Format::Sop1, Code::Console(9 | 10)) => (has(0), has(0)),
            (Format::Sop1, Code::Console(0x24 | 0x37 | 0x39 | 0x3c | 0x44 | 0x46)) => (self.here, self.here),
            (Format::Sop1, Code::Console(0x25 | 0x26 | 0x3d | 0x3e)) => (self.here, self.here && has(0)),
            (Format::Sop1, Code::Console(0x27 | 0x3f)) => (self.here, has(0)),
            _ => (false, false),
        };
        for r in x.defs.iter().flat_map(Arg::sgprs) {
            if r == EXEC || r == EXEC + 1 {
                self.here = run;
            } else if saved {
                self.inside.put(r);
            } else {
                self.inside.cut(r);
            }
        }
        self
    }
}

fn leaves_its_quads(program: &Program<'_>) -> bool {
    let insts = || program.blocks.iter().flat_map(|b| &b.insts);
    if insts().any(|x| x.is(Format::Vop3, WRITE_LANE)) {
        return true;
    }
    let start = Lanes { inside: Set::default(), here: true };
    let meet = |a: Lanes, b: Lanes| {
        let mut inside = a.inside;
        inside.meet(&b.inside);
        Lanes { inside, here: a.here && b.here }
    };
    let entries = interpolation::forward(&program.blocks, start, |x, lanes| lanes.step(x), meet);
    program.blocks.iter().zip(entries).any(|(b, lanes)| {
        let Some(mut lanes) = lanes else { return false };
        b.insts.iter().any(|x| {
            lanes = lanes.clone().step(x);
            !lanes.here
        })
    })
}

struct Place {
    kept: Kept,
    home: u16,
    count: u8,
}

impl Place {
    fn new(program: &mut Program<'_>, count: u8) -> Result<Self, Refused> {
        let kept = program.keep(count)?;
        let home = match kept {
            Kept::Scalar(r) => r,
            Kept::Lanes(..) => program.early(count.into())?,
            Kept::Away(_) => return Err(Refused::Stage("too many values to keep between rows")),
        };
        Ok(Self { kept, home, count })
    }

    fn reg(&self) -> Arg {
        s(self.home, self.count)
    }

    fn get(&self) -> Vec<Inst> {
        self.kept.get(self.home, self.count)
    }

    fn put(&self) -> Vec<Inst> {
        self.kept.put(self.home, self.count)
    }
}

pub(super) fn pixel(program: &mut Program<'_>, mask: u16, count: u16, first: Vec<Inst>) -> Result<(), Refused> {
    let options = program.options;
    let off = |why| Err(Refused::Stage(why));
    let Some(param) = options.row_param else { return off("a pixel program not told where its row is") };
    if program.card == Card::Rdna2 || options.ps_dual_source {
        return off("rows of pixels in this form");
    }
    let given: Vec<u16> = table::WORDS.map(|w| w as u16).collect();
    let live = program.starts_live();
    if (0..SGPRS).any(|r| live.has(r) && r != mask && !given.contains(&r)) {
        return off("a user word a table does not give");
    }
    let insts = || program.blocks.iter().flat_map(|b| &b.insts);
    let modes = insts().any(|x| x.format == Format::Sopp && matches!(x.code, Code::Console(ROUND_MODE | DENORMAL_MODE)));
    if insts().any(|x| x.format == Format::Sopk && matches!(x.code, Code::Console(c) if SET_REGISTERS.contains(&c))) {
        return off("a mode set through its register");
    }
    if program.blocks.iter().filter(|b| b.insts.iter().any(colors)).count() > 1 {
        return off("colors that leave in several places");
    }
    let only_empty = !insts().any(colors);
    let narrows = insts().any(|x| x.writes(EXEC) || x.writes(EXEC + 1));
    let attributes = insts().filter_map(interpolation::wanted).map(|(index, _)| usize::from(index) + 1).max().unwrap_or(0);
    if attributes >= MOST_ATTRIBUTES {
        return off("no attribute is free for the row");
    }
    let wide = leaves_its_quads(program);
    let vectors = program.vectors_live();
    let starts: Vec<u16> = (0..count).filter(|&r| wide && vectors.has(r)).collect();

    given.iter().for_each(|&r| program.early.put(r));
    program.early.put(mask);
    let lanes = program.lanes();
    let exec = program.exec();
    let left = Place::new(program, lanes)?;
    let done = Place::new(program, lanes)?;
    let rows = Place::new(program, 2)?;
    let place = Place::new(program, 1)?;
    let row = program.early(1)?;
    let mine = s(program.early(lanes.into())?, lanes);
    for q in 0..2 {
        program.input(Source::PushWord, table::ROWS_ADDRESS as u32 + u32::from(q), s(rows.home + q, 1));
    }

    let mut next = program.vgprs.max(program.scratch);
    let mut vector = || {
        next += 1;
        v(next - 1, 1)
    };
    let own = vector();
    let saved: Vec<(Arg, Arg)> = starts.iter().map(|&r| (v(r, 1), vector())).collect();
    let whole = Inst::new(Format::Sop1, Code::Console(if lanes == 2 { 10 } else { 9 }), &[exec, SCC_BIT], &[exec]);
    let masks = |narrow: u16, d: Arg, a: Arg, b: Arg| {
        Inst::new(Format::Sop2, Code::Console(narrow + u16::from(lanes == 2)), &[d, SCC_BIT], &[a, b])
    };

    let mut start = first;
    start.extend(rows.put());
    start.push(mov(place.reg(), s(mask, 1)));
    start.extend(place.put());
    start.push(mov(s(M0, 1), s(mask, 1)));
    let attribute = [k(FIRST_CORNER), Arg::Attribute(attributes as u8, 0, false)];
    start.push(Inst::new(Format::Vintrp, Code::Console(PLAIN_ATTRIBUTE), &[own], &attribute));
    start.push(mov(left.reg(), exec));
    start.extend(left.put());
    if !saved.is_empty() {
        start.push(mov(mine, exec));
        start.push(whole.clone());
        start.extend(saved.iter().map(|&(r, to)| mov(to, r)));
        start.push(mov(exec, mine));
    }
    start.push(mov(done.reg(), Arg::Value(0, 4 * lanes)));
    start.extend(done.put());

    let mut head = vec![
        Inst::new(Format::Vop1, Code::Console(FIRST_LANE), &[s(row, 1)], &[own]),
        Inst::new(Format::Vopc, Code::Console(LANES_EQUAL), &[exec], &[s(row, 1), own]),
    ];
    head.extend(rows.get());
    head.push(Inst::new(Format::Smem, Code::Console(LOAD16), &[s(given[0], 16)], &[rows.reg(), s(row, 1)]));
    head.extend(left.get());
    head.push(masks(scalars::ANDN, left.reg(), left.reg(), exec));
    head.extend(left.put());
    if !saved.is_empty() {
        head.push(mov(mine, exec));
        head.push(whole);
        head.extend(saved.iter().map(|&(r, from)| mov(r, from)));
        head.push(mov(exec, mine));
    }
    head.extend(place.get());
    head.push(mov(s(mask, 1), place.reg()));
    if modes {
        let mode = u32::from(options.float_mode);
        for (code, value) in [(ROUND_MODE, mode & 15), (DENORMAL_MODE, mode >> 4 & 15)] {
            head.push(Inst::new(Format::Sopp, Code::Console(code), &[], &[]).with([value, 0, 0]));
        }
    }

    const FRONT: usize = 2;
    let body = program.blocks.len();
    let [join, latch, exit, nothing] = [0, 1, 2, 3].map(|i| FRONT + body + i);
    let mut ends = vec![];
    let mut empty: Option<Vec<Inst>> = None;
    put_first(
        program,
        vec![
            Block { insts: start, next: vec![1], kind: PREHEADER, depth: 0 },
            Block { insts: head, next: vec![2], kind: HEADER, depth: 1 },
        ],
    );
    for b in FRONT..FRONT + body {
        let block = &mut program.blocks[b];
        block.depth += 1;
        if !block.insts.last().is_some_and(Inst::ends) {
            if block.insts.iter().any(exports) {
                return off("colors that leave before the end");
            }
            continue;
        }
        let at = block.insts.iter().position(exports).unwrap_or(block.insts.len() - 1);
        let tail = block.insts.split_off(at);
        let leaves = only_empty || tail.iter().any(colors);
        if only_empty && !ends.is_empty() {
            if !same_empty_exit(&ends, &tail) {
                return off("different empty pixel exits");
            }
        } else if leaves {
            for x in tail {
                if exports(&x) || x.ends() {
                    ends.push(x);
                    continue;
                }
                let changes = |a: &Arg| a.vgprs().any(|r| x.defs.iter().any(|d| d.vgprs().contains(&r)));
                if x.writes(EXEC) || x.writes(EXEC + 1) || ends.iter().flat_map(|x: &Inst| &x.args).any(changes) {
                    return off("work after the first color leaves");
                }
                block.insts.push(x);
            }
        } else {
            if tail.iter().any(|x| !exports(x) && !x.ends()) || empty.as_deref().is_some_and(|prev| !same_empty_exit(prev, &tail)) {
                return off("different empty pixel exits");
            }
            empty = Some(tail);
        }
        let to = if leaves { join } else { latch };
        block.next = vec![to];
        if to != b + 1 {
            block.insts.push(jump("s_branch", &[], to));
        }
    }

    let mut gather = vec![];
    if wide {
        let mut kept: Vec<(u16, Arg)> = vec![];
        for a in ends.iter_mut().flat_map(|x| &mut x.args) {
            let Some(r) = a.vgpr() else { continue };
            if a.dwords() != 1 {
                return off("a color of several registers");
            }
            let to = kept.iter().find(|k| k.0 == r).map(|k| k.1).unwrap_or_else(|| {
                kept.push((r, vector()));
                kept[kept.len() - 1].1
            });
            *a = to;
        }
        gather.extend(kept.iter().map(|&(r, to)| mov(to, v(r, 1))));
    }
    if next > MOST_VECTORS {
        return off("no vector register is free between rows");
    }
    program.scratch = next;
    program.vgprs = next;
    gather.extend(done.get());
    gather.push(masks(scalars::OR, done.reg(), done.reg(), exec));
    gather.extend(done.put());
    let mut again = left.get();
    again.push(mov(exec, left.reg()));
    again.push(jump("s_cbranch_execnz", &[exec], 1));
    let mut finish = done.get();
    finish.push(mov(exec, done.reg()));
    program.blocks.push(Block { insts: gather, next: vec![latch], kind: 0, depth: 1 });
    program.blocks.push(Block { insts: again, next: vec![exit, 1], kind: 0, depth: 1 });
    match empty {
        Some(empty) => {
            finish.push(jump("s_cbranch_execnz", &[exec], nothing + 1));
            program.blocks.push(Block { insts: finish, next: vec![nothing, nothing + 1], kind: EXIT, depth: 0 });
            program.blocks.push(block(empty, vec![]));
            program.blocks.push(block(ends, vec![]));
        }
        None => {
            finish.extend(ends);
            program.blocks.push(Block { insts: finish, next: vec![], kind: EXIT, depth: 0 });
        }
    }
    program.row = Some(Row { index: attributes as u8, control: PS_INPUT_FLAT | u32::from(param), narrows });
    program.note("a pixel program run for each row of its wave");
    if wide {
        program.note("values kept from the other rows' lanes");
    }
    Ok(())
}

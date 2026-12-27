use std::collections::{HashMap, HashSet};

use super::cfg::{Cfg, CfgPlan, Cond, Region, Terminator};
use super::execflow::{LaneReg, const_lane};
use crate::gfx10::effects::{self, Effects};
use crate::gfx10::{Dpp, Encoding, Fields, Instruction, NULL, Operand};

const SMALL: usize = 5;
const EXEC: usize = 126;
const VCC: usize = 106;
const SLOTS: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum Form {
    #[default]
    Word,
    Lane,
    Free,
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct MaskOp {
    pub form: [Form; 2],
    pub lane: [bool; 2],
    pub word: [bool; 2],
    pub scc: bool,
}

#[derive(Default)]
pub(super) struct MaskViews {
    ops: HashMap<usize, MaskOp>,
    rebuilt: HashMap<usize, Vec<u8>>,
    tests_lanes: Vec<bool>,
    at_start: Vec<u8>,
    splits: HashMap<usize, Split>,
    flat: HashMap<usize, usize>,
    tests: HashSet<usize>,
    lines: Vec<Vec<Line>>,
    forms: Vec<Vec<[Form; 2]>>,
    lane_in: Vec<Set>,
    slots: Vec<(u8, u8)>,
}

pub(super) struct LaneUse<'a> {
    pub dst: Option<usize>,
    pub args: [Option<Bit>; 2],
    pub logic: &'a str,
    pub step: bool,
    pub form: Form,
    pub whole: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Bit {
    Is(usize),
    Clear,
    Set,
    Any,
}

#[derive(Clone, Debug)]
pub(super) struct Split {
    pub test: usize,
    pub exit: usize,
    pub fixes: Vec<(usize, Bit)>,
}

impl MaskViews {
    pub(super) fn split(&self, block: usize) -> Option<&Split> {
        self.splits.get(&block)
    }

    pub(super) fn flat(&self, block: usize) -> Option<usize> {
        self.flat.get(&block).copied()
    }

    pub(super) fn lanes_stand_alone(&self, cfg: &Cfg, uniform_reads: &HashSet<usize>, lane_regs: &HashMap<u8, LaneReg>) -> bool {
        let mut votes = vec![None; cfg.blocks.len()];
        votes[0] = Some(false);
        let mut work = vec![0];
        while let Some(b) = work.pop() {
            let Some(mut vote) = votes[b] else { continue };
            for (at, inst) in cfg.blocks[b].insts.iter().enumerate() {
                let line = &self.lines[b][at];
                if line.scc_read && vote && self.op(inst.offset).is_none_or(|op| op.lane != [false; 2] || op.word != [false; 2] || op.scc) {
                    return false;
                }
                if line.scc_write {
                    vote = line.op.as_ref().is_some_and(|op| op.sets_scc) && self.forms[b][at][0] == Form::Lane;
                }
            }
            let decided = self.splits.contains_key(&b) || self.flat.contains_key(&b);
            if self.tests.contains(&b) && !decided {
                return false;
            }
            if let Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc0" | "s_cbranch_scc1"), .. } = cfg.blocks[b].term
                && vote && !decided
            {
                return false;
            }
            for next in cfg.successors(b) {
                if votes[next].is_none_or(|old| vote && !old) {
                    votes[next] = Some(vote);
                    work.push(next);
                }
            }
        }
        cfg.blocks.iter().all(|block| {
            votes[block.id].is_none() || block.insts.iter().enumerate().all(|(at, inst)| {
                self.lane_alone(block.id, at, inst, uniform_reads, lane_regs)
            })
        })
    }

    fn lane_alone(
        &self,
        block: usize,
        at: usize,
        inst: &Instruction,
        uniform_reads: &HashSet<usize>,
        lane_regs: &HashMap<u8, LaneReg>,
    ) -> bool {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(true);
        let line = &self.lines[block][at];
        if line.exec_word || line.writes.contains(&EXEC) && line.op.is_none() && !name.starts_with("v_cmpx_") {
            return false;
        }
        if let Some(op) = self.op(inst.offset) {
            let forms = self.forms[block][at];
            let whole = line.op.iter().any(|made| (0..made.parts).any(|part| {
                op.word[part] && forms[part] == Form::Lane
                    || forms[part] == Form::Word && (made.dst[part] == Some(EXEC) || made.src[part].contains(&EXEC))
            }));
            if whole {
                return false;
            }
        }
        match &fields {
            Fields::Ds { gds: true, .. } => return false,
            Fields::Valu(v) => {
                if let Some(dpp @ Dpp::Row { ctrl, row_mask, .. }) = v.dpp
                    && (dpp.wave_step().is_some() || matches!(ctrl, 0x142 | 0x143) || row_mask & 3 != row_mask >> 2)
                {
                    return false;
                }
                let spilled = |reg: Option<&Operand>, lane: Option<&Operand>| {
                    matches!(reg, Some(Operand::Vector { reg, .. }) if lane_regs.get(reg).is_some_and(|r| r.pure))
                        && lane.is_some_and(|lane| const_lane(lane, true).is_some())
                };
                match name {
                    "v_readfirstlane_b32" => return uniform_reads.contains(&inst.offset),
                    "v_readlane_b32" => return spilled(v.src.first(), v.src.get(1)),
                    "v_writelane_b32" => return spilled(v.dst.as_ref(), v.src.get(1)),
                    _ => {}
                }
            }
            _ => {}
        }
        match name {
            "s_wqm_b64" => self.op(inst.offset).is_some(),
            _ if name.starts_with("v_mbcnt") => true,
            _ => !super::wave_plan::crosses_by_name(name),
        }
    }

    pub(super) fn slot(&self, base: usize) -> Option<(u8, u8)> {
        base.checked_sub(SLOTS).and_then(|k| self.slots.get(k)).copied()
    }

    pub(super) fn bases(&self) -> usize {
        SLOTS + self.slots.len()
    }

    pub(super) fn lane_in(&self, block: usize, base: usize) -> bool {
        self.lane_in[block].has(base)
    }

    pub(super) fn uses(&self, block: usize, at: usize, offset: usize) -> impl Iterator<Item = LaneUse<'_>> {
        let out = self.op(offset).unwrap_or_default();
        let form = self.forms[block][at];
        self.lines[block][at].op.iter().flat_map(move |op| {
            (0..op.parts).map(move |part| LaneUse {
                dst: op.dst[part],
                args: op.args[part],
                logic: op.logic,
                step: op.step.is_some(),
                form: form[part],
                whole: form[part] == Form::Lane && out.word[part] || form[part] != Form::Word && out.scc,
            })
        })
    }

    pub(super) fn lane_reads(&self, block: usize, at: usize) -> &[usize] {
        &self.lines[block][at].lane_reads
    }

    pub(super) fn written(&self, block: usize, at: usize) -> &[usize] {
        &self.lines[block][at].writes
    }

    pub(super) fn at_start(&self) -> &[u8] {
        &self.at_start
    }

    pub(super) fn op(&self, offset: usize) -> Option<MaskOp> {
        self.ops.get(&offset).copied()
    }

    pub(super) fn rebuilt(&self, offset: usize) -> &[u8] {
        self.rebuilt.get(&offset).map_or(&[], Vec::as_slice)
    }

    pub(super) fn tests_lanes(&self, block: usize) -> bool {
        self.tests_lanes.get(block).copied().unwrap_or(false)
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Set(Vec<u64>);

impl Set {
    fn new(len: usize) -> Self {
        Self(vec![0; len.div_ceil(64)])
    }

    fn has(&self, at: usize) -> bool {
        self.0[at / 64] >> (at % 64) & 1 != 0
    }

    fn put(&mut self, at: usize, on: bool) {
        if on {
            self.0[at / 64] |= 1 << (at % 64);
        } else {
            self.0[at / 64] &= !(1 << (at % 64));
        }
    }

    fn join(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Need {
    word: Set,
    lane: Set,
    active: Set,
    scc: bool,
}

impl Need {
    fn join(&mut self, other: &Self) {
        self.word.join(&other.word);
        self.lane.join(&other.lane);
        self.active.join(&other.active);
        self.scc |= other.scc;
    }
}

#[derive(Default, Clone)]
struct Op {
    parts: usize,
    dst: [Option<usize>; 2],
    src: [Vec<usize>; 2],
    args: [[Option<Bit>; 2]; 2],
    logic: &'static str,
    step: Option<bool>,
    odd: bool,
    each: bool,
    lanes: bool,
    reads_scc: bool,
    sets_scc: bool,
    always: bool,
}

struct Line {
    writes: Vec<usize>,
    word_reads: Vec<usize>,
    lane_reads: Vec<usize>,
    scc_read: bool,
    scc_write: bool,
    masked: bool,
    reads_exec: bool,
    narrows: bool,
    alone: bool,
    exec_word: bool,
    op: Option<Op>,
}

const MASK: u8 = 1;
const DATA: u8 = 2;
const FREE: u8 = 4;

pub(super) struct Lanes<'a> {
    pub pixel: bool,
    pub quads: bool,
    pub shared_from: u16,
    pub tree: Option<&'a Region>,
}

fn jumps(cfg: &Cfg, region: Option<&Region>) -> bool {
    match region {
        None | Some(Region::Break | Region::Continue | Region::Return | Region::Exit(_)) => true,
        Some(Region::Block(b) | Region::End(b)) => cfg.blocks[*b].insts.is_empty(),
        Some(Region::Seq(items)) => items.iter().all(|r| jumps(cfg, Some(r))),
        Some(_) => false,
    }
}

fn free_arms(cfg: &Cfg, region: &Region, found: &mut HashMap<usize, [bool; 2]>) {
    match region {
        Region::Seq(items) | Region::Dispatch(items) => items.iter().for_each(|r| free_arms(cfg, r, found)),
        Region::Loop(body) => free_arms(cfg, body, found),
        Region::If { header, then_body, else_body, .. } => {
            let arms = found.entry(*header).or_insert([true; 2]);
            arms[0] &= jumps(cfg, Some(then_body));
            arms[1] &= jumps(cfg, else_body.as_deref());
            free_arms(cfg, then_body, found);
            if let Some(body) = else_body {
                free_arms(cfg, body, found);
            }
        }
        _ => {}
    }
}

pub(super) fn analyze(cfg: &Cfg, wave64: bool, lane_regs: &HashMap<u8, LaneReg>, lanes: &Lanes<'_>) -> Option<MaskViews> {
    if cfg.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. } | Terminator::Branch { cond_op: Cond::Variant(_) | Cond::Guarded(..), .. })
            || b.insts.iter().any(|i| {
                i.name().is_none_or(|n| n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx"))
            })
    }) {
        return None;
    }
    let mut slots = HashMap::new();
    let lines: Vec<Vec<Line>> = cfg
        .blocks
        .iter()
        .map(|b| b.insts.iter().map(|i| line(i, wave64, lane_regs, &mut slots, lanes)).collect())
        .collect();
    let mut names = vec![(0, 0); slots.len()];
    for (&name, &at) in &slots {
        names[at - SLOTS] = name;
    }
    Walk { names, cfg, width: 1 + usize::from(wave64), size: SLOTS + slots.len(), lines, tree: lanes.tree, pixel: lanes.pixel }.solve()
}

pub(super) fn waves_split(cfg: &Cfg, opts: &super::ShaderOptions, uniform_reads: &HashSet<usize>) -> bool {
    if opts.vgprs != 0 && cfg.max_vgpr > opts.vgprs || cfg.uses_dynamic_vgprs || super::mem::native_buffers_allowed(opts)
        || super::wave64::has_nonuniform_barrier(cfg)
    {
        return false;
    }
    let CfgPlan::Structured(tree) = cfg.plan_with_returns() else { return false };
    let lane_regs = super::execflow::lane_regs(cfg, true);
    analyze(cfg, true, &lane_regs, &Lanes {
        pixel: false,
        quads: super::execflow::derives_from_quads(cfg),
        shared_from: 256,
        tree: Some(&tree),
    }).is_some_and(|views| views.lanes_stand_alone(cfg, uniform_reads, &lane_regs))
}

const LOGIC: [&str; 15] = [
    "mov", "not", "and", "nand", "andn2", "andn1", "or", "nor", "orn2", "orn1", "xor", "xnor", "wqm", "cselect", "cmov",
];

fn bit(op: &Operand, part: usize) -> Bit {
    match *op {
        Operand::Scalar { code: NULL, .. } | Operand::Const(128) | Operand::Literal(0) => Bit::Clear,
        Operand::Scalar { .. } => scalar(op, part).map_or(Bit::Any, Bit::Is),
        Operand::Const(193) => Bit::Set,
        Operand::Literal(u32::MAX) if part == 0 => Bit::Set,
        _ => Bit::Any,
    }
}

fn combine(op: &str, a: Bit, b: Bit) -> Bit {
    let not = |x| match x {
        Bit::Clear => Bit::Set,
        Bit::Set => Bit::Clear,
        _ => Bit::Any,
    };
    let and = |a, b| match (a, b) {
        (Bit::Clear, _) | (_, Bit::Clear) => Bit::Clear,
        (Bit::Set, x) | (x, Bit::Set) => x,
        (Bit::Is(x), Bit::Is(y)) if x == y => a,
        _ => Bit::Any,
    };
    let or = |a, b| match (a, b) {
        (Bit::Set, _) | (_, Bit::Set) => Bit::Set,
        (Bit::Clear, x) | (x, Bit::Clear) => x,
        (Bit::Is(x), Bit::Is(y)) if x == y => a,
        _ => Bit::Any,
    };
    let xor = |a, b| match (a, b) {
        (Bit::Clear, x) | (x, Bit::Clear) => x,
        (Bit::Set, x) | (x, Bit::Set) => not(x),
        (Bit::Is(x), Bit::Is(y)) if x == y => Bit::Clear,
        _ => Bit::Any,
    };
    match op {
        "mov" => a,
        "not" => not(a),
        "and" => and(a, b),
        "nand" => not(and(a, b)),
        "andn2" => and(a, not(b)),
        "andn1" => and(not(a), b),
        "or" => or(a, b),
        "nor" => not(or(a, b)),
        "orn2" => or(a, not(b)),
        "orn1" => or(not(a), b),
        "xor" => xor(a, b),
        "xnor" => not(xor(a, b)),
        "cselect" | "cmov" if a == b => a,
        _ => Bit::Any,
    }
}

fn scalar(op: &Operand, part: usize) -> Option<usize> {
    match *op {
        Operand::Scalar { code: NULL, .. } => None,
        Operand::Scalar { code, .. } => Some(usize::from(code) + part).filter(|&at| at < SLOTS),
        _ => None,
    }
}

fn plain_mask(op: &Operand, wide: bool) -> bool {
    match *op {
        Operand::Scalar { .. } | Operand::Const(128 | 193) | Operand::Literal(0) => true,
        Operand::Literal(u32::MAX) => !wide,
        _ => false,
    }
}

fn mask_op(name: &str, dst: Option<&Operand>, src: &[Operand], wave64: bool) -> Option<Op> {
    let (base, wide) = match (name.strip_suffix("_b32"), name.strip_suffix("_b64")) {
        (Some(base), _) => (base, false),
        (_, Some(base)) => (base, true),
        _ => return None,
    };
    if wave64 && !wide {
        return None;
    }
    let base = base.strip_prefix("s_")?;
    let parts = if wide && !wave64 { 2 } else { 1 };
    let dst = dst?;
    if !matches!(dst, Operand::Scalar { .. }) {
        return None;
    }
    let step = base.strip_suffix("_saveexec").map(|l| (l, true)).or_else(|| base.strip_suffix("_wrexec").map(|l| (l, false)));
    let steps = step.is_some();
    let logic = LOGIC.into_iter().find(|&l| l == step.map_or(base, |(l, _)| l))?;
    if !steps && matches!(logic, "andn1" | "orn1") || (steps || base == "wqm") && parts == 2 {
        return None;
    }
    let mut op = Op {
        parts,
        odd: src.iter().any(|s| !plain_mask(s, wide)),
        each: matches!(base, "mov" | "cselect" | "cmov"),
        lanes: steps || base == "wqm",
        reads_scc: matches!(base, "cselect" | "cmov"),
        sets_scc: !matches!(base, "mov" | "cselect" | "cmov"),
        always: steps || matches!(dst, Operand::Scalar { code: 126, .. }),
        logic,
        step: step.map(|(_, saves)| saves),
        ..Op::default()
    };
    for part in 0..parts {
        op.args[part] = [0, 1].map(|k| src.get(k).map(|s| bit(s, part)));
        if base == "cmov" {
            op.args[part][1] = scalar(dst, part).map(Bit::Is);
        }
        if steps {
            op.args[part][1] = Some(Bit::Is(EXEC));
        }
        op.dst[part] = scalar(dst, part);
        op.src[part] = src.iter().filter_map(|s| scalar(s, part)).collect();
        if base == "cmov" {
            op.src[part].extend(op.dst[part]);
        }
        if steps {
            op.src[part].push(EXEC);
        }
    }
    Some(op)
}

fn line(
    inst: &Instruction,
    wave64: bool,
    lane_regs: &HashMap<u8, LaneReg>,
    slots: &mut HashMap<(u8, u8), usize>,
    &Lanes { pixel, quads, shared_from, .. }: &Lanes<'_>,
) -> Line {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);
    let e = Effects::of(inst, &fields, wave64);
    let mut writes: Vec<usize> = e.sgpr.write.regs().filter(|&r| r != usize::from(NULL)).collect();
    if e.exec.write {
        for r in e.exec.regs.regs() {
            if !writes.contains(&r) {
                writes.push(r);
            }
        }
    }
    let mut line = Line {
        writes,
        word_reads: e.sgpr.read.minus(e.lanes.mask_only).minus(effects::Sgprs::EXEC).regs()
            .filter(|&r| r != usize::from(NULL)).collect(),
        lane_reads: e.lanes.mask.map(usize::from).into_iter().collect(),
        scc_read: e.scc.read,
        scc_write: e.scc.write,
        masked: e.exec.masked,
        reads_exec: e.sgpr.read.overlaps(effects::Sgprs::EXEC),
        narrows: e.exec.narrows,
        alone: false,
        exec_word: false,
        op: None,
    };
    let mut slot = |reg: &Operand, lane: &Operand| {
        let Operand::Vector { reg, .. } = *reg else { return None };
        lane_regs.get(&reg).filter(|r| r.pure)?;
        let next = SLOTS + slots.len();
        Some(*slots.entry((reg, const_lane(lane, wave64)?)).or_insert(next))
    };
    match &fields {
        Fields::Sop { dst, src, .. } => line.op = mask_op(name, dst.as_ref(), src, wave64),
        Fields::Valu(v) => match name {
            "v_writelane_b32" => {
                if let (Some(reg), [value, lane]) = (&v.dst, v.src.as_slice())
                    && let Some(at) = slot(reg, lane)
                {
                    line.writes.push(at);
                    if !wave64 {
                        line.op = Some(Op {
                            parts: 1,
                            dst: [Some(at), None],
                            src: [scalar(value, 0).into_iter().collect(), Vec::new()],
                            odd: !plain_mask(value, false),
                            each: true,
                            logic: "mov",
                            args: [[Some(bit(value, 0)), None], [None; 2]],
                            ..Op::default()
                        });
                    }
                }
            }
            "v_readlane_b32" => {
                if let (Some(dst), [reg, lane]) = (&v.dst, v.src.as_slice())
                    && let Some(at) = slot(reg, lane)
                {
                    if wave64 {
                        line.word_reads.push(at);
                    } else {
                        line.op = Some(Op {
                            parts: 1,
                            dst: [scalar(dst, 0), None],
                            src: [vec![at], Vec::new()],
                            each: true,
                            logic: "mov",
                            args: [[Some(Bit::Is(at)), None], [None; 2]],
                            ..Op::default()
                        });
                    }
                }
            }
            "v_readfirstlane_b32" => {}
            _ => {
                let out: Vec<usize> = if name.starts_with("v_cmpx_") {
                    vec![EXEC]
                } else {
                    let implied = (v.carry.is_none() && name.contains("_co_")).then_some(Operand::Scalar { code: VCC as u8, dwords: 2 });
                    v.dst.iter().chain(&v.carry).chain(&implied).filter_map(|o| scalar(o, 0)).collect()
                };
                if !out.is_empty() {
                    line.op = Some(Op {
                        parts: out.len().min(2),
                        dst: [out.first().copied(), out.get(1).copied()],
                        lanes: true,
                        each: true,
                        ..Op::default()
                    });
                }
            }
        },
        _ => {}
    }
    line.exec_word = line.op.is_none() && e.sgpr.read.minus(e.lanes.mask_only).overlaps(effects::Sgprs::EXEC);
    let slots = matches!(name, "v_writelane_b32" | "v_readlane_b32") && matches!(&fields, Fields::Valu(v) if {
        let reg = if name == "v_writelane_b32" { v.dst } else { v.src.first().copied() };
        matches!(reg, Some(Operand::Vector { reg, .. }) if lane_regs.get(&reg).is_some_and(|r| r.pure))
    });
    line.masked &= !slots;
    line.alone = !slots
        && (e.lanes.cross && name != "v_readfirstlane_b32"
            || e.vgpr.relative
            || e.vgpr.write.or(e.vgpr.read).regs().any(|r| u16::from(r) >= shared_from))
        || pixel && (e.lanes.quad || inst.encoding == crate::gfx10::Encoding::Exp)
        || quads && e.lanes.quad
        || e.fence != effects::Fence::default()
        || e.memory.write.has(effects::Spaces::SCALAR.or(effects::Spaces::GDS))
        || name.starts_with("s_wqm")
        || name.starts_with("s_getreg")
        || matches!(name, "s_memtime" | "s_memrealtime");
    line
}

struct Walk<'a> {
    cfg: &'a Cfg,
    width: usize,
    size: usize,
    lines: Vec<Vec<Line>>,
    tree: Option<&'a Region>,
    pixel: bool,
    names: Vec<(u8, u8)>,
}

impl Walk<'_> {
    fn words(&self, base: usize) -> std::ops::Range<usize> {
        if base < SLOTS { base..(base + self.width).min(SLOTS) } else { base..base + 1 }
    }

    fn bases(&self, word: usize) -> std::ops::RangeInclusive<usize> {
        if word < SLOTS { word.saturating_sub(self.width - 1)..=word } else { word..=word }
    }

    fn forms(&self, op: &Op, kinds: &[u8]) -> [Form; 2] {
        let mut forms = [Form::Word; 2];
        for part in 0..op.parts {
            let seen = op.src[part].iter().flat_map(|&s| self.words(s)).fold(0, |k, w| k | kinds[w]);
            forms[part] = if op.lanes || seen & MASK != 0 && !op.odd {
                Form::Lane
            } else if op.odd || seen & DATA != 0 {
                Form::Word
            } else if op.dst[part] == Some(EXEC) {
                Form::Lane
            } else {
                Form::Free
            };
        }
        if !op.each && op.parts == 2 && forms[0] != forms[1] {
            let both = if forms.contains(&Form::Word) { Form::Word } else { Form::Lane };
            forms = [both; 2];
        }
        forms
    }

    fn forward(&self, line: &Line, kinds: &mut [u8]) -> [Form; 2] {
        let forms = line.op.as_ref().map(|op| self.forms(op, kinds)).unwrap_or_default();
        for &w in &line.writes {
            kinds[w] = DATA;
        }
        if let Some(op) = &line.op {
            for part in 0..op.parts {
                let kind = match forms[part] {
                    Form::Word => DATA,
                    Form::Lane => MASK,
                    Form::Free => FREE,
                };
                if let Some(dst) = op.dst[part] {
                    for w in self.words(dst) {
                        kinds[w] = kind;
                    }
                }
            }
        }
        for w in self.words(EXEC) {
            kinds[w] = MASK;
        }
        forms
    }

    fn back(&self, line: &Line, forms: [Form; 2], need: &mut Need, mut found: Option<(&mut MaskViews, usize)>) {
        let after = need.clone();
        let mut out = MaskOp { form: forms, ..MaskOp::default() };
        let mut own = [None; 2];
        if let Some(op) = &line.op {
            out.scc = op.sets_scc && after.scc;
            for part in 0..op.parts {
                if let Some(dst) = op.dst[part] {
                    own[part] = Some(dst);
                    out.lane[part] = dst == EXEC || after.lane.has(dst) || after.active.has(dst);
                    out.word[part] = dst != EXEC && self.words(dst).any(|w| after.word.has(w));
                }
            }
        }
        let mut rebuilt = Vec::new();
        for &w in &line.writes {
            for base in self.bases(w) {
                if base >= EXEC && base < SLOTS || own.contains(&Some(base)) || !after.lane.has(base) && !after.active.has(base) || rebuilt.contains(&base) {
                    continue;
                }
                rebuilt.push(base);
                for part in 0..2 {
                    if own[part].is_some_and(|dst| self.words(dst).contains(&w)) {
                        out.word[part] = true;
                    }
                }
            }
        }
        for &w in &line.writes {
            need.word.put(w, false);
        }
        for base in own.into_iter().flatten().chain(rebuilt.iter().copied()) {
            need.lane.put(base, false);
            need.active.put(base, false);
        }
        if line.writes.contains(&EXEC) && !line.narrows {
            let active = std::mem::replace(&mut need.active, Set::new(self.size));
            need.lane.join(&active);
        }
        for &base in &rebuilt {
            for w in self.words(base) {
                if !line.writes.contains(&w) {
                    need.word.put(w, true);
                }
            }
        }
        if line.scc_write {
            need.scc = false;
        }
        if let Some(op) = &line.op {
            for part in 0..op.parts {
                let wanted = out.lane[part] || out.word[part] || out.scc || op.always;
                let always = out.word[part] || out.scc || op.always || op.dst[part].is_none_or(|dst| after.lane.has(dst));
                let exec = [Some(Bit::Is(EXEC)); 2];
                let within = [
                    matches!(op.logic, "and" | "nand" | "andn1" | "orn2"),
                    matches!(op.logic, "and" | "nand" | "andn2" | "orn1"),
                ];
                let mut lanes = || {
                    for &s in &op.src[part] {
                        let active = op.args[part].iter().enumerate().all(|(k, &arg)| {
                            arg != Some(Bit::Is(s)) || within[k] && op.args[part][1 - k] == exec[k]
                        });
                        if active || !always {
                            need.active.put(s, true);
                        } else {
                            need.lane.put(s, true);
                        }
                    }
                };
                let words = match forms[part] {
                    Form::Lane => {
                        if wanted {
                            lanes();
                        }
                        false
                    }
                    Form::Word => wanted,
                    Form::Free => {
                        if out.lane[part] {
                            lanes();
                        }
                        out.word[part] || out.scc
                    }
                };
                if words {
                    for w in op.src[part].iter().flat_map(|&s| self.words(s)) {
                        need.word.put(w, true);
                    }
                }
                need.scc |= wanted && op.reads_scc;
            }
        }
        let scalar_op = line.op.as_ref().is_some_and(|op| !op.lanes || op.sets_scc);
        if !scalar_op || line.op.as_ref().is_some_and(|op| op.odd) {
            for &w in &line.word_reads {
                need.word.put(w, true);
            }
            need.scc |= line.scc_read;
        }
        for &base in &line.lane_reads {
            need.active.put(base, true);
        }
        if own.contains(&Some(EXEC)) {
            need.lane.put(EXEC, line.op.as_ref().is_some_and(|op| op.src.iter().flatten().any(|&s| s == EXEC)));
        }
        if line.masked || line.reads_exec {
            need.lane.put(EXEC, true);
        }
        for part in 0..2 {
            if let Some(dst) = own[part].filter(|&d| d < EXEC && forms[part] == Form::Word && out.lane[part]) {
                rebuilt.push(dst);
            }
        }
        if let Some((views, offset)) = &mut found {
            if line.op.is_some() {
                views.ops.insert(*offset, out);
            }
            if !rebuilt.is_empty() {
                views.rebuilt.insert(*offset, rebuilt.iter().map(|&b| b as u8).collect());
            }
        }
    }

    fn solve(self) -> Option<MaskViews> {
        let n = self.cfg.blocks.len();
        let mut start = vec![DATA; self.size];
        for w in self.words(EXEC) {
            start[w] = MASK;
        }
        let mut kinds: Vec<Option<Vec<u8>>> = vec![None; n];
        kinds[0] = Some(start);
        let mut ends = vec![Vec::new(); n];
        let mut forms: Vec<Vec<[Form; 2]>> = vec![Vec::new(); n];
        let mut work = vec![0];
        while let Some(b) = work.pop() {
            let mut now = kinds[b].clone()?;
            forms[b] = self.lines[b].iter().map(|line| self.forward(line, &mut now)).collect();
            for s in self.cfg.successors(b) {
                let changed = match &mut kinds[s] {
                    Some(old) => {
                        let mut changed = false;
                        for (a, &k) in old.iter_mut().zip(&now) {
                            changed |= *a | k != *a;
                            *a |= k;
                        }
                        changed
                    }
                    slot => {
                        *slot = Some(now.clone());
                        true
                    }
                };
                if changed && !work.contains(&s) {
                    work.push(s);
                }
            }
            ends[b] = now;
        }
        for b in 0..n {
            if kinds[b].is_none() {
                forms[b] = vec![<[Form; 2]>::default(); self.lines[b].len()];
                ends[b] = vec![DATA; self.size];
            }
        }

        let mut views = MaskViews {
            tests_lanes: ends.iter().map(|k| k[VCC] & DATA == 0 || k[VCC] & MASK != 0).collect(),
            ..MaskViews::default()
        };
        let empty = Need { word: Set::new(self.size), lane: Set::new(self.size), active: Set::new(self.size), scc: false };
        let mut entry = vec![empty.clone(); n];
        let leaving = |b: usize, entry: &[Need], views: &MaskViews| {
            let mut need = empty.clone();
            let idle = self.cfg.blocks[b].term.exec_edges().map(|(_, idle)| idle);
            for s in self.cfg.successors(b) {
                let active = need.active.clone();
                need.join(&entry[s]);
                if idle == Some(s) {
                    need.active = active;
                }
            }
            if let Terminator::Branch { cond_op: Cond::Op(op), .. } = self.cfg.blocks[b].term {
                match op {
                    "s_cbranch_scc0" | "s_cbranch_scc1" => need.scc = true,
                    "s_cbranch_vccz" | "s_cbranch_vccnz" if views.tests_lanes[b] => need.lane.put(VCC, true),
                    "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                        for w in self.words(VCC) {
                            need.word.put(w, true);
                        }
                    }
                    "s_cbranch_execz" | "s_cbranch_execnz" => need.lane.put(EXEC, true),
                    _ => {}
                }
            }
            need
        };
        let mut preds = vec![Vec::new(); n];
        for b in 0..n {
            for s in self.cfg.successors(b) {
                preds[s].push(b);
            }
        }
        let mut work: Vec<usize> = (0..n).collect();
        let mut queued = vec![true; n];
        while let Some(b) = work.pop() {
            queued[b] = false;
            let mut need = leaving(b, &entry, &views);
            for (line, &form) in self.lines[b].iter().zip(&forms[b]).rev() {
                self.back(line, form, &mut need, None);
            }
            if need != entry[b] {
                entry[b] = need;
                for &p in &preds[b] {
                    if !queued[p] {
                        queued[p] = true;
                        work.push(p);
                    }
                }
            }
        }
        views.at_start = (0..EXEC).filter(|&base| entry[0].lane.has(base) || entry[0].active.has(base)).map(|base| base as u8).collect();
        for b in 0..n {
            let mut need = leaving(b, &entry, &views);
            for ((line, &form), inst) in self.lines[b].iter().zip(&forms[b]).zip(&self.cfg.blocks[b].insts).rev() {
                self.back(line, form, &mut need, Some((&mut views, inst.offset)));
            }
        }
        if let Some(tree) = self.tree {
            let loops = self.cfg.loop_bodies();
            let mut arms = HashMap::new();
            free_arms(self.cfg, tree, &mut arms);
            for (&b, arms) in &arms {
                match self.split(b, arms, &loops, &entry, &views, &forms) {
                    Some((split, false)) => {
                        views.splits.insert(b, split);
                    }
                    Some((split, true)) if split.fixes.is_empty() => {
                        views.flat.insert(b, split.exit);
                    }
                    Some((split, true)) if self.width == 2 => {
                        views.splits.insert(b, split);
                    }
                    _ => {}
                }
            }
        }
        for (b, block) in self.cfg.blocks.iter().enumerate() {
            if let Terminator::Branch { cond_op: Cond::Op(op), taken, not_taken } = block.term
                && taken != not_taken
                && (op.starts_with("s_cbranch_exec") || op.starts_with("s_cbranch_vcc") && views.tests_lanes[b])
            {
                views.tests.insert(b);
            }
        }
        views.lane_in = entry.into_iter().map(|mut need| {
            need.lane.join(&need.active);
            need.lane
        }).collect();
        views.lines = self.lines;
        views.forms = forms;
        views.slots = self.names;
        Some(views)
    }

    fn test(&self, b: usize, views: &MaskViews, forms: &[Vec<[Form; 2]>]) -> Option<(usize, usize, usize)> {
        let Terminator::Branch { cond_op: Cond::Op(op), taken, not_taken } = self.cfg.blocks[b].term else { return None };
        if taken == not_taken {
            return None;
        }
        let test = match op {
            "s_cbranch_execz" | "s_cbranch_execnz" => EXEC,
            "s_cbranch_vccz" | "s_cbranch_vccnz" if views.tests_lanes(b) => VCC,
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let at = self.lines[b].iter().rposition(|l| l.scc_write)?;
                let op = self.lines[b][at].op.as_ref().filter(|op| op.sets_scc && op.parts == 1)?;
                if forms[b][at][0] != Form::Lane {
                    return None;
                }
                let test = if op.step.is_some() { EXEC } else { op.dst[0]? };
                let kept = self.lines[b][at + 1..].iter().all(|l| {
                    !l.writes.iter().any(|w| self.words(test).contains(w))
                });
                if !kept || op.step.is_none() && test != EXEC && !views.op(self.cfg.blocks[b].insts[at].offset)?.lane[0] {
                    return None;
                }
                test
            }
            _ => return None,
        };
        let (live, exit) = if matches!(op, "s_cbranch_execnz" | "s_cbranch_vccnz" | "s_cbranch_scc1") { (taken, not_taken) } else { (not_taken, taken) };
        Some((test, live, exit))
    }

    fn cost(&self, block: usize) -> usize {
        if !matches!(self.cfg.blocks[block].term, Terminator::Jump(_)) {
            return usize::from(u16::MAX);
        }
        self.cfg.blocks[block].insts.iter().map(|inst| match inst.encoding {
            _ if matches!(inst.name(), Some("s_clause" | "s_waitcnt" | "s_nop" | "v_nop")) => 0,
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vopc => 1,
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => 0,
            _ => usize::from(u16::MAX),
        }).sum()
    }

    fn split(
        &self,
        b: usize,
        arms: &[bool; 2],
        loops: &[(usize, Vec<bool>)],
        entry: &[Need],
        views: &MaskViews,
        forms: &[Vec<[Form; 2]>],
    ) -> Option<(Split, bool)> {
        let (test, live, exit) = self.test(b, views, forms)?;
        let Terminator::Branch { taken, .. } = self.cfg.blocks[b].term else { return None };
        if live == exit || !arms[usize::from(exit != taken)] {
            return None;
        }
        let ends = |at: usize| matches!(self.cfg.blocks[at].term, Terminator::End);
        let quiet = !self.pixel && ends(exit) && self.cfg.blocks[exit].insts.is_empty();
        let mut start: Vec<Bit> = (0..self.size).map(Bit::Is).collect();
        start[test] = Bit::Clear;
        let mut inputs: HashMap<usize, (Vec<Bit>, Vec<bool>, bool)> = HashMap::new();
        let mut last: Option<(Vec<Bit>, Vec<bool>, bool)> = None;
        inputs.insert(live, (start.clone(), vec![false; self.size], false));
        let mut work = vec![live];
        while let Some(at) = work.pop() {
            let (mut bits, mut data, mut scc) = inputs[&at].clone();
            for ((line, form), inst) in self.lines[at].iter().zip(&forms[at]).zip(&self.cfg.blocks[at].insts) {
                self.ghost(line, *form, views.op(inst.offset).unwrap_or_default(), &mut bits, &mut data)?;
                scc |= line.scc_write;
            }
            if ends(at) {
                if quiet {
                    continue;
                }
                return None;
            }
            if let Terminator::Branch { cond_op: Cond::Op(op), .. } = self.cfg.blocks[at].term {
                let tested = match op {
                    "s_cbranch_execz" | "s_cbranch_execnz" => EXEC,
                    "s_cbranch_vccz" | "s_cbranch_vccnz" if views.tests_lanes(at) => VCC,
                    _ => SLOTS,
                };
                if tested != SLOTS && bits[tested] != Bit::Clear {
                    return None;
                }
            }
            for next in self.cfg.successors(at) {
                let new = (bits.clone(), data.clone(), scc);
                let mut inner = inputs.remove(&next);
                let slot = if next == exit { &mut last } else { &mut inner };
                let changed = match slot {
                    Some(old) => {
                        let mut changed = false;
                        for (a, &v) in old.0.iter_mut().zip(&new.0) {
                            if *a != v && *a != Bit::Any {
                                *a = Bit::Any;
                                changed = true;
                            }
                        }
                        for (a, &v) in old.1.iter_mut().zip(&new.1) {
                            changed |= v && !*a;
                            *a |= v;
                        }
                        changed |= new.2 && !old.2;
                        old.2 |= new.2;
                        changed
                    }
                    slot => {
                        *slot = Some(new);
                        true
                    }
                };
                if let Some(state) = inner {
                    inputs.insert(next, state);
                    if changed && !work.contains(&next) {
                        work.push(next);
                    }
                }
            }
        }
        if loops.iter().any(|(head, body)| body[b] && inputs.contains_key(head) && body[exit]) {
            return None;
        }
        let small = !inputs.contains_key(&b) && inputs.keys().map(|&at| self.cost(at)).sum::<usize>() <= SMALL;
        let mut fixes = Vec::new();
        if let Some((bits, data, scc)) = last {
            let need = &entry[exit];
            if scc && need.scc || (0..self.size).any(|w| data[w] && need.word.has(w)) {
                return None;
            }
            let idle = bits[EXEC] == Bit::Clear && start[EXEC] == Bit::Clear;
            for (base, (&bit, &old)) in bits.iter().zip(&start).enumerate() {
                if bit != old && (need.lane.has(base) || !idle && need.active.has(base)) {
                    if bit == Bit::Any {
                        return None;
                    }
                    fixes.push((base, bit));
                }
            }
        }
        Some((Split { test, exit, fixes }, small))
    }

    fn ghost(&self, line: &Line, forms: [Form; 2], out: MaskOp, bits: &mut [Bit], data: &mut [bool]) -> Option<()> {
        let words = line.reads_exec && (line.op.is_none() || forms.contains(&Form::Word) && line.op.as_ref().is_some_and(|op| op.odd));
        if line.alone || (line.masked || words) && bits[EXEC] != Bit::Clear {
            return None;
        }
        let read = |bits: &[Bit], arg: Option<Bit>| match arg {
            Some(Bit::Is(at)) => bits[at],
            Some(bit) => bit,
            None => Bit::Clear,
        };
        let mut put = Vec::new();
        let mut kept = Vec::new();
        if let Some(op) = &line.op {
            for part in 0..op.parts {
                let (value, next) = if op.lanes && op.logic.is_empty() {
                    (Bit::Clear, None)
                } else {
                    let [a, b] = op.args[part].map(|arg| read(bits, arg));
                    let value = combine(op.logic, a, b);
                    match op.step {
                        Some(true) => (bits[EXEC], Some(value)),
                        Some(false) => (value, Some(value)),
                        None => (value, None),
                    }
                };
                let tested = next.unwrap_or(value);
                if out.scc && forms[part] != Form::Word && tested != Bit::Clear {
                    return None;
                }
                if forms[part] == Form::Lane && out.word[part] && value != Bit::Clear {
                    return None;
                }
                if let Some(dst) = op.dst[part] {
                    if forms[part] == Form::Word {
                        put.push((dst, Bit::Any));
                    } else {
                        put.push((dst, value));
                        if forms[part] == Form::Lane && !out.word[part] {
                            kept.extend(self.words(dst));
                        }
                    }
                }
                if let Some(next) = next {
                    put.push((EXEC, next));
                    kept.extend(self.words(EXEC));
                }
            }
        }
        for &w in &line.writes {
            for base in self.bases(w) {
                bits[base] = Bit::Any;
            }
            if !kept.contains(&w) {
                data[w] = true;
            }
        }
        for (dst, bit) in put {
            bits[dst] = bit;
        }
        Some(())
    }
}

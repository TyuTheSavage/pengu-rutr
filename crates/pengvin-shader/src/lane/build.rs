use std::borrow::Cow;
use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::ir::*;
use super::near::{Leave, Shore, leaves, passed, shores, waves};
use super::ours::Own;
use super::{Refused, refuse};
use crate::gfx10::blocks::{self, Block, Cond, Terminator};
use crate::gfx10::effects::vgprs;
use crate::gfx10::{Dpp, Fields, ImageOp, Instruction, NULL, Operand, Valu, inline};
use crate::spirv::raw_reflections::Edits;
use crate::spirv::roots::Chosen;
use crate::spirv::sun_alpha::ConeRead;
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) const VCC: u8 = 106;
pub(super) const M0: u8 = 124;
pub(super) const EXEC: u8 = 126;

const LAZY: V = V(u32::MAX);
const NEAR: V = V(u32::MAX - 1);
const MOST_CALLS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Reg {
    Word(u8),
    Low(u8),
    High(u8),
    Scalar(u8),
    Mask(u8),
    Scc,
    Slot(u8, u8),
    Kept(u16),
    Flag(u16),
    Own(Own),
}

impl Reg {
    fn ty(self) -> Ty {
        match self {
            Self::Low(_) | Self::High(_) => Ty::Half,
            Self::Mask(_) | Self::Scc | Self::Flag(_) => Ty::Bool,
            _ => Ty::U32,
        }
    }
}

pub(super) type Set = u128;

#[derive(Clone, Default)]
pub(super) struct Touched {
    scalars: u128,
    vectors: [u128; 2],
    lanes: Vec<(u8, u8)>,
    scc: bool,
}

impl Touched {
    fn mark(&mut self, op: &Operand) {
        match *op {
            Operand::Scalar { code, dwords } => {
                for k in 0..dwords.max(1) {
                    self.scalars |= 1 << code.saturating_add(k).min(127);
                }
            }
            Operand::Vector { reg, dwords } => {
                for k in 0..dwords.max(1) {
                    let r = reg.wrapping_add(k);
                    self.vectors[usize::from(r >> 7)] |= 1 << (r & 127);
                }
            }
            _ => {}
        }
    }

    pub fn step(&mut self, inst: &Instruction, wave64: bool) {
        let name = inst.name().unwrap_or("");
        match &inst.fields(wave64) {
            Fields::Sop { dst, .. } => {
                self.scc = true;
                dst.iter().for_each(|d| self.mark(d));
                if saves_exec(name).is_some() {
                    self.scalars |= 3 << EXEC;
                }
            }
            Fields::Smem { data, .. } => data.iter().for_each(|d| self.mark(d)),
            Fields::Valu(v) => {
                if name == "v_writelane_b32"
                    && let Some(Operand::Vector { reg, .. }) = v.dst
                    && let Some(&Operand::Const(lane @ 128..=192)) = v.src.get(1)
                {
                    let slot = (reg, lane as u8 - 128);
                    if !self.lanes.contains(&slot) {
                        self.lanes.push(slot);
                    }
                    return;
                }
                if name.starts_with("v_cmpx") {
                    self.scalars |= 3 << EXEC;
                } else {
                    v.dst.iter().chain(&v.carry).for_each(|d| self.mark(d));
                }
                if name.starts_with("v_swap") {
                    v.src.iter().for_each(|d| self.mark(d));
                }
            }
            Fields::Vintrp { dst, .. } => self.mark(dst),
            Fields::Ds { dst, .. } => dst.iter().for_each(|d| self.mark(d)),
            Fields::Buffer { data, .. } => data.iter().for_each(|d| self.mark(d)),
            Fields::Image { data, .. } => self.mark(data),
            Fields::Flat { dst, .. } => dst.iter().for_each(|d| self.mark(d)),
            Fields::Sopp { .. } | Fields::Exp { .. } => {}
        }
    }

    fn join(&mut self, other: &Self) {
        self.scalars |= other.scalars;
        self.vectors[0] |= other.vectors[0];
        self.vectors[1] |= other.vectors[1];
        self.scc |= other.scc;
        for &slot in &other.lanes {
            if !self.lanes.contains(&slot) {
                self.lanes.push(slot);
            }
        }
    }

    fn has(&self, reg: Reg, wave64: bool) -> bool {
        match reg {
            Reg::Slot(r, lane) => self.vectors[usize::from(r >> 7)] >> (r & 127) & 1 != 0 || self.lanes.contains(&(r, lane)),
            Reg::Word(r) | Reg::Low(r) | Reg::High(r) => {
                self.vectors[usize::from(r >> 7)] >> (r & 127) & 1 != 0 || self.lanes.iter().any(|l| l.0 == r)
            }
            Reg::Scalar(c) | Reg::Mask(c) => {
                let c = c.min(127);
                let bits = if wave64 { 3u128 << (c & !1) } else { 1 << c };
                self.scalars & bits != 0
            }
            Reg::Scc => self.scc,
            Reg::Kept(_) | Reg::Flag(_) | Reg::Own(_) => true,
        }
    }

    pub fn words(&self) -> impl Iterator<Item = u8> + use<> {
        let vectors = self.vectors;
        (0..=255u8).filter(move |&r| vectors[usize::from(r >> 7)] >> (r & 127) & 1 != 0)
    }
}

pub(super) struct Piece<'p> {
    pub insts: Cow<'p, [Instruction]>,
    pub term: Terminator,
    pub id: usize,
    pub walk: Option<usize>,
    pub leaves: Option<Leave>,
}

pub(super) struct Lane<'a> {
    pub f: Func,
    pub opts: &'a ShaderOptions,
    pub roots: &'a Chosen,
    pub code: &'a [u8],
    pub wave64: bool,
    pub at: At,
    pub masks: Set,
    pub offset: usize,
    pub initial: HashMap<Reg, V>,
    pub places: HashMap<V, super::mem::Slot>,
    pub literals: super::Literals,
    pub partial: HashMap<V, (V, u32, Reduce)>,
    pub plan: Option<crate::spirv::psin::PsPlan>,
    pub quads: Option<(u32, u32)>,
    pub shades: Vec<(At, V)>,
    pub cuts: HashSet<usize>,
    pub spills: HashSet<u8>,
    pub kept: HashSet<(u8, u8)>,
    round: Rc<[At]>,
    rounds: Vec<Rc<[At]>>,
    turning: bool,
    pub walks: super::rays::Walks,
    pub alone: bool,
    pub guarded: Vec<V>,
    pub together: HashSet<usize>,
    pub torn: HashSet<usize>,
    near: Option<Set>,
    pub piece: usize,
    pub over: Vec<Option<At>>,
    pub still: bool,
    pub calm: bool,
    pub coherent: bool,
    pub stream: Option<crate::spirv::MeshStream>,
    pub rows: Option<(V, V)>,
    pub row: Option<V>,
    pub raw: Option<&'static Edits>,
    pub cone: HashMap<usize, ConeRead>,
    pub own: super::mem::Own,
    pub asked: Vec<(super::mem::Spot, Vec<V>)>,
    facts: HashMap<V, super::pass::Facts>,
    defs: Vec<HashMap<Reg, V>>,
    sealed: Vec<bool>,
    pending: Vec<Vec<(Reg, V)>>,
    turns: Vec<Option<Touched>>,
}

pub(super) fn pair(code: u8, wave64: bool) -> Set {
    let one = 1u128 << code.min(127);
    if wave64 { one | one << 1 } else { one }
}

fn scalar(op: &Operand) -> Option<(u8, u8)> {
    match *op {
        Operand::Scalar { code, dwords } => Some((code, dwords)),
        _ => None,
    }
}

pub(super) fn plain(op: &Operand) -> bool {
    match *op {
        Operand::Literal(bits) => !matches!(bits, 0 | u32::MAX),
        Operand::Const(code) => !matches!(code, 128 | 193),
        _ => false,
    }
}

fn full(op: &Operand) -> bool {
    matches!(op, Operand::Const(128 | 193))
}

fn bitwise(name: &str, wave64: bool) -> bool {
    let Some(rest) = name.strip_prefix("s_") else { return false };
    let Some(base) = rest.strip_suffix(if wave64 { "_b64" } else { "_b32" }) else { return false };
    matches!(
        base,
        "and" | "or" | "xor" | "nand" | "nor" | "xnor" | "andn2" | "orn2" | "not" | "mov" | "cselect" | "wqm" | "cmov"
    )
}

pub(super) fn saves_exec(name: &str) -> Option<(&str, bool)> {
    let base = name.strip_prefix("s_")?;
    let base = base.strip_suffix("_b64").or(base.strip_suffix("_b32"))?;
    if let Some(op) = base.strip_suffix("_saveexec") {
        return Some((op, true));
    }
    base.strip_suffix("_wrexec").map(|op| (op, false))
}

fn mask_step(held: Set, inst: &Instruction, wave64: bool) -> Set {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);
    let has = |op: &Operand| scalar(op).is_some_and(|(code, _)| code < 128 && held >> code & 1 != 0);
    let mut out = held;
    let mut write = |op: &Operand, mask: bool| {
        if let Some((code, dwords)) = scalar(op) {
            for k in 0..dwords {
                let bit = 1u128 << code.saturating_add(k).min(127);
                out = if mask { out | bit } else { out & !bit };
            }
        }
    };
    match &fields {
        Fields::Sop { dst: Some(dst), src, .. } => {
            let mask = if saves_exec(name).is_some() {
                true
            } else if bitwise(name, wave64) {
                let onto_exec = matches!(dst, Operand::Scalar { code: EXEC, .. });
                let held = src.iter().any(has) && !src.iter().any(plain);
                onto_exec || held || name.starts_with("s_cselect") && src.iter().all(full) || name.starts_with("s_wqm")
            } else {
                false
            };
            write(dst, mask);
        }
        Fields::Smem { data: Some(data), .. } => write(data, false),
        Fields::Valu(v) => {
            if !name.starts_with("v_cmpx") {
                let compares = name.starts_with("v_cmp_");
                if let Some(dst) = v.dst.as_ref() {
                    write(dst, compares);
                }
            }
            if let Some(carry) = v.carry.as_ref() {
                write(carry, true);
            }
        }
        _ => {}
    }
    out | pair(EXEC, true)
}

fn lane_of(op: Option<&Operand>, wave64: bool) -> Option<u8> {
    match op {
        Some(&Operand::Const(code @ 128..=192)) => Some((code as u8 - 128) & if wave64 { 63 } else { 31 }),
        _ => None,
    }
}

fn kept(list: &[Piece], walks: &[[u128; 2]], outs: &[Vec<usize>], order: &[usize], wave64: bool) -> HashSet<(u8, u8)> {
    let mut asked: HashSet<(u8, u8)> = HashSet::default();
    let mut loose: HashSet<u8> = HashSet::default();
    let own = |inst: &Instruction| match (inst.name(), &inst.fields(wave64)) {
        (Some("v_writelane_b32"), Fields::Valu(v)) => match v.dst {
            Some(Operand::Vector { reg, .. }) => Some((reg, lane_of(v.src.get(1), wave64), true)),
            _ => None,
        },
        (Some("v_readlane_b32"), Fields::Valu(v)) => match v.src[0] {
            Operand::Vector { reg, .. } => Some((reg, lane_of(v.src.get(1), wave64), false)),
            _ => None,
        },
        _ => None,
    };
    for &b in order {
        for inst in list[b].insts.iter() {
            match own(inst) {
                Some((reg, Some(lane), false)) => {
                    asked.insert((reg, lane));
                }
                Some((reg, None, true)) => {
                    loose.insert(reg);
                }
                _ => {}
            }
        }
    }
    asked.retain(|slot| !loose.contains(&slot.0));
    if asked.is_empty() {
        return asked;
    }
    let step = |held: &mut HashSet<(u8, u8)>, inst: &Instruction| match own(inst) {
        Some((reg, Some(lane), true)) => {
            held.insert((reg, lane));
        }
        Some(_) => {}
        None => {
            let mut t = Touched::default();
            t.step(inst, wave64);
            if t.vectors != [0; 2] {
                held.retain(|&(r, _)| t.vectors[usize::from(r >> 7)] >> (r & 127) & 1 == 0);
            }
        }
    };
    let mut into: Vec<Option<HashSet<(u8, u8)>>> = vec![None; list.len()];
    into[order[0]] = Some(HashSet::default());
    let mut again = true;
    while again {
        again = false;
        for &b in order {
            let Some(mut held) = into[b].clone() else { continue };
            held.retain(|&(r, _)| walks[b][usize::from(r >> 7)] >> (r & 127) & 1 == 0);
            for inst in list[b].insts.iter() {
                step(&mut held, inst);
            }
            for &to in &outs[b] {
                let next = match &into[to] {
                    None => held.clone(),
                    Some(old) => old.intersection(&held).copied().collect(),
                };
                if into[to].as_ref() != Some(&next) {
                    into[to] = Some(next);
                    again = true;
                }
            }
        }
    }
    for &b in order {
        let Some(mut held) = into[b].clone() else { continue };
        held.retain(|&(r, _)| walks[b][usize::from(r >> 7)] >> (r & 127) & 1 == 0);
        for inst in list[b].insts.iter() {
            if let Some((reg, Some(lane), false)) = own(inst)
                && !held.contains(&(reg, lane))
            {
                asked.remove(&(reg, lane));
            }
            step(&mut held, inst);
        }
    }
    asked
}

fn routine(insts: &[Instruction], list: &[Block], at: usize, wave64: bool) -> Option<Vec<usize>> {
    let Terminator::Call { dst_sgpr, target, ret_block } = list[at].term else { return None };
    if ret_block >= list.len() {
        return None;
    }
    let mut own = vec![target];
    let mut touched = Touched::default();
    let mut next = 0;
    while let Some(&b) = own.get(next) {
        next += 1;
        let block = &list[b];
        insts[block.range.start..block.range.start + block.body_len].iter().for_each(|i| touched.step(i, wave64));
        let ways = match block.term {
            Terminator::Jump(to) => vec![to],
            Terminator::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            Terminator::IndirectJump { src_sgpr } if src_sgpr == dst_sgpr => Vec::new(),
            Terminator::End => Vec::new(),
            _ => return None,
        };
        for to in ways {
            if !own.contains(&to) {
                own.push(to);
            }
        }
    }
    let moved = [dst_sgpr, dst_sgpr + 1].into_iter().any(|code| touched.has(Reg::Scalar(code), false));
    (!moved).then_some(own)
}

fn reached(list: &[Block]) -> Vec<bool> {
    let mut seen = vec![false; list.len()];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if b >= list.len() || std::mem::replace(&mut seen[b], true) {
            continue;
        }
        match list[b].term {
            Terminator::Jump(to) => stack.push(to),
            Terminator::Branch { taken, not_taken, .. } => stack.extend([taken, not_taken]),
            Terminator::Call { target, ret_block, .. } => stack.extend([target, ret_block]),
            _ => {}
        }
    }
    seen
}

fn inlined(insts: &[Instruction], mut list: Vec<Block>, wave64: bool) -> Result<Vec<Block>, Refused> {
    for _ in 0..MOST_CALLS {
        let live = reached(&list);
        if !list.iter().zip(&live).any(|(b, &live)| live && matches!(b.term, Terminator::Call { .. })) {
            for (b, _) in list.iter_mut().zip(live).filter(|(_, live)| !live) {
                b.body_len = 0;
                b.term = Terminator::End;
            }
            return Ok(list);
        }
        let Some((at, own)) = (0..list.len()).filter(|&b| live[b]).find_map(|b| Some((b, routine(insts, &list, b, wave64)?))) else {
            return refuse("a routine with no plain way back");
        };
        let Terminator::Call { ret_block, .. } = list[at].term else { unreachable!() };
        let first = list.len();
        let place = |b: usize| first + own.iter().position(|&x| x == b).unwrap();
        let copies: Vec<Block> = own
            .iter()
            .map(|&b| {
                let from = &list[b];
                let term = match from.term {
                    Terminator::Jump(to) => Terminator::Jump(place(to)),
                    Terminator::Branch { cond_op, taken, not_taken } => {
                        Terminator::Branch { cond_op, taken: place(taken), not_taken: place(not_taken) }
                    }
                    Terminator::IndirectJump { .. } => Terminator::Jump(ret_block),
                    _ => Terminator::End,
                };
                Block { range: from.range.clone(), body_len: from.body_len, term }
            })
            .collect();
        list.extend(copies);
        list[at].term = Terminator::Jump(first);
    }
    refuse("a program of too many calls")
}

impl<'a> Lane<'a> {
    pub fn new(opts: &'a ShaderOptions, roots: &'a Chosen, code: &'a [u8]) -> Self {
        Self {
            f: Func::default(),
            opts,
            roots,
            code,
            wave64: opts.wave64,
            at: 0,
            masks: 0,
            offset: 0,
            initial: HashMap::default(),
            places: HashMap::default(),
            literals: Vec::new(),
            partial: HashMap::default(),
            plan: None,
            quads: None,
            shades: Vec::new(),
            cuts: HashSet::default(),
            spills: HashSet::default(),
            kept: HashSet::default(),
            round: Rc::from([]),
            rounds: Vec::new(),
            turning: false,
            walks: Default::default(),
            alone: false,
            guarded: Vec::new(),
            together: HashSet::default(),
            torn: HashSet::default(),
            near: None,
            piece: 0,
            over: Vec::new(),
            still: false,
            calm: false,
            coherent: false,
            stream: None,
            rows: None,
            row: None,
            raw: None,
            cone: HashMap::default(),
            own: HashMap::default(),
            asked: Vec::new(),
            facts: HashMap::default(),
            defs: Vec::new(),
            sealed: Vec::new(),
            pending: Vec::new(),
            turns: Vec::new(),
        }
    }

    pub fn block(&mut self) -> At {
        let at = self.f.block();
        self.defs.push(HashMap::default());
        self.sealed.push(false);
        self.pending.push(Vec::new());
        self.turns.push(None);
        self.over.push(None);
        self.rounds.push(self.round.clone());
        at
    }

    pub fn seal(&mut self, at: At) {
        if std::mem::replace(&mut self.sealed[at as usize], true) {
            return;
        }
        for (reg, phi) in std::mem::take(&mut self.pending[at as usize]) {
            self.fill(at, reg, phi);
        }
    }

    fn fill(&mut self, at: At, reg: Reg, phi: V) -> V {
        let preds = self.f.blocks[at as usize].preds.clone();
        let mut args = Args::new();
        for p in preds {
            let v = self.read_at(p, reg);
            args.push(v);
        }
        let mut only = None;
        let mut mixed = false;
        for &a in &args {
            if a == phi {
                continue;
            }
            mixed |= only.is_some_and(|o| o != a);
            only = Some(a);
        }
        self.f.insts[phi.0 as usize].args = args;
        match only {
            Some(v) if !mixed => v,
            _ => phi,
        }
    }

    pub fn read_at(&mut self, at: At, reg: Reg) -> V {
        let mut path = Vec::new();
        let mut here = at;
        let value = loop {
            if let Some(&v) = self.defs[here as usize].get(&reg) {
                break if v == LAZY || v == NEAR { self.derive(here, reg, v == NEAR) } else { v };
            }
            if let Some(base) = self.over[here as usize] {
                here = base;
                continue;
            }
            if self.turns[here as usize].as_ref().is_some_and(|t| !t.has(reg, self.wave64)) {
                path.push(here);
                here = self.f.blocks[here as usize].preds[0];
                continue;
            }
            if !self.sealed[here as usize] {
                let phi = self.f.phi(here, reg.ty());
                self.pending[here as usize].push((reg, phi));
                break phi;
            }
            let preds = &self.f.blocks[here as usize].preds;
            match preds.len() {
                0 => break self.start(reg),
                1 => {
                    let next = preds[0];
                    path.push(here);
                    here = next;
                }
                _ => {
                    let phi = self.f.phi(here, reg.ty());
                    self.defs[here as usize].insert(reg, phi);
                    break self.fill(here, reg, phi);
                }
            }
        };
        self.defs[here as usize].insert(reg, value);
        if path.len() > 2 {
            for b in path {
                self.defs[b as usize].entry(reg).or_insert(value);
            }
        }
        value
    }

    fn derive(&mut self, at: At, reg: Reg, near: bool) -> V {
        match reg {
            Reg::Mask(code) => {
                let lo = self.read_at(at, Reg::Scalar(code));
                if self.halved() {
                    let hi = self.read_at(at, Reg::Scalar(code + 1));
                    self.f.b(Op::LaneBit, &[lo, hi])
                } else {
                    self.f.b(Op::LaneBit, &[lo])
                }
            }
            Reg::Scalar(code) => {
                let owner = if self.wave64 { code & !1 } else { code };
                let mask = self.read_at(at, Reg::Mask(owner));
                if !near && let Some(on) = self.f.constant(mask) {
                    self.f.word(if on != 0 { u32::MAX } else { 0 })
                } else if self.f.is(mask, 0) || code != owner && !self.halved() {
                    self.f.word(0)
                } else if near {
                    let away = self.f.word(0);
                    self.f.anchor(at, Op::MaskWord(code - owner), Ty::U32, &[mask, away])
                } else {
                    self.f.anchor(at, Op::MaskWord(code - owner), Ty::U32, &[mask])
                }
            }
            Reg::Low(n) | Reg::High(n) => {
                let word = self.read_at(at, Reg::Word(n));
                self.f.pure(Op::HalfOf(u8::from(matches!(reg, Reg::High(_)))), Ty::Half, &[word])
            }
            Reg::Word(n) => {
                let low = self.read_at(at, Reg::Low(n));
                let high = self.read_at(at, Reg::High(n));
                self.f.u(Op::PackHalves, &[low, high])
            }
            _ => unreachable!("{reg:?} is derived from nothing"),
        }
    }

    fn start(&mut self, reg: Reg) -> V {
        if let Some(&v) = self.initial.get(&reg) {
            return v;
        }
        match reg {
            Reg::Mask(EXEC) => self.f.yes(true),
            Reg::Mask(code) => {
                let known = self.initial.contains_key(&Reg::Scalar(code));
                if known { self.derive(0, reg, false) } else { self.f.undef(Ty::Bool) }
            }
            Reg::Low(n) | Reg::High(n) if self.initial.contains_key(&Reg::Word(n)) => self.derive(0, reg, false),
            Reg::Scalar(NULL) | Reg::Own(_) => self.f.word(0),
            Reg::Word(n) if self.wave64 && self.opts.vgprs != 0 && u16::from(n) >= self.opts.vgprs => self.f.word(0),
            Reg::Scalar(EXEC) | Reg::Scalar(127) => self.derive(0, reg, false),
            _ => self.f.undef(reg.ty()),
        }
    }

    pub fn read(&mut self, reg: Reg) -> V {
        self.read_at(self.at, reg)
    }

    pub fn active(&mut self, v: V) -> V {
        let exec = self.exec();
        if self.pixel() || self.f.constant(exec).is_some() {
            return v;
        }
        self.where_run(exec, v)
    }

    pub fn where_run(&mut self, exec: V, v: V) -> V {
        match self.f.op(v) {
            Op::Select => self.under_exec(exec, v),
            op @ (Op::Bits | Op::HalfOf(_) | Op::HalfBits | Op::PackHalves | Op::Insert(..)) => {
                let ty = self.f.ty(v);
                let args = Args::from_slice(self.f.args(v));
                let args: Args = args.into_iter().map(|a| self.where_run(exec, a)).collect();
                self.f.pure(op, ty, &args)
            }
            _ => v,
        }
    }

    pub fn seen(&mut self, reg: Reg) -> V {
        let v = self.read(reg);
        self.active(v)
    }

    pub fn raw32(&mut self, op: &Operand) -> Result<V, Refused> {
        match *op {
            Operand::Vector { reg, .. } => Ok(self.read(Reg::Word(reg))),
            _ => self.scalar32(op),
        }
    }

    pub fn look(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        if self.still { self.f.pure(op, ty, args) } else { self.effect(op, ty, args) }
    }

    pub fn define(&mut self, reg: Reg, v: V) {
        self.defs[self.at as usize].insert(reg, v);
    }

    pub fn exec(&mut self) -> V {
        self.read(Reg::Mask(EXEC))
    }

    pub fn is_mask(&self, op: &Operand) -> bool {
        full(op) || scalar(op).is_some_and(|(code, _)| code < 128 && self.masks >> code & 1 != 0)
    }

    pub fn mask(&mut self, op: &Operand) -> Result<V, Refused> {
        Ok(match *op {
            Operand::Scalar { code: NULL, .. } | Operand::Const(128) => self.f.yes(false),
            Operand::Const(193) => self.f.yes(true),
            Operand::Scalar { code, .. } => self.read(Reg::Mask(code)),
            Operand::Const(_) | Operand::Literal(_) => {
                let [lo, hi] = self.scalar64(op)?;
                if self.halved() { self.f.b(Op::LaneBit, &[lo, hi]) } else { self.f.b(Op::LaneBit, &[lo]) }
            }
            _ => return refuse("a mask that is no scalar"),
        })
    }

    pub fn write_mask(&mut self, op: &Operand, v: V) {
        self.write_mask_of(op, v, None);
    }

    pub fn write_mask_of(&mut self, op: &Operand, v: V, words: Option<[V; 2]>) {
        let Some((code, _)) = scalar(op) else { return };
        if code == NULL || code > 127 {
            return;
        }
        let own = pair(code, self.wave64);
        let near = self.near.is_some_and(|near| near & own == own);
        self.masks |= own;
        self.define(Reg::Mask(code), v);
        for k in 0..=u8::from(self.wave64) {
            let word = match words.map(|words| words[usize::from(k)]) {
                _ if near => NEAR,
                Some(word) if k != 0 || self.f.constant(word).is_some() => word,
                Some(word) => self.f.anchor(self.at, Op::MaskWord(k), Ty::U32, &[v, word]),
                None => LAZY,
            };
            self.define(Reg::Scalar(code + k), word);
        }
    }

    pub fn far(&self, op: &Operand) -> bool {
        let (Some(near), Some((code, _))) = (self.near, scalar(op)) else { return false };
        let own = pair(code, self.wave64);
        near & own != own
    }

    /// Whether `inst` counts the lanes of a mask that may hold lanes that are not here: a count sees only the lanes that are.
    fn counts_far(&self, inst: &Instruction) -> bool {
        let wave = if self.wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" };
        inst.name() == Some(wave)
            && matches!(&inst.fields(self.wave64), Fields::Sop { src, .. } if self.is_mask(&src[0]) && self.far(&src[0]))
    }

    pub fn mask_words(&mut self, op: &Operand) -> Result<[V; 2], Refused> {
        if self.wave64 {
            return self.scalar64(op);
        }
        Ok([self.scalar32(op)?; 2])
    }

    fn worded(&self, op: &Operand) -> bool {
        let Some((code, _)) = scalar(op).filter(|&(code, _)| code < NULL) else { return false };
        match self.defs[self.at as usize].get(&Reg::Scalar(code)) {
            Some(&v) => v != LAZY && v != NEAR,
            None => !self.is_mask(op),
        }
    }

    pub fn exact_words(&mut self, onto: &Operand, ops: &[Operand]) -> Result<Option<Vec<[V; 2]>>, Refused> {
        let known = ops.iter().filter(|op| self.worded(op)).count();
        let number = ops.iter().any(|op| scalar(op).is_some() && !self.is_mask(op));
        if known == 0 || known < ops.len() && !number && self.far(onto) {
            return Ok(None);
        }
        let words: Vec<[V; 2]> = ops.iter().map(|op| self.mask_words(op)).collect::<Result<_, _>>()?;
        for (op, &held) in ops.iter().zip(&words) {
            self.write_exact_words(op, held);
        }
        Ok(Some(words))
    }

    pub fn write_exact_words(&mut self, op: &Operand, words: [V; 2]) {
        let Some((code, _)) = scalar(op).filter(|&(code, _)| code < NULL) else { return };
        for (k, &v) in (0..).zip(&words[..1 + usize::from(self.wave64)]) {
            self.define(Reg::Scalar(code + k), v);
        }
    }

    pub fn write_scalar(&mut self, code: u8, v: V) {
        if code == NULL || code > 127 {
            return;
        }
        let v = self.f.cast(v, Ty::U32);
        let owner = if self.wave64 { code & !1 } else { code };
        if self.wave64 {
            let other = owner | (code ^ 1) & 1;
            if self.masks >> other & 1 != 0 && other < 128 {
                let held = self.read(Reg::Scalar(other));
                self.define(Reg::Scalar(other), held);
            }
        }
        self.masks &= !(1u128 << code);
        if owner == EXEC || code == EXEC {
            self.masks |= pair(EXEC, true);
        }
        self.define(Reg::Scalar(code), v);
        self.define(Reg::Mask(owner), LAZY);
    }

    pub fn scalar32(&mut self, op: &Operand) -> Result<V, Refused> {
        Ok(match *op {
            Operand::Scalar { code: NULL, .. } => self.f.word(0),
            Operand::Scalar { code, .. } => self.read(Reg::Scalar(code)),
            Operand::Literal(bits) => self.f.word(bits),
            Operand::Const(253) => {
                let scc = self.read(Reg::Scc);
                self.f.cast(scc, Ty::U32)
            }
            Operand::Const(code) => match inline(code, 32) {
                Some(bits) => self.f.word(bits as u32),
                None => return refuse("a special scalar source"),
            },
            Operand::Vector { reg, .. } => self.seen(Reg::Word(reg)),
            Operand::Attr { .. } => return refuse("an attribute where a value goes"),
        })
    }

    pub fn scalar64(&mut self, op: &Operand) -> Result<[V; 2], Refused> {
        Ok(match *op {
            Operand::Scalar { code: NULL, .. } => [self.f.word(0); 2],
            Operand::Scalar { code, .. } => [self.read(Reg::Scalar(code)), self.read(Reg::Scalar(code + 1))],
            Operand::Literal(bits) => [self.f.word(bits), self.f.word(0)],
            Operand::Const(code) => match inline(code, 64) {
                Some(bits) => [self.f.word(bits as u32), self.f.word((bits >> 32) as u32)],
                None => return refuse("a special 64-bit source"),
            },
            Operand::Vector { reg, .. } => [self.seen(Reg::Word(reg)), self.seen(Reg::Word(reg + 1))],
            Operand::Attr { .. } => return refuse("an attribute where a value goes"),
        })
    }

    pub fn words(&mut self, op: &Operand) -> Result<Vec<V>, Refused> {
        Ok(match *op {
            Operand::Scalar { code, dwords } => (0..dwords).map(|k| self.read(Reg::Scalar(code + k))).collect(),
            Operand::Vector { reg, dwords } => (0..dwords).map(|k| self.seen(Reg::Word(reg.wrapping_add(k)))).collect(),
            _ => vec![self.scalar32(op)?],
        })
    }

    pub fn write_words(&mut self, op: &Operand, values: &[V]) {
        match *op {
            Operand::Scalar { code, .. } => {
                for (k, &v) in values.iter().enumerate() {
                    self.write_scalar(code + k as u8, v);
                }
            }
            Operand::Vector { reg, .. } => {
                for (k, &v) in values.iter().enumerate() {
                    self.write(reg.wrapping_add(k as u8), v);
                }
            }
            _ => {}
        }
    }

    pub fn write(&mut self, reg: u8, v: V) {
        let exec = self.exec();
        let word = self.f.cast(v, Ty::U32);
        let word = if self.f.is(exec, 1) {
            word
        } else {
            let old = self.read(Reg::Word(reg));
            self.f.select(exec, word, old)
        };
        self.set(reg, word);
    }

    pub fn set(&mut self, reg: u8, word: V) {
        self.define(Reg::Word(reg), word);
        self.define(Reg::Low(reg), LAZY);
        self.define(Reg::High(reg), LAZY);
    }

    pub fn write_half(&mut self, reg: u8, high: bool, v: V) {
        let exec = self.exec();
        let v = self.f.cast(v, Ty::Half);
        let (this, other) = if high { (Reg::High(reg), Reg::Low(reg)) } else { (Reg::Low(reg), Reg::High(reg)) };
        let kept = self.read(other);
        let v = if self.f.is(exec, 1) {
            v
        } else {
            let old = self.read(this);
            self.f.select(exec, v, old)
        };
        self.define(this, v);
        self.define(other, kept);
        self.define(Reg::Word(reg), LAZY);
    }

    fn turned(&self, v: V, seen: &mut HashSet<V>) -> bool {
        match self.f.op(v) {
            Op::First | Op::ReadLane => true,
            Op::Phi => false,
            _ => seen.len() < 64 && seen.insert(v) && self.f.args(v).iter().any(|&a| self.turned(a, seen)),
        }
    }

    pub fn table_read(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        let v = self.f.anchor(self.at, op, ty, args);
        if self.alone && !args.iter().all(|&a| self.f.uniform(a)) {
            let exec = self.exec();
            if !self.f.is(exec, 1) {
                self.f.only_where(v, Some(exec));
                self.guarded.push(v);
            }
        }
        v
    }

    pub fn fixed_read(&mut self, op: Op, ty: Ty, args: &[V], address: &[V]) -> V {
        if self.alone {
            if address.iter().all(|&a| self.f.uniform(a)) {
                return self.f.pure(op, ty, args);
            }
            return self.table_read(op, ty, args);
        }
        let mut seen = HashSet::default();
        if address.iter().any(|&a| self.turned(a, &mut seen)) {
            return self.f.anchor(self.at, op, ty, args);
        }
        self.f.pure(op, ty, args)
    }

    pub fn effect(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        let all = self.f.yes(true);
        self.effect_where(all, op, ty, args)
    }

    pub fn effect_where(&mut self, inside: V, op: Op, ty: Ty, args: &[V]) -> V {
        let exec = self.exec();
        let exec = self.visible(exec);
        let exec = self.f.and(exec, inside);
        let v = self.f.anchor(self.at, op, ty, args);
        if !self.f.is(exec, 1) {
            self.f.only_where(v, Some(exec));
        }
        v
    }

    pub fn runs_beside(&mut self) -> bool {
        let exec = self.exec();
        self.visible(exec) != exec
    }

    pub fn reached(&mut self, v: V) -> V {
        if !self.runs_beside() {
            return v;
        }
        let exec = self.exec();
        self.under_exec(exec, v)
    }

    pub fn under_exec(&mut self, exec: V, v: V) -> V {
        let Self { f, facts, .. } = self;
        let known = facts.entry(exec).or_insert_with(|| {
            let mut known = super::pass::Facts::default();
            super::pass::learn(f, &mut known, exec, true);
            known
        });
        super::pass::under(f, known, v, 6)
    }

    pub fn even(&self, v: V) -> bool {
        if !self.f.uniform(v) {
            return false;
        }
        if !self.turning {
            return true;
        }
        let now = &self.rounds[self.at as usize];
        let mut stack = vec![v];
        let mut seen = HashSet::default();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            match self.f.insts[v.0 as usize].home {
                NOWHERE => stack.extend(self.f.args(v).iter().copied()),
                home if self.rounds[home as usize].iter().any(|h| !now.contains(h)) => return false,
                _ => {}
            }
        }
        true
    }

    pub fn any(&mut self, mask: V) -> V {
        if self.alone || self.f.constant(mask).is_some() || self.even(mask) {
            return mask;
        }
        let exec = self.exec();
        if !self.pixel() && self.f.constant(exec).is_none() {
            let seen = self.under_exec(exec, mask);
            if self.f.constant(seen).is_none() && self.even(seen) {
                return seen;
            }
        }
        self.f.anchor(self.at, Op::AnyLane, Ty::Bool, &[mask])
    }

    fn way(&mut self, vote: V, then: &Piece, parts: bool) -> V {
        let exec = self.exec();
        if !self.f.paired {
            if vote != exec {
                return vote;
            }
            if self.named(exec) {
                return self.f.yes(true);
            }
            if self.together.contains(&self.piece) {
                return self.any(exec);
            }
            self.f.blocks[self.at as usize].apart = parts.then_some(self.piece);
            return vote;
        }
        let own = if vote == exec { exec } else { self.remaining(vote, then).unwrap_or(vote) };
        if own == vote && vote != exec || self.f.constant(own).is_some() {
            return own;
        }
        if !self.together.contains(&self.piece) {
            self.f.blocks[self.at as usize].apart = Some(self.piece);
            return own;
        }
        if vote == exec { self.f.anchor(self.at, Op::AnyLane, Ty::Bool, &[exec]) } else { vote }
    }

    fn named(&self, mask: V) -> bool {
        let words: Vec<Option<u32>> = self.f.args(mask).iter().map(|&a| self.f.constant(a)).collect();
        self.f.op(mask) == Op::LaneBit && words.iter().all(Option::is_some) && words.iter().any(|&w| w != Some(0))
    }

    fn remaining(&mut self, vote: V, then: &Piece) -> Option<V> {
        if self.f.op(vote) != Op::AnyLane || then.walk.is_some() {
            return None;
        }
        let left = self.f.args(vote)[0];
        let mut moved = Touched::default();
        for inst in then.insts.iter() {
            let name = inst.name()?;
            let fields = inst.fields(true);
            let src: &[Operand] = match &fields {
                Fields::Sop { src, .. } => src,
                Fields::Smem { .. } => &[],
                Fields::Sopp { .. } if name != "s_barrier" && !name.starts_with("s_sendmsg") => continue,
                _ => return None,
            };
            let mut own = Touched::default();
            own.step(inst, true);
            if !own.has(Reg::Mask(EXEC), true) {
                moved.join(&own);
                continue;
            }
            let mut next = match name {
                "s_mov_b64" | "s_and_b64" => self.f.yes(true),
                "s_and_saveexec_b64" => self.exec(),
                _ => return None,
            };
            for op in src {
                if !matches!(op, Operand::Scalar { code, .. } if !moved.has(Reg::Mask(*code), true)) {
                    return None;
                }
                let held = self.mask(op).ok()?;
                next = self.f.and(next, held);
            }
            let mut known = super::pass::Facts::default();
            super::pass::learn(&self.f, &mut known, left, false);
            let next = super::pass::under(&mut self.f, &known, next, 6);
            return self.f.is(next, 0).then_some(left);
        }
        None
    }

    fn condition(&mut self, name: &str) -> Result<(V, bool), Refused> {
        let exec = self.exec();
        Ok(match name {
            "s_cbranch_execz" => (exec, false),
            "s_cbranch_execnz" => (exec, true),
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let scc = self.read(Reg::Scc);
                let taken = name.ends_with('1');
                if self.f.op(scc) == Op::AnyLane && self.f.args(scc)[0] == exec { (exec, taken) } else { (scc, taken) }
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let taken = name.ends_with("nz");
                if self.masks >> VCC & 1 != 0 {
                    let vcc = self.read(Reg::Mask(VCC));
                    if vcc == exec { (exec, taken) } else { (self.any(vcc), taken) }
                } else {
                    let lo = self.read(Reg::Scalar(VCC));
                    let any = if self.wave64 {
                        let hi = self.read(Reg::Scalar(VCC + 1));
                        self.f.b(Op::ScalarNonzero, &[lo, hi])
                    } else {
                        self.f.b(Op::ScalarNonzero, &[lo])
                    };
                    (any, taken)
                }
            }
            _ => return refuse("a branch on a debugger state"),
        })
    }

    fn depart(&mut self, leave: Leave, parts: bool) -> Result<(), Refused> {
        let (vote, on_true) = self.condition(leave.name)?;
        let exec = self.exec();
        if vote == exec && self.named(exec) {
            return Ok(());
        }
        let gone = if on_true == leave.taken { vote } else { self.f.not(vote) };
        let next = self.block();
        self.f.end(self.at, End::Jump(next));
        self.seal(next);
        self.at = next;
        if vote == exec {
            let yes = self.f.yes(true);
            self.define(Reg::Mask(EXEC), yes);
            self.f.blocks[next as usize].apart = parts.then_some(self.piece);
        }
        self.f.anchor(next, Op::Leave, Ty::None, &[gone]);
        Ok(())
    }

    pub fn run(&mut self, insts: &[Instruction], len: usize) -> Result<(), Refused> {
        let mut all = Touched::default();
        insts.iter().for_each(|i| all.step(i, self.wave64));
        let whole = |r: u8| all.vectors[usize::from(r >> 7)] >> (r & 127) & 1 != 0;
        self.spills = all.lanes.iter().map(|l| l.0).filter(|&r| !whole(r)).collect();
        let mut list = blocks::split(insts, len, self.wave64).map_err(|e| Refused(e.to_string()))?;
        for (b, term) in blocks::endless(list.iter().map(|b| &b.term)) {
            list[b].term = term;
        }
        let list = inlined(insts, list, self.wave64)?;
        let mut list = self.pieces(insts, list);
        if self.pixel() {
            let held = leaves(&mut list, &self.together, self.wave64);
            self.together.extend(held);
            self.together.extend(waves(&list, self.wave64));
        }
        self.region(&list, None)
    }

    pub fn region(&mut self, list: &[Piece], out: Option<At>) -> Result<(), Refused> {
        let n = list.len();
        let outs: Vec<Vec<usize>> = list
            .iter()
            .map(|b| match b.term {
                Terminator::Jump(to) => Ok(vec![to]),
                Terminator::Branch { taken, not_taken, .. } if taken == not_taken => Ok(vec![taken]),
                Terminator::Branch { taken, not_taken, .. } => Ok(vec![not_taken, taken]),
                Terminator::End => Ok(vec![]),
                _ => refuse("a call or a jump through a register"),
            })
            .collect::<Result<_, _>>()?;
        let mut state = vec![0u8; n];
        let mut order = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match outs[b].get(k) {
                Some(&to) if state[to] == 0 => {
                    state[to] = 1;
                    stack.push((to, 0));
                }
                Some(_) => {}
                None => {
                    order.push(b);
                    stack.pop();
                }
            }
        }
        order.reverse();
        if out.is_none() {
            let walks: Vec<[u128; 2]> = list.iter().map(|b| b.walk.map_or([0; 2], |q| self.walk_touches(q).0.vectors)).collect();
            self.kept = kept(list, &walks, &outs, &order, self.wave64);
        }
        let mut held: Vec<Option<Set>> = vec![None; n];
        let unset = if out.is_none() {
            let set = self.initial.keys().filter_map(|r| if let Reg::Scalar(code) = r { Some(1u128 << (*code).min(127)) } else { None });
            !set.fold(1u128 << M0 | 1 << NULL.min(127), |all, bit| all | bit)
        } else {
            0
        };
        held[0] = Some(self.masks | unset | pair(EXEC, true));
        let mut again = true;
        while again {
            again = false;
            for &b in &order {
                let Some(mut masks) = held[b] else { continue };
                if let Some(q) = list[b].walk {
                    masks &= !self.walk_touches(q).1;
                }
                for inst in list[b].insts.iter() {
                    masks = mask_step(masks, inst, self.wave64);
                }
                for &to in &outs[b] {
                    let joined = held[to].unwrap_or(Set::MAX) & masks | pair(EXEC, true);
                    if held[to] != Some(joined) {
                        held[to] = Some(joined);
                        again = true;
                    }
                }
            }
        }
        let mut spot = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            spot[b] = k;
        }
        let mut into: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &order {
            for &to in &outs[b] {
                into[to].push(b);
            }
        }
        let touched: Vec<Touched> = list
            .iter()
            .map(|b| {
                let mut t = Touched::default();
                b.insts.iter().for_each(|i| t.step(i, self.wave64));
                if let Some(q) = b.walk {
                    t.join(&self.walk_touches(q).0);
                }
                t
            })
            .collect();
        let walked: Vec<Set> = list
            .iter()
            .map(|b| b.walk.map_or(0, |q| self.walk_touches(q).0.scalars & !pair(EXEC, true)))
            .collect();
        let turns: Vec<Option<(Touched, Vec<bool>)>> = (0..n)
            .map(|h| {
                let mut stack: Vec<usize> = into[h].iter().copied().filter(|&b| spot[b] >= spot[h]).collect();
                if stack.is_empty() {
                    return None;
                }
                let mut all = touched[h].clone();
                let mut inside = vec![false; n];
                inside[h] = true;
                while let Some(b) = stack.pop() {
                    if std::mem::replace(&mut inside[b], true) {
                        continue;
                    }
                    all.join(&touched[b]);
                    stack.extend(&into[b]);
                }
                Some((all, inside))
            })
            .collect();
        let shores = if out.is_some() || self.alone || self.halved() || super::mesh::geometry(self.opts) {
            vec![Shore::default(); n]
        } else {
            shores(list, &walked, &self.together, self.wave64)
        };
        let entry = self.at;
        let outer = self.round.clone();
        let heads: Vec<At> = (0..n).map(|_| self.block()).collect();
        let doors: Vec<At> = (0..n).map(|b| if turns[b].is_some() { self.block() } else { heads[b] }).collect();
        let mut rounds: Vec<Rc<[At]>> = vec![outer.clone(); n];
        let loops: Vec<usize> = (0..n).filter(|&h| turns[h].is_some()).collect();
        self.turning |= !loops.is_empty();
        for b in 0..n {
            self.turns[heads[b] as usize] = turns[b].as_ref().map(|t| t.0.clone());
            let around = |own: bool| -> Rc<[At]> {
                let held = loops.iter().filter(|&&h| (own || h != b) && turns[h].as_ref().is_some_and(|t| t.1[b]));
                outer.iter().copied().chain(held.map(|&h| heads[h])).collect()
            };
            self.rounds[doors[b] as usize] = around(false);
            rounds[b] = around(true);
            self.rounds[heads[b] as usize] = rounds[b].clone();
        }
        self.f.end(entry, End::Jump(doors[0]));
        self.seal(entry);
        let mut waits: Vec<usize> = vec![0; n];
        for &b in &order {
            for &to in &outs[b] {
                waits[to] += 1;
            }
        }
        let mut done = vec![false; n];
        let mut left = 0;
        for &b in &order {
            if turns[b].is_some() {
                self.seal(doors[b]);
                self.f.end(doors[b], End::Jump(heads[b]));
            }
            if waits[b] == 0 {
                self.seal(heads[b]);
            }
            let door = |to: usize| if spot[to] > spot[b] { doors[to] } else { heads[to] };
            self.at = heads[b];
            self.round = rounds[b].clone();
            self.masks = held[b].unwrap_or(0);
            let body = &list[b];
            self.near = None;
            if let Some(q) = body.walk {
                self.walk(q)?;
            }
            self.near = shores[b].near.map(|near| near & !walked[b]);
            self.piece = body.id;
            self.note_picks();
            for inst in body.insts.iter() {
                self.offset = inst.offset;
                if self.counts_far(inst) {
                    self.torn.extend(shores[b].way);
                }
                self.near = self.near.map(|near| passed(near, inst, self.wave64));
                self.inst(inst).map_err(|why| why.at(inst))?;
            }
            match &body.term {
                Terminator::Jump(to) => {
                    if let Some(leave) = body.leaves {
                        self.depart(leave, shores[b].parts)?;
                    }
                    self.f.end(self.at, End::Jump(door(*to)));
                }
                Terminator::Branch { taken, not_taken, .. } if taken == not_taken => {
                    self.f.end(self.at, End::Jump(door(*taken)));
                }
                Terminator::Branch { cond_op, taken, not_taken } => {
                    let Cond::Op(name) = cond_op else { return refuse("a branch of merged programs") };
                    let (vote, on_true) = self.condition(name)?;
                    let exec = self.exec();
                    let (then, other) = if on_true { (*taken, *not_taken) } else { (*not_taken, *taken) };
                    let cond = self.way(vote, &list[then], shores[b].parts);
                    let told = self.f.paired && name.starts_with("s_cbranch_scc");
                    let (yes, no) = (self.block(), self.block());
                    self.f.end(self.at, End::If(cond, yes, no));
                    for (edge, to, on) in [(yes, then, true), (no, other, false)] {
                        self.seal(edge);
                        self.at = edge;
                        if cond == exec {
                            let known = self.f.yes(on);
                            self.define(Reg::Mask(EXEC), known);
                        }
                        if told {
                            let known = self.f.yes(on);
                            self.define(Reg::Scc, known);
                        }
                        self.f.end(edge, End::Jump(door(to)));
                    }
                }
                Terminator::End if out.is_some() => {
                    left |= self.masks;
                    self.f.end(self.at, End::Jump(out.unwrap()));
                }
                Terminator::End => {
                    self.finish_exports()?;
                    self.f.end(self.at, End::Stop);
                }
                _ => return refuse("a call or a jump through a register"),
            }
            done[b] = true;
            for &to in &outs[b] {
                waits[to] -= 1;
                if waits[to] == 0 && done[to] {
                    self.seal(heads[to]);
                }
            }
        }
        for &head in &heads {
            self.seal(head);
        }
        self.round = outer;
        if let Some(out) = out {
            self.seal(out);
            self.at = out;
            self.masks = left;
        }
        Ok(())
    }

    pub fn halved(&self) -> bool {
        self.wave64 && !self.pixel()
    }

    pub fn pixel(&self) -> bool {
        self.opts.stage == ShaderStage::Pixel
    }

    /// Whether this may touch a register past the program's own, of which a wave of 64 has one for both halves.
    fn shares(&self, name: &str, fields: &Fields) -> bool {
        let one_wave = self.f.paired && self.opts.workgroup_size.iter().map(|&n| n.max(1)).product::<u32>() == 64;
        one_wave
            && match fields {
                Fields::Valu(v) => name == "v_mov_b32" && v.sdwa.is_none(),
                Fields::Ds { gds, .. } => name == "ds_bpermute_b32" && !gds,
                _ => false,
            }
    }

    /// Each half has its own copy of a shared register, and both copies always hold the same. The console runs the lower
    /// half first, so an instruction that writes one runs for one half after the other, and the resting half takes the copy
    /// of the one that wrote.
    fn half_by_half(&mut self, reg: u8, name: &str, fields: &Fields) -> Result<(), Refused> {
        let onto = Operand::Scalar { code: EXEC, dwords: 1 };
        let exec = self.exec();
        for upper in [false, true] {
            let rows = if upper { 12 } else { 3 };
            if matches!(fields, Fields::Valu(Valu { dpp: Some(Dpp::Row { row_mask, .. }), .. }) if row_mask & rows == 0) || self.rests(exec, upper) {
                continue;
            }
            let (lane, half) = (self.lane(), self.f.word(32));
            let writes = self.f.b(Op::UCmp(if upper { Cmp::Ge } else { Cmp::Lt }), &[lane, half]);
            let on = self.f.and(exec, writes);
            self.write_mask(&onto, on);
            match fields {
                Fields::Valu(v) => self.valu(name, v)?,
                _ => self.shared(name, fields)?,
            }
            self.write_mask(&onto, exec);
            let start = self.opts.lds_bytes / 4 + 1;
            self.f.shared = Some(start + 32);
            let (last, start) = (self.f.word(31), self.f.word(start));
            let place = self.f.u(Op::And, &[lane, last]);
            let place = self.f.u(Op::IAdd, &[place, start]);
            let mine = self.read(Reg::Word(reg));
            let store = self.f.anchor(self.at, Op::StoreShared, Ty::None, &[place, mine]);
            self.f.only_where(store, Some(writes));
            let theirs = self.f.anchor(self.at, Op::LoadShared, Ty::U32, &[place]);
            let both = self.f.select(writes, mine, theirs);
            self.set(reg, both);
        }
        Ok(())
    }

    fn rests(&self, mask: V, upper: bool) -> bool {
        let args = self.f.args(mask);
        match self.f.op(mask) {
            Op::Const(0) => true,
            Op::LaneBit => args.get(usize::from(upper)).is_some_and(|&word| self.f.is(word, 0)),
            Op::UCmp(Cmp::Lt) => upper && self.f.op(args[0]) == Op::Input(Input::LaneInWave) && self.f.constant(args[1]).is_some_and(|n| n <= 32),
            Op::BAnd => args.iter().any(|&arg| self.rests(arg, upper)),
            _ => false,
        }
    }

    fn inst(&mut self, inst: &Instruction) -> Result<(), Refused> {
        let Some(name) = inst.name() else { return refuse("an instruction with no name") };
        let fields = inst.fields(self.wave64);
        let mut shared = None;
        if self.wave64 && self.opts.vgprs != 0 {
            let used = vgprs(&fields, name);
            let past = |reg: &u8| u16::from(*reg) >= self.opts.vgprs;
            if !used.relative && used.read.or(used.write).regs().any(|reg| past(&reg)) {
                if !self.shares(name, &fields) {
                    return refuse("a register both halves of the wave share");
                }
                shared = used.write.regs().find(past);
            }
        }
        self.ours();
        self.note_commit(inst.offset);
        self.coherent = match &fields {
            Fields::Buffer { cache, .. } | Fields::Flat { cache, .. } => cache.glc || cache.dlc && name.contains("_load_"),
            Fields::Image { op: ImageOp::Load { .. } | ImageOp::Store { .. }, cache, .. } => cache.glc,
            _ => false,
        };
        if let Some(load) = self.hit_load(inst.offset) {
            return self.hit_read(&fields, load);
        }
        if let Some(reg) = shared {
            return self.half_by_half(reg, name, &fields);
        }
        match &fields {
            Fields::Sop { dst, src, imm } => self.salu(name, dst.as_ref(), src, *imm),
            Fields::Sopp { imm } => self.sopp(name, *imm),
            Fields::Smem { cache, .. } if cache.glc => refuse("a scalar read past the cache"),
            Fields::Smem { data, base, offset, soffset, .. } => self.smem(inst, name, data.as_ref(), base, *offset, soffset),
            Fields::Valu(v) => self.valu(name, v),
            Fields::Vintrp { dst, src, attr } => self.interpolate(name, dst, src, attr),
            Fields::Ds { .. } => self.shared(name, &fields),
            Fields::Buffer { .. } => self.buffer(inst, name, &fields),
            Fields::Image { .. } if name.starts_with("image_bvh") => self.intersect(name, &fields),
            Fields::Image { .. } => self.image(inst, name, &fields),
            Fields::Flat { .. } => self.flat(name, &fields),
            Fields::Exp { target, src, compr, .. } if !self.pixel() => self.export_shape(*target, src, *compr),
            Fields::Exp { target, src, compr, done, vm } => self.export(*target, src, *compr, *done, *vm),
        }
    }
}

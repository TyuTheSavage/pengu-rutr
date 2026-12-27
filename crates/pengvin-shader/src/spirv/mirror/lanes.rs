use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use smallvec::SmallVec;

use crate::gfx10::effects::{self, Effects, Sgprs, Vgprs};
use crate::gfx10::{Encoding, Fields, ImageOp, Instruction, Operand};
use crate::spirv::cfg::{BasicBlock, Cfg, Cond, LiveScalars, Terminator};

const EXEC: usize = 126;
const CODES: usize = 128;
const SCC: u8 = 253;
const HEADER_WORDS: usize = 8;
const FIVE: u32 = 133;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) struct LaneImage {
    pub table: u8,
    pub key: u8,
    pub bytes: i32,
    pub scaled: bool,
}

type Term = u32;
type Args = SmallVec<[Term; 4]>;

const KEY: Term = 0;
const REMAINING: [Term; 2] = [1, 2];
const TURN: [Term; 2] = [3, 4];
const NEXT: [Term; 2] = [5, 6];
const SPENT: Term = 7;
const AGAIN: Term = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Same,
    Lane,
    Turn,
}

#[derive(Default)]
struct Terms {
    kinds: Vec<Kind>,
    ids: HashMap<(&'static str, u32, Args), Term>,
    made: Vec<(&'static str, u32, Args)>,
}

impl Terms {
    fn new() -> Self {
        let mut terms = Self::default();
        for id in 0..=AGAIN {
            let kind = if id == KEY { Kind::Lane } else { Kind::Turn };
            terms.push(kind, "", id, Args::new());
        }
        terms
    }

    fn push(&mut self, kind: Kind, name: &'static str, word: u32, args: Args) -> Term {
        let id = self.kinds.len() as Term;
        self.kinds.push(kind);
        self.ids.insert((name, word, args.clone()), id);
        self.made.push((name, word, args));
        id
    }

    fn of(&mut self, name: &'static str, word: u32, args: Args) -> Term {
        if let Some(&id) = self.ids.get(&(name, word, args.clone())) {
            return id;
        }
        let kind = if args.iter().any(|&a| self.kinds[a as usize] == Kind::Turn) {
            Kind::Turn
        } else if args.iter().any(|&a| self.kinds[a as usize] == Kind::Lane) {
            Kind::Lane
        } else {
            Kind::Same
        };
        self.push(kind, name, word, args)
    }

    fn number(&mut self, value: u32) -> Term {
        self.of("number", value, Args::new())
    }

    fn kind(&self, term: Term) -> Kind {
        self.kinds[term as usize]
    }

    fn both(&mut self, a: Term, b: Term) -> Term {
        if a == b { a } else { self.of("both", 0, Args::from_slice(&[a.min(b), a.max(b)])) }
    }

    fn either(&mut self, a: Term, b: Term) -> Term {
        let within = |terms: &Self, part: Term, whole: Term| {
            let (name, _, args) = &terms.made[part as usize];
            *name == "both" && args.contains(&whole)
        };
        if a == b || within(self, a, b) {
            b
        } else if within(self, b, a) {
            a
        } else {
            self.of("either", 0, Args::from_slice(&[a.min(b), a.max(b)]))
        }
    }

    fn exclusive(&mut self, a: Term, b: Term) -> Term {
        for (pair, other) in [(a, b), (b, a)] {
            if let ("exclusive", _, args) = &self.made[pair as usize] {
                if args[0] == other {
                    return args[1];
                }
                if args[1] == other {
                    return args[0];
                }
            }
        }
        self.of("exclusive", 0, Args::from_slice(&[a.min(b), a.max(b)]))
    }

    fn without(&mut self, a: Term, b: Term) -> Term {
        match (0..2).find(|&k| a == REMAINING[k] && b == TURN[k]) {
            Some(k) => NEXT[k],
            None => self.of("without", 0, Args::from_slice(&[a, b])),
        }
    }

    fn during_a_turn(&self, term: Term) -> bool {
        let (name, _, args) = &self.made[term as usize];
        TURN.contains(&term)
            || *name == "both" && args.iter().any(|a| TURN.contains(a)) && args.iter().all(|&a| TURN.contains(&a) || self.kind(a) == Kind::Same)
    }
}

#[derive(Clone)]
struct State {
    regs: [Term; CODES],
    scc: Term,
    spilled: BTreeMap<(u8, u8), Term>,
}

struct Walk<'a> {
    wave64: bool,
    terms: Terms,
    key: Option<(u8, usize)>,
    key_read: Option<Operand>,
    overwritten: Vgprs,
    loads: HashMap<Term, (u8, [Term; 2], i32, bool)>,
    images: Vec<(usize, LaneImage)>,
    dropped: HashSet<usize>,
    reads: Vec<(usize, Args)>,
    blocks: &'a [BasicBlock],
}

fn code(op: &Operand) -> Option<(usize, usize)> {
    match *op {
        Operand::Scalar { code, dwords } if usize::from(code) + usize::from(dwords) <= CODES => Some((code.into(), dwords.into())),
        _ => None,
    }
}

fn lane(op: Option<&Operand>) -> Option<u8> {
    match *op? {
        Operand::Const(c @ 128..=191) => Some(c - 128),
        Operand::Literal(v) if v < 64 => Some(v as u8),
        _ => None,
    }
}

impl Walk<'_> {
    fn read(&mut self, state: &mut State, op: &Operand, word: usize) -> Option<Term> {
        Some(match *op {
            Operand::Scalar { code: 125, .. } => self.terms.number(0),
            Operand::Scalar { code, .. } => *state.regs.get(usize::from(code) + word)?,
            Operand::Const(SCC) => state.scc,
            Operand::Const(c @ 128..=208 | c @ 240..=248) => self.terms.of("inline", u32::from(c) << 1 | word as u32, Args::new()),
            Operand::Literal(value) => self.terms.of("literal", value, Args::from_iter((word != 0).then_some(SPENT))),
            _ => return None,
        })
    }

    fn spill(&mut self, (reg, slot): (u8, u8)) -> Term {
        self.terms.of("spilled", u32::from(reg) << 8 | u32::from(slot), Args::new())
    }

    fn mask_words(&self) -> usize {
        1 + usize::from(self.wave64)
    }

    fn set_mask(&self, state: &mut State, value: [Term; 2]) {
        for k in 0..self.mask_words() {
            state.regs[EXEC + k] = value[k];
        }
    }

    fn mask(&self, state: &State) -> [Term; 2] {
        [state.regs[EXEC], if self.wave64 { state.regs[EXEC + 1] } else { TURN[1] }]
    }

    fn turning(&self, state: &State) -> bool {
        (0..self.mask_words()).all(|k| self.terms.during_a_turn(state.regs[EXEC + k]))
    }

    fn step(&mut self, state: &mut State, inst: &Instruction) -> Option<()> {
        let name = inst.name()?;
        if matches!(name, "s_waitcnt" | "s_nop" | "s_clause" | "s_inst_prefetch") {
            return Some(());
        }
        let fields = inst.fields(self.wave64);
        match &fields {
            Fields::Valu(v) => self.vector(state, inst, name, v, &fields),
            Fields::Sop { dst, src, imm } => self.scalar(state, inst, name, dst.as_ref(), src, *imm),
            Fields::Smem { data: Some(data), base, offset, soffset, cache } if *cache == Default::default() && name.contains("_load_dword") => {
                self.load(state, inst, name, data, base, *offset, soffset)
            }
            Fields::Image { op, rsrc, sampler, r128, .. } if !name.starts_with("image_bvh") && !matches!(op, ImageOp::Other) => {
                self.image(state, inst, rsrc, sampler.as_ref(), if *r128 { 4 } else { HEADER_WORDS }, &fields)
            }
            Fields::Buffer { lds: false, tfe: false, .. } if name.contains("_load_") => self.masked(state, inst, name, &fields),
            _ => None,
        }
    }

    fn vector(&mut self, state: &mut State, inst: &Instruction, name: &str, v: &crate::gfx10::Valu, fields: &Fields) -> Option<()> {
        match name {
            "v_readfirstlane_b32" => {
                let (at, 1) = code(v.dst.as_ref()?)? else { return None };
                let source @ Operand::Vector { reg, .. } = *v.src.first()? else { return None };
                if inst.encoding != Encoding::Vop1
                    || inst.words.len() != 1
                    || at >= 106
                    || self.key.is_some_and(|key| key != (reg, inst.offset))
                    || self.key_read.is_some()
                    || self.mask(state)[..self.mask_words()] != REMAINING[..self.mask_words()]
                    || self.overwritten.contains(reg)
                {
                    return None;
                }
                self.key = Some((reg, inst.offset));
                self.key_read = Some(source);
                self.dropped.insert(inst.offset);
                state.regs[at] = KEY;
                return Some(());
            }
            "v_cmpx_eq_i32" | "v_cmpx_eq_u32" => {
                let source = self.key_read?;
                let [a, b] = v.src[..] else { return None };
                let key = if a == source { b } else { a };
                if a != source && b != source
                    || self.read(state, &key, 0)? != KEY
                    || self.mask(state)[..self.mask_words()] != REMAINING[..self.mask_words()]
                    || (v.neg | v.abs) != 0
                    || v.sdwa.is_some()
                    || v.dpp.is_some()
                {
                    return None;
                }
                self.dropped.insert(inst.offset);
                self.set_mask(state, TURN);
                return Some(());
            }
            "v_writelane_b32" => {
                let Some(Operand::Vector { reg, .. }) = v.dst else { return None };
                let value = self.read(state, v.src.first()?, 0)?;
                if self.terms.kind(value) == Kind::Lane || self.key.is_some_and(|(key, _)| key == reg) {
                    return None;
                }
                state.spilled.insert((reg, lane(v.src.get(1))?), value);
                return Some(());
            }
            "v_readlane_b32" => {
                let (at, 1) = code(v.dst.as_ref()?)? else { return None };
                let Some(Operand::Vector { reg, .. }) = v.src.first() else { return None };
                let from = (*reg, lane(v.src.get(1))?);
                let value = *state.spilled.entry(from).or_insert_with(|| self.spill(from));
                *state.regs.get_mut(at)? = value;
                return Some(());
            }
            _ => {}
        }
        self.masked(state, inst, name, fields)
    }

    fn masked(&mut self, state: &mut State, inst: &Instruction, name: &str, fields: &Fields) -> Option<()> {
        let e = Effects::of(inst, fields, self.wave64);
        if !self.turning(state)
            || e.lanes.cross
            || e.vgpr.relative
            || e.sgpr.write.any()
            || e.exec.write
            || e.memory.write.any()
            || e.fence != Default::default()
            || name.starts_with("v_movrel")
            || state.spilled.keys().any(|&(reg, _)| e.vgpr.write.contains(reg) || e.vgpr.read.contains(reg))
        {
            return None;
        }
        let mut read = Args::new();
        for reg in e.sgpr.read.regs() {
            read.push(state.regs[reg]);
        }
        if e.scc.read {
            read.push(state.scc);
        }
        self.told(inst, read)?;
        self.overwritten = self.overwritten.or(e.vgpr.write);
        Some(())
    }

    fn told(&mut self, inst: &Instruction, read: Args) -> Option<()> {
        if read.iter().any(|&term| self.terms.kind(term) != Kind::Same) {
            return None;
        }
        self.reads.push((inst.offset, read));
        Some(())
    }

    fn image(&mut self, state: &mut State, inst: &Instruction, rsrc: &Operand, sampler: Option<&Operand>, words: usize, fields: &Fields) -> Option<()> {
        let (at, _) = code(rsrc)?;
        let header: Args = state.regs.get(at..at + words)?.into();
        let mut read = Args::new();
        if let Some(op) = sampler {
            let (at, dwords) = code(op)?;
            read.extend_from_slice(state.regs.get(at..at + dwords)?);
        }
        if header.iter().any(|&term| self.terms.kind(term) == Kind::Lane) {
            let &(first, base, bytes, scaled) = self.loads.get(&header[0])?;
            let (name, _, from) = self.terms.made[header[0] as usize].clone();
            for (k, &term) in header.iter().enumerate() {
                if self.terms.of(name, u32::from(first) + k as u32, from.clone()) != term {
                    return None;
                }
            }
            let (key, _) = self.key?;
            if first != 0 || self.overwritten.contains(key) {
                return None;
            }
            let table = (0..106 - 1).find(|&r| state.regs[r] == base[0] && state.regs[r + 1] == base[1])? as u8;
            read.extend(base);
            self.images.push((inst.offset, LaneImage { table, key, bytes, scaled }));
        } else {
            read.extend_from_slice(&header);
        }
        let written = effects::vgprs(fields, inst.name()?);
        if !self.turning(state) || state.spilled.keys().any(|&(reg, _)| written.write.contains(reg) || written.read.contains(reg)) {
            return None;
        }
        self.told(inst, read)?;
        self.overwritten = self.overwritten.or(written.write);
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(&mut self, state: &mut State, inst: &Instruction, name: &'static str, data: &Operand, base: &Operand, offset: i32, soffset: &Operand) -> Option<()> {
        let (at, dwords) = code(data)?;
        let mut args = Args::new();
        let (from, width) = code(base)?;
        args.extend_from_slice(state.regs.get(from..from + width)?);
        let table = [args[0], args[1]];
        args.push(self.read(state, soffset, 0)?);
        args.push(self.terms.number(offset as u32));
        let five = self.terms.of("inline", FIVE << 1, Args::new());
        let scaled = self.terms.of("s_lshl_b32", 0, Args::from_slice(&[KEY, five]));
        for k in 0..dwords {
            let word = self.terms.of(name, k as u32, args.clone());
            match self.terms.kind(word) {
                Kind::Turn => return None,
                Kind::Lane => {
                    if name != "s_load_dwordx8" || ![KEY, scaled].contains(&args[2]) || self.terms.kind(table[0]) != Kind::Same || self.terms.kind(table[1]) != Kind::Same {
                        return None;
                    }
                    self.loads.insert(word, (k as u8, table, offset, args[2] == scaled));
                    self.dropped.insert(inst.offset);
                }
                Kind::Same => {}
            }
            *state.regs.get_mut(at + k)? = word;
        }
        Some(())
    }

    fn scalar(&mut self, state: &mut State, inst: &Instruction, name: &'static str, dst: Option<&Operand>, src: &[Operand], imm: Option<u16>) -> Option<()> {
        let width = self.mask_words();
        let suffix = if self.wave64 { "_b64" } else { "_b32" };
        let base = name.strip_suffix(suffix);
        if let Some(how @ ("s_and_saveexec" | "s_or_saveexec" | "s_andn2_wrexec")) = base {
            let (at, dwords) = code(dst?)?;
            if dwords != width {
                return None;
            }
            for k in 0..width {
                let given = self.read(state, src.first()?, k)?;
                let mask = state.regs[EXEC + k];
                let (kept, next) = match how {
                    "s_and_saveexec" => (mask, self.terms.both(given, mask)),
                    "s_or_saveexec" => (mask, self.terms.either(given, mask)),
                    _ => {
                        let left = self.terms.without(given, mask);
                        (left, left)
                    }
                };
                *state.regs.get_mut(at + k)? = kept;
                state.regs[EXEC + k] = next;
            }
            state.scc = if state.regs[EXEC..EXEC + width] == NEXT[..width] { AGAIN } else { SPENT };
            return Some(());
        }
        if matches!(name, "s_mov_b32" | "s_mov_b64") {
            let (at, dwords) = code(dst?)?;
            let words: Args = (0..dwords).map(|k| self.read(state, src.first()?, k)).collect::<Option<_>>()?;
            state.regs.get_mut(at..at + dwords)?.copy_from_slice(&words);
            return Some(());
        }
        if let Some(how @ ("s_and" | "s_or" | "s_andn2")) = base
            && let (Some((at, dwords)), [a, b]) = (code(dst?), src)
            && dwords == width
        {
            let mut all = Args::new();
            for k in 0..width {
                let (a, b) = (self.read(state, a, k)?, self.read(state, b, k)?);
                all.push(match how {
                    "s_and" => self.terms.both(a, b),
                    "s_or" => self.terms.either(a, b),
                    _ => self.terms.without(a, b),
                });
            }
            state.scc = if all[..] == NEXT[..width] { AGAIN } else { self.terms.of("some", 0, all.clone()) };
            state.regs.get_mut(at..at + width)?.copy_from_slice(&all);
            return self.done(inst, &all);
        }
        if matches!(name, "s_xor_b32" | "s_xor_b64")
            && let (Some((at, dwords)), [a, b]) = (code(dst?), src)
        {
            let mut all = Args::new();
            for k in 0..dwords {
                let (a, b) = (self.read(state, a, k)?, self.read(state, b, k)?);
                all.push(self.terms.exclusive(a, b));
            }
            state.scc = self.terms.of("some", 0, all.clone());
            state.regs.get_mut(at..at + dwords)?.copy_from_slice(&all);
            return self.done(inst, &all);
        }
        let fields = inst.fields(self.wave64);
        let e = Effects::of(inst, &fields, self.wave64);
        if !matches!(inst.encoding, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk | Encoding::Sopc)
            || e.exec.write
            || e.lanes.cross
            || e.fence != Default::default()
            || name.starts_with("s_movrel")
            || name.starts_with("s_getpc")
            || name.starts_with("s_setreg")
            || name.starts_with("s_getreg")
            || name.starts_with("s_call")
            || name.starts_with("s_setpc")
            || name.starts_with("s_swappc")
        {
            return None;
        }
        let mut args = Args::new();
        for op in src {
            let dwords = code(op).map_or(1, |(_, dwords)| dwords);
            for k in 0..dwords {
                args.push(self.read(state, op, k)?);
            }
        }
        if name.starts_with("s_bitset") || name.starts_with("s_cmov") || imm.is_some() && !matches!(name, "s_movk_i32") {
            for reg in dst.and_then(code).map_or(0..0, |(at, dwords)| at..at + dwords) {
                args.push(*state.regs.get(reg)?);
            }
        }
        if e.scc.read {
            args.push(state.scc);
        }
        if let Some(imm) = imm {
            args.push(self.terms.number(imm.into()));
        }
        let mut made = Args::new();
        if let Some((at, dwords)) = dst.and_then(code) {
            for k in 0..dwords {
                let word = self.terms.of(name, k as u32, args.clone());
                *state.regs.get_mut(at + k)? = word;
                made.push(word);
            }
        }
        if e.scc.write {
            let word = self.terms.of(name, u32::MAX, args);
            state.scc = word;
            made.push(word);
        }
        self.done(inst, &made)
    }

    fn done(&mut self, inst: &Instruction, made: &[Term]) -> Option<()> {
        if made.iter().any(|&term| self.terms.kind(term) == Kind::Lane) {
            self.dropped.insert(inst.offset);
        }
        Some(())
    }

    fn turn(&mut self, state: &mut State, head: usize, back: Option<usize>) -> Option<State> {
        self.key_read = None;
        self.overwritten = Vgprs::NONE;
        self.images.clear();
        self.reads.clear();
        for inst in &self.blocks[head].insts {
            self.step(state, inst)?;
        }
        let again = match self.blocks[head].term {
            Terminator::Branch { cond_op: Cond::Op("s_cbranch_execnz"), .. } => {
                state.regs[EXEC..EXEC + self.mask_words()] == NEXT[..self.mask_words()]
            }
            _ => state.scc == AGAIN,
        };
        if !again || self.key_read.is_none() || self.images.is_empty() {
            return None;
        }
        let left = state.clone();
        for value in state.regs.iter_mut().chain(state.spilled.values_mut()) {
            if REMAINING.contains(value) {
                *value = SPENT;
            } else if let Some(k) = NEXT.iter().position(|next| next == value) {
                *value = REMAINING[k];
            }
        }
        state.scc = SPENT;
        if let Some(back) = back {
            for inst in &self.blocks[back].insts {
                let before = self.dropped.len();
                let spared = matches!(inst.name()?, "s_waitcnt" | "s_nop" | "s_clause" | "s_inst_prefetch");
                let fields = inst.fields(self.wave64);
                if !spared && !matches!(fields, Fields::Sop { .. }) && !matches!(inst.name()?, "v_readlane_b32" | "v_writelane_b32") {
                    return None;
                }
                self.step(state, inst)?;
                if self.dropped.len() != before {
                    return None;
                }
            }
        }
        (state.regs[EXEC..EXEC + self.mask_words()] == REMAINING[..self.mask_words()]).then_some(left)
    }
}

type Same = [Sgprs; 2];

fn follow(same: &mut Same, block: &BasicBlock, wave64: bool) {
    let words = 1 + usize::from(wave64);
    if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
        *same = [Sgprs::NONE; 2];
        return;
    }
    for inst in &block.insts {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let e = Effects::of(inst, &fields, wave64);
        let copy = match &fields {
            Fields::Sop { dst: Some(dst), src, .. } if matches!(name, "s_mov_b32" | "s_mov_b64") => {
                code(dst).zip(src.first().and_then(code)).filter(|((_, n), _)| *n == words).map(|((to, _), (from, _))| (to, from))
            }
            _ => None,
        };
        let copied = copy.filter(|&(_, from)| (0..words).all(|k| from + k == EXEC + k || same[k].has(from + k)));
        if e.exec.write {
            if copied.is_none() {
                *same = [Sgprs::NONE; 2];
            }
            if let Some((EXEC, from)) = copy {
                for (k, same) in same.iter_mut().enumerate().take(words) {
                    same.add(from + k);
                }
            }
            continue;
        }
        for same in same.iter_mut() {
            *same = same.minus(e.sgpr.write);
        }
        if let Some((to, _)) = copied {
            for (k, same) in same.iter_mut().enumerate().take(words) {
                same.add(to + k);
            }
        }
    }
}

fn holders(cfg: &Cfg, wave64: bool) -> Vec<Option<Same>> {
    let entries = cfg.propagate(
        [Sgprs::NONE; 2],
        |same, block| follow(same, block, wave64),
        |old, new| {
            let mut changed = false;
            for (old, new) in old.iter_mut().zip(new) {
                let both = old.and(*new);
                changed |= both != *old;
                *old = both;
            }
            changed
        },
    );
    entries
        .into_iter()
        .zip(&cfg.blocks)
        .map(|(entry, block)| {
            entry.map(|mut same| {
                follow(&mut same, block, wave64);
                same
            })
        })
        .collect()
}

fn spill_read(cfg: &Cfg, wave64: bool, start: usize, (vgpr, slot): (u8, u8)) -> bool {
    let mut seen = vec![false; cfg.blocks.len()];
    let mut todo = vec![start];
    while let Some(id) = todo.pop() {
        if std::mem::replace(&mut seen[id], true) {
            continue;
        }
        let block = &cfg.blocks[id];
        if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
            return true;
        }
        let mut ended = false;
        for inst in &block.insts {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(wave64);
            if let Fields::Valu(v) = &fields {
                let of = |op: Option<Operand>| matches!(op, Some(Operand::Vector { reg, .. }) if reg == vgpr);
                if name == "v_writelane_b32" && of(v.dst) {
                    match lane(v.src.get(1)) {
                        Some(at) if at == slot => {
                            ended = true;
                            break;
                        }
                        _ => continue,
                    }
                }
                if name == "v_readlane_b32" && of(v.src.first().copied()) {
                    match lane(v.src.get(1)) {
                        Some(at) if at != slot => continue,
                        _ => return true,
                    }
                }
            }
            let used = effects::vgprs(&fields, name);
            if used.relative || used.read.contains(vgpr) {
                return true;
            }
        }
        if !ended {
            todo.extend(cfg.successors(id));
        }
    }
    false
}

#[derive(Debug)]
pub(super) struct Opened {
    head: usize,
    back: Option<usize>,
    exit: usize,
    held: Same,
    dropped: HashSet<usize>,
    images: Vec<(usize, LaneImage)>,
}

fn open_one(cfg: &Cfg, wave64: bool, head: usize, preds: &[Vec<usize>], held: &[Option<Same>], live: &[LiveScalars]) -> Option<Opened> {
    let Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc1" | "s_cbranch_execnz"), taken, not_taken } = cfg.blocks[head].term else { return None };
    let back = (taken != head).then_some(taken);
    let returns = back.is_none_or(|back| matches!(cfg.blocks[back].term, Terminator::Jump(to) if to == head) && preds[back] == [head]);
    if !returns || not_taken == head || Some(not_taken) == back {
        return None;
    }
    let mut same = [Sgprs(u128::MAX); 2];
    for &from in preds[head].iter().filter(|&&p| p != head && Some(p) != back) {
        let out = held[from]?;
        for (all, one) in same.iter_mut().zip(out) {
            *all = all.and(one);
        }
    }
    let mut walk = Walk {
        wave64,
        terms: Terms::new(),
        key: None,
        key_read: None,
        overwritten: Vgprs::NONE,
        loads: HashMap::new(),
        images: Vec::new(),
        dropped: HashSet::new(),
        reads: Vec::new(),
        blocks: &cfg.blocks,
    };
    let mut state = State { regs: [0; CODES], scc: SPENT, spilled: BTreeMap::new() };
    for (code, reg) in state.regs.iter_mut().enumerate() {
        *reg = walk.terms.of("entry", code as u32, Args::new());
    }
    let written = [Some(head), back].into_iter().flatten().flat_map(|id| &cfg.blocks[id].insts).fold(Sgprs::NONE, |all, inst| {
        all.or(effects::operands(&inst.fields(wave64), inst.name().unwrap_or("")).write)
    });
    for k in 0..walk.mask_words() {
        state.regs[EXEC + k] = REMAINING[k];
        for reg in same[k].and(written).and(Sgprs::ALLOCATABLE).regs() {
            state.regs[reg] = REMAINING[k];
        }
    }
    let first = walk.turn(&mut state, head, back)?;
    let reads = std::mem::take(&mut walk.reads);
    let images = std::mem::take(&mut walk.images);
    let second = walk.turn(&mut state, head, back)?;
    if walk.reads != reads || walk.images != images {
        return None;
    }
    let ends = |walk: &Walk<'_>, a: Term, b: Term| a == b && (walk.terms.kind(a) == Kind::Same || NEXT.contains(&a));
    if live[not_taken].scc && first.scc != AGAIN && !ends(&walk, first.scc, second.scc) {
        return None;
    }
    if !live[not_taken].regs.regs().all(|reg| ends(&walk, first.regs[reg], second.regs[reg])) {
        return None;
    }
    for (&at, &value) in &second.spilled {
        let before = first.spilled.get(&at).copied().unwrap_or_else(|| walk.spill(at));
        if !ends(&walk, before, value) && spill_read(cfg, wave64, not_taken, at) {
            return None;
        }
    }
    Some(Opened { head, back, exit: not_taken, held: same, dropped: walk.dropped, images })
}

pub(super) fn find(cfg: &Cfg, wave64: bool) -> Vec<Opened> {
    let looks = |block: &BasicBlock| {
        matches!(block.term, Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc1" | "s_cbranch_execnz"), .. })
            && block.insts.iter().any(|inst| inst.encoding == Encoding::Mimg)
            && block.insts.iter().any(|inst| matches!(inst.name(), Some("v_cmpx_eq_i32" | "v_cmpx_eq_u32")))
    };
    if cfg.uses_dynamic_vgprs || !cfg.blocks.iter().any(looks) {
        return Vec::new();
    }
    let mut preds = vec![Vec::new(); cfg.blocks.len()];
    for id in 0..cfg.blocks.len() {
        for to in cfg.successors(id) {
            if !preds[to].contains(&id) {
                preds[to].push(id);
            }
        }
    }
    let held = holders(cfg, wave64);
    let (live, _) = cfg.compute_sgpr_liveness(wave64);
    cfg.blocks
        .iter()
        .filter(|block| looks(block))
        .filter_map(|block| open_one(cfg, wave64, block.id, &preds, &held, &live))
        .collect()
}

pub(super) fn describe(cfg: &Cfg, opened: &Opened) -> String {
    let at = |id: usize| format!("{:x}", cfg.blocks[id].offset);
    let held: Vec<usize> = opened.held[0].and(Sgprs::ALLOCATABLE).regs().collect();
    let dropped: Vec<String> = opened.dropped.iter().map(|at| format!("{at:x}")).collect();
    let images: Vec<String> = opened
        .images
        .iter()
        .map(|(at, i)| format!("{at:x}/{}/{}/{}/{}", i.table, i.key, i.bytes, u8::from(i.scaled)))
        .collect();
    let back = opened.back.map_or("-".into(), at);
    format!("opened {} {back} {} {held:?} {} {}", at(opened.head), at(opened.exit), dropped.join(","), images.join(",")).replace(", ", ",")
}

pub(in crate::spirv) fn open(cfg: &mut Cow<'_, Cfg>, wave64: bool) {
    let opened = find(cfg, wave64);
    if opened.is_empty() {
        return;
    }
    let cfg = cfg.to_mut();
    for Opened { head, back, exit, dropped, images, .. } in opened {
        let block = &mut cfg.blocks[head];
        block.insts.retain(|inst| !dropped.contains(&inst.offset));
        block.term = Terminator::Jump(exit);
        if let Some(back) = back {
            cfg.blocks[back].insts.clear();
            cfg.blocks[back].term = Terminator::Jump(exit);
        }
        cfg.lane_images.extend(images);
    }
}

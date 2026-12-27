use std::collections::{BTreeSet, HashMap};

use super::cfg::{Cfg, Cond, Terminator};
use super::execflow::{LaneReg, const_lane};
use super::mask_views::{self, Form, MaskViews};
use crate::ir::predicates::{Bit, Predicates};
use crate::gfx10::effects::{Effects, Vgprs};
use crate::gfx10::{Fields, Instruction, NULL, Operand};

const ROOM: usize = 1 << 21;
const WIDTHS: [usize; 2] = [48, 12];
const EXEC: usize = 126;
const VCC: usize = 106;
const SCC: u16 = 129;
const SLOTS: u16 = 130;

type Range = (Bit, Bit);

const UNKNOWN: Range = (0, 1);

#[derive(Clone, Copy)]
struct Assign {
    test: u16,
    range: Range,
}

#[derive(Default)]
struct Step {
    assigns: Vec<Assign>,
    gone: Vec<u16>,
    masks: Vec<(usize, Bit)>,
    kills: Vec<usize>,
    flows: Vec<(usize, Option<usize>, Bit)>,
    seen_active: Vgprs,
    seen_all: Vgprs,
    defined: Vgprs,
    written: Vgprs,
    pure: bool,
}

#[derive(Default)]
pub(super) struct ThreadMasks {
    unmasked: HashMap<usize, Vgprs>,
    full: HashMap<usize, bool>,
    dead: HashMap<(usize, usize), Vgprs>,
    idle_masks: HashMap<(usize, usize), Vec<usize>>,
    known: HashMap<(usize, usize), bool>,
    unused: HashMap<usize, Vec<usize>>,
}

impl ThreadMasks {
    pub(super) fn unmasked(&self, offset: usize) -> Vgprs {
        self.unmasked.get(&offset).copied().unwrap_or_default()
    }

    pub(super) fn full(&self, offset: usize) -> bool {
        self.full.get(&offset).copied().unwrap_or(false)
    }

    pub(super) fn dead(&self, from: usize, to: usize) -> Vgprs {
        self.dead.get(&(from, to)).copied().unwrap_or_default()
    }

    pub(super) fn idle_masks(&self, from: usize, to: usize) -> &[usize] {
        self.idle_masks.get(&(from, to)).map_or(&[], Vec::as_slice)
    }

    pub(super) fn known(&self, at: usize, base: usize) -> Option<bool> {
        self.known.get(&(at, base)).copied()
    }

    pub(super) fn unused(&self, offset: usize, base: usize) -> bool {
        self.unused.get(&offset).is_some_and(|list| list.contains(&base))
    }

    fn agree(&mut self, other: &Self) {
        for (at, regs) in &mut self.unmasked {
            *regs = regs.and(other.unmasked(*at));
        }
        for (at, full) in &mut self.full {
            *full &= other.full(*at);
        }
        for (&(from, to), regs) in &mut self.dead {
            *regs = regs.and(other.dead(from, to));
        }
        for (&(from, to), list) in &mut self.idle_masks {
            list.retain(|base| other.idle_masks(from, to).contains(base));
        }
        for (&at, list) in &mut self.unused {
            list.retain(|&base| other.unused(at, base));
        }
        self.known.retain(|key, value| other.known.get(key) == Some(value));
    }
}

pub(super) const fn block_end(block: usize) -> usize {
    usize::MAX - block
}

pub(super) struct Facts<'a> {
    pub wave64: bool,
    pub pixel: bool,
    pub starts_full: bool,
    pub lane_regs: &'a HashMap<u8, LaneReg>,
    pub shared_from: u16,
    pub views: Option<&'a MaskViews>,
}

pub(super) fn analyze(cfg: &Cfg, facts: &Facts<'_>) -> Option<ThreadMasks> {
    if cfg.uses_dynamic_vgprs
        || cfg.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
                || b.insts.iter().any(|i| {
                    i.name().is_none_or(|n| n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx"))
                })
        })
    {
        return None;
    }
    let edges = Edges::new(cfg, facts);
    let half = |half: usize| WIDTHS.into_iter().find_map(|widest| View::new(cfg, facts, &edges, half, widest)?.solve());
    let mut masks = half(0)?;
    if facts.wave64 {
        masks.agree(&half(1)?);
    }
    Some(masks)
}

struct Edges {
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    order: Vec<usize>,
    live: Vec<Vec<u16>>,
}

impl Edges {
    fn new(cfg: &Cfg, facts: &Facts<'_>) -> Self {
        let n = cfg.blocks.len();
        let succs: Vec<Vec<usize>> = (0..n).map(|b| cfg.successors(b)).collect();
        let mut preds = vec![Vec::new(); n];
        for (b, next) in succs.iter().enumerate() {
            for &s in next {
                preds[s].push(b);
            }
        }
        let mut post = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![(0, 0)];
        seen[0] = true;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            if let Some(&s) = succs[b].get(*i) {
                *i += 1;
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        let mut order = vec![0; n];
        for (at, &b) in post.iter().rev().enumerate() {
            order[b] = at;
        }
        let (scalars, _) = cfg.compute_sgpr_liveness(facts.wave64);
        let live = (0..n)
            .map(|b| {
                let mut tests: Vec<u16> = (0..128)
                    .filter(|&w| match facts.views {
                        _ if w >= EXEC => true,
                        Some(views) => views.lane_in(b, w) || facts.wave64 && w > 0 && views.lane_in(b, w - 1),
                        None => scalars[b].regs.has(w),
                    })
                    .map(word)
                    .collect();
                if scalars[b].scc {
                    tests.push(SCC);
                }
                tests
            })
            .collect();
        Self { succs, preds, order, live }
    }
}

struct View<'a> {
    cfg: &'a Cfg,
    facts: &'a Facts<'a>,
    edges: &'a Edges,
    half: usize,
    widest: usize,
    bits: Predicates,
    exec: Bit,
    slots: HashMap<(u8, u8), u16>,
    steps: Vec<Vec<Step>>,
    fixes: HashMap<usize, Vec<Assign>>,
    control: BTreeSet<u16>,
}

fn word(code: usize) -> u16 {
    code as u16 + 1
}

impl<'a> View<'a> {
    fn new(cfg: &'a Cfg, facts: &'a Facts<'a>, edges: &'a Edges, half: usize, widest: usize) -> Option<Self> {
        let mut bits = Predicates::with_room(ROOM);
        let exec = bits.test(word(EXEC + half))?;
        let mut view = Self {
            cfg, facts, edges, half, widest, bits, exec,
            slots: HashMap::new(), steps: Vec::new(), fixes: HashMap::new(), control: BTreeSet::new(),
        };
        if let Some(views) = facts.views {
            for base in 128..views.bases() {
                view.slots.insert(views.slot(base)?, SLOTS + (base - 128) as u16);
            }
        }
        for block in &cfg.blocks {
            let reductions = super::reduce::plan(&block.insts, facts.wave64);
            let mut steps = Vec::with_capacity(block.insts.len());
            for (k, inst) in block.insts.iter().enumerate() {
                let mut step = view.step(inst, reductions.contains_key(&k))?;
                if let Some(views) = facts.views {
                    view.mask_flow(&mut step, views, block.id, k, inst.offset)?;
                }
                steps.push(step);
            }
            view.steps.push(steps);
            if let Some(split) = facts.views.and_then(|v| v.split(block.id)) {
                let mut fixes = Vec::new();
                for &(base, bit) in &split.fixes {
                    let test = view.base(base);
                    let old = view.bits.test(test)?;
                    let new = view.value(bit)?;
                    let low = view.bits.and(old, new.0)?;
                    let high = view.bits.either(old, new.1)?;
                    fixes.push(Assign { test, range: (low, high) });
                }
                view.fixes.insert(block.id, fixes);
            }
        }
        view.keep_control();
        Some(view)
    }

    fn base(&self, base: usize) -> u16 {
        if base < 128 { word(base + self.half) } else { SLOTS + (base - 128) as u16 }
    }

    fn value(&mut self, bit: mask_views::Bit) -> Option<Range> {
        Some(match bit {
            mask_views::Bit::Is(base) => {
                let test = self.base(base);
                let bit = self.bits.test(test)?;
                (bit, bit)
            }
            mask_views::Bit::Clear => (0, 0),
            mask_views::Bit::Set => (1, 1),
            mask_views::Bit::Any => UNKNOWN,
        })
    }

    fn mask_flow(&mut self, step: &mut Step, views: &MaskViews, block: usize, at: usize, offset: usize) -> Option<()> {
        for &w in views.written(block, at) {
            step.kills.push(w);
            if self.facts.wave64 && w > 0 && w < 128 {
                step.kills.push(w - 1);
            }
        }
        for &base in views.lane_reads(block, at) {
            step.masks.push((base, self.exec));
        }
        for used in views.uses(block, at, offset) {
            if used.form == Form::Word || used.logic.is_empty() {
                continue;
            }
            let [a, b] = [0, 1].map(|k| used.args[k]);
            let ranges = [self.value(a.unwrap_or(mask_views::Bit::Any))?, self.value(b.unwrap_or(mask_views::Bit::Any))?];
            let scc = self.bits.test(SCC)?;
            let matter = |k: usize| {
                let (low, high) = ranges[1 - k];
                let inverted = matches!((used.logic, k), ("andn2" | "orn2", 0) | ("andn1" | "orn1", 1));
                let (low, high) = if inverted { (high ^ 1, low ^ 1) } else { (low, high) };
                match used.logic {
                    "and" | "nand" | "andn1" | "andn2" => high,
                    "or" | "nor" | "orn1" | "orn2" => low ^ 1,
                    "cselect" | "cmov" => scc ^ k as Bit,
                    _ => 1,
                }
            };
            for (k, arg) in [a, b].into_iter().enumerate() {
                if let Some(mask_views::Bit::Is(base)) = arg
                    && base != EXEC
                {
                    let into = if used.whole || used.step || used.dst == Some(EXEC) || used.logic == "wqm" { None } else { used.dst };
                    step.flows.push((base, into, matter(k)));
                }
            }
        }
        Some(())
    }

    fn keep_control(&mut self) {
        let mut control = BTreeSet::from([word(EXEC + self.half)]);
        for block in &self.cfg.blocks {
            if let Some(split) = self.facts.views.and_then(|v| v.split(block.id)) {
                control.insert(self.base(split.test));
            } else if let Terminator::Branch { cond_op: Cond::Op(op), .. } = block.term {
                if op.starts_with("s_cbranch_vcc") {
                    control.insert(word(VCC + self.half));
                } else if op.starts_with("s_cbranch_scc") {
                    control.insert(SCC);
                }
            }
        }
        let mut before = 0;
        while control.len() != before {
            before = control.len();
            for assign in self.steps.iter().flatten().flat_map(|s| &s.assigns).chain(self.fixes.values().flatten()) {
                if control.contains(&assign.test) {
                    self.bits.support(assign.range.0, &mut control);
                    self.bits.support(assign.range.1, &mut control);
                }
            }
        }
        for step in self.steps.iter_mut().flatten() {
            step.assigns.retain(|a| control.contains(&a.test));
            for matter in step.flows.iter_mut().map(|f| &mut f.2) {
                let mut tests = BTreeSet::new();
                self.bits.support(*matter, &mut tests);
                if !tests.is_subset(&control) {
                    *matter = 1;
                }
            }
        }
        for fixes in self.fixes.values_mut() {
            fixes.retain(|a| control.contains(&a.test));
        }
        self.control = control;
        self.mark_ends();
    }

    fn mark_ends(&mut self) {
        for b in 0..self.steps.len() {
            let mut live: BTreeSet<u16> = self.edges.succs[b]
                .iter()
                .flat_map(|&s| self.edges.live[s].iter().copied())
                .chain(self.slots.values().copied())
                .chain([word(EXEC + self.half), SCC, word(VCC + self.half)])
                .filter(|t| self.control.contains(t))
                .collect();
            if let Some(split) = self.facts.views.and_then(|v| v.split(b)) {
                live.insert(self.base(split.test));
                live.extend(split.fixes.iter().filter_map(|f| match f.1 {
                    mask_views::Bit::Is(base) => Some(self.base(base)),
                    _ => None,
                }));
            }
            for step in self.steps[b].iter_mut().rev() {
                let mut read = BTreeSet::new();
                for assign in &step.assigns {
                    self.bits.support(assign.range.0, &mut read);
                    self.bits.support(assign.range.1, &mut read);
                }
                let known = step.masks.iter().map(|m| m.0).chain(step.flows.iter().map(|f| f.0));
                read.extend(known.map(|base| if base < 128 { word(base + self.half) } else { SLOTS + (base - 128) as u16 }));
                for matter in step.flows.iter().map(|f| f.2) {
                    self.bits.support(matter, &mut read);
                }
                let written = step.assigns.iter().map(|a| a.test);
                step.gone = written.clone().chain(read.iter().copied()).filter(|t| !live.contains(t)).collect();
                step.gone.sort_unstable();
                step.gone.dedup();
                for test in written {
                    live.remove(&test);
                }
                live.extend(read.into_iter().filter(|t| self.control.contains(t)));
            }
        }
    }

    fn pass(&mut self, set: Bit, step: &Step) -> Option<Bit> {
        let mut set = if step.assigns.is_empty() { set } else { self.after(set, &step.assigns, &step.assigns)? };
        for &test in &step.gone {
            set = self.bits.without(set, test)?;
        }
        if step.assigns.is_empty() { Some(set) } else { self.shrink(set) }
    }

    fn lane_slot(&self, reg: &Operand, lane: &Operand) -> Option<u16> {
        let Operand::Vector { reg, .. } = *reg else { return None };
        self.facts.lane_regs.get(&reg).filter(|r| r.pure)?;
        self.slots.get(&(reg, const_lane(lane, self.facts.wave64)?)).copied()
    }

    fn source(&mut self, op: &Operand, part: usize) -> Option<Range> {
        let exact = |bit: Bit| Some((bit, bit));
        match *op {
            Operand::Scalar { code: NULL, .. } => exact(0),
            Operand::Scalar { code, dwords } => {
                let at = usize::from(code) + part;
                if part >= usize::from(dwords) {
                    exact(0)
                } else if at < 128 {
                    let bit = self.bits.test(word(at))?;
                    exact(bit)
                } else {
                    Some(UNKNOWN)
                }
            }
            Operand::Const(128) | Operand::Literal(0) => exact(0),
            Operand::Const(193) => exact(1),
            Operand::Literal(u32::MAX) if part == 0 => exact(1),
            Operand::Literal(_) if part == 1 => exact(0),
            Operand::Const(129..=192) if part == 1 => exact(0),
            Operand::Const(194..=208) if part == 1 => exact(1),
            _ => Some(UNKNOWN),
        }
    }

    fn and(&mut self, a: Range, b: Range) -> Option<Range> {
        Some((self.bits.and(a.0, b.0)?, self.bits.and(a.1, b.1)?))
    }

    fn logic(&mut self, op: &str, a: Range, b: Range) -> Option<Range> {
        let not = |r: Range| (r.1 ^ 1, r.0 ^ 1);
        Some(match op {
            "mov" => a,
            "not" => not(a),
            "and" => self.and(a, b)?,
            "nand" => not(self.and(a, b)?),
            "andn2" => self.and(a, not(b))?,
            "andn1" => self.and(not(a), b)?,
            "or" => not(self.and(not(a), not(b))?),
            "nor" => self.and(not(a), not(b))?,
            "orn2" => not(self.and(not(a), b)?),
            "orn1" => not(self.and(a, not(b))?),
            "xor" | "xnor" => {
                let left = self.and(a, not(b))?;
                let right = self.and(not(a), b)?;
                let xor = not(self.and(not(left), not(right))?);
                if op == "xor" { xor } else { not(xor) }
            }
            _ => UNKNOWN,
        })
    }

    fn scalar(&mut self, name: &str, dst: Option<Operand>, src: &[Operand], out: &mut Vec<Assign>) -> Option<()> {
        let (base, words) = match (name.strip_suffix("_b32"), name.strip_suffix("_b64")) {
            (Some(base), _) => (base, 1),
            (_, Some(base)) => (base, 2),
            _ => return Some(()),
        };
        let Some(op) = base.strip_prefix("s_") else { return Some(()) };
        let code = match dst {
            Some(Operand::Scalar { code, .. }) => usize::from(code),
            _ => return Some(()),
        };
        let mut nonzero = 0;
        let mut sets_scc = false;
        for part in 0..words {
            let a = match src.first() {
                Some(op) => self.source(op, part)?,
                None => UNKNOWN,
            };
            let exec = self.bits.test(word(EXEC + part))?;
            let mut put = |code: usize, range: Range| {
                if code + part < 128 && code != usize::from(NULL) {
                    out.push(Assign { test: word(code + part), range });
                }
            };
            if let Some((op, saves)) = op.strip_suffix("_saveexec").map(|op| (op, true))
                .or_else(|| op.strip_suffix("_wrexec").map(|op| (op, false)))
            {
                let next = self.logic(op, a, (exec, exec))?;
                put(EXEC, next);
                if code != EXEC {
                    put(code, if saves { (exec, exec) } else { next });
                }
                nonzero = self.bits.either(nonzero, next.0)?;
                sets_scc = true;
                continue;
            }
            let b = match src.get(1) {
                Some(op) => self.source(op, part)?,
                None => UNKNOWN,
            };
            let range = match op {
                "mov" => a,
                "not" | "and" | "nand" | "andn2" | "or" | "nor" | "orn2" | "xor" | "xnor" => {
                    let range = self.logic(op, a, b)?;
                    nonzero = self.bits.either(nonzero, range.0)?;
                    sets_scc = true;
                    range
                }
                "wqm" => {
                    nonzero = self.bits.either(nonzero, a.0)?;
                    sets_scc = true;
                    (a.0, 1)
                }
                "cselect" | "cmov" => {
                    let scc = self.bits.test(SCC)?;
                    let b = if op == "cmov" {
                        let old = self.bits.test(word(code + part))?;
                        (old, old)
                    } else {
                        b
                    };
                    (self.bits.choose(scc, a.0, b.0)?, self.bits.choose(scc, a.1, b.1)?)
                }
                _ => UNKNOWN,
            };
            put(code, range);
        }
        if sets_scc {
            out.push(Assign { test: SCC, range: (nonzero, 1) });
        }
        Some(())
    }

    fn step(&mut self, inst: &Instruction, reduces: bool) -> Option<Step> {
        let name = inst.name()?;
        let wave64 = self.facts.wave64;
        let fields = inst.fields(wave64);
        let e = Effects::of(inst, &fields, wave64);
        let mut assigns = Vec::new();
        match &fields {
            Fields::Sop { dst, src, .. } => self.scalar(name, *dst, src, &mut assigns)?,
            Fields::Valu(v) => {
                let lanes = |view: &mut Self, op: &Operand, out: &mut Vec<Assign>| {
                    if let Operand::Scalar { code, .. } = *op
                        && code != NULL
                    {
                        for part in 0..1 + usize::from(wave64) {
                            let exec = view.bits.test(word(EXEC + part))?;
                            let test = word(usize::from(code) + part);
                            if usize::from(code) + part < 128 && !out.iter().any(|a| a.test == test) {
                                out.push(Assign { test, range: (0, exec) });
                            }
                        }
                    }
                    Some(())
                };
                match name {
                    "v_writelane_b32" => {
                        if let (Some(dst), [value, lane]) = (&v.dst, v.src.as_slice())
                            && let Some(slot) = self.lane_slot(dst, lane)
                        {
                            let range = self.source(value, 0)?;
                            assigns.push(Assign { test: slot, range });
                        }
                    }
                    "v_readlane_b32" => {
                        if let (Some(Operand::Scalar { code, .. }), [reg, lane]) = (v.dst, v.src.as_slice())
                            && let Some(slot) = self.lane_slot(reg, lane)
                            && code < 128 && code != NULL
                        {
                            let bit = self.bits.test(slot)?;
                            assigns.push(Assign { test: word(usize::from(code)), range: (bit, bit) });
                        }
                    }
                    "v_readfirstlane_b32" => {}
                    _ => {
                        if name.starts_with("v_cmpx_") {
                            lanes(self, &Operand::Scalar { code: EXEC as u8, dwords: 2 }, &mut assigns)?;
                        } else {
                            for op in v.dst.iter().chain(&v.carry) {
                                lanes(self, op, &mut assigns)?;
                            }
                            if v.carry.is_none() && name.contains("_co_") {
                                lanes(self, &Operand::Scalar { code: VCC as u8, dwords: 2 }, &mut assigns)?;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        let mut written = e.sgpr.write;
        if e.exec.write {
            written = written.or(e.exec.regs);
        }
        for reg in written.regs() {
            if reg != usize::from(NULL) && !assigns.iter().any(|a| a.test == word(reg)) {
                assigns.push(Assign { test: word(reg), range: UNKNOWN });
            }
        }
        if e.scc.write && !assigns.iter().any(|a| a.test == SCC) {
            assigns.push(Assign { test: SCC, range: UNKNOWN });
        }
        let lane_only = matches!(name, "v_writelane_b32" | "v_readlane_b32")
            && matches!(&fields, Fields::Valu(v) if {
                let reg = if name == "v_writelane_b32" { v.dst } else { v.src.first().copied() };
                matches!(reg, Some(Operand::Vector { reg, .. }) if self.facts.lane_regs.get(&reg).is_some_and(|r| r.pure))
            });
        if lane_only {
            return Some(Step { assigns, ..Step::default() });
        }
        let vgpr = e.vgpr;
        let mut seen_all = if reduces {
            vgpr.read.or(vgpr.write)
        } else if self.facts.pixel {
            vgpr.cross.or(vgpr.quad)
        } else {
            vgpr.cross
        };
        if let Fields::Valu(v) = &fields
            && !reduces
            && let Some(crate::gfx10::Dpp::Row { fi: false, .. } | crate::gfx10::Dpp::Lanes { fi: false, .. }) = v.dpp
            && !self.facts.pixel
        {
            seen_all = Vgprs::NONE;
        }
        let defined = if reduces { Vgprs::NONE } else { vgpr.def };
        Some(Step {
            pure: matches!(&fields, Fields::Valu(v) if matches!(v.dst, Some(Operand::Vector { .. })) && v.carry.is_none())
                && assigns.is_empty()
                && !e.lanes.cross
                && !reduces,
            assigns,
            seen_active: vgpr.read.or(vgpr.write.minus(defined)),
            seen_all,
            defined,
            written: vgpr.write,
            ..Step::default()
        })
    }

    fn before(&mut self, after: Bit, assigns: &[Assign]) -> Option<Bit> {
        let Some((first, rest)) = assigns.split_first() else { return Some(after) };
        let set = self.bits.given(after, first.test, true)?;
        let clear = self.bits.given(after, first.test, false)?;
        if set == clear {
            return self.before(set, rest);
        }
        let set = self.before(set, rest)?;
        let clear = self.before(clear, rest)?;
        let set = self.bits.and(set, first.range.1)?;
        let clear = self.bits.and(clear, first.range.0 ^ 1)?;
        self.bits.either(set, clear)
    }

    fn after(&mut self, before: Bit, assigns: &[Assign], all: &[Assign]) -> Option<Bit> {
        if before == 0 {
            return Some(0);
        }
        let Some((first, rest)) = assigns.split_first() else {
            return all.iter().try_fold(before, |set, a| self.bits.without(set, a.test));
        };
        if first.range == UNKNOWN {
            return self.after(before, rest, all);
        }
        let set = self.bits.and(before, first.range.1)?;
        let clear = self.bits.and(before, first.range.0 ^ 1)?;
        let set = self.after(set, rest, all)?;
        let clear = self.after(clear, rest, all)?;
        let test = self.bits.test(first.test)?;
        self.bits.choose(test, set, clear)
    }

    fn edge(&mut self, from: usize, to: usize) -> Option<Bit> {
        if let Some(split) = self.facts.views.and_then(|v| v.split(from)) {
            let test = self.base(split.test);
            return Some(self.bits.test(test)? ^ Bit::from(to == split.exit));
        }
        let Terminator::Branch { cond_op: Cond::Op(op), taken, not_taken } = self.cfg.blocks[from].term else {
            return Some(1);
        };
        if taken == not_taken {
            return Some(1);
        }
        let jumps = to == taken;
        Some(match op {
            "s_cbranch_execz" if jumps => self.exec ^ 1,
            "s_cbranch_execnz" if !jumps => self.exec ^ 1,
            "s_cbranch_vccz" if jumps => self.bits.test(word(VCC + self.half))? ^ 1,
            "s_cbranch_vccnz" if !jumps => self.bits.test(word(VCC + self.half))? ^ 1,
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                self.bits.test(SCC)? ^ Bit::from((op == "s_cbranch_scc0") == jumps)
            }
            _ => 1,
        })
    }

    fn fixes(&self, from: usize, to: usize) -> Vec<Assign> {
        match self.facts.views.and_then(|v| v.split(from)) {
            Some(split) if split.exit == to => self.fixes.get(&from).cloned().unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn along(&mut self, from: usize, to: usize, leave: Bit) -> Option<Bit> {
        let edge = self.edge(from, to)?;
        let along = self.bits.and(leave, edge)?;
        let fixes = self.fixes(from, to);
        if fixes.is_empty() { Some(along) } else { self.after(along, &fixes, &fixes) }
    }

    fn trim(&mut self, mut set: Bit, block: usize) -> Option<Bit> {
        let mut tests = BTreeSet::new();
        let mut size = self.bits.support(set, &mut tests);
        for &test in &tests {
            if test < SLOTS && !self.edges.live[block].contains(&test) {
                set = self.bits.without(set, test)?;
                size = usize::MAX;
            }
        }
        if size <= self.widest {
            return Some(set);
        }
        self.shrink(set)
    }

    fn shrink(&mut self, mut set: Bit) -> Option<Bit> {
        let mut tests = BTreeSet::new();
        loop {
            tests.clear();
            if self.bits.support(set, &mut tests) <= self.widest {
                return Some(set);
            }
            let test = *tests.iter().find(|&&t| t != word(EXEC + self.half))?;
            set = self.bits.without(set, test)?;
        }
    }

    fn solve(mut self) -> Option<ThreadMasks> {
        let cfg = self.cfg;
        let edges = self.edges;
        let n = cfg.blocks.len();
        let steps = std::mem::take(&mut self.steps);
        let start = if self.facts.starts_full { self.exec } else { 1 };

        let mut reach: Vec<Option<Bit>> = vec![None; n];
        let mut leave: Vec<Bit> = vec![0; n];
        reach[0] = Some(start);
        let mut work = BTreeSet::from([(edges.order[0], 0)]);
        while let Some((_, b)) = work.pop_first() {
            let mut set = reach[b]?;
            for step in &steps[b] {
                set = self.pass(set, step)?;
            }
            leave[b] = set;
            for &s in &edges.succs[b] {
                let along = self.along(b, s, set)?;
                let mut joined = self.trim(along, s)?;
                if let Some(old) = reach[s] {
                    joined = self.bits.either(old, joined)?;
                    joined = self.trim(joined, s)?;
                    joined = self.bits.either(old, joined)?;
                }
                if reach[s] != Some(joined) {
                    reach[s] = Some(joined);
                    work.insert((edges.order[s], s));
                }
            }
        }

        let regs = usize::from(cfg.max_vgpr.min(256));
        let bases = self.facts.views.map_or(0, MaskViews::bases);
        let mut wanted: Vec<Vec<Bit>> = vec![vec![0; regs + bases]; n];
        let mut work: BTreeSet<(usize, usize)> = (0..n).map(|b| (n - edges.order[b], b)).collect();
        while let Some((_, b)) = work.pop_first() {
            let mut now = self.leaving(b, &wanted, regs)?;
            for step in steps[b].iter().rev() {
                self.back(&mut now, step, regs)?;
            }
            if now != wanted[b] {
                for (new, &old) in now.iter_mut().zip(&wanted[b]) {
                    if *new != old {
                        *new = self.bits.either(*new, old)?;
                        *new = self.trim(*new, b)?;
                        *new = self.bits.either(*new, old)?;
                    }
                }
                if now != wanted[b] {
                    wanted[b] = now;
                    work.extend(edges.preds[b].iter().map(|&p| (n - edges.order[p], p)));
                }
            }
        }

        let mut found = ThreadMasks::default();
        for b in 0..n {
            let Some(entry) = reach[b] else { continue };
            let mut now = self.leaving(b, &wanted, regs)?;
            let mut kept: Vec<(Vec<(u8, Bit)>, Vec<(usize, Bit)>)> = Vec::with_capacity(steps[b].len());
            for (step, inst) in steps[b].iter().zip(&cfg.blocks[b].insts).rev() {
                let masks = self.facts.views.map_or(&[][..], |v| v.rebuilt(inst.offset));
                kept.push((
                    step.written.regs().map(|r| (r, now.get(usize::from(r)).copied().unwrap_or(1))).collect(),
                    masks.iter().map(|&m| (usize::from(m), now[regs + usize::from(m)])).collect(),
                ));
                self.back(&mut now, step, regs)?;
            }
            let mut set = entry;
            for (at, ((step, inst), (written, rebuilt))) in steps[b].iter().zip(&cfg.blocks[b].insts).zip(kept.into_iter().rev()).enumerate() {
                let exec = self.exec;
                let full = self.bits.and(set, exec ^ 1)? == 0;
                found.full.insert(inst.offset, full);
                if let Some(views) = self.facts.views {
                    let mut read: Vec<usize> = views.lane_reads(b, at).to_vec();
                    for used in views.uses(b, at, inst.offset) {
                        read.extend(used.args.iter().filter_map(|a| match a {
                            Some(mask_views::Bit::Is(base)) => Some(*base),
                            _ => None,
                        }));
                    }
                    for base in read {
                        self.learn(set, inst.offset, base, &mut found)?;
                    }
                    self.learn(set, inst.offset, EXEC, &mut found)?;
                }
                let mut idle = self.bits.and(set, exec ^ 1)?;
                set = self.pass(set, step)?;
                if !written.is_empty() {
                    idle = self.pass(idle, step)?;
                }
                let mut free = Vgprs::NONE;
                for (reg, wanted) in written {
                    if u16::from(reg) < self.facts.shared_from && self.bits.and(idle, wanted)? == 0 {
                        free.insert(reg);
                    }
                }
                if free != Vgprs::NONE {
                    found.unmasked.insert(inst.offset, free);
                }
                for (base, wanted) in rebuilt {
                    if self.bits.and(set, wanted)? == 0 {
                        found.unused.entry(inst.offset).or_default().push(base);
                    }
                }
            }
            if let Some(split) = self.facts.views.and_then(|v| v.split(b)) {
                self.learn(set, block_end(b), split.test, &mut found)?;
            }
            for &s in &edges.succs[b] {
                let along = self.along(b, s, leave[b])?;
                let mut dead = Vgprs::NONE;
                for (reg, &want) in wanted[s][..regs].iter().enumerate() {
                    if (reg as u16) < self.facts.shared_from && self.bits.and(along, want)? == 0 {
                        dead.insert(reg as u8);
                    }
                }
                found.dead.insert((b, s), dead);
                let mut idle = Vec::new();
                for (base, &want) in wanted[s][regs..].iter().enumerate() {
                    if base != EXEC && self.bits.and(along, want)? == 0 {
                        idle.push(base);
                    }
                }
                found.idle_masks.insert((b, s), idle);
            }
        }
        Some(found)
    }

    fn learn(&mut self, set: Bit, at: usize, base: usize, found: &mut ThreadMasks) -> Option<()> {
        let test = self.base(base);
        if self.control.contains(&test) {
            let bit = self.bits.test(test)?;
            if self.bits.and(set, bit)? == 0 {
                found.known.insert((at, base), false);
            } else if self.bits.and(set, bit ^ 1)? == 0 {
                found.known.insert((at, base), true);
            }
        }
        Some(())
    }

    fn leaving(&mut self, b: usize, wanted: &[Vec<Bit>], regs: usize) -> Option<Vec<Bit>> {
        let mut now = vec![0; wanted[b].len()];
        for &s in &self.edges.succs[b] {
            let edge = self.edge(b, s)?;
            let fixes = self.fixes(b, s);
            for (new, &next) in now.iter_mut().zip(&wanted[s]) {
                if next != 0 {
                    let next = if fixes.is_empty() { next } else { self.before(next, &fixes)? };
                    let along = self.bits.and(next, edge)?;
                    *new = self.bits.either(*new, along)?;
                }
            }
            if let Some(split) = self.facts.views.and_then(|v| v.split(b)).filter(|split| split.exit == s) {
                for &(base, bit) in &split.fixes {
                    if let mask_views::Bit::Is(from) = bit {
                        let want = if base == EXEC { 1 } else { self.before(wanted[s][regs + base], &fixes)? };
                        now[regs + from] = self.bits.either(now[regs + from], want)?;
                    }
                }
            }
        }
        if let Some(views) = self.facts.views {
            if let Some(split) = views.split(b) {
                now[regs + split.test] = 1;
            } else if views.tests_lanes(b) && matches!(self.cfg.blocks[b].term,
                Terminator::Branch { cond_op: Cond::Op("s_cbranch_vccz" | "s_cbranch_vccnz"), .. })
            {
                now[regs + VCC] = 1;
            }
        }
        Some(now)
    }

    fn back(&mut self, now: &mut [Bit], step: &Step, regs: usize) -> Option<()> {
        if !step.assigns.is_empty() {
            let mut known: HashMap<Bit, Bit> = HashMap::new();
            for bit in now.iter_mut().filter(|b| **b > 1) {
                *bit = match known.get(bit) {
                    Some(&v) => v,
                    None => {
                        let v = self.before(*bit, &step.assigns)?;
                        known.insert(*bit, v);
                        v
                    }
                };
            }
        }
        let exec = self.exec;
        if now.len() > regs {
            let mut reads = Vec::with_capacity(step.flows.len() + step.masks.len());
            for &(base, into, matter) in &step.flows {
                let want = into.map_or(1, |dst| now[regs + dst]);
                reads.push((base, self.bits.and(want, matter)?));
            }
            reads.extend_from_slice(&step.masks);
            for &base in &step.kills {
                now[regs + base] = 0;
            }
            for (base, want) in reads {
                now[regs + base] = self.bits.either(now[regs + base], want)?;
            }
        }
        let mut used = !step.pure;
        for reg in step.written.regs() {
            if let Some(bit) = now[..regs].get(usize::from(reg)).copied() {
                used |= self.bits.and(bit, exec)? != 0;
            }
        }
        for reg in step.defined.regs() {
            if let Some(bit) = now[..regs].get_mut(usize::from(reg)) {
                *bit = self.bits.and(*bit, exec ^ 1)?;
            }
        }
        if used {
            for reg in step.seen_active.regs() {
                if let Some(bit) = now[..regs].get_mut(usize::from(reg)) {
                    *bit = self.bits.either(*bit, exec)?;
                }
            }
            for reg in step.seen_all.regs() {
                if let Some(bit) = now[..regs].get_mut(usize::from(reg)) {
                    *bit = 1;
                }
            }
        }
        Some(())
    }
}

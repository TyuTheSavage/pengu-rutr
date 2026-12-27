use std::cell::OnceCell;
use std::collections::HashSet;

use super::cfg::{Cfg, Cond, Region, Terminator};
use super::lower::{LoweringCtx, collect_region_blocks, inline_const};
use super::ops::*;
use super::wave64::{region_entry_block, region_has_active_barrier, region_has_yield};
use crate::gfx10::effects;
use crate::gfx10::{Fields, Instruction, Operand};

pub const LOOP_CAP_HEAD: u64 = 64;
pub const LOOP_CAP_WORDS: usize = 8;
pub const LOOP_CAP_KEPT: usize = 126;

const BUDGET: u32 = 1 << 22;
const TURN: u32 = 64;
const SPENT: u32 = 1 << 31;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopCap {
    pub ring: u64,
    pub program: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pace {
    Own,
    Wave,
    Group,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LoopLimit {
    at: u32,
    weight: u32,
    pace: Pace,
    compared: Option<[Operand; 2]>,
}

pub(super) struct LoopTurn {
    pub ok: u32,
    spent: u32,
    limit: LoopLimit,
}

type Constants = [Option<u32>; 106];

#[derive(Default)]
pub(super) struct LoopSpending {
    vars: [Option<u32>; 3],
    constants: OnceCell<Vec<Option<Constants>>>,
}

fn constant(operand: &Operand) -> Option<u32> {
    match *operand {
        Operand::Literal(value) => Some(value),
        Operand::Const(code) => inline_const(code),
        _ => None,
    }
}

fn step_constants(state: &mut Constants, inst: &Instruction, wave64: bool) {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);
    for reg in effects::sgprs(&fields, name, wave64).write.regs().filter(|&reg| reg < 106) {
        state[reg] = None;
    }
    if let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, imm } = &fields
        && usize::from(*code) < 106
    {
        match name {
            "s_mov_b32" => state[usize::from(*code)] = src.first().and_then(constant),
            "s_movk_i32" => state[usize::from(*code)] = imm.map(|imm| i32::from(imm as i16) as u32),
            _ => {}
        }
    }
}

struct Compare {
    name: &'static str,
    sides: [Operand; 2],
}

fn last_compare(insts: &[Instruction]) -> Option<Compare> {
    let inst = insts.iter().rev().find(|inst| effects::writes_scc(inst.name().unwrap_or("")))?;
    let name = inst.name()?;
    let Fields::Sop { src, imm, .. } = inst.fields(false) else { return None };
    if let Some(kind) = name.strip_prefix("s_cmpk_") {
        let imm = imm?;
        let value = if kind.ends_with("_u32") { u32::from(imm) } else { i32::from(imm as i16) as u32 };
        return Some(Compare { name: kind, sides: [*src.first()?, Operand::Literal(value)] });
    }
    let kind = name.strip_prefix("s_cmp_")?;
    let [a, b] = src[..] else { return None };
    Some(Compare { name: kind, sides: [a, b] })
}

fn holds(name: &str, a: u32, b: u32) -> Option<bool> {
    let (x, y) = (a as i32, b as i32);
    Some(match name {
        "eq_i32" | "eq_u32" => a == b,
        "lg_i32" | "lg_u32" => a != b,
        "gt_i32" => x > y,
        "ge_i32" => x >= y,
        "lt_i32" => x < y,
        "le_i32" => x <= y,
        "gt_u32" => a > b,
        "ge_u32" => a >= b,
        "lt_u32" => a < b,
        "le_u32" => a <= b,
        _ => return None,
    })
}

fn added(inst: &Instruction, reg: u8) -> Option<u32> {
    let name = inst.name()?;
    let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, imm } = inst.fields(false) else {
        return None;
    };
    let own = |operand: &Operand| matches!(operand, Operand::Scalar { code, .. } if *code == reg);
    if code != reg {
        return None;
    }
    match (name, src.as_slice()) {
        ("s_addk_i32", _) => imm.map(|imm| i32::from(imm as i16) as u32),
        ("s_add_u32" | "s_add_i32", [a, b]) if own(a) => constant(b),
        ("s_add_u32" | "s_add_i32", [a, b]) if own(b) => constant(a),
        ("s_sub_u32" | "s_sub_i32", [a, b]) if own(a) => constant(b).map(u32::wrapping_neg),
        _ => None,
    }
}

fn leaves(region: &Region) -> bool {
    match region {
        Region::Break | Region::Exit(_) | Region::Return | Region::End(_) => true,
        Region::Seq(items) => items.last().is_some_and(leaves),
        _ => false,
    }
}

fn continues(region: &Region) -> bool {
    match region {
        Region::Continue => true,
        Region::Seq(items) | Region::Dispatch(items) => items.iter().any(continues),
        Region::If { then_body, else_body, .. } => continues(then_body) || else_body.as_deref().is_some_and(continues),
        _ => false,
    }
}

fn exits(region: &Region) -> bool {
    match region {
        Region::Exit(_) => true,
        Region::Seq(items) | Region::Dispatch(items) => items.iter().any(exits),
        Region::If { then_body, else_body, .. } => exits(then_body) || else_body.as_deref().is_some_and(exits),
        _ => false,
    }
}

fn own_blocks(region: &Region, out: &mut Vec<usize>) {
    match region {
        Region::Block(b) | Region::End(b) => out.push(*b),
        Region::If { header, then_body, else_body, .. } => {
            out.push(*header);
            own_blocks(then_body, out);
            if let Some(other) = else_body {
                own_blocks(other, out);
            }
        }
        Region::Seq(items) | Region::Dispatch(items) => items.iter().for_each(|item| own_blocks(item, out)),
        Region::Loop(_) | Region::Break | Region::Continue | Region::Return | Region::Exit(_) => {}
    }
}

fn one_turn_a_lane(cfg: &Cfg, region: &Region) -> bool {
    let Some((block, _, _)) = super::wave64::extract_single_block_loop(region) else { return false };
    let names = || cfg.blocks[block].insts.iter().filter_map(Instruction::name);
    names().any(|name| name == "v_readfirstlane_b32")
        && names().any(|name| name.starts_with("v_cmpx_eq_i") || name.starts_with("v_cmpx_eq_u"))
        && names().last().is_some_and(|name| name.starts_with("s_andn2_wrexec_"))
}

impl LoweringCtx<'_> {
    fn loop_constants(&self) -> &[Option<Constants>] {
        let (cfg, wave64) = (self.cfg, self.wave64);
        self.loop_spending.constants.get_or_init(|| {
            cfg.scalar_inputs(
                [None; 106],
                None,
                |state, inst| step_constants(state, inst, wave64),
                |a, b| if a == b { a } else { None },
            )
        })
    }

    fn enters_with(&self, body: &Region, inside: &HashSet<usize>, reg: u8) -> Option<u32> {
        let head = region_entry_block(body)?;
        let (cfg, wave64) = (self.cfg, self.wave64);
        let inputs = self.loop_constants();
        let mut value = None;
        for block in &cfg.blocks {
            if inside.contains(&block.id) || !cfg.successors(block.id).contains(&head) {
                continue;
            }
            let Some(mut state) = inputs[block.id] else { continue };
            for inst in &block.insts {
                step_constants(&mut state, inst, wave64);
            }
            let found = state[usize::from(reg)]?;
            if value.replace(found).is_some_and(|prior| prior != found) {
                return None;
            }
        }
        value
    }

    fn ends_by_itself(&self, body: &Region, weight: u32) -> bool {
        let cfg = self.cfg;
        if one_turn_a_lane(cfg, body) {
            return true;
        }
        let items = match body {
            Region::Seq(items) => items.as_slice(),
            other => std::slice::from_ref(other),
        };
        let mut blocks = Vec::new();
        collect_region_blocks(body, &mut blocks);
        let inside: HashSet<usize> = blocks.iter().copied().collect();
        for (at, item) in items.iter().enumerate() {
            let Region::If { header, cond_op: Cond::Op(branch), then_body, else_body } = item else { continue };
            let when = match (*branch, leaves(then_body), else_body.as_deref().is_some_and(leaves)) {
                ("s_cbranch_scc1", true, false) | ("s_cbranch_scc0", false, true) => true,
                ("s_cbranch_scc0", true, false) | ("s_cbranch_scc1", false, true) => false,
                _ => continue,
            };
            let Some(Compare { name, sides }) = last_compare(&cfg.blocks[*header].insts) else { continue };
            let (reg, bound, swapped) = match (sides[0], sides[1], constant(&sides[0]), constant(&sides[1])) {
                (Operand::Scalar { code, .. }, _, _, Some(bound)) if code < 106 => (code, bound, false),
                (_, Operand::Scalar { code, .. }, Some(bound), _) if code < 106 => (code, bound, true),
                _ => continue,
            };
            let writes: Vec<(usize, usize)> = blocks
                .iter()
                .flat_map(|&b| cfg.blocks[b].insts.iter().enumerate().map(move |(k, inst)| (b, k, inst)))
                .filter(|(_, _, inst)| {
                    effects::sgprs(&inst.fields(self.wave64), inst.name().unwrap_or(""), self.wave64).write.has(usize::from(reg))
                })
                .map(|(b, k, _)| (b, k))
                .collect();
            let [(block, k)] = writes[..] else { continue };
            let Some(step) = added(&cfg.blocks[block].insts[k], reg) else { continue };
            let Some(home) = items.iter().position(|item| match item {
                Region::Block(b) | Region::If { header: b, .. } => *b == block,
                _ => false,
            }) else {
                continue;
            };
            if items[..at.max(home)].iter().any(continues) {
                continue;
            }
            let Some(mut value) = self.enters_with(body, &inside, reg) else { continue };
            let before = if block == *header {
                let insts = &cfg.blocks[block].insts;
                insts.iter().rposition(|inst| effects::writes_scc(inst.name().unwrap_or("")) && inst.name().is_some_and(|n| n.starts_with("s_cmp"))).is_some_and(|test| k < test)
            } else {
                home < at
            };
            for _ in 0..BUDGET / weight {
                if before {
                    value = value.wrapping_add(step);
                }
                let (a, b) = if swapped { (bound, value) } else { (value, bound) };
                match holds(name, a, b) {
                    None => break,
                    Some(held) if held == when => return true,
                    _ => {}
                }
                if !before {
                    value = value.wrapping_add(step);
                }
            }
        }
        false
    }

    pub(super) fn loop_limit(&self, body: &Region) -> Option<LoopLimit> {
        self.opts.loop_cap?;
        if self.harness.is_some() {
            return None;
        }
        let cfg = self.cfg;
        let mut own = Vec::new();
        own_blocks(body, &mut own);
        let weight = TURN + own.iter().map(|&b| cfg.blocks[b].insts.len() as u32).sum::<u32>();
        if self.ends_by_itself(body, weight) {
            return None;
        }
        let pace = if region_has_active_barrier(cfg, body, &self.barriers_left_out) {
            Pace::Group
        } else if self.w64.active() && !self.w64_local_half && region_has_yield(body, &self.w64_block_yields()) {
            Pace::Wave
        } else {
            Pace::Own
        };
        let at = region_entry_block(body).map_or(0, |b| cfg.blocks[b].offset as u32);
        let compared = own
            .iter()
            .rev()
            .filter(|&&b| matches!(cfg.blocks[b].term, Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc0" | "s_cbranch_scc1"), .. }))
            .find_map(|&b| last_compare(&cfg.blocks[b].insts))
            .map(|compare| compare.sides);
        Some(LoopLimit { at, weight, pace, compared })
    }

    pub(super) fn grouped_limit(&self, body: &Region) -> Option<LoopLimit> {
        self.loop_limit(body).map(|limit| LoopLimit { pace: Pace::Group, ..limit })
    }

    pub(super) fn machine_limit(&self, cfg: &Cfg) -> Option<LoopLimit> {
        self.opts.loop_cap?;
        if self.harness.is_some() {
            return None;
        }
        let insts: usize = cfg.blocks.iter().map(|b| b.insts.len()).sum();
        let barrier = cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == Some("s_barrier"));
        let pace = if self.w64.plan.coop_barrier {
            Pace::Own
        } else if barrier {
            Pace::Group
        } else if self.w64.active() {
            Pace::Wave
        } else {
            Pace::Own
        };
        let weight = TURN + (insts / cfg.blocks.len().max(1)) as u32;
        Some(LoopLimit { at: 0, weight, pace, compared: None })
    }

    pub(super) fn ray_limit(&self, callback: Option<(&Cfg, usize)>) -> Option<LoopLimit> {
        self.opts.loop_cap?;
        if self.harness.is_some() {
            return None;
        }
        let pace = if self.w64.active() { Pace::Wave } else { Pace::Own };
        let (at, insts) = callback.map_or((u32::MAX, 0), |(cfg, block)| {
            let insts: usize = cfg.blocks.iter().map(|b| b.insts.len()).sum();
            (cfg.blocks[block].offset as u32, insts / cfg.blocks.len().max(1))
        });
        Some(LoopLimit { at, weight: TURN + insts as u32, pace, compared: None })
    }

    fn loop_spent(&mut self, pace: Pace) -> u32 {
        if let Some(var) = self.loop_spending.vars[pace as usize] {
            return var;
        }
        let word = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let var = self.b.local_var_init(word, zero);
        self.loop_spending.vars[pace as usize] = Some(var);
        var
    }

    pub(super) fn loop_turn(&mut self, limit: LoopLimit) -> LoopTurn {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let var = self.loop_spent(limit.pace);
        let spent = self.b.load(word, var);
        let weight = self.b.const_u32(limit.weight);
        let next = self.b.emit_res(OP_I_ADD, word, &[spent, weight]);
        self.b.store(var, next);
        let budget = self.b.const_u32(BUDGET);
        let ok = self.b.emit_res(OP_U_LESS_THAN, boolean, &[next, budget]);
        LoopTurn { ok, spent, limit }
    }

    pub(super) fn report_loop(&mut self, turn: &LoopTurn) {
        let Some(cap) = self.opts.loop_cap else { return };
        let boolean = self.b.ty_bool();
        let var = self.loop_spent(turn.limit.pace);
        let done = self.b.const_u32(SPENT);
        self.b.store(var, done);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let elected = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, boolean, &[scope]);
        let fresh = self.b.emit_res(OP_U_LESS_THAN, boolean, &[turn.spent, done]);
        let first = self.b.emit_res(OP_LOGICAL_AND, boolean, &[elected, fresh]);
        let limit = turn.limit;
        self.ring_record(
            cap.ring,
            LOOP_CAP_HEAD,
            4 * LOOP_CAP_WORDS as u64,
            LOOP_CAP_KEPT as u32,
            first,
            &mut |ctx| {
                let group = ctx.group_words();
                let [left, right] = match limit.compared {
                    Some(sides) => sides.map(|side| ctx.read_op_u32(&side)),
                    None => [ctx.b.const_u32(0); 2],
                };
                let program = ctx.b.const_u32(cap.program);
                let at = ctx.b.const_u32(limit.at);
                let pace = ctx.b.const_u32(limit.pace as u32);
                vec![program, at, pace, group[0], group[1], group[2], left, right]
            },
        );
    }

    pub(super) fn report_ended_loop(&mut self, keep: u32, turn: Option<&LoopTurn>) {
        let Some(turn) = turn else { return };
        let boolean = self.b.ty_bool();
        let over = self.b.emit_res(OP_LOGICAL_NOT, boolean, &[turn.ok]);
        let cut = self.b.emit_res(OP_LOGICAL_AND, boolean, &[keep, over]);
        let end = self.open_if(cut);
        self.report_loop(turn);
        self.close_if(end);
    }

    pub(super) fn within_limit(&mut self, keep: u32, limit: Option<LoopLimit>) -> (u32, Option<LoopTurn>) {
        let Some(limit) = limit else { return (keep, None) };
        let turn = self.loop_turn(limit);
        let boolean = self.b.ty_bool();
        (self.b.emit_res(OP_LOGICAL_AND, boolean, &[keep, turn.ok]), Some(turn))
    }

    pub(super) fn end_spent_machine(&mut self, pc: u32, end: u32) {
        let Some(limit) = self.machine_limit(self.cfg) else { return };
        let turn = self.loop_turn(limit);
        let boolean = self.b.ty_bool();
        let cut = self.b.emit_res(OP_LOGICAL_NOT, boolean, &[turn.ok]);
        let done = self.open_if(cut);
        self.report_loop(&turn);
        self.b.store(pc, end);
        self.close_if(done);
    }

    pub(super) fn cap_structured_loop(&mut self, limit: LoopLimit, body: &Region, [entry, merge, cont]: [u32; 3]) {
        let turn = self.loop_turn(limit);
        let check = self.b.alloc_id();
        let capped = self.b.alloc_id();
        self.b.loop_merge(merge, cont);
        self.b.branch(check);
        self.b.label(check);
        self.b.selection_merge(entry);
        self.b.branch_cond(turn.ok, entry, capped);
        self.b.label(capped);
        self.report_loop(&turn);
        if exits(body) {
            let var = self.exit_var();
            let first = self.b.const_u32(0);
            self.b.store(var, first);
        }
    }
}

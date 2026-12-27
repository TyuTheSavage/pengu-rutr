use std::collections::HashMap;

use super::super::flow::Block as Span;
use super::super::ops::*;
use super::super::{Code, Inst as Line};
use super::*;

pub(super) enum Test {
    Cond(u32),
    Case(u32, Vec<u32>),
    Flag(u32),
}

pub(super) enum Item {
    Code(u32),
    Edge(u32, u32),
    Flag(u32),
    Result(u32),
    Jump(Jump),
    If { test: Test, arms: [Vec<Item>; 2], lanes: bool },
    Loop(Vec<Item>, u32),
}

pub(super) struct Tree {
    pub(super) items: Vec<Item>,
    pub(super) flags: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Round {
    merge: u32,
    next: u32,
    header: u32,
}

struct Walk<'a> {
    code: &'a Code,
    blocks: &'a [Span],
    index: HashMap<u32, u32>,
    seen: Vec<bool>,
    repeating: u32,
}

pub(super) fn shape(code: &Code, blocks: &[Span], slots: &mut Vec<Val>, bits: &mut Vec<u8>) -> Fallible<Tree> {
    let index = blocks.iter().enumerate().map(|(k, b)| (b.label, k as u32)).collect();
    let mut walk = Walk { code, blocks, index, seen: vec![false; blocks.len()], repeating: 0 };
    let mut items = Vec::new();
    walk.from(blocks[0].label, 0, None, &mut items)?;
    let mut returns = Returns { slots, bits, flags: Vec::new() };
    returns.settle(&mut items);
    returns.erase(&mut items);
    let flags = returns.flags;
    Ok(Tree { items, flags })
}

pub(super) fn falls(items: &[Item]) -> bool {
    match items.last() {
        Some(Item::Jump(_)) => false,
        Some(Item::If { arms, .. }) => arms.iter().any(|a| falls(a)),
        Some(Item::Loop(body, _)) => breaks(body),
        _ => true,
    }
}

fn breaks(items: &[Item]) -> bool {
    items.iter().any(|item| match item {
        Item::Jump(Jump::Break) => true,
        Item::If { arms, .. } => arms.iter().any(|a| breaks(a)),
        _ => false,
    })
}

impl<'a> Walk<'a> {
    fn merge(&self, block: &Span, op: u32) -> Option<&'a [u32]> {
        let line: &Line = self.code.insts.get(block.end.checked_sub(2).filter(|&k| k > block.start)?)?;
        (line.op == op).then(|| self.code.args(line))
    }

    fn phis(&self, label: u32) -> bool {
        let block = &self.blocks[self.index[&label] as usize];
        self.code.insts.get(block.start + 1).is_some_and(|i| i.op == OP_PHI)
    }

    fn settle(&mut self, to: u32, stop: u32, round: Option<Round>, out: &mut Vec<Item>) -> Fallible<Option<u32>> {
        if to == stop {
            return Ok(None);
        }
        if let Some(r) = round {
            if to == r.merge {
                out.push(Item::Jump(Jump::Break));
                return Ok(None);
            }
            if to == r.header {
                out.push(Item::Jump(Jump::Continue));
                return Ok(None);
            }
            if to == r.next {
                self.repeating += 1;
                self.from(to, 0, Some(Round { next: 0, ..r }), out)?;
                self.repeating -= 1;
                return Ok(None);
            }
        }
        Ok(Some(to))
    }

    fn go(&mut self, from: u32, to: u32, stop: u32, round: Option<Round>, out: &mut Vec<Item>) -> Fallible<Option<u32>> {
        if self.phis(to) {
            out.push(Item::Edge(self.index[&from], self.index[&to]));
        }
        self.settle(to, stop, round, out)
    }

    fn arm(&mut self, from: u32, to: u32, stop: u32, round: Option<Round>) -> Fallible<Vec<Item>> {
        let mut out = Vec::new();
        if let Some(to) = self.go(from, to, stop, round, &mut out)? {
            self.from(to, stop, round, &mut out)?;
        }
        Ok(out)
    }

    fn from(&mut self, label: u32, stop: u32, round: Option<Round>, out: &mut Vec<Item>) -> Fallible<()> {
        let mut next = Some(label);
        while let Some(label) = next {
            let b = self.index[&label];
            if std::mem::replace(&mut self.seen[b as usize], true) && self.repeating == 0 {
                refuse!("block {label} reached twice");
            }
            let block = &self.blocks[b as usize];
            if let Some(&[merge, next_label, control]) = self.merge(block, OP_LOOP_MERGE) {
                let inner = Round { merge, next: next_label, header: label };
                let mut body = vec![Item::Code(b)];
                if let Some(to) = self.leave(b, 0, 0, Some(inner), &mut body)? {
                    self.from(to, 0, Some(inner), &mut body)?;
                }
                let ends = breaks(&body);
                out.push(Item::Loop(body, control));
                if !ends {
                    return Ok(());
                }
                next = self.settle(inner.merge, stop, round, out)?;
                continue;
            }
            out.push(Item::Code(b));
            let join = self.merge(block, OP_SELECTION_MERGE).map_or(0, |a| a[0]);
            next = self.leave(b, join, stop, round, out)?;
        }
        Ok(())
    }

    fn leave(&mut self, b: u32, join: u32, stop: u32, round: Option<Round>, out: &mut Vec<Item>) -> Fallible<Option<u32>> {
        let block = &self.blocks[b as usize];
        let last = &self.code.insts[block.end - 1];
        let (op, a) = (last.op, self.code.args(last));
        let from = block.label;
        let inner = if join != 0 { join } else { stop };
        match op {
            OP_BRANCH => return self.go(from, a[0], stop, round, out),
            OP_BRANCH_CONDITIONAL => {
                let lanes = self.merge(block, OP_SELECTION_MERGE).is_some_and(|a| a[1] == SELECTION_CONTROL_DONT_FLATTEN);
                let arms = [self.arm(from, a[1], inner, round)?, self.arm(from, a[2], inner, round)?];
                out.push(Item::If { test: Test::Cond(a[0]), arms, lanes });
            }
            OP_SWITCH => {
                if join == 0 {
                    refuse!("switch without a merge");
                }
                let mut cases: Vec<(u32, Vec<u32>)> = Vec::new();
                for pair in a[2..].chunks_exact(2) {
                    if pair[1] == a[1] {
                        continue;
                    }
                    match cases.iter_mut().find(|c| c.0 == pair[1]) {
                        Some(case) => case.1.push(pair[0]),
                        None => cases.push((pair[1], vec![pair[0]])),
                    }
                }
                let mut arms = Vec::with_capacity(cases.len());
                for (label, literals) in cases {
                    arms.push((literals, self.arm(from, label, inner, round)?));
                }
                let mut rest = self.arm(from, a[1], inner, round)?;
                for (literals, arm) in arms.into_iter().rev() {
                    rest = vec![Item::If { test: Test::Case(a[0], literals), arms: [arm, rest], lanes: false }];
                }
                out.append(&mut rest);
            }
            OP_RETURN => {
                out.push(Item::Jump(Jump::Return));
                return Ok(None);
            }
            OP_RETURN_VALUE => {
                out.push(Item::Result(a[0]));
                out.push(Item::Jump(Jump::Return));
                return Ok(None);
            }
            OP_UNREACHABLE => {
                out.push(Item::Jump(Jump::Never));
                return Ok(None);
            }
            other => refuse!("terminator {other}"),
        }
        if join == 0 || !falls(out) {
            return Ok(None);
        }
        self.settle(join, stop, round, out)
    }
}

struct Returns<'a> {
    slots: &'a mut Vec<Val>,
    bits: &'a mut Vec<u8>,
    flags: Vec<u32>,
}

impl Returns<'_> {
    fn flag(&mut self) -> u32 {
        let slot = self.slots.len() as u32;
        self.slots.push(NONE);
        self.bits.push(1);
        self.flags.push(slot);
        slot
    }

    fn settle(&mut self, items: &mut Vec<Item>) {
        let mut k = 0;
        while k < items.len() {
            match &mut items[k] {
                Item::Jump(_) => {
                    items.truncate(k + 1);
                    return;
                }
                Item::Loop(body, _) => {
                    self.settle(body);
                    if returns(body) {
                        let flag = self.flag();
                        escape(body, flag);
                        let exit = Item::If { test: Test::Flag(flag), arms: [vec![Item::Jump(Jump::Return)], Vec::new()], lanes: false };
                        items.insert(k + 1, exit);
                    } else if !breaks(body) {
                        items.truncate(k + 1);
                        return;
                    }
                }
                Item::If { arms, .. } => {
                    for arm in arms.iter_mut() {
                        self.settle(arm);
                    }
                    let tails: usize = arms.iter().map(|a| tails(a)).sum();
                    if tails == 0 {
                        items.truncate(k + 1);
                        return;
                    }
                    if arms.iter().any(|a| returns(a)) && k + 1 < items.len() {
                        let mut rest = items.split_off(k + 1);
                        if tails == 1 {
                            extend(&mut items[k], &mut rest);
                            continue;
                        }
                        let flag = self.flag();
                        let Item::If { arms, .. } = &mut items[k] else { unreachable!() };
                        for arm in arms.iter_mut() {
                            lower(arm, flag);
                        }
                        self.settle(&mut rest);
                        items.push(Item::If { test: Test::Flag(flag), arms: [vec![Item::Jump(Jump::Return)], rest], lanes: false });
                        return;
                    }
                }
                _ => {}
            }
            k += 1;
        }
    }

    fn erase(&self, items: &mut Vec<Item>) {
        match items.last_mut() {
            Some(Item::Jump(Jump::Return)) => {
                items.pop();
            }
            Some(Item::If { arms, .. }) => arms.iter_mut().for_each(|a| self.erase(a)),
            _ => {}
        }
    }
}

fn returns(items: &[Item]) -> bool {
    items.iter().any(|item| match item {
        Item::Jump(Jump::Return) => true,
        Item::If { arms, .. } => arms.iter().any(|a| returns(a)),
        Item::Loop(body, _) => returns(body),
        _ => false,
    })
}

fn tails(items: &[Item]) -> usize {
    match items.last() {
        Some(Item::Jump(_)) => 0,
        Some(Item::If { arms, .. }) => {
            let n = arms.iter().map(|a| tails(a)).sum();
            if returns(items) || n == 0 { n } else { 1 }
        }
        Some(Item::Loop(body, _)) => usize::from(breaks(body)),
        _ => 1,
    }
}

fn extend(item: &mut Item, rest: &mut Vec<Item>) {
    let Item::If { arms, .. } = item else { unreachable!() };
    let arm = arms.iter_mut().find(|a| tails(a) != 0).unwrap();
    let inner = matches!(arm.last(), Some(Item::If { .. })) && returns(&arm[arm.len() - 1..]);
    if inner {
        extend(arm.last_mut().unwrap(), rest);
    } else {
        arm.append(rest);
    }
}

fn lower(items: &mut Vec<Item>, flag: u32) {
    match items.last_mut() {
        Some(Item::Jump(Jump::Return)) => {
            items.pop();
            items.push(Item::Flag(flag));
        }
        Some(Item::If { arms, .. }) => arms.iter_mut().for_each(|a| lower(a, flag)),
        _ => {}
    }
}

fn escape(items: &mut Vec<Item>, flag: u32) {
    for item in items.iter_mut() {
        if let Item::If { arms, .. } = item {
            arms.iter_mut().for_each(|a| escape(a, flag));
        }
    }
    if matches!(items.last(), Some(Item::Jump(Jump::Return))) {
        items.pop();
        items.push(Item::Flag(flag));
        items.push(Item::Jump(Jump::Break));
    }
}

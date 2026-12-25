use std::collections::HashMap;

use super::flow::{blocks_of, functions};
use super::ops::*;
use super::predicates::{Bit, Predicates};
use super::{Code, DOMINATED, Inst, Module, pure, values};

#[derive(Default)]
struct Domain {
    bits: Predicates,
    conditions: HashMap<u32, Bit>,
}

impl Domain {
    fn bit(&mut self, id: u32) -> Option<Bit> {
        if let Some(&bit) = self.conditions.get(&id) {
            return Some(bit);
        }
        let bit = self.bits.atom()?;
        self.conditions.insert(id, bit);
        Some(bit)
    }

    fn define(&mut self, inst: &Inst, args: &[u32]) -> Option<()> {
        let value = match inst.op {
            OP_COPY_OBJECT => self.bit(args[0])?,
            OP_LOGICAL_NOT => self.bit(args[0])? ^ 1,
            OP_LOGICAL_OR | OP_LOGICAL_AND | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL => {
                let x = self.bit(args[0])?;
                let y = self.bit(args[1])?;
                match inst.op {
                    OP_LOGICAL_OR => self.bits.either(x, y)?,
                    OP_LOGICAL_AND => self.bits.and(x, y)?,
                    OP_LOGICAL_EQUAL => self.bits.logic("xnor", x, y)?,
                    _ => self.bits.logic("xor", x, y)?,
                }
            }
            OP_SELECT => {
                let test = self.bit(args[0])?;
                let yes = self.bit(args[1])?;
                let no = self.bit(args[2])?;
                let yes = self.bits.and(test, yes)?;
                let no = self.bits.and(test ^ 1, no)?;
                self.bits.either(yes, no)?
            }
            _ => return None,
        };
        self.conditions.insert(inst.id, value);
        Some(())
    }

    fn demand(&mut self, needs: &mut [Bit], id: u32, active: Bit) {
        if let Some(dst) = needs.get_mut(id as usize)
            && *dst != 1
        {
            *dst = self.bits.either(*dst, active).unwrap_or(1);
        }
    }

    fn edge(&mut self, code: &Code, tail: usize, label: u32, path: Bit) -> Bit {
        let last = &code.insts[tail];
        let (OP_BRANCH_CONDITIONAL, &[cond, yes, no, ..]) = (last.op, code.args(last)) else { return path };
        if yes == no || yes != label && no != label {
            return path;
        }
        let Some(bit) = self.bit(cond) else { return path };
        self.bits.and(path, bit ^ u32::from(no == label)).unwrap_or(path)
    }
}

fn local(op: u32) -> bool {
    match op {
        OP_GLSL..=OP_GLSL_LAST => !matches!(op - OP_GLSL, GLSL_MODF | GLSL_FREXP | 76..=78),
        OP_COPY_OBJECT | OP_PHI => true,
        _ => pure(op) & DOMINATED != 0 && op != OP_ACCESS_CHAIN,
    }
}

struct Range {
    first: usize,
    end: usize,
    has_select: bool,
}

pub(super) fn run(module: &mut Module) -> bool {
    let bound = module.bound as usize;
    let mut home = vec![usize::MAX; bound];
    let mut needs = vec![0; bound];
    let mut replace = vec![0; bound];
    let mut scalar = vec![false; bound];
    let mut labels = vec![usize::MAX; bound];
    let mut literals = HashMap::new();
    let boolean = module.decls.insts.iter().rfind(|inst| inst.op == OP_TYPE_BOOL).map_or(0, |inst| inst.id);
    if boolean == 0 {
        return false;
    }
    for inst in &module.decls.insts {
        if matches!(inst.op, OP_CONSTANT_TRUE | OP_CONSTANT_FALSE) {
            literals.insert(inst.id, u32::from(inst.op == OP_CONSTANT_TRUE));
        }
    }
    for (inst, args) in module.annotations.iter() {
        if matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) {
            needs[args[0] as usize] = 1;
        }
    }
    let code = &module.functions;
    for inst in module.decls.insts.iter().chain(&code.insts) {
        if inst.ty == boolean {
            scalar[inst.id as usize] = true;
        }
    }
    let mut any = false;
    let mut defined = Vec::new();
    for (start, end) in functions(code) {
        for id in defined.drain(..) {
            home[id] = usize::MAX;
        }
        let blocks = blocks_of(code, start, end);
        let mut ranges = Vec::new();
        let mut range = Range { first: 0, end: 0, has_select: false };
        let mut tests = 0;
        for (b, block) in blocks.iter().enumerate() {
            labels[block.label as usize] = b;
            let first = range.first;
            if b > first && (tests >= 144 || b - first >= 64 || block.preds.iter().any(|&p| p >= b)) {
                ranges.push(Range { end: b, ..range });
                range = Range { first: b, end: b, has_select: false };
                tests = 0;
            }
            for inst in &code.insts[block.start + 1..block.end] {
                if local(inst.op) {
                    defined.push(inst.id as usize);
                    home[inst.id as usize] = range.first;
                    tests += usize::from(inst.ty == boolean);
                    range.has_select |= inst.op == OP_SELECT;
                }
            }
        }
        ranges.push(Range { end: blocks.len(), ..range });
        let mut paths = vec![1; blocks.len()];
        for range in &ranges {
            for (b, block) in blocks.iter().enumerate().take(range.end).skip(range.first) {
                let looped = block.preds.iter().any(|&p| p >= b);
                for inst in &code.insts[block.start + 1..block.end] {
                    for id in values(inst.op, code.args(inst)) {
                        let Some(&from) = home.get(id as usize) else { continue };
                        if from != usize::MAX && (from != range.first || inst.op == OP_PHI && looped) {
                            needs[id as usize] = 1;
                        }
                    }
                }
            }
        }
        for Range { first, end, has_select } in ranges {
            if !has_select {
                continue;
            }
            let mut lane = Domain { conditions: literals.clone(), ..Default::default() };
            for b in first..end {
                let block = &blocks[b];
                if !block.preds.is_empty() && block.preds.iter().all(|&p| (first..b).contains(&p)) {
                    let mut path = 0;
                    for &pred in &block.preds {
                        let incoming = lane.edge(code, blocks[pred].end - 1, block.label, paths[pred]);
                        path = lane.bits.either(path, incoming).unwrap_or(1);
                    }
                    paths[b] = path;
                }
                for inst in &code.insts[block.start + 1..block.end] {
                    if inst.ty == boolean {
                        lane.define(inst, code.args(inst));
                    }
                }
            }
            let demand = |lane: &mut Domain, needs: &mut [Bit], id: u32, active| {
                if home.get(id as usize) == Some(&first) {
                    lane.demand(needs, id, active);
                }
            };
            for b in (first..end).rev() {
                let block = &blocks[b];
                for inst in code.insts[block.start + 1..block.end].iter().rev() {
                    let args = code.args(inst);
                    let needed = if local(inst.op) { needs[inst.id as usize] } else { 1 };
                    if needed == 0 {
                        continue;
                    }
                    let active = lane.bits.and(needed, paths[b]).unwrap_or(needed);
                    if inst.op == OP_PHI {
                        for edge in args.chunks_exact(2) {
                            let pred = labels[edge[1] as usize];
                            let mask = if (first..b).contains(&pred) {
                                let path = lane.edge(code, blocks[pred].end - 1, block.label, paths[pred]);
                                lane.bits.and(active, path).unwrap_or(active)
                            } else {
                                1
                            };
                            demand(&mut lane, &mut needs, edge[0], mask);
                        }
                    } else if let (OP_SELECT, &[cond, on, off]) = (inst.op, args)
                        && scalar[cond as usize]
                        && let Some(test) = lane.bit(cond)
                    {
                        let yes = lane.bits.and(active, test).unwrap_or(active);
                        let no = lane.bits.and(active, test ^ 1).unwrap_or(active);
                        if yes == 0 || no == 0 {
                            replace[inst.id as usize] = if no == 0 { on } else { off };
                            any = true;
                        } else {
                            demand(&mut lane, &mut needs, cond, active);
                        }
                        demand(&mut lane, &mut needs, on, yes);
                        demand(&mut lane, &mut needs, off, no);
                    } else {
                        for id in values(inst.op, args) {
                            demand(&mut lane, &mut needs, id, active);
                        }
                    }
                }
            }
        }
    }
    if any {
        module.functions.retain(|_, inst, args| {
            if inst.op == OP_SELECT && replace[inst.id as usize] != 0 {
                inst.op = OP_COPY_OBJECT;
                args[0] = replace[inst.id as usize];
                inst.len = 1;
            }
            true
        });
    }
    any
}

use super::super::flow::{Flow, blocks_of, functions};
use super::super::ops::*;
use super::super::{Code, Module, value_operands};

struct Predicates {
    literals: [u32; 2],
    defined: Vec<usize>,
    known: Vec<u32>,
    undo: Vec<usize>,
    pending: Vec<(u32, bool)>,
}

impl Predicates {
    fn assume(&mut self, code: &Code, id: u32, truth: bool) {
        self.pending.push((id, truth));
        while let Some((id, truth)) = self.pending.pop() {
            let i = id as usize;
            if self.known[i] != 0 || self.literals.contains(&id) {
                continue;
            }
            self.known[i] = self.literals[usize::from(truth)];
            self.undo.push(i);
            let Some(inst) = code.insts.get(self.defined[i]) else { continue };
            match (inst.op, code.args(inst)) {
                (OP_LOGICAL_NOT, &[x]) => self.pending.push((x, !truth)),
                (OP_LOGICAL_AND, &[x, y]) if truth => self.pending.extend([(x, true), (y, true)]),
                (OP_LOGICAL_OR, &[x, y]) if !truth => self.pending.extend([(x, false), (y, false)]),
                _ => {}
            }
        }
    }

    fn replace(&self, value: &mut u32) -> bool {
        let known = self.known[*value as usize];
        if known == 0 {
            return false;
        }
        *value = known;
        true
    }
}

pub(super) fn propagate(module: &mut Module) -> bool {
    let bound = module.bound as usize;
    let mut literals = [0; 2];
    for inst in &module.decls.insts {
        if matches!(inst.op, OP_CONSTANT_TRUE | OP_CONSTANT_FALSE) {
            literals[usize::from(inst.op == OP_CONSTANT_TRUE)] = inst.id;
        }
    }
    let code = &mut module.functions;
    let mut defined = vec![usize::MAX; bound];
    let mut conditional = false;
    for (k, inst) in code.insts.iter().enumerate() {
        match inst.op {
            OP_LOGICAL_NOT | OP_LOGICAL_AND | OP_LOGICAL_OR => defined[inst.id as usize] = k,
            OP_BRANCH_CONDITIONAL => conditional = true,
            _ => {}
        }
    }
    if !conditional || literals.contains(&0) {
        return false;
    }
    let mut facts =
        Predicates { literals, known: vec![0; bound], defined, undo: Vec::new(), pending: Vec::new() };
    let mut changed = false;
    enum Visit {
        Block(usize),
        Restore(usize),
    }
    for (begin, end) in functions(code) {
        let blocks = blocks_of(code, begin, end);
        if blocks.len() < 2 {
            continue;
        }
        let flow = Flow::new(blocks);
        let mut todo = vec![Visit::Block(0)];
        while let Some(step) = todo.pop() {
            let i = match step {
                Visit::Restore(mark) => {
                    for id in facts.undo.drain(mark..) {
                        facts.known[id] = 0;
                    }
                    continue;
                }
                Visit::Block(i) => i,
            };
            let block = &flow.blocks[i];
            todo.push(Visit::Restore(facts.undo.len()));
            if let &[pred] = block.preds.as_slice() {
                let last = &code.insts[flow.blocks[pred].end - 1];
                if let (OP_BRANCH_CONDITIONAL, &[cond, yes, no, ..]) = (last.op, code.args(last))
                    && yes != no
                {
                    facts.assume(code, cond, yes == block.label);
                }
            }
            if !facts.undo.is_empty() {
                for k in block.start + 1..block.end {
                    let op = code.insts[k].op;
                    if op == OP_PHI {
                        continue;
                    }
                    let args = code.args_mut(k);
                    for slot in value_operands(op, args.len()).into_iter().flatten() {
                        changed |= facts.replace(&mut args[slot]);
                    }
                }
                for &succ in &block.succs {
                    let next = &flow.blocks[succ];
                    for k in next.start + 1..next.end {
                        if code.insts[k].op != OP_PHI {
                            break;
                        }
                        for edge in code.args_mut(k).chunks_exact_mut(2) {
                            if edge[1] == block.label {
                                changed |= facts.replace(&mut edge[0]);
                            }
                        }
                    }
                }
            }
            todo.extend(flow.children[i].iter().rev().copied().map(Visit::Block));
        }
    }
    changed
}

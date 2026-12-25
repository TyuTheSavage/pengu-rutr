mod epochs;

use std::collections::HashMap;

use super::flow::{Flow, blocks_of, functions};
use super::ops::*;
use super::{DOMINATED, Inst, Module, invariants, opaque_ids, pure, resolve, value_operands};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    op: u32,
    ty: u32,
    version: usize,
    args: Vec<u32>,
    decorations: Vec<Vec<u32>>,
}

fn commutes(op: u32) -> bool {
    matches!(
        op,
        OP_I_ADD | OP_I_MUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_I_EQUAL | OP_I_NOT_EQUAL
            | OP_LOGICAL_AND | OP_LOGICAL_OR | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL
    )
}

pub(super) fn shared(op: u32) -> bool {
    pure(op) & DOMINATED != 0
}

pub(super) fn run(module: &mut Module, reuse_inputs: bool) {
    let inputs = reuse_inputs.then(|| invariants::Inputs::analyze(module));
    if let Some(inputs) = &inputs {
        invariants::hoist(module, inputs);
    }
    let memory = reuse_inputs.then(|| epochs::Epochs::new(module));
    let mut versions = if reuse_inputs { vec![0; module.functions.len()] } else { Vec::new() };
    let constant = |inst: &Inst| inputs.as_ref().is_some_and(|inputs| inputs.reusable(inst));
    let reusable = |inst: &Inst| {
        shared(inst.op)
            || constant(inst)
            || memory.as_ref().is_some_and(|memory| inst.op == OP_CONVERT_U_TO_PTR || memory.read[inst.id as usize])
    };
    let bound = module.bound as usize;
    let mut decorations: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
    let mut pinned = vec![false; bound];
    for (inst, args) in module.annotations.iter() {
        if !matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) {
            continue;
        }
        if args[1] == DEC_NO_CONTRACTION {
            decorations.entry(args[0]).or_default().push(args[1..].to_vec());
        } else if let Some(p) = pinned.get_mut(args[0] as usize) {
            *p = true;
        }
    }
    let code = &mut module.functions;
    opaque_ids(code, &mut pinned);
    for of in decorations.values_mut() {
        of.sort();
    }

    let mut replace = vec![0u32; bound];
    let mut found = false;
    for (begin, end) in functions(code) {
        let blocks = blocks_of(code, begin, end);
        if blocks.is_empty() || !reuse_inputs && blocks.len() < 2 {
            continue;
        }
        let flow = Flow::new(blocks);
        if let Some(memory) = &memory {
            memory.assign(&flow, &mut versions);
        }
        enum Frame {
            Enter(usize),
            Leave(usize),
        }
        let mut table: HashMap<ExprKey, u32> = HashMap::new();
        let mut undo: Vec<ExprKey> = Vec::new();
        let mut walk = vec![Frame::Enter(0)];
        while let Some(frame) = walk.pop() {
            let b = match frame {
                Frame::Leave(mark) => {
                    for key in undo.drain(mark..) {
                        table.remove(&key);
                    }
                    continue;
                }
                Frame::Enter(b) => b,
            };
            walk.push(Frame::Leave(undo.len()));
            let block = &flow.blocks[b];
            for k in block.start + 1..block.end {
                let inst = &code.insts[k];
                if !reusable(inst) || pinned[inst.id as usize] {
                    continue;
                }
                let mut args = code.args(inst).to_vec();
                let Some(read) = value_operands(inst.op, args.len()) else { continue };
                for i in read {
                    args[i] = resolve(&replace, args[i]);
                }
                if commutes(inst.op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let key = ExprKey {
                    op: inst.op,
                    ty: inst.ty,
                    version: if reuse_inputs && !constant(inst) { versions[k] } else { 0 },
                    args,
                    decorations: decorations.get(&inst.id).cloned().unwrap_or_default(),
                };
                if let Some(&existing) = table.get(&key) {
                    replace[inst.id as usize] = existing;
                    found = true;
                } else {
                    table.insert(key.clone(), inst.id);
                    undo.push(key);
                }
            }
            for &child in flow.children[b].iter().rev() {
                walk.push(Frame::Enter(child));
            }
        }
    }
    if !found {
        return;
    }

    let replaced = |id: u32| replace.get(id as usize).is_some_and(|&to| to != 0);
    module.names.retain(|_, inst, args| inst.op != OP_NAME || !replaced(args[0]));
    module.annotations.retain(|_, inst, args| !matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) || !replaced(args[0]));
    code.retain(|_, inst, args| {
        if reusable(inst) && replaced(inst.id) {
            return false;
        }
        if let Some(read) = value_operands(inst.op, args.len()) {
            for i in read {
                args[i] = resolve(&replace, args[i]);
            }
        }
        true
    });
}

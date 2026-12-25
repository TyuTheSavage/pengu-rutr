use std::collections::HashMap;

use super::super::ops::*;
use super::super::{Module, value_operands};
use super::{Facts, Home};

pub(super) fn retype(module: &mut Module) {
    let mut float = 0;
    let mut uint = 0;
    for (inst, args) in module.decls.iter() {
        match (inst.op, args) {
            (OP_TYPE_FLOAT, [32]) => float = inst.id,
            (OP_TYPE_INT, [32, 0]) => uint = inst.id,
            _ => {}
        }
    }
    if float == 0 || uint == 0 {
        return;
    }
    let facts = Facts::new(module);
    let n = facts.ty.len();
    let free = |id: u32| !facts.pinned[id as usize];
    let mut as_float = HashMap::new();
    let mut undef = None;
    for (inst, args) in module.decls.iter().filter(|(inst, _)| inst.ty == float) {
        match inst.op {
            OP_CONSTANT => {
                as_float.insert(args[0], inst.id);
            }
            OP_CONSTANT_NULL => {
                as_float.insert(0, inst.id);
            }
            OP_UNDEF => undef = Some(inst.id),
            _ => {}
        }
    }
    let code = &module.functions;
    let mut nodes = Vec::new();
    let mut live = vec![false; n];
    let mut values = vec![0; n];
    for (inst, args) in code.iter() {
        if inst.ty != uint || !free(inst.id) {
            continue;
        }
        match inst.op {
            OP_BITCAST if facts.ty[args[0] as usize] == float => values[inst.id as usize] = args[0],
            OP_PHI | OP_SELECT => {
                nodes.push(inst.id);
                live[inst.id as usize] = true;
                values[inst.id as usize] = inst.id;
            }
            _ => {}
        }
    }
    if nodes.is_empty() {
        return;
    }
    for (inst, args) in module.decls.iter() {
        if inst.ty != uint || !free(inst.id) {
            continue;
        }
        let id = match inst.op {
            OP_CONSTANT => as_float.get(&args[0]).copied(),
            OP_CONSTANT_NULL => as_float.get(&0).copied(),
            OP_UNDEF => undef,
            _ => None,
        };
        if let Some(id) = id {
            values[inst.id as usize] = id;
        }
    }
    let mut edges = vec![Vec::new(); n];
    let mut invalid = Vec::new();
    let mut casts = Vec::new();
    for (k, (inst, args)) in code.iter().enumerate() {
        match inst.op {
            OP_BITCAST if inst.ty == float && live[args[0] as usize] && free(inst.id) => casts.push(k),
            OP_PHI | OP_SELECT if live[inst.id as usize] => {
                for i in inputs(inst.op, args.len()) {
                    let source = args[i] as usize;
                    if values[source] == 0 {
                        invalid.push(inst.id);
                    } else if live[source] && args[i] != inst.id {
                        edges[inst.id as usize].push(args[i]);
                        edges[source].push(inst.id);
                    }
                }
            }
            _ => {
                let read = value_operands(inst.op, args.len()).into_iter().flatten();
                invalid.extend(read.map(|i| args[i]).filter(|&id| live[id as usize]));
            }
        }
    }
    while let Some(id) = invalid.pop() {
        if std::mem::take(&mut live[id as usize]) {
            invalid.extend_from_slice(&edges[id as usize]);
        }
    }
    let code = &mut module.functions;
    for id in nodes {
        let Home::Functions(k) = facts.definition[id as usize] else { continue };
        if !live[id as usize] {
            continue;
        }
        code.insts[k].ty = float;
        let op = code.insts[k].op;
        let args = code.args_mut(k);
        for i in inputs(op, args.len()) {
            args[i] = values[args[i] as usize];
        }
    }
    for k in casts {
        if live[code.args_mut(k)[0] as usize] {
            code.insts[k].op = OP_COPY_OBJECT;
        }
    }
}

fn inputs(op: u32, len: usize) -> impl Iterator<Item = usize> {
    let (start, step) = if op == OP_SELECT { (1, 1) } else { (0, 2) };
    (start..len).step_by(step)
}

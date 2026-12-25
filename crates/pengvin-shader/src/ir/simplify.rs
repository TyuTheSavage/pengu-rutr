use std::ops::Range;

use super::ops::*;
use super::{Module, UNREAD, pure};

fn inputs(op: u32, n: usize) -> Option<Range<usize>> {
    Some(match op {
        OP_COMPOSITE_EXTRACT | OP_LOAD | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN_VALUE => 0..1,
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE | OP_STORE => 0..2,
        OP_FUNCTION_CALL | OP_VARIABLE | OP_MIX_F16 | OP_TEX_SAMPLE..=OP_UAV_ATOMIC => 1..n,
        OP_BUFFER_LOAD..=OP_BUFFER_ATOMIC => 2..n,
        OP_FUNCTION | OP_FUNCTION_END | OP_LABEL | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_BRANCH => 0..0,
        OP_PHI | OP_COPY_OBJECT | OP_GLSL..=OP_GLSL_LAST | OP_BVH64_INTERSECT_RAY | OP_NVK..=OP_NVK_PAIR_FENCE => 0..n,
        _ if pure(op) & UNREAD != 0 => 0..n,
        _ => return None,
    })
}

pub(super) fn run(module: &mut Module) {
    for _ in 0..8 {
        if !once(module) {
            break;
        }
    }
}

fn once(module: &mut Module) -> bool {
    let code = &mut module.functions;
    let mut replace = vec![0u32; module.bound as usize];
    let mut branches = Vec::new();
    let mut found = false;
    for (k, (inst, args)) in code.iter().enumerate() {
        match inst.op {
            OP_PHI => {
                let mut values = args.iter().step_by(2).copied().filter(|&v| v != inst.id);
                if let Some(v) = values.next()
                    && values.all(|other| v == other)
                {
                    replace[inst.id as usize] = v;
                    found = true;
                }
            }
            OP_COPY_OBJECT => {
                replace[inst.id as usize] = args[0];
                found = true;
            }
            OP_SELECTION_MERGE => {
                if let Some(next) = code.insts.get(k + 1)
                    && let (OP_BRANCH_CONDITIONAL, [_, yes, no, ..]) = (next.op, code.args(next))
                    && *yes == args[0]
                    && *no == args[0]
                {
                    branches.push(k);
                }
            }
            _ => {}
        }
    }
    if !found && branches.is_empty() {
        return false;
    }
    for inst in &module.annotations.insts {
        if matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) {
            replace[module.annotations.args(inst)[0] as usize] = 0;
        }
    }
    for (inst, args) in code.iter() {
        if inputs(inst.op, args.len()).is_none() {
            for &word in args {
                if let Some(slot) = replace.get_mut(word as usize) {
                    *slot = 0;
                }
            }
        }
    }
    let mut path = Vec::new();
    for id in 1..replace.len() {
        if replace[id] == 0 {
            continue;
        }
        let mut at = id;
        let target = loop {
            match replace[at] {
                0 => break at as u32,
                u32::MAX => break 0,
                next => {
                    path.push(at);
                    replace[at] = u32::MAX;
                    at = next as usize;
                }
            }
        };
        for i in path.drain(..) {
            replace[i] = target;
        }
    }
    if branches.is_empty() && replace.iter().all(|&v| v == 0) {
        return false;
    }
    module.names.retain(|_, inst, args| inst.op != OP_NAME || replace[args[0] as usize] == 0);
    let mut branches = branches.into_iter().peekable();
    code.retain(|k, inst, args| {
        if (matches!(inst.op, OP_PHI | OP_COPY_OBJECT) && replace[inst.id as usize] != 0)
            || branches.peek() == Some(&k)
        {
            return false;
        }
        if branches.next_if(|&merge| merge + 1 == k).is_some() {
            inst.op = OP_BRANCH;
            args[0] = args[1];
            inst.len = 1;
            return true;
        }
        if let Some(range) = inputs(inst.op, args.len()) {
            for word in &mut args[range] {
                let id = replace[*word as usize];
                if id != 0 {
                    *word = id;
                }
            }
        }
        true
    });
    true
}

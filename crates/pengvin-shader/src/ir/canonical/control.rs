use std::collections::HashMap;

use super::super::flow::{blocks_of, functions};
use super::super::ops::*;
use super::super::{Module, resolve};

pub(super) fn collapse(module: &mut Module) -> bool {
    let code = &module.functions;
    let bound = module.bound as usize;
    let mut constant = vec![None; bound];
    for inst in &module.decls.insts {
        if matches!(inst.op, OP_CONSTANT_TRUE | OP_CONSTANT_FALSE) {
            constant[inst.id as usize] = Some(inst.op == OP_CONSTANT_TRUE);
        }
    }
    let mut protected = vec![false; bound];
    for (inst, args) in code.iter() {
        match (inst.op, args) {
            (OP_LOOP_MERGE, &[merge, next, ..]) => {
                protected[merge as usize] = true;
                protected[next as usize] = true;
            }
            (OP_SELECTION_MERGE, &[merge, ..]) => protected[merge as usize] = true,
            _ => {}
        }
    }
    let mut lost = vec![false; bound];
    let mut moved = vec![0; bound];
    let mut target = vec![0; bound];
    let mut dead = vec![false; code.len()];
    let mut branch = vec![0; code.len()];
    let mut parent = vec![0; code.len()];
    let mut changed = false;
    for (begin, end) in functions(code) {
        let blocks = blocks_of(code, begin, end);
        if blocks.len() < 2 {
            continue;
        }
        let mut simple = Vec::new();
        let mut structured = vec![false; blocks.len()];
        for (i, block) in blocks.iter().enumerate() {
            let last = &code.insts[block.end - 1];
            let merge = code.insts[block.end - 2].op;
            structured[i] = matches!(merge, OP_SELECTION_MERGE | OP_LOOP_MERGE);
            if let (OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, &[cond, yes, no, ..]) = (last.op, merge, code.args(last)) {
                let selected =
                    if yes == no { Some(yes) } else { constant[cond as usize].map(|v| if v { yes } else { no }) };
                simple.extend(selected.map(|id| (i, id)));
            }
        }
        if !simple.is_empty() {
            for &(i, id) in &simple {
                target[blocks[i].label as usize] = id;
            }
            let mut reach = vec![false; blocks.len()];
            let mut todo = vec![0];
            while let Some(i) = todo.pop() {
                if std::mem::replace(&mut reach[i], true) {
                    continue;
                }
                let block = &blocks[i];
                let pick = target[block.label as usize];
                todo.extend(block.succs.iter().copied().filter(|&next| pick == 0 || blocks[next].label == pick));
            }
            let index: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
            let reached = |label: u32| reach[index[&label]];
            let valid = blocks.iter().enumerate().filter(|&(i, _)| reach[i]).all(|(i, b)| {
                let merges = || {
                    let merge = &code.insts[b.end - 2];
                    let labels = if merge.op == OP_LOOP_MERGE { 2 } else { 1 };
                    code.args(merge)[..labels].iter().all(|&label| reached(label))
                };
                let entered = |edges: &[u32]| {
                    edges.iter().skip(1).step_by(2).any(|&pred| {
                        let pick = target[pred as usize];
                        reached(pred) && (pick == 0 || pick == b.label)
                    })
                };
                (!structured[i] || target[b.label as usize] != 0 || merges())
                    && code.insts[b.start + 1..b.end]
                        .iter()
                        .take_while(|inst| inst.op == OP_PHI)
                        .all(|phi| entered(code.args(phi)))
            });
            if valid {
                for &(i, id) in &simple {
                    let block = &blocks[i];
                    dead[block.end - 2] = true;
                    branch[block.end - 1] = id;
                }
                for (i, b) in blocks.iter().enumerate() {
                    if reach[i] {
                        for k in b.start + 1..b.end {
                            if code.insts[k].op != OP_PHI {
                                break;
                            }
                            parent[k] = b.label;
                        }
                    } else {
                        lost[b.label as usize] = true;
                        dead[b.start..b.end].fill(true);
                        for inst in &code.insts[b.start + 1..b.end] {
                            if inst.ty != 0 {
                                lost[inst.id as usize] = true;
                            }
                        }
                    }
                }
                changed = true;
                continue;
            }
            for &(i, _) in &simple {
                target[blocks[i].label as usize] = 0;
            }
        }
        for i in 1..blocks.len() {
            let first = &blocks[i - 1];
            let second = &blocks[i];
            if structured[i - 1]
                || structured[i]
                || protected[second.label as usize]
                || second.preds.as_slice() != [i - 1]
                || code.insts[first.end - 1].op != OP_BRANCH
                || code.insts[second.start + 1].op == OP_PHI
            {
                continue;
            }
            moved[second.label as usize] = resolve(&moved, first.label);
            lost[second.label as usize] = true;
            dead[first.end - 1] = true;
            dead[second.start] = true;
            changed = true;
        }
    }
    if !changed {
        return false;
    }
    module.names.retain(|_, inst, args| inst.op != OP_NAME || !lost[args[0] as usize]);
    module.annotations.retain(|_, inst, args| {
        !matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) || !lost[args[0] as usize]
    });
    module.functions.retain(|k, inst, args| {
        if dead[k] {
            return false;
        }
        match inst.op {
            OP_BRANCH_CONDITIONAL if branch[k] != 0 => {
                inst.op = OP_BRANCH;
                args[0] = branch[k];
                inst.len = 1;
            }
            OP_PHI => {
                let mut write = 0;
                for read in (0..args.len()).step_by(2) {
                    let pred = args[read + 1];
                    let chosen = target[pred as usize];
                    if parent[k] != 0 && (lost[pred as usize] || chosen != 0 && chosen != parent[k]) {
                        continue;
                    }
                    args[write] = args[read];
                    args[write + 1] = resolve(&moved, pred);
                    write += 2;
                }
                inst.len = write as u32;
            }
            _ => {}
        }
        true
    });
    true
}

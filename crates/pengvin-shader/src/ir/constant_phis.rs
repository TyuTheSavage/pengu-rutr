use std::collections::HashMap;

use super::Module;
use super::flow::{Flow, blocks_of, functions};
use super::ops::*;

const NONE: usize = usize::MAX;

pub(super) fn run(module: &mut Module) {
    let mut constant = vec![false; module.bound as usize];
    for inst in &module.decls.insts {
        constant[inst.id as usize] = matches!(inst.op, OP_CONSTANT_TRUE..=OP_CONSTANT_NULL);
    }
    let code = &mut module.functions;
    for (begin, end) in functions(code) {
        let blocks = blocks_of(code, begin, end);
        let mut phis = Vec::new();
        for (b, block) in blocks.iter().enumerate() {
            let rows = block.start + 1..block.end;
            phis.extend(
                rows.take_while(|&k| code.insts[k].op == OP_PHI)
                    .filter(|&k| code.args(&code.insts[k]).iter().step_by(2).all(|&id| constant[id as usize]))
                    .map(|k| (b, k)),
            );
        }
        if phis.is_empty() {
            continue;
        }
        let flow = Flow::new(blocks);
        let index: HashMap<u32, usize> = flow.blocks.iter().enumerate().map(|(b, block)| (block.label, b)).collect();
        let mut above = vec![NONE; flow.blocks.len()];
        for (b, children) in flow.children.iter().enumerate() {
            for &child in children {
                above[child] = b;
            }
        }
        for (b, k) in phis {
            let fork = above[b];
            if fork == NONE {
                continue;
            }
            let last = &code.insts[flow.blocks[fork].end - 1];
            let (OP_BRANCH_CONDITIONAL, &[condition, yes, no, ..]) = (last.op, code.args(last)) else { continue };
            let arm = |from: u32| {
                let mut at = *index.get(&from)?;
                let mut arm = flow.blocks[b].label;
                while at != fork {
                    if above[at] == fork && flow.blocks[at].preds != [fork] || above[at] == NONE {
                        return None;
                    }
                    arm = flow.blocks[at].label;
                    at = above[at];
                }
                [yes, no].iter().position(|&label| label == arm)
            };
            let mut chosen = [0; 2];
            let settled = yes != no
                && code.args(&code.insts[k]).chunks_exact(2).all(|edge| {
                    arm(edge[1]).is_some_and(|arm| {
                        let first = chosen[arm] == 0;
                        if first {
                            chosen[arm] = edge[0];
                        }
                        first || chosen[arm] == edge[0]
                    })
                });
            if settled && !chosen.contains(&0) {
                let inst = &mut code.insts[k];
                inst.op = OP_SELECT;
                inst.len = 3;
                code.args_mut(k).copy_from_slice(&[condition, chosen[0], chosen[1]]);
            }
        }
        for block in &flow.blocks {
            let rows = &mut code.insts[block.start + 1..block.end];
            let phis = rows.iter().take_while(|inst| matches!(inst.op, OP_PHI | OP_SELECT)).count();
            rows[..phis].sort_by_key(|inst| inst.op != OP_PHI);
        }
    }
}

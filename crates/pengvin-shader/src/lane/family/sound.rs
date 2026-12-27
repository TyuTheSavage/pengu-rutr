use super::super::graph::Graph;
use super::super::ir::*;
use super::super::pass::needed;
use super::super::{Refused, refuse};

pub(in crate::lane) fn check(f: &Func) -> Result<(), Refused> {
    let count = f.blocks.len() as At;
    if f.blocks.iter().any(|block| successors(block.end).iter().any(|&to| to >= count)) {
        return refuse("a rebuilt flow that leaves for nowhere");
    }
    let g = Graph::of(f);
    for &b in &g.order {
        let block = &f.blocks[b as usize];
        if successors(block.end).iter().any(|&to| !f.blocks[to as usize].preds.contains(&b)) {
            return refuse("a rebuilt flow with an edge only one side knows");
        }
        for (k, &p) in block.preds.iter().enumerate().filter(|&(_, &p)| g.reached(p)) {
            if block.preds[..k].contains(&p) || !successors(f.blocks[p as usize].end).contains(&b) {
                return refuse("a rebuilt flow with an edge no block takes");
            }
        }
        for &p in &block.phis {
            let inst = &f.insts[p.0 as usize];
            if inst.op != Op::Phi || inst.home != b || inst.args.len() != block.preds.len() {
                return refuse("a rebuilt value that misses one of its ways in");
            }
        }
    }
    if !g.reducible(f) {
        return refuse("a rebuilt loop entered in two places");
    }
    let live = needed(f, &g.order);
    let mut spot = vec![usize::MAX; f.insts.len()];
    for &b in &g.order {
        for (k, &v) in f.blocks[b as usize].body.iter().enumerate() {
            if f.insts[v.0 as usize].home != b || spot[v.0 as usize] != usize::MAX {
                return refuse("a rebuilt value in two places");
            }
            spot[v.0 as usize] = k;
        }
        for &p in &f.blocks[b as usize].phis {
            spot[p.0 as usize] = 0;
        }
    }
    let mut late = vec![(u32::MAX, usize::MAX); f.insts.len()];
    let mut work: Vec<(V, At, usize)> = Vec::new();
    for &b in &g.order {
        let block = &f.blocks[b as usize];
        for (k, &v) in block.body.iter().enumerate() {
            if live[v.0 as usize] {
                let inst = &f.insts[v.0 as usize];
                work.extend(inst.args.iter().chain(&inst.guard).map(|&a| (a, b, k)));
            }
        }
        if let End::If(c, ..) = block.end {
            if f.ty(c) != Ty::Bool {
                return refuse("a rebuilt branch on something that is no condition");
            }
            work.push((c, b, block.body.len()));
        }
        for &p in block.phis.iter().filter(|p| live[p.0 as usize]) {
            for (&from, &a) in block.preds.iter().zip(f.args(p)) {
                if g.reached(from) {
                    if f.ty(a) != f.ty(p) {
                        return refuse("a rebuilt value of two kinds");
                    }
                    work.push((a, from, f.blocks[from as usize].body.len()));
                }
            }
        }
    }
    let mut steps = 0usize;
    let most = 64 * f.insts.len() + 4096;
    while let Some((v, at, before)) = work.pop() {
        steps += 1;
        if steps > most {
            break;
        }
        let k = v.0 as usize;
        let inst = &f.insts[k];
        if inst.home == NOWHERE {
            if late[k] == (at, before) {
                continue;
            }
            late[k] = (at, before);
            work.extend(inst.args.iter().map(|&a| (a, at, before)));
            continue;
        }
        let inside = if inst.home == at { inst.op == Op::Phi || spot[k] < before } else { g.dominates(inst.home, at) };
        if spot[k] == usize::MAX || !inside {
            return refuse("a rebuilt value used before it exists");
        }
    }
    Ok(())
}

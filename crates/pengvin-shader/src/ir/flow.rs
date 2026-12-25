use std::collections::HashMap;

use super::Code;
use super::ops::*;

pub(crate) struct Block {
    pub(crate) label: u32,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) succs: Vec<usize>,
    pub(crate) preds: Vec<usize>,
}

pub(crate) fn functions(code: &Code) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut begin = None;
    for (k, inst) in code.insts.iter().enumerate() {
        match inst.op {
            OP_FUNCTION => begin = Some(k),
            OP_FUNCTION_END => out.extend(begin.take().map(|begin| (begin, k))),
            _ => {}
        }
    }
    out
}

pub(crate) fn targets(op: u32, args: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let (head, tail) = match op {
        OP_BRANCH => (0..args.len().min(1), args.len()),
        OP_BRANCH_CONDITIONAL if args.len() >= 3 => (1..3, args.len()),
        OP_SWITCH if args.len() >= 2 => (1..2, 3),
        _ => (0..0, args.len()),
    };
    head.chain((tail..args.len()).step_by(2)).map(move |i| args[i])
}

pub(crate) fn blocks_of(code: &Code, begin: usize, end: usize) -> Vec<Block> {
    let starts: Vec<usize> = (begin + 1..end).filter(|&k| code.insts[k].op == OP_LABEL).collect();
    let mut index = HashMap::new();
    let mut blocks = Vec::with_capacity(starts.len());
    for (b, &start) in starts.iter().enumerate() {
        let label = code.insts[start].id;
        index.insert(label, b);
        let end = starts.get(b + 1).copied().unwrap_or(end);
        blocks.push(Block { label, start, end, succs: Vec::new(), preds: Vec::new() });
    }
    for b in 0..blocks.len() {
        let last = &code.insts[blocks[b].end - 1];
        for target in targets(last.op, code.args(last)) {
            if let Some(&s) = index.get(&target)
                && !blocks[b].succs.contains(&s)
            {
                blocks[b].succs.push(s);
                blocks[s].preds.push(b);
            }
        }
    }
    blocks
}

pub(crate) struct Flow {
    pub(crate) blocks: Vec<Block>,
    pub(crate) rpo: Vec<usize>,
    pub(crate) reachable: Vec<bool>,
    pub(crate) children: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
}

impl Flow {
    pub(crate) fn new(blocks: Vec<Block>) -> Self {
        let n = blocks.len();
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        reachable[0] = true;
        while let Some((b, next_idx)) = stack.last_mut() {
            let b = *b;
            if *next_idx < blocks[b].succs.len() {
                let succ = blocks[b].succs[*next_idx];
                *next_idx += 1;
                if !reachable[succ] {
                    reachable[succ] = true;
                    stack.push((succ, 0));
                }
            } else {
                postorder.push(b);
                stack.pop();
            }
        }
        postorder.reverse();
        let rpo = postorder;
        let mut rpo_num = vec![usize::MAX; n];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_num[b] = idx;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); rpo.len()];
        for (u_rpo, &u) in rpo.iter().enumerate() {
            for &v in &blocks[u].succs {
                let v_rpo = rpo_num[v];
                if v_rpo != usize::MAX {
                    preds[v_rpo].push(u_rpo);
                }
            }
        }
        let mut idom = vec![usize::MAX; rpo.len()];
        idom[0] = 0;
        let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
            while b1 != b2 {
                while b1 > b2 {
                    b1 = idom[b1];
                }
                while b2 > b1 {
                    b2 = idom[b2];
                }
            }
            b1
        };
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..rpo.len() {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_idom = if new_idom == usize::MAX { p } else { intersect(p, new_idom, &idom) };
                    }
                }
                if new_idom != usize::MAX && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b_rpo in 1..rpo.len() {
            let p_rpo = idom[b_rpo];
            if p_rpo != usize::MAX {
                children[rpo[p_rpo]].push(rpo[b_rpo]);
            }
        }
        Self { blocks, rpo, reachable, children, preds, idom }
    }

    pub(crate) fn frontiers(&self) -> Vec<Vec<usize>> {
        let mut df: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
        for (b_rpo, preds) in self.preds.iter().enumerate() {
            if preds.len() < 2 {
                continue;
            }
            let b = self.rpo[b_rpo];
            let stop = self.idom[b_rpo];
            for &p_rpo in preds {
                let mut runner = p_rpo;
                while runner != stop && runner != usize::MAX {
                    let r_blk = self.rpo[runner];
                    if !df[r_blk].contains(&b) {
                        df[r_blk].push(b);
                    }
                    runner = self.idom[runner];
                }
            }
        }
        df
    }
}

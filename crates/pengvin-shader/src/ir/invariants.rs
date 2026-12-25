use super::flow::{Flow, blocks_of, functions};
use super::ops::*;
use super::{ANYWHERE, Code, Inst, Module, gvn, nvk, pure, values};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reuse {
    Never,
    Pure,
    Read,
}

pub(super) struct Inputs {
    reuse: Vec<Reuse>,
}

impl Inputs {
    pub(super) fn analyze(module: &Module) -> Self {
        let bound = module.bound as usize;
        let mut roots = vec![0u32; bound];
        let mut constant = vec![false; bound];
        let mut literals = vec![None; bound];
        let mut arrays = vec![false; bound];
        let mut reuse = vec![Reuse::Never; bound];
        for (inst, args) in module.decls.iter().chain(module.functions.iter()) {
            let id = inst.id as usize;
            match (inst.op, args) {
                (OP_CONSTANT, &[bits]) => literals[id] = Some(bits),
                (OP_CONSTANT_COMPOSITE, _) => arrays[id] = true,
                (OP_VARIABLE, &[class, ref init @ ..]) => {
                    roots[id] = inst.id;
                    constant[id] = match class {
                        SC_PUSH_CONSTANT | SC_INPUT | SC_UNIFORM | SC_UNIFORM_CONSTANT => true,
                        SC_FUNCTION => init.first().is_some_and(|&v| arrays[v as usize]),
                        _ => false,
                    };
                }
                (OP_ACCESS_CHAIN, &[base, ..]) => roots[id] = roots[base as usize],
                (OP_LOAD, _) => {}
                (OP_NVK..=OP_NVK_LAST, _) => {
                    if nvk::constant_read(inst.op, args, &literals) {
                        reuse[id] = Reuse::Read;
                    } else if nvk::pure(inst.op) {
                        reuse[id] = Reuse::Pure;
                    }
                }
                _ => {}
            }
        }
        for (inst, args) in module.functions.iter() {
            if matches!(inst.op, OP_ACCESS_CHAIN | OP_LOAD | OP_VARIABLE | OP_NVK..=OP_NVK_LAST) {
                continue;
            }
            for arg in values(inst.op, args) {
                if let Some(&root) = roots.get(arg as usize) {
                    constant[root as usize] = false;
                }
            }
        }
        for (inst, args) in module.functions.iter() {
            if let (OP_LOAD, &[ptr]) = (inst.op, args)
                && constant[roots[ptr as usize] as usize]
            {
                reuse[inst.id as usize] = Reuse::Read;
            }
        }
        Self { reuse }
    }

    pub(super) fn reusable(&self, inst: &Inst) -> bool {
        self.reuse[inst.id as usize] != Reuse::Never
    }

    fn can_move(&self, inst: &Inst, guaranteed: bool) -> bool {
        if self.reusable(inst) {
            return guaranteed || self.reuse[inst.id as usize] == Reuse::Pure;
        }
        let anywhere = pure(inst.op) & ANYWHERE != 0 && !matches!(inst.op, OP_GLSL..=OP_GLSL_LAST);
        gvn::shared(inst.op) && (guaranteed || anywhere)
    }
}

fn natural_loop(flow: &Flow, header: usize, mark: &mut [usize]) -> Option<usize> {
    let mut entries = flow.blocks[header].preds.iter().copied().filter(|&b| flow.reachable[b]);
    let [p, q] = [entries.next()?, entries.next()?];
    if entries.next().is_some() {
        return None;
    }
    let (pre, back) = if flow.children[p].contains(&header) {
        (p, q)
    } else if flow.children[q].contains(&header) {
        (q, p)
    } else {
        return None;
    };
    if flow.blocks[pre].succs.as_slice() != [header] {
        return None;
    }
    mark[header] = header;
    let mut todo = vec![back];
    while let Some(b) = todo.pop() {
        if b == pre {
            return None;
        }
        if mark[b] == header || !flow.reachable[b] {
            continue;
        }
        mark[b] = header;
        todo.extend_from_slice(&flow.blocks[b].preds);
    }
    Some(pre)
}

pub(super) fn hoist(module: &mut Module, inputs: &Inputs) {
    let code = &module.functions;
    let mut home = vec![usize::MAX; module.bound as usize];
    let mut moved = vec![false; code.len()];
    let mut insert = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (begin, end) in functions(code) {
        if !code.insts[begin..end].iter().any(|inst| inst.op == OP_LOOP_MERGE) {
            continue;
        }
        let blocks = blocks_of(code, begin, end);
        if blocks.len() < 2 {
            continue;
        }
        let flow = Flow::new(blocks);
        let mut mark = vec![usize::MAX; flow.blocks.len()];
        let mut loops = Vec::new();
        for &b in &flow.rpo {
            let block = &flow.blocks[b];
            for inst in &code.insts[block.start + 1..block.end] {
                if inst.op == OP_LOOP_MERGE {
                    loops.push(b);
                } else if inst.ty != 0 {
                    home[inst.id as usize] = b;
                }
            }
        }
        for header in loops {
            let Some(pre) = natural_loop(&flow, header, &mut mark) else { continue };
            let destination = flow.blocks[pre].end - 1;
            if code.insts[destination].op != OP_BRANCH
                || matches!(code.insts[destination - 1].op, OP_SELECTION_MERGE | OP_LOOP_MERGE)
            {
                continue;
            }
            let mut next = Some(header);
            for &b in &flow.rpo {
                if mark[b] != header {
                    continue;
                }
                let block = &flow.blocks[b];
                let guaranteed = next == Some(b);
                if guaranteed {
                    next = match &block.succs[..] {
                        [succ] if flow.blocks[*succ].preds.as_slice() == [b] => Some(*succ),
                        _ => None,
                    };
                }
                for k in block.start + 1..block.end - 1 {
                    let inst = &code.insts[k];
                    if moved[k] || inst.ty == 0 || !inputs.can_move(inst, guaranteed) {
                        continue;
                    }
                    if values(inst.op, code.args(inst)).any(|id| mark.get(home[id as usize]) == Some(&header)) {
                        continue;
                    }
                    home[inst.id as usize] = pre;
                    moved[k] = true;
                    insert.entry(destination).or_default().push(k);
                }
            }
        }
    }
    if insert.is_empty() {
        return;
    }
    let mut out = Code::with_capacity(code.len());
    for (k, inst) in code.insts.iter().enumerate() {
        for &before in insert.get(&k).into_iter().flatten() {
            out.copy(code, &code.insts[before]);
        }
        if !moved[k] {
            out.copy(code, inst);
        }
    }
    module.functions = out;
}

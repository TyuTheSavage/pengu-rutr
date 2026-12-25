use std::collections::HashSet;

use super::builder::Builder;
use super::ops::*;
use super::{Code, Module};

pub(super) struct Types {
    word: u32,
    boolean: u32,
    zero: u32,
    no: u32,
    yes: u32,
    upper: HashSet<u32>,
}

fn inputs(op: u32, len: usize) -> impl Iterator<Item = usize> {
    (usize::from(op == OP_SELECT)..len).step_by(if op == OP_PHI { 2 } else { 1 })
}

fn logical(op: u32) -> u32 {
    match op {
        OP_BITWISE_AND => OP_LOGICAL_AND,
        OP_BITWISE_OR => OP_LOGICAL_OR,
        OP_BITWISE_XOR => OP_LOGICAL_NOT_EQUAL,
        OP_NOT => OP_LOGICAL_NOT,
        OP_SELECT | OP_PHI | OP_COPY_OBJECT => op,
        _ => unreachable!(),
    }
}

impl Types {
    pub(super) fn new(b: &mut Builder) -> Self {
        Self {
            word: b.ty_u32(),
            boolean: b.ty_bool(),
            zero: b.const_u32(0),
            no: b.const_bool(false),
            yes: b.const_bool(true),
            upper: std::mem::take(&mut b.upper_half),
        }
    }

    pub(super) fn project(&self, module: &mut Module) {
        let bound = module.bound as usize;
        let mut bit = vec![0u32; bound];
        let mut defs = vec![usize::MAX; bound];
        let mut vector = vec![0u32; bound];
        let mut alias = vec![0; bound];
        let mut wide = 0;
        let mut pair = 0;
        for (inst, args) in module.decls.iter() {
            match (inst.op, args) {
                (OP_TYPE_INT, [64, 0]) => wide = inst.id,
                (OP_TYPE_VECTOR, &[of, 2]) if of == self.word => pair = inst.id,
                (OP_CONSTANT, &[low, ref high @ ..])
                    if (inst.ty == self.word || inst.ty == wide) && high.iter().all(|&high| high == low) =>
                {
                    bit[inst.id as usize] = match low {
                        0 => self.no,
                        u32::MAX => self.yes,
                        _ => 0,
                    }
                }
                _ => {}
            }
        }
        let code = &module.functions;
        let mut exprs = Vec::new();
        let mut uses = Vec::new();
        for (k, (inst, args)) in code.iter().enumerate() {
            let id = inst.id as usize;
            match (inst.op, args) {
                (OP_GROUP_NON_UNIFORM_BALLOT, &[_, flag]) => bit[id] = flag,
                (OP_COMPOSITE_EXTRACT, &[of, 0]) if inst.ty == self.word => {
                    alias[id] = of;
                    defs[id] = k;
                    exprs.push(k);
                }
                (OP_COMPOSITE_CONSTRUCT, &[of, _]) if inst.ty == pair => {
                    alias[id] = of;
                    defs[id] = k;
                    exprs.push(k);
                }
                (OP_BITCAST, &[of]) if inst.ty == pair || inst.ty == wide => {
                    alias[id] = of;
                    defs[id] = k;
                    exprs.push(k);
                }
                (OP_COMPOSITE_CONSTRUCT, &[of, a, b, c]) if [a, b, c] == [self.zero; 3] => vector[id] = of,
                (OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, &[_, mask]) => {
                    let word = vector[mask as usize];
                    if word != 0 {
                        uses.push((k, word as usize));
                    }
                }
                (
                    OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_NOT | OP_SELECT | OP_PHI | OP_COPY_OBJECT,
                    _,
                ) if inst.ty == self.word || inst.ty == wide => {
                    defs[id] = k;
                    exprs.push(k);
                }
                _ => {}
            }
        }
        if uses.is_empty() {
            return;
        }
        let mut valid: Vec<u8> =
            bit.iter().zip(&defs).map(|(&v, &k)| if v != 0 || k != usize::MAX { 3 } else { 0 }).collect();
        loop {
            let mut changed = false;
            for &k in &exprs {
                let inst = &code.insts[k];
                let args = code.args(inst);
                let id = inst.id as usize;
                if valid[id] == 0 {
                    continue;
                }
                let halves = match (inst.op, args) {
                    (OP_COMPOSITE_EXTRACT | OP_COMPOSITE_CONSTRUCT | OP_BITCAST, _) => valid[alias[id] as usize],
                    (OP_SELECT, &[side, high, low]) if self.upper.contains(&side) => {
                        let lo = valid[low as usize] & 1;
                        let hi = valid[high as usize] & 2;
                        alias[id] = match lo | hi {
                            1 => low,
                            2 => high,
                            _ => 0,
                        };
                        lo | hi
                    }
                    _ => inputs(inst.op, args.len()).fold(3, |m, i| m & valid[args[i] as usize]),
                };
                changed |= halves != valid[id];
                valid[id] = halves;
            }
            if !changed {
                break;
            }
        }
        uses.retain(|&(_, id)| valid[id] == 3);
        if uses.is_empty() {
            return;
        }
        let mut todo: Vec<_> = uses.iter().map(|&(_, id)| id).collect();
        let mut add = vec![false; code.len()];
        let mut next = module.bound;
        while let Some(id) = todo.pop() {
            if bit[id] != 0 {
                continue;
            }
            bit[id] = next;
            next += 1;
            let k = defs[id];
            add[k] = true;
            if alias[id] != 0 {
                todo.push(alias[id] as usize);
            } else {
                let inst = &code.insts[k];
                let args = code.args(inst);
                todo.extend(inputs(inst.op, args.len()).map(|i| args[i] as usize));
            }
        }
        let mut out = Code::with_capacity(code.len() + add.iter().filter(|&&add| add).count());
        let mut uses = uses.into_iter().peekable();
        for (k, (inst, args)) in code.iter().enumerate() {
            if let Some((_, id)) = uses.next_if(|&(site, _)| site == k) {
                out.push_for(inst, OP_COPY_OBJECT, self.boolean, inst.id, &[bit[id]]);
                continue;
            }
            out.copy(code, inst);
            if !add[k] {
                continue;
            }
            let id = inst.id as usize;
            if alias[id] != 0 {
                out.push_for(inst, OP_COPY_OBJECT, self.boolean, bit[id], &[bit[alias[id] as usize]]);
                continue;
            }
            let mut args = args.to_vec();
            for i in inputs(inst.op, args.len()) {
                args[i] = bit[args[i] as usize];
            }
            out.push_for(inst, logical(inst.op), self.boolean, bit[id], &args);
        }
        module.bound = next;
        module.functions = out;
    }
}

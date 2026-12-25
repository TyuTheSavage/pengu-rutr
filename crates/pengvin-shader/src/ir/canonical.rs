mod control;
mod float_web;
mod predicates;

use std::collections::HashMap;

use super::ops::*;
use super::{Code, Inst, Module, opaque_ids, resolve, value_operands};

pub(super) fn run(module: &mut Module) {
    predicates::propagate(module);
    for _ in 0..3 {
        let altered = fold(module);
        let joined = control::collapse(module);
        if !joined && !altered {
            break;
        }
    }
    float_web::retype(module);
}

pub(super) fn simplify_paths(module: &mut Module) {
    if predicates::propagate(module) {
        fold(module);
        control::collapse(module);
        super::simplify::run(module);
    }
}

#[derive(Clone, Copy)]
enum Home {
    Nowhere,
    Decls(usize),
    Functions(usize),
}

struct Facts {
    ty: Vec<u32>,
    definition: Vec<Home>,
    pinned: Vec<bool>,
    types: Vec<u32>,
    scalar: Vec<bool>,
    wide: Vec<bool>,
}

impl Facts {
    fn new(module: &Module) -> Self {
        let types = module.types();
        let n = types.len();
        let mut scalar = vec![false; n];
        let mut wide = vec![false; n];
        let mut pinned = vec![false; n];
        let mut ty = vec![0; n];
        let mut definition = vec![Home::Nowhere; n];
        for (k, (inst, args)) in module.decls.iter().enumerate() {
            let id = inst.id as usize;
            match inst.op {
                OP_TYPE_INT | OP_TYPE_FLOAT => {
                    scalar[id] = args[0] == 32;
                    wide[id] = args[0] == 64;
                }
                OP_TYPE_BOOL => scalar[id] = true,
                OP_CONSTANT..=OP_CONSTANT_NULL | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_UNDEF | OP_VARIABLE => {
                    ty[id] = inst.ty;
                    definition[id] = Home::Decls(k);
                }
                _ => {}
            }
        }
        for (inst, args) in module.annotations.iter() {
            if matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) {
                pinned[args[0] as usize] = true;
            }
        }
        for (k, inst) in module.functions.insts.iter().enumerate() {
            if inst.ty != 0 && inst.op != OP_FUNCTION {
                ty[inst.id as usize] = inst.ty;
                definition[inst.id as usize] = Home::Functions(k);
            }
        }
        opaque_ids(&module.functions, &mut pinned);
        Self { ty, definition, pinned, types, scalar, wide }
    }

    fn def<'a>(&self, module: &'a Module, id: u32) -> Option<(&'a Inst, &'a [u32])> {
        let (code, k) = match *self.definition.get(id as usize)? {
            Home::Nowhere => return None,
            Home::Decls(k) => (&module.decls, k),
            Home::Functions(k) => (&module.functions, k),
        };
        let inst = &code.insts[k];
        Some((inst, code.args(inst)))
    }
}

fn evaluate(op: u32, l: u64, r: u64, wide: bool) -> Option<u64> {
    let signed = |x: u64| if wide { x as i64 } else { i64::from(x as i32) };
    let shift = || (r < if wide { 64 } else { 32 }).then_some(r as u32);
    Some(match op {
        OP_I_ADD => l.wrapping_add(r),
        OP_I_SUB => l.wrapping_sub(r),
        OP_I_MUL => l.wrapping_mul(r),
        OP_U_DIV => l.checked_div(r)?,
        OP_U_MOD => l.checked_rem(r)?,
        OP_BITWISE_OR | OP_LOGICAL_OR => l | r,
        OP_BITWISE_AND | OP_LOGICAL_AND => l & r,
        OP_BITWISE_XOR => l ^ r,
        OP_SHIFT_LEFT_LOGICAL => l << shift()?,
        OP_SHIFT_RIGHT_LOGICAL => l >> shift()?,
        OP_SHIFT_RIGHT_ARITHMETIC => (signed(l) >> shift()?) as u64,
        OP_I_EQUAL | OP_LOGICAL_EQUAL => (l == r) as u64,
        OP_I_NOT_EQUAL | OP_LOGICAL_NOT_EQUAL => (l != r) as u64,
        OP_U_GREATER_THAN => (l > r) as u64,
        OP_U_LESS_THAN => (l < r) as u64,
        OP_U_GREATER_THAN_EQUAL => (l >= r) as u64,
        OP_U_LESS_THAN_EQUAL => (l <= r) as u64,
        OP_S_GREATER_THAN => (signed(l) > signed(r)) as u64,
        OP_S_LESS_THAN => (signed(l) < signed(r)) as u64,
        OP_S_GREATER_THAN_EQUAL => (signed(l) >= signed(r)) as u64,
        OP_S_LESS_THAN_EQUAL => (signed(l) <= signed(r)) as u64,
        _ => return None,
    })
}

fn identity(op: u32, x: u32, y: u32, left: Option<u64>, right: Option<u64>, mask: u64) -> Option<u32> {
    if x == y && matches!(op, OP_LOGICAL_OR | OP_LOGICAL_AND | OP_BITWISE_OR | OP_BITWISE_AND) {
        return Some(x);
    }
    if right == Some(0)
        && matches!(op, OP_I_SUB | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC)
    {
        return Some(x);
    }
    for (constant, a, b) in [(right, y, x), (left, x, y)] {
        match (op, constant) {
            (OP_BITWISE_AND | OP_LOGICAL_AND | OP_I_MUL, Some(0)) | (OP_LOGICAL_OR, Some(1)) => return Some(a),
            (OP_BITWISE_OR, Some(v)) if v == mask => return Some(a),
            (OP_BITWISE_AND, Some(v)) if v == mask => return Some(b),
            (OP_I_ADD | OP_BITWISE_OR | OP_BITWISE_XOR | OP_LOGICAL_OR | OP_LOGICAL_NOT_EQUAL, Some(0))
            | (OP_I_MUL | OP_LOGICAL_AND | OP_LOGICAL_EQUAL, Some(1)) => return Some(b),
            _ => {}
        }
    }
    None
}

fn fold(module: &mut Module) -> bool {
    let facts = Facts::new(module);
    let bound = facts.ty.len();
    let mut alias = vec![0; bound];
    let mut literals = vec![None; bound];
    let mut constants = HashMap::new();
    let mut globals = Code::default();
    let mut dead = vec![false; module.functions.len()];
    for (inst, args) in module.decls.iter() {
        let bits = match (inst.op, args) {
            (OP_CONSTANT, &[bits]) => u64::from(bits),
            (OP_CONSTANT, &[low, high]) => u64::from(low) | u64::from(high) << 32,
            (OP_CONSTANT_TRUE, _) => 1,
            (OP_CONSTANT_FALSE | OP_CONSTANT_NULL, _) => 0,
            _ => continue,
        };
        if (facts.scalar[inst.ty as usize] || facts.wide[inst.ty as usize]) && !facts.pinned[inst.id as usize] {
            constants.insert((inst.ty, bits), inst.id);
            literals[inst.id as usize] = Some(bits);
        }
    }
    let def = |id: u32| facts.def(module, id);
    let mut changed = false;
    for (k, (inst, args)) in module.functions.iter().enumerate() {
        let (op, ty, id) = (inst.op, inst.ty, inst.id);
        if ty == 0 || args.is_empty() || facts.pinned[id as usize] {
            continue;
        }
        let wide = facts.wide[ty as usize];
        let scalar = facts.scalar[ty as usize] || wide;
        let mask = if wide { u64::MAX } else { u64::from(u32::MAX) };
        let get = |i: usize| resolve(&alias, args[i]);
        let mut literal = None;
        let replacement = match op {
            OP_COPY_OBJECT => Some(get(0)),
            OP_PHI => {
                let mut inputs = (0..args.len()).step_by(2).map(get).filter(|&v| v != id);
                inputs.next().filter(|&v| inputs.all(|other| other == v))
            }
            OP_SELECT => {
                let (cond, yes, no) = (get(0), get(1), get(2));
                if yes == no {
                    Some(yes)
                } else if let Some(bit) = literals[cond as usize] {
                    Some(if bit != 0 { yes } else { no })
                } else if facts.types[ty as usize] == OP_TYPE_BOOL
                    && literals[yes as usize] == Some(1)
                    && literals[no as usize] == Some(0)
                {
                    Some(cond)
                } else {
                    None
                }
            }
            OP_U_CONVERT | OP_S_CONVERT if scalar => {
                let src = get(0);
                let source = facts.ty[args[0] as usize] as usize;
                if facts.wide[source] || facts.scalar[source] {
                    literal = literals[src as usize]
                        .map(|bits| if op == OP_S_CONVERT && wide { bits as i32 as i64 as u64 } else { bits });
                }
                match def(src) {
                    Some((from, args)) if !wide && facts.wide[source] && matches!(from.op, OP_U_CONVERT | OP_S_CONVERT) => {
                        Some(resolve(&alias, args[0]))
                    }
                    _ => None,
                }
            }
            OP_BITCAST | OP_LOGICAL_NOT | OP_NOT | OP_S_NEGATE => {
                let src = get(0);
                if scalar && let Some(x) = literals[src as usize] {
                    literal = Some(match op {
                        OP_LOGICAL_NOT => x ^ 1,
                        OP_NOT => !x,
                        OP_S_NEGATE => x.wrapping_neg(),
                        _ => x,
                    });
                }
                def(src).filter(|(from, _)| from.op == op).map(|(_, args)| resolve(&alias, args[0]))
            }
            OP_COMPOSITE_EXTRACT | OP_VECTOR_EXTRACT_DYNAMIC if args.len() == 2 => {
                let index =
                    if op == OP_COMPOSITE_EXTRACT { Some(u64::from(args[1])) } else { literals[get(1) as usize] };
                match (def(get(0)), index) {
                    (Some((from, elems)), Some(n))
                        if matches!(from.op, OP_COMPOSITE_CONSTRUCT | OP_CONSTANT_COMPOSITE)
                            && (facts.types[from.ty as usize] != OP_TYPE_VECTOR
                                || elems.iter().all(|&v| facts.ty[v as usize] == ty)) =>
                    {
                        usize::try_from(n).ok().and_then(|i| elems.get(i)).map(|&v| resolve(&alias, v))
                    }
                    (Some((from, &[_, value, at])), Some(n))
                        if from.op == OP_VECTOR_INSERT_DYNAMIC
                            && literals[resolve(&alias, at) as usize] == Some(n) =>
                    {
                        Some(resolve(&alias, value))
                    }
                    _ => None,
                }
            }
            OP_COMPOSITE_CONSTRUCT if facts.types[ty as usize] == OP_TYPE_VECTOR => {
                let mut source = None;
                let complete = (0..args.len()).all(|i| match def(get(i)) {
                    Some((from, &[whole, at])) if from.op == OP_COMPOSITE_EXTRACT && at == i as u32 => {
                        let v = resolve(&alias, whole);
                        *source.get_or_insert(v) == v
                    }
                    _ => false,
                });
                source.filter(|_| complete)
            }
            OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT if scalar => {
                let x = get(0);
                let off = literals[get(1) as usize];
                let width = literals[get(2) as usize];
                let size = if wide { 64 } else { 32 };
                if let (Some(bits), Some(o), Some(n)) = (literals[x as usize], off, width)
                    && n <= size
                    && o <= size - n
                {
                    literal = Some(if n == 0 {
                        0
                    } else {
                        let high = bits << (64 - n - o);
                        if op == OP_BITFIELD_S_EXTRACT {
                            ((high as i64) >> (64 - n)) as u64
                        } else {
                            high >> (64 - n)
                        }
                    });
                }
                (off == Some(0) && width == Some(size)).then_some(x)
            }
            OP_I_ADD
            | OP_I_SUB
            | OP_I_MUL
            | OP_U_DIV
            | OP_U_MOD
            | OP_LOGICAL_EQUAL..=OP_LOGICAL_AND
            | OP_I_EQUAL..=OP_S_LESS_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL..=OP_BITWISE_AND
                if scalar =>
            {
                let (x, y) = (get(0), get(1));
                let (l, r) = (literals[x as usize], literals[y as usize]);
                if let (Some(l), Some(r)) = (l, r) {
                    literal = evaluate(op, l, r, facts.wide[facts.ty[args[0] as usize] as usize]);
                }
                identity(op, x, y, l, r, mask)
            }
            _ => continue,
        };
        let target = if let Some(value) = literal {
            let value = value & mask;
            *constants.entry((ty, value)).or_insert_with(|| {
                let dst = literals.len() as u32;
                literals.push(Some(value));
                let words = [value as u32, (value >> 32) as u32];
                let (op, args) = match facts.types[ty as usize] {
                    OP_TYPE_BOOL if value != 0 => (OP_CONSTANT_TRUE, &[][..]),
                    OP_TYPE_BOOL => (OP_CONSTANT_FALSE, &[][..]),
                    _ => (OP_CONSTANT, &words[..if wide { 2 } else { 1 }]),
                };
                globals.push_for(inst, op, ty, dst, args);
                dst
            })
        } else if let Some(src) = replacement
            && src != id
            && facts.ty.get(src as usize) == Some(&ty)
        {
            src
        } else {
            continue;
        };
        alias[id as usize] = target;
        dead[k] = true;
        changed = true;
    }
    if !changed {
        return false;
    }
    module.bound = literals.len() as u32;
    module.decls.append(&globals);
    module.names.retain(|_, inst, args| inst.op != OP_NAME || alias[args[0] as usize] == 0);
    module.functions.retain(|k, inst, args| {
        if dead[k] {
            return false;
        }
        for i in value_operands(inst.op, args.len()).into_iter().flatten() {
            args[i] = resolve(&alias, args[i]);
        }
        true
    });
    true
}

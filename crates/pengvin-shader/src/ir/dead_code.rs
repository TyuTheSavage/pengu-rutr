use std::collections::{HashMap, HashSet};

use super::ops::*;
use super::{Code, Module, UNREAD, nvk, pure, values};

pub(super) fn run(module: &mut Module, trace_live: bool) {
    let mut class_of_type: HashMap<u32, u32> = HashMap::new();
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    for (inst, args) in module.decls.iter() {
        match inst.op {
            OP_TYPE_POINTER => {
                class_of_type.insert(inst.id, args[0]);
            }
            OP_VARIABLE => {
                type_of.insert(inst.id, inst.ty);
            }
            _ => {}
        }
    }
    let code = &mut module.functions;
    for inst in &code.insts {
        if matches!(inst.op, OP_VARIABLE | OP_ACCESS_CHAIN) {
            type_of.insert(inst.id, inst.ty);
        }
    }
    let class = |ptr: u32| type_of.get(&ptr).and_then(|t| class_of_type.get(t)).copied();
    let removable = |op: u32, args: &[u32]| match op {
        OP_LOAD => args.len() == 1 && matches!(class(args[0]), Some(SC_FUNCTION | SC_INPUT | SC_UNIFORM | SC_PUSH_CONSTANT | SC_STORAGE_BUFFER)),
        OP_NVK..=OP_NVK_LAST if trace_live => nvk::pure(op),
        OP_VECTOR_INSERT_DYNAMIC | OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE | OP_I_ADD_CARRY | OP_I_SUB_BORROW
        | OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED | OP_BIT_REVERSE
            if trace_live =>
        {
            true
        }
        _ => pure(op) & UNREAD != 0,
    };
    let (dead, removed) = if trace_live {
        unreached(code, module.bound as usize, removable)
    } else {
        uncounted(code, module.bound as usize, removable)
    };
    if removed.is_empty() {
        return;
    }
    code.retain(|k, _, _| !dead[k]);
    module.names.retain(|_, inst, args| inst.op != OP_NAME || !removed.contains(&args[0]));
    module.annotations.retain(|_, inst, args| {
        !matches!(inst.op, OP_DECORATE | OP_DECORATE_ID) || !removed.contains(&args[0])
    });
}

fn unreached(code: &Code, bound: usize, removable: impl Fn(u32, &[u32]) -> bool) -> (Vec<bool>, HashSet<u32>) {
    let mut def = vec![usize::MAX; bound];
    let mut dead = vec![false; code.len()];
    let mut roots = Vec::new();
    for (k, (inst, args)) in code.iter().enumerate() {
        if removable(inst.op, args) {
            def[inst.id as usize] = k;
            dead[k] = true;
        } else {
            roots.push(k);
        }
    }
    while let Some(k) = roots.pop() {
        let inst = &code.insts[k];
        for id in values(inst.op, code.args(inst)) {
            if let Some(&source) = def.get(id as usize)
                && source != usize::MAX
                && std::mem::take(&mut dead[source])
            {
                roots.push(source);
            }
        }
    }
    let removed = code.insts.iter().zip(&dead).filter(|&(_, &dead)| dead).map(|(inst, _)| inst.id).collect();
    (dead, removed)
}

fn uncounted(code: &Code, bound: usize, removable: impl Fn(u32, &[u32]) -> bool) -> (Vec<bool>, HashSet<u32>) {
    let read_as_an_id = |op: u32| matches!(op, OP_GLSL..=OP_GLSL_LAST).then(|| op - OP_GLSL);
    let mut uses = vec![0u32; bound];
    let mut def = vec![usize::MAX; bound];
    let mut queue = Vec::new();
    for (k, (inst, args)) in code.iter().enumerate() {
        if removable(inst.op, args) {
            def[inst.id as usize] = k;
            queue.push(k);
        }
        for id in args.iter().copied().chain(read_as_an_id(inst.op)) {
            if let Some(count) = uses.get_mut(id as usize) {
                *count += 1;
            }
        }
    }
    let mut dead = vec![false; code.len()];
    let mut removed = HashSet::new();
    while let Some(k) = queue.pop() {
        let inst = code.insts[k];
        if dead[k] || uses[inst.id as usize] != 0 {
            continue;
        }
        dead[k] = true;
        removed.insert(inst.id);
        for id in code.args(&inst).iter().copied().chain(read_as_an_id(inst.op)) {
            if let Some(count) = uses.get_mut(id as usize) {
                *count -= 1;
                if *count == 0 && def[id as usize] != usize::MAX {
                    queue.push(def[id as usize]);
                }
            }
        }
    }
    (dead, removed)
}

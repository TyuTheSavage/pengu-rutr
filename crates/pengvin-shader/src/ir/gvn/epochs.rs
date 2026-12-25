use super::super::flow::Flow;
use super::super::ops::*;
use super::super::{Module, nvk};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    None,
    Read,
    Write,
}

pub(super) struct Epochs {
    access: Vec<Access>,
    pub(super) read: Vec<bool>,
}

impl Epochs {
    pub(super) fn new(module: &Module) -> Self {
        let bound = module.bound as usize;
        let mut storage = vec![u32::MAX; bound];
        let mut read = vec![false; bound];
        for (inst, args) in module.decls.iter() {
            if matches!(inst.op, OP_TYPE_POINTER | OP_VARIABLE) {
                storage[inst.id as usize] = args[0];
            }
        }
        let access = module.functions.iter().map(|(inst, args)| {
            if inst.ty != 0 && storage[inst.ty as usize] != u32::MAX {
                storage[inst.id as usize] = storage[inst.ty as usize];
            }
            let effect = match (inst.op, args) {
                (OP_LOAD, &[ptr] | &[ptr, MEM_ACCESS_ALIGNED, _])
                    if matches!(storage[ptr as usize], SC_PHYSICAL_STORAGE_BUFFER | SC_STORAGE_BUFFER) =>
                {
                    Access::Read
                }
                (OP_LOAD, &[_, mask, ..])
                    if mask & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 =>
                {
                    Access::Write
                }
                (OP_IMAGE_READ | OP_IMAGE_FETCH, _) if args.get(2).is_none_or(|mask| mask & !0x7f == 0) => Access::Read,
                (op, _) if nvk::ordinary_read(op) => Access::Read,
                (OP_STORE, &[ptr, ..]) if matches!(storage[ptr as usize], SC_FUNCTION | SC_OUTPUT) => Access::None,
                (
                    OP_FUNCTION_CALL
                    | OP_STORE
                    | OP_IMAGE_WRITE
                    | OP_CONTROL_BARRIER
                    | OP_MEMORY_BARRIER
                    | OP_ATOMIC_EXCHANGE..=OP_ATOMIC_XOR
                    | OP_UAV_STORE
                    | OP_UAV_ATOMIC
                    | OP_BUFFER_STORE
                    | OP_BUFFER_ATOMIC
                    | OP_NVK_PAIR_FENCE,
                    _,
                ) => Access::Write,
                _ => Access::None,
            };
            if effect == Access::Read {
                read[inst.id as usize] = true;
            }
            effect
        });
        Self { access: access.collect(), read }
    }

    pub(super) fn assign(&self, flow: &Flow, keys: &mut [usize]) {
        let mut exit = vec![0; flow.blocks.len()];
        for &i in &flow.rpo {
            let block = &flow.blocks[i];
            let mut incoming = block.preds.iter().filter(|&&p| flow.reachable[p]).map(|&p| exit[p]);
            let id = block.start + 1;
            let mut version = incoming.next().filter(|&v| v != 0 && incoming.all(|x| x == v)).unwrap_or(id);
            for k in block.start + 1..block.end {
                match self.access[k] {
                    Access::Read => keys[k] = version,
                    Access::Write => version = k + 1,
                    Access::None => {}
                }
            }
            exit[i] = version;
        }
    }
}

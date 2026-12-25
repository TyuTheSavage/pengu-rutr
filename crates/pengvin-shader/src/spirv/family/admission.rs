use super::*;
use smallvec::SmallVec;
use std::collections::btree_map::Entry;

#[derive(Default)]
pub(super) struct Added(SmallVec<[u32; 16]>);

impl Added {
    pub(super) fn bind(
        &mut self,
        table: &mut BTreeMap<u32, u32>,
        key: u32,
        value: u32,
    ) -> Result<(), SpirvError> {
        match table.entry(key) {
            Entry::Occupied(e) if *e.get() != value => return Err(incompatible()),
            Entry::Occupied(_) => {}
            Entry::Vacant(e) => {
                e.insert(value);
                self.0.push(key);
            }
        }
        Ok(())
    }

    fn undo(self, table: &mut BTreeMap<u32, u32>) {
        for key in self.0 {
            table.remove(&key);
        }
    }
}

#[derive(Default)]
pub(super) struct Pending {
    pub(super) textures: Added,
    pub(super) uploads: Added,
}

impl Library {
    pub(super) fn load(&mut self, words: &[u32], trace: &Trace) -> Result<(), SpirvError> {
        let mut pending = Pending::default();
        if matches!(self.interface, Interface::Compute) {
            return self.append(words, trace, &mut pending);
        }
        let high = self.high;
        let regs = self.regs;
        let ids = (
            self.ut,
            self.ul,
            self.ptr,
            self.boolean,
            self.v4,
            self.push,
            self.pc,
            self.scc,
        );
        let attrs = self.attributes.len();
        let types = self.types.len();
        let helpers = self.helpers.len();
        let vars = self.vars.len();
        let pre = self.pre.len();
        let samplers = self.samplers.len();
        let micro = self.micro.len();
        let Err(error) = self.append(words, trace, &mut pending) else {
            return Ok(());
        };
        if self.programs.is_empty() {
            *self = Self {
                interface: self.interface,
                derivatives: self.derivatives,
                ..Self::default()
            };
            return Err(error);
        }
        pending.textures.undo(&mut self.textures);
        pending.uploads.undo(&mut self.uploads);
        (
            self.ut,
            self.ul,
            self.ptr,
            self.boolean,
            self.v4,
            self.push,
            self.pc,
            self.scc,
        ) = ids;
        self.regs = regs;
        if self.micro.len() > micro {
            self.classes.retain(|_, class| *class as usize <= micro);
            self.micro.truncate(micro);
        }
        if self.high > high {
            self.high = high;
            self.attributes.truncate(attrs);
            self.helpers.truncate(helpers);
            self.vars.truncate(vars);
            self.pre.truncate(pre);
            self.samplers.truncate(samplers);
            self.globals.retain(|_, id| *id <= high);
            self.funcs.retain(|_, id| *id <= high);
            self.symbol.retain(|_, id| *id <= high);
            self.slots.retain(|_, id| *id <= high);
            self.slot_kinds.retain(|&id, _| id <= high);
            self.initial.retain(|&id, _| id <= high);
            if self.types.len() > types {
                self.types.truncate(types);
                self.constants.clear();
                self.decl.clear();
                for row in rows(&self.types) {
                    match op(row) {
                        OP_CONSTANT if row[1] == self.ut => {
                            self.constants.insert(row[3], row[2]);
                        }
                        OP_TYPE_POINTER => {
                            self.decl.insert((OP_TYPE_POINTER, row[2], row[3]), row[1]);
                        }
                        _ => {}
                    }
                }
            }
        }
        Err(error)
    }
}

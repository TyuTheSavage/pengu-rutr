use super::builder::encode_string;
use super::ops::*;
use super::{Code, Inst, Module, numbered};

pub const RAW_DESC: &str = "RADV.raw_desc";
const BVH64: &str = "RADV.bvh64";
const ALU: &str = "RADV.alu";
const NVK: &str = "NVK.pengvin.1";
const NVK_WAVE: &str = "NVK.pengvin.wave.1";

enum Form {
    Core,
    Module,
    Glsl(u32),
    Console(&'static str, u32),
}

fn form(op: u32) -> Form {
    use Form::*;
    match op {
        OP_GLSL..=OP_GLSL_LAST => Glsl(op - OP_GLSL),
        OP_SIN_TURNS | OP_COS_TURNS => Console(ALU, op - OP_SIN_TURNS + 1),
        OP_MIX_F16 => Console(ALU, 3),
        OP_F2I_SAT..=OP_F_MUL_RTZ => Console(ALU, op - OP_F2I_SAT + 7),
        OP_BVH64_INTERSECT_RAY => Console(BVH64, 1),
        OP_TEX_SAMPLE..=OP_BUFFER_ATOMIC => Console(RAW_DESC, op - OP_TEX_SAMPLE + 1),
        OP_NVK..=OP_NVK_LAST => Console(NVK, op - OP_NVK),
        OP_NVK_PAIR_FENCE => Console(NVK_WAVE, 1),
        numbered::FIRST..=numbered::LAST => Module,
        _ => Core,
    }
}

pub fn raw_desc(op: u32) -> u32 {
    OP_TEX_SAMPLE + op - 1
}

fn len(inst: &Inst, args: usize) -> usize {
    let head = 1 + usize::from(inst.ty != 0) + usize::from(inst.id != 0) + args;
    match form(inst.op) {
        Form::Core | Form::Module => head,
        Form::Glsl(_) => head + 2,
        Form::Console(..) if inst.op == OP_MIX_F16 => head + 1,
        Form::Console(..) => head + 2,
    }
}

fn size(code: &Code) -> usize {
    code.insts.iter().map(|inst| len(inst, code.args(inst).len())).sum()
}

struct Writer {
    words: Vec<u32>,
    glsl: u32,
    imports: Vec<(&'static str, u32)>,
    literals: std::collections::HashMap<u32, u32>,
    #[cfg(feature = "op-tally")]
    owners: Vec<Option<crate::spirv::op_tally::Key>>,
}

impl Writer {
    #[inline]
    fn owned(&mut self, _by: Option<&Inst>) {
        #[cfg(feature = "op-tally")]
        self.owners.push(_by.map_or_else(crate::spirv::op_tally::current, |inst| inst.owner));
    }

    fn plain(&mut self, op: u32, args: &[u32]) {
        self.owned(None);
        self.words.push(pack_op(op, 1 + args.len()));
        self.words.extend_from_slice(args);
    }

    fn string(&mut self, op: u32, head: &[u32], text: &str, tail: &[u32]) {
        self.owned(None);
        let text = encode_string(text);
        self.words.push(pack_op(op, 1 + head.len() + text.len() + tail.len()));
        self.words.extend_from_slice(head);
        self.words.extend(text);
        self.words.extend_from_slice(tail);
    }

    fn code(&mut self, code: &Code) {
        for (inst, args) in code.iter() {
            self.owned(Some(inst));
            let form = form(inst.op);
            let op = if matches!(form, Form::Core | Form::Module) { inst.op } else { OP_EXT_INST };
            self.words.push(pack_op(op, len(inst, args.len())));
            if inst.ty != 0 {
                self.words.push(inst.ty);
            }
            if inst.id != 0 {
                self.words.push(inst.id);
            }
            match form {
                Form::Core => self.words.extend_from_slice(args),
                Form::Module => panic!("{} is read from a module only: SPIR-V has no such instruction", numbered::name(inst.op).unwrap_or("an instruction of our own")),
                Form::Glsl(op) => {
                    self.words.extend([self.glsl, op]);
                    self.words.extend_from_slice(args);
                }
                Form::Console(set, op) => {
                    let set = self.imports.iter().find(|(name, _)| *name == set).unwrap().1;
                    if inst.op == OP_MIX_F16 {
                        self.words.extend([set, op + args[0]]);
                        self.words.extend_from_slice(&args[1..]);
                        continue;
                    }
                    self.words.extend([set, op]);
                    let (literals, values) = args.split_at(literals(inst.op));
                    self.words.extend(literals.first().map(|flags| self.literals[flags]));
                    if let [_, base] = literals {
                        let (address, data) = values.split_at(4);
                        self.words.extend_from_slice(address);
                        self.words.push(self.literals[base]);
                        self.words.extend_from_slice(data);
                    } else {
                        self.words.extend_from_slice(values);
                    }
                }
            }
        }
    }
}

fn literals(op: u32) -> usize {
    match op {
        OP_BUFFER_LOAD | OP_BUFFER_STORE | OP_BUFFER_ATOMIC => 2,
        OP_TEX_SAMPLE..=OP_UAV_ATOMIC => 1,
        _ => 0,
    }
}

pub fn write(mut module: Module) -> Vec<u32> {
    let mut out = Writer {
        words: Vec::with_capacity(256 + size(&module.decls) + size(&module.functions)),
        glsl: module.glsl,
        imports: module.paired_waves.then_some((NVK_WAVE, 0)).into_iter().collect(),
        literals: Default::default(),
        #[cfg(feature = "op-tally")]
        owners: Vec::new(),
    };
    if module.paired_waves {
        out.imports.push((NVK_WAVE, 0));
    }
    let mut constants = std::collections::BTreeSet::new();
    for (inst, args) in module.functions.iter() {
        if let Form::Console(set, _) = form(inst.op) {
            if out.imports.iter().all(|(name, _)| *name != set) {
                out.imports.push((set, 0));
            }
            constants.extend(&args[..literals(inst.op)]);
        }
    }
    for import in &mut out.imports {
        import.1 = module.fresh();
    }
    if !constants.is_empty() {
        let word = module.decls.iter().find(|(inst, args)| inst.op == OP_TYPE_INT && **args == [32, 0]).map(|(inst, _)| inst.id);
        let word = word.unwrap_or_else(|| {
            let id = module.fresh();
            module.decls.push(OP_TYPE_INT, 0, id, &[32, 0]);
            id
        });
        for (inst, args) in module.decls.iter() {
            if inst.op == OP_CONSTANT && inst.ty == word {
                out.literals.insert(args[0], inst.id);
            }
        }
        for value in constants {
            if !out.literals.contains_key(&value) {
                let id = module.fresh();
                module.decls.push(OP_CONSTANT, word, id, &[value]);
                out.literals.insert(value, id);
            }
        }
    }

    out.words.extend([SPIRV_MAGIC, SPIRV_VERSION_1_6, SPIRV_GENERATOR, module.bound, 0]);
    for &capability in &module.capabilities {
        out.plain(OP_CAPABILITY, &[capability]);
    }
    for extension in &module.extensions {
        out.string(OP_EXTENSION, &[], extension, &[]);
    }
    out.string(OP_EXT_INST_IMPORT, &[out.glsl], "GLSL.std.450", &[]);
    for (name, id) in out.imports.clone() {
        out.string(OP_EXT_INST_IMPORT, &[id], name, &[]);
    }
    let memory = if module.vulkan_memory_model { MEM_MODEL_VULKAN } else { MEM_MODEL_GLSL450 };
    out.plain(OP_MEMORY_MODEL, &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, memory]);
    out.string(OP_ENTRY_POINT, &[module.model, module.entry], &module.entry_name, &module.interface);
    for code in [&module.modes, &module.names, &module.annotations, &module.decls, &module.functions] {
        out.code(code);
    }
    #[cfg(feature = "op-tally")]
    crate::spirv::op_tally::record_module(&out.words, &out.owners);
    out.words
}

pub fn pack_op(op: u32, words: usize) -> u32 {
    (words as u32) << 16 | op & 0xffff
}

use std::collections::HashMap;
use std::rc::Rc;

use super::flow::{Block, blocks_of, functions};
use super::ops::*;
use super::numbered::{self, Gives, Takes};
use super::{Code, Inst, Module};

pub const MAGIC: u32 = 0x5249_5650;
pub const VERSION: u32 = 1;
pub const NUMBERED_VERSION: u32 = 3;

const MODE: u32 = 0x8100;
const VARIABLE: u32 = 0x8101;
const CONSTANT: u32 = 0x8102;
const UNDEFINED: u32 = 0x8103;
const FUNCTION: u32 = 0x8104;
const END_FUNCTION: u32 = 0x8105;
const CALL: u32 = 0x8106;
const IF: u32 = 0x8107;
const ELSE: u32 = 0x8108;
const END_IF: u32 = 0x8109;
const LOOP: u32 = 0x810a;
const END_LOOP: u32 = 0x810b;
const BREAK: u32 = 0x810c;
const CONTINUE: u32 = 0x810d;
const RETURN: u32 = 0x810e;
const PHI: u32 = 0x810f;
const PHI_SOURCE: u32 = 0x8110;
const VECTOR: u32 = 0x8111;
const CHANNEL: u32 = 0x8112;
const LOAD_GLOBAL: u32 = 0x8113;
const STORE_GLOBAL: u32 = 0x8114;
const ATOMIC_GLOBAL: u32 = 0x8115;
const LOAD_PUSH: u32 = 0x8116;
const DEREF_VARIABLE: u32 = 0x8117;
const DEREF_ARRAY: u32 = 0x8118;
const LOAD_DEREF: u32 = 0x8119;
const STORE_DEREF: u32 = 0x811a;
const ATOMIC_DEREF: u32 = 0x811b;
const ADD_CARRY: u32 = 0x811c;
const SUB_BORROW: u32 = 0x811d;
const WIDE_MUL: u32 = 0x811e;
const FREXP_SIG: u32 = 0x811f;
const FREXP_EXP: u32 = 0x8120;
const RAY_LOAD: u32 = 0x8121;
const PUSH_SIZE: u32 = 0x8122;
const CONTINUING: u32 = 0x8123;

const EXACT: u32 = 1 << 16;
const KEEPS_SPECIALS: u32 = 1 << 17;

const COHERENT: u32 = 1 << 0;
const READ_ONLY: u32 = 1 << 1;

const FLAT: u32 = 1 << 0;
const NO_PERSPECTIVE: u32 = 1 << 1;
const CENTROID: u32 = 1 << 2;
const SAMPLE: u32 = 1 << 3;
const PER_PRIMITIVE: u32 = 1 << 4;
const PER_VERTEX: u32 = 1 << 5;

const NONE: u32 = u32::MAX;

pub const LANES_APART: u32 = 1 << 0;
pub const HAS_BARRIER: u32 = 1 << 1;

pub type Refused = String;

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int { bits: u32, signed: bool },
    Float(u32),
    Vector(u32, u32),
    Matrix(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32),
    RayQuery,
    Structure,
    Other,
}

#[derive(Clone, Debug)]
enum Constant {
    Scalar(u64),
    Composite(Vec<u32>),
    Null,
    Undefined,
}

#[derive(Default, Clone, Debug)]
struct Decorated {
    location: Option<u32>,
    component: u32,
    index: u32,
    builtin: Option<u32>,
    flags: u32,
    exact: bool,
    uniform: bool,
}

impl Decorated {
    fn take(&mut self, kind: u32, word: u32) {
        match kind {
            DEC_LOCATION => self.location = Some(word),
            DEC_COMPONENT => self.component = word,
            DEC_INDEX => self.index = word,
            DEC_BUILTIN => self.builtin = Some(word),
            DEC_FLAT => self.flags |= FLAT,
            DEC_NO_PERSPECTIVE => self.flags |= NO_PERSPECTIVE,
            DEC_CENTROID => self.flags |= CENTROID,
            DEC_SAMPLE => self.flags |= SAMPLE,
            DEC_PER_PRIMITIVE_EXT => self.flags |= PER_PRIMITIVE,
            DEC_PER_VERTEX_KHR => self.flags |= PER_VERTEX,
            DEC_NO_CONTRACTION => self.exact = true,
            DEC_UNIFORM_ID => self.uniform = true,
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
struct Offset {
    fixed: u32,
    moving: Option<u32>,
}

#[derive(Clone, Debug)]
enum Place {
    Global { address: u32, access: u32 },
    Push(Offset),
    Block(u32, Option<u32>),
    Deref { deref: u32, channel: Option<(u32, u32)> },
    Variable(u32),
    Parts(Rc<[Rc<Place>]>),
}

/// How an inlined function that ends in more than one place tells its caller so.
#[derive(Clone)]
struct Ends {
    over: u32,
    value: Option<Rc<Place>>,
}

#[derive(Clone, Debug)]
enum Value {
    None,
    One(u32),
    Many(Rc<[Value]>),
    Pointer(Rc<Place>),
}

struct Loop {
    header: u32,
    merge: u32,
    next: u32,
}

struct Body {
    blocks: Vec<Block>,
    at: HashMap<u32, usize>,
}

enum Step {
    Fell,
    Left,
    At(u32),
}

struct Writer<'a> {
    module: &'a Module,
    code: &'a Code,
    types: HashMap<u32, Ty>,
    constants: HashMap<u32, (u32, Constant)>,
    decorated: HashMap<u32, Decorated>,
    offsets: HashMap<(u32, u32), u32>,
    strides: HashMap<u32, u32>,
    read_only: HashMap<u32, bool>,
    bodies: HashMap<u32, Rc<Body>>,
    ranges: HashMap<u32, (usize, usize)>,
    globals: HashMap<u32, Value>,
    members: HashMap<(u32, u32), Decorated>,
    split: HashMap<u32, Rc<[u32]>>,
    typed: Vec<u32>,
    values: Vec<Value>,
    head: Vec<u32>,
    out: Vec<u32>,
    known: HashMap<(u32, u32, Vec<u64>), u32>,
    specialized: Vec<(u32, u32)>,
    undefined: HashMap<u32, u32>,
    parts: HashMap<u32, Rc<[u32]>>,
    next: u32,
    loops: Vec<Loop>,
    open: Vec<u32>,
    reached: HashMap<u32, bool>,
    returned: Option<Value>,
    inlined: u32,
    locals: Vec<u32>,
    ends: HashMap<u32, Option<Ends>>,
    ending: Option<Ends>,
    left: usize,
}

fn push(out: &mut Vec<u32>, op: u32, words: &[u32]) {
    out.push((words.len() as u32 + 1) << 16 | op);
    out.extend_from_slice(words);
}

pub(crate) struct Interface<'a> {
    pub location: Option<u32>,
    pub builtin: Option<u32>,
    pub component: u32,
    pub decorations: Vec<u32>,
    pub width: u32,
    pub channels: u32,
    pub float: bool,
    pub dimensions: &'a [u32],
}

pub(crate) fn interface(words: &[u32], class: u32) -> Result<Vec<Interface<'_>>, &'static str> {
    let &[MAGIC, VERSION | NUMBERED_VERSION, _, _, _, ref head @ ..] = words else {
        return Err("unknown module header");
    };
    let mut rest = head;
    let mut vars = Vec::new();
    while let Some(&first) = rest.first() {
        let len = (first >> 16) as usize;
        let op = first & 0xffff;
        if len == 0 || len > rest.len() {
            return Err("invalid instruction length");
        }
        if op == FUNCTION {
            break;
        }
        let body = &rest[1..len];
        rest = &rest[len..];
        if op != VARIABLE {
            continue;
        }
        let &[_, storage, location, builtin, slot, flags, shape, rank, ref more @ ..] = body else {
            return Err("short variable declaration");
        };
        if storage != class {
            continue;
        }
        let mut decorations = Vec::new();
        for (flag, decoration) in [
            (FLAT, DEC_FLAT),
            (NO_PERSPECTIVE, DEC_NO_PERSPECTIVE),
            (CENTROID, DEC_CENTROID),
            (SAMPLE, DEC_SAMPLE),
            (PER_PRIMITIVE, DEC_PER_PRIMITIVE_EXT),
            (PER_VERTEX, DEC_PER_VERTEX_KHR),
        ] {
            if flags & flag != 0 {
                decorations.push(decoration);
            }
        }
        vars.push(Interface {
            location: (location != NONE).then_some(location),
            builtin: (builtin != NONE).then_some(builtin),
            component: slot & 0xff,
            decorations,
            width: shape & 0xff,
            channels: shape >> 8 & 0xff,
            float: shape >> 16 == 2,
            dimensions: more.get(..rank as usize).ok_or("short variable dimensions")?,
        });
    }
    Ok(vars)
}

pub(crate) fn specialized_words(words: &[u32], ids: &[u32]) -> HashMap<u32, usize> {
    let (op, id) = if words[0] == MAGIC { (CONSTANT, 1) } else { (OP_SPEC_CONSTANT, 2) };
    let mut places = HashMap::new();
    let mut at = 5;
    while places.len() < ids.len() && at < words.len() {
        if words[at] & 0xffff == op && ids.contains(&words[at + id]) {
            places.insert(words[at + id], at + 3);
        }
        at += (words[at] >> 16) as usize;
    }
    places
}

pub fn write(module: &Module) -> Result<Vec<u32>, Refused> {
    let mut w = Writer::new(module);
    w.declare()?;
    let numbered = module.functions.insts.iter().any(|inst| numbered::needed(inst.op));
    let version = if numbered { NUMBERED_VERSION } else { VERSION };
    let mut out = vec![MAGIC, version, module.model, 0, module.facts()];
    out.append(&mut w.head);
    let order: Vec<u32> = functions(&module.functions)
        .into_iter()
        .map(|(begin, _)| module.functions.insts[begin].id)
        .filter(|&id| w.separate(id))
        .collect();
    for id in order {
        push(&mut out, FUNCTION, &[id, u32::from(id == module.entry)]);
        w.function(id)?;
        out.append(&mut w.head);
        out.append(&mut w.out);
        push(&mut out, END_FUNCTION, &[]);
    }
    out[3] = w.next;
    Ok(out)
}

impl<'a> Writer<'a> {
    fn new(module: &'a Module) -> Self {
        let mut ranges = HashMap::new();
        for (begin, end) in functions(&module.functions) {
            ranges.insert(module.functions.insts[begin].id, (begin, end));
        }
        let mut typed = vec![0; module.bound as usize];
        for inst in module.decls.insts.iter().chain(&module.functions.insts) {
            typed[inst.id as usize] = inst.ty;
        }
        Self {
            module,
            code: &module.functions,
            types: HashMap::new(),
            constants: HashMap::new(),
            decorated: HashMap::new(),
            offsets: HashMap::new(),
            strides: HashMap::new(),
            read_only: HashMap::new(),
            bodies: HashMap::new(),
            ranges,
            globals: HashMap::new(),
            members: HashMap::new(),
            split: HashMap::new(),
            typed,
            values: vec![Value::None; module.bound as usize],
            head: Vec::new(),
            out: Vec::new(),
            known: HashMap::new(),
            specialized: Vec::new(),
            undefined: HashMap::new(),
            parts: HashMap::new(),
            next: module.bound,
            loops: Vec::new(),
            open: Vec::new(),
            reached: HashMap::new(),
            returned: None,
            inlined: 0,
            locals: Vec::new(),
            ends: HashMap::new(),
            ending: None,
            left: 0,
        }
    }

    fn separate(&self, function: u32) -> bool {
        let (begin, _) = self.ranges[&function];
        let head = &self.code.insts[begin];
        matches!(self.types.get(&head.ty), Some(Ty::Void)) && self.code.insts[begin + 1].op != OP_FUNCTION_PARAMETER
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn emit(&mut self, op: u32, words: &[u32]) {
        push(&mut self.out, op, words);
        if matches!(op, IF..=END_LOOP | CONTINUING) {
            self.known.clear();
            self.undefined.clear();
        }
    }

    fn declare(&mut self) -> Result<(), Refused> {
        for (inst, args) in self.module.annotations.iter() {
            match (inst.op, args) {
                (OP_DECORATE | OP_DECORATE_ID, &[id, kind, ref rest @ ..]) => {
                    let word = rest.first().copied().unwrap_or(0);
                    if kind == DEC_ARRAY_STRIDE {
                        self.strides.insert(id, word);
                    }
                    self.decorated.entry(id).or_default().take(kind, word);
                }
                (OP_MEMBER_DECORATE, &[ty, member, DEC_OFFSET, at]) => {
                    self.offsets.insert((ty, member), at);
                }
                (OP_MEMBER_DECORATE, &[ty, _, DEC_NON_WRITABLE]) => {
                    self.read_only.insert(ty, true);
                }
                (OP_MEMBER_DECORATE, &[ty, member, kind, ref rest @ ..]) => {
                    self.members.entry((ty, member)).or_default().take(kind, rest.first().copied().unwrap_or(0));
                }
                _ => {}
            }
        }
        for (inst, args) in self.module.modes.iter() {
            debug_assert_eq!(inst.op, OP_EXECUTION_MODE);
            push(&mut self.head, MODE, &args[1..]);
        }
        let module = self.module;
        for (inst, args) in module.decls.iter() {
            self.declaration(inst, args)?;
        }
        Ok(())
    }

    fn declaration(&mut self, inst: &Inst, args: &[u32]) -> Result<(), Refused> {
        let ty = match (inst.op, args) {
            (OP_TYPE_VOID, _) => Ty::Void,
            (OP_TYPE_BOOL, _) => Ty::Bool,
            (OP_TYPE_INT, &[bits, signed]) => Ty::Int { bits, signed: signed != 0 },
            (OP_TYPE_FLOAT, &[bits]) => Ty::Float(bits),
            (OP_TYPE_VECTOR, &[of, n]) => Ty::Vector(of, n),
            (OP_TYPE_MATRIX, &[of, n]) => Ty::Matrix(of, n),
            (OP_TYPE_ARRAY, &[of, len]) => Ty::Array(of, self.word(len)?),
            (OP_TYPE_RUNTIME_ARRAY, &[of]) => Ty::Array(of, 0),
            (OP_TYPE_STRUCT, members) => Ty::Struct(members.to_vec()),
            (OP_TYPE_POINTER, &[_, of]) => Ty::Pointer(of),
            (OP_TYPE_RAY_QUERY_KHR, _) => Ty::RayQuery,
            (OP_TYPE_ACCELERATION_STRUCTURE_KHR, _) => Ty::Structure,
            (OP_TYPE_IMAGE | OP_TYPE_SAMPLER | OP_TYPE_SAMPLED_IMAGE | OP_TYPE_FUNCTION, _) => Ty::Other,
            (OP_CONSTANT, words) => {
                let value = u64::from(words[0]) | u64::from(words.get(1).copied().unwrap_or(0)) << 32;
                self.constants.insert(inst.id, (inst.ty, Constant::Scalar(value)));
                return Ok(());
            }
            (OP_SPEC_CONSTANT, &[value]) if self.shape(inst.ty)? == (32, 1) => {
                self.specialized.push((inst.id, value));
                return Ok(());
            }
            (OP_CONSTANT_TRUE | OP_CONSTANT_FALSE, _) => {
                let value = u64::from(inst.op == OP_CONSTANT_TRUE);
                self.constants.insert(inst.id, (inst.ty, Constant::Scalar(value)));
                return Ok(());
            }
            (OP_CONSTANT_COMPOSITE, of) => {
                self.constants.insert(inst.id, (inst.ty, Constant::Composite(of.to_vec())));
                return Ok(());
            }
            (OP_CONSTANT_NULL, _) => {
                self.constants.insert(inst.id, (inst.ty, Constant::Null));
                return Ok(());
            }
            (OP_UNDEF, _) => {
                self.constants.insert(inst.id, (inst.ty, Constant::Undefined));
                return Ok(());
            }
            (OP_VARIABLE, &[class, ..]) => return self.global(inst, class),
            (op, _) => return Err(format!("declaration {op}")),
        };
        self.types.insert(inst.id, ty);
        Ok(())
    }

    fn global(&mut self, inst: &Inst, class: u32) -> Result<(), Refused> {
        let value = match class {
            SC_PUSH_CONSTANT => {
                let size = self.size(self.pointee(inst.ty)?)?;
                push(&mut self.head, PUSH_SIZE, &[size]);
                Value::Pointer(Rc::new(Place::Push(Offset { fixed: 0, moving: None })))
            }
            SC_INPUT | SC_OUTPUT | SC_WORKGROUP | SC_TASK_PAYLOAD_WORKGROUP_EXT | SC_PRIVATE => {
                self.variable(inst.id, class, self.pointee(inst.ty)?, None)?;
                Value::None
            }
            _ => return Err(format!("variable of storage class {class}")),
        };
        self.globals.insert(inst.id, value);
        Ok(())
    }

    fn variable(&mut self, id: u32, class: u32, ty: u32, init: Option<u32>) -> Result<(), Refused> {
        let d = self.decorated.get(&id).cloned().unwrap_or_default();
        if let &Ty::Array(of, n) = self.ty(ty)?
            && let Ty::Struct(members) = self.ty(of)?.clone()
        {
            let mut parts = Vec::new();
            for (k, member) in members.into_iter().enumerate() {
                let mut own = self.members.get(&(of, k as u32)).cloned().unwrap_or_default();
                if own.builtin.is_none() {
                    return Err("a block that is no builtin's".into());
                }
                own.flags |= d.flags;
                let part = self.fresh();
                self.declare_variable(part, class, &own, vec![n], member, None)?;
                parts.push(part);
            }
            self.split.insert(id, parts.into());
            return Ok(());
        }
        self.declare_variable(id, class, &d, Vec::new(), ty, init)
    }

    fn declare_variable(
        &mut self,
        id: u32,
        class: u32,
        d: &Decorated,
        mut lens: Vec<u32>,
        ty: u32,
        init: Option<u32>,
    ) -> Result<(), Refused> {
        let mut words = vec![id, class];
        words.extend([d.location.unwrap_or(NONE), d.builtin.unwrap_or(NONE), d.component | d.index << 8, d.flags]);
        let mut of = ty;
        while let Ty::Array(inner, n) | Ty::Matrix(inner, n) = self.ty(of)? {
            lens.push(*n);
            of = *inner;
        }
        let shape = match self.ty(of)? {
            Ty::RayQuery => 0,
            _ => self.typed_shape(of)?,
        };
        words.extend([shape, lens.len() as u32]);
        words.extend(&lens);
        if let Some(init) = init {
            self.constant_words(init, ty, &mut words)?;
        }
        push(&mut self.head, VARIABLE, &words);
        Ok(())
    }

    fn constant_words(&self, id: u32, ty: u32, out: &mut Vec<u32>) -> Result<(), Refused> {
        let (_, constant) = self.constants.get(&id).ok_or("an initializer that is not a constant")?;
        match (self.ty(ty)?, constant) {
            (_, Constant::Undefined) => Err("an undefined initializer".into()),
            (_, Constant::Scalar(value)) => {
                out.push(*value as u32);
                if self.shape(ty)?.0 == 64 {
                    out.push((*value >> 32) as u32);
                }
                Ok(())
            }
            (&(Ty::Array(of, _) | Ty::Vector(of, _)), Constant::Composite(parts)) => {
                parts.iter().try_for_each(|&part| self.constant_words(part, of, out))
            }
            (_, Constant::Null) => {
                out.resize(out.len() + self.size_words(ty)? as usize, 0);
                Ok(())
            }
            _ => Err("a structured initializer".into()),
        }
    }

    fn size_words(&self, ty: u32) -> Result<u32, Refused> {
        Ok(match *self.ty(ty)? {
            Ty::Array(of, n) => n * self.size_words(of)?,
            _ => {
                let (bits, n) = self.shape(ty)?;
                n * if bits == 64 { 2 } else { 1 }
            }
        })
    }

    fn ty(&self, id: u32) -> Result<&Ty, Refused> {
        self.types.get(&id).ok_or_else(|| format!("type %{id}"))
    }

    fn pointee(&self, id: u32) -> Result<u32, Refused> {
        match *self.ty(id)? {
            Ty::Pointer(of) => Ok(of),
            _ => Err(format!("%{id} is no pointer type")),
        }
    }

    fn shape(&self, ty: u32) -> Result<(u32, u32), Refused> {
        Ok(match *self.ty(ty)? {
            Ty::Bool => (1, 1),
            Ty::Int { bits, .. } | Ty::Float(bits) => (bits, 1),
            Ty::Vector(of, n) => (self.shape(of)?.0, n),
            Ty::Structure => (64, 1),
            ref other => return Err(format!("a value of type {other:?}")),
        })
    }

    fn typed_shape(&self, ty: u32) -> Result<u32, Refused> {
        let (bits, n) = self.shape(ty)?;
        let of = match *self.ty(ty)? {
            Ty::Vector(of, _) => of,
            _ => ty,
        };
        let base = match self.ty(of)? {
            Ty::Bool => 3,
            Ty::Float(_) => 2,
            Ty::Int { signed: true, .. } => 1,
            _ => 0,
        };
        Ok(bits | n << 8 | base << 16)
    }

    fn size(&self, ty: u32) -> Result<u32, Refused> {
        Ok(match self.ty(ty)? {
            &Ty::Array(of, n) => n * self.strides.get(&ty).copied().map_or_else(|| self.size(of), Ok)?,
            Ty::Struct(members) => {
                let mut end = 0;
                for (k, &member) in members.iter().enumerate() {
                    let at = self.offsets.get(&(ty, k as u32)).copied().unwrap_or(0);
                    end = end.max(at + self.size(member)?);
                }
                end
            }
            _ => {
                let (bits, n) = self.shape(ty)?;
                bits / 8 * n
            }
        })
    }

    fn scalar(&self, id: u32) -> Option<u64> {
        match self.constants.get(&id) {
            Some((_, Constant::Scalar(value))) => Some(*value),
            Some((_, Constant::Null)) => Some(0),
            _ => None,
        }
    }

    fn word(&self, id: u32) -> Result<u32, Refused> {
        self.scalar(id).map(|v| v as u32).ok_or_else(|| format!("%{id} is not a constant"))
    }

    fn channels(&self, id: u32, out: &mut Vec<u64>) -> bool {
        match self.constants.get(&id) {
            Some((_, Constant::Scalar(value))) => out.push(*value),
            Some((ty, Constant::Null)) => {
                let Ok((_, n)) = self.shape(*ty) else { return false };
                out.resize(out.len() + n as usize, 0);
            }
            Some((_, Constant::Composite(parts))) => return parts.iter().all(|&part| self.channels(part, out)),
            _ => return false,
        }
        true
    }

    fn literal(&mut self, bits: u32, values: &[u64]) -> u32 {
        let key = (bits, values.len() as u32, values.to_vec());
        if let Some(&id) = self.known.get(&key) {
            return id;
        }
        let id = self.fresh();
        let mut words = vec![id, bits | (values.len() as u32) << 8];
        for &value in values {
            words.push(value as u32);
            if bits == 64 {
                words.push((value >> 32) as u32);
            }
        }
        self.emit(CONSTANT, &words);
        self.known.insert(key, id);
        id
    }

    fn undefined(&mut self, bits: u32, n: u32) -> u32 {
        let shape = bits | n << 8;
        if let Some(&id) = self.undefined.get(&shape) {
            return id;
        }
        let id = self.fresh();
        self.emit(UNDEFINED, &[id, shape]);
        self.undefined.insert(shape, id);
        id
    }

    fn constant(&mut self, id: u32) -> Result<Value, Refused> {
        let (ty, constant) = self.constants.get(&id).cloned().ok_or_else(|| format!("%{id} has no value"))?;
        let parts = match (self.ty(ty)?.clone(), &constant) {
            (Ty::Array(of, n) | Ty::Matrix(of, n), Constant::Null | Constant::Undefined) => vec![of; n as usize],
            (Ty::Struct(members), Constant::Null | Constant::Undefined) => members,
            (Ty::Array(..) | Ty::Matrix(..) | Ty::Struct(_), Constant::Composite(parts)) => {
                let parts = parts.clone();
                let values: Result<Vec<Value>, Refused> = parts.into_iter().map(|part| self.constant(part)).collect();
                return Ok(Value::Many(values?.into()));
            }
            _ => {
                let (bits, n) = self.shape(ty)?;
                if matches!(constant, Constant::Undefined) {
                    return Ok(Value::One(self.undefined(bits, n)));
                }
                let mut values = Vec::new();
                if !self.channels(id, &mut values) {
                    return Ok(Value::One(self.undefined(bits, n)));
                }
                return Ok(Value::One(self.literal(bits, &values)));
            }
        };
        let undefined = matches!(constant, Constant::Undefined);
        let values: Result<Vec<Value>, Refused> = parts.into_iter().map(|of| self.blank(of, undefined)).collect();
        Ok(Value::Many(values?.into()))
    }

    fn blank(&mut self, ty: u32, undefined: bool) -> Result<Value, Refused> {
        let parts = match self.ty(ty)?.clone() {
            Ty::Array(of, n) | Ty::Matrix(of, n) => vec![of; n as usize],
            Ty::Struct(members) => members,
            _ => {
                let (bits, n) = self.shape(ty)?;
                return Ok(Value::One(if undefined {
                    self.undefined(bits, n)
                } else {
                    self.literal(bits, &vec![0; n as usize])
                }));
            }
        };
        let values: Result<Vec<Value>, Refused> = parts.into_iter().map(|of| self.blank(of, undefined)).collect();
        Ok(Value::Many(values?.into()))
    }

    fn value(&mut self, id: u32) -> Result<Value, Refused> {
        if self.constants.contains_key(&id) {
            return self.constant(id);
        }
        match self.values.get(id as usize) {
            Some(Value::None) | None => Err(format!("%{id} is read before it is written")),
            Some(value) => Ok(value.clone()),
        }
    }

    fn def(&mut self, id: u32) -> Result<u32, Refused> {
        match self.value(id)? {
            Value::One(def) => Ok(def),
            other => Err(format!("%{id} is {other:?}, not one value")),
        }
    }

    fn place(&mut self, id: u32) -> Result<Rc<Place>, Refused> {
        if self.split.contains_key(&id) {
            return Ok(Rc::new(Place::Block(id, None)));
        }
        match self.globals.get(&id) {
            Some(Value::Pointer(place)) => return Ok(place.clone()),
            Some(_) => {
                let deref = self.fresh();
                self.emit(DEREF_VARIABLE, &[deref, id]);
                return Ok(Rc::new(Place::Deref { deref, channel: None }));
            }
            None => {}
        }
        match self.value(id)? {
            Value::Pointer(place) => Ok(place),
            other => Err(format!("%{id} is {other:?}, not a pointer")),
        }
    }

    fn whole(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            Some(Ty::Struct(_)) => false,
            Some(&(Ty::Array(of, _) | Ty::Matrix(of, _))) => self.whole(of),
            _ => true,
        }
    }

    fn spread(&mut self, ty: u32, class: u32, lens: &[u32]) -> Result<Rc<Place>, Refused> {
        Ok(Rc::new(match self.ty(ty)?.clone() {
            Ty::Struct(members) if lens.is_empty() => {
                let parts: Result<Vec<Rc<Place>>, Refused> = members.into_iter().map(|member| self.spread(member, class, lens)).collect();
                Place::Parts(parts?.into())
            }
            _ if self.whole(ty) => {
                let id = self.fresh();
                self.declare_variable(id, class, &Decorated::default(), lens.to_vec(), ty, None)?;
                Place::Variable(id)
            }
            other => return Err(format!("a variable of {other:?}")),
        }))
    }

    fn reached_place(&mut self, place: &Rc<Place>) -> Rc<Place> {
        let Place::Variable(id) = **place else { return place.clone() };
        let deref = self.fresh();
        self.emit(DEREF_VARIABLE, &[deref, id]);
        Rc::new(Place::Deref { deref, channel: None })
    }

    fn ends_early(&mut self, function: u32, body: &Body) -> Result<Option<Ends>, Refused> {
        if let Some(ends) = self.ends.get(&function) {
            return Ok(ends.clone());
        }
        let returns: Vec<u32> = body
            .blocks
            .iter()
            .filter(|block| matches!(self.code.insts[block.end - 1].op, OP_RETURN | OP_RETURN_VALUE))
            .map(|block| block.label)
            .collect();
        let ends = if returns.len() > 1 || returns.iter().any(|&at| self.within(body, at)) {
            let over = self.fresh();
            push(&mut self.head, VARIABLE, &[over, SC_FUNCTION, NONE, NONE, 0, 0, 1 | 1 << 8 | 3 << 16, 0]);
            let (begin, _) = self.ranges[&function];
            let gives = self.code.insts[begin].ty;
            let value = match self.ty(gives)? {
                Ty::Void => None,
                _ => Some(self.spread(gives, SC_FUNCTION, &[])?),
            };
            Some(Ends { over, value })
        } else {
            None
        };
        self.ends.insert(function, ends.clone());
        Ok(ends)
    }

    /// Whether a loop or a selection holds this block, which no path reaches past its merge.
    fn within(&self, body: &Body, to: u32) -> bool {
        body.blocks.iter().any(|block| {
            let inst = block.end.checked_sub(2).filter(|&k| k > block.start).map(|k| self.code.insts[k]);
            let Some(merge) = inst.filter(|inst| matches!(inst.op, OP_SELECTION_MERGE | OP_LOOP_MERGE)) else { return false };
            let past = body.at[&self.code.args(&merge)[0]];
            let mut seen = vec![false; body.blocks.len()];
            seen[past] = true;
            let mut stack = body.blocks[body.at[&block.label]].succs.to_vec();
            while let Some(at) = stack.pop() {
                if !std::mem::replace(&mut seen[at], true) {
                    if body.blocks[at].label == to {
                        return true;
                    }
                    stack.extend(&body.blocks[at].succs);
                }
            }
            false
        })
    }

    fn tell(&mut self, over: u32, on: bool) {
        let deref = self.fresh();
        self.emit(DEREF_VARIABLE, &[deref, over]);
        let on = self.literal(1, &[u64::from(on)]);
        self.emit(STORE_DEREF, &[deref, on, NONE]);
    }

    fn told(&mut self, over: u32) -> u32 {
        let (deref, id) = (self.fresh(), self.fresh());
        self.emit(DEREF_VARIABLE, &[deref, over]);
        self.emit(LOAD_DEREF, &[id, 1 | 1 << 8, deref]);
        id
    }

    fn leave(&mut self, ends: &Ends, value: Option<u32>) -> Result<(), Refused> {
        if let (Some(place), Some(value)) = (&ends.value, value) {
            let value = self.value(value)?;
            self.put(place, &value, 0, 0)?;
        }
        self.tell(ends.over, true);
        self.left += 1;
        if !self.loops.is_empty() {
            self.emit(BREAK, &[]);
        }
        Ok(())
    }

    fn falls(body: &Body, from: u32, to: u32) -> bool {
        let to = body.at[&to];
        let mut seen = vec![false; body.blocks.len()];
        let mut stack = vec![body.at[&from]];
        while let Some(at) = stack.pop() {
            if at == to {
                return true;
            }
            if !std::mem::replace(&mut seen[at], true) {
                stack.extend(&body.blocks[at].succs);
            }
        }
        false
    }

    /// What comes after a selection or a loop some path may have returned from.
    fn after(&mut self, body: &Body, at: u32, end: Option<u32>, maybe: bool) -> Result<bool, Refused> {
        let Some(ends) = self.ending.clone().filter(|_| maybe) else { return self.walk(body, at, end) };
        let over = self.told(ends.over);
        if !self.loops.is_empty() {
            self.emit(IF, &[over, 0]);
            self.emit(BREAK, &[]);
            self.emit(END_IF, &[]);
            return self.walk(body, at, end);
        }
        self.emit(IF, &[over, 0]);
        self.emit(ELSE, &[]);
        self.walk(body, at, end)?;
        self.emit(END_IF, &[]);
        Ok(true)
    }

    fn function(&mut self, id: u32) -> Result<(), Refused> {
        self.known.clear();
        self.undefined.clear();
        self.parts.clear();
        self.ends.clear();
        for local in std::mem::take(&mut self.locals) {
            self.globals.remove(&local);
        }
        for (constant, value) in self.specialized.clone() {
            let entry = id == self.module.entry;
            if entry {
                self.emit(CONSTANT, &[constant, 32 | 1 << 8, value]);
            }
            self.values[constant as usize] = if entry { Value::One(constant) } else { Value::None };
        }
        let body = self.body(id);
        let entry = body.blocks[0].label;
        self.walk(&body, entry, None)?;
        Ok(())
    }

    fn body(&mut self, id: u32) -> Rc<Body> {
        if let Some(body) = self.bodies.get(&id) {
            return body.clone();
        }
        let (begin, end) = self.ranges[&id];
        let blocks = blocks_of(self.code, begin, end);
        let at = blocks.iter().enumerate().map(|(k, block)| (block.label, k)).collect();
        let body = Rc::new(Body { blocks, at });
        self.bodies.insert(id, body.clone());
        body
    }

    fn enter(&mut self, body: &Body, from: u32, to: u32) -> Result<(), Refused> {
        self.reached.insert(to, true);
        let block = &body.blocks[body.at[&to]];
        for k in block.start + 1..block.end {
            let phi = self.code.insts[k];
            if phi.op != OP_PHI {
                break;
            }
            let args = self.code.args(&phi);
            let source = args.chunks_exact(2).find(|edge| edge[1] == from).ok_or("a phi without this edge")?;
            let value = self.def(source[0])?;
            self.emit(PHI_SOURCE, &[phi.id, value]);
        }
        Ok(())
    }

    fn goto(&mut self, body: &Body, from: u32, to: u32, end: Option<u32>) -> Result<Step, Refused> {
        self.enter(body, from, to)?;
        if end == Some(to) {
            return Ok(Step::Fell);
        }
        if let Some(&Loop { header, merge, next }) = self.loops.last() {
            if to == merge {
                self.emit(BREAK, &[]);
                return Ok(Step::Left);
            }
            if to == header || to == next {
                self.emit(CONTINUE, &[]);
                return Ok(Step::Left);
            }
        }
        if self.open.contains(&to) {
            return Err("a branch out of two selections at once".into());
        }
        Ok(Step::At(to))
    }

    fn arm(&mut self, body: &Body, from: u32, to: u32, end: Option<u32>) -> Result<(), Refused> {
        if let Step::At(next) = self.goto(body, from, to, end)? {
            self.walk(body, next, end)?;
        }
        Ok(())
    }

    fn walk(&mut self, body: &Body, mut at: u32, end: Option<u32>) -> Result<bool, Refused> {
        loop {
            let block = &body.blocks[body.at[&at]];
            let insts = &self.code.insts[block.start + 1..block.end];
            let (last, rest) = insts.split_last().ok_or("an empty block")?;
            let (merge, rest) = match rest.split_last() {
                Some((merge, rest)) if matches!(merge.op, OP_SELECTION_MERGE | OP_LOOP_MERGE) => (Some(*merge), rest),
                _ => (None, rest),
            };
            if let Some(merge) = merge
                && merge.op == OP_LOOP_MERGE
                && self.loops.last().is_none_or(|l| l.header != at)
            {
                let args = self.code.args(&merge);
                let (after, next) = (args[0], args[1]);
                let left = self.left;
                self.reached.insert(after, false);
                self.reached.insert(next, false);
                self.emit(LOOP, &[]);
                self.loops.push(Loop { header: at, merge: after, next });
                let open = std::mem::take(&mut self.open);
                self.walk(body, at, None)?;
                if next != at && self.reached[&next] {
                    self.emit(CONTINUING, &[]);
                    self.walk(body, next, Some(at))?;
                }
                self.open = open;
                self.loops.pop();
                self.emit(END_LOOP, &[]);
                if !self.reached[&after] {
                    return Ok(false);
                }
                if self.left != left {
                    return self.after(body, after, end, true);
                }
                at = after;
                continue;
            }
            for inst in rest {
                self.inst(inst).map_err(|why| format!("{why}, by operation {}", inst.op))?;
            }
            let args = self.code.args(last);
            let after = merge.filter(|m| m.op == OP_SELECTION_MERGE).map(|m| {
                let args = self.code.args(&m);
                (args[0], args[1])
            });
            match (last.op, args) {
                (OP_BRANCH, &[to]) => match self.goto(body, at, to, end)? {
                    Step::Fell => return Ok(true),
                    Step::Left => return Ok(false),
                    Step::At(next) => at = next,
                },
                (OP_BRANCH_CONDITIONAL, &[condition, yes, no, ..]) => {
                    let condition = self.def(condition)?;
                    if let Some((after, control)) = after {
                        self.reached.insert(after, false);
                        let left = self.left;
                        let falls = [yes, no].map(|arm| Self::falls(body, arm, after));
                        let nested = self.ending.is_some() && self.loops.is_empty() && falls[0] != falls[1];
                        for (k, arm) in [yes, no].into_iter().enumerate() {
                            if k == 0 { self.emit(IF, &[condition, control]) } else { self.emit(ELSE, &[]) }
                            let before = self.left;
                            self.open.extend(end);
                            self.arm(body, at, arm, Some(after))?;
                            if end.is_some() {
                                self.open.pop();
                            }
                            if nested && falls[k] && self.reached[&after] {
                                self.after(body, after, end, self.left != before)?;
                            }
                        }
                        self.emit(END_IF, &[]);
                        if !self.reached[&after] {
                            return Ok(false);
                        }
                        if nested {
                            return Ok(true);
                        }
                        if self.left != left && self.loops.is_empty() {
                            return self.after(body, after, end, true);
                        }
                        at = after;
                        continue;
                    }
                    if end == Some(yes) || end == Some(no) {
                        self.emit(IF, &[condition, 0]);
                        self.arm(body, at, yes, end)?;
                        self.emit(ELSE, &[]);
                        self.arm(body, at, no, end)?;
                        self.emit(END_IF, &[]);
                        return Ok(true);
                    }
                    self.emit(IF, &[condition, 0]);
                    let leaves = self.leaves(yes);
                    if leaves {
                        self.arm(body, at, yes, end)?;
                    }
                    self.emit(ELSE, &[]);
                    if !leaves {
                        if !self.leaves(no) {
                            return Err("a branch without a merge".into());
                        }
                        self.arm(body, at, no, end)?;
                    }
                    self.emit(END_IF, &[]);
                    let next = if leaves { no } else { yes };
                    match self.goto(body, at, next, end)? {
                        Step::Fell => return Ok(true),
                        Step::Left => return Ok(false),
                        Step::At(next) => at = next,
                    }
                }
                (OP_SWITCH, &[selector, default, ref cases @ ..]) => {
                    let (after, _) = after.ok_or("a switch without a merge")?;
                    let left = self.left;
                    self.reached.insert(after, false);
                    self.open.extend(end);
                    self.switch(body, at, selector, default, cases, after)?;
                    if end.is_some() {
                        self.open.pop();
                    }
                    if !self.reached[&after] {
                        return Ok(false);
                    }
                    if self.left != left && self.loops.is_empty() {
                        return self.after(body, after, end, true);
                    }
                    at = after;
                }
                (OP_EMIT_MESH_TASKS_EXT, &[x, y, z, payload]) => {
                    let mut words = Vec::new();
                    for size in [x, y, z] {
                        words.push(self.def(size)?);
                    }
                    let Place::Deref { deref, channel: None } = *self.place(payload)? else {
                        return Err("a payload that is no variable".into());
                    };
                    words.push(deref);
                    self.emit(OP_EMIT_MESH_TASKS_EXT, &words);
                    return Ok(false);
                }
                (OP_RETURN, _) => {
                    if let Some(ends) = self.ending.clone() {
                        self.leave(&ends, None)?;
                    } else if self.inlined == 0 {
                        self.emit(RETURN, &[]);
                    } else if end.is_some() || !self.loops.is_empty() {
                        return Err("a return inside an inlined function's flow".into());
                    }
                    return Ok(false);
                }
                (OP_RETURN_VALUE, &[value]) => {
                    if let Some(ends) = self.ending.clone() {
                        self.leave(&ends, Some(value))?;
                        return Ok(false);
                    }
                    if end.is_some() || !self.loops.is_empty() {
                        return Err("a return inside an inlined function's flow".into());
                    }
                    self.returned = Some(self.value(value)?);
                    return Ok(false);
                }
                (OP_UNREACHABLE, _) => {
                    if self.inlined == 0 {
                        self.emit(RETURN, &[]);
                    }
                    return Ok(false);
                }
                (op, _) => return Err(format!("a block that ends in {op}")),
            }
        }
    }

    fn leaves(&self, to: u32) -> bool {
        self.loops.last().is_some_and(|l| [l.header, l.merge, l.next].contains(&to))
    }

    fn switch(&mut self, body: &Body, from: u32, selector: u32, default: u32, cases: &[u32], after: u32) -> Result<(), Refused> {
        let mut arms: Vec<(Vec<u32>, u32)> = Vec::new();
        for case in cases.chunks_exact(2) {
            match arms.iter_mut().find(|(_, to)| *to == case[1]) {
                Some((values, _)) => values.push(case[0]),
                None => arms.push((vec![case[0]], case[1])),
            }
        }
        let selector = self.def(selector)?;
        if arms.iter().all(|(values, _)| values.len() == 1) {
            arms.sort_by_key(|(values, _)| values[0]);
        }
        self.cases(body, from, selector, default, &arms, after)
    }

    fn compared(&mut self, op: u32, a: u32, value: u32) -> u32 {
        let value = self.literal(32, &[u64::from(value)]);
        let id = self.fresh();
        self.emit(op, &[id, 1 | 1 << 8, a, value]);
        id
    }

    fn cases(
        &mut self,
        body: &Body,
        from: u32,
        selector: u32,
        default: u32,
        arms: &[(Vec<u32>, u32)],
        after: u32,
    ) -> Result<(), Refused> {
        let ordered = arms.iter().all(|(values, _)| values.len() == 1);
        let repeats = default == after || body.blocks[body.at[&default]].end - body.blocks[body.at[&default]].start == 2;
        match arms {
            [] => self.arm(body, from, default, Some(after)),
            [(values, to)] if self.unreachable(body, default) && !values.is_empty() => self.arm(body, from, *to, Some(after)),
            _ if ordered && repeats && arms.len() > 3 => {
                let (low, high) = arms.split_at(arms.len() / 2);
                let below = self.compared(OP_U_LESS_THAN, selector, high[0].0[0]);
                self.emit(IF, &[below, 0]);
                self.cases(body, from, selector, default, low, after)?;
                self.emit(ELSE, &[]);
                self.cases(body, from, selector, default, high, after)?;
                self.emit(END_IF, &[]);
                Ok(())
            }
            [(values, to), rest @ ..] => {
                let mut hit = self.compared(OP_I_EQUAL, selector, values[0]);
                for &value in &values[1..] {
                    let other = self.compared(OP_I_EQUAL, selector, value);
                    let id = self.fresh();
                    self.emit(OP_LOGICAL_OR, &[id, 1 | 1 << 8, hit, other]);
                    hit = id;
                }
                self.emit(IF, &[hit, 0]);
                self.arm(body, from, *to, Some(after))?;
                self.emit(ELSE, &[]);
                self.cases(body, from, selector, default, rest, after)?;
                self.emit(END_IF, &[]);
                Ok(())
            }
        }
    }

    fn unreachable(&self, body: &Body, label: u32) -> bool {
        let block = &body.blocks[body.at[&label]];
        self.code.insts[block.start + 1].op == OP_UNREACHABLE
    }

    fn set(&mut self, inst: &Inst, value: Value) {
        self.values[inst.id as usize] = value;
    }

    fn float(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            Some(Ty::Float(_)) => true,
            Some(Ty::Vector(of, _)) => self.float(*of),
            _ => false,
        }
    }

    fn flags(&self, inst: &Inst, args: &[u32]) -> u32 {
        let exact = self.decorated.get(&inst.id).is_some_and(|d| d.exact);
        let float = self.float(inst.ty) || args.first().is_some_and(|&a| self.type_of(a).is_ok_and(|ty| self.float(ty)));
        if float { KEEPS_SPECIALS | if exact { EXACT } else { 0 } } else { 0 }
    }

    fn plain(&mut self, inst: &Inst, args: &[u32]) -> Result<(), Refused> {
        self.renamed(inst, inst.op, args)
    }

    fn renamed(&mut self, inst: &Inst, op: u32, args: &[u32]) -> Result<(), Refused> {
        let (bits, n) = self.shape(inst.ty)?;
        let mut words = Vec::with_capacity(2 + args.len());
        let id = self.fresh();
        words.extend([id, bits | n << 8 | self.flags(inst, args)]);
        for &arg in args {
            words.push(self.def(arg)?);
        }
        self.emit(op, &words);
        self.set(inst, Value::One(id));
        Ok(())
    }

    fn pair(&mut self, inst: &Inst, first: u32, second: u32, args: &[u32]) -> Result<(), Refused> {
        let Ty::Struct(members) = self.ty(inst.ty)?.clone() else { return Err("a pair that is no structure".into()) };
        let mut values = Vec::new();
        for (op, ty) in [first, second].into_iter().zip(members) {
            let (bits, n) = self.shape(ty)?;
            let id = self.fresh();
            let mut words = vec![id, bits | n << 8 | self.flags(inst, args)];
            for &arg in args {
                words.push(self.def(arg)?);
            }
            self.emit(op, &words);
            values.push(Value::One(id));
        }
        self.set(inst, Value::Many(values.into()));
        Ok(())
    }

    fn channel(&mut self, def: u32, bits: u32, k: u32) -> u32 {
        if let Some(parts) = self.parts.get(&def) {
            return parts[k as usize];
        }
        let id = self.fresh();
        self.emit(CHANNEL, &[id, bits | 1 << 8, def, k]);
        id
    }

    fn vector(&mut self, bits: u32, parts: Vec<u32>) -> u32 {
        let id = self.fresh();
        let mut words = vec![id, bits | (parts.len() as u32) << 8];
        words.extend(&parts);
        self.emit(VECTOR, &words);
        self.parts.insert(id, parts.into());
        id
    }

    fn scalars(&mut self, id: u32, ty: u32, out: &mut Vec<u32>) -> Result<(), Refused> {
        let (bits, n) = self.shape(ty)?;
        let def = self.def(id)?;
        if n == 1 {
            out.push(def);
        } else {
            for k in 0..n {
                let part = self.channel(def, bits, k);
                out.push(part);
            }
        }
        Ok(())
    }

    fn type_of(&self, id: u32) -> Result<u32, Refused> {
        if let Some((ty, _)) = self.constants.get(&id) {
            return Ok(*ty);
        }
        self.typed.get(id as usize).copied().filter(|&ty| ty != 0).ok_or_else(|| format!("%{id} has no type"))
    }

    fn inst(&mut self, inst: &Inst) -> Result<(), Refused> {
        let code = self.code;
        let args = code.args(inst);
        match (inst.op, args) {
            (OP_PHI, _) => {
                let (bits, n) = self.shape(inst.ty)?;
                let id = self.fresh();
                self.emit(PHI, &[id, bits | n << 8, inst.id]);
                self.set(inst, Value::One(id));
            }
            (OP_COPY_OBJECT, &[from]) => {
                let value = self.value(from)?;
                self.set(inst, value);
            }
            (OP_VARIABLE, &[_, ref init @ ..]) => self.local(inst, init.first().copied())?,
            (OP_LOAD, &[from, ref how @ ..]) => {
                let value = self.load(inst.ty, from, how)?;
                self.set(inst, value);
            }
            (OP_STORE, &[to, value, ref how @ ..]) => self.store(to, value, how)?,
            (OP_CONVERT_U_TO_PTR, &[address]) => {
                let address = self.def(address)?;
                let block = self.pointee(inst.ty)?;
                let access = if self.read_only.contains_key(&block) { READ_ONLY } else { 0 };
                self.set(inst, Value::Pointer(Rc::new(Place::Global { address, access })));
            }
            (OP_ACCESS_CHAIN, &[base, ref path @ ..]) => {
                let place = self.chain(base, path)?;
                self.set(inst, Value::Pointer(Rc::new(place)));
            }
            (OP_FUNCTION_CALL, &[function, ref params @ ..]) => self.call(inst, function, params)?,
            (OP_BITCAST, &[from]) => {
                let (to, was) = (self.shape(inst.ty)?, self.shape(self.type_of(from)?)?);
                if to == was {
                    let value = self.value(from)?;
                    self.set(inst, value);
                } else {
                    self.plain(inst, args)?;
                }
            }
            (OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR, &[from]) => {
                let value = self.value(from)?;
                self.set(inst, value);
            }
            (OP_COMPOSITE_CONSTRUCT, parts) => {
                let value = if let &Ty::Vector(of, _) = self.ty(inst.ty)? {
                    let (bits, _) = self.shape(of)?;
                    let mut scalars = Vec::new();
                    for &part in parts {
                        self.scalars(part, self.type_of(part)?, &mut scalars)?;
                    }
                    Value::One(self.vector(bits, scalars))
                } else {
                    let values: Result<Vec<Value>, Refused> = parts.iter().map(|&part| self.value(part)).collect();
                    Value::Many(values?.into())
                };
                self.set(inst, value);
            }
            (OP_COMPOSITE_EXTRACT, &[from, ref path @ ..]) => {
                let mut value = self.value(from)?;
                for &k in path {
                    value = match value {
                        Value::Many(parts) => parts.get(k as usize).cloned().ok_or("an extract out of range")?,
                        Value::One(def) => Value::One(self.channel(def, self.shape(inst.ty)?.0, k)),
                        other => return Err(format!("an extract from {other:?}")),
                    };
                }
                self.set(inst, value);
            }
            (OP_COMPOSITE_INSERT, &[part, into, k]) => {
                let value = match self.value(into)? {
                    Value::Many(parts) => {
                        let mut parts = parts.to_vec();
                        parts[k as usize] = self.value(part)?;
                        Value::Many(parts.into())
                    }
                    _ => {
                        let mut parts = Vec::new();
                        self.scalars(into, inst.ty, &mut parts)?;
                        parts[k as usize] = self.def(part)?;
                        Value::One(self.vector(self.shape(inst.ty)?.0, parts))
                    }
                };
                self.set(inst, value);
            }
            (OP_VECTOR_SHUFFLE, &[a, b, ref order @ ..]) => {
                let mut parts = Vec::new();
                self.scalars(a, self.type_of(a)?, &mut parts)?;
                self.scalars(b, self.type_of(b)?, &mut parts)?;
                let bits = self.shape(inst.ty)?.0;
                let undefined = self.undefined(bits, 1);
                let picked = order.iter().map(|&k| parts.get(k as usize).copied().unwrap_or(undefined)).collect();
                let value = Value::One(self.vector(bits, picked));
                self.set(inst, value);
            }
            (OP_I_ADD_CARRY, _) => self.pair(inst, OP_I_ADD, ADD_CARRY, args)?,
            (OP_I_SUB_BORROW, _) => self.pair(inst, OP_I_SUB, SUB_BORROW, args)?,
            (OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED, &[a, b]) => {
                if self.shape(self.type_of(a)?)? != (32, 1) {
                    return Err("a wide product of no single word".into());
                }
                let (a, b) = (self.def(a)?, self.def(b)?);
                let id = self.fresh();
                self.emit(WIDE_MUL, &[id, 32 | 2 << 8, u32::from(inst.op == OP_S_MUL_EXTENDED), a, b]);
                let halves = [0, 1].map(|k| Value::One(self.channel(id, 32, k)));
                self.set(inst, Value::Many(halves.to_vec().into()));
            }
            (OP_CONTROL_BARRIER | OP_MEMORY_BARRIER, _) => {
                let words: Result<Vec<u32>, Refused> = args.iter().map(|&a| self.word(a)).collect();
                self.emit(inst.op, &words?);
            }
            (OP_DEMOTE_TO_HELPER_INVOCATION | OP_EMIT_VERTEX | OP_END_PRIMITIVE, _) => self.emit(inst.op, &[]),
            (OP_SET_MESH_OUTPUTS_EXT, &[vertices, primitives]) => {
                let uniform = [vertices, primitives].iter().all(|id| self.decorated.get(id).is_some_and(|d| d.uniform));
                let (vertices, primitives) = (self.def(vertices)?, self.def(primitives)?);
                self.emit(inst.op, &[u32::from(uniform), vertices, primitives]);
            }
            (OP_IS_HELPER_INVOCATION_EXT | OP_GROUP_NON_UNIFORM_ELECT, _) => self.plain(inst, &[])?,
            (OP_READ_CLOCK_KHR, &[scope]) => {
                let scope = self.word(scope)?;
                self.with_words(inst, &[scope], &[])?;
            }
            (
                OP_GROUP_NON_UNIFORM_ANY
                | OP_GROUP_NON_UNIFORM_ALL
                | OP_GROUP_NON_UNIFORM_ALL_EQUAL
                | OP_GROUP_NON_UNIFORM_BALLOT
                | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
                | OP_GROUP_NON_UNIFORM_BROADCAST
                | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
                | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
                | OP_GROUP_NON_UNIFORM_SHUFFLE
                | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                &[_, ref of @ ..],
            ) => self.plain(inst, of)?,
            (
                OP_GROUP_NON_UNIFORM_QUAD_ANY
                | OP_GROUP_NON_UNIFORM_QUAD_ALL
                | OP_DPDX_FINE
                | OP_DPDY_FINE
                | OP_DPDX_COARSE
                | OP_DPDY_COARSE,
                _,
            ) => self.plain(inst, args)?,
            (numbered::FIRST..=numbered::LAST, _) => self.numbered(inst, args)?,
            (OP_GROUP_NON_UNIFORM_QUAD_SWAP, &[_, value, direction]) => {
                let direction = self.word(direction)?;
                self.with_words(inst, &[direction], &[value])?;
            }
            (OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT | OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_BITWISE_XOR, args) => {
                let &[_, how, value] = args else { return Err("a clustered reduction".into()) };
                self.with_words(inst, &[how], &[value])?;
            }
            (OP_ATOMIC_EXCHANGE..=OP_ATOMIC_XOR, &[at, scope, order, ref rest @ ..]) => self.atomic(inst, at, scope, order, rest)?,
            (OP_RAY_QUERY_INITIALIZE_KHR, &[query, ref rest @ ..]) => {
                let mut words = vec![self.deref(query)?];
                for &value in rest {
                    words.push(self.def(value)?);
                }
                self.emit(inst.op, &words);
            }
            (OP_RAY_QUERY_TERMINATE_KHR | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[query]) => {
                let query = self.deref(query)?;
                self.emit(inst.op, &[query]);
            }
            (OP_RAY_QUERY_PROCEED_KHR, &[query]) => {
                let query = self.deref(query)?;
                let id = self.fresh();
                self.emit(inst.op, &[id, 1 | 1 << 8, query]);
                self.set(inst, Value::One(id));
            }
            (OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR | 5340 | 6016..=6032, &[query, committed]) => {
                let query = self.deref(query)?;
                let committed = self.word(committed)?;
                let value = self.ray(inst.op, inst.ty, query, committed)?;
                self.set(inst, value);
            }
            (OP_GLSL..=OP_GLSL_LAST, _) => match (inst.op - OP_GLSL, args) {
                (GLSL_FREXP_STRUCT, _) => self.pair(inst, FREXP_SIG, FREXP_EXP, args)?,
                (GLSL_INTERPOLATE_AT_CENTROID, &[at]) => self.interpolate(inst, at, None)?,
                (GLSL_INTERPOLATE_AT_SAMPLE, &[at, sample]) => self.interpolate(inst, at, Some(sample))?,
                (GLSL_MODF | GLSL_FREXP, _) => return Err("a result written through a pointer".into()),
                _ => self.plain(inst, args)?,
            },
            (OP_MIX_F16, &[how, ref of @ ..]) => self.with_words(inst, &[how], of)?,
            (OP_TEX_SAMPLE..=OP_UAV_ATOMIC, &[flags, ref of @ ..]) => self.described(inst, &[flags], of)?,
            (OP_BUFFER_LOAD..=OP_BUFFER_ATOMIC, &[flags, base, ref of @ ..]) => self.described(inst, &[flags, base], of)?,
            (
                OP_VECTOR_EXTRACT_DYNAMIC
                | OP_CONVERT_F_TO_U..=OP_F_CONVERT
                | OP_S_NEGATE..=OP_F_MUL
                | OP_U_DIV
                | OP_F_DIV
                | OP_U_MOD
                | OP_IS_NAN
                | OP_IS_INF
                | OP_LOGICAL_EQUAL..=OP_F_UNORD_GREATER_THAN_EQUAL
                | OP_SHIFT_RIGHT_LOGICAL..=OP_BIT_COUNT
                | OP_SIN_TURNS..=OP_F_MUL_RTZ
                | OP_BVH64_INTERSECT_RAY,
                _,
            ) => self.plain(inst, args)?,
            (op, _) => return Err(format!("instruction {op}")),
        }
        Ok(())
    }

    fn with_words(&mut self, inst: &Inst, literals: &[u32], args: &[u32]) -> Result<(), Refused> {
        let (bits, n) = self.shape(inst.ty)?;
        let id = self.fresh();
        let mut words = vec![id, bits | n << 8 | self.flags(inst, args)];
        words.extend_from_slice(literals);
        for &arg in args {
            words.push(self.def(arg)?);
        }
        self.emit(inst.op, &words);
        self.set(inst, Value::One(id));
        Ok(())
    }

    fn described(&mut self, inst: &Inst, literals: &[u32], args: &[u32]) -> Result<(), Refused> {
        if !matches!(self.ty(inst.ty)?, Ty::Void) {
            return self.with_words(inst, literals, args);
        }
        let mut words = vec![0, 0];
        words.extend_from_slice(literals);
        for &arg in args {
            words.push(self.def(arg)?);
        }
        self.emit(inst.op, &words);
        Ok(())
    }

    fn numbered(&mut self, inst: &Inst, args: &[u32]) -> Result<(), Refused> {
        let name = numbered::name(inst.op).ok_or_else(|| format!("instruction {:#x}", inst.op))?;
        let form = numbered::form(inst.op, args).map_err(|why| format!("{name}: {why}"))?;
        if args.len() != form.takes.len() {
            return Err(format!("{name} with {} arguments, not {}", args.len(), form.takes.len()));
        }
        let shape = match form.gives {
            Gives::Nothing => None,
            _ => Some(self.shape(inst.ty).map_err(|why| format!("{name} gives {why}"))?),
        };
        if let Some((bits, n)) = shape {
            let right = match form.gives {
                Gives::Words(count) => (bits, n) == (32, count),
                Gives::Memory => matches!((bits, n), (8 | 16 | 32, 1..=4) | (64, 1..=2)),
                Gives::Atomic => matches!((bits, n), (32 | 64, 1)),
                _ => n == 1 && bits >= 16,
            };
            if !right {
                return Err(format!("{name} gives {n} of {bits} bits"));
            }
        }
        let id = shape.map(|_| self.fresh());
        let mut words = Vec::with_capacity(2 + args.len());
        if let (Some(id), Some((bits, n))) = (id, shape) {
            let flags = if inst.op >= numbered::FMULZ { self.flags(inst, args) } else { 0 };
            words.extend([id, bits | n << 8 | flags]);
        }
        for (k, (&arg, takes)) in args.iter().zip(form.takes).enumerate() {
            let optional = matches!(takes, Takes::WordOrNone | Takes::FlagOrNone);
            if takes == Takes::Number || optional && arg == numbered::NONE {
                words.push(if optional { u32::MAX } else { arg });
                continue;
            }
            let given = self.type_of(arg).and_then(|ty| self.shape(ty)).map_err(|why| format!("{name}, argument {k}: {why}"))?;
            let right = match takes {
                Takes::Long => given == (64, 1),
                Takes::Flag | Takes::FlagOrNone => given == (1, 1),
                Takes::Data => matches!(given, (8 | 16, 1) | (32, 1..=4)),
                Takes::Result => Some(given) == shape,
                _ => given == (32, 1),
            };
            if !right {
                return Err(format!("{name}, argument {k}: {} of {} bits", given.1, given.0));
            }
            words.push(self.def(arg)?);
        }
        self.emit(inst.op, &words);
        if let Some(id) = id {
            self.set(inst, Value::One(id));
        }
        Ok(())
    }

    fn local(&mut self, inst: &Inst, init: Option<u32>) -> Result<(), Refused> {
        let ty = self.pointee(inst.ty)?;
        if !self.whole(ty) {
            let place = match self.globals.get(&inst.id) {
                Some(Value::Pointer(place)) => place.clone(),
                _ => {
                    let place = self.spread(ty, SC_FUNCTION, &[])?;
                    self.globals.insert(inst.id, Value::Pointer(place.clone()));
                    self.locals.push(inst.id);
                    place
                }
            };
            if let Some(init) = init {
                let value = self.value(init)?;
                self.put(&place, &value, 0, 0)?;
            }
            return Ok(());
        }
        let init = init.filter(|init| !matches!(self.constants.get(init), Some((_, Constant::Undefined))));
        if self.globals.insert(inst.id, Value::None).is_none() {
            self.locals.push(inst.id);
            self.variable(inst.id, SC_FUNCTION, ty, init.filter(|_| self.inlined == 0))?;
        }
        if self.inlined > 0
            && let Some(init) = init
        {
            self.store(inst.id, init, &[])?;
        }
        Ok(())
    }

    fn call(&mut self, inst: &Inst, function: u32, params: &[u32]) -> Result<(), Refused> {
        if self.separate(function) {
            self.emit(CALL, &[function]);
            return Ok(());
        }
        let code = self.code;
        let (begin, _) = self.ranges[&function];
        for (param, &given) in code.insts[begin + 1..].iter().take_while(|i| i.op == OP_FUNCTION_PARAMETER).zip(params) {
            let value = match self.ty(param.ty)? {
                Ty::Pointer(..) => Value::Pointer(self.place(given)?),
                _ => self.value(given)?,
            };
            self.set(param, value);
        }
        let body = self.body(function);
        let ends = self.ends_early(function, &body)?;
        if let Some(ends) = &ends {
            self.tell(ends.over, false);
        }
        let loops = std::mem::take(&mut self.loops);
        let open = std::mem::take(&mut self.open);
        let ending = std::mem::replace(&mut self.ending, ends.clone());
        let left = self.left;
        self.inlined += 1;
        self.walk(&body, body.blocks[0].label, None)?;
        self.inlined -= 1;
        self.left = left;
        self.ending = ending;
        self.loops = loops;
        self.open = open;
        if let Some(place) = ends.and_then(|ends| ends.value) {
            let value = self.take(inst.ty, &place, &[])?;
            self.set(inst, value);
        } else if let Some(value) = self.returned.take() {
            self.set(inst, value);
        }
        Ok(())
    }

    fn deref(&mut self, id: u32) -> Result<u32, Refused> {
        match *self.place(id)? {
            Place::Deref { deref, channel: None } => Ok(deref),
            ref other => Err(format!("%{id} is {other:?}, not a variable")),
        }
    }

    fn moved(&mut self, at: Offset, index: u32, stride: u32) -> Result<Offset, Refused> {
        if let Some(k) = self.scalar(index) {
            return Ok(Offset { fixed: at.fixed + k as u32 * stride, moving: at.moving });
        }
        let index = self.def(index)?;
        let stride = self.literal(32, &[u64::from(stride)]);
        let mut by = self.fresh();
        self.emit(OP_I_MUL, &[by, 32 | 1 << 8, index, stride]);
        if let Some(base) = at.moving {
            let sum = self.fresh();
            self.emit(OP_I_ADD, &[sum, 32 | 1 << 8, base, by]);
            by = sum;
        }
        Ok(Offset { fixed: at.fixed, moving: Some(by) })
    }

    fn chain(&mut self, base: u32, path: &[u32]) -> Result<Place, Refused> {
        let mut place = (*self.place(base)?).clone();
        if let Place::Variable(_) = place {
            place = (*self.reached_place(&Rc::new(place))).clone();
        }
        let mut ty = self.pointee(self.type_of(base)?)?;
        for &index in path {
            let (next, of) = match (place, self.ty(ty)?.clone()) {
                (Place::Global { address, access }, Ty::Struct(members)) => {
                    let k = self.word(index)?;
                    if self.offsets.get(&(ty, k)) != Some(&0) {
                        return Err("a block of more than one member".into());
                    }
                    (Place::Global { address, access }, members[k as usize])
                }
                (Place::Global { address, access }, Ty::Vector(of, _)) if self.scalar(index).is_some() => {
                    let by = u64::from(self.word(index)? * (self.shape(of)?.0 / 8));
                    let address = if by == 0 {
                        address
                    } else {
                        let by = self.literal(64, &[by]);
                        let to = self.fresh();
                        self.emit(OP_I_ADD, &[to, 64 | 1 << 8, address, by]);
                        to
                    };
                    (Place::Global { address, access }, of)
                }
                (Place::Global { address, access }, Ty::Array(of, _)) => {
                    let stride = self.strides.get(&ty).copied().ok_or("an array without a stride")?;
                    let by = match self.scalar(index) {
                        Some(_) => u64::from(self.word(index)?) * u64::from(stride),
                        None => u64::MAX,
                    };
                    let by = match by {
                        0 => None,
                        u64::MAX => {
                            let index = self.def(index)?;
                            let (wide, stride) = (self.fresh(), self.literal(64, &[u64::from(stride)]));
                            self.emit(OP_U_CONVERT, &[wide, 64 | 1 << 8, index]);
                            let by = self.fresh();
                            self.emit(OP_I_MUL, &[by, 64 | 1 << 8, wide, stride]);
                            Some(by)
                        }
                        by => Some(self.literal(64, &[by])),
                    };
                    let address = match by {
                        None => address,
                        Some(by) => {
                            let to = self.fresh();
                            self.emit(OP_I_ADD, &[to, 64 | 1 << 8, address, by]);
                            to
                        }
                    };
                    (Place::Global { address, access }, of)
                }
                (Place::Push(at), Ty::Struct(members)) => {
                    let k = self.word(index)?;
                    let by = self.offsets.get(&(ty, k)).copied().unwrap_or(0);
                    (Place::Push(Offset { fixed: at.fixed + by, ..at }), members[k as usize])
                }
                (Place::Push(at), Ty::Array(of, _)) => {
                    let stride = self.strides.get(&ty).copied().ok_or("an array without a stride")?;
                    (Place::Push(self.moved(at, index, stride)?), of)
                }
                (Place::Push(at), Ty::Vector(of, _)) => {
                    let stride = self.shape(of)?.0 / 8;
                    (Place::Push(self.moved(at, index, stride)?), of)
                }
                (Place::Block(var, None), Ty::Array(of, _)) => (Place::Block(var, Some(self.def(index)?)), of),
                (Place::Block(var, Some(at)), Ty::Struct(members)) => {
                    let k = self.word(index)? as usize;
                    let part = self.split[&var][k];
                    let (whole, one) = (self.fresh(), self.fresh());
                    self.emit(DEREF_VARIABLE, &[whole, part]);
                    self.emit(DEREF_ARRAY, &[one, whole, at]);
                    (Place::Deref { deref: one, channel: None }, members[k])
                }
                (Place::Deref { deref, channel: None }, Ty::Vector(of, n)) if self.scalar(index).is_some() => {
                    (Place::Deref { deref, channel: Some((self.word(index)?, n)) }, of)
                }
                (Place::Parts(parts), Ty::Struct(members)) => {
                    let k = self.word(index)? as usize;
                    let part = self.reached_place(&parts[k]);
                    ((*part).clone(), members[k])
                }
                (Place::Deref { deref, channel: None }, Ty::Array(of, _) | Ty::Matrix(of, _) | Ty::Vector(of, _)) => {
                    let index = self.def(index)?;
                    let id = self.fresh();
                    self.emit(DEREF_ARRAY, &[id, deref, index]);
                    (Place::Deref { deref: id, channel: None }, of)
                }
                (place, ty) => return Err(format!("a step into {ty:?} at {place:?}")),
            };
            place = next;
            ty = of;
        }
        Ok(place)
    }

    fn how(words: &[u32]) -> Result<(u32, u32), Refused> {
        let Some((&mask, rest)) = words.split_first() else { return Ok((0, 0)) };
        if mask & !(MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED) != 0 {
            return Err(format!("memory access {mask:#x}"));
        }
        let access = if mask & MEM_ACCESS_VOLATILE != 0 { COHERENT } else { 0 };
        Ok((access, if mask & MEM_ACCESS_ALIGNED != 0 { rest[0] } else { 0 }))
    }

    fn load(&mut self, ty: u32, from: u32, how: &[u32]) -> Result<Value, Refused> {
        let place = self.place(from)?;
        self.take(ty, &place, how)
    }

    fn take(&mut self, ty: u32, place: &Rc<Place>, how: &[u32]) -> Result<Value, Refused> {
        let (extra, align) = Self::how(how)?;
        let place = self.reached_place(place);
        if let (Place::Parts(parts), Ty::Struct(members)) = (&*place, self.ty(ty)?.clone()) {
            let values: Result<Vec<Value>, Refused> = parts.iter().zip(members).map(|(part, of)| self.take(of, part, how)).collect();
            return Ok(Value::Many(values?.into()));
        }
        if let (&Place::Deref { deref, channel: None }, &(Ty::Array(of, n) | Ty::Matrix(of, n))) = (&*place, self.ty(ty)?) {
            let mut parts = Vec::new();
            for k in 0..n {
                let index = self.literal(32, &[u64::from(k)]);
                let at = self.fresh();
                self.emit(DEREF_ARRAY, &[at, deref, index]);
                parts.push(self.take(of, &Rc::new(Place::Deref { deref: at, channel: None }), how)?);
            }
            return Ok(Value::Many(parts.into()));
        }
        let (bits, n) = self.shape(ty)?;
        let id = self.fresh();
        let shape = bits | n << 8;
        match *place {
            Place::Global { address, access } => {
                let align = if align == 0 { bits / 8 } else { align };
                self.emit(LOAD_GLOBAL, &[id, shape, address, access | extra, align]);
            }
            Place::Push(Offset { fixed, moving }) => {
                self.emit(LOAD_PUSH, &[id, shape, fixed, moving.unwrap_or(NONE)]);
            }
            Place::Deref { deref, channel: None } => self.emit(LOAD_DEREF, &[id, shape, deref]),
            Place::Deref { deref, channel: Some((k, n)) } => {
                self.emit(LOAD_DEREF, &[id, bits | n << 8, deref]);
                return Ok(Value::One(self.channel(id, bits, k)));
            }
            Place::Block(..) | Place::Variable(_) | Place::Parts(_) => return Err("a load of a whole block".into()),
        }
        Ok(Value::One(id))
    }

    fn store(&mut self, to: u32, value: u32, how: &[u32]) -> Result<(), Refused> {
        let (extra, align) = Self::how(how)?;
        let place = self.place(to)?;
        let value = self.value(value)?;
        self.put(&place, &value, extra, align)
    }

    fn put(&mut self, place: &Place, value: &Value, extra: u32, align: u32) -> Result<(), Refused> {
        match (place, value) {
            (Place::Variable(_), _) => {
                let place = self.reached_place(&Rc::new(place.clone()));
                self.put(&place, value, extra, align)?;
            }
            (Place::Parts(places), Value::Many(parts)) => {
                for (place, part) in places.iter().zip(parts.iter()) {
                    self.put(place, part, extra, align)?;
                }
            }
            (&Place::Global { address, access }, &Value::One(value)) => {
                self.emit(STORE_GLOBAL, &[value, address, access | extra, align]);
            }
            (&Place::Deref { deref, channel: None }, &Value::One(value)) => self.emit(STORE_DEREF, &[deref, value, NONE]),
            (&Place::Deref { deref, channel: Some((k, _)) }, &Value::One(value)) => {
                self.emit(STORE_DEREF, &[deref, value, k]);
            }
            (&Place::Deref { deref, channel: None }, Value::Many(parts)) => {
                for (k, part) in parts.iter().enumerate() {
                    let index = self.literal(32, &[k as u64]);
                    let at = self.fresh();
                    self.emit(DEREF_ARRAY, &[at, deref, index]);
                    self.put(&Place::Deref { deref: at, channel: None }, part, extra, align)?;
                }
            }
            (place, value) => return Err(format!("a store of {value:?} to {place:?}")),
        }
        Ok(())
    }

    fn atomic(&mut self, inst: &Inst, at: u32, scope: u32, order: u32, rest: &[u32]) -> Result<(), Refused> {
        let data = match (inst.op, rest) {
            (OP_ATOMIC_COMPARE_EXCHANGE, &[_, value, compare]) => vec![compare, value],
            (_, &[value]) => vec![value],
            _ => return Err(format!("atomic {}", inst.op)),
        };
        let (scope, order) = (self.word(scope)?, self.word(order)?);
        let place = self.place(at)?;
        let (op, target) = match *place {
            Place::Global { address, .. } => (ATOMIC_GLOBAL, address),
            Place::Deref { deref, channel: None } => (ATOMIC_DEREF, deref),
            ref other => return Err(format!("an atomic at {other:?}")),
        };
        let (bits, n) = self.shape(inst.ty)?;
        let id = self.fresh();
        let mut words = vec![id, bits | n << 8, inst.op, scope, order, target];
        for value in data {
            words.push(self.def(value)?);
        }
        self.emit(op, &words);
        self.set(inst, Value::One(id));
        Ok(())
    }

    fn interpolate(&mut self, inst: &Inst, at: u32, sample: Option<u32>) -> Result<(), Refused> {
        let place = self.place(at)?;
        let &Place::Deref { deref, channel } = &*place else { return Err("an interpolation of no input".into()) };
        let (bits, n) = self.shape(inst.ty)?;
        let id = self.fresh();
        let mut words = vec![id, bits | channel.map_or(n, |(_, n)| n) << 8, deref];
        if let Some(sample) = sample {
            words.push(self.def(sample)?);
        }
        self.emit(inst.op, &words);
        let value = channel.map_or(id, |(k, _)| self.channel(id, bits, k));
        self.set(inst, Value::One(value));
        Ok(())
    }

    fn ray(&mut self, op: u32, ty: u32, query: u32, committed: u32) -> Result<Value, Refused> {
        let (of, n) = match *self.ty(ty)? {
            Ty::Array(of, n) | Ty::Matrix(of, n) => (of, Some(n)),
            _ => (ty, None),
        };
        let (bits, width) = self.shape(of)?;
        let mut parts = Vec::new();
        for column in 0..n.unwrap_or(1) {
            let id = self.fresh();
            self.emit(RAY_LOAD, &[id, bits | width << 8, op, query, committed, column]);
            parts.push(Value::One(id));
        }
        Ok(if n.is_some() { Value::Many(parts.into()) } else { parts.remove(0) })
    }
}

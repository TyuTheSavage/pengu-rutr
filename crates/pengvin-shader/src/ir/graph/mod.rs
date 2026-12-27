mod bits;
mod cost;
mod demand;
mod flow;
mod fold;
mod know;
mod num;
mod op;
mod place;
mod read;
mod reduce;
mod shape;
mod tidy;
mod tree;
mod verify;
mod when;
mod write;

use std::collections::HashMap;

use bits::Bits;
use num::Num;
use op::Op;

type Val = u32;
type Ins = u32;
type Blk = u32;

const NOWHERE: Blk = u32::MAX;
const DEAD: Blk = u32::MAX - 1;
const NONE: u32 = u32::MAX;

const EXACT: u8 = 1;

const ENOUGH: usize = 64;

const SEALED: u32 = 1 << 16;

const HEAP: u32 = 1 << 31;

#[derive(Debug)]
pub(crate) struct Unsupported(String);

macro_rules! refuse {
    ($($t:tt)*) => { return Err($crate::ir::graph::Unsupported(format!($($t)*))) };
}
use refuse;

type Fallible<T> = Result<T, Unsupported>;

#[derive(Default)]
struct Mix(u64);

impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_u64(v.into());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(v.into());
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

type Map<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Mix>>;
type Set<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<Mix>>;

#[derive(Clone, Copy, Debug)]
struct Def {
    ins: Ins,
    comp: u8,
    bits: u8,
}

#[derive(Clone, Copy, Debug)]
struct Inst {
    op: Op,
    flags: u8,
    bits: u8,
    n: u8,
    out: Val,
    info: u32,
    block: Blk,
    at: u32,
    len: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Jump {
    #[default]
    Next,
    Break,
    Continue,
    Return,
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Node {
    Block(Blk),
    If(u32),
    Loop(u32),
}

type Region = Vec<Node>;

#[derive(Default, Debug)]
struct Block {
    insts: Vec<Ins>,
    jump: Jump,
    preds: Vec<Blk>,
}

#[derive(Default, Debug)]
struct If {
    cond: Val,
    arms: [Region; 2],
    lanes: bool,
}

#[derive(Default, Debug)]
struct Loop {
    body: Region,
    control: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Step {
    Member(u32),
    Index,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Scalar,
    Invariant,
    Mutable,
    BoundedScalar,
    WarpBlock,
    ReadBlock,
    IndexedRow,
    RawWords,
    Constant,
    Place,
    Coherent,
    Shared,
}

const READ_BYTES: u32 = 0x1f;
const READ_UNIFORM: u32 = 1 << 8;
const READ_INVARIANT: u32 = 1 << 9;
const READ_SIGNED: u32 = 1 << 11;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct TexInfo {
    op: u32,
    image: u32,
    sampler: u32,
    image_nonuniform: bool,
    sampler_nonuniform: bool,
    coords: u8,
    dref: bool,
    component: u8,
    operands: u32,
    scope: u32,
    grads: u8,
    offsets: u8,
    data: u8,
    float: bool,
    signed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Info {
    None,
    Global { align: u32, access: u32, scope: u32 },
    Atomic { op: u32, scope: u32, semantics: u32, unequal: u32 },
    Var { var: u32, path: Vec<Step>, access: u32, scope: u32, op: u32, semantics: u32, float: bool },
    Read { kind: Kind, mode: u32, at: u32, var: u32 },
    Tex(TexInfo),
    Group { op: u32, how: u32, cluster: u32 },
    Barrier { execution: u32, memory: u32, semantics: u32 },
    Mode(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    None,
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Matrix(u32, u32),
    Array(u32, u32),
    RuntimeArray(u32),
    Struct(Vec<u32>),
    Pointer(u32, u32),
    Image(u32),
    Sampler,
    SampledImage(u32),
    Function,
}

#[derive(Clone, Debug)]
struct Var {
    id: u32,
    class: u32,
    ty: u32,
    builtin: Option<u32>,
    init: Option<Vec<Val>>,
    start: u32,
    local: bool,
}

#[derive(Default)]
struct Graph {
    defs: Vec<Def>,
    insts: Vec<Inst>,
    pool: Vec<Val>,
    blocks: Vec<Block>,
    ifs: Vec<If>,
    loops: Vec<Loop>,
    body: Region,
    infos: Vec<Info>,
    info_ids: HashMap<Info, u32>,
    consts: Map<(u8, u64), Val>,
    literals: Vec<u64>,
    undefs: [Val; 5],
    types: Vec<Ty>,
    vars: Vec<Var>,
    var_ids: Map<u32, u32>,
    stage: u32,
    local: [u32; 3],
    hints: Map<Val, Vec<Hint>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hint {
    Uniform,
    Between(u64, u64),
    Aligned(u32),
    Immutable,
    LiveUnder(Val),
}

fn mask(bits: u8) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

fn sext(v: u64, bits: u8) -> i64 {
    let n = 64 - u32::from(bits);
    ((v << n) as i64) >> n
}

fn undef_slot(bits: u8) -> usize {
    match bits {
        1 => 0,
        8 => 1,
        16 => 2,
        32 => 3,
        _ => 4,
    }
}

impl Graph {
    fn new() -> Self {
        Self { undefs: [NONE; 5], infos: vec![Info::None], ..Self::default() }
    }

    fn info(&mut self, info: Info) -> u32 {
        if info == Info::None {
            return 0;
        }
        if let Some(&id) = self.info_ids.get(&info) {
            return id;
        }
        let id = self.infos.len() as u32;
        self.infos.push(info.clone());
        self.info_ids.insert(info, id);
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn make(&mut self, op: Op, bits: u8, n: u8, args: &[Val], info: u32, flags: u8) -> Ins {
        let ins = self.insts.len() as Ins;
        let out = self.defs.len() as Val;
        for comp in 0..n {
            self.defs.push(Def { ins, comp, bits });
        }
        let at = self.pool.len() as u32;
        self.pool.extend_from_slice(args);
        self.insts.push(Inst { op, flags, bits, n, out, info, block: DEAD, at, len: args.len() as u32 });
        ins
    }

    fn args(&self, ins: Ins) -> &[Val] {
        let i = &self.insts[ins as usize];
        &self.pool[i.at as usize..(i.at + i.len) as usize]
    }

    fn args_mut(&mut self, ins: Ins) -> &mut [Val] {
        let i = &self.insts[ins as usize];
        &mut self.pool[i.at as usize..(i.at + i.len) as usize]
    }

    fn set_args(&mut self, ins: Ins, args: &[Val]) {
        let i = &mut self.insts[ins as usize];
        if args.len() as u32 > i.len {
            i.at = self.pool.len() as u32;
            self.pool.extend_from_slice(args);
        } else {
            self.pool[i.at as usize..i.at as usize + args.len()].copy_from_slice(args);
        }
        self.insts[ins as usize].len = args.len() as u32;
    }

    fn append(&mut self, block: Blk, ins: Ins) {
        self.insts[ins as usize].block = block;
        self.blocks[block as usize].insts.push(ins);
    }

    fn emit(&mut self, block: Blk, op: Op, bits: u8, args: &[Val]) -> Val {
        let ins = self.make(op, bits, 1, args, 0, 0);
        self.append(block, ins);
        self.insts[ins as usize].out
    }

    fn inst(&self, ins: Ins) -> &Inst {
        &self.insts[ins as usize]
    }

    fn def(&self, v: Val) -> &Inst {
        &self.insts[self.defs[v as usize].ins as usize]
    }

    fn source(&self, v: Val) -> Ins {
        self.defs[v as usize].ins
    }

    fn op(&self, v: Val) -> Op {
        self.def(v).op
    }

    fn operands(&self, v: Val) -> &[Val] {
        self.args(self.defs[v as usize].ins)
    }

    fn bits(&self, v: Val) -> u8 {
        self.defs[v as usize].bits
    }

    fn konst(&mut self, bits: u8, value: u64) -> Val {
        let value = value & mask(bits);
        if let Some(&v) = self.consts.get(&(bits, value)) {
            return v;
        }
        let info = self.literals.len() as u32;
        self.literals.push(value);
        let ins = self.make(Op::Const, bits, 1, &[], info, 0);
        self.insts[ins as usize].block = NOWHERE;
        let v = self.insts[ins as usize].out;
        self.consts.insert((bits, value), v);
        v
    }

    fn undef(&mut self, bits: u8) -> Val {
        let slot = undef_slot(bits);
        if self.undefs[slot] == NONE {
            let ins = self.make(Op::Undef, bits, 1, &[], 0, 0);
            self.insts[ins as usize].block = NOWHERE;
            self.undefs[slot] = self.insts[ins as usize].out;
        }
        self.undefs[slot]
    }

    fn value(&self, v: Val) -> Option<u64> {
        let i = self.def(v);
        (i.op == Op::Const).then(|| self.literals[i.info as usize])
    }

    fn info_of(&self, ins: Ins) -> &Info {
        &self.infos[self.inst(ins).info as usize]
    }

    fn block(&mut self) -> Blk {
        self.blocks.push(Block::default());
        self.blocks.len() as Blk - 1
    }

    fn var(&self, id: u32) -> &Var {
        &self.vars[self.var_ids[&id] as usize]
    }
}

pub(crate) fn module(from: &super::Module, facts: &crate::spirv::facts::Facts) -> Fallible<super::Module> {
    crate::dependencies::record(UNIT);
    let mut graph = open(from, facts)?;
    improve(&mut graph);
    verify::verify(&graph)?;
    write::module(&graph, from)
}

fn open(from: &super::Module, facts: &crate::spirv::facts::Facts) -> Fallible<Graph> {
    let mut graph = read::graph(from, facts)?;
    graph.relink();
    graph.settle_phis();
    graph.sweep();
    Ok(graph)
}

fn improve(g: &mut Graph) {
    for _ in 0..4 {
        let mut changed = tidy::tidy(g);
        changed += when::when(g);
        changed += demand::demand(g);
        let shaped = flow::flow(g);
        if changed + ENOUGH * shaped <= g.insts.len() / ENOUGH {
            break;
        }
    }
    place::place(g);
}

const UNIT: usize = include!(concat!(env!("OUT_DIR"), "/graph"));

static REFUSED: std::sync::Mutex<(u64, String)> = std::sync::Mutex::new((0, String::new()));

pub(crate) fn refused(why: Unsupported) {
    if let Ok(mut count) = REFUSED.lock() {
        *count = (count.0 + 1, why.0);
    }
}

pub(crate) fn refusals() -> (u64, String) {
    REFUSED.lock().map(|count| count.clone()).unwrap_or_default()
}

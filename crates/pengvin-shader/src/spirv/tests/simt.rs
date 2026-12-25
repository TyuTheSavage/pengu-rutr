//! Subgroups are 32 invocations wide, as under `Wave64::Paired`, and run in lockstep: each step runs the instruction with the lowest
//! position among the running invocations, for every invocation at that position, so invocations
//! that took different arms of a selection or left a loop at different times meet again at the
//! merge block (the module's blocks come in structured order). Group operations combine the
//! invocations of that step. A workgroup barrier holds a subgroup until every invocation of the
//! workgroup reached one.

use std::collections::{BTreeSet, HashMap};

use super::super::ops::*;
use super::{SAMPLE_TAP, TYPED_LOAD_TAP, TYPED_STORE_TAP, spirv_insts};

#[derive(Clone)]
struct Ids<T>(Vec<Option<T>>);

impl<T> Ids<T> {
    fn new(bound: u32) -> Self
    where
        T: Clone,
    {
        Self(vec![None; bound as usize])
    }

    fn insert(&mut self, id: u32, value: T) {
        self.0[id as usize] = Some(value);
    }

    fn get(&self, id: &u32) -> Option<&T> {
        self.0.get(*id as usize)?.as_ref()
    }
}

impl<T> std::ops::Index<&u32> for Ids<T> {
    type Output = T;

    fn index(&self, id: &u32) -> &T {
        self.get(id).unwrap_or_else(|| panic!("undefined SPIR-V id {id}"))
    }
}

/// One component of a value in `eval_spirv_lane0`: its bits, and whether the host may give other
/// bits for it. That is a result SPIR-V leaves undefined (a shift by the width or more, a float
/// conversion out of range, a bitfield past the word, an index past the end) or to the
/// implementation (a NaN through `unpackHalf2x16`/`packHalf2x16`, `OpFConvert` or `packSnorm2x16`,
/// a denormal in f32 arithmetic, which the module's float controls do not fix). A `select` of a
/// defined operand is defined.
/// A denormal f32 result is undefined in its mantissa alone: the host keeps it or flushes it to a
/// zero of the same sign, so a mask of its sign and exponent is defined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Value {
    bits: u64,
    unknown_bits: u64,
}

impl Value {
    fn new(bits: u64, undefined: bool) -> Self {
        Self { bits, unknown_bits: if undefined { u64::MAX } else { 0 } }
    }

    fn undefined(self) -> bool {
        self.unknown_bits != 0
    }

    fn taint(self, undefined: bool) -> Self {
        if undefined { Self::new(self.bits, true) } else { self }
    }
}

fn def(bits: u64) -> Value {
    Value::new(bits, false)
}

fn mask(width: u32) -> u64 {
    if width >= 64 { u64::MAX } else { (1u64 << width) - 1 }
}

fn sext(x: u64, width: u32) -> i64 {
    if width >= 64 { x as i64 } else { ((x << (64 - width)) as i64) >> (64 - width) }
}

const SUBGROUP: usize = 32;
const TURN: usize = 256;

#[derive(Clone, Copy, Debug)]
enum Ty {
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
    Array(u32, u64),
    Struct,
    Pointer(u32, u32),
    Other,
}

#[derive(Clone, Copy, Debug)]
enum Ptr {
    Var { var: u32, at: usize, ty: u32, shared: bool },
    Phys { addr: u64, ty: u32 },
    Input { builtin: Option<u32>, at: usize },
    Push(usize),
    Image { array: u32, slot: u32 },
    Globals(u64),
    Zero,
    Output { ty: u32, builtin: Option<u32>, index: Option<usize> },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Run {
    Running,
    AtBarrier,
    Done,
}

struct Lane {
    vals: Ids<Vec<Value>>,
    vars: HashMap<u32, Vec<Value>>,
    ptrs: HashMap<u32, Ptr>,
    pc: usize,
    cur: u32,
    prev: u32,
    run: Run,
    calls: Vec<(usize, u32, u32, u32)>,
}

/// Runs the module's workgroup over `mem`; returns how many `OpStore`s reached each word of it.
pub(in crate::spirv) fn run_workgroup(
    words: &[u32],
    invocations: usize,
    mem: &mut HashMap<u64, u32>,
) -> HashMap<u64, usize> {
    execute(&prepare(words), invocations, mem)
}

pub(super) struct Module<'a> {
    rounded_reciprocal: bool,
    body: Vec<(u32, &'a [u32])>,
    types: Ids<Ty>,
    consts: Ids<Vec<Value>>,
    ty_of: Ids<u32>,
    builtins: HashMap<u32, u32>,
    member_builtins: HashMap<(u32, usize), u32>,
    globals: Vec<(u32, u32, Option<u32>)>,
    glsl: Option<u32>,
    alu: Option<u32>,
    raw_desc: Option<u32>,
    rtz_widths: BTreeSet<u32>,
    rtz_results: BTreeSet<u32>,
    params: HashMap<u32, Vec<u32>>,
    labels: HashMap<u32, usize>,
    starts: HashMap<u32, usize>,
    entry_pc: usize,
}

fn count(types: &Ids<Ty>, ty: u32) -> usize {
    match types.get(&ty).copied().unwrap_or(Ty::Other) {
        Ty::Vector(_, n) => n as usize,
        Ty::Array(elem, n) => n as usize * count(types, elem),
        _ => 1,
    }
}

fn width(types: &Ids<Ty>, ty: u32) -> u32 {
    match types.get(&ty).copied().unwrap_or(Ty::Other) {
        Ty::Int(w) | Ty::Float(w) => w,
        Ty::Bool => 1,
        Ty::Vector(c, _) => width(types, c),
        other => panic!("no width for {other:?}"),
    }
}

/// The single nearest zero of those around `x + rest`, `rest` being less than half a step of `x`.
fn toward_zero(x: f64, rest: f64) -> f32 {
    let near = x as f32;
    if near.is_infinite() && x.is_finite() {
        return f32::MAX.copysign(near);
    }
    let past = f64::from(near).abs() > x.abs() || f64::from(near) == x && rest * x < 0.0;
    if past { f32::from_bits(near.to_bits() - 1) } else { near }
}

fn add_toward_zero(x: f32, y: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() {
        return x + y;
    }
    let (x, y) = (f64::from(x), f64::from(y));
    let sum = x + y;
    let part = sum - x;
    toward_zero(sum, (x - (sum - part)) + (y - part))
}

pub(super) fn prepare(words: &[u32]) -> Module<'_> {
    let mut insts = spirv_insts(words);
    let mut types = Ids::new(words[3]);
    let mut consts: Ids<Vec<Value>> = Ids::new(words[3]);
    let mut ty_of = Ids::new(words[3]);
    let mut builtins: HashMap<u32, u32> = HashMap::new();
    let mut member_builtins = HashMap::new();
    let mut globals: Vec<(u32, u32, Option<u32>)> = Vec::new();
    let mut glsl = None;
    let mut alu = None;
    let mut raw_desc = None;
    let mut rtz_widths = BTreeSet::new();
    let mut rtz_results = BTreeSet::new();
    let mut body_at = None;
    let mut entry = None;
    let mut functions: Vec<(u32, usize)> = Vec::new();
    let mut params: HashMap<u32, Vec<u32>> = HashMap::new();
    for (idx, &(op, a)) in insts.iter().enumerate() {
        match op {
            OP_EXECUTION_MODE if a[1] == EXEC_MODE_ROUNDING_MODE_RTZ => {
                rtz_widths.insert(a[2]);
            }
            OP_DECORATE if a[1] == DEC_FP_ROUNDING_MODE => {
                assert_eq!(a[2], FP_ROUNDING_MODE_RTZ, "only toward zero is modelled");
                rtz_results.insert(a[0]);
            }
            OP_EXT_INST_IMPORT => {
                let name: Vec<u8> = a[1..].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
                if name == b"GLSL.std.450" {
                    glsl = Some(a[0]);
                } else if name == RADV_ALU_EXT_NAME.as_bytes() {
                    alu = Some(a[0]);
                } else if name == RADV_RAW_DESC_EXT_NAME.as_bytes() {
                    raw_desc = Some(a[0]);
                }
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DEC_BUILTIN => {
                builtins.insert(a[0], a[2]);
            }
            OP_MEMBER_DECORATE if a[2] == DEC_BUILTIN => {
                member_builtins.insert((a[0], a[1] as usize), a[3]);
            }
            OP_TYPE_BOOL => {
                types.insert(a[0], Ty::Bool);
            }
            OP_TYPE_INT => {
                types.insert(a[0], Ty::Int(a[1]));
            }
            OP_TYPE_FLOAT => {
                types.insert(a[0], Ty::Float(a[1]));
            }
            OP_TYPE_VECTOR => {
                types.insert(a[0], Ty::Vector(a[1], a[2]));
            }
            OP_TYPE_ARRAY => {
                types.insert(a[0], Ty::Array(a[1], consts[&a[2]][0].bits));
            }
            OP_TYPE_STRUCT => {
                types.insert(a[0], Ty::Struct);
            }
            OP_TYPE_POINTER => {
                types.insert(a[0], Ty::Pointer(a[1], a[2]));
            }
            OP_CONSTANT => {
                let v = if a.len() >= 4 { u64::from(a[2]) | (u64::from(a[3]) << 32) } else { u64::from(a[2]) };
                consts.insert(a[1], vec![def(v)]);
                ty_of.insert(a[1], a[0]);
            }
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE => {
                consts.insert(a[1], vec![def(u64::from(op == OP_CONSTANT_TRUE))]);
                ty_of.insert(a[1], a[0]);
            }
            OP_CONSTANT_NULL | OP_UNDEF => {
                consts.insert(a[1], vec![Value::new(0, op == OP_UNDEF); count(&types, a[0])]);
                ty_of.insert(a[1], a[0]);
            }
            OP_CONSTANT_COMPOSITE => {
                let parts = a[2..].iter().flat_map(|id| consts[id].iter().copied()).collect();
                consts.insert(a[1], parts);
                ty_of.insert(a[1], a[0]);
            }
            OP_VARIABLE if body_at.is_none() => globals.push((a[1], a[0], a.get(3).copied())),
            OP_ENTRY_POINT => entry = Some(a[1]),
            OP_FUNCTION => {
                body_at.get_or_insert(idx);
                functions.push((a[1], idx));
            }
            OP_FUNCTION_PARAMETER => {
                let &(function, _) = functions.last().expect("a parameter outside a function");
                params.entry(function).or_default().push(a[1]);
            }
            _ => {}
        }
    }
    let first = body_at.expect("entry function");
    assert_eq!(insts.pop().map(|(op, _)| op), Some(OP_FUNCTION_END));
    let body = insts.split_off(first);
    let mut labels: HashMap<u32, usize> = HashMap::new();
    for (idx, &(op, a)) in body.iter().enumerate() {
        if op == OP_LABEL {
            labels.insert(a[0], idx);
        } else if let [ty, id, ..] = a
            && types.get(ty).is_some()
        {
            ty_of.insert(*id, *ty);
        }
    }
    let starts: HashMap<u32, usize> = functions
        .iter()
        .map(|&(function, at)| {
            let label = (at - first..body.len()).find(|&k| body[k].0 == OP_LABEL).expect("a function with no block");
            (function, label)
        })
        .collect();
    let entry_pc = starts[&entry.expect("an entry point")];

    Module {
        rounded_reciprocal: false,
        body,
        types,
        consts,
        ty_of,
        builtins,
        member_builtins,
        globals,
        glsl,
        alu,
        raw_desc,
        rtz_widths,
        rtz_results,
        params,
        labels,
        starts,
        entry_pc,
    }
}

#[derive(Default)]
pub(super) struct Trace {
    pub(super) mesh_outputs: Vec<[u32; 2]>,
    pub(super) mesh_stores: HashMap<u32, Vec<(usize, usize, Vec<u32>)>>,
    pub(super) loads: Vec<(u64, u64)>,
    pub(super) undefined: BTreeSet<u64>,
    pub(super) workgroup_accesses: Vec<(u32, usize)>,
    /// The array and the slot of every image written.
    pub(super) image_writes: Vec<(u32, u32)>,
    stores: HashMap<u64, usize>,
}

impl Trace {
    pub(super) fn defined(self) -> Vec<(u64, u64)> {
        assert!(self.undefined.is_empty(), "undefined: the host may store other bytes at {:#x?}", self.undefined);
        self.loads
    }
}

pub(super) fn lane_zero(words: &[u32], push: &[u32], space: u64, mem: &mut HashMap<u64, u32>) -> Trace {
    run(&prepare(words), None, push, space, mem)
}

/// [`run_workgroup`] of a module prepared once.
pub(super) fn execute(module: &Module<'_>, invocations: usize, mem: &mut HashMap<u64, u32>) -> HashMap<u64, usize> {
    let trace = run(module, Some(invocations), &[], 0, mem);
    assert!(trace.undefined.is_empty(), "undefined stores: {:#x?}", trace.undefined);
    trace.stores
}

pub(super) fn run(module: &Module<'_>, group: Option<usize>, push: &[u32], space: u64, mem: &mut HashMap<u64, u32>) -> Trace {
    let portable = group.is_none();
    let invocations = group.unwrap_or(1);
    let Module { body, types, consts, globals, builtins, entry_pc, .. } = module;
    let mut trace = Trace::default();
    let mut shared = HashMap::new();
    let mut lanes: Vec<Lane> = Vec::with_capacity(invocations);
    for _ in 0..invocations {
        let mut lane = Lane {
            vals: consts.clone(),
            vars: HashMap::new(),
            ptrs: HashMap::new(),
            pc: *entry_pc,
            cur: 0,
            prev: 0,
            run: Run::Running,
            calls: Vec::new(),
        };
        for &(id, ptr_ty, init) in globals {
            let Ty::Pointer(class, pointee) = types[&ptr_ty] else { panic!("variable of no pointer type") };
            let fresh = || init.map_or_else(|| vec![def(0); count(types, pointee)], |i| consts[&i].clone());
            let ptr = match class {
                SC_WORKGROUP | SC_PRIVATE => {
                    let group = class == SC_WORKGROUP;
                    let store = if group { &mut shared } else { &mut lane.vars };
                    store.entry(id).or_insert_with(fresh);
                    Ptr::Var { var: id, at: 0, ty: pointee, shared: group }
                }
                SC_INPUT => Ptr::Input { builtin: builtins.get(&id).copied(), at: 0 },
                SC_PUSH_CONSTANT => Ptr::Push(0),
                SC_UNIFORM => Ptr::Globals(0),
                SC_UNIFORM_CONSTANT => Ptr::Image { array: id, slot: 0 },
                SC_OUTPUT => Ptr::Output { ty: pointee, builtin: builtins.get(&id).copied(), index: None },
                _ => Ptr::Zero,
            };
            lane.ptrs.insert(id, ptr);
        }
        lanes.push(lane);
    }
    let mut state = State { shared, trace: &mut trace, mem, space, push, portable };
    let subgroups = invocations.div_ceil(SUBGROUP);
    let mut steps = 0usize;
    let mut active = Vec::with_capacity(SUBGROUP);
    loop {
        for sg in 0..subgroups {
            let range = sg * SUBGROUP..((sg + 1) * SUBGROUP).min(invocations);
            for _ in 0..TURN {
                steps += 1;
                assert!(steps < if portable { 1_000_000 } else { 20_000_000 }, "SIMT evaluator did not terminate");
                let Some(pc) = range.clone().filter(|&l| lanes[l].run == Run::Running).map(|l| lanes[l].pc).min()
                else {
                    break;
                };
                active.clear();
                active.extend(range.clone().filter(|&l| lanes[l].run == Run::Running && lanes[l].pc == pc));
                let (op, a) = body[pc];
                match op {
                    OP_CONTROL_BARRIER => {
                        for &l in &active {
                            lanes[l].run = Run::AtBarrier;
                        }
                        continue;
                    }
                    OP_GROUP_NON_UNIFORM_ELECT..=OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                        collective(op, a, width(types, a[0]), portable, range.start, &active, &mut lanes);
                        continue;
                    }
                    _ => {}
                }
                for &l in &active {
                    lanes[l].advance(l, module, &mut state);
                }
            }
        }
        if lanes.iter().any(|l| l.run == Run::Running) {
            continue;
        }
        if lanes.iter().all(|l| l.run == Run::Done) {
            break;
        }
        assert!(lanes.iter().all(|l| l.run == Run::AtBarrier), "a workgroup barrier not reached by every invocation");
        for lane in &mut lanes {
            lane.run = Run::Running;
            lane.pc += 1;
        }
    }
    trace
}

fn collective(op: u32, a: &[u32], w: u32, portable: bool, base: usize, active: &[usize], lanes: &mut [Lane]) {
    assert_eq!(lanes[active[0]].vals[&a[2]][0].bits, 3, "group operation of a scope other than the subgroup");
    if portable {
        let lane = &mut lanes[0];
        let value = match op {
            OP_GROUP_NON_UNIFORM_BALLOT => {
                let p = lane.vals[&a[3]][0];
                let word = Value::new(if p.bits != 0 { u32::MAX.into() } else { 0 }, p.undefined());
                vec![word, word, def(0), def(0)]
            }
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => {
                let m = lane.vals[&a[3]][0];
                vec![Value { bits: m.bits & 1, ..m }]
            }
            OP_GROUP_NON_UNIFORM_ELECT => vec![def(1)],
            OP_GROUP_NON_UNIFORM_ANY | OP_GROUP_NON_UNIFORM_ALL | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                lane.vals[&a[3]].clone()
            }
            _ => panic!("operation {op} needs a full subgroup"),
        };
        lane.vals.insert(a[1], value);
        lane.pc += 1;
        return;
    }
    let val = |l: usize, id: u32| {
        let value = lanes[l].vals[&id][0];
        assert!(!value.undefined(), "undefined group operand {id} in lane {l}");
        value.bits
    };
    let from = |l: usize, src: usize| -> u64 {
        let t = base + src;
        assert!(active.contains(&t), "group operation reads invocation {t}, not active with {l}");
        val(t, a[3])
    };
    let in_sg = |l: usize| l - base;
    let mut reduction = None;
    let mut out = Vec::with_capacity(active.len());
    for &l in active {
        let value = match op {
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => val(l, a[3]) >> in_sg(l) & 1,
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
                // Only the bits of the subgroup's invocations count; with none
                // of them set the result is undefined, here all ones.
                let bits = val(l, a[3]) & mask(SUBGROUP as u32);
                match (bits, op) {
                    (0, _) => u64::MAX,
                    (_, OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB) => u64::from(bits.trailing_zeros()),
                    _ => u64::from(63 - bits.leading_zeros()),
                }
            }
            OP_GROUP_NON_UNIFORM_BROADCAST | OP_GROUP_NON_UNIFORM_SHUFFLE => from(l, val(l, a[4]) as usize),
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR => from(l, in_sg(l) ^ val(l, a[4]) as usize),
            OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                let flip = [1, 2, 3][val(l, a[4]) as usize];
                from(l, in_sg(l) ^ flip)
            }
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST => from(l, (in_sg(l) & !3) | val(l, a[4]) as usize),
            OP_GROUP_NON_UNIFORM_ELECT => u64::from(l == active[0]),
            _ => *reduction.get_or_insert_with(|| match op {
                OP_GROUP_NON_UNIFORM_BALLOT => {
                    active.iter().filter(|&&t| val(t, a[3]) != 0).fold(0u64, |m, &t| m | 1 << in_sg(t))
                }
                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => val(active[0], a[3]),
                OP_GROUP_NON_UNIFORM_ALL => u64::from(active.iter().all(|&t| val(t, a[3]) != 0)),
                OP_GROUP_NON_UNIFORM_ANY => u64::from(active.iter().any(|&t| val(t, a[3]) != 0)),
                _ => {
                    assert_eq!(a[3], GROUP_OPERATION_REDUCE, "only reductions");
                    let xs = active.iter().map(|&t| val(t, a[4]));
                    match op {
                        OP_GROUP_NON_UNIFORM_I_ADD => xs.fold(0, u64::wrapping_add),
                        OP_GROUP_NON_UNIFORM_U_MIN => xs.min().unwrap(),
                        OP_GROUP_NON_UNIFORM_U_MAX => xs.max().unwrap(),
                        OP_GROUP_NON_UNIFORM_S_MIN => xs.min_by_key(|&x| sext(x, w)).unwrap(),
                        OP_GROUP_NON_UNIFORM_S_MAX => xs.max_by_key(|&x| sext(x, w)).unwrap(),
                        OP_GROUP_NON_UNIFORM_BITWISE_AND => xs.fold(u64::MAX, |s, x| s & x),
                        OP_GROUP_NON_UNIFORM_BITWISE_OR => xs.fold(0, |s, x| s | x),
                        OP_GROUP_NON_UNIFORM_BITWISE_XOR => xs.fold(0, |s, x| s ^ x),
                        _ => panic!("unsupported subgroup reduction {op}"),
                    }
                }
            }),
        };
        out.push(value & mask(w));
    }
    for (&l, value) in active.iter().zip(out) {
        let r =
            if op == OP_GROUP_NON_UNIFORM_BALLOT { vec![def(value), def(0), def(0), def(0)] } else { vec![def(value)] };
        lanes[l].vals.insert(a[1], r);
        lanes[l].pc += 1;
    }
}

struct State<'a> {
    shared: HashMap<u32, Vec<Value>>,
    trace: &'a mut Trace,
    mem: &'a mut HashMap<u64, u32>,
    space: u64,
    push: &'a [u32],
    portable: bool,
}

fn builtin_value(builtin: Option<u32>, lane: usize, at: usize) -> u64 {
    let v: [u64; 3] = match builtin {
        Some(BUILTIN_LOCAL_INVOCATION_INDEX) => [lane as u64, 0, 0],
        Some(BUILTIN_LOCAL_INVOCATION_ID) | Some(BUILTIN_GLOBAL_INVOCATION_ID) => [lane as u64, 0, 0],
        Some(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID) => [(lane % SUBGROUP) as u64, 0, 0],
        Some(BUILTIN_SUBGROUP_ID) => [(lane / SUBGROUP) as u64, 0, 0],
        Some(BUILTIN_SUBGROUP_SIZE) => [SUBGROUP as u64, 0, 0],
        Some(BUILTIN_NUM_WORKGROUPS) => [1, 1, 1],
        _ => [0, 0, 0],
    };
    v[at]
}

impl Lane {
    fn advance(&mut self, id: usize, module: &Module<'_>, state: &mut State<'_>) {
        let Module { types, ty_of, body, glsl, alu, raw_desc, labels, params, starts, rtz_widths, rtz_results, .. } =
            module;
        let State { mem, shared, push, space, trace, portable } = state;
        let portable = *portable;
        let (op, a) = body[self.pc];
        self.pc += 1;
        let Self { vals, ptrs, vars, .. } = self;
        let rw = |id| width(types, id);
        // Without an arena, a load nobody mapped is a fault. An arena answers at every address, with
        // bytes the test did not choose: they are undefined.
        let read = |first: u64, bytes: u64| {
            let mut value = def(0);
            for b in 0..bytes {
                let at = first + b;
                let word = match mem.get(&(at & !3)) {
                    Some(&word) => word,
                    None if *space != 0 => {
                        value.unknown_bits = u64::MAX;
                        0x5ca1_ab1e
                    }
                    None => panic!("unmapped phys load at {at:#x}"),
                };
                let byte = (word >> (8 * (at & 3))) as u8;
                value.bits |= u64::from(byte) << (8 * b);
                if trace.undefined.contains(&at) {
                    value.unknown_bits = u64::MAX;
                }
            }
            value
        };
        let v = |id: &u32| vals[id].as_slice();
        let s = |id: &u32| -> Value { v(id)[0] };
        let map2 = |x: &u32, y: &u32, f: &dyn Fn(u64, u64) -> Option<u64>| -> Vec<Value> {
            let (x, y) = (v(x), v(y));
            x.iter()
                .zip(y.iter().cycle())
                .map(|(p, q)| match f(p.bits, q.bits) {
                    Some(bits) => Value::new(bits, p.undefined() || q.undefined()),
                    None => Value::new(0, true),
                })
                .collect()
        };
        let map1 = |x: &u32, f: &dyn Fn(u64) -> Option<u64>| -> Vec<Value> {
            v(x).iter()
                .map(|p| match f(p.bits) {
                    Some(bits) => Value::new(bits, p.undefined()),
                    None => Value::new(0, true),
                })
                .collect()
        };
        // An f32 operand, unless it is a denormal: whether the host flushes those is its own choice.
        let f32_of = |x: Value| -> Option<f32> {
            let f = f32::from_bits(x.bits as u32);
            (!x.undefined() && !(portable && f.is_subnormal())).then_some(f)
        };
        let f32_out = |f: f32| -> Value {
            let bits = f.to_bits();
            let unspecified = if portable && f.is_subnormal() { bits & 0x007f_ffff } else { 0 };
            Value { bits: bits.into(), unknown_bits: unspecified.into() }
        };
        // The same for f64: the translation's 64-bit steps never meet a denormal on purpose.
        let f64_of = |x: Value| -> Option<f64> {
            (!x.undefined() && !f64::from_bits(x.bits).is_subnormal()).then(|| f64::from_bits(x.bits))
        };
        let f64_out = |f: f64| -> Value { Value::new(f.to_bits(), f.is_subnormal()) };
        let float_of = |x: Value, w: u32| if w == 64 { f64_of(x) } else { f32_of(x).map(f64::from) };
        let mut data: Vec<Value> = match op {
            OP_LABEL => {
                self.cur = a[0];
                return;
            }
            OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_MEMORY_BARRIER => return,
            OP_SET_MESH_OUTPUTS_EXT => {
                trace.mesh_outputs.push([a[0], a[1]].map(|arg| {
                    let count = s(&arg);
                    assert!(!count.undefined());
                    count.bits as u32
                }));
                return;
            }
            OP_VARIABLE => {
                let Ty::Pointer(_, ty) = types[&a[0]] else { panic!("variable of no pointer type") };
                let init = a.get(3).map_or_else(|| vec![def(0); count(types, ty)], |id| v(id).to_vec());
                vars.insert(a[1], init);
                ptrs.insert(a[1], Ptr::Var { var: a[1], at: 0, ty, shared: false });
                return;
            }
            OP_ACCESS_CHAIN => {
                let mut ptr = ptrs[&a[2]];
                for index in &a[3..] {
                    let i = s(index);
                    assert!(!i.undefined(), "access chain by an undefined index");
                    let i = i.bits as usize;
                    ptr = match ptr {
                        Ptr::Var { var, at, ty, shared } => {
                            let (ty, n) = match types[&ty] {
                                Ty::Array(ty, n) => (ty, n as usize),
                                Ty::Vector(ty, n) => (ty, n as usize),
                                other => panic!("access chain into {other:?}"),
                            };
                            assert!(i < n, "index {i} past {n}");
                            Ptr::Var { var, at: at + i * count(types, ty), ty, shared }
                        }
                        Ptr::Phys { addr, ty } => {
                            assert!(i == 0 && matches!(types[&ty], Ty::Struct));
                            let Ty::Pointer(_, ty) = types[&a[0]] else { panic!("not a pointer") };
                            Ptr::Phys { addr, ty }
                        }
                        Ptr::Output { ty, builtin, index: None } => {
                            let Ty::Array(elem, _) = types[&ty] else { continue };
                            Ptr::Output { ty: elem, builtin, index: Some(i) }
                        }
                        Ptr::Output { ty, index, .. } => {
                            let builtin = module.member_builtins.get(&(ty, i)).copied();
                            Ptr::Output { ty, builtin, index }
                        }
                        Ptr::Push(at) => Ptr::Push(at + i),
                        Ptr::Image { array, .. } => Ptr::Image { array, slot: i as u32 },
                        Ptr::Globals(_) => Ptr::Globals(i as u64),
                        Ptr::Input { builtin, .. } => Ptr::Input { builtin, at: i },
                        other => other,
                    };
                }
                ptrs.insert(a[1], ptr);
                return;
            }
            OP_CONVERT_U_TO_PTR => {
                let addr = s(&a[2]);
                assert!(!addr.undefined(), "pointer from an undefined address");
                let Ty::Pointer(_, ty) = types[&a[0]] else { panic!("conversion to no pointer type") };
                ptrs.insert(a[1], Ptr::Phys { addr: addr.bits, ty });
                return;
            }
            OP_LOAD => {
                let n = count(types, a[0]);
                match ptrs[&a[2]] {
                    Ptr::Var { var, at, shared: group, .. } => {
                        if group {
                            for k in 0..n {
                                trace.workgroup_accesses.push((OP_LOAD, at + k));
                            }
                        }
                        let data = if group { &shared[&var] } else { &vars[&var] };
                        data[at..at + n].to_vec()
                    }
                    Ptr::Phys { addr, .. } => {
                        let bytes = u64::from(rw(a[0]) / 8);
                        if portable {
                            trace.loads.push((addr, bytes * n as u64));
                        } else {
                            assert!(addr % 4 == 0 && bytes == 4, "physical load of {bytes} bytes at {addr:#x}");
                        }
                        (0..n as u64).map(|k| read(addr + k * bytes, bytes)).collect()
                    }
                    Ptr::Push(at) => (0..n).map(|k| def(u64::from(push.get(at + k).copied().unwrap_or(0)))).collect(),
                    Ptr::Globals(member) => vec![def(if member == 1 { *space } else { 0 }); n],
                    Ptr::Input { builtin, at } => (0..n).map(|k| def(builtin_value(builtin, id, at + k))).collect(),
                    Ptr::Image { array, slot } => vec![def(u64::from(array) << 32 | u64::from(slot))],
                    Ptr::Output { .. } | Ptr::Zero => vec![def(0); n],
                }
            }
            OP_STORE => {
                let value = v(&a[1]);
                match ptrs[&a[0]] {
                    Ptr::Var { var, at, shared: group, .. } => {
                        if group {
                            for k in 0..value.len() {
                                trace.workgroup_accesses.push((OP_STORE, at + k));
                            }
                        }
                        let store = if group { shared } else { vars };
                        store.get_mut(&var).unwrap()[at..at + value.len()].copy_from_slice(value);
                    }
                    Ptr::Phys { addr, ty } => {
                        let bytes = u64::from(rw(ty) / 8);
                        assert!(portable || addr % 4 == 0, "unaligned physical store at {addr:#x}");
                        for (k, c) in value.iter().enumerate() {
                            let first = addr + k as u64 * bytes;
                            *trace.stores.entry(first).or_default() += 1;
                            for b in 0..bytes {
                                let at = first + b;
                                let word = mem.entry(at & !3).or_insert(0);
                                let shift = 8 * (at & 3);
                                *word = *word & !(0xff << shift) | (((c.bits >> (8 * b)) & 0xff) as u32) << shift;
                                if c.undefined() {
                                    trace.undefined.insert(at);
                                } else {
                                    trace.undefined.remove(&at);
                                }
                            }
                        }
                    }
                    Ptr::Output { builtin: Some(b), index: Some(i), .. } => {
                        let words = value.iter().map(|x| {
                            assert!(!x.undefined());
                            x.bits as u32
                        }).collect();
                        trace.mesh_stores.entry(b).or_default().push((id, i, words));
                    }
                    Ptr::Output { .. } => {}
                    other => panic!("store through {other:?}"),
                }
                return;
            }
            OP_ATOMIC_COMPARE_EXCHANGE | OP_ATOMIC_I_ADD | OP_ATOMIC_I_SUB | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_AND | OP_ATOMIC_OR | OP_ATOMIC_XOR | OP_ATOMIC_U_MIN | OP_ATOMIC_U_MAX
            | OP_ATOMIC_S_MIN | OP_ATOMIC_S_MAX => {
                let exchange = |old: Value| {
                    assert!(!old.undefined(), "atomic on undefined bits");
                    if op == OP_ATOMIC_COMPARE_EXCHANGE {
                        let comparator = s(&a[7]);
                        assert!(!comparator.undefined(), "undefined comparator");
                        if old.bits == comparator.bits { s(&a[6]) } else { old }
                    } else {
                        let value = s(&a[5]);
                        let width = rw(a[0]);
                        let m = mask(width);
                        let old_u = old.bits & m;
                        let arg_u = value.bits & m;
                        let bits = match op {
                            OP_ATOMIC_I_ADD => old_u.wrapping_add(arg_u),
                            OP_ATOMIC_I_SUB => old_u.wrapping_sub(arg_u),
                            OP_ATOMIC_EXCHANGE => arg_u,
                            OP_ATOMIC_AND => old_u & arg_u,
                            OP_ATOMIC_OR => old_u | arg_u,
                            OP_ATOMIC_XOR => old_u ^ arg_u,
                            OP_ATOMIC_U_MIN => old_u.min(arg_u),
                            OP_ATOMIC_U_MAX => old_u.max(arg_u),
                            OP_ATOMIC_S_MIN => (sext(old_u, width).min(sext(arg_u, width))) as u64,
                            OP_ATOMIC_S_MAX => (sext(old_u, width).max(sext(arg_u, width))) as u64,
                            _ => unreachable!(),
                        };
                        Value::new(bits & m, value.undefined())
                    }
                };
                let old = match ptrs[&a[2]] {
                    Ptr::Var { var, at, shared: group, .. } => {
                        if group {
                            trace.workgroup_accesses.push((op, at));
                        }
                        let store = if group { shared } else { vars };
                        let word = &mut store.get_mut(&var).unwrap()[at];
                        let new = exchange(*word);
                        std::mem::replace(word, new)
                    }
                    Ptr::Phys { addr, .. } => {
                        let old = if portable { mem[&addr] } else { mem.get(&addr).copied().unwrap_or(0) };
                        let old = Value::new(old.into(), (addr..addr + 4).any(|b| trace.undefined.contains(&b)));
                        let new = exchange(old);
                        mem.insert(addr, new.bits as u32);
                        if new.undefined() {
                            trace.undefined.extend(addr..addr + 4);
                        }
                        old
                    }
                    other => panic!("atomic through {other:?}"),
                };
                vec![old]
            }
            OP_BIT_COUNT => map1(&a[2], &|x| Some(u64::from(x.count_ones()))),
            OP_COPY_OBJECT | OP_U_CONVERT => v(&a[2]).to_vec(),
            OP_S_CONVERT => {
                let from = rw(ty_of[&a[2]]);
                map1(&a[2], &|x| Some(sext(x, from) as u64))
            }
            OP_BITCAST => {
                // The bits in order, low component first, cut to the result's components: a
                // register pair's vec2 of u32 and its u64 both ways, among others.
                let from = rw(ty_of[&a[2]]);
                let to = rw(a[0]);
                let src = v(&a[2]);
                let n = count(types, a[0]);
                if from == to {
                    src.to_vec()
                } else {
                    let bit = |k: u32| {
                        let c = src[(k / from) as usize];
                        (c.bits >> (k % from) & 1, c.undefined())
                    };
                    (0..n as u32)
                        .map(|j| {
                            (0..to).fold(def(0), |acc, k| {
                                let (b, u) = bit(j * to + k);
                                Value::new(acc.bits | b << k, acc.undefined() || u)
                            })
                        })
                        .collect()
                }
            }
            OP_COMPOSITE_EXTRACT => {
                assert_eq!(a.len(), 4, "nested composite extract");
                let src = v(&a[2]);
                let r = src.get(a[3] as usize).copied().unwrap_or_else(|| panic!("extract {} of {}", a[3], src.len()));
                vec![r]
            }
            OP_COMPOSITE_INSERT => {
                assert_eq!(a.len(), 5, "nested composite insert");
                let mut r = v(&a[3]).to_vec();
                r[a[4] as usize] = s(&a[2]);
                r
            }
            OP_COMPOSITE_CONSTRUCT => a[2..].iter().flat_map(|id| v(id).iter().copied()).collect(),
            OP_VECTOR_EXTRACT_DYNAMIC => {
                let src = v(&a[2]);
                let i = s(&a[3]);
                let r = match src.get(i.bits as usize) {
                    Some(&c) if !i.undefined() => c,
                    _ => Value::new(0, true),
                };
                vec![r]
            }
            OP_VECTOR_SHUFFLE => {
                let (x, y) = (v(&a[2]), v(&a[3]));
                let both: Vec<Value> = x.iter().chain(y.iter()).copied().collect();
                a[4..].iter().map(|&k| both.get(k as usize).copied().unwrap_or(Value::new(0, true))).collect()
            }
            OP_BITWISE_AND => v(&a[2])
                .iter()
                .zip(v(&a[3]))
                .map(|(p, q)| Value {
                    bits: p.bits & q.bits,
                    unknown_bits: (p.unknown_bits & (q.bits | q.unknown_bits)) | (q.unknown_bits & p.bits),
                })
                .collect(),
            OP_I_ADD | OP_I_SUB | OP_I_MUL | OP_BITWISE_OR | OP_BITWISE_XOR | OP_U_DIV | OP_U_MOD => {
                map2(&a[2], &a[3], &|x, y| match op {
                    OP_I_ADD => Some(x.wrapping_add(y)),
                    OP_I_SUB => Some(x.wrapping_sub(y)),
                    OP_I_MUL => Some(x.wrapping_mul(y)),
                    OP_BITWISE_OR => Some(x | y),
                    OP_BITWISE_XOR => Some(x ^ y),
                    OP_U_DIV | OP_U_MOD if !portable && y == 0 => panic!("division by zero"),
                    OP_U_DIV => x.checked_div(y),
                    _ => x.checked_rem(y),
                })
            }
            OP_U_MUL_EXTENDED => {
                let (x, y) = (s(&a[2]), s(&a[3]));
                let prod = u64::from(x.bits as u32) * u64::from(y.bits as u32);
                let undefined = x.undefined() || y.undefined();
                vec![Value::new(prod & 0xFFFF_FFFF, undefined), Value::new(prod >> 32, undefined)]
            }
            OP_S_MUL_EXTENDED => {
                let (x, y) = (s(&a[2]), s(&a[3]));
                let w = rw(ty_of[&a[2]]);
                let prod = i128::from(sext(x.bits, w)) * i128::from(sext(y.bits, w));
                let undefined = x.undefined() || y.undefined();
                vec![Value::new(prod as u64 & mask(w), undefined), Value::new((prod >> w) as u64 & mask(w), undefined)]
            }
            OP_I_ADD_CARRY | OP_I_SUB_BORROW => {
                let (x, y) = (s(&a[2]), s(&a[3]));
                let (lo, flag) = if op == OP_I_ADD_CARRY {
                    (x.bits as u32).overflowing_add(y.bits as u32)
                } else {
                    (x.bits as u32).overflowing_sub(y.bits as u32)
                };
                let undefined = x.undefined() || y.undefined();
                vec![Value::new(u64::from(lo), undefined), Value::new(u64::from(flag), undefined)]
            }
            OP_NOT => map1(&a[2], &|x| Some(!x)),
            OP_S_NEGATE => map1(&a[2], &|x| Some(x.wrapping_neg())),
            OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC | OP_SHIFT_LEFT_LOGICAL => {
                let w = rw(a[0]);
                map2(&a[2], &a[3], &|x, n| {
                    assert!(portable || n < u64::from(w), "shift by {n} of a {w}-bit value");
                    (n < u64::from(w)).then(|| match op {
                        OP_SHIFT_RIGHT_LOGICAL => x >> n,
                        OP_SHIFT_RIGHT_ARITHMETIC => (sext(x, w) >> n) as u64,
                        _ => x << n,
                    })
                })
            }
            OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT => {
                let w = rw(a[0]);
                let (off, n) = (s(&a[3]), s(&a[4]));
                let fits = off.bits + n.bits <= u64::from(w);
                let r = map1(&a[2], &|x| {
                    fits.then(|| {
                        let field = if n.bits == 0 { 0 } else { (x >> off.bits) & mask(n.bits as u32) };
                        if op == OP_BITFIELD_S_EXTRACT && n.bits > 0 {
                            sext(field, n.bits as u32) as u64
                        } else {
                            field
                        }
                    })
                });
                r.into_iter().map(|c| c.taint(off.undefined() || n.undefined())).collect()
            }
            OP_BITFIELD_INSERT => {
                let w = rw(a[0]);
                let (off, n) = (s(&a[4]), s(&a[5]));
                let fits = off.bits + n.bits <= u64::from(w);
                let field = mask(n.bits as u32) << off.bits.min(63);
                let r =
                    map2(&a[2], &a[3], &|base, ins| fits.then(|| base & !field | (ins << off.bits.min(63)) & field));
                r.into_iter().map(|c| c.taint(off.undefined() || n.undefined())).collect()
            }
            OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_U_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_LESS_THAN
            | OP_S_LESS_THAN_EQUAL
            | OP_S_GREATER_THAN
            | OP_S_GREATER_THAN_EQUAL
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL => {
                let w = rw(ty_of[&a[2]]);
                let r = map2(&a[2], &a[3], &|x, y| {
                    let (p, q) = (sext(x, w), sext(y, w));
                    Some(u64::from(match op {
                        OP_I_EQUAL | OP_LOGICAL_EQUAL => x == y,
                        OP_I_NOT_EQUAL | OP_LOGICAL_NOT_EQUAL => x != y,
                        OP_U_LESS_THAN => x < y,
                        OP_U_LESS_THAN_EQUAL => x <= y,
                        OP_U_GREATER_THAN => x > y,
                        OP_U_GREATER_THAN_EQUAL => x >= y,
                        OP_S_LESS_THAN => p < q,
                        OP_S_LESS_THAN_EQUAL => p <= q,
                        OP_S_GREATER_THAN => p > q,
                        OP_S_GREATER_THAN_EQUAL => p >= q,
                        OP_LOGICAL_AND => x != 0 && y != 0,
                        _ => x != 0 || y != 0,
                    }))
                });
                // A defined false decides an And, a defined true an Or, whatever the other side is.
                let decides = |c: &Value| !c.undefined() && (c.bits == 0) == (op == OP_LOGICAL_AND);
                if matches!(op, OP_LOGICAL_AND | OP_LOGICAL_OR) {
                    r.into_iter()
                        .zip(v(&a[2]).iter().zip(v(&a[3])))
                        .map(|(c, (p, q))| {
                            if decides(p) || decides(q) { Value::new(u64::from(op == OP_LOGICAL_OR), false) } else { c }
                        })
                        .collect()
                } else {
                    r
                }
            }
            OP_LOGICAL_NOT => map1(&a[2], &|x| Some(u64::from(x == 0))),
            OP_SELECT => {
                let (cond, yes, no) = (v(&a[2]), v(&a[3]), v(&a[4]));
                assert!(cond.len() == 1 || cond.len() == yes.len());
                yes.iter()
                    .zip(no)
                    .zip(cond.iter().cycle())
                    .map(|((&t, &f), &c)| (if c.bits != 0 { t } else { f }).taint(c.undefined()))
                    .collect()
            }
            OP_CONVERT_U_TO_F | OP_CONVERT_S_TO_F => {
                let (to, from) = (rw(a[0]), rw(ty_of[&a[2]]));
                v(&a[2])
                    .iter()
                    .copied()
                    .map(|c| {
                        let bits = match (op == OP_CONVERT_U_TO_F, to) {
                            (true, 32) => u64::from((c.bits as f32).to_bits()),
                            (false, 32) => u64::from((sext(c.bits, from) as f32).to_bits()),
                            (true, 64) => (c.bits as f64).to_bits(),
                            (false, 64) => (sext(c.bits, from) as f64).to_bits(),
                            (true, 16) => float_to_width(c.bits as f64, 16, false).expect("an integer is no NaN"),
                            (false, 16) => {
                                float_to_width(sext(c.bits, from) as f64, 16, false).expect("an integer is no NaN")
                            }
                            _ => panic!("no conversion of an integer to a {to}-bit float"),
                        };
                        Value::new(bits, c.undefined())
                    })
                    .collect()
            }
            OP_CONVERT_F_TO_U | OP_CONVERT_F_TO_S => {
                assert_eq!(rw(ty_of[&a[2]]), 32, "only f32 conversions are modelled");
                let w = rw(a[0]);
                v(&a[2])
                    .iter()
                    .copied()
                    .map(|c| {
                        // Toward zero; a NaN or a value the type cannot hold is undefined.
                        let t = f32_of(c).map(|f| f64::from(f.trunc()));
                        let bits = t.and_then(|t| {
                            let (lo, hi) = if op == OP_CONVERT_F_TO_U {
                                (0.0, mask(w) as f64)
                            } else {
                                (-(2f64.powi(w as i32 - 1)), 2f64.powi(w as i32 - 1) - 1.0)
                            };
                            (t >= lo && t <= hi).then(|| (t as i64) as u64 & mask(w))
                        });
                        Value::new(bits.unwrap_or(0), bits.is_none())
                    })
                    .collect()
            }
            OP_F_NEGATE => {
                let w = rw(a[0]);
                assert!(matches!(w, 16 | 32 | 64), "only f16, f32 and f64 negation is modelled");
                // A NaN's sign and payload are the host's: NVIDIA gives its canonical NaN.
                let nan = |b: u64| match w {
                    64 => b & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000,
                    32 => b & 0x7fff_ffff > 0x7f80_0000,
                    _ => b & 0x7fff > 0x7c00,
                };
                v(&a[2])
                    .iter()
                    .map(|c| Value { bits: c.bits ^ 1 << (w - 1), ..*c }.taint(portable && nan(c.bits)))
                    .collect()
            }
            OP_F_ADD | OP_F_SUB | OP_F_MUL if rw(a[0]) == 16 => {
                let toward_zero = rtz_widths.contains(&16);
                let half = |c: Value| {
                    half_to_f32_exact(c.bits as u16).filter(|_| !c.undefined()).map(|b| f64::from(f32::from_bits(b)))
                };
                v(&a[2])
                    .iter()
                    .zip(v(&a[3]))
                    .map(|(&p, &q)| {
                        half(p)
                            .zip(half(q))
                            .and_then(|(p, q)| float_to_width(double_arithmetic(op, p, q, false), 16, toward_zero))
                            .map_or(Value::new(0x7e00, true), |b| Value::new(b, false))
                    })
                    .collect()
            }
            OP_F_ADD | OP_F_SUB | OP_F_MUL if rw(a[0]) == 64 => {
                let toward_zero = rtz_widths.contains(&64);
                v(&a[2])
                    .iter()
                    .zip(v(&a[3]))
                    .map(|(&pl, &ql)| match (f64_of(pl), f64_of(ql)) {
                        (Some(p), Some(q)) => f64_out(double_arithmetic(op, p, q, toward_zero)),
                        _ => Value::new(0, true),
                    })
                    .collect()
            }
            OP_F_CONVERT => {
                let (to, from) = (rw(a[0]), rw(ty_of[&a[2]]));
                let toward_zero = rtz_results.contains(&a[1]) || rtz_widths.contains(&to);
                v(&a[2])
                    .iter()
                    .map(|&c| match (from, to) {
                        // A NaN's sign and payload are the host's in every direction.
                        _ if (from == 32 && f32_of(c).is_some_and(f32::is_nan))
                            || (from == 64 && f64_of(c).is_some_and(f64::is_nan)) =>
                        {
                            Value::new(0, true)
                        }
                        // Decorated or moded toward zero: one rounding the model can follow.
                        (32 | 64, _) if toward_zero => {
                            let bits = float_of(c, from).and_then(|x| float_to_width(x, to, true));
                            Value::new(bits.unwrap_or(0), bits.is_none())
                        }
                        (16, 32) => half_to_f32_exact(c.bits as u16)
                            .map_or(Value::new(0, true), |b| Value::new(u64::from(b), c.undefined())),
                        // An f32 no half holds rounds as the host's mode has it, taken as nearest
                        // even, which `Rounds::Host` relies on too.
                        (32, 16) => f32_of(c)
                            .and_then(|x| float_to_width(f64::from(x), 16, false))
                            .map_or(Value::new(0, true), |b| Value::new(b, false)),
                        (32, 64) => f32_of(c).map_or(Value::new(0, true), |f| f64_out(f64::from(f))),
                        (64, 32) => f64_of(c).map_or(Value::new(0, true), |f| f32_out(f as f32)),
                        other => panic!("FConvert {other:?} is not modelled"),
                    })
                    .collect()
            }
            OP_F_ADD | OP_F_SUB | OP_F_MUL | OP_F_DIV => {
                assert_eq!(rw(a[0]), 32, "only f32 arithmetic and f64 add, sub and mul are modelled");
                let (x, y) = (v(&a[2]), v(&a[3]));
                x.iter()
                    .zip(y)
                    .map(|(&pl, &ql)| match (f32_of(pl), f32_of(ql)) {
                        // Vulkan bounds `OpFDiv` to 2.5 ULP, not to the rounded quotient:
                        // hosts may multiply by a rounded reciprocal. The bits are the
                        // reciprocal multiply's, for a report, and the host may give others.
                        (Some(p), Some(q)) if op == OP_F_DIV => {
                            f32_out(p * (1.0 / q)).taint(!module.rounded_reciprocal || pl.undefined() || ql.undefined())
                        }
                        (Some(p), Some(q)) => {
                            let out = f32_out(match op {
                                OP_F_ADD => p + q,
                                OP_F_SUB => p - q,
                                _ => p * q,
                            });
                            out.taint(pl.undefined() || ql.undefined())
                        }
                        _ => Value::new(0, true),
                    })
                    .collect()
            }
            OP_IS_NAN | OP_IS_INF => map1(&a[2], &|x| {
                let f = f32::from_bits(x as u32);
                Some(u64::from(if op == OP_IS_NAN { f.is_nan() } else { f.is_infinite() }))
            }),
            OP_F_ORD_EQUAL
            | OP_F_ORD_NOT_EQUAL
            | OP_F_ORD_LESS_THAN
            | OP_F_ORD_GREATER_THAN
            | OP_F_ORD_LESS_THAN_EQUAL
            | OP_F_ORD_GREATER_THAN_EQUAL
            | OP_F_UNORD_EQUAL
            | OP_F_UNORD_NOT_EQUAL
            | OP_F_UNORD_LESS_THAN
            | OP_F_UNORD_GREATER_THAN
            | OP_F_UNORD_LESS_THAN_EQUAL
            | OP_F_UNORD_GREATER_THAN_EQUAL => {
                let (x, y) = (v(&a[2]), v(&a[3]));
                let w = rw(ty_of[&a[2]]);
                x.iter()
                    .zip(y)
                    .map(|(&p, &q)| match (float_of(p, w), float_of(q, w)) {
                        (Some(p), Some(q)) => {
                            let unordered = p.is_nan() || q.is_nan();
                            let holds = match op & !1 {
                                OP_F_ORD_EQUAL => p == q,
                                OP_F_ORD_NOT_EQUAL => p != q,
                                OP_F_ORD_LESS_THAN => p < q,
                                OP_F_ORD_GREATER_THAN => p > q,
                                OP_F_ORD_LESS_THAN_EQUAL => p <= q,
                                _ => p >= q,
                            };
                            def(u64::from(if op % 2 == 1 { unordered || holds } else { !unordered && holds }))
                        }
                        _ => Value::new(0, true),
                    })
                    .collect()
            }
            // Operands: flags, T#, S#, ... The descriptors go to `SAMPLE_TAP`; the sample reads zeros.
            OP_EXT_INST if *raw_desc == Some(a[2]) && a[3] == RADV_RAW_DESC_SAMPLE => {
                for (k, c) in v(&a[5]).iter().chain(v(&a[6])).enumerate() {
                    assert!(!c.undefined(), "undefined descriptor word {k} in RADV.raw_desc sample");
                    mem.insert(SAMPLE_TAP + 4 * k as u64, c.bits as u32);
                }
                vec![def(0); count(types, a[0])]
            }
            // A vector load's V#, vector offset, scalar offset, index and constant offset go to `TYPED_LOAD_TAP`; it reads zeros.
            OP_EXT_INST
                if *raw_desc == Some(a[2])
                    && (a[3] == RADV_RAW_DESC_BUFFER_STORE
                        || a[3] == RADV_RAW_DESC_BUFFER_LOAD && s(&a[4]).bits as u32 & RAW_DESC_FLAG_SCALAR == 0) =>
            {
                let store = a[3] == RADV_RAW_DESC_BUFFER_STORE;
                let tap = if store { TYPED_STORE_TAP } else { TYPED_LOAD_TAP };
                for (k, c) in a[5..10].iter().flat_map(&v).enumerate() {
                    assert!(!c.undefined(), "undefined descriptor or offset word {k} in RADV.raw_desc");
                    mem.insert(tap + 4 * k as u64, c.bits as u32);
                }
                if store {
                    return;
                }
                vec![def(0); count(types, a[0])]
            }
            OP_EXT_INST if *raw_desc == Some(a[2]) && a[3] == RADV_RAW_DESC_BUFFER_LOAD => {
                assert!(!s(&a[4]).undefined(), "undefined RADV.raw_desc flags");
                let desc = v(&a[5]);
                assert!(desc.iter().all(|c| !c.undefined()), "undefined descriptor in RADV.raw_desc load");
                let w0 = desc[0].bits as u32;
                let w1 = desc[1].bits as u32;
                let num_records = desc[2].bits as u32;
                let w3 = desc[3].bits as u32;
                assert_eq!((w3 >> 28) & 3, 3, "test evaluator: expected raw scalar V# OOB_SELECT 3");
                let base_va = u64::from(w0 & !3) | (u64::from(w1 & 0xFFFF) << 32);
                let voff = s(&a[6]);
                let soff = s(&a[7]);
                let base = s(&a[9]);
                assert!(
                    !voff.undefined() && !soff.undefined() && !base.undefined(),
                    "undefined offset in RADV.raw_desc load"
                );
                let off0 = u64::from((soff.bits as u32).wrapping_add(voff.bits as u32)) + u64::from(base.bits as u32);
                let n = count(types, a[0]);
                let stride = u64::from((w1 >> 16) & 0x3FFF);
                let limit = u64::from(num_records) * stride.max(1);
                (0..n as u64)
                    .map(|k| {
                        let off = off0 + 4 * k;
                        if off + 4 <= limit { read(base_va + off, 4) } else { def(0) }
                    })
                    .collect()
            }
            OP_EXT_INST if Some(a[2]) == *alu => {
                let x = s(&a[4]);
                let y = s(&a[5]);
                let (p, q) = (f32::from_bits(x.bits as u32), f32::from_bits(y.bits as u32));
                let result = match a[3] {
                    RADV_ALU_FADD_RTZ => add_toward_zero(p, q),
                    RADV_ALU_FMUL_RTZ => toward_zero(f64::from(p) * f64::from(q), 0.0),
                    other => panic!("RADV.alu {other}"),
                };
                vec![Value::new(result.to_bits().into(), x.undefined() || y.undefined())]
            }
            OP_EXT_INST => {
                assert_eq!(Some(a[2]), *glsl, "only GLSL.std.450 is modelled");
                let args: Vec<&[Value]> = a[4..].iter().map(v).collect();
                let w = rw(a[0]);
                let scalar_ty = match types[&a[0]] {
                    Ty::Vector(c, _) => c,
                    _ => a[0],
                };
                let float = matches!(types[&scalar_ty], Ty::Float(_));
                let per = |f: &dyn Fn(&[u64]) -> Option<u64>| -> Vec<Value> {
                    (0..args[0].len())
                        .map(|k| {
                            let ops: Vec<Value> = args.iter().map(|x| x[k]).collect();
                            let bits: Vec<u64> = ops.iter().map(|c| c.bits).collect();
                            let denormal = float && ops.iter().any(|&c| f32_of(c).is_none());
                            match f(&bits) {
                                Some(r) if !denormal => {
                                    let out = if float { f32_out(f32::from_bits(r as u32)) } else { def(r & mask(w)) };
                                    out.taint(ops.iter().any(|c| c.undefined()))
                                }
                                _ => Value::new(0, true),
                            }
                        })
                        .collect()
                };
                let f = |x: u64| f32::from_bits(x as u32);
                let fb = |x: f32| Some(u64::from(x.to_bits()));
                // Min, max and clamp of +0 and -0 may give either.
                let signs_tie = |a: u64, b: u64| portable && f(a) == 0.0 && f(b) == 0.0 && (a ^ b) & 0x8000_0000 != 0;
                match a[3] {
                    GLSL_F_ABS if float && w == 64 => {
                        args[0].iter().map(|&c| Value { bits: c.bits & !(1 << 63), ..c }).collect()
                    }
                    GLSL_ROUND_EVEN if float && w == 64 => args[0]
                        .iter()
                        .map(|&c| Value { bits: f64::from_bits(c.bits).round_ties_even().to_bits(), ..c })
                        .collect(),
                    _ if float && w == 64 => {
                        panic!("of f64 GLSL.std.450 arithmetic only FAbs and RoundEven are modelled")
                    }
                    GLSL_U_MIN => per(&|x| Some(x[0].min(x[1]))),
                    GLSL_FIND_U_MSB => per(&|x| Some(x[0].checked_ilog2().map_or(u64::MAX, u64::from))),
                    GLSL_FIND_I_LSB => {
                        per(&|x| Some(if x[0] == 0 { u64::MAX } else { u64::from(x[0].trailing_zeros()) }))
                    }
                    GLSL_U_MAX => per(&|x| Some(x[0].max(x[1]))),
                    GLSL_S_MIN => per(&|x| Some(sext(x[0], w).min(sext(x[1], w)) as u64)),
                    GLSL_S_MAX => per(&|x| Some(sext(x[0], w).max(sext(x[1], w)) as u64)),
                    GLSL_U_CLAMP => per(&|x| (x[1] <= x[2]).then(|| x[0].max(x[1]).min(x[2]))),
                    GLSL_S_CLAMP => per(&|x| {
                        let (v, lo, hi) = (sext(x[0], w), sext(x[1], w), sext(x[2], w));
                        (lo <= hi).then(|| v.max(lo).min(hi) as u64)
                    }),
                    GLSL_F_ABS => {
                        per(&|x| (!portable || !f(x[0]).is_nan()).then(|| u64::from(f(x[0]).abs().to_bits())))
                    }
                    GLSL_SQRT => per(&|x| fb(f(x[0]).sqrt())),
                    GLSL_FLOOR => per(&|x| fb(f(x[0]).floor())),
                    GLSL_CEIL => per(&|x| fb(f(x[0]).ceil())),
                    GLSL_FRACT => per(&|x| fb(f(x[0]) - f(x[0]).floor())),
                    GLSL_TRUNC => per(&|x| fb(f(x[0]).trunc())),
                    GLSL_ROUND_EVEN => per(&|x| fb(f(x[0]).round_ties_even())),
                    GLSL_F_MIN => per(&|x| {
                        (!f(x[0]).is_nan() && !f(x[1]).is_nan() && !signs_tie(x[0], x[1]))
                            .then(|| u64::from(f(x[0]).min(f(x[1])).to_bits()))
                    }),
                    GLSL_F_MAX => per(&|x| {
                        (!f(x[0]).is_nan() && !f(x[1]).is_nan() && !signs_tie(x[0], x[1]))
                            .then(|| u64::from(f(x[0]).max(f(x[1])).to_bits()))
                    }),
                    GLSL_F_CLAMP => per(&|x| {
                        let (v, lo, hi) = (f(x[0]), f(x[1]), f(x[2]));
                        let ties = signs_tie(x[0], x[1]) || signs_tie(u64::from(v.max(lo).to_bits()), x[2]);
                        (![v, lo, hi].iter().any(|g| g.is_nan()) && lo <= hi && !ties)
                            .then(|| u64::from(v.max(lo).min(hi).to_bits()))
                    }),
                    GLSL_FMA => per(&|x| fb(f(x[0]).mul_add(f(x[1]), f(x[2])))),
                    // The exponent is an integer, so only the significand is read as a float.
                    GLSL_LDEXP if w == 16 => args[0]
                        .iter()
                        .zip(args[1])
                        .map(|(&x, &n)| {
                            half_to_f32_exact(x.bits as u16)
                                .filter(|_| !x.undefined() && !n.undefined())
                                .and_then(|b| {
                                    float_to_width(
                                        f64::from(f32::from_bits(b)) * 2f64.powi((n.bits as i16).into()),
                                        16,
                                        false,
                                    )
                                })
                                .map_or(Value::new(0x7e00, true), |b| Value::new(b, false))
                        })
                        .collect(),
                    GLSL_LDEXP => {
                        assert_eq!(w, 32, "only f16 and f32 Ldexp are modelled");
                        args[0]
                            .iter()
                            .zip(args[1])
                            .map(|(&x, &n)| match f32_of(x) {
                                Some(xf) if !n.undefined() => {
                                    let exact = f64::from(xf) * 2f64.powi((n.bits as u32 as i32).clamp(-400, 400));
                                    f32_out(exact as f32).taint(x.undefined())
                                }
                                _ => Value::new(0, true),
                            })
                            .collect()
                    }
                    // Vulkan bounds `Log2` near 1 by an absolute error alone: the bits are the host's.
                    GLSL_LOG2 => per(&|_| None),
                    // NMin and NMax give the other operand for a NaN; NClamp is NMax then NMin.
                    GLSL_N_MIN => per(&|x| (!signs_tie(x[0], x[1])).then(|| u64::from(f(x[0]).min(f(x[1])).to_bits()))),
                    GLSL_N_MAX => per(&|x| (!signs_tie(x[0], x[1])).then(|| u64::from(f(x[0]).max(f(x[1])).to_bits()))),
                    GLSL_N_CLAMP => per(&|x| {
                        let low = f(x[0]).max(f(x[1]));
                        let ties = signs_tie(x[0], x[1]) || signs_tie(u64::from(low.to_bits()), x[2]);
                        (f(x[1]) <= f(x[2]) && !ties).then(|| u64::from(low.min(f(x[2])).to_bits()))
                    }),
                    GLSL_UNPACK_HALF_2X16 => {
                        let c = args[0][0];
                        [c.bits as u16, (c.bits >> 16) as u16]
                            .into_iter()
                            .map(|h| match half_to_f32_exact(h) {
                                Some(bits) => Value::new(u64::from(bits), c.undefined()),
                                None if portable => Value::new(0, true),
                                None => {
                                    let sign = u32::from(h & 0x8000) << 16;
                                    Value::new((f32::NAN.to_bits() | sign).into(), c.undefined())
                                }
                            })
                            .collect()
                    }
                    // Toward zero, not to nearest even: GLSL leaves the
                    // rounding to the driver, and the translation's typed half stores count on
                    // RADV's v_cvt_pkrtz_f16_f32 (`Target::rounds_halves_toward_zero`, the default).
                    GLSL_PACK_HALF_2X16 => {
                        let halves: Vec<Option<u16>> = args[0]
                            .iter()
                            .map(|&c| if c.undefined() { None } else { f32_to_half_rtz(c.bits as u32) })
                            .collect();
                        match (halves[0], halves[1]) {
                            (Some(x), Some(y)) => vec![def(u64::from(x) | u64::from(y) << 16)],
                            _ => vec![Value::new(0, true)],
                        }
                    }
                    // round(clamp(x, -1, 1) * 32767) in each half. GLSL leaves the way a tie rounds
                    // to the host.
                    GLSL_PACK_SNORM_2X16 => {
                        let snorm = |c: Value| {
                            let x = f32_of(c).filter(|x| !x.is_nan())?;
                            let scaled = x.clamp(-1.0, 1.0) * 32767.0;
                            (scaled.fract().abs() != 0.5).then(|| scaled.round() as i16 as u16)
                        };
                        match (snorm(args[0][0]), snorm(args[0][1])) {
                            (Some(x), Some(y)) => vec![def(u64::from(x) | u64::from(y) << 16)],
                            _ => vec![Value::new(0, true)],
                        }
                    }
                    other => panic!("unhandled GLSL.std.450 instruction {other} in test evaluator"),
                }
            }
            OP_PHI => a[2..]
                .as_chunks::<2>()
                .0
                .iter()
                .find(|pair| pair[1] == self.prev)
                .map(|pair| v(&pair[0]).to_vec())
                .expect("matching phi predecessor"),
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH => {
                let target = match op {
                    OP_BRANCH => a[0],
                    OP_BRANCH_CONDITIONAL => {
                        let cond = s(&a[0]);
                        assert!(!cond.undefined(), "branch on an undefined condition");
                        if cond.bits != 0 { a[1] } else { a[2] }
                    }
                    _ => {
                        let sel = s(&a[0]);
                        assert!(!sel.undefined(), "switch on an undefined selector");
                        a[2..]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .find(|pair| u64::from(pair[0]) == sel.bits)
                            .map_or(a[1], |pair| pair[1])
                    }
                };
                self.prev = self.cur;
                self.pc = labels[&target];
                return;
            }
            OP_IMAGE_READ => (0..4).map(|i| def(u64::from(mem[&i]))).collect(),
            OP_IMAGE_WRITE => {
                let image = s(&a[0]).bits;
                trace.image_writes.push(((image >> 32) as u32, image as u32));
                for (i, c) in v(&a[2]).iter().enumerate() {
                    assert!(!c.undefined());
                    mem.insert(i as u64 + 4, c.bits as u32);
                }
                return;
            }
            OP_FUNCTION_CALL => {
                let args: Vec<_> = a[3..].iter().map(|id| v(id).to_vec()).collect();
                let names = params.get(&a[2]).map_or(&[][..], Vec::as_slice);
                assert_eq!(names.len(), args.len());
                for (&param, arg) in names.iter().zip(args) {
                    vals.insert(param, arg);
                }
                self.calls.push((self.pc, self.cur, self.prev, a[1]));
                self.pc = starts[&a[2]];
                return;
            }
            OP_RETURN | OP_RETURN_VALUE => {
                match self.calls.pop() {
                    Some((pc, cur, prev, result)) => {
                        (self.pc, self.cur, self.prev) = (pc, cur, prev);
                        if op == OP_RETURN_VALUE {
                            vals.insert(result, v(&a[0]).to_vec());
                        }
                    }
                    None => self.run = Run::Done,
                }
                return;
            }
            OP_UNREACHABLE => panic!("invocation {id} reached OpUnreachable"),
            other => panic!("unhandled SPIR-V opcode {other} in test evaluator"),
        };
        if matches!(types.get(&a[0]), Some(Ty::Vector(..) | Ty::Int(_) | Ty::Float(_) | Ty::Bool)) {
            let keep = mask(rw(a[0]));
            for c in &mut data {
                c.bits &= keep;
                c.unknown_bits &= keep;
            }
        }
        vals.insert(a[1], data);
    }
}

fn double_arithmetic(op: u32, p: f64, q: f64, toward_zero: bool) -> f64 {
    let near = match op {
        OP_F_ADD => p + q,
        OP_F_SUB => p - q,
        _ => p * q,
    };
    if !toward_zero || near == 0.0 || near.is_nan() {
        return near;
    }
    if near.is_infinite() {
        return if p.is_finite() && q.is_finite() { f64::MAX.copysign(near) } else { near };
    }
    let rest = if op == OP_F_MUL {
        p.mul_add(q, -near)
    } else {
        let q = if op == OP_F_SUB { -q } else { q };
        let t = near - p;
        (p - (near - t)) + (q - t)
    };
    if rest != 0.0 && (rest < 0.0) != (near < 0.0) { f64::from_bits(near.to_bits() - 1) } else { near }
}

/// The double `x` as a float `width` bits wide, rounded to nearest even or toward zero, in bits;
/// `None` for a NaN, whose payload the host picks, or a single or double denormal, which the host
/// may flush. Half denormals stay, as in `half_to_f32_exact`.
fn float_to_width(x: f64, width: u32, toward_zero: bool) -> Option<u64> {
    if x.is_nan() {
        return None;
    }
    match width {
        64 => {
            let bits = x.to_bits();
            (bits & 0x7ff0_0000_0000_0000 != 0 || bits << 1 == 0).then_some(bits)
        }
        32 => {
            let mut r = x as f32;
            if toward_zero && f64::from(r).abs() > x.abs() {
                r = f32::from_bits(r.to_bits() - 1);
            }
            let bits = r.to_bits();
            (bits & 0x7f80_0000 != 0 || bits << 1 == 0).then_some(u64::from(bits))
        }
        16 => {
            let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
            let a = x.abs();
            if a.is_infinite() {
                return Some(sign | 0x7c00);
            }
            // In units of the half's last place: 2^-24 below the normals, 2^(e - 10) in [2^e, 2^(e + 1)).
            let e = ((a.to_bits() >> 52) as i32 - 1023).max(-14);
            let units = a * 2f64.powi(10 - e);
            let units = if toward_zero { units.trunc() } else { units.round_ties_even() };
            let bits = ((e + 15) as u64) * 1024 + units as u64 - 1024;
            Some(
                sign | if bits < 0x7c00 {
                    bits
                } else if toward_zero {
                    0x7bff
                } else {
                    0x7c00
                },
            )
        }
        _ => panic!("no {width}-bit float"),
    }
}

fn half_to_f32_exact(h: u16) -> Option<u32> {
    let sign = u32::from(h & 0x8000) << 16;
    let (e, m) = (u32::from(h >> 10 & 0x1f), u32::from(h & 0x3ff));
    match e {
        0x1f if m != 0 => None,
        0x1f => Some(sign | 0x7f80_0000),
        0 => Some(sign | (m as f32 * 2f32.powi(-24)).to_bits()),
        _ => Some(sign | (e + 112) << 23 | m << 13),
    }
}

/// An f32 narrowed to a half toward zero, as the AMD host's `packHalf2x16` (`v_cvt_pkrtz_f16_f32`)
/// does, which `Target::rounds_halves_toward_zero` (the default) assumes. A finite value
/// past the largest half gives the largest half; `None` for a NaN, which that host may quiet.
fn f32_to_half_rtz(bits: u32) -> Option<u16> {
    let sign = (bits >> 16) as u16 & 0x8000;
    let abs = bits & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return None;
    }
    if abs == 0x7f80_0000 {
        return Some(sign | 0x7c00);
    }
    if abs >> 23 == 0 {
        return Some(sign);
    }
    let e = (abs >> 23) as i32 - 127;
    let m = abs & 0x7f_ffff | 0x80_0000;
    Some(
        sign | match e {
            16.. => 0x7bff,
            -14..=15 => ((e + 15) as u16) << 10 | ((m & 0x7f_ffff) >> 13) as u16,
            _ => {
                let shift = (-e - 1) as u32;
                if shift >= 32 { 0 } else { (m >> shift) as u16 }
            }
        },
    )
}

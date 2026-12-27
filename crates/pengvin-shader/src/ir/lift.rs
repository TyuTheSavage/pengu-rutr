use std::collections::{BTreeSet, HashMap};

use super::ops::*;
use super::{Code, Module, nir, numbered};

pub const SET: &str = "PengVIn.module";
const TITLE_ALU: &str = "RADV.alu";

const TYPE_FORWARD_POINTER: u32 = 39;
const EXECUTION_MODE_ID: u32 = 331;
const LOCAL_SIZE_ID: u32 = 38;
const IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const F_REM: u32 = 140;
const F_MOD: u32 = 141;
const MATRIX_TIMES_SCALAR: u32 = 143;
const VECTOR_TIMES_MATRIX: u32 = 144;
const MATRIX_TIMES_VECTOR: u32 = 145;
const DOT: u32 = 148;
const ANY: u32 = 154;
const ALL: u32 = 155;
const COPY_LOGICAL: u32 = 400;

const F_SIGN: u32 = 6;
const RADIANS: u32 = 11;
const POW: u32 = 26;
const EXP: u32 = 27;
const LOG: u32 = 28;
const F_MIX: u32 = 46;
const UNPACK_UNORM_4X8: u32 = 64;
const STEP: u32 = 48;
const LENGTH: u32 = 66;
const DISTANCE: u32 = 67;
const CROSS: u32 = 68;
const NORMALIZE: u32 = 69;

const ONE: u32 = 1.0f32.to_bits();

pub struct Lifted {
    pub words: Vec<u32>,
    /// The word of each specialization constant, by its number.
    pub specialized: Vec<(u32, usize)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Set {
    Glsl,
    Ours,
    Alu,
    Nothing,
}

struct Reader {
    module: Module,
    sets: HashMap<u32, Set>,
    vectors: HashMap<u32, (u32, u32)>,
    columns: HashMap<u32, u32>,
    composites: HashMap<(u32, u32), u32>,
    typed: Vec<u32>,
    constants: HashMap<u32, u32>,
    splats: HashMap<u32, u32>,
    pushed: HashMap<(u32, u32), u32>,
    flags: BTreeSet<u32>,
    exact: BTreeSet<u32>,
    bools: Vec<u32>,
    specialized: Vec<(u32, u32)>,
}

fn text(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

impl Reader {
    fn push(&mut self, op: u32, ty: u32, args: &[u32], like: u32) -> u32 {
        let id = self.module.fresh();
        self.typed.push(ty);
        if self.exact.contains(&like) {
            self.exact.insert(id);
            self.module.annotations.push(OP_DECORATE, 0, 0, &[id, DEC_NO_CONTRACTION]);
        }
        self.module.functions.push(op, ty, id, args);
        id
    }

    fn end(&mut self, op: u32, ty: u32, id: u32, args: &[u32]) {
        self.module.functions.push(op, ty, id, args);
    }

    fn scalar_of(&self, ty: u32) -> (u32, u32) {
        self.vectors.get(&ty).copied().unwrap_or((ty, 1))
    }

    fn part(&mut self, value: u32, k: u32, n: u32) -> u32 {
        if n == 1 {
            return value;
        }
        let of = self.scalar_of(self.typed[value as usize]).0;
        self.push(OP_COMPOSITE_EXTRACT, of, &[value, k], 0)
    }

    fn spread(&mut self, value: u32, ty: u32) -> u32 {
        let (_, n) = self.scalar_of(ty);
        if n == 1 || self.scalar_of(self.typed[value as usize]).1 == n {
            return value;
        }
        self.push(OP_COMPOSITE_CONSTRUCT, ty, &vec![value; n as usize], 0)
    }

    fn number(&mut self, ty: u32, bits: u32) -> u32 {
        if let Some(&id) = self.pushed.get(&(ty, bits)) {
            return id;
        }
        let id = self.module.fresh();
        self.typed.push(ty);
        self.module.decls.push(OP_CONSTANT, ty, id, &[bits]);
        self.constants.insert(id, bits);
        self.pushed.insert((ty, bits), id);
        id
    }

    fn all_of(&mut self, ty: u32, bits: u32) -> u32 {
        let (of, _) = self.scalar_of(ty);
        let one = self.number(of, bits);
        self.spread(one, ty)
    }

    fn all_are(&self, id: u32, bits: u32) -> bool {
        self.constants.get(&id).or_else(|| self.splats.get(&id)) == Some(&bits)
    }

    /// An instruction the card has for one value only, on every part of a vector.
    fn each(&mut self, op: u32, ty: u32, id: u32, of: u32) {
        let (one, n) = self.scalar_of(ty);
        if n == 1 {
            return self.end(op, ty, id, &[of]);
        }
        let parts: Vec<u32> = (0..n)
            .map(|k| {
                let part = self.part(of, k, n);
                self.push(op, one, &[part], id)
            })
            .collect();
        self.end(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
    }

    fn dot(&mut self, a: u32, b: u32, ty: u32, like: u32) -> u32 {
        let (_, n) = self.scalar_of(self.typed[a as usize]);
        let mut sum = 0;
        for k in 0..n {
            let (x, y) = (self.part(a, k, n), self.part(b, k, n));
            sum = if k == 0 { self.push(OP_F_MUL, ty, &[x, y], like) } else { self.push(OP_GLSL + GLSL_FMA, ty, &[x, y, sum], like) };
        }
        sum
    }

    fn glsl(&mut self, n: u32, ty: u32, id: u32, args: &[u32]) -> Result<(), String> {
        match (n, args) {
            (GLSL_F_CLAMP | GLSL_N_CLAMP, &[x, low, high]) if self.all_are(low, 0) && self.all_are(high, ONE) => {
                self.each(numbered::FSAT, ty, id, x);
            }
            (F_MIX, &[x, y, a]) => {
                let one = self.all_of(ty, 1.0f32.to_bits());
                let rest = self.push(OP_F_SUB, ty, &[one, a], id);
                let low = self.push(OP_F_MUL, ty, &[x, rest], id);
                self.end(OP_GLSL + GLSL_FMA, ty, id, &[y, a, low]);
            }
            (POW, &[x, y]) => {
                let log = self.push(OP_GLSL + GLSL_LOG2, ty, &[x], id);
                let power = self.push(OP_F_MUL, ty, &[log, y], id);
                self.end(OP_GLSL + GLSL_EXP2, ty, id, &[power]);
            }
            (EXP, &[x]) => {
                let scale = self.all_of(ty, std::f32::consts::LOG2_E.to_bits());
                let x = self.push(OP_F_MUL, ty, &[x, scale], id);
                self.end(OP_GLSL + GLSL_EXP2, ty, id, &[x]);
            }
            (LOG, &[x]) => {
                let scale = self.all_of(ty, std::f32::consts::LN_2.to_bits());
                let x = self.push(OP_GLSL + GLSL_LOG2, ty, &[x], id);
                self.end(OP_F_MUL, ty, id, &[x, scale]);
            }
            (RADIANS, &[x]) => {
                let scale = self.all_of(ty, (std::f32::consts::PI / 180.0).to_bits());
                self.end(OP_F_MUL, ty, id, &[x, scale]);
            }
            (44, &[x, low, high]) => {
                let x = self.push(OP_GLSL + GLSL_U_MAX, ty, &[x, low], 0);
                self.end(OP_GLSL + GLSL_U_MIN, ty, id, &[x, high]);
            }
            (STEP, &[edge, x]) => {
                let b = self.bool_like(ty);
                let below = self.push(OP_F_ORD_LESS_THAN, b, &[x, edge], 0);
                let (zero, one) = (self.all_of(ty, 0), self.all_of(ty, 1.0f32.to_bits()));
                self.end(OP_SELECT, ty, id, &[below, zero, one]);
            }
            (F_SIGN, &[x]) => {
                let b = self.bool_like(ty);
                let zero = self.all_of(ty, 0);
                let above = self.push(OP_F_ORD_GREATER_THAN, b, &[x, zero], 0);
                let below = self.push(OP_F_ORD_LESS_THAN, b, &[x, zero], 0);
                let (one, less) = (self.all_of(ty, 1.0f32.to_bits()), self.all_of(ty, (-1.0f32).to_bits()));
                let low = self.push(OP_SELECT, ty, &[below, less, zero], 0);
                self.end(OP_SELECT, ty, id, &[above, one, low]);
            }
            (LENGTH, &[x]) => {
                let sum = self.dot(x, x, ty, id);
                self.end(OP_GLSL + GLSL_SQRT, ty, id, &[sum]);
            }
            (DISTANCE, &[x, y]) => {
                let wide = self.typed[x as usize];
                let way = self.push(OP_F_SUB, wide, &[x, y], id);
                let sum = self.dot(way, way, ty, id);
                self.end(OP_GLSL + GLSL_SQRT, ty, id, &[sum]);
            }
            (NORMALIZE, &[x]) => {
                let of = self.scalar_of(ty).0;
                let sum = self.dot(x, x, of, id);
                let scale = self.push(OP_GLSL + GLSL_INVERSE_SQRT, of, &[sum], id);
                let scale = self.spread(scale, ty);
                self.end(OP_F_MUL, ty, id, &[x, scale]);
            }
            (UNPACK_UNORM_4X8, &[x]) => {
                let (of, word) = (self.scalar_of(ty).0, self.typed[x as usize]);
                let eight = self.number(word, 8);
                // One 255th in two parts, so every byte comes out as near to its share as a float can be.
                let (most, rest) = (self.number(of, 0x3b80_8080), self.number(of, 0x2f80_8081));
                let parts = [0, 8, 16, 24].map(|at| {
                    let at = self.number(word, at);
                    let byte = self.push(OP_BITFIELD_U_EXTRACT, word, &[x, at, eight], 0);
                    let byte = self.push(OP_CONVERT_U_TO_F, of, &[byte], id);
                    let share = self.push(OP_F_MUL, of, &[byte, most], id);
                    self.push(OP_GLSL + GLSL_FMA, of, &[byte, rest, share], id)
                });
                self.end(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
            }
            (CROSS, &[x, y]) => {
                let of = self.scalar_of(ty).0;
                let a = [0, 1, 2].map(|k| self.part(x, k, 3));
                let b = [0, 1, 2].map(|k| self.part(y, k, 3));
                let parts = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| {
                    let right = self.push(OP_F_MUL, of, &[a[j], b[i]], id);
                    let right = self.push(OP_F_NEGATE, of, &[right], id);
                    self.push(OP_GLSL + GLSL_FMA, of, &[a[i], b[j], right], id)
                });
                self.end(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
            }
            _ => self.end(OP_GLSL + n, ty, id, args),
        }
        Ok(())
    }

    fn bool_like(&mut self, ty: u32) -> u32 {
        let n = self.scalar_of(ty).1;
        self.bools.resize(4, 0);
        for k in [1, n] {
            if self.bools[k as usize - 1] == 0 {
                let id = self.module.fresh();
                self.typed.push(0);
                if k == 1 {
                    self.module.decls.push(OP_TYPE_BOOL, 0, id, &[]);
                } else {
                    self.module.decls.push(OP_TYPE_VECTOR, 0, id, &[self.bools[0], k]);
                    self.vectors.insert(id, (self.bools[0], k));
                }
                self.bools[k as usize - 1] = id;
            }
        }
        self.bools[n as usize - 1]
    }

    fn ours(&mut self, n: u32, ty: u32, id: u32, args: &[u32], void: bool) -> Result<(), String> {
        let op = numbered::FIRST + n;
        let mut args = args.to_vec();
        if let Some((moving, fixed)) = numbered::offset(op)
            && let (Some(&more), Some(&base)) = (args.get(fixed), args.get(moving))
            && !self.constants.contains_key(&more)
        {
            let word = self.typed[more as usize];
            args[moving] = if self.constants.get(&base) == Some(&0) { more } else { self.push(OP_I_ADD, word, &[base, more], 0) };
            args[fixed] = self.number(word, 0);
        }
        for k in numbered::numbers(op) {
            if let Some(slot) = args.get_mut(k) {
                *slot = *self.constants.get(slot).ok_or_else(|| format!("argument {k} of {op:#x} is no constant"))?;
            }
        }
        for (k, takes) in numbered::takes(op, &args)?.into_iter().enumerate() {
            let arg = *args.get(k).ok_or_else(|| format!("{op:#x} with {} arguments", args.len()))?;
            let none = match takes {
                numbered::Takes::WordOrNone => self.constants.get(&arg) == Some(&0),
                numbered::Takes::FlagOrNone => self.flags.contains(&arg),
                _ => false,
            };
            if none {
                args[k] = numbered::NONE;
            }
        }
        if void { self.module.functions.push(op, 0, 0, &args) } else { self.end(op, ty, id, &args) }
        Ok(())
    }

    fn instruction(&mut self, op: u32, ty: u32, id: u32, args: &[u32]) -> Result<(), String> {
        match (op, args) {
            (OP_EXT_INST, &[set, n, ref rest @ ..]) => match self.sets.get(&set).copied() {
                Some(Set::Glsl) => return self.glsl(n, ty, id, rest),
                Some(Set::Ours) => {
                    let void = !self.gives(ty);
                    return self.ours(n, ty, id, rest, void);
                }
                Some(Set::Alu) => {
                    let to = match n {
                        1 | 2 => OP_SIN_TURNS + n - 1,
                        7 => OP_CONVERT_F_TO_S,
                        8 => OP_CONVERT_F_TO_U,
                        _ => return Err(format!("{TITLE_ALU} {n}")),
                    };
                    self.end(to, ty, id, rest);
                }
                _ => return Err("an instruction of a set that was not imported".into()),
            },
            (OP_VECTOR_TIMES_SCALAR, &[vector, scalar]) => {
                let scalar = self.spread(scalar, ty);
                self.end(OP_F_MUL, ty, id, &[vector, scalar]);
            }
            (DOT, &[a, b]) => {
                let (_, n) = self.scalar_of(self.typed[a as usize]);
                let (x, y) = (self.part(a, 0, n), self.part(b, 0, n));
                let mut sum = self.push(OP_F_MUL, ty, &[x, y], id);
                for k in 1..n {
                    let (x, y) = (self.part(a, k, n), self.part(b, k, n));
                    if k + 1 == n {
                        self.end(OP_GLSL + GLSL_FMA, ty, id, &[x, y, sum]);
                    } else {
                        sum = self.push(OP_GLSL + GLSL_FMA, ty, &[x, y, sum], id);
                    }
                }
            }
            (F_MOD | F_REM, &[a, b]) => {
                let whole = self.push(OP_F_DIV, ty, &[a, b], id);
                let whole = self.push(OP_GLSL + if op == F_MOD { GLSL_FLOOR } else { GLSL_TRUNC }, ty, &[whole], id);
                let back = self.push(OP_F_MUL, ty, &[whole, b], id);
                self.end(OP_F_SUB, ty, id, &[a, back]);
            }
            (MATRIX_TIMES_VECTOR, &[matrix, vector]) => {
                let of = self.columns[&self.typed[matrix as usize]];
                let (one, n) = self.scalar_of(self.typed[vector as usize]);
                let mut sum = 0;
                for k in 0..n {
                    let column = self.push(OP_COMPOSITE_EXTRACT, of, &[matrix, k], 0);
                    let by = self.push(OP_COMPOSITE_EXTRACT, one, &[vector, k], 0);
                    let by = self.spread(by, of);
                    if k == 0 {
                        sum = self.push(OP_F_MUL, ty, &[column, by], id);
                    } else if k + 1 == n {
                        self.end(OP_GLSL + GLSL_FMA, ty, id, &[column, by, sum]);
                    } else {
                        sum = self.push(OP_GLSL + GLSL_FMA, ty, &[column, by, sum], id);
                    }
                }
            }
            (OP_F_DIV, &[a, b]) if self.all_are(a, ONE) => self.each(numbered::FRCP, ty, id, b),
            (VECTOR_TIMES_MATRIX, &[vector, matrix]) => {
                let of = self.columns[&self.typed[matrix as usize]];
                let (one, n) = self.scalar_of(ty);
                let parts: Vec<u32> = (0..n)
                    .map(|k| {
                        let column = self.push(OP_COMPOSITE_EXTRACT, of, &[matrix, k], 0);
                        self.dot(vector, column, one, id)
                    })
                    .collect();
                self.end(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
            }
            (MATRIX_TIMES_SCALAR, _) => return Err("a matrix scaled whole".into()),
            (ANY | ALL, &[flags]) => {
                let (_, n) = self.scalar_of(self.typed[flags as usize]);
                let join = if op == ANY { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
                let mut held = self.part(flags, 0, n);
                for k in 1..n {
                    let next = self.part(flags, k, n);
                    if k + 1 == n {
                        self.end(join, ty, id, &[held, next]);
                    } else {
                        held = self.push(join, ty, &[held, next], 0);
                    }
                }
            }
            (OP_SELECT, &[which, yes, no]) if self.scalar_of(ty).1 > 1 && self.scalar_of(self.typed[which as usize]).1 == 1 => {
                let wide = self.bool_like(ty);
                let which = self.spread(which, wide);
                self.end(OP_SELECT, ty, id, &[which, yes, no]);
            }
            (OP_COMPOSITE_INSERT, &[part, into, ref path @ .., last]) if !path.is_empty() => {
                let mut holders = vec![(into, ty)];
                for &k in path {
                    let (holder, held) = *holders.last().unwrap();
                    let of = *self.composites.get(&(held, k)).or_else(|| self.columns.get(&held)).ok_or("an insert into no composite")?;
                    let inner = self.push(OP_COMPOSITE_EXTRACT, of, &[holder, k], 0);
                    holders.push((inner, of));
                }
                let (holder, held) = holders.pop().unwrap();
                let mut value = self.push(OP_COMPOSITE_INSERT, held, &[part, holder, last], 0);
                for (depth, &k) in path.iter().enumerate().rev() {
                    let (holder, held) = holders[depth];
                    if depth == 0 {
                        self.end(OP_COMPOSITE_INSERT, ty, id, &[value, holder, k]);
                    } else {
                        value = self.push(OP_COMPOSITE_INSERT, held, &[value, holder, k], 0);
                    }
                }
            }
            (IN_BOUNDS_ACCESS_CHAIN, _) => self.end(OP_ACCESS_CHAIN, ty, id, args),
            (COPY_LOGICAL, _) => self.end(OP_COPY_OBJECT, ty, id, args),
            _ => self.end(op, ty, id, args),
        }
        Ok(())
    }

    fn gives(&self, ty: u32) -> bool {
        self.module.decls.insts.iter().all(|inst| inst.id != ty || inst.op != OP_TYPE_VOID)
    }

    fn declared(&mut self, op: u32, ty: u32, id: u32, args: &[u32]) {
        match (op, args) {
            (OP_TYPE_BOOL, _) => {
                self.bools.resize(4, 0);
                self.bools[0] = id;
            }
            (OP_TYPE_VECTOR, &[of, n]) => {
                self.vectors.insert(id, (of, n));
                if self.bools.first() == Some(&of) {
                    self.bools[n as usize - 1] = id;
                }
            }
            (OP_TYPE_MATRIX, &[of, _]) => {
                self.columns.insert(id, of);
            }
            (OP_TYPE_ARRAY, &[of, _]) => {
                self.columns.insert(id, of);
            }
            (OP_TYPE_STRUCT, members) => {
                for (k, &member) in members.iter().enumerate() {
                    self.composites.insert((id, k as u32), member);
                }
            }
            (OP_CONSTANT, &[value]) => {
                self.constants.insert(id, value);
                self.pushed.entry((ty, value)).or_insert(id);
            }
            (OP_CONSTANT_COMPOSITE, &[first, ref rest @ ..]) if rest.iter().all(|&part| part == first) => {
                if let Some(&bits) = self.constants.get(&first) {
                    self.splats.insert(id, bits);
                }
            }
            (OP_CONSTANT_TRUE, _) => {
                self.flags.insert(id);
            }
            _ => {}
        }
    }
}

const fn untyped(op: u32) -> bool {
    matches!(
        op,
        OP_STORE | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_BRANCH | OP_BRANCH_CONDITIONAL
            | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_FUNCTION_END | OP_DEMOTE_TO_HELPER_INVOCATION
            | OP_EMIT_VERTEX | OP_END_PRIMITIVE | OP_SET_MESH_OUTPUTS_EXT | OP_EMIT_MESH_TASKS_EXT | OP_RAY_QUERY_INITIALIZE_KHR
            | OP_RAY_QUERY_TERMINATE_KHR | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
    )
}

/// A module of the kind NVK reads, from SPIR-V whose instructions of [`SET`] are the ones of [`numbered`], by their
/// number after the first.
pub fn lift(words: &[u32]) -> Result<Lifted, String> {
    let &[SPIRV_MAGIC, _, _, bound, _, ref body @ ..] = words else { return Err("no SPIR-V module".into()) };
    let mut r = Reader {
        module: Module {
            bound,
            glsl: 0,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            vulkan_memory_model: false,
            model: 0,
            entry: 0,
            entry_name: String::new(),
            interface: Vec::new(),
            modes: Code::default(),
            names: Code::default(),
            annotations: Code::default(),
            decls: Code::default(),
            functions: Code::default(),
            paired_waves: false,
        },
        sets: HashMap::new(),
        vectors: HashMap::new(),
        columns: HashMap::new(),
        composites: HashMap::new(),
        typed: vec![0; bound as usize],
        constants: HashMap::new(),
        splats: HashMap::new(),
        pushed: HashMap::new(),
        flags: BTreeSet::new(),
        exact: BTreeSet::new(),
        bools: Vec::new(),
        specialized: Vec::new(),
    };
    let mut size = None;
    let mut rest = body;
    let mut inside = false;
    while let Some(&head) = rest.first() {
        let (op, len) = (head & 0xffff, (head >> 16) as usize);
        let args = rest.get(1..len).ok_or("an instruction cut short")?;
        rest = &rest[len..];
        match op {
            OP_CAPABILITY => {
                r.module.capabilities.insert(args[0]);
            }
            OP_EXTENSION | OP_MEMORY_MODEL | 2..=8 | 317 | 330 | TYPE_FORWARD_POINTER => {}
            EXECUTION_MODE_ID => {
                if let &[_, LOCAL_SIZE_ID, x, y, z] = args {
                    size = Some([x, y, z]);
                }
            }
            OP_EXT_INST_IMPORT => {
                let set = match text(&args[1..]).as_str() {
                    "GLSL.std.450" => Set::Glsl,
                    SET => Set::Ours,
                    TITLE_ALU => Set::Alu,
                    _ => Set::Nothing,
                };
                r.sets.insert(args[0], set);
            }
            OP_ENTRY_POINT => {
                (r.module.model, r.module.entry, r.module.entry_name) = (args[0], args[1], text(&args[2..]));
            }
            OP_EXECUTION_MODE if !matches!(args[1], EXEC_MODE_DENORM_FLUSH_TO_ZERO..=EXEC_MODE_ROUNDING_MODE_RTZ) => {
                r.module.modes.push(op, 0, 0, args);
            }
            OP_EXECUTION_MODE => {}
            OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_ID => {
                if op == OP_DECORATE && args[1] == DEC_NO_CONTRACTION {
                    r.exact.insert(args[0]);
                }
                if op == OP_DECORATE && args[1] == DEC_SPEC_ID {
                    r.specialized.push((args[2], args[0]));
                }
                r.module.annotations.push(op, 0, 0, args);
            }
            _ if !inside && op != OP_FUNCTION => {
                let (ty, id, args) = if matches!(op, OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_TYPE_RAY_QUERY_KHR | OP_TYPE_ACCELERATION_STRUCTURE_KHR) {
                    (0, args[0], &args[1..])
                } else {
                    (args[0], args[1], &args[2..])
                };
                r.typed[id as usize] = ty;
                r.module.decls.push(op, ty, id, args);
                r.declared(op, ty, id, args);
            }
            _ => {
                inside = true;
                let (ty, id, args) = match op {
                    OP_LABEL => (0, args[0], &args[1..]),
                    _ if untyped(op) => (0, 0, args),
                    _ => (args[0], args[1], &args[2..]),
                };
                if id != 0 {
                    r.typed[id as usize] = ty;
                }
                r.instruction(op, ty, id, args)?;
            }
        }
    }
    if let Some(size) = size {
        let [x, y, z] = size.map(|id| r.constants.get(&id).copied());
        let (Some(x), Some(y), Some(z)) = (x, y, z) else { return Err("a group whose size is no constant".into()) };
        r.module.modes.push(OP_EXECUTION_MODE, 0, 0, &[r.module.entry, EXEC_MODE_LOCAL_SIZE, x, y, z]);
    }
    let words = nir::write(&r.module)?;
    let ids: Vec<u32> = r.specialized.iter().map(|&(_, id)| id).collect();
    let places = nir::specialized_words(&words, &ids);
    let specialized = r.specialized.iter().filter_map(|&(number, id)| Some((number, *places.get(&id)?))).collect();
    Ok(Lifted { words, specialized })
}

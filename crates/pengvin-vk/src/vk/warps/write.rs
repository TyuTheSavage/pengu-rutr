use std::collections::{HashMap, HashSet};

pub const SMS: usize = 256;
pub const PER_SM: usize = 64;
pub const MEMORY: usize = 512;
pub const SLOT: usize = MEMORY + LANES * 16;
pub const BYTES: usize = SMS * PER_SM * SLOT;
pub const LANES: usize = 32;
pub const HEAD: usize = 128;
pub const ENDED: usize = 176;
pub const LOOPS: usize = 192;
pub const LOOPS_KEPT: usize = 40;
pub const TURNS_APART: u32 = 256;

const COUNT_AT: u32 = 14;
const COUNT: u32 = 1 << COUNT_AT;
const MOST: u32 = (1 << 11) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Place {
    Out,
    Start,
    Barrier,
    Past,
    Loop,
    Ray,
    Demoted,
}

impl Place {
    fn of(word: u32) -> Self {
        match word & 7 {
            1 => Self::Start,
            2 => Self::Barrier,
            3 => Self::Past,
            4 => Self::Loop,
            5 => Self::Ray,
            6 => Self::Demoted,
            _ => Self::Out,
        }
    }

    const fn word(self, nth: u32) -> u32 {
        self as u32 | (if nth < MOST { nth } else { MOST }) << 3
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct At {
    pub place: Place,
    pub nth: u32,
    pub passed: u32,
}

impl At {
    pub fn of(word: u32) -> Self {
        Self { place: Place::of(word), nth: word >> 3 & MOST, passed: word >> COUNT_AT }
    }

    pub fn runs(self) -> bool {
        !matches!(self.place, Place::Out | Place::Demoted)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Globals { offset: u32 },
    At(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slots {
    Warps,
    Groups,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meta {
    pub model: u32,
    pub barriers: u32,
    pub loops: u32,
}

const MODELS: [u32; 8] = [0, 1, 2, 3, 4, 5, 5364, 5365];
pub const STAGES: [&str; 8] = ["vertex", "hull", "domain", "geometry", "pixel", "compute", "task", "mesh"];

impl Meta {
    fn word(self) -> u32 {
        self.model | self.barriers.min(MOST) << 4 | self.loops.min(MOST) << 15
    }

    pub fn of(word: u32) -> Self {
        Self { model: word & 15, barriers: word >> 4 & MOST, loops: word >> 15 & MOST }
    }

    pub fn grouped(self) -> bool {
        matches!(self.model, 5..=7)
    }
}

pub fn id_of(words: &[u32]) -> u32 {
    let hash = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &word| (hash ^ u64::from(word)).wrapping_mul(0x100_0000_01b3));
    (hash ^ hash >> 32) as u32
}

const EXTENSION: u32 = 10;
const MEMORY_MODEL: u32 = 14;
const ENTRY_POINT: u32 = 15;
const EXECUTION_MODE: u32 = 16;
const CAPABILITY: u32 = 17;
const TYPE_BOOL: u32 = 20;
const TYPE_INT: u32 = 21;
const TYPE_FLOAT: u32 = 22;
const TYPE_VECTOR: u32 = 23;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const FUNCTION: u32 = 54;
const PARAMETER: u32 = 55;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const COPY_MEMORY: u32 = 63;
const COPY_MEMORY_SIZED: u32 = 64;
const ACCESS_CHAIN: u32 = 65;
const DECORATE: u32 = 71;
const MEMBER_DECORATE: u32 = 72;
const CONSTRUCT: u32 = 80;
const EXTRACT: u32 = 81;
const IMAGE_WRITE: u32 = 99;
const F_TO_U: u32 = 109;
const U_CONVERT: u32 = 113;
const PTR_TO_U: u32 = 117;
const U_TO_PTR: u32 = 120;
const BITCAST: u32 = 124;
const I_ADD: u32 = 128;
const I_MUL: u32 = 132;
const I_EQUAL: u32 = 170;
const SHIFT_RIGHT: u32 = 194;
const SHIFT_LEFT: u32 = 196;
const OR: u32 = 197;
const AND: u32 = 199;
const CONTROL_BARRIER: u32 = 224;
const ATOMIC_STORE: u32 = 228;
const ATOMIC_XOR: u32 = 242;
const PHI: u32 = 245;
const LOOP_MERGE: u32 = 246;
const FIRST_COMPARE: u32 = I_EQUAL;
const LAST_COMPARE: u32 = 179;
const READ_CLOCK: u32 = 5056;
const SELECTION_MERGE: u32 = 247;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const KILL: u32 = 252;
const RETURN: u32 = 253;
const RETURN_VALUE: u32 = 254;
const UNREACHABLE: u32 = 255;
const TERMINATE_INVOCATION: u32 = 4416;
const RAY_QUERY_INITIALIZE: u32 = 4473;
const EMIT_MESH_TASKS: u32 = 5294;
const DEMOTE: u32 = 5380;
const LINE: u32 = 8;
const NO_LINE: u32 = 317;
const EXTENDED: u32 = 12;

const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const WORKGROUP: u32 = 4;
const PRIVATE: u32 = 6;
const FUNCTION_CLASS: u32 = 7;
const OUTPUT: u32 = 3;
const PHYSICAL: u32 = 5349;

const INT64: u32 = 11;
const GROUP_NON_UNIFORM: u32 = 61;
const VULKAN_MEMORY: u32 = 5345;
const PHYSICAL_ADDRESSES: u32 = 5347;
const SM_BUILTINS: u32 = 5373;
const DRAW_PARAMETERS: u32 = 4427;
const SHADER_CLOCK: u32 = 5055;

const FRAGMENT: u32 = 4;
const EARLY_TESTS: u32 = 9;
const DEPTH_REPLACING: u32 = 12;
const LOCAL_SIZE: u32 = 17;
const STENCIL_REPLACING: u32 = 5027;

const BUILTIN: u32 = 11;
const FLAT: u32 = 14;
const VOLATILE: u32 = 21;
const COHERENT: u32 = 23;
const BINDING: u32 = 33;
const DESCRIPTOR_SET: u32 = 34;
const OFFSET: u32 = 35;
const BLOCK: u32 = 2;

const PRIMITIVE: u32 = 7;
const INVOCATION: u32 = 8;
const FRAG_COORD: u32 = 15;
const SAMPLE_MASK: u32 = 20;
const FRAG_DEPTH: u32 = 22;
const WORKGROUPS: u32 = 24;
const WORKGROUP_ID: u32 = 26;
const LOCAL_INDEX: u32 = 29;
const SUBGROUP_ID: u32 = 40;
const SUBGROUP_LANE: u32 = 41;
const VERTEX_INDEX: u32 = 42;
const INSTANCE_INDEX: u32 = 43;
const DRAW_INDEX: u32 = 4426;
const WARP_ID: u32 = 5376;
const SM_ID: u32 = 5377;
const STENCIL_REF: u32 = 5014;

fn put(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push((operands.len() as u32 + 1) << 16 | op);
    out.extend_from_slice(operands);
}

fn text(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.resize(name.len() / 4 * 4 + 4, 0);
    bytes.as_chunks::<4>().0.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

struct Instruction<'a> {
    op: u32,
    args: &'a [u32],
    all: &'a [u32],
}

fn instructions(words: &[u32]) -> Result<Vec<Instruction<'_>>, &'static str> {
    let mut rest = words;
    let mut found = Vec::with_capacity(words.len() / 4);
    while let Some(&head) = rest.first() {
        let (all, after) = match (head >> 16) as usize {
            0 => return Err("an instruction with no length"),
            length => rest.split_at_checked(length).ok_or("a cut instruction")?,
        };
        found.push(Instruction { op: head & 0xffff, args: &all[1..], all });
        rest = after;
    }
    Ok(found)
}

fn preamble(op: u32) -> bool {
    matches!(op, 2..=7 | 10 | 11 | 14..=17 | 71..=75 | 330..=332 | 5632 | 5633)
}

fn terminates(op: u32) -> bool {
    matches!(op, BRANCH..=UNREACHABLE | TERMINATE_INVOCATION | 4448 | 4449 | EMIT_MESH_TASKS)
}

fn goes_to(inst: &Instruction<'_>, labels: &HashSet<u32>) -> Vec<u32> {
    let mut to = match (inst.op, inst.args) {
        (BRANCH, &[to]) => vec![to],
        (BRANCH_CONDITIONAL, &[_, yes, no, ..]) => vec![yes, no],
        (SWITCH, &[_, default, ref cases @ ..]) => {
            let of = |wide: usize| cases.chunks(wide + 1).map(move |case| case.last().copied().unwrap_or(0));
            let wide = if cases.len().is_multiple_of(2) && of(1).all(|label| labels.contains(&label)) { 1 } else { 2 };
            std::iter::once(default).chain(of(wide)).collect()
        }
        _ => Vec::new(),
    };
    to.sort_unstable();
    to.dedup();
    to
}

struct Turn {
    nth: u32,
    split: usize,
    alone: bool,
    counts: u32,
    told: u32,
    after: u32,
    count: u32,
    more: u32,
    from: Vec<u32>,
    limit: Option<u32>,
}

fn limit(function: &[Instruction<'_>], numbers: &HashSet<u32>, opened: usize, merge: usize, end: u32) -> Option<u32> {
    let turned: HashSet<u32> = function[opened..merge].iter().filter(|inst| inst.op == PHI).map(|inst| inst.args[1]).collect();
    let made_inside = |id: u32, before: usize| {
        function[opened..before].iter().any(|inst| inst.args.len() > 1 && inst.args[1] == id && !matches!(inst.op, STORE | BRANCH_CONDITIONAL))
    };
    for (at, inst) in function.iter().enumerate().skip(opened) {
        if inst.op == LABEL && inst.args[0] == end {
            break;
        }
        if let (FIRST_COMPARE..=LAST_COMPARE, &[_, _, left, right]) = (inst.op, inst.args) {
            for (count, limit) in [(left, right), (right, left)] {
                if turned.contains(&count) && numbers.contains(&limit) && !made_inside(limit, at) {
                    return Some(limit);
                }
            }
        }
    }
    None
}

struct Turns {
    ends: HashMap<u32, Turn>,
    headers: HashMap<u32, u32>,
}

impl Turns {
    fn of(all: &[Instruction<'_>], numbers: &HashSet<u32>, next: &mut u32) -> Result<Self, &'static str> {
        let mut found = Self { ends: HashMap::new(), headers: HashMap::new() };
        let (mut nth, mut start) = (0, 0);
        for function in all.split_inclusive(|inst| inst.op == FUNCTION_END) {
            let labels: HashSet<u32> = function.iter().filter(|inst| inst.op == LABEL).map(|inst| inst.args[0]).collect();
            let mut blocks: Vec<(u32, usize, Vec<u32>)> = Vec::new();
            let mut headers = Vec::new();
            let (mut label, mut opened) = (0, 0);
            for (at, inst) in function.iter().enumerate() {
                match inst.op {
                    LABEL => (label, opened) = (inst.args[0], at),
                    LOOP_MERGE => headers.push((label, blocks.len(), limit(function, numbers, opened, at, inst.args[0]))),
                    op if terminates(op) => blocks.push((label, at, goes_to(inst, &labels))),
                    _ => {}
                }
            }
            for (header, first, limit) in headers {
                nth += 1;
                let mut from = Vec::new();
                let mut end = None;
                for (at, (label, terminator, to)) in blocks.iter().enumerate() {
                    if !to.contains(&header) {
                        continue;
                    }
                    if at < first {
                        from.push(*label);
                    } else if end.replace((*label, *terminator)).is_some() {
                        return Err("a loop with more than one turn");
                    }
                }
                let Some((label, terminator)) = end else { continue };
                let merged = matches!(function[terminator - 1].op, LOOP_MERGE | SELECTION_MERGE);
                let ids: [u32; 5] = std::array::from_fn(|k| *next + k as u32);
                *next += 5;
                let [counts, told, after, count, more] = ids;
                let split = start + terminator - usize::from(merged);
                let turn = Turn { nth, split, alone: header == label, counts, told, after, count, more, from, limit };
                if found.ends.insert(label, turn).is_some() {
                    return Err("a block that turns two loops");
                }
                found.headers.insert(header, label);
            }
            start += function.len();
        }
        Ok(found)
    }

    fn now(&self, label: u32) -> u32 {
        self.ends.get(&label).map_or(label, |turn| turn.after)
    }
}

struct Writer {
    next: u32,
    vulkan: bool,
    known: HashMap<Vec<u32>, u32>,
    marks: Vec<u32>,
    types: Vec<u32>,
    faces: Vec<u32>,
    inputs: HashMap<u32, (u32, u32)>,
    shared: HashMap<u32, u32>,
    flat: bool,
    signed: HashSet<u32>,
    lane: u32,
    passed: Option<u32>,
}

impl Writer {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn kind(&mut self, op: u32, operands: &[u32]) -> u32 {
        let mut key = vec![op];
        key.extend_from_slice(operands);
        if let Some(&id) = self.known.get(&key) {
            return id;
        }
        let id = self.id();
        put(&mut self.types, op, &[&[id], operands].concat());
        self.known.insert(key, id);
        id
    }

    fn uint(&mut self) -> u32 {
        self.kind(TYPE_INT, &[32, 0])
    }

    fn ulong(&mut self) -> u32 {
        self.kind(TYPE_INT, &[64, 0])
    }

    fn uints(&mut self, count: u32) -> u32 {
        let uint = self.uint();
        self.kind(TYPE_VECTOR, &[uint, count])
    }

    fn pointer(&mut self, class: u32, to: u32) -> u32 {
        self.kind(TYPE_POINTER, &[class, to])
    }

    fn constant(&mut self, value: u32) -> u32 {
        let uint = self.uint();
        let mut key = vec![CONSTANT, uint, value];
        key.push(0);
        if let Some(&id) = self.known.get(&key) {
            return id;
        }
        let id = self.id();
        put(&mut self.types, CONSTANT, &[uint, id, value]);
        self.known.insert(key, id);
        id
    }

    fn wide(&mut self, value: u64) -> u32 {
        let ulong = self.ulong();
        let id = self.id();
        put(&mut self.types, CONSTANT, &[ulong, id, value as u32, (value >> 32) as u32]);
        id
    }

    fn variable(&mut self, class: u32, of: u32, start: Option<u32>) -> u32 {
        let pointer = self.pointer(class, of);
        let id = self.id();
        put(&mut self.types, VARIABLE, &[&[pointer, id, class], start.as_slice()].concat());
        self.faces.push(id);
        id
    }

    fn value(&mut self, out: &mut Vec<u32>, op: u32, of: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        put(out, op, &[&[of, id], operands].concat());
        id
    }

    fn input(&mut self, out: &mut Vec<u32>, builtin: u32, of: u32) -> (u32, u32) {
        let (variable, of) = match self.inputs.get(&builtin) {
            Some(&found) => found,
            None => {
                let variable = self.variable(INPUT, of, None);
                put(&mut self.marks, DECORATE, &[variable, BUILTIN, builtin]);
                if self.flat && builtin != FRAG_COORD {
                    put(&mut self.marks, DECORATE, &[variable, FLAT]);
                }
                self.inputs.insert(builtin, (variable, of));
                (variable, of)
            }
        };
        (self.value(out, LOAD, of, &[variable]), of)
    }

    fn number(&mut self, out: &mut Vec<u32>, builtin: u32) -> u32 {
        let uint = self.uint();
        match self.input(out, builtin, uint) {
            (value, of) if of == uint => value,
            (value, _) => self.value(out, BITCAST, uint, &[value]),
        }
    }

    fn store(&mut self, out: &mut Vec<u32>, address: u32, of: u32, value: u32, align: u32) {
        if self.vulkan {
            const VOLATILE_ALIGNED_AVAILABLE_SHARED: u32 = 1 | 2 | 8 | 0x20;
            const QUEUE_FAMILY: u32 = 5;
            let (pointer, scope) = (self.pointer(PHYSICAL, of), self.constant(QUEUE_FAMILY));
            let at = self.value(out, U_TO_PTR, pointer, &[address]);
            put(out, STORE, &[at, value, VOLATILE_ALIGNED_AVAILABLE_SHARED, align, scope]);
            return;
        }
        let shared = match self.shared.get(&of) {
            Some(&shared) => shared,
            None => {
                let shared = self.id();
                put(&mut self.types, TYPE_STRUCT, &[shared, of]);
                put(&mut self.marks, DECORATE, &[shared, BLOCK]);
                put(&mut self.marks, MEMBER_DECORATE, &[shared, 0, OFFSET, 0]);
                put(&mut self.marks, MEMBER_DECORATE, &[shared, 0, VOLATILE]);
                put(&mut self.marks, MEMBER_DECORATE, &[shared, 0, COHERENT]);
                self.shared.insert(of, shared);
                shared
            }
        };
        let (whole, pointer, first) = (self.pointer(PHYSICAL, shared), self.pointer(PHYSICAL, of), self.constant(0));
        let at = self.value(out, U_TO_PTR, whole, &[address]);
        let at = self.value(out, ACCESS_CHAIN, pointer, &[at, first]);
        put(out, STORE, &[at, value, 2, align]);
    }

    fn tell(&mut self, out: &mut Vec<u32>, word: u32) {
        let (uint, ulong) = (self.uint(), self.ulong());
        let mut value = self.constant(word);
        if let Some(passed) = self.passed {
            let count = self.value(out, LOAD, uint, &[passed]);
            value = if word == 0 { count } else { self.value(out, OR, uint, &[count, value]) };
        }
        let address = self.value(out, LOAD, ulong, &[self.lane]);
        self.store(out, address, uint, value, 4);
    }

    fn access(&mut self, out: &mut Vec<u32>, pointer: Option<u32>, index: usize, op: u32, align: u32) {
        let (uint, ulong, two, four) = (self.uint(), self.ulong(), self.uints(2), self.uints(4));
        let value = if let Some(pointer) = pointer {
            let value = self.value(out, PTR_TO_U, ulong, &[pointer]);
            let pair = self.value(out, BITCAST, two, &[value]);
            let lo = self.value(out, EXTRACT, uint, &[pair, 0]);
            let hi = self.value(out, EXTRACT, uint, &[pair, 1]);
            let site = self.constant(index as u32 + 1);
            let detail = self.constant(op | align.trailing_zeros() << 16);
            self.value(out, CONSTRUCT, four, &[lo, hi, site, detail])
        } else {
            let zero = self.constant(0);
            self.value(out, CONSTRUCT, four, &[zero; 4])
        };
        let (mask, shift, offset) = (self.wide((LANES as u64 - 1) * 4), self.constant(2), self.wide(MEMORY as u64));
        let lane = self.value(out, LOAD, ulong, &[self.lane]);
        let slot = self.wide(!(SLOT as u64 - 1));
        let base = self.value(out, AND, ulong, &[lane, slot]);
        let base = self.value(out, I_ADD, ulong, &[base, offset]);
        let lane = self.value(out, AND, ulong, &[lane, mask]);
        let delta = self.value(out, SHIFT_LEFT, ulong, &[lane, shift]);
        let at = self.value(out, I_ADD, ulong, &[base, delta]);
        self.store(out, at, four, value, 16);
    }

    fn clock(&mut self, out: &mut Vec<u32>) -> u32 {
        const DEVICE: u32 = 1;
        const MICROSECONDS: u32 = 10;
        let (uint, ulong) = (self.uint(), self.ulong());
        let (scope, shift) = (self.constant(DEVICE), self.constant(MICROSECONDS));
        let now = self.value(out, READ_CLOCK, ulong, &[scope]);
        let now = self.value(out, SHIFT_RIGHT, ulong, &[now, shift]);
        self.value(out, U_CONVERT, uint, &[now])
    }

    fn in_slot(&mut self, out: &mut Vec<u32>, further: usize) -> u32 {
        let ulong = self.ulong();
        let (slot, further) = (self.wide(!(SLOT as u64 - 1)), self.wide(further as u64));
        let address = self.value(out, LOAD, ulong, &[self.lane]);
        let address = self.value(out, AND, ulong, &[address, slot]);
        self.value(out, I_ADD, ulong, &[address, further])
    }

    fn end(&mut self, out: &mut Vec<u32>) {
        let uint = self.uint();
        let (now, address) = (self.clock(out), self.in_slot(out, ENDED));
        self.store(out, address, uint, now, 4);
        self.tell(out, 0);
    }

    fn pass(&mut self, out: &mut Vec<u32>) {
        let Some(passed) = self.passed else { return };
        let (uint, one) = (self.uint(), self.constant(COUNT));
        let count = self.value(out, LOAD, uint, &[passed]);
        let more = self.value(out, I_ADD, uint, &[count, one]);
        put(out, STORE, &[passed, more]);
    }

    fn turn(&mut self, out: &mut Vec<u32>, turn: &Turn) {
        let (uint, bool) = (self.uint(), self.kind(TYPE_BOOL, &[]));
        let (one, none, apart) = (self.constant(1), self.constant(0), self.constant(TURNS_APART - 1));
        put(out, I_ADD, &[uint, turn.more, turn.count, one]);
        let left = self.value(out, AND, uint, &[turn.more, apart]);
        let due = self.value(out, I_EQUAL, bool, &[left, none]);
        put(out, SELECTION_MERGE, &[turn.after, 0]);
        put(out, BRANCH_CONDITIONAL, &[due, turn.told, turn.after]);
        put(out, LABEL, &[turn.told]);
        let kept = turn.nth as usize - 1;
        if kept < LOOPS_KEPT {
            let two = self.uints(2);
            let limit = turn.limit.map_or(none, |limit| {
                if self.signed.contains(&limit) { self.value(out, BITCAST, uint, &[limit]) } else { limit }
            });
            let cell = self.value(out, CONSTRUCT, two, &[turn.more, limit]);
            let address = self.in_slot(out, LOOPS + 8 * kept);
            self.store(out, address, two, cell, 8);
        }
        self.tell(out, Place::Loop.word(turn.nth));
        put(out, BRANCH, &[turn.after]);
        put(out, LABEL, &[turn.after]);
    }

    fn three(&mut self, out: &mut Vec<u32>, builtin: u32) -> [u32; 3] {
        let (uint, three) = (self.uint(), self.uints(3));
        let (value, of) = self.input(out, builtin, three);
        let value = if of == three { value } else { self.value(out, BITCAST, three, &[value]) };
        [0, 1, 2].map(|axis| self.value(out, EXTRACT, uint, &[value, axis]))
    }

    fn who(&mut self, out: &mut Vec<u32>, model: u32) -> [u32; 4] {
        let (uint, none) = (self.uint(), self.constant(0));
        match MODELS[model as usize] {
            0 => [self.number(out, VERTEX_INDEX), self.number(out, INSTANCE_INDEX), none, none],
            1 | 3 => [self.number(out, PRIMITIVE), self.number(out, INVOCATION), none, none],
            2 => [self.number(out, PRIMITIVE), none, none, none],
            FRAGMENT => {
                let float = self.kind(TYPE_FLOAT, &[32]);
                let floats = self.kind(TYPE_VECTOR, &[float, 4]);
                let (place, _) = self.input(out, FRAG_COORD, floats);
                let [x, y] = [0, 1].map(|axis| {
                    let axis = self.value(out, EXTRACT, float, &[place, axis]);
                    self.value(out, F_TO_U, uint, &[axis])
                });
                [x, y, none, none]
            }
            _ => {
                let [x, y, z] = self.three(out, WORKGROUP_ID);
                [x, y, z, self.number(out, LOCAL_INDEX)]
            }
        }
    }

    fn asked(&mut self, out: &mut Vec<u32>, model: u32) -> Option<[u32; 4]> {
        let none = self.constant(0);
        Some(match model {
            0 => [none, none, none, self.number(out, DRAW_INDEX)],
            5 => {
                let [x, y, z] = self.three(out, WORKGROUPS);
                [x, y, z, none]
            }
            6 | 7 => {
                let [x, y, z] = self.three(out, WORKGROUPS);
                [x, y, z, self.number(out, DRAW_INDEX)]
            }
            _ => return None,
        })
    }

    fn slot(&mut self, out: &mut Vec<u32>, slots: Slots, model: u32, who: [u32; 4]) -> u32 {
        let uint = self.uint();
        let (high, low, room, shift) = match slots {
            Slots::Warps => (self.number(out, SM_ID), self.number(out, WARP_ID), SMS as u32 - 1, 6),
            Slots::Groups => {
                let [mut x, mut y, z, _] = who;
                let grouped = matches!(model, 5..=7);
                if !grouped {
                    let apart = self.constant(3);
                    [x, y] = [x, y].map(|along| self.value(out, SHIFT_RIGHT, uint, &[along, apart]));
                }
                let (rows, layers) = (self.constant(61), self.constant(967));
                let y = self.value(out, I_MUL, uint, &[y, rows]);
                let z = self.value(out, I_MUL, uint, &[z, layers]);
                let xy = self.value(out, I_ADD, uint, &[x, y]);
                let group = self.value(out, I_ADD, uint, &[xy, z]);
                let low = if grouped { self.number(out, SUBGROUP_ID) } else { self.constant(0) };
                (group, low, (SMS * PER_SM / 8) as u32 - 1, 3)
            }
        };
        let (room, few, shift, size) =
            (self.constant(room), self.constant((1 << shift) - 1), self.constant(shift), self.constant(SLOT.trailing_zeros()));
        let high = self.value(out, AND, uint, &[high, room]);
        let high = self.value(out, SHIFT_LEFT, uint, &[high, shift]);
        let low = self.value(out, AND, uint, &[low, few]);
        let slot = self.value(out, OR, uint, &[high, low]);
        self.value(out, SHIFT_LEFT, uint, &[slot, size])
    }

    fn start(&mut self, out: &mut Vec<u32>, table: Table, slots: Slots, program: u32, meta: Meta, size: u32) {
        let (uint, ulong) = (self.uint(), self.ulong());
        let four = self.uints(4);
        let base = match table {
            Table::At(address) => self.wide(address),
            Table::Globals { offset } => {
                let globals = self.id();
                put(&mut self.types, TYPE_STRUCT, &[globals, ulong]);
                put(&mut self.marks, DECORATE, &[globals, BLOCK]);
                put(&mut self.marks, MEMBER_DECORATE, &[globals, 0, OFFSET, offset]);
                let variable = self.variable(UNIFORM, globals, None);
                put(&mut self.marks, DECORATE, &[variable, DESCRIPTOR_SET, 0]);
                put(&mut self.marks, DECORATE, &[variable, BINDING, 0]);
                let (pointer, first) = (self.pointer(UNIFORM, ulong), self.constant(0));
                let at = self.value(out, ACCESS_CHAIN, pointer, &[variable, first]);
                self.value(out, LOAD, ulong, &[at])
            }
        };
        let who = self.who(out, meta.model);
        let slot = self.slot(out, slots, meta.model, who);
        let slot = self.value(out, U_CONVERT, ulong, &[slot]);
        let slot = self.value(out, I_ADD, ulong, &[base, slot]);
        let [program, about, size] = [program, meta.word(), size].map(|word| self.constant(word));
        let head = [program, about, size, self.clock(out)];
        let asked = self.asked(out, meta.model);
        let loops = (meta.loops as usize).min(LOOPS_KEPT).div_ceil(2);
        let none = [self.constant(0); 4];
        let first = [Some(head), Some(who), asked].into_iter().enumerate();
        let first = first.filter_map(|(at, words)| Some((HEAD + 16 * at, words?)));
        for (at, words) in first.chain((0..loops).map(|at| (LOOPS + 16 * at, none))) {
            let words = self.value(out, CONSTRUCT, four, &words);
            let at = self.wide(at as u64);
            let at = self.value(out, I_ADD, ulong, &[slot, at]);
            self.store(out, at, four, words, 16);
        }
        let (most, two) = (self.constant(LANES as u32 - 1), self.constant(2));
        let lane = self.number(out, SUBGROUP_LANE);
        let lane = self.value(out, AND, uint, &[lane, most]);
        let lane = self.value(out, SHIFT_LEFT, uint, &[lane, two]);
        let lane = self.value(out, U_CONVERT, ulong, &[lane]);
        let lane = self.value(out, I_ADD, ulong, &[slot, lane]);
        put(out, STORE, &[self.lane, lane]);
        self.tell(out, Place::Start.word(0));
    }
}

fn physical(inst: &Instruction<'_>, classes: &HashMap<u32, u32>) -> Option<(u32, u32)> {
    let (pointer, memory) = match (inst.op, inst.args) {
        (LOAD, &[_, _, pointer, ref memory @ ..]) | (STORE, &[pointer, _, ref memory @ ..]) => (pointer, memory),
        (ATOMIC_STORE, &[pointer, ..]) | (227 | 229..=ATOMIC_XOR | 5614 | 5615 | 6035, &[_, _, pointer, ..]) => (pointer, &[][..]),
        _ => return None,
    };
    if classes.get(&pointer) != Some(&PHYSICAL) {
        return None;
    }
    let align = match memory {
        &[flags, alignment, ..] if flags & 2 != 0 && alignment.is_power_of_two() => alignment,
        _ => 1,
    };
    Some((pointer, align))
}

pub fn instrument(words: &[u32], program: u32, table: Table, slots: Slots, memory: Option<u32>) -> Result<Vec<u32>, &'static str> {
    let [0x0723_0203, version, generator, bound, schema, body @ ..] = words else { return Err("not SPIR-V") };
    if *version < 0x1_0500 {
        return Err("older than SPIR-V 1.5");
    }
    let all = instructions(body)?;

    let mut capabilities = Vec::new();
    let mut entry = None;
    let mut modes = Vec::new();
    let mut size = 0;
    let mut extensions = Vec::new();
    let mut builtins = HashMap::new();
    let mut known = HashMap::new();
    let mut numbers = HashMap::new();
    let mut pointers = HashMap::new();
    let mut class_of = HashMap::new();
    let mut variables = Vec::new();
    let (sm_extension, clock_extension) = (text("SPV_NV_shader_sm_builtins"), text("SPV_KHR_shader_clock"));
    let first_type = all.iter().position(|inst| !preamble(inst.op)).ok_or("no types")?;
    let first_function = all.iter().position(|inst| inst.op == FUNCTION).ok_or("no function")?;
    for inst in &all[..first_function] {
        match (inst.op, inst.args) {
            (CAPABILITY, &[capability]) => capabilities.push(capability),
            (EXTENSION, name) => extensions.push(name),
            (ENTRY_POINT, &[model, function, ..]) => {
                if entry.replace((model, function)).is_some() {
                    return Err("more than one entry point");
                }
            }
            (EXECUTION_MODE, &[_, mode, ref operands @ ..]) => {
                modes.push(mode);
                if let (LOCAL_SIZE, &[x, y, z]) = (mode, operands) {
                    size = x.saturating_mul(y).saturating_mul(z);
                }
            }
            (DECORATE, &[target, BUILTIN, builtin]) => {
                builtins.insert(target, builtin);
            }
            (TYPE_BOOL | TYPE_INT | TYPE_FLOAT | TYPE_VECTOR | TYPE_POINTER, &[id, ref operands @ ..]) => {
                let mut key = vec![inst.op];
                key.extend_from_slice(operands);
                known.entry(key).or_insert(id);
                if let (TYPE_POINTER, &[class, to]) = (inst.op, operands) {
                    pointers.insert(id, (class, to));
                }
            }
            (CONSTANT, &[_, id, value]) => {
                numbers.insert(id, value);
            }
            (VARIABLE, &[of, id, class, ..]) => {
                class_of.insert(id, class);
                variables.push((id, class, pointers.get(&of).ok_or("a variable of no pointer type")?.1));
            }
            _ => {}
        }
    }
    let (model, main) = entry.ok_or("no entry point")?;
    let model = MODELS.iter().position(|&known| known == model).ok_or("a stage the trail does not follow")? as u32;

    let mut next = *bound;
    let of_kind = |kind: Option<&u32>| -> HashSet<u32> {
        let made = all.iter().filter(|inst| inst.args.len() > 1 && kind == Some(&inst.args[0]) && !preamble(inst.op));
        made.filter(|inst| !matches!(inst.op, TYPE_BOOL..=TYPE_POINTER)).map(|inst| inst.args[1]).collect()
    };
    let signed = of_kind(known.get([TYPE_INT, 32, 1].as_slice()));
    let mut numbers_32 = of_kind(known.get([TYPE_INT, 32, 0].as_slice()));
    numbers_32.extend(&signed);
    let turns = Turns::of(&all[first_function..], &numbers_32, &mut next)?;
    let count = |op| all[first_function..].iter().filter(|inst| inst.op == op).count() as u32;
    let meta = Meta { model, barriers: count(CONTROL_BARRIER), loops: count(LOOP_MERGE) };
    let mut late = modes.iter().any(|&mode| matches!(mode, EARLY_TESTS | DEPTH_REPLACING | STENCIL_REPLACING))
        || variables.iter().any(|(id, class, _)| {
            *class == OUTPUT && matches!(builtins.get(id), Some(&(SAMPLE_MASK | FRAG_DEPTH | STENCIL_REF)))
        });
    for inst in &all[first_function..] {
        match (inst.op, inst.args) {
            (KILL | TERMINATE_INVOCATION | DEMOTE | IMAGE_WRITE | ATOMIC_STORE..=ATOMIC_XOR | 5614 | 5615 | 6035, _) => late = true,
            (STORE | COPY_MEMORY | COPY_MEMORY_SIZED, &[to, ..]) => {
                late |= !matches!(class_of.get(&to), Some(&(PRIVATE | FUNCTION_CLASS | OUTPUT | WORKGROUP)));
            }
            (PARAMETER | FUNCTION_CALL | VARIABLE | LOAD | ACCESS_CHAIN..=67 | 70 | 83 | U_TO_PTR | BITCAST | 169 | PHI, &[of, id, ..]) => {
                if let Some(&(class, _)) = pointers.get(&of) {
                    class_of.insert(id, class);
                }
            }
            _ => {}
        }
    }

    let mut writer = Writer {
        next,
        vulkan: capabilities.contains(&VULKAN_MEMORY),
        known,
        marks: Vec::new(),
        types: Vec::new(),
        faces: Vec::new(),
        inputs: variables
            .iter()
            .filter(|(_, class, _)| *class == INPUT)
            .filter_map(|&(id, _, of)| Some((*builtins.get(&id)?, (id, of))))
            .collect(),
        shared: HashMap::new(),
        flat: MODELS[model as usize] == FRAGMENT,
        signed,
        lane: 0,
        passed: None,
    };
    let (uint, ulong, none) = (writer.uint(), writer.ulong(), writer.constant(0));
    writer.lane = writer.variable(PRIVATE, ulong, None);
    writer.passed = (meta.barriers != 0).then(|| writer.variable(PRIVATE, uint, Some(none)));

    let mut code = Vec::with_capacity(body.len() + 1024);
    let (mut barrier, mut ray) = (0, 0);
    let mut function = 0;
    let mut block = 0;
    let mut starting = false;
    let mut at = first_function;
    while let Some(inst) = all.get(at) {
        let this = at;
        at += 1;
        if starting && !matches!(inst.op, LABEL | VARIABLE | LINE | NO_LINE | EXTENDED) {
            starting = false;
            writer.start(&mut code, table, slots, program, meta, size);
            if memory.is_some() {
                writer.access(&mut code, None, 0, 0, 1);
            }
        }
        if let Some(turn) = turns.ends.get(&block)
            && first_function + turn.split == this
        {
            if turn.alone {
                let &[merge, _, ref hints @ ..] = inst.args else { return Err("a loop with no merge") };
                put(&mut code, LOOP_MERGE, &[&[merge, turn.counts], hints].concat());
                put(&mut code, BRANCH, &[turn.counts]);
                put(&mut code, LABEL, &[turn.counts]);
                writer.turn(&mut code, turn);
                code.extend_from_slice(all[at].all);
                at += 1;
                continue;
            }
            writer.turn(&mut code, turn);
        }
        if let Some(minimum) = memory
            && let Some((pointer, align)) = physical(inst, &class_of)
            && align >= minimum
        {
            writer.access(&mut code, Some(pointer), this, inst.op, align);
        }
        match (inst.op, inst.args) {
            (FUNCTION, &[_, id, ..]) => {
                function = id;
                starting = id == main;
            }
            (LABEL, &[label]) => {
                block = label;
                code.extend_from_slice(inst.all);
                if let Some(turn) = turns.headers.get(&label).and_then(|end| turns.ends.get(end)) {
                    let mut ways = vec![uint, turn.count, turn.more, turn.after];
                    ways.extend(turn.from.iter().flat_map(|&from| [none, turns.now(from)]));
                    put(&mut code, PHI, &ways);
                }
                continue;
            }
            (PHI, &[of, id, ref ways @ ..]) => {
                let mut told = vec![of, id];
                told.extend(ways.chunks(2).flat_map(|way| [way[0], turns.now(way[1])]));
                put(&mut code, PHI, &told);
                continue;
            }
            (CONTROL_BARRIER, &[execution, ..]) => {
                const SUBGROUP: u32 = 3;
                barrier += 1;
                writer.tell(&mut code, Place::Barrier.word(barrier));
                code.extend_from_slice(inst.all);
                if numbers.get(&execution) != Some(&SUBGROUP) {
                    writer.pass(&mut code);
                }
                writer.tell(&mut code, Place::Past.word(barrier));
                continue;
            }
            (RAY_QUERY_INITIALIZE, _) => {
                ray += 1;
                writer.tell(&mut code, Place::Ray.word(ray));
            }
            (DEMOTE, _) => writer.tell(&mut code, Place::Demoted.word(0)),
            (KILL | TERMINATE_INVOCATION | EMIT_MESH_TASKS, _) => writer.end(&mut code),
            (RETURN | RETURN_VALUE, _) if function == main => writer.end(&mut code),
            _ => {}
        }
        code.extend_from_slice(inst.all);
    }

    let mut out = Vec::with_capacity(words.len() + writer.types.len() + writer.marks.len() + code.len() - body.len() + 64);
    out.extend_from_slice(&[words[0], *version, *generator, writer.next, *schema]);
    let warps = slots == Slots::Warps;
    let draws = matches!(model, 0 | 6 | 7);
    let needed = [INT64, GROUP_NON_UNIFORM, PHYSICAL_ADDRESSES, SHADER_CLOCK];
    for capability in needed.into_iter().chain(warps.then_some(SM_BUILTINS)).chain(draws.then_some(DRAW_PARAMETERS)) {
        if !capabilities.contains(&capability) {
            put(&mut out, CAPABILITY, &[capability]);
        }
    }
    let mut extended = false;
    for (at, inst) in all[..first_function].iter().enumerate() {
        if inst.op != CAPABILITY && !extended {
            extended = true;
            for name in warps.then_some(&sm_extension).into_iter().chain([&clock_extension]) {
                if !extensions.contains(&name.as_slice()) {
                    put(&mut out, EXTENSION, name);
                }
            }
        }
        if at == first_type {
            out.extend_from_slice(&writer.marks);
        }
        match (inst.op, inst.args) {
            (MEMORY_MODEL, &[_, memory]) => put(&mut out, MEMORY_MODEL, &[5348, memory]),
            (ENTRY_POINT, operands) => {
                put(&mut out, ENTRY_POINT, &[operands, &writer.faces].concat());
                if MODELS[model as usize] == FRAGMENT && !late {
                    put(&mut out, EXECUTION_MODE, &[main, EARLY_TESTS]);
                }
            }
            _ => out.extend_from_slice(inst.all),
        }
    }
    out.extend_from_slice(&writer.types);
    out.extend_from_slice(&code);
    Ok(out)
}

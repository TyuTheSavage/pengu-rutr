mod history;
mod layout;
mod tensor;

pub use history::finite_history;

use super::ops::*;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};

const ROW: u32 = 0;
const COLUMN: u32 = 1;
const SIGNED_ABCD: u32 = 15;
const SCRATCH: u32 = 4;
const CHANNEL_INPUT: u32 = 5;
const CHANNEL_PARAMETERS: u32 = 6;
const TENSOR_SIZES: u32 = 7;
const WORKGROUP_ID: u32 = 4;
const PARAMETERS: u32 = 5;

pub fn entry(pass: usize) -> CString {
    CString::new(format!("pengvin_pass{pass}_wave32_matrix_int8")).unwrap()
}

fn inst(out: &mut Vec<u32>, op: u32, args: &[u32]) {
    out.push(((args.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(args);
}

fn literal(value: &CStr) -> Vec<u32> {
    value
        .to_bytes_with_nul()
        .chunks(4)
        .map(|bytes| {
            let mut word = [0; 4];
            word[..bytes.len()].copy_from_slice(bytes);
            u32::from_le_bytes(word)
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Fragment {
    Matrix(u32),
    Words([u32; 2]),
}

enum Accumulator {
    Wave([u32; 2]),
    Warp(tensor::Tile),
}

struct Kernel {
    warp: Option<tensor::Warp>,
    next: u32,
    dynamic: bool,
    i32_ty: u32,
    u32_ty: u32,
    vector: u32,
    ptr: u32,
    byte: u32,
    packed: u32,
    weights: u32,
    inputs: u32,
    sum: u32,
    zero: u32,
    izero: u32,

    left: u32,
    lane: u32,
    constants: BTreeMap<u32, u32>,
    types: Vec<u32>,
    variables: Vec<u32>,
    body: Vec<u32>,
}

impl Kernel {
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    fn constant(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.constants.get(&value) {
            return id;
        }
        let id = self.id();
        inst(&mut self.types, OP_CONSTANT, &[self.u32_ty, id, value]);
        self.constants.insert(value, id);
        id
    }

    fn matrix(&mut self, component: u32, role: u32, depth: u32, width: u32) -> u32 {
        let id = self.id();
        let subgroup = self.constant(SCOPE_SUBGROUP);
        let rows = self.constant(if role == 1 { depth } else { 16 });
        let cols = self.constant(if role == 0 { depth } else { width });
        let role = self.constant(role);
        inst(
            &mut self.types,
            OP_TYPE_COOPERATIVE_MATRIX_KHR,
            &[id, component, subgroup, rows, cols, role],
        );
        id
    }

    fn op(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        self.body
            .extend([((args.len() as u32 + 3) << 16) | opcode, ty, id]);
        self.body.extend_from_slice(args);
        id
    }

    fn scale(&mut self, v: u32, m: u32) -> u32 {
        let c = self.constant(m);
        self.op(OP_I_MUL, self.u32_ty, &[v, c])
    }

    fn add(&mut self, v: u32, m: u32) -> u32 {
        let c = self.constant(m);
        self.op(OP_I_ADD, self.u32_ty, &[v, c])
    }

    fn load(
        &mut self,
        matrix: u32,
        buffer: u32,
        base: u32,
        offset: u32,
        order: u32,
        stride: u32,
    ) -> Fragment {
        if let Some(warp) = self.warp {
            let ptr = self.ptr;
            return warp.load(self, ptr, buffer, Some(base), offset, stride);
        }
        let index = self.add(base, offset);
        let zero = self.constant(0);
        let ptr = self.op(OP_ACCESS_CHAIN, self.ptr, &[buffer, zero, index]);
        let order = self.constant(order);
        let stride = self.constant(stride);
        Fragment::Matrix(self.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            matrix,
            &[ptr, order, stride],
        ))
    }

    fn select(&mut self, a: u32, b: u32) -> u32 {
        self.op(OP_SELECT, self.i32_ty, &[self.left, a, b])
    }

    fn exchange(&mut self, v: u32) -> u32 {
        let subgroup = self.constant(SCOPE_SUBGROUP);
        let half = self.constant(16);
        self.op(
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
            self.i32_ty,
            &[subgroup, v, half],
        )
    }

    fn packed_matrix<const N: usize>(&mut self, ty: u32, packed: [u32; N]) -> u32 {
        let mut m = self.op(OP_COMPOSITE_CONSTRUCT, ty, &[self.zero]);
        for (i, x) in packed.into_iter().enumerate() {
            let bytes = self.op(OP_BITCAST, self.packed, &[x]);
            for j in 0..4 {
                let v = self.op(OP_COMPOSITE_EXTRACT, self.byte, &[bytes, j]);
                m = self.op(OP_COMPOSITE_INSERT, ty, &[v, m, 4 * i as u32 + j]);
            }
        }
        m
    }

    fn activations(&mut self, ptr: u32, var: u32, layer: u32, folded: bool) -> [Fragment; 2] {
        let zero = self.constant(0);
        let words = [0, 1, 2, 3].map(|j| {
            let i = self.constant(4 * layer + j);
            let cell = self.op(OP_ACCESS_CHAIN, ptr, &[var, zero, zero, i]);
            self.op(OP_LOAD, self.i32_ty, &[cell])
        });
        if let Some(warp) = self.warp {
            return warp.activations(self, words, folded);
        }
        let [a, b, c, d] = words.map(|packed| {
            let peer = self.exchange(packed);
            let even = self.select(packed, peer);
            let odd = self.select(peer, packed);
            if folded && self.dynamic {
                let even = self.op(OP_BITCAST, self.packed, &[even]);
                let odd = self.op(OP_BITCAST, self.packed, &[odd]);
                [0, 2].map(|k| {
                    let v = self.op(
                        OP_VECTOR_SHUFFLE,
                        self.packed,
                        &[even, odd, k, k + 4, k + 1, k + 5],
                    );
                    self.op(OP_BITCAST, self.i32_ty, &[v])
                })
            } else {
                [even, odd]
            }
        });
        if folded && self.dynamic {
            [
                self.packed_matrix(self.inputs, [a[0], a[1], b[0], b[1]]),
                self.packed_matrix(self.inputs, [c[0], c[1], d[0], d[1]]),
            ]
        } else if folded {
            [
                self.packed_matrix(self.inputs, [a[0], b[0], a[1], b[1]]),
                self.packed_matrix(self.inputs, [c[0], d[0], c[1], d[1]]),
            ]
        } else {
            [0, 1].map(|i| self.packed_matrix(self.inputs, [a[i], b[i], c[i], d[i]]))
        }.map(Fragment::Matrix)
    }

    fn bias(&mut self, slots: &[u32]) -> Accumulator {
        if let Some(warp) = self.warp {
            return warp.bias(self, slots);
        }
        let mut initial = self.op(OP_COMPOSITE_CONSTRUCT, self.sum, &[self.izero]);
        for (pair, s) in slots.chunks_exact(2).enumerate() {
            for j in 0..4 {
                let bias = self.op(OP_LOAD, self.vector, &[s[j / 2]]);
                let [even, odd] = [0, 1].map(|i| {
                    self.op(
                        OP_COMPOSITE_EXTRACT,
                        self.i32_ty,
                        &[bias, 2 * (j as u32 % 2) + i],
                    )
                });
                let c = self.select(even, odd);
                initial = self.op(
                    OP_COMPOSITE_INSERT,
                    self.sum,
                    &[c, initial, 4 * pair as u32 + j as u32],
                );
            }
        }
        Accumulator::Wave([initial; 2])
    }

    fn arrange(
        &mut self,
        coeffs: &[u32],
        words: &[Option<u32>],
        groups: u32,
        layer: usize,
    ) -> Option<u32> {
        let id = self.id();
        let mut array = vec![coeffs[1], id];
        for (index, tile) in coeffs[3..].chunks_exact(4).enumerate() {
            if layer == 1 && !(index as u32).is_multiple_of(groups) {
                array.extend_from_slice(tile);
                continue;
            }
            let mut bytes = [0u8; 16];
            for (chunk, &v) in bytes.chunks_exact_mut(4).zip(tile) {
                chunk.copy_from_slice(&words[v as usize]?.to_le_bytes());
            }
            for first in [0, 8, 1, 9] {
                array.push(
                    self.constant(u32::from_le_bytes([0, 2, 4, 6].map(|n| bytes[first + n]))),
                );
            }
        }
        inst(&mut self.types, OP_CONSTANT_COMPOSITE, &array);
        Some(id)
    }

    fn embedded(&mut self, ptr: u32, var: u32, base: u32, stride: u32) -> Fragment {
        if let Some(warp) = self.warp {
            return warp.load(self, ptr, var, None, base, stride);
        }
        let index = self.scale(self.lane, stride);
        let packed = [0, 1, 2, 3].map(|j| {
            let i = self.add(index, base + j);
            let cell = self.op(OP_ACCESS_CHAIN, ptr, &[var, i]);
            self.op(OP_LOAD, self.u32_ty, &[cell])
        });
        Fragment::Matrix(self.packed_matrix(self.weights, packed))
    }

    fn accumulate(&mut self, acc: &mut Accumulator, factor: Fragment, data: [Fragment; 2]) {
        match (acc, factor, data) {
            (Accumulator::Wave(sums), Fragment::Matrix(factor), [Fragment::Matrix(a), Fragment::Matrix(b)]) => {
                for (v, input) in sums.iter_mut().zip([a, b]) {
                    *v = self.op(
                        OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
                        self.sum,
                        &[factor, input, *v, SIGNED_ABCD],
                    );
                }
            }
            (Accumulator::Warp(tile), Fragment::Words(weights), [Fragment::Words(a), Fragment::Words(b)]) => {
                tile.accumulate(self, weights, [a, b]);
            }
            _ => unreachable!(),
        }
    }

    fn write(&mut self, acc: Accumulator, slots: &[u32], folded: bool) {
        let pair = match acc {
            Accumulator::Wave(pair) => pair,
            Accumulator::Warp(tile) => return tile.write(self, slots, folded),
        };
        for (j, &slot) in slots.iter().enumerate() {
            if folded {
                let components = [0, 1, 2, 3].map(|i| {
                    self.op(
                        OP_COMPOSITE_EXTRACT,
                        self.i32_ty,
                        &[pair[j / 2], 4 * (j as u32 % 2) + i],
                    )
                });
                let v = self.op(OP_COMPOSITE_CONSTRUCT, self.vector, &components);
                inst(&mut self.body, OP_STORE, &[slot, v]);
                continue;
            }
            let mut components = [0; 4];
            for t in 0..2 {
                let index = (2 * j + t) as u32;
                let [lo, hi] =
                    pair.map(|f| self.op(OP_COMPOSITE_EXTRACT, self.i32_ty, &[f, index]));
                let mine = self.select(lo, hi);
                let send = self.select(hi, lo);
                let peer = self.exchange(send);
                components[2 * t] = self.select(mine, peer);
                components[2 * t + 1] = self.select(peer, mine);
            }
            let result = self.op(OP_COMPOSITE_CONSTRUCT, self.vector, &components);
            inst(&mut self.body, OP_STORE, &[slot, result]);
        }
    }
}

fn opcode(w: &[u32]) -> u32 {
    w[0] & 65535
}

pub fn matrix_int8(words: &[u32]) -> Option<(usize, Vec<u32>)> {
    rewrite(words, false)
}

pub fn tensor_int8(words: &[u32]) -> Option<(usize, Vec<u32>)> {
    rewrite(words, true)
}

fn rewrite(words: &[u32], tensor: bool) -> Option<(usize, Vec<u32>)> {
    let (pass, pitch, offset) = layout::layout(words)?;
    let down = matches!(pass, 3 | 6);
    let pitch = pitch / 4;
    let step = if down { 2 } else { 1 };
    if !(pitch - 8).is_multiple_of(4 * 32 * step) {
        return None;
    }
    let mut instructions = Vec::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let end = cursor + (words[cursor] >> 16) as usize;
        instructions.push(&words[cursor..end]);
        cursor = end;
    }
    let find = |op: u32, args: &[u32]| {
        instructions
            .iter()
            .find(|w| opcode(w) == op && w[2..] == *args)
            .map(|w| w[1])
    };
    let i = find(OP_TYPE_INT, &[32, 1])?;
    let u = find(OP_TYPE_INT, &[32, 0])?;
    let boolean = find(OP_TYPE_BOOL, &[])?;
    let ptr = find(OP_TYPE_POINTER, &[SC_STORAGE_BUFFER, u])?;
    let vector = find(OP_TYPE_VECTOR, &[i, 4])?;
    let mut k = Kernel {
        warp: None,
        next: words[3],
        dynamic: matches!(pass, 7 | 8 | 9 | 11),
        i32_ty: i,
        u32_ty: u,
        vector,
        ptr,
        byte: 0,
        packed: 0,
        weights: 0,
        inputs: 0,
        sum: 0,
        zero: 0,
        izero: 0,
        left: 0,
        lane: 0,
        constants: BTreeMap::new(),
        types: Vec::new(),
        variables: Vec::new(),
        body: Vec::new(),
    };
    let mut header = words[..5].to_vec();
    let caps = instructions
        .iter()
        .take_while(|w| opcode(w) == OP_CAPABILITY)
        .count();
    header.extend(instructions[..caps].concat());
    if let Some(byte) = find(OP_TYPE_INT, &[8, 1]) {
        k.byte = byte;
        k.packed = find(OP_TYPE_VECTOR, &[byte, 4])?;
    } else {
        inst(&mut header, OP_CAPABILITY, &[CAP_INT8]);
        k.byte = k.id();
        k.packed = k.id();
        inst(&mut k.types, OP_TYPE_INT, &[k.byte, 8, 1]);
        inst(&mut k.types, OP_TYPE_VECTOR, &[k.packed, k.byte, 4]);
    }
    for capability in [
        CAP_VULKAN_MEMORY_MODEL,
        CAP_COOPERATIVE_MATRIX_KHR,
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
    ] {
        inst(&mut header, OP_CAPABILITY, &[capability]);
    }
    inst(
        &mut header,
        OP_EXTENSION,
        &literal(c"SPV_KHR_cooperative_matrix"),
    );
    let function = instructions.iter().position(|w| opcode(w) == OP_FUNCTION)?;
    for w in &instructions[caps..function] {
        match opcode(w) {
            OP_MEMORY_MODEL => inst(&mut header, OP_MEMORY_MODEL, &[0, MEM_MODEL_VULKAN]),
            OP_ENTRY_POINT => {
                header.extend_from_slice(&w[..3]);
                header.extend(literal(&entry(pass)));
                header.extend_from_slice(&w[12..]);
            }
            _ => header.extend_from_slice(w),
        }
    }
    let depth = if tensor { 32 } else { 16 };
    let width = if tensor { 8 } else { 16 };
    k.weights = k.matrix(k.byte, u32::from(tensor), depth, width);
    k.inputs = k.matrix(k.byte, u32::from(!tensor), depth, width);
    k.sum = k.matrix(i, 2, depth, width);
    k.zero = k.id();
    inst(&mut k.types, OP_CONSTANT, &[k.byte, k.zero, 0]);
    k.izero = k.id();
    inst(&mut k.types, OP_CONSTANT, &[i, k.izero, 0]);
    let mut constants = vec![None; words[3] as usize];
    for w in instructions.iter().filter(|w| opcode(w) == OP_CONSTANT) {
        constants[w[2] as usize] = Some(w[3]);
    }
    let first = instructions
        .iter()
        .position(|w| opcode(w) == OP_LOAD && w[3] == 3)?;
    let dynamic = k.dynamic;
    let slow = if dynamic {
        k.fallback(
            &instructions[function..],
            &instructions[first + 1..],
            boolean,
        )?
    } else {
        Vec::new()
    };
    let invocation = instructions[first][2];
    let [x, y, z] = [0, 1, 2].map(|axis| k.op(OP_COMPOSITE_EXTRACT, u, &[invocation, axis]));
    let zero = k.constant(0);
    let half = k.constant(16);
    let mask = k.constant(!31);
    let low = k.constant(15);
    let side = k.op(OP_BITWISE_AND, u, &[x, half]);
    k.left = k.op(OP_I_EQUAL, boolean, &[side, zero]);
    k.lane = k.op(OP_BITWISE_AND, u, &[x, low]);
    k.warp = tensor.then(|| tensor::Warp::new(&mut k, x, boolean));
    let start = k.op(OP_BITWISE_AND, u, &[x, mask]);
    let sx = k.scale(start, 4 * step);
    let sy = k.scale(y, pitch * step);
    let tile = k.op(OP_I_ADD, u, &[sx, sy]);

    if dynamic {
        k.channels(
            &instructions[first + 1..],
            &constants,
            pass,
            tile,
            pitch,
            offset,
        )?;
    } else {
        k.fixed(
            &instructions[first + 1..],
            &instructions[..function],
            &constants,
            down,
            find(OP_TYPE_POINTER, &[SC_FUNCTION, u]),
            tile,
            pitch,
            offset,
            z,
        )?;
    }
    header[3] = k.next;
    header.extend(k.types);
    header.extend(instructions[function..function + 2].concat());
    header.extend(k.variables);
    header.extend(instructions[function + 2..=first].concat());
    header.extend(k.body);
    header.extend(slow);
    Some((pass, header))
}

fn plane_stride(source: &[&[u32]], constants: &[Option<u32>]) -> Option<u32> {
    source
        .iter()
        .filter(|w| opcode(w) == OP_I_MUL)
        .filter_map(|w| constants[w[3] as usize])
        .find(|&n| n > 1_000_000)
        .map(|n| n / 4)
}

fn matrix_loop(src: &[&[u32]], cursor: usize) -> Option<(usize, usize, u32)> {
    let merge = cursor
        + src[cursor..]
            .iter()
            .position(|w| opcode(w) == OP_LOOP_MERGE && w[3] == 1)?;
    let start = merge.checked_sub(4)?;
    let label = src[merge][1];
    let end = merge
        + src[merge..]
            .iter()
            .position(|w| opcode(w) == OP_LABEL && w[1] == label)?;
    (opcode(src[start]) == OP_BRANCH).then_some((start, end, label))
}

fn external_offset(records: &[&[u32]], constants: &[Option<u32>], buffer: u32) -> Option<u32> {
    let address = records
        .iter()
        .find(|w| opcode(w) == OP_ACCESS_CHAIN && w[3] == buffer)?[5];
    let shifted = records
        .iter()
        .find(|w| opcode(w) == OP_SHIFT_RIGHT_LOGICAL && w[2] == address)?[3];
    let base = records
        .iter()
        .find(|w| opcode(w) == OP_I_ADD && w[2] == shifted)?[4];
    Some(constants[base as usize]? / 4)
}

impl Kernel {
    fn fallback(&mut self, func: &[&[u32]], core: &[&[u32]], boolean: u32) -> Option<Vec<u32>> {
        let local = func[1][1];
        let id = self.id();
        let delta = self.next - local;
        let mut slow = func[0].to_vec();
        slow[2] = id;
        for w in &func[1..] {
            slow.push(w[0]);
            for &n in &w[1..] {
                let n = if n >= local { n + delta } else { n };
                self.next = self.next.max(n + 1);
                slow.push(n);
            }
        }
        let gid = core
            .iter()
            .find(|w| opcode(w) == OP_ACCESS_CHAIN && w[3] == WORKGROUP_ID)?;
        let ptr = self.op(OP_ACCESS_CHAIN, gid[1], &gid[3..]);
        let z = self.op(OP_LOAD, self.u32_ty, &[ptr]);
        let zero = self.constant(0);
        let valid = self.op(OP_I_EQUAL, boolean, &[z, zero]);
        let fast = self.id();
        let other = self.id();
        inst(&mut self.body, OP_SELECTION_MERGE, &[fast, 0]);
        inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[valid, fast, other]);
        inst(&mut self.body, OP_LABEL, &[other]);
        self.op(OP_FUNCTION_CALL, func[0][1], &[id]);
        inst(&mut self.body, OP_RETURN, &[]);
        inst(&mut self.body, OP_LABEL, &[fast]);
        Some(slow)
    }

    fn parameter_bias(&mut self, offset: u32) -> Accumulator {
        if let Some(warp) = self.warp {
            return warp.parameter_bias(self, offset);
        }
        let zero = self.constant(0);
        let mut initial = self.op(OP_COMPOSITE_CONSTRUCT, self.sum, &[self.izero]);
        for j in 0..8 {
            let [even, odd] = [0, 1].map(|i| {
                let index = self.constant(offset + 2 * j + i);
                let ptr = self.op(
                    OP_ACCESS_CHAIN,
                    self.ptr,
                    &[CHANNEL_PARAMETERS, zero, index],
                );
                let val = self.op(OP_LOAD, self.u32_ty, &[ptr]);
                self.op(OP_BITCAST, self.i32_ty, &[val])
            });
            let c = self.select(even, odd);
            initial = self.op(OP_COMPOSITE_INSERT, self.sum, &[c, initial, j]);
        }
        Accumulator::Wave([initial; 2])
    }

    fn channels(
        &mut self,
        src: &[&[u32]],
        constants: &[Option<u32>],
        pass: usize,
        tile: u32,
        pitch: u32,
        offset: u32,
    ) -> Option<()> {
        let width = if pass == 11 { 2 } else { 4 };
        let ptr = src
            .iter()
            .find(|w| opcode(w) == OP_ACCESS_CHAIN && w[3] == WORKGROUP_ID)?[2];
        let zero = self.constant(0);
        let mut cursor = 0;
        let mut layers = vec![width / 2, width * 2, width];
        if matches!(pass, 9 | 11) {
            layers.push(width * 2);
        }
        for (layer, blocks) in layers.into_iter().enumerate() {
            let (start, end, label) = matrix_loop(src, cursor)?;
            let outer = src[cursor..start]
                .iter()
                .rposition(|w| opcode(w) == OP_LOOP_MERGE)?
                + cursor;
            let loc = src[cursor..outer]
                .iter()
                .rposition(|w| opcode(w) == OP_PHI)?
                + cursor;
            let group = src[loc][2];
            let insert = if layer == 3 {
                cursor
                    + src[cursor..loc]
                        .iter()
                        .position(|w| opcode(w) == OP_ACCESS_CHAIN && w[3] == TENSOR_SIZES)?
            } else {
                loc - 2
            };
            let source = &src[start..end];
            let init = &src[insert..start];
            let bias = external_offset(init, constants, CHANNEL_PARAMETERS)?;
            let weight = external_offset(source, constants, CHANNEL_PARAMETERS)?;
            for w in &src[cursor..insert] {
                if opcode(w) == OP_LOAD && w[3] == ptr {
                    inst(&mut self.body, OP_COPY_OBJECT, &[self.u32_ty, w[2], zero]);
                } else {
                    self.body.extend_from_slice(w);
                }
            }
            let count = self.constant(blocks * 4);
            let array = self.id();
            inst(&mut self.types, OP_TYPE_ARRAY, &[array, self.vector, count]);
            let ptr_ty = self.id();
            inst(
                &mut self.types,
                OP_TYPE_POINTER,
                &[ptr_ty, SC_FUNCTION, array],
            );
            let temp = self.id();
            inst(
                &mut self.variables,
                OP_VARIABLE,
                &[ptr_ty, temp, SC_FUNCTION],
            );
            let dest = init.iter().find(|w| {
                opcode(w) == OP_ACCESS_CHAIN && w.len() == if layer == 3 { 9 } else { 7 }
            })?;
            let vec_ptr = dest[1];
            let slot = dest[2];
            let groups = if layer == 2 { width * 2 } else { width };
            let mut inputs = Vec::new();
            if layer != 0 {
                let local = source
                    .iter()
                    .find(|w| opcode(w) == OP_ACCESS_CHAIN && w.len() == 7)?;
                for l in 0..groups {
                    let folded = layer == 2 || layer == 1 && l < width / 2;
                    inputs.push(self.activations(local[1], local[3], l, folded));
                }
            }
            for block in 0..blocks {
                let bias_offset = if layer == 3 {
                    block % (width / 2)
                } else {
                    block
                };
                let mut pair = self.parameter_bias(bias + 16 * bias_offset);
                if layer == 0 {
                    let plane = plane_stride(source, constants)?;
                    for row in 0..3 {
                        for col in 0..3 {
                            let base = offset / 4 + pitch * row + 4 * col + plane * block;
                            let data = [0, 1].map(|h| {
                                self.load(
                                    self.inputs,
                                    CHANNEL_INPUT,
                                    tile,
                                    base + h * 64,
                                    COLUMN,
                                    4,
                                )
                            });
                            let factor = self.load(
                                self.weights,
                                CHANNEL_PARAMETERS,
                                zero,
                                weight + 64 * ((3 * row + col) * blocks + block),
                                ROW,
                                4,
                            );
                            self.accumulate(&mut pair, factor, data);
                        }
                    }
                } else {
                    for (l, &data) in inputs.iter().enumerate() {
                        let base = weight + 64 * block * groups + 4 * l as u32;
                        let factor = self.load(
                            self.weights,
                            CHANNEL_PARAMETERS,
                            zero,
                            base,
                            ROW,
                            groups * 4,
                        );
                        self.accumulate(&mut pair, factor, data);
                    }
                }
                let slots = [0, 1, 2, 3].map(|j| {
                    let index = self.constant(block * 4 + j);
                    self.op(OP_ACCESS_CHAIN, vec_ptr, &[temp, index])
                });
                self.write(pair, &slots, layer < 2);
            }
            self.body.extend(init.concat());
            let group = if layer == 3 {
                let mut phis = init.iter().filter(|w| opcode(w) == OP_PHI);
                let row = phis.next()?[2];
                let col = phis.next()?[2];
                let y = self.scale(row, width * 4);
                let x = self.scale(col, width * 2);
                let base = self.op(OP_I_ADD, self.u32_ty, &[x, y]);
                self.op(OP_I_ADD, self.u32_ty, &[base, group])
            } else {
                group
            };
            let addr = self.op(OP_ACCESS_CHAIN, vec_ptr, &[temp, group]);
            let value = self.op(OP_LOAD, self.vector, &[addr]);
            inst(&mut self.body, OP_STORE, &[slot, value]);
            inst(&mut self.body, OP_BRANCH, &[label]);
            cursor = end;
        }
        self.body.extend(src[cursor..].concat());
        Some(())
    }
}

impl Kernel {
    fn fixed(
        &mut self,
        instructions: &[&[u32]],
        declarations: &[&[u32]],
        constants: &[Option<u32>],
        down: bool,
        word_ptr: Option<u32>,
        base_tile: u32,
        pitch: u32,
        offset: u32,
        z: u32,
    ) -> Option<()> {
        let mut cursor = 0;
        for layer in 0..if down { 1 } else { 3 } {
            let (start, end, label) = matrix_loop(instructions, cursor)?;
            if opcode(instructions[start - 1]) != 62 {
                return None;
            }
            let source = &instructions[start..end];
            self.body.extend(instructions[cursor..start].concat());
            let target = instructions[start - 2][3];
            let slots: Vec<_> = instructions[cursor..start]
                .iter()
                .filter(|w| opcode(w) == OP_ACCESS_CHAIN && w[3] == target)
                .map(|w| w[2])
                .collect();
            let blocks = slots.len() as u32 / 4;
            if !(1..=4).contains(&blocks) || !slots.len().is_multiple_of(4) {
                return None;
            }
            let mut accumulators: Vec<_> =
                slots.chunks_exact(4).map(|s| self.bias(s)).collect();
            if down {
                let groups = blocks / 2;
                let channel_stride = groups * 4;
                let weight_col = blocks * 16 * channel_stride;
                let parameters = self.scale(z, weight_col);
                let weight = external_offset(source, constants, PARAMETERS)?;
                let plane = if groups == 2 {
                    plane_stride(source, constants)?
                } else {
                    0
                };
                for row in 0..2 {
                    for col in 0..2 {
                        for group in 0..groups {
                            let base =
                                offset / 4 + pitch * (row + 1) + 4 * (col + 1) + plane * group;
                            let data = [0, 1].map(|h| {
                                self.load(
                                    self.inputs,
                                    SCRATCH,
                                    base_tile,
                                    base + h * 128,
                                    COLUMN,
                                    8,
                                )
                            });
                            for (b, pair) in accumulators.iter_mut().enumerate() {
                                let base = weight
                                    + weight_col * (2 * row + col)
                                    + group * 4
                                    + b as u32 * 16 * channel_stride;
                                let factor = self.load(
                                    self.weights,
                                    PARAMETERS,
                                    parameters,
                                    base,
                                    ROW,
                                    channel_stride,
                                );
                                self.accumulate(pair, factor, data);
                            }
                        }
                    }
                }
            } else {
                let weights = source.iter().find(|w| {
                    opcode(w) == OP_STORE
                        && declarations.iter().any(|v| {
                            opcode(v) == OP_CONSTANT_COMPOSITE && v[2] == w[2] && v.len() > 100
                        })
                })?;
                let param_ptr = word_ptr?;
                if layer == 0 {
                    self.body.extend_from_slice(weights);
                    for row in 0..3 {
                        for col in 0..3 {
                            let base = offset / 4 + pitch * row + 4 * col;
                            let data = [0, 1].map(|h| {
                                self.load(self.inputs, SCRATCH, base_tile, base + h * 64, COLUMN, 4)
                            });
                            let factor =
                                self.embedded(param_ptr, weights[1], 64 * (3 * row + col), 4);
                            self.accumulate(&mut accumulators[0], factor, data);
                        }
                    }
                } else {
                    let local = source
                        .iter()
                        .find(|w| opcode(w) == OP_ACCESS_CHAIN && w.len() == 7)?;
                    let groups = if layer == 1 { blocks / 2 } else { blocks * 2 };
                    let table = declarations
                        .iter()
                        .find(|w| opcode(w) == OP_CONSTANT_COMPOSITE && w[2] == weights[2])?;
                    let packed = self.arrange(table, constants, groups, layer)?;
                    inst(&mut self.body, OP_STORE, &[weights[1], packed]);
                    for group in 0..groups {
                        let data =
                            self.activations(local[1], local[3], group, layer == 2 || group == 0);
                        for (b, pair) in accumulators.iter_mut().enumerate() {
                            let factor = self.embedded(
                                param_ptr,
                                weights[1],
                                64 * b as u32 * groups + group * 4,
                                groups * 4,
                            );
                            self.accumulate(pair, factor, data);
                        }
                    }
                }
            }
            for (pair, out) in accumulators.into_iter().zip(slots.chunks_exact(4)) {
                self.write(pair, out, !down && layer < 2);
            }
            inst(&mut self.body, OP_BRANCH, &[label]);
            cursor = end;
        }
        self.body.extend(instructions[cursor..].concat());
        Some(())
    }
}

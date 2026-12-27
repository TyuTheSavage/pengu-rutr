use super::*;

struct Operands {
    weights: [u32; 2],
    inputs: [[u32; 2]; 2],
}

pub(super) struct Tile {
    sums: [[u32; 2]; 2],
    pending: Option<Operands>,
}

impl Tile {
    pub(super) fn accumulate(&mut self, k: &mut Kernel, weights: [u32; 2], inputs: [[u32; 2]; 2]) {
        let next = Operands { weights, inputs };
        if let Some(first) = self.pending.take() {
            let weights = [0, 1].map(|bank| {
                k.packed_matrix(k.weights, [first.weights[bank], next.weights[bank]])
            });
            let pixels = [0, 1].map(|row| {
                let [a, b] = first.inputs[row];
                let [c, d] = next.inputs[row];
                k.packed_matrix(k.inputs, [a, b, c, d])
            });
            self.multiply(k, pixels, weights);
        } else {
            self.pending = Some(next);
        }
    }

    fn multiply(&mut self, k: &mut Kernel, pixels: [u32; 2], weights: [u32; 2]) {
        for (row, sums) in pixels.into_iter().zip(&mut self.sums) {
            for (block, sum) in weights.into_iter().zip(sums) {
                *sum = k.op(
                    OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
                    k.sum,
                    &[row, block, *sum, SIGNED_ABCD],
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Transpose {
    send: [u32; 2],
    lanes: [u32; 4],
    receive: [u32; 2],
}

impl Transpose {
    fn permute(k: &mut Kernel, mut v: [u32; 4], bits: [u32; 2]) -> [u32; 4] {
        for (i, bit) in bits.into_iter().enumerate() {
            v = std::array::from_fn(|j| {
                k.op(OP_SELECT, k.i32_ty, &[bit, v[j], v[j ^ (1 << i)]])
            });
        }
        v
    }

    fn apply(self, k: &mut Kernel, words: [u32; 4]) -> [u32; 4] {
        let send = Self::permute(k, words, self.send);
        let scope = k.constant(SCOPE_SUBGROUP);
        let received = std::array::from_fn(|i| {
            k.op(OP_GROUP_NON_UNIFORM_SHUFFLE, k.i32_ty, &[scope, send[i], self.lanes[i]])
        });
        Self::permute(k, received, self.receive)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Warp {
    short_weights: u32,
    short_inputs: u32,
    row: u32,
    col: u32,
    to_tensor: Transpose,
    to_pixels: Transpose,
}

impl Warp {
    pub(super) fn new(k: &mut Kernel, x: u32, boolean: u32) -> Self {
        let zero = k.constant(0);
        let mask = k.constant(31);
        let lane = k.op(OP_BITWISE_AND, k.u32_ty, &[x, mask]);
        let [b0, b1, b3, b4] = [1, 2, 8, 16].map(|bit| {
            let mask = k.constant(bit);
            let part = k.op(OP_BITWISE_AND, k.u32_ty, &[lane, mask]);
            k.op(OP_I_EQUAL, boolean, &[part, zero])
        });
        let lo = [b0, b1];
        let hi = [b3, b4];
        let two = k.constant(2);
        let three = k.constant(3);
        let seven = k.constant(7);
        let row = k.op(OP_SHIFT_RIGHT_LOGICAL, k.u32_ty, &[lane, two]);
        let col = k.op(OP_BITWISE_AND, k.u32_ty, &[lane, three]);
        let pixel = k.op(OP_BITWISE_AND, k.u32_ty, &[lane, seven]);
        let first = k.scale(pixel, 4);
        let group = k.op(OP_SHIFT_RIGHT_LOGICAL, k.u32_ty, &[lane, three]);
        let pixel_lane = k.op(OP_BITWISE_OR, k.u32_ty, &[first, group]);
        let offset = k.scale(col, 8);
        let tensor_lane = k.op(OP_BITWISE_OR, k.u32_ty, &[row, offset]);
        let to_tensor = Transpose {
            send: hi,
            lanes: [0, 8, 16, 24].map(|bit| {
                let mask = k.constant(bit);
                k.op(OP_BITWISE_XOR, k.u32_ty, &[tensor_lane, mask])
            }),
            receive: lo,
        };
        let to_pixels = Transpose {
            send: lo,
            lanes: [0, 1, 2, 3].map(|bit| {
                let mask = k.constant(bit);
                k.op(OP_BITWISE_XOR, k.u32_ty, &[pixel_lane, mask])
            }),
            receive: hi,
        };
        let short_weights = k.matrix(k.byte, 1, 16, 8);
        let short_inputs = k.matrix(k.byte, 0, 16, 8);
        Self { short_weights, short_inputs, row, col, to_tensor, to_pixels }
    }

    pub(super) fn load(
        self,
        k: &mut Kernel,
        ptr: u32,
        buffer: u32,
        base: Option<u32>,
        offset: u32,
        stride: u32,
    ) -> Fragment {
        let row = k.scale(self.row, stride);
        let mut at = k.op(OP_I_ADD, k.u32_ty, &[row, self.col]);
        if let Some(base) = base {
            at = k.op(OP_I_ADD, k.u32_ty, &[at, base]);
        }
        let zero = k.constant(0);
        Fragment::Words([0, 8].map(|n| {
            let index = k.add(at, offset + n * stride);
            let cell = if base.is_some() {
                k.op(OP_ACCESS_CHAIN, ptr, &[buffer, zero, index])
            } else {
                k.op(OP_ACCESS_CHAIN, ptr, &[buffer, index])
            };
            k.op(OP_LOAD, k.u32_ty, &[cell])
        }))
    }

    pub(super) fn activations(self, k: &mut Kernel, words: [u32; 4], folded: bool) -> [Fragment; 2] {
        let words = if folded {
            let [[a, b], [c, d]] = [0, 1].map(|i| {
                let here = k.select(words[i], words[i + 2]);
                let send = k.select(words[i + 2], words[i]);
                let there = k.exchange(send);
                let even = k.select(here, there);
                let odd = k.select(there, here);
                if k.dynamic {
                    let even = k.op(OP_BITCAST, k.packed, &[even]);
                    let odd = k.op(OP_BITCAST, k.packed, &[odd]);
                    [0, 2].map(|j| {
                        let zip = k.op(OP_VECTOR_SHUFFLE, k.packed, &[even, odd, j, j + 4, j + 1, j + 5]);
                        k.op(OP_BITCAST, k.i32_ty, &[zip])
                    })
                } else {
                    [even, odd]
                }
            });
            if k.dynamic { [a, b, c, d] } else { [a, c, b, d] }
        } else {
            words
        };
        let [a, b, c, d] = self.to_tensor.apply(k, words);
        [Fragment::Words([a, b]), Fragment::Words([c, d])]
    }

    fn broadcast(k: &mut Kernel, [a, b, c, d]: [u32; 4]) -> Accumulator {
        let sums = [[a, b], [c, d]].map(|[x, y]| {
            let mut sum = k.op(OP_COMPOSITE_CONSTRUCT, k.sum, &[k.izero]);
            for (i, value) in [x, y, x, y].into_iter().enumerate() {
                sum = k.op(OP_COMPOSITE_INSERT, k.sum, &[value, sum, i as u32]);
            }
            sum
        });
        Accumulator::Warp(Tile { sums: [sums; 2], pending: None })
    }

    pub(super) fn parameter_bias(self, k: &mut Kernel, offset: u32) -> Accumulator {
        let zero = k.constant(0);
        let base = k.scale(self.col, 2);
        let values = [0, 1, 8, 9].map(|i| {
            let index = k.add(base, offset + i);
            let ptr = k.op(OP_ACCESS_CHAIN, k.ptr, &[CHANNEL_PARAMETERS, zero, index]);
            let val = k.op(OP_LOAD, k.u32_ty, &[ptr]);
            k.op(OP_BITCAST, k.i32_ty, &[val])
        });
        Self::broadcast(k, values)
    }

    pub(super) fn bias(self, k: &mut Kernel, slots: &[u32]) -> Accumulator {
        let vectors = [0, 1, 2, 3].map(|j| k.op(OP_LOAD, k.vector, &[slots[j]]));
        let [b0, b1] = self.to_pixels.send;
        let values = [0, 1, 8, 9].map(|base| {
            let [a, b] = [0, 4].map(|offset| {
                let vector = vectors[(base + offset) / 4];
                let [even, odd] = [0, 2].map(|i| {
                    k.op(OP_COMPOSITE_EXTRACT, k.i32_ty, &[vector, (base as u32 & 1) + i])
                });
                k.op(OP_SELECT, k.i32_ty, &[b0, even, odd])
            });
            k.op(OP_SELECT, k.i32_ty, &[b1, a, b])
        });
        Self::broadcast(k, values)
    }
}

impl Tile {
    pub(super) fn write(mut self, k: &mut Kernel, slots: &[u32], folded: bool) {
        let warp = k.warp.unwrap();
        if let Some(last) = self.pending.take() {
            let weights = last.weights.map(|word| k.packed_matrix(warp.short_weights, [word]));
            let pixels = last.inputs.map(|words| k.packed_matrix(warp.short_inputs, words));
            self.multiply(k, pixels, weights);
        }
        let mut out = [0; 16];
        for bank in 0..2 {
            for fixed in 0..2 {
                let values = [0, 1, 2, 3].map(|axis| {
                    let (pixel, channel) = if folded { (fixed, axis >> 1) } else { (axis >> 1, fixed) };
                    let index = 2 * (axis & 1) + channel;
                    k.op(OP_COMPOSITE_EXTRACT, k.i32_ty, &[self.sums[pixel][bank], index as u32])
                });
                for (col, value) in warp.to_pixels.apply(k, values).into_iter().enumerate() {
                    let index = if folded { 8 * fixed + 4 * bank + col } else { 8 * bank + 2 * col + fixed };
                    out[index] = value;
                }
            }
        }
        for (&slot, values) in slots.iter().zip(out.chunks_exact(4)) {
            let result = k.op(OP_COMPOSITE_CONSTRUCT, k.vector, values);
            inst(&mut k.body, OP_STORE, &[slot, result]);
        }
    }
}

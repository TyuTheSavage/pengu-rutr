use super::builder::Builder;
use super::ops::*;

#[derive(Clone, Copy, Default)]
pub(crate) struct LowBits {
    known: u8,
    value: u8,
}

impl LowBits {
    fn new(known: u8, value: u8) -> Self {
        Self { known: known & 15, value: value & known & 15 }
    }

    fn common(self, other: Self) -> Self {
        Self::new(self.known & other.known & !(self.value ^ other.value), self.value)
    }

    fn zeros(self) -> u32 {
        (self.value | !self.known).trailing_zeros()
    }

    fn arithmetic(self, other: Self, op: u32) -> Self {
        let bits = (self.known & other.known).trailing_ones();
        let (bits, value) = match op {
            OP_I_ADD => (bits, self.value.wrapping_add(other.value)),
            OP_I_SUB => (bits, self.value.wrapping_sub(other.value)),
            _ => (bits.max(self.zeros() + other.zeros()).min(4), self.value.wrapping_mul(other.value)),
        };
        Self::new((1 << bits) - 1, value)
    }
}

impl Builder {
    fn low_bits(&self, id: u32) -> LowBits {
        self.address_bits.as_ref().and_then(|v| v.get(id as usize)).copied().unwrap_or_default()
    }

    pub(crate) fn alignment(&self, id: u32) -> u32 {
        1 << self.low_bits(id).zeros()
    }

    pub(crate) fn record_imad_bits(&mut self, id: u32, a: u32, b: u32, c: u32) {
        let product = self.low_bits(a).arithmetic(self.low_bits(b), OP_I_MUL);
        self.save_low_bits(id, product.arithmetic(self.low_bits(c), OP_I_ADD));
    }

    pub(crate) fn record_low_bits(&mut self, id: u32, op: u32, args: &[u32]) {
        let get = |i: usize| self.low_bits(args[i]);
        let result = match op {
            OP_CONSTANT => LowBits::new(15, args[0] as u8),
            OP_U_CONVERT | OP_S_CONVERT | OP_BITCAST | OP_COPY_OBJECT => get(0),
            OP_COMPOSITE_CONSTRUCT if !args.is_empty() => get(0),
            OP_COMPOSITE_EXTRACT if args[1..].iter().all(|&i| i == 0) => get(0),
            OP_I_ADD | OP_I_SUB | OP_I_MUL => get(0).arithmetic(get(1), op),
            OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR => {
                let (a, b) = (get(0), get(1));
                let both = a.known & b.known;
                match op {
                    OP_BITWISE_AND => LowBits::new(both | (a.known ^ a.value) | (b.known ^ b.value), a.value & b.value),
                    OP_BITWISE_OR => LowBits::new(both | a.value | b.value, a.value | b.value),
                    _ => LowBits::new(both, a.value ^ b.value),
                }
            }
            OP_NOT => LowBits::new(get(0).known, !get(0).value),
            OP_SHIFT_LEFT_LOGICAL => {
                let Some(shift) = self.const_u32_val(args[1]) else { return };
                let shift = shift.min(4);
                let a = get(0);
                LowBits::new((a.known << shift) | ((1 << shift) - 1), a.value << shift)
            }
            OP_SELECT => get(1).common(get(2)),
            OP_PHI => args.chunks_exact(2).map(|pair| self.low_bits(pair[0])).reduce(LowBits::common).unwrap_or_default(),
            _ => return,
        };
        self.save_low_bits(id, result);
    }

    fn save_low_bits(&mut self, id: u32, result: LowBits) {
        if result.known != 0 && let Some(values) = &mut self.address_bits {
            values.resize(id as usize + 1, LowBits::default());
            values[id as usize] = result;
        }
    }
}

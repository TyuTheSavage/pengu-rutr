use super::{LSHL_ADD, LSHL_REV, WAIT_LGKM, int, mov, replace, v, vop2, vop3, write};

const BARRIER: u32 = 0xbf8a_0000;
const WRITE_PAIR: u32 = 0xd800_0000 | (0x00e << 18) | (64 << 8);
const READ_PAIR: u32 = 0xd800_0000 | (0x037 << 18) | (64 << 8);
const ADD_NC: u32 = 0x025;
const OR: u32 = 0x01c;
const AND: u32 = 0x01b;
const MED3: u32 = 0x158;
const RCP: u32 = 0x1aa;
const FMA: u32 = 0x14b;
const CMP_LT: u32 = 0x001;
const CNDMASK: u32 = 0x001;
const CNDMASK_E64: u32 = 0x101;
const ADD: u32 = 0x003;
const MUL: u32 = 0x008;
const ONE: u32 = 0xf2;
const VCC: u32 = 0x6a;
const ABS: u32 = 1 << 8;
const NEG: u32 = 1 << 29;
const INVERSE_Z: u32 = 2;
const LIMIT: u32 = 3;
const COUNT: u32 = 4;

struct Tile {
    last_tap: usize,
    gate: usize,
    value: u32,
    depth: u32,
    saved: u32,
    address: u32,
    columns: [u32; 3],
    rows: [u32; 3],
    pairs: [u32; 8],
}

const FULL: Tile = Tile {
    last_tap: 0x23f4,
    gate: 0x242c,
    value: 12,
    depth: 8,
    saved: 31,
    address: 15,
    columns: [5, 6, 7],
    rows: [8, 9, 19],
    pairs: [10, 13, 17, 21, 23, 25, 27, 29],
};

const PACKED: Tile = Tile {
    last_tap: 0x2474,
    gate: 0x24ac,
    value: 6,
    depth: 9,
    saved: 37,
    address: 36,
    columns: [5, 7, 8],
    rows: [11, 12, 13],
    pairs: [14, 18, 20, 24, 26, 28, 30, 32],
};

fn neighbours(ops: &mut Vec<u32>, regs: [u32; 3], axis: u32, packed_x: bool) {
    let [lo, mid, hi] = regs;
    let (local, step, max) = if packed_x { (10, 1, 3) } else { (axis, 2, 7) };
    ops.push(vop2(ADD_NC, lo, 0xc0 + step, local));
    ops.push(vop2(ADD_NC, hi, int(step), local));
    ops.push(mov(mid, v(axis)));
    if packed_x {
        ops.push(vop2(AND, mid, int(4), axis));
    }
    for dst in [lo, hi] {
        ops.extend(vop3(MED3, dst, v(dst), int(0), int(max)));
        if packed_x {
            ops.push(vop2(OR, dst, v(mid), dst));
        }
    }
    if packed_x {
        ops.push(mov(mid, v(axis)));
    }
    for reg in regs {
        ops.push(vop2(LSHL_REV, reg, int(if axis == 0 { 2 } else { 5 }), reg));
    }
}

pub(super) fn filter(code: &mut [u8], packed: bool) {
    let t = if packed { &PACKED } else { &FULL };
    let gate = u32::from_le_bytes(code[t.gate..t.gate + 4].try_into().unwrap());
    code.copy_within(t.last_tap..t.gate, t.last_tap + 4);
    write(code, t.last_tap, &[mov(t.saved, v(t.depth))]);
    let from = t.gate + 4;
    let end = t.gate + 0x378;
    let mut ops = Vec::with_capacity(152);
    ops.extend(vop3(LSHL_ADD, t.address, v(1), int(3), v(0)));
    ops.push(vop2(LSHL_REV, t.address, int(2), t.address));
    ops.extend([WRITE_PAIR, t.address | t.value << 8 | t.saved << 16]);
    ops.extend([WAIT_LGKM, BARRIER, gate]);
    let skip = (end - from) / 4 - ops.len() - 1;
    ops.push(0xbf88_0000 | skip as u32);
    let [a, b] = vop3(RCP, INVERSE_Z, v(t.saved), 0, 0);
    ops.extend([a | ABS, b]);
    ops.extend([mov(LIMIT, 0xff), 0.0025f32.to_bits(), mov(COUNT, ONE)]);
    neighbours(&mut ops, t.columns, 0, packed);
    neighbours(&mut ops, t.rows, 1, false);
    let [left, x, right] = t.columns;
    let [up, y, down] = t.rows;
    let taps = [(left, y), (right, y), (x, down), (x, up), (left, up), (right, down), (left, down), (right, up)];
    for (pair, (col, row)) in t.pairs.into_iter().zip(taps) {
        ops.push(vop2(ADD_NC, pair, v(row), col));
        ops.extend([READ_PAIR, pair | pair << 24]);
    }
    ops.push(WAIT_LGKM);
    for value in t.pairs {
        let depth = value + 1;
        let [a, b] = vop3(FMA, depth, v(depth), v(INVERSE_Z), ONE);
        ops.extend([a | ABS, b | NEG]);
        let [a, b] = vop3(CMP_LT, VCC, v(depth), v(LIMIT), 0);
        ops.extend([a | ABS, b]);
        ops.push(vop2(CNDMASK, value, int(0), value));
        ops.push(vop2(ADD, t.value, v(value), t.value));
        ops.extend(vop3(CNDMASK_E64, depth, int(0), ONE, VCC));
        ops.push(vop2(ADD, COUNT, v(depth), COUNT));
    }
    ops.extend(vop3(RCP, COUNT, v(COUNT), 0, 0));
    ops.push(vop2(MUL, t.value, v(COUNT), t.value));
    replace(code, from, end, &ops);
}

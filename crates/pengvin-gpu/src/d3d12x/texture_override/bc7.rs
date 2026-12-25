//! BC7 on the CPU: every mode decodes; the encoder writes mode 6 only (one subset, RGBA 7.7.7.7
//! endpoints with a p-bit each, 4-bit indices), which is enough for the eye textures' iris blocks
//! and never produces the reserved mode bytes.
//!
//! Tables and bit layout follow the D3D11 BC7 format (partition, anchor and weight tables are the
//! format's own).

pub use super::bc1::Rgba;

/// Bytes per 4x4 block.
pub const BLOCK: usize = 16;

/// Two-subset partitions: bit `i` is texel `i`'s subset.
const P2: [u16; 64] = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800,
    0xffe8, 0xff00, 0xfff0, 0xf000, 0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce,
    0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c, 0xaaaa, 0xf0f0, 0x5a5a, 0x33cc,
    0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718,
    0xccf0, 0x0fcc, 0x7744, 0xee22,
];

/// Three-subset partitions: texel `i`'s subset.
const P3: [[u8; 16]; 64] = [
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
    [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
    [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
    [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
    [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
    [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
    [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
    [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
    [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
    [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
    [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
    [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
    [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
    [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
    [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
    [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
    [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
    [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
    [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
    [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
    [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
    [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
    [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
];

/// Anchor texel of subset 1 in a two-subset partition.
const A2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// Anchor texels of subsets 1 and 2 in a three-subset partition.
const A3: [[u8; 64]; 2] = [
    [
        3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6,
        8, 5, 15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8,
        5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
    ],
    [
        15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3,
        15, 6, 10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3,
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
    ],
];

const W2: [u16; 4] = [0, 21, 43, 64];
const W3: [u16; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const W4: [u16; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

fn weights(bits: u32) -> &'static [u16] {
    match bits {
        2 => &W2,
        3 => &W3,
        _ => &W4,
    }
}

fn interpolate(a: u8, b: u8, w: u16) -> u8 {
    (((64 - w) * u16::from(a) + w * u16::from(b) + 32) >> 6) as u8
}

/// One mode's shape.
struct Mode {
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    selector_bit: bool,
    colour_bits: u32,
    alpha_bits: u32,
    /// One p-bit per endpoint.
    endpoint_p: bool,
    /// One p-bit per subset, shared by its two endpoints.
    shared_p: bool,
    index_bits: u32,
    index2_bits: u32,
}

#[allow(clippy::too_many_arguments)] // one per column of the format's mode table
const fn mode(
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    selector_bit: bool,
    colour_bits: u32,
    alpha_bits: u32,
    endpoint_p: bool,
    shared_p: bool,
    index_bits: u32,
    index2_bits: u32,
) -> Mode {
    Mode {
        subsets,
        partition_bits,
        rotation_bits,
        selector_bit,
        colour_bits,
        alpha_bits,
        endpoint_p,
        shared_p,
        index_bits,
        index2_bits,
    }
}

const MODES: [Mode; 8] = [
    mode(3, 4, 0, false, 4, 0, true, false, 3, 0),
    mode(2, 6, 0, false, 6, 0, false, true, 3, 0),
    mode(3, 6, 0, false, 5, 0, false, false, 2, 0),
    mode(2, 6, 0, false, 7, 0, true, false, 2, 0),
    mode(1, 0, 2, true, 5, 6, false, false, 2, 3),
    mode(1, 0, 2, false, 7, 8, false, false, 2, 2),
    mode(1, 0, 0, false, 7, 7, true, false, 4, 0),
    mode(2, 6, 0, false, 5, 5, true, false, 2, 0),
];

struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let out = (self.v >> self.at) as u32 & ((1u32 << n) - 1);
        self.at += n;
        out
    }
}

/// Widens an `n`-bit value to 8 bits by repeating its top bits.
fn widen(v: u32, n: u32) -> u8 {
    let v = v << (8 - n);
    (v | v >> n) as u8
}

fn subset_of(m: &Mode, partition: usize, texel: usize) -> usize {
    match m.subsets {
        2 => usize::from(P2[partition] >> texel & 1 == 1),
        3 => usize::from(P3[partition][texel]),
        _ => 0,
    }
}

fn is_anchor(m: &Mode, partition: usize, texel: usize) -> bool {
    texel == 0
        || match m.subsets {
            2 => usize::from(A2[partition]) == texel,
            3 => usize::from(A3[0][partition]) == texel || usize::from(A3[1][partition]) == texel,
            _ => false,
        }
}

/// Decodes one block; a reserved mode (first byte 0) decodes to transparent black, as the
/// format says.
pub fn decode_block(block: &[u8; BLOCK]) -> [Rgba; 16] {
    let mut bits = Bits { v: u128::from_le_bytes(*block), at: 0 };
    let Some(index) = (0..8).find(|&i| block[0] >> i & 1 == 1) else {
        return [[0; 4]; 16];
    };
    bits.at = index + 1;
    let m = &MODES[index as usize];
    let partition = bits.take(m.partition_bits) as usize;
    let rotation = bits.take(m.rotation_bits);
    let selector = m.selector_bit && bits.take(1) == 1;

    // endpoints[subset * 2 + end][channel], as read (before the p-bits)
    let ends = m.subsets * 2;
    let mut raw = [[0u32; 4]; 6];
    for c in 0..3 {
        for e in raw.iter_mut().take(ends) {
            e[c] = bits.take(m.colour_bits);
        }
    }
    for e in raw.iter_mut().take(ends) {
        e[3] = bits.take(m.alpha_bits);
    }
    let mut p = [0u32; 6];
    if m.endpoint_p {
        for v in p.iter_mut().take(ends) {
            *v = bits.take(1);
        }
    } else if m.shared_p {
        for s in 0..m.subsets {
            let v = bits.take(1);
            p[s * 2] = v;
            p[s * 2 + 1] = v;
        }
    }
    let with_p = m.endpoint_p || m.shared_p;
    let mut end = [[0u8; 4]; 6];
    for e in 0..ends {
        for c in 0..4 {
            let n = if c < 3 { m.colour_bits } else { m.alpha_bits };
            end[e][c] = match (n, with_p) {
                (0, _) => 255,
                (n, true) => widen(raw[e][c] << 1 | p[e], n + 1),
                (n, false) => widen(raw[e][c], n),
            };
        }
    }

    let mut idx = [0u32; 16];
    for (t, v) in idx.iter_mut().enumerate() {
        let n = m.index_bits - u32::from(is_anchor(m, partition, t));
        *v = bits.take(n);
    }
    let mut idx2 = [0u32; 16];
    if m.index2_bits > 0 {
        for (t, v) in idx2.iter_mut().enumerate() {
            *v = bits.take(m.index2_bits - u32::from(t == 0));
        }
    }

    std::array::from_fn(|t| {
        let s = subset_of(m, partition, t);
        let (a, b) = (end[s * 2], end[s * 2 + 1]);
        let (ci, cw, ai, aw) = if m.index2_bits == 0 {
            (idx[t], m.index_bits, idx[t], m.index_bits)
        } else if selector {
            (idx2[t], m.index2_bits, idx[t], m.index_bits)
        } else {
            (idx[t], m.index_bits, idx2[t], m.index2_bits)
        };
        let (cw, aw) = (weights(cw)[ci as usize], weights(aw)[ai as usize]);
        let mut px: Rgba = [
            interpolate(a[0], b[0], cw),
            interpolate(a[1], b[1], cw),
            interpolate(a[2], b[2], cw),
            interpolate(a[3], b[3], aw),
        ];
        match rotation {
            1 => px.swap(0, 3),
            2 => px.swap(1, 3),
            3 => px.swap(2, 3),
            _ => {}
        }
        px
    })
}

/// Decodes `bw` x `bh` blocks (row by row) into texels, `4 * bw` wide.
pub fn decode(blocks: &[u8], bw: usize, bh: usize) -> Option<Vec<Rgba>> {
    if blocks.len() < bw * bh * BLOCK {
        return None;
    }
    let w = bw * 4;
    let mut out = vec![[0u8; 4]; w * bh * 4];
    for by in 0..bh {
        for bx in 0..bw {
            let at = (by * bw + bx) * BLOCK;
            let block: &[u8; BLOCK] = blocks[at..at + BLOCK].try_into().ok()?;
            let px = decode_block(block);
            for y in 0..4 {
                let row = (by * 4 + y) * w + bx * 4;
                out[row..row + 4].copy_from_slice(&px[y * 4..y * 4 + 4]);
            }
        }
    }
    Some(out)
}

fn err(a: &Rgba, b: &Rgba) -> u32 {
    (0..4).map(|c| (i32::from(a[c]) - i32::from(b[c])).pow(2) as u32).sum()
}

/// An endpoint (8-bit RGBA) quantised to 7 bits per channel and a p-bit, the p-bit picked for
/// the smaller error, alpha counting four times (an eye's alpha is its iris mask):
/// `(7-bit values, p)`.
fn quantise(e: [f32; 4]) -> ([u32; 4], u32) {
    let mut best = ([0; 4], 0, f32::MAX);
    for p in 0..2u32 {
        let mut q = [0u32; 4];
        let mut d = 0.0;
        for c in 0..4 {
            let v = ((e[c] - p as f32) / 2.0).round().clamp(0.0, 127.0) as u32;
            q[c] = v;
            d += (e[c] - (v << 1 | p) as f32).powi(2) * if c == 3 { 4.0 } else { 1.0 };
        }
        if d < best.2 {
            best = (q, p, d);
        }
    }
    (best.0, best.1)
}

fn unquantise(q: [u32; 4], p: u32) -> Rgba {
    q.map(|v| (v << 1 | p) as u8)
}

/// The best index per texel for two endpoints, and the summed error.
fn indices(a: Rgba, b: Rgba, px: &[Rgba; 16]) -> ([u32; 16], u32) {
    let pal: [Rgba; 16] =
        std::array::from_fn(|i| std::array::from_fn(|c| interpolate(a[c], b[c], W4[i])));
    let mut out = [0; 16];
    let mut total = 0;
    for (t, c) in px.iter().enumerate() {
        let (i, e) = pal.iter().enumerate().map(|(i, p)| (i, err(p, c))).min_by_key(|&(_, e)| e).unwrap_or((0, 0));
        out[t] = i as u32;
        total += e;
    }
    (out, total)
}

/// Endpoints along the texels' principal axis (RGBA), spanning their projections.
fn fit(px: &[Rgba; 16]) -> ([f32; 4], [f32; 4]) {
    let f = |p: &Rgba| p.map(f32::from);
    let mean = {
        let mut m = [0f32; 4];
        for p in px {
            for c in 0..4 {
                m[c] += f32::from(p[c]) / 16.0;
            }
        }
        m
    };
    let mut cov = [[0f32; 4]; 4];
    for p in px {
        let d = f(p);
        for i in 0..4 {
            for j in 0..4 {
                cov[i][j] += (d[i] - mean[i]) * (d[j] - mean[j]);
            }
        }
    }
    // Start from the widest channel's covariance row, then power iterations.
    let widest = (0..4).max_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b])).unwrap_or(0);
    let mut axis = cov[widest];
    for _ in 0..6 {
        let next: [f32; 4] = std::array::from_fn(|i| (0..4).map(|j| cov[i][j] * axis[j]).sum());
        let len = next.iter().map(|v| v * v).sum::<f32>().sqrt();
        if len < 1e-6 {
            break;
        }
        axis = next.map(|v| v / len);
    }
    let len = axis.iter().map(|v| v * v).sum::<f32>().sqrt();
    if len < 1e-6 {
        return (mean, mean);
    }
    let axis = axis.map(|v| v / len);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for p in px {
        let t: f32 = (0..4).map(|c| (f32::from(p[c]) - mean[c]) * axis[c]).sum();
        lo = lo.min(t);
        hi = hi.max(t);
    }
    let at = |t: f32| std::array::from_fn(|c| (mean[c] + axis[c] * t).clamp(0.0, 255.0));
    (at(lo), at(hi))
}

/// Least-squares endpoints for fixed indices.
fn refine(px: &[Rgba; 16], idx: &[u32; 16]) -> Option<([f32; 4], [f32; 4])> {
    let (mut aa, mut ab, mut bb) = (0f32, 0f32, 0f32);
    let (mut ax, mut bx) = ([0f32; 4], [0f32; 4]);
    for (t, p) in px.iter().enumerate() {
        let w = f32::from(W4[idx[t] as usize]) / 64.0;
        let (a, b) = (1.0 - w, w);
        aa += a * a;
        ab += a * b;
        bb += b * b;
        for c in 0..4 {
            ax[c] += a * f32::from(p[c]);
            bx[c] += b * f32::from(p[c]);
        }
    }
    let det = aa * bb - ab * ab;
    if det.abs() < 1e-6 {
        return None;
    }
    let e0 = std::array::from_fn(|c| ((ax[c] * bb - bx[c] * ab) / det).clamp(0.0, 255.0));
    let e1 = std::array::from_fn(|c| ((bx[c] * aa - ax[c] * ab) / det).clamp(0.0, 255.0));
    Some((e0, e1))
}

fn write_mode6(q0: [u32; 4], p0: u32, q1: [u32; 4], p1: u32, idx: &[u32; 16]) -> [u8; BLOCK] {
    let mut v: u128 = 1 << 6;
    let mut at = 7;
    let mut put = |value: u32, n: u32| {
        v |= u128::from(value) << at;
        at += n;
    };
    for c in 0..4 {
        put(q0[c], 7);
        put(q1[c], 7);
    }
    put(p0, 1);
    put(p1, 1);
    for (t, &i) in idx.iter().enumerate() {
        put(i, if t == 0 { 3 } else { 4 });
    }
    v.to_le_bytes()
}

/// Encodes one block in mode 6.
pub fn encode_block(px: &[Rgba; 16]) -> [u8; BLOCK] {
    let mut best: Option<([u8; BLOCK], u32)> = None;
    let mut ends = fit(px);
    for round in 0..2 {
        let (q0, p0) = quantise(ends.0);
        let (q1, p1) = quantise(ends.1);
        let (a, b) = (unquantise(q0, p0), unquantise(q1, p1));
        let (mut idx, e) = indices(a, b, px);
        if best.as_ref().is_none_or(|(_, be)| e < *be) {
            // Texel 0's index has an implied top bit of 0: swap the ends when it is set.
            let block = if idx[0] >= 8 {
                idx.iter_mut().for_each(|i| *i = 15 - *i);
                write_mode6(q1, p1, q0, p0, &idx)
            } else {
                write_mode6(q0, p0, q1, p1, &idx)
            };
            best = Some((block, e));
        }
        if round == 0 {
            let (idx, _) = indices(a, b, px);
            match refine(px, &idx) {
                Some(r) => ends = r,
                None => break,
            }
        }
    }
    best.map_or([0; BLOCK], |(b, _)| b)
}

/// Re-encodes into `blocks` (mode 6) only the blocks whose texels differ between `before` and
/// `after` (both `4 * bw` x `4 * bh`), over up to `threads` threads. Gives the number written.
pub fn encode_changed(
    before: &[Rgba],
    after: &[Rgba],
    bw: usize,
    bh: usize,
    blocks: &mut [u8],
    threads: usize,
) -> Option<usize> {
    super::encode_changed_by(before, after, bw, bh, blocks, threads, encode_block)
}

/// Whether a block is mode 6 with both alpha endpoints 0, so every texel is transparent black
/// in alpha (most of an eye texture: the iris mask is 0 there).
fn transparent_mode6(block: &[u8; BLOCK]) -> bool {
    block[0] & 0x7f == 0x40 && (u128::from_le_bytes(*block) >> 49) & 0xffff == 0
}

/// [`decode`], but mode-6 blocks whose alpha is 0 throughout come out as all zero without being
/// decoded: for a recolour that leaves alpha-0 texels as they are.
pub fn decode_alpha_only_where_clear(blocks: &[u8], bw: usize, bh: usize) -> Option<Vec<Rgba>> {
    if blocks.len() < bw * bh * BLOCK {
        return None;
    }
    let w = bw * 4;
    let mut out = vec![[0u8; 4]; w * bh * 4];
    for by in 0..bh {
        for bx in 0..bw {
            let at = (by * bw + bx) * BLOCK;
            let block: &[u8; BLOCK] = blocks[at..at + BLOCK].try_into().ok()?;
            if transparent_mode6(block) {
                continue;
            }
            let px = decode_block(block);
            for y in 0..4 {
                let row = (by * 4 + y) * w + bx * 4;
                out[row..row + 4].copy_from_slice(&px[y * 4..y * 4 + 4]);
            }
        }
    }
    Some(out)
}

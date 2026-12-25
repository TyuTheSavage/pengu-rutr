//! BC1 (DXT1) blocks on the CPU: decode and encode, 8 bytes per 4x4 texels.
//!
//! The decoder follows the usual integer rule: in four-colour mode (`c0 > c1`) the middle colours
//! are `(2 * c0 + c1) / 3` and `(c0 + 2 * c1) / 3`; in three-colour mode the third is
//! `(c0 + c1) / 2` and the fourth is transparent black. The encoder writes blocks for that rule:
//! a solid block takes the best interpolated pair for its colour (built once per channel width),
//! any other block a principal-axis fit refined once by least squares. Every bit pattern decodes,
//! so a block the encoder writes can never be invalid.

use std::sync::OnceLock;

pub type Rgba = [u8; 4];

/// Bytes of one block.
pub const BLOCK: usize = 8;

fn expand5(v: u16) -> u8 {
    let v = (v & 31) as u8;
    (v << 3) | (v >> 2)
}

fn expand6(v: u16) -> u8 {
    let v = (v & 63) as u8;
    (v << 2) | (v >> 4)
}

fn unpack(c: u16) -> [u8; 3] {
    [expand5(c >> 11), expand6(c >> 5), expand5(c)]
}

fn pack(rgb: [f32; 3]) -> u16 {
    let q = |v: f32, max: f32| (v.clamp(0.0, 255.0) * max / 255.0 + 0.5) as u16;
    (q(rgb[0], 31.0) << 11) | (q(rgb[1], 63.0) << 5) | q(rgb[2], 31.0)
}

fn palette(c0: u16, c1: u16) -> [Rgba; 4] {
    let (a, b) = (unpack(c0), unpack(c1));
    let mix = |wa: u16, wb: u16, d: u16| -> Rgba {
        let m = |i: usize| ((u16::from(a[i]) * wa + u16::from(b[i]) * wb) / d) as u8;
        [m(0), m(1), m(2), 255]
    };
    if c0 > c1 {
        [[a[0], a[1], a[2], 255], [b[0], b[1], b[2], 255], mix(2, 1, 3), mix(1, 2, 3)]
    } else {
        [[a[0], a[1], a[2], 255], [b[0], b[1], b[2], 255], mix(1, 1, 2), [0, 0, 0, 0]]
    }
}

/// The 16 texels of one block, row by row.
pub fn decode_block(block: &[u8; BLOCK]) -> [Rgba; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let p = palette(c0, c1);
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    std::array::from_fn(|i| p[((bits >> (2 * i)) & 3) as usize])
}

/// The best `(a, b)` endpoint pair per 8-bit value for one channel width, where the value is
/// read back as `(2 * expand(a) + expand(b)) / 3`.
fn single_table(bits: u32) -> [(u8, u8); 256] {
    let max = (1u16 << bits) - 1;
    let expand = |v: u16| if bits == 5 { expand5(v) } else { expand6(v) };
    let mut table = [(0u8, 0u8); 256];
    for (value, slot) in table.iter_mut().enumerate() {
        let mut best = (u32::MAX, 0u16, 0u16);
        for a in 0..=max {
            for b in 0..=max {
                let got = (2 * u16::from(expand(a)) + u16::from(expand(b))) / 3;
                let err = (i32::from(got) - value as i32).unsigned_abs() * 1024
                    + u32::from(a.abs_diff(b));
                if err < best.0 {
                    best = (err, a, b);
                }
            }
        }
        *slot = (best.1 as u8, best.2 as u8);
    }
    table
}

/// The best pairs for 5-bit channels (red, blue) and 6-bit ones (green).
type Tables = ([(u8, u8); 256], [(u8, u8); 256]);

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| (single_table(5), single_table(6)))
}

fn indices_of(p: &[Rgba; 4], px: &[Rgba; 16], punch: bool) -> u32 {
    let mut bits = 0u32;
    for (i, c) in px.iter().enumerate() {
        let index = if punch && c[3] < 128 {
            3
        } else {
            let used = if punch { 3 } else { 4 };
            let mut best = (u32::MAX, 0);
            for (j, q) in p.iter().enumerate().take(used) {
                let d = (0..3)
                    .map(|k| {
                        let e = i32::from(c[k]) - i32::from(q[k]);
                        (e * e) as u32
                    })
                    .sum::<u32>();
                if d < best.0 {
                    best = (d, j);
                }
            }
            best.1 as u32
        };
        bits |= index << (2 * i);
    }
    bits
}

fn write(c0: u16, c1: u16, bits: u32) -> [u8; BLOCK] {
    let mut out = [0u8; BLOCK];
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..].copy_from_slice(&bits.to_le_bytes());
    out
}

fn solid(c: Rgba) -> [u8; BLOCK] {
    let (t5, t6) = tables();
    let (r, g, b) = (t5[c[0] as usize], t6[c[1] as usize], t5[c[2] as usize]);
    let c0 = (u16::from(r.0) << 11) | (u16::from(g.0) << 5) | u16::from(b.0);
    let c1 = (u16::from(r.1) << 11) | (u16::from(g.1) << 5) | u16::from(b.1);
    // Index 2 reads (2 * c0 + c1) / 3 and index 3 reads (c0 + 2 * c1) / 3, the same value once
    // the endpoints swap; equal endpoints read c0 at index 0.
    match c0.cmp(&c1) {
        std::cmp::Ordering::Greater => write(c0, c1, 0xAAAA_AAAA),
        std::cmp::Ordering::Less => write(c1, c0, 0xFFFF_FFFF),
        std::cmp::Ordering::Equal => write(c0, c0, 0),
    }
}

/// Endpoints from the principal axis of the opaque texels' colours, then one least-squares pass.
fn fit(px: &[Rgba; 16], opaque: &[bool; 16]) -> ([f32; 3], [f32; 3]) {
    let n = opaque.iter().filter(|&&o| o).count() as f32;
    let mut mean = [0f32; 3];
    let mut lo = [255f32; 3];
    let mut hi = [0f32; 3];
    for (c, _) in px.iter().zip(opaque).filter(|(_, o)| **o) {
        for k in 0..3 {
            let v = f32::from(c[k]);
            mean[k] += v;
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    mean.iter_mut().for_each(|m| *m /= n);
    let mut cov = [0f32; 6];
    for (c, _) in px.iter().zip(opaque).filter(|(_, o)| **o) {
        let d = [
            f32::from(c[0]) - mean[0],
            f32::from(c[1]) - mean[1],
            f32::from(c[2]) - mean[2],
        ];
        cov[0] += d[0] * d[0];
        cov[1] += d[0] * d[1];
        cov[2] += d[0] * d[2];
        cov[3] += d[1] * d[1];
        cov[4] += d[1] * d[2];
        cov[5] += d[2] * d[2];
    }
    // Start from the covariance row of the widest channel: unlike the bounding box's diagonal it
    // keeps the sign of anti-correlated channels (red against blue).
    let rows = [[cov[0], cov[1], cov[2]], [cov[1], cov[3], cov[4]], [cov[2], cov[4], cov[5]]];
    let widest = [cov[0], cov[3], cov[5]]
        .iter()
        .enumerate()
        .fold(0, |best, (i, v)| if *v > [cov[0], cov[3], cov[5]][best] { i } else { best });
    let mut axis = rows[widest];
    if axis.iter().all(|v| v.abs() < 1e-6) {
        axis = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    }
    for _ in 0..4 {
        let next = [
            cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2],
            cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2],
            cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2],
        ];
        let len = next.iter().map(|v| v.abs()).fold(0f32, f32::max);
        if len < 1e-6 {
            break;
        }
        axis = next.map(|v| v / len);
    }
    let dot = |c: &Rgba| {
        (f32::from(c[0]) - mean[0]) * axis[0]
            + (f32::from(c[1]) - mean[1]) * axis[1]
            + (f32::from(c[2]) - mean[2]) * axis[2]
    };
    let mut lo_t = f32::MAX;
    let mut hi_t = f32::MIN;
    let mut lo_c = [0f32; 3];
    let mut hi_c = [0f32; 3];
    for (c, _) in px.iter().zip(opaque).filter(|(_, o)| **o) {
        let t = dot(c);
        let rgb = [f32::from(c[0]), f32::from(c[1]), f32::from(c[2])];
        if t < lo_t {
            lo_t = t;
            lo_c = rgb;
        }
        if t > hi_t {
            hi_t = t;
            hi_c = rgb;
        }
    }
    // Least squares: each texel's nearest of the four points on hi..lo gives its weights.
    let span = hi_t - lo_t;
    if span <= 1e-3 {
        return (hi_c, lo_c);
    }
    let (mut aa, mut bb, mut ab) = (0f32, 0f32, 0f32);
    let mut ax = [0f32; 3];
    let mut bx = [0f32; 3];
    for (c, _) in px.iter().zip(opaque).filter(|(_, o)| **o) {
        let step = (((dot(c) - lo_t) / span) * 3.0 + 0.5).floor().clamp(0.0, 3.0);
        let alpha = step / 3.0;
        let beta = 1.0 - alpha;
        aa += alpha * alpha;
        bb += beta * beta;
        ab += alpha * beta;
        for k in 0..3 {
            ax[k] += alpha * f32::from(c[k]);
            bx[k] += beta * f32::from(c[k]);
        }
    }
    let det = aa * bb - ab * ab;
    if det.abs() < 1e-3 {
        return (hi_c, lo_c);
    }
    let f = 1.0 / det;
    let a = std::array::from_fn(|k| ((ax[k] * bb - bx[k] * ab) * f).clamp(0.0, 255.0));
    let b = std::array::from_fn(|k| ((bx[k] * aa - ax[k] * ab) * f).clamp(0.0, 255.0));
    (a, b)
}

/// One block for 16 texels (row by row). A texel with alpha below 128 makes it a three-colour
/// block whose index 3 is transparent.
pub fn encode_block(px: &[Rgba; 16]) -> [u8; BLOCK] {
    let opaque: [bool; 16] = std::array::from_fn(|i| px[i][3] >= 128);
    let punch = opaque.iter().any(|o| !o);
    let Some(first) = px.iter().zip(&opaque).find(|(_, o)| **o).map(|(c, _)| *c) else {
        return write(0, 0, 0xFFFF_FFFF);
    };
    let one = px
        .iter()
        .zip(&opaque)
        .filter(|(_, o)| **o)
        .all(|(c, _)| c[..3] == first[..3]);
    if one && !punch {
        return solid(first);
    }
    let (a, b) = if one {
        let c = [f32::from(first[0]), f32::from(first[1]), f32::from(first[2])];
        (c, c)
    } else {
        fit(px, &opaque)
    };
    let (mut c0, mut c1) = (pack(a), pack(b));
    if punch {
        // Three-colour mode needs c0 <= c1.
        if c0 > c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        let p = palette(c0, c1);
        return write(c0, c1, indices_of(&p, px, true));
    }
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        // Equal endpoints read three-colour mode: c0 at index 0 for every texel.
        return write(c0, c1, 0);
    }
    let p = palette(c0, c1);
    write(c0, c1, indices_along(&p, px))
}

/// Four-colour indices by projection on the c1..c0 line: the palette's points lie on it in
/// order 1, 3, 2, 0, so the nearest is the projection rounded to thirds.
fn indices_along(p: &[Rgba; 4], px: &[Rgba; 16]) -> u32 {
    let a = p[1].map(f32::from);
    let d = [
        f32::from(p[0][0]) - a[0],
        f32::from(p[0][1]) - a[1],
        f32::from(p[0][2]) - a[2],
    ];
    let len = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if len < 1.0 {
        return indices_of(p, px, false);
    }
    let scale = 3.0 / len;
    const ORDER: [u32; 4] = [1, 3, 2, 0];
    let mut bits = 0u32;
    for (i, c) in px.iter().enumerate() {
        let t = ((f32::from(c[0]) - a[0]) * d[0]
            + (f32::from(c[1]) - a[1]) * d[1]
            + (f32::from(c[2]) - a[2]) * d[2])
            * scale;
        let step = (t + 0.5).clamp(0.0, 3.0) as usize;
        bits |= ORDER[step] << (2 * i);
    }
    bits
}

/// The texels of `bw` x `bh` blocks as a `4 * bw` x `4 * bh` image, row by row.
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

/// Re-encodes into `blocks` only the blocks whose texels differ between `before` and `after`
/// (both `4 * bw` x `4 * bh`), so a block nothing changed keeps its bytes. Gives the number of
/// blocks written. Large images spread over up to `threads` threads.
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

//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use kernels::Kernels;
use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// Metadata returned by [`read_frame_into`] and [`read_frame_into_with_cursor`].
#[derive(Debug, Clone, Copy)]
pub struct FrameMeta {
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Cached within-packet frame index from sequential
/// [`read_frame_into_with_cursor`] calls so advancing within a packet is `O(1)`
/// instead of rescanning from `first_frame_bit` on every frame.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketCursor {
    data_ptr: usize,
    data_len: usize,
    expected_bit: Option<usize>,
    packet_index: usize,
    frame_index: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        let offset = self.pos % PACKET_BITS;
        if offset != 0
            && (1..=24).contains(&n)
            && offset + n as usize <= PACKET_BITS
            && let Some(bytes) = self.data.get(self.pos / 8..)?.first_chunk::<4>()
        {
            let value = u32::from_be_bytes(*bytes) << (self.pos % 8);
            self.pos += n as usize;
            return Some(value >> (32 - n));
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    fn payload_into(&mut self, bits: usize, out: &mut Vec<u8>) -> Option<()> {
        out.clear();
        out.reserve(bits.div_ceil(8));
        while out.len() < bits / 8 {
            let offset = self.pos % PACKET_BITS;
            if offset == 0 || offset > PACKET_BITS - 8 {
                out.push(self.bits(8)? as u8);
                continue;
            }
            let count = (bits / 8 - out.len()).min((PACKET_BITS - offset) / 8);
            let data = self.data.get(self.pos / 8..)?;
            let shift = self.pos % 8;
            if shift == 0 {
                out.extend_from_slice(data.get(..count)?);
            } else {
                // Eight bytes at a time: one big-endian word shifted left, its low bits filled
                // from the ninth byte; then byte pairs for the rest.
                let src = data.get(..=count)?;
                let low = 8 - shift;
                let mut done = 0;
                while done + 8 <= count {
                    let word =
                        u64::from_be_bytes(src[done..done + 8].try_into().unwrap_or_default());
                    let next = u64::from(src[done + 8]) >> low;
                    out.extend_from_slice(&((word << shift) | next).to_be_bytes());
                    done += 8;
                }
                let pairs = src[done..].windows(2);
                out.extend(pairs.map(|p| (p[0] << shift) | (p[1] >> low)));
            }
            self.pos += 8 * count;
        }
        let tail = (bits % 8) as u32;
        if tail != 0 {
            out.push((self.bits(tail)? << (8 - tail)) as u8);
        }
        Some(())
    }
}

/// Reads the frame starting at bit `start` into `out` (cleared and reused),
/// returning its length and next-frame offset.
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameMeta> {
    read_frame_into_inner(data, start, out, None).map(|(meta, _)| meta)
}

/// Sequential variant of [`read_frame_into`] that carries the within-packet
/// frame index in `cursor` across consecutive frames, avoiding `O(frames^2)`
/// rescans per packet while matching [`read_frame_into`] identically on seeks
/// or buffer changes.
pub fn read_frame_into_with_cursor(
    data: &[u8],
    start: usize,
    out: &mut Vec<u8>,
    cursor: &mut PacketCursor,
) -> Option<FrameMeta> {
    let packet_index = start / PACKET_BITS;
    let known_index = if cursor.data_ptr == data.as_ptr() as usize
        && cursor.data_len == data.len()
        && cursor.expected_bit == Some(start)
        && cursor.packet_index == packet_index
    {
        cursor.frame_index
    } else {
        None
    };
    let Some((meta, next_frame_index)) = read_frame_into_inner(data, start, out, known_index)
    else {
        *cursor = PacketCursor::default();
        return None;
    };
    *cursor = match meta.next {
        Some(next_bit) => {
            let next_packet = next_bit / PACKET_BITS;
            PacketCursor {
                data_ptr: data.as_ptr() as usize,
                data_len: data.len(),
                expected_bit: Some(next_bit),
                packet_index: next_packet,
                frame_index: if next_packet == packet_index {
                    next_frame_index
                } else {
                    None
                },
            }
        }
        None => PacketCursor::default(),
    };
    Some(meta)
}

fn read_frame_into_inner(
    data: &[u8],
    start: usize,
    out: &mut Vec<u8>,
    known_index: Option<u32>,
) -> Option<(FrameMeta, Option<u32>)> {
    let mut cursor = Cursor { data, pos: start };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    cursor.pos = start;
    cursor.payload_into(bits, out)?;
    let end = cursor.pos;
    let (next, next_frame_index) = next_frame_indexed(data, start, end, known_index);
    Some((FrameMeta { bits, start, next }, next_frame_index))
}

pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let meta = read_frame_into(data, start, &mut out)?;
    Some(Frame {
        data: out,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame_indexed(
    data: &[u8],
    start: usize,
    end: usize,
    known_index: Option<u32>,
) -> (Option<usize>, Option<u32>) {
    let index = start / PACKET_BITS;
    let Some(header) = packet(data, index) else {
        return (None, None);
    };
    let number = if let Some(known) = known_index {
        known
    } else {
        let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
        let mut number = 0u32;
        while at < start {
            let mut cursor = Cursor { data, pos: at };
            let Some(bits) = cursor.bits(LENGTH_BITS).map(|b| b as usize) else {
                return (None, None);
            };
            // The same rule as `read_frame`: a length that does not cover its own
            // field (or is the 0x7fff sentinel) is not a frame.
            if bits <= LENGTH_BITS as usize || bits == 0x7fff {
                return (None, None);
            }
            at += bits;
            number += 1;
        }
        number
    };
    let next_number = number + 1;
    let last = next_number >= header.frames;
    let mut end = end;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames = end / PACKET_BITS != index
        && !end.is_multiple_of(PACKET_BITS)
        && match packet(data, end / PACKET_BITS) {
            Some(p) => p.frames == 0,
            None => return (None, None),
        };
    let jumped = end.is_multiple_of(PACKET_BITS)
        || (last && end / PACKET_BITS == index)
        || ends_in_packet_without_frames;
    if jumped {
        let Some(prev_header) = packet(data, (end - 1) / PACKET_BITS) else {
            return (None, None);
        };
        let mut next = (end - 1) / PACKET_BITS + 1 + prev_header.skip as usize;
        let Some(mut hdr) = packet(data, next) else {
            return (None, None);
        };
        while hdr.frames == 0 {
            next += 1 + hdr.skip as usize;
            let Some(h) = packet(data, next) else {
                return (None, None);
            };
            hdr = h;
        }
        end = next * PACKET_BITS + HEADER_BITS + hdr.first_frame_bit as usize;
    }
    if end / 8 < data.len() {
        let next_idx = if !jumped && end / PACKET_BITS == index {
            Some(next_number)
        } else {
            None
        };
        (Some(end), next_idx)
    } else {
        (None, None)
    }
}

/// A frame's bits, MSB first, through a 64-bit shift register: the next unread bit is the top
/// bit of `cache`, which holds `avail` bits read ahead (32 bits at a time). Past the data there
/// are only zeros.
struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load into the cache.
    byte_pos: usize,
    cache: u64,
    avail: u32,
    end: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], end: usize) -> Self {
        Bits {
            data,
            byte_pos: 0,
            cache: 0,
            avail: 0,
            end,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        debug_assert!(self.avail <= 32);
        let word = match self
            .data
            .get(self.byte_pos..)
            .and_then(<[u8]>::first_chunk::<4>)
        {
            Some(bytes) => u32::from_be_bytes(*bytes),
            None => self.tail(),
        };
        self.cache |= u64::from(word) << (32 - self.avail);
        self.byte_pos += 4;
        self.avail += 32;
    }

    #[cold]
    #[inline(never)]
    fn tail(&self) -> u32 {
        let rest = self.data.get(self.byte_pos..).unwrap_or_default();
        let mut word = [0; 4];
        word[..rest.len().min(4)].copy_from_slice(&rest[..rest.len().min(4)]);
        u32::from_be_bytes(word)
    }

    /// The next 32 bits, not consumed.
    #[inline(always)]
    fn peek32(&mut self) -> u32 {
        if self.avail < 32 {
            self.refill();
        }
        (self.cache >> 32) as u32
    }

    /// Drops `n` bits of those [`Bits::peek32`] showed.
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        debug_assert!(n <= 32 && n <= self.avail);
        self.cache <<= n;
        self.avail -= n;
    }

    /// Skips `n` bits, however many.
    fn skip(&mut self, n: usize) {
        if n <= self.avail as usize {
            self.consume(n as u32);
            return;
        }
        let pos = self.consumed() + n;
        self.byte_pos = pos / 8;
        self.cache = 0;
        self.avail = 0;
        if !pos.is_multiple_of(8) {
            self.refill();
            self.consume((pos % 8) as u32);
        }
    }

    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        debug_assert!(n <= 32);
        if self.avail < n {
            self.refill();
        }
        let v = (self.cache >> (64 - n)) as u32;
        self.consume(n);
        v
    }

    #[inline(always)]
    fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn consumed(&self) -> usize {
        self.byte_pos * 8 - self.avail as usize
    }

    fn overread(&self) -> bool {
        self.consumed() > self.end
    }
}

/// A prefix code built like FFmpeg's `ff_vlc_init_from_lengths`: codes are
/// handed out in table order, each the next free one of its length.
struct Vlc {
    entries: Box<[Prefix]>,
}

#[derive(Clone, Copy)]
enum Prefix {
    Symbol(i16, u8),
    Branch(u16),
}

impl Vlc {
    const ROOT: u8 = 10;
    const STEP: u8 = 6;

    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let empty = Prefix::Symbol(0, 0);
        let mut table = vec![empty; 1 << Self::ROOT];
        let mut code = 0u64;
        for (symbol, len) in entries {
            assert!(u32::from(len) + 4 <= u32::BITS);
            let mut at = (code >> (32 - Self::ROOT)) as usize;
            let mut depth = Self::ROOT;
            while len > depth {
                let base = match table[at] {
                    Prefix::Branch(base) => usize::from(base),
                    Prefix::Symbol(_, 0) => {
                        let base = table.len();
                        table[at] = Prefix::Branch(u16::try_from(base).unwrap());
                        table.resize(base + (1 << Self::STEP), empty);
                        base
                    }
                    _ => unreachable!(),
                };
                depth += Self::STEP;
                at = base + ((code >> (32 - depth)) as usize & ((1 << Self::STEP) - 1));
            }
            let end = at + (1 << (depth - len));
            table[at..end].fill(Prefix::Symbol(i16::try_from(symbol).unwrap(), len));
            code += 1 << (32 - len);
        }
        assert_eq!(code, 1 << 32);
        Vlc {
            entries: table.into_boxed_slice(),
        }
    }

    fn read(&self, bits: &mut Bits) -> i32 {
        self.read_with_signs(bits).0
    }

    fn read_with_signs(&self, bits: &mut Bits) -> (i32, u32) {
        let word = bits.peek32();
        let mut depth = Self::ROOT;
        let mut at = (word >> (32 - depth)) as usize;
        loop {
            match self.entries[at] {
                Prefix::Symbol(symbol, len) => {
                    bits.consume(u32::from(len));
                    return (i32::from(symbol), word << len);
                }
                Prefix::Branch(base) => {
                    depth += Self::STEP;
                    at = usize::from(base)
                        + ((word >> (32 - depth)) as usize & ((1 << Self::STEP) - 1));
                }
            }
        }
    }
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (s as i32, l)),
                ),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (s as i32 - 1, l)),
            ),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

const IMDCT_HALF_MAX: usize = FRAME_SAMPLES / 2;

/// The FFT's working space, kept on the [`Decoder`] so that a subframe neither zeroes nor
/// allocates any: f32 for the AVX2+FMA transform, f64 for the exact one.
#[derive(Clone)]
struct ImdctScratch {
    narrow: [[f32; IMDCT_HALF_MAX]; 2],
    wide: [[f64; IMDCT_HALF_MAX]; 2],
}

impl ImdctScratch {
    fn new() -> Self {
        ImdctScratch {
            narrow: [[0.0; IMDCT_HALF_MAX]; 2],
            wide: [[0.0; IMDCT_HALF_MAX]; 2],
        }
    }
}

fn imdct_half_into(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    kernels: Kernels,
    scratch: &mut ImdctScratch,
) {
    if kernels.imdct_f32(input, out, scale, &mut scratch.narrow) {
        return;
    }
    imdct_half_exact(input, out, scale, kernels, &mut scratch.wide);
}

/// The transform in f64, the same bits with or without AVX2.
fn imdct_half_exact(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    kernels: Kernels,
    scratch: &mut [[f64; IMDCT_HALF_MAX]; 2],
) {
    let n = input.len();
    if n < 2 {
        return;
    }
    let m = n / 2;
    let rotations = &rotations()[log2(n) as usize - 7];
    let [re, im] = scratch;
    let (re, im) = (&mut re[..m], &mut im[..m]);
    // Pre-rotation, each point stored at its bit-reversed place, which is
    // where the FFT's input permutation would move it.
    let pre = rotations
        .pre_re
        .iter()
        .zip(&rotations.pre_im)
        .zip(&rotations.reversed);
    let pairs = input.as_chunks::<2>().0;
    for (((&c, &s), &to), (lo, hi)) in pre.zip(pairs.iter().zip(pairs.iter().rev())) {
        let (a, b) = (lo[0] as f64, hi[1] as f64);
        re[to as usize] = a * c - b * s;
        im[to as usize] = a * s + b * c;
    }
    rotations.butterflies(re, im, kernels);
    let c = &rotations.post_re[..m];
    let s = &rotations.post_im[..m];
    let pairs = &mut out.as_chunks_mut::<2>().0[..m];
    for k in 0..m {
        let j = m - 1 - k;
        let wi = re[k] * s[k] + im[k] * c[k];
        let wr = re[j] * c[j] - im[j] * s[j];
        // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
        pairs[k] = [-(wi as f32) * scale, (wr as f32) * scale];
    }
}

struct Rotations {
    pre_re: Vec<f64>,
    pre_im: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    fn butterflies(&self, re: &mut [f64], im: &mut [f64], kernels: Kernels) {
        let m = re.len().min(im.len());
        if m < 2 {
            return;
        }
        let re = &mut re[..m];
        let im = &mut im[..m];
        // Stage len = 2 (half = 1): twiddle is (1.0, 0.0).
        for (rc, ic) in re
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<2>().0.iter_mut())
        {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        if m >= 4 {
            // Stage len = 4 (half = 2): two butterflies per block.
            let (cr0, ci0) = (self.twiddle_re[1], self.twiddle_im[1]);
            let (cr1, ci1) = (self.twiddle_re[2], self.twiddle_im[2]);
            for (rc, ic) in re
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(im.as_chunks_mut::<4>().0.iter_mut())
            {
                let (tr0, ti0) = (rc[2] * cr0 - ic[2] * ci0, rc[2] * ci0 + ic[2] * cr0);
                let (tr1, ti1) = (rc[3] * cr1 - ic[3] * ci1, rc[3] * ci1 + ic[3] * cr1);
                let (ar0, ai0) = (rc[0], ic[0]);
                let (ar1, ai1) = (rc[1], ic[1]);
                rc[0] = ar0 + tr0;
                ic[0] = ai0 + ti0;
                rc[2] = ar0 - tr0;
                ic[2] = ai0 - ti0;
                rc[1] = ar1 + tr1;
                ic[1] = ai1 + ti1;
                rc[3] = ar1 - tr1;
                ic[3] = ai1 - ti1;
            }
        }
        kernels.late_stages(self, re, im);
    }

    #[inline(always)]
    fn late_stages(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        block: impl Fn(&mut [f64], &mut [f64], &mut [f64], &mut [f64], &[f64], &[f64]),
    ) {
        let m = re.len();
        let mut len = 8;
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

#[inline(always)]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// The kernels, detected once per process: the IMDCT in f32 with AVX2+FMA (within 90 dB of the
/// f64 one, not its bits), windowing (bit-exact) and PCM packing (bit-exact, SSE2 or AVX2).
mod kernels {
    use super::{IMDCT_HALF_MAX, OnceLock, Rotations};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Kernels {
        #[cfg(target_arch = "x86_64")]
        pub(super) avx2: bool,
        #[cfg(target_arch = "x86_64")]
        pub(super) sse2: bool,
        #[cfg(target_arch = "x86_64")]
        pub(super) f32_fma: bool,
    }

    impl Kernels {
        pub(super) fn configured() -> Self {
            static KERNELS: OnceLock<Kernels> = OnceLock::new();
            *KERNELS.get_or_init(|| Self::select())
        }

        fn select() -> Self {
            #[cfg(target_arch = "x86_64")]
            {
                let avx2 = is_x86_feature_detected!("avx2");
                Self {
                    avx2,
                    sse2: is_x86_feature_detected!("sse2"),
                    f32_fma: avx2 && is_x86_feature_detected!("fma"),
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            Self {}
        }

        /// The IMDCT in f32 when this selection has it and `input` is a decoder block size;
        /// false leaves `out` alone for the exact transform.
        pub(super) fn imdct_f32(
            self,
            input: &[f32],
            out: &mut [f32],
            scale: f32,
            scratch: &mut [[f32; IMDCT_HALF_MAX]; 2],
        ) -> bool {
            #[cfg(target_arch = "x86_64")]
            if self.f32_fma
                && let Some(rotations) = narrow_rotations(input.len())
                && out.len() >= input.len()
            {
                // SAFETY: `select` checked AVX2 and FMA; the size is 128, 256 or 512.
                unsafe { imdct_half_avx2(input, out, scale, rotations, scratch) };
                return true;
            }
            let _ = (input, out, scale, scratch);
            false
        }

        /// `left` (and `right`, interleaved after it) as 16-bit samples, as [`super::to_i16`].
        pub(super) fn pcm(self, left: &[f32], right: Option<&[f32]>, out: &mut [i16]) {
            let channels = if right.is_some() { 2 } else { 1 };
            assert_eq!(out.len(), left.len() * channels);
            assert!(right.is_none_or(|r| r.len() == left.len()));
            #[allow(unused_mut)]
            let mut done = 0;
            #[cfg(target_arch = "x86_64")]
            if self.avx2 {
                // SAFETY: `select` checked AVX2.
                done = unsafe { pcm_avx2(left, right, out) };
            } else if self.sse2 {
                // SAFETY: `select` checked SSE2.
                done = unsafe { pcm_sse2(left, right, out) };
            }
            for (i, dst) in out.chunks_exact_mut(channels).enumerate().skip(done) {
                dst[0] = super::to_i16(left[i]);
                if let Some(r) = right {
                    dst[1] = super::to_i16(r[i]);
                }
            }
        }

        pub(super) fn late_stages(self, plan: &Rotations, re: &mut [f64], im: &mut [f64]) {
            #[cfg(target_arch = "x86_64")]
            if self.avx2 {
                // SAFETY: `select` checked AVX2 feature detection.
                return unsafe { fft_avx2(plan, re, im) };
            }
            plan.late_stages(re, im, super::butterfly_block);
        }

        pub(super) fn window_overlap(self, block: &mut [f32], window: &[f32]) {
            #[cfg(target_arch = "x86_64")]
            if self.avx2 {
                // SAFETY: `select` checked AVX2 feature detection.
                return unsafe { window_avx2(block, window) };
            }
            super::window_overlap(block, window);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn fft_avx2(plan: &Rotations, re: &mut [f64], im: &mut [f64]) {
        plan.late_stages(re, im, |ar, ai, br, bi, wr, wi| {
            for (((((ar, ai), br), bi), wr), wi) in ar
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(ai.as_chunks_mut::<4>().0.iter_mut())
                .zip(br.as_chunks_mut::<4>().0.iter_mut())
                .zip(bi.as_chunks_mut::<4>().0.iter_mut())
                .zip(wr.as_chunks::<4>().0.iter())
                .zip(wi.as_chunks::<4>().0.iter())
            {
                // SAFETY: each chunk holds four f64 values; disjoint mutable halves.
                unsafe {
                    let a = _mm256_loadu_pd(ar.as_ptr());
                    let b = _mm256_loadu_pd(ai.as_ptr());
                    let c = _mm256_loadu_pd(br.as_ptr());
                    let d = _mm256_loadu_pd(bi.as_ptr());
                    let r = _mm256_loadu_pd(wr.as_ptr());
                    let i = _mm256_loadu_pd(wi.as_ptr());
                    let tr = _mm256_sub_pd(_mm256_mul_pd(c, r), _mm256_mul_pd(d, i));
                    let ti = _mm256_add_pd(_mm256_mul_pd(c, i), _mm256_mul_pd(d, r));
                    _mm256_storeu_pd(br.as_mut_ptr(), _mm256_sub_pd(a, tr));
                    _mm256_storeu_pd(bi.as_mut_ptr(), _mm256_sub_pd(b, ti));
                    _mm256_storeu_pd(ar.as_mut_ptr(), _mm256_add_pd(a, tr));
                    _mm256_storeu_pd(ai.as_mut_ptr(), _mm256_add_pd(b, ti));
                }
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    use super::kernels_f32::{imdct_half_avx2, narrow_rotations};

    /// Eight samples' worth of blocks of `left` (and `right`) through `pack`, interleaved; the
    /// samples done, a multiple of eight.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn pcm_blocks(
        left: &[f32],
        right: Option<&[f32]>,
        out: &mut [i16],
        pack: impl Fn(&[f32; 8]) -> __m128i,
    ) -> usize {
        let (left, _) = left.as_chunks::<8>();
        if let Some(right) = right {
            for ((l, r), dst) in left
                .iter()
                .zip(right.as_chunks::<8>().0)
                .zip(out.as_chunks_mut::<16>().0)
            {
                let (l, r) = (pack(l), pack(r));
                // SAFETY: `dst` holds sixteen samples; unaligned stores.
                unsafe {
                    _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm_unpacklo_epi16(l, r));
                    _mm_storeu_si128(dst.as_mut_ptr().add(8).cast(), _mm_unpackhi_epi16(l, r));
                }
            }
        } else {
            for (src, dst) in left.iter().zip(out.as_chunks_mut::<8>().0) {
                // SAFETY: `dst` holds eight samples; an unaligned store.
                unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), pack(src)) };
            }
        }
        left.len() * 8
    }

    /// `to_i16` on four lanes: |x| scaled and clamped to [0, 32768] (NaN to 0), rounded half
    /// away from zero, the sign put back; `packs` then saturates 32768 to 32767.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn round_sse2(x: __m128) -> __m128i {
        // SAFETY: SSE2 is part of every x86_64 target.
        unsafe {
            let abs = _mm_andnot_ps(_mm_set1_ps(-0.0), x);
            let scaled = _mm_mul_ps(abs, _mm_set1_ps(32768.0));
            let v = _mm_min_ps(_mm_max_ps(scaled, _mm_setzero_ps()), _mm_set1_ps(32768.0));
            let whole = _mm_cvttps_epi32(v);
            let frac = _mm_sub_ps(v, _mm_cvtepi32_ps(whole));
            let up = _mm_castps_si128(_mm_cmpge_ps(frac, _mm_set1_ps(0.5)));
            let rounded = _mm_sub_epi32(whole, up);
            let sign = _mm_srai_epi32::<31>(_mm_castps_si128(x));
            _mm_sub_epi32(_mm_xor_si128(rounded, sign), sign)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn pcm_sse2(left: &[f32], right: Option<&[f32]>, out: &mut [i16]) -> usize {
        pcm_blocks(left, right, out, |src| {
            // SAFETY: eight floats in `src`.
            let (a, b) = unsafe {
                (
                    _mm_loadu_ps(src.as_ptr()),
                    _mm_loadu_ps(src.as_ptr().add(4)),
                )
            };
            _mm_packs_epi32(round_sse2(a), round_sse2(b))
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn pcm_avx2(left: &[f32], right: Option<&[f32]>, out: &mut [i16]) -> usize {
        pcm_blocks(left, right, out, |src| {
            // SAFETY: eight floats in `src`.
            let x = unsafe { _mm256_loadu_ps(src.as_ptr()) };
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
            let scaled = _mm256_mul_ps(abs, _mm256_set1_ps(32768.0));
            let v = _mm256_min_ps(
                _mm256_max_ps(scaled, _mm256_setzero_ps()),
                _mm256_set1_ps(32768.0),
            );
            let whole = _mm256_cvttps_epi32(v);
            let frac = _mm256_sub_ps(v, _mm256_cvtepi32_ps(whole));
            let up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5)));
            let rounded = _mm256_sub_epi32(whole, up);
            let sign = _mm256_srai_epi32::<31>(_mm256_castps_si256(x));
            let signed = _mm256_sub_epi32(_mm256_xor_si256(rounded, sign), sign);
            _mm_packs_epi32(
                _mm256_castsi256_si128(signed),
                _mm256_extracti128_si256::<1>(signed),
            )
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn window_avx2(block: &mut [f32], window: &[f32]) {
        let half = block.len() / 2;
        let (left, right) = block[..2 * half].split_at_mut(half);
        let (wl, wr) = window[..2 * half].split_at(half);
        let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        for (((l, r), wi), wj) in left
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(right.rchunks_exact_mut(8))
            .zip(wl.as_chunks::<8>().0.iter())
            .zip(wr.rchunks_exact(8))
        {
            // SAFETY: four eight-float chunks, disjoint outputs, unaligned loads/stores.
            unsafe {
                let a = _mm256_loadu_ps(l.as_ptr());
                let b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(r.as_ptr()), reverse);
                let i = _mm256_loadu_ps(wi.as_ptr());
                let j = _mm256_permutevar8x32_ps(_mm256_loadu_ps(wj.as_ptr()), reverse);
                let lo = _mm256_sub_ps(_mm256_mul_ps(a, j), _mm256_mul_ps(b, i));
                let hi = _mm256_add_ps(_mm256_mul_ps(a, i), _mm256_mul_ps(b, j));
                _mm256_storeu_ps(l.as_mut_ptr(), lo);
                _mm256_storeu_ps(r.as_mut_ptr(), _mm256_permutevar8x32_ps(hi, reverse));
            }
        }
        if !half.is_multiple_of(8) {
            let done = half / 8 * 8;
            let middle = done..2 * half - done;
            super::window_overlap(&mut block[middle.clone()], &window[middle]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod kernels_f32 {
    use super::{IMDCT_HALF_MAX, OnceLock, Rotations, rotations};
    use std::arch::x86_64::*;

    /// [`Rotations`] narrowed to f32 for the AVX2+FMA transform.
    pub(super) struct NarrowRotations {
        pre_re: Vec<f32>,
        pre_im: Vec<f32>,
        post_re: Vec<f32>,
        post_im: Vec<f32>,
        reversed: Vec<u16>,
        twiddle_re: Vec<f32>,
        twiddle_im: Vec<f32>,
    }

    impl From<&Rotations> for NarrowRotations {
        fn from(r: &Rotations) -> Self {
            let narrow = |values: &[f64]| values.iter().map(|&v| v as f32).collect();
            NarrowRotations {
                pre_re: narrow(&r.pre_re),
                pre_im: narrow(&r.pre_im),
                post_re: narrow(&r.post_re),
                post_im: narrow(&r.post_im),
                reversed: r.reversed.clone(),
                twiddle_re: narrow(&r.twiddle_re),
                twiddle_im: narrow(&r.twiddle_im),
            }
        }
    }

    pub(super) fn narrow_rotations(n: usize) -> Option<&'static NarrowRotations> {
        static NARROW: OnceLock<[NarrowRotations; 3]> = OnceLock::new();
        let i = match n {
            128 => 0,
            256 => 1,
            512 => 2,
            _ => return None,
        };
        Some(&NARROW.get_or_init(|| rotations().each_ref().map(NarrowRotations::from))[i])
    }

    /// The half IMDCT of [`super::imdct_half_exact`] in f32: pre-rotation eight points at a time,
    /// the first two radix-2 stages fused, the 8-point stage in SSE and the rest in AVX2, then
    /// the post-rotation with masked stores to the interleaved halves.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `input.len()` must be 128, 256 or 512 and `out` at least
    /// as long.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn imdct_half_avx2(
        input: &[f32],
        out: &mut [f32],
        scale: f32,
        rotations: &NarrowRotations,
        scratch: &mut [[f32; IMDCT_HALF_MAX]; 2],
    ) {
        let n = input.len();
        let half = n / 2;
        assert!(n.is_multiple_of(16) && half <= IMDCT_HALF_MAX && rotations.pre_re.len() == half);
        let out = &mut out[..n];
        let [re, im] = scratch;
        let (re, im) = (&mut re[..half], &mut im[..half]);

        // Pair the even inputs with the reversed odds, scattered to bit-reversed places.
        let evens = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let rev_odds = _mm256_setr_epi32(7, 5, 3, 1, 7, 5, 3, 1);
        for k in (0..half).step_by(8) {
            let lo = k * 2;
            let hi = n - lo - 16;
            let (mut vr, mut vi) = ([0.0f32; 8], [0.0f32; 8]);
            // SAFETY: n is a multiple of 16, so each load has eight floats in bounds.
            unsafe {
                let a0 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(input.as_ptr().add(lo)), evens);
                let a1 =
                    _mm256_permutevar8x32_ps(_mm256_loadu_ps(input.as_ptr().add(lo + 8)), evens);
                let b0 =
                    _mm256_permutevar8x32_ps(_mm256_loadu_ps(input.as_ptr().add(hi + 8)), rev_odds);
                let b1 =
                    _mm256_permutevar8x32_ps(_mm256_loadu_ps(input.as_ptr().add(hi)), rev_odds);
                let a = _mm256_blend_ps::<0xf0>(a0, a1);
                let b = _mm256_blend_ps::<0xf0>(b0, b1);
                let c = _mm256_loadu_ps(rotations.pre_re.as_ptr().add(k));
                let s = _mm256_loadu_ps(rotations.pre_im.as_ptr().add(k));
                _mm256_storeu_ps(vr.as_mut_ptr(), _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
                _mm256_storeu_ps(vi.as_mut_ptr(), _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
            }
            for (lane, &to) in rotations.reversed[k..k + 8].iter().enumerate() {
                re[to as usize] = vr[lane];
                im[to as usize] = vi[lane];
            }
        }

        // The first two radix-2 stages; the second rotates by 1 and -i.
        for (r, i) in re
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<4>().0)
        {
            let (r0, r1, r2, r3) = (r[0] + r[1], r[0] - r[1], r[2] + r[3], r[2] - r[3]);
            let (i0, i1, i2, i3) = (i[0] + i[1], i[0] - i[1], i[2] + i[3], i[2] - i[3]);
            *r = [r0 + r2, r1 + i3, r0 - r2, r1 - i3];
            *i = [i0 + i2, i1 - r3, i0 - i2, i1 + r3];
        }

        // The 8-point stage: four lanes per half, twiddles 3..7.
        for (r, i) in re
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<8>().0)
        {
            // SAFETY: each chunk has eight floats; the twiddles have at least seven.
            unsafe {
                let ar = _mm_loadu_ps(r.as_ptr());
                let ai = _mm_loadu_ps(i.as_ptr());
                let br = _mm_loadu_ps(r.as_ptr().add(4));
                let bi = _mm_loadu_ps(i.as_ptr().add(4));
                let wr = _mm_loadu_ps(rotations.twiddle_re.as_ptr().add(3));
                let wi = _mm_loadu_ps(rotations.twiddle_im.as_ptr().add(3));
                let tr = _mm_fmsub_ps(br, wr, _mm_mul_ps(bi, wi));
                let ti = _mm_fmadd_ps(br, wi, _mm_mul_ps(bi, wr));
                _mm_storeu_ps(r.as_mut_ptr(), _mm_add_ps(ar, tr));
                _mm_storeu_ps(i.as_mut_ptr(), _mm_add_ps(ai, ti));
                _mm_storeu_ps(r.as_mut_ptr().add(4), _mm_sub_ps(ar, tr));
                _mm_storeu_ps(i.as_mut_ptr().add(4), _mm_sub_ps(ai, ti));
            }
        }

        let mut len = 16;
        while len <= half {
            let split = len / 2;
            let c = &rotations.twiddle_re[split - 1..][..split];
            let s = &rotations.twiddle_im[split - 1..][..split];
            for (r, i) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (ar, br) = r.split_at_mut(split);
                let (ai, bi) = i.split_at_mut(split);
                for k in (0..split).step_by(8) {
                    // SAFETY: every half is a multiple of eight floats long, as are c and s.
                    unsafe {
                        let a = _mm256_loadu_ps(ar.as_ptr().add(k));
                        let b = _mm256_loadu_ps(ai.as_ptr().add(k));
                        let x = _mm256_loadu_ps(br.as_ptr().add(k));
                        let y = _mm256_loadu_ps(bi.as_ptr().add(k));
                        let wr = _mm256_loadu_ps(c.as_ptr().add(k));
                        let wi = _mm256_loadu_ps(s.as_ptr().add(k));
                        let tr = _mm256_fmsub_ps(x, wr, _mm256_mul_ps(y, wi));
                        let ti = _mm256_fmadd_ps(x, wi, _mm256_mul_ps(y, wr));
                        _mm256_storeu_ps(ar.as_mut_ptr().add(k), _mm256_add_ps(a, tr));
                        _mm256_storeu_ps(ai.as_mut_ptr().add(k), _mm256_add_ps(b, ti));
                        _mm256_storeu_ps(br.as_mut_ptr().add(k), _mm256_sub_ps(a, tr));
                        _mm256_storeu_ps(bi.as_mut_ptr().add(k), _mm256_sub_ps(b, ti));
                    }
                }
            }
            len *= 2;
        }

        // DCT-IV: out[2k] = -Im(w_k), out[n-1-2k] = Re(w_k), both scaled.
        let gain = _mm256_set1_ps(scale);
        let negate = _mm256_set1_ps(-0.0);
        let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let even_mask = _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0);
        let odd_mask = _mm256_xor_si256(even_mask, _mm256_set1_epi32(-1));
        for k in (0..half).step_by(8) {
            // SAFETY: lane loads are in bounds; the masks write disjoint even and odd places of
            // the two sixteen-float output windows, which stay inside `out`.
            unsafe {
                let r = _mm256_loadu_ps(re.as_ptr().add(k));
                let i = _mm256_loadu_ps(im.as_ptr().add(k));
                let c = _mm256_loadu_ps(rotations.post_re.as_ptr().add(k));
                let s = _mm256_loadu_ps(rotations.post_im.as_ptr().add(k));
                let wr = _mm256_mul_ps(gain, _mm256_fmsub_ps(r, c, _mm256_mul_ps(i, s)));
                let wi = _mm256_xor_ps(
                    negate,
                    _mm256_mul_ps(gain, _mm256_fmadd_ps(r, s, _mm256_mul_ps(i, c))),
                );
                let wr = _mm256_permutevar8x32_ps(wr, reverse);
                let asc = out.as_mut_ptr().add(2 * k);
                let desc = out.as_mut_ptr().add(n - 2 * k - 16);
                for (shift, lanes) in [
                    (0, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
                    (8, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)),
                ] {
                    _mm256_maskstore_ps(
                        asc.add(shift),
                        even_mask,
                        _mm256_permutevar8x32_ps(wi, lanes),
                    );
                    _mm256_maskstore_ps(
                        desc.add(shift),
                        odd_mask,
                        _mm256_permutevar8x32_ps(wr, lanes),
                    );
                }
            }
        }
    }
}

fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| [128, 256, 512].map(Rotations::new))
}

fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// What decoding carries from one frame into the next: each channel's half frame still to be
/// overlapped, and the length of the block it ended on.
#[derive(Clone)]
pub struct Overlap {
    tail: [[f32; FRAME_SAMPLES / 2]; 2],
    block_len: [usize; 2],
}

#[derive(Clone, PartialEq)]
pub struct Stand {
    ch: [ChannelStand; 2],
}

#[derive(Clone, PartialEq)]
struct ChannelStand {
    tail: [f32; FRAME_SAMPLES / 2],
    block_len: usize,
    quant_step: i32,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
}

impl Stand {
    pub fn start(overlap: Option<&Overlap>) -> Self {
        let mut stand = Self {
            ch: [Channel::new().stand(), Channel::new().stand()],
        };
        if let Some(overlap) = overlap {
            for (c, ch) in stand.ch.iter_mut().enumerate() {
                ch.tail = overlap.tail[c];
                ch.block_len = overlap.block_len[c];
            }
        }
        stand
    }

    pub fn overlap(&self) -> Overlap {
        Overlap {
            tail: [self.ch[0].tail, self.ch[1].tail],
            block_len: [self.ch[0].block_len, self.ch[1].block_len],
        }
    }

    pub fn words(&self, mut each: impl FnMut(u64)) {
        for ch in &self.ch {
            for pair in ch.tail.as_chunks::<2>().0 {
                each(u64::from(pair[0].to_bits()) | u64::from(pair[1].to_bits()) << 32);
            }
            for v in [
                ch.block_len,
                ch.scale_factor_idx,
                ch.scale_factors,
                ch.table_idx,
                ch.num_vec_coeffs,
            ] {
                each(v as u64);
            }
            for v in [ch.quant_step, ch.scale_factor_step, ch.max_scale_factor] {
                each(v as u32 as u64);
            }
            for &v in ch.saved_scale_factors.as_flattened() {
                each(v as u32 as u64);
            }
        }
    }
}

impl Channel {
    fn stand(&self) -> ChannelStand {
        let mut tail = [0.0; FRAME_SAMPLES / 2];
        tail.copy_from_slice(&self.out[..FRAME_SAMPLES / 2]);
        ChannelStand {
            tail,
            block_len: self.prev_block_len,
            quant_step: self.quant_step,
            scale_factor_step: self.scale_factor_step,
            max_scale_factor: self.max_scale_factor,
            saved_scale_factors: self.saved_scale_factors,
            scale_factor_idx: self.scale_factor_idx,
            scale_factors: self.scale_factors,
            table_idx: self.table_idx,
            num_vec_coeffs: self.num_vec_coeffs,
        }
    }

    fn take_up(&mut self, stand: &ChannelStand) {
        self.out[..FRAME_SAMPLES / 2].copy_from_slice(&stand.tail);
        self.prev_block_len = stand.block_len;
        self.quant_step = stand.quant_step;
        self.scale_factor_step = stand.scale_factor_step;
        self.max_scale_factor = stand.max_scale_factor;
        self.saved_scale_factors = stand.saved_scale_factors;
        self.scale_factor_idx = stand.scale_factor_idx;
        self.scale_factors = stand.scale_factors;
        self.table_idx = stand.table_idx;
        self.num_vec_coeffs = stand.num_vec_coeffs;
    }
}

#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
    ch: [Channel; 2],
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
    kernels: Kernels,
    scratch: Box<ImdctScratch>,
}

impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        Decoder {
            channels,
            num_sfb,
            sfb_offsets,
            sf_offsets,
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
            kernels: Kernels::configured(),
            scratch: Box::new(ImdctScratch::new()),
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Where the stream stands between two frames, for [`Decoder::continue_from`].
    pub fn overlap(&self) -> Overlap {
        let mut overlap = Overlap {
            tail: [[0.0; FRAME_SAMPLES / 2]; 2],
            block_len: [FRAME_SAMPLES; 2],
        };
        for (c, ch) in self.ch.iter().enumerate() {
            overlap.tail[c].copy_from_slice(&ch.out[..FRAME_SAMPLES / 2]);
            overlap.block_len[c] = ch.prev_block_len;
        }
        overlap
    }

    /// Takes up a stream where another decoder left it: the next frame decodes as it would have
    /// there.
    pub fn continue_from(&mut self, overlap: &Overlap) {
        for (c, ch) in self.ch.iter_mut().enumerate() {
            ch.out[..FRAME_SAMPLES / 2].copy_from_slice(&overlap.tail[c]);
            ch.prev_block_len = overlap.block_len[c];
        }
    }

    pub fn stand(&self) -> Stand {
        Stand {
            ch: [self.ch[0].stand(), self.ch[1].stand()],
        }
    }

    pub fn take_up(&mut self, stand: &Stand) {
        for (ch, stand) in self.ch.iter_mut().zip(&stand.ch) {
            ch.take_up(stand);
        }
    }

    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        // Past the data there are only zeros to read. A count beyond it
        // would never let a stereo tile header overread, and its loop
        // takes no subframe on zero bits, so it would spin for good.
        let mut b = Bits::new(data, bits.min(data.len().saturating_mul(8)));
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        self.append_pcm(out, FRAME_SAMPLES);
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        self.append_pcm(out, FRAME_SAMPLES / 2);
        self.reset();
    }

    fn append_pcm(&self, out: &mut Vec<i16>, samples: usize) {
        let start = out.len();
        out.resize(start + samples * self.channels, 0);
        let right = (self.channels == 2).then(|| &self.ch[1].out[..samples]);
        self.kernels
            .pcm(&self.ch[0].out[..samples], right, &mut out[start..]);
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let (idx, mut signs) = codes.vec4.read_with_signs(b);
            if idx < 0 {
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
                signs = b.peek32();
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            for v in vals {
                if v != 0 {
                    let negative = signs >> 31 == 0;
                    signs <<= 1;
                    b.read(1);
                    ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                    num_zeros = 0;
                } else {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > subframe_len >> 8;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                let (code, signs) = codes.coef[table].read_with_signs(b);
                if code > 1 {
                    offset += run[code as usize] as usize;
                    let negative = signs >> 31 == 0;
                    b.read(1);
                    let v = level[code as usize];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = self.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target]
                    .iter_mut()
                    .zip(&sf_offsets)
                    .take(self.num_bands)
                {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for sf in &mut ch.saved_scale_factors[target][..self.num_bands] {
                        val += codes.scale.read(b);
                        *sf = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for ch in &self.ch[..self.channels] {
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.skip(fill);
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                // 5-bit extensions while they read 31, the last one included. An extension
                // that ends exactly at the frame's end is still read; one that does not fit is
                // not, and then the 6-bit step (already added) is not counted again.
                quant_step += quant_extension(b, step == -32);
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.consumed() < b.end {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = self.sfb_offsets[self.table_idx];
            let mut tmp = [0f32; FRAME_SAMPLES];
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let end = sfb[band + 1].min(subframe_len);
                    let exp =
                        ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = quantizer(exp);
                    for (t, &c) in tmp[sfb[band]..end]
                        .iter_mut()
                        .zip(&ch.coeffs[sfb[band]..end])
                    {
                        *t = c * quant;
                    }
                }
                imdct_half_into(
                    &tmp[..subframe_len],
                    &mut ch.out[at..at + subframe_len],
                    scale,
                    self.kernels,
                    &mut self.scratch,
                );
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            self.kernels.window_overlap(
                &mut ch.out[start..start + winlen],
                &windows()[log2(winlen) as usize - 7],
            );
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = self.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let range = sfb[band]..sfb[band + 1].min(self.subframe_len);
            if self.transform_band[band] {
                for y in range {
                    let (l, r) = (a.coeffs[y], b.coeffs[y]);
                    (a.coeffs[y], b.coeffs[y]) = (l - r, l + r);
                }
            } else {
                for y in range {
                    a.coeffs[y] *= 181.0 / 128.0;
                    b.coeffs[y] *= 181.0 / 128.0;
                }
            }
        }
    }
}

/// The quantisation step's extension after a 6-bit step of -32 or 31: 5-bit values summed while
/// each reads 31 (the first other value ends it and counts), as long as one fits before the end.
fn quant_extension(b: &mut Bits, negative: bool) -> i32 {
    let mut quant = 0;
    while b.consumed() + 5 <= b.end {
        let ext = b.read(5) as i32;
        quant += ext;
        if ext != 31 {
            break;
        }
    }
    if negative { -quant } else { quant }
}

fn quantizer(exp: i32) -> f32 {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    let scale = |exp: i32| 10f32.powf(exp as f32 / 20.0);
    let table = TABLE.get_or_init(|| std::array::from_fn(|i| scale(i as i32 - 128)));
    table
        .get(exp.wrapping_add(128) as usize)
        .copied()
        .unwrap_or_else(|| scale(exp))
}

fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [128, 256, 512].map(sine_window))
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let half = block.len() / 2;
    let (lo, hi) = block[..2 * half].split_at_mut(half);
    let (left, right) = window[..2 * half].split_at(half);
    for i in 0..half {
        let j = half - 1 - i;
        let (a, b) = (lo[i], hi[j]);
        let (wi, wj) = (left[i], right[j]);
        lo[i] = a * wj - b * wi;
        hi[j] = a * wi + b * wj;
    }
}

fn to_i16(v: f32) -> i16 {
    const UNIT_ULP_BIAS: f32 = 1.5 * (1 << 23) as f32;
    let sample = (v * 32768.0).round().clamp(-32768.0, 32767.0);
    if sample.is_nan() {
        0
    } else {
        (UNIT_ULP_BIAS + sample).to_bits() as i16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        assert_eq!(c.next, None);
    }

    fn stereo_frame() -> (Decoder, Vec<u8>, usize) {
        let mut frame = vec![0u8; 512];
        let mut bw = 0usize;
        let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
            put_bits(buf, *pos, n, bits);
            *pos += n as usize;
        };
        put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
        put_at(&mut frame, &mut bw, 1, 1); // fixed
        put_at(&mut frame, &mut bw, 0, 1); // 512
        put_at(&mut frame, &mut bw, 0, 1); // post_proc_transform=false
        put_at(&mut frame, &mut bw, 0, 8); // drc
        put_at(&mut frame, &mut bw, 0, 1); // trim
        put_at(&mut frame, &mut bw, 0, 1); // ext fill
        put_at(&mut frame, &mut bw, 0, 1); // reserved
        put_at(&mut frame, &mut bw, 0, 1); // chan_xform outer
        put_at(&mut frame, &mut bw, 0, 1); // transform=true
        put_at(&mut frame, &mut bw, 1, 1); // transform_band all true
        put_at(&mut frame, &mut bw, 1, 1); // ch0 transmit_coefs
        put_at(&mut frame, &mut bw, 1, 1); // ch1 transmit_coefs
        put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs=true
        put_at(&mut frame, &mut bw, 16, 8); // ch0 num_vec_coeffs = 64
        put_at(&mut frame, &mut bw, 16, 8); // ch1 num_vec_coeffs = 64
        put_at(&mut frame, &mut bw, 0, 6); // quant_step delta=0
        put_at(&mut frame, &mut bw, 0, 3); // modifier_len=0
        put_at(&mut frame, &mut bw, 0, 1); // ch0 mod=false
        put_at(&mut frame, &mut bw, 0, 1); // ch1 mod=false
        let decoder = Decoder::new(2, 48_000);
        let bands = decoder.num_sfb[0];
        // Scale factors: 2 channels x `bands` bands, code 1 is delta=0.
        put_at(&mut frame, &mut bw, 0, 2); // ch0 sf step=1
        put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
        put_at(&mut frame, &mut bw, 0, 2); // ch1 sf step=1
        put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
        let coef_end = 0b0101011;
        let coef_first = 0b00;
        let vector_1111 = 0b100000;
        for _ in 0..2 {
            put_at(&mut frame, &mut bw, 0, 1);
            for _ in 0..16 {
                put_at(&mut frame, &mut bw, vector_1111, 6);
                put_at(&mut frame, &mut bw, 0xA, 4);
            }
            for _ in 0..16 {
                put_at(&mut frame, &mut bw, coef_first, 2);
                put_at(&mut frame, &mut bw, 1, 1);
            }
            put_at(&mut frame, &mut bw, coef_end, 7);
        }
        let total_bits = bw + 8;
        put_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);
        (decoder, frame, total_bits)
    }

    #[test]
    fn a_stereo_frame_decodes_to_its_pinned_samples() {
        let (mut decoder, frame, bits) = stereo_frame();
        let mut pcm = Vec::new();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        pcm.clear();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
        let energy = |ch: usize| {
            pcm.iter()
                .skip(ch)
                .step_by(2)
                .map(|&s| i64::from(s).pow(2))
                .sum::<i64>()
        };
        // The two channels carry the same coefficients: the stereo transform
        // (`(l - r, l + r)`) leaves the first silent and doubles the second.
        assert_eq!(energy(0), 0);
        let (got, want) = (energy(1), 1_250_019_378i64);
        assert!(
            (got - want).abs() <= want / 1000,
            "energy {got}, pinned {want}"
        );
        for (i, want) in [
            (0, -5),
            (1, 9),
            (64, -10),
            (255, 1645),
            (256, 3816),
            (511, 12),
        ] {
            let got = pcm[2 * i + 1];
            assert!(
                (i32::from(got) - want).abs() <= 2,
                "sample {i}: {got}, pinned {want}"
            );
        }
    }
}

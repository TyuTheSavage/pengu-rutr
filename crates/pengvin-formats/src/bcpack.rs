//! A packed stream has no header. It is 12, 15 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]). BC2's
//! companion constants (the rank table and the initial dictionary) are in
//! `bcpack_bc2_tables.rs`.
//!
//! Provenance of BC2: its fifteen-lane layout, explicit 4-bit alpha through
//! the endpoint reference and colour indices through the index reference are
//! adapted from Darner `e3dc83a1` (`crates/darner-formats/src/bcpack.rs`,
//! `decode_bc2`), which adapts Mandy #2567 (GPL-3.0-or-later, revision
//! `cb947eac`). The constants come from Xbox2Windows #3293 (MIT, revision
//! `d049001a`), whose notice is in `bcpack_bc2_tables.rs`. The per-lane
//! schedule originates in microsoft/silicon-rans (MIT, revision `2f6827d`).
//! The BC2 path was checked on Darner's synthetic goldens, not on title data.

use std::fmt;

#[path = "bcpack_bc2_tables.rs"]
mod bc2_tables;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
const LOW: u32 = 1 << 24;
const ROUND_BYTES: usize = 8;
const RECORD_SLACK: usize = 32;
const STUCK: Error = Error("the stream ends early or is corrupt");

#[path = "bcpack/avx2.rs"]
mod avx2;

pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Clone, Copy, Default)]
struct Plain {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    rows: [[u16; 8]; 3],
}

type Bc7Ix = [[u8; 16]; 2];

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BucketEntry {
    /// ceil(2^32 / frequency): exact division for the offsets inside the bucket.
    recip: u64,
    /// The first slot the bucket decodes from: its start, or 1 for bucket 0.
    eff_start: u16,
    /// The frequency the bucket decodes with: f[b], or f[0] - 1 for bucket 0.
    eff_freq: u16,
    /// The bucket's last slot: one below the next bucket's start, and 65535 for
    /// the model's last bucket.
    last_slot: u16,
    /// The symbol of the bucket's first slot: 0, or 2^(b-1) for bucket b.
    base_sym: u8,
}

/// A model's buckets and its window table in one 512-byte block, so a symbol
/// costs one aligned lookup into one table.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ModelTable {
    /// Unused entries (from 9 to 15) are padding: their last slot is the top of the range.
    buckets: [BucketEntry; 16],
    /// Per 256-slot window, the bucket of its first slot: the search for a
    /// slot's bucket starts there and seldom moves on.
    window: [u8; 256],
}

/// The format's constant tables.
pub struct Tables {
    models: Box<[ModelTable; MODELS]>,
    rank1: [u32; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Ring<ColorBlock>,
    bc2: Ring<Bc2State>,
    bc3: Ring<Plain>,
    bc4: Ring<Plain>,
    bc5: Ring<Plain>,
    bc6: Ring<(Bc6Ep, Bc6Ix)>,
    bc7: Ring<(Bc7Ep, Bc7Ix)>,
    /// The same tables for fast-bcpack, when they parse there.
    fast: Option<fast_bcpack::Tables>,
}

type Ring<T> = Box<[T; HISTORY + 1]>;

fn ring<T: Copy + Default>(mut entry: impl FnMut(usize) -> T) -> Ring<T> {
    let mut ring = Box::new([T::default(); HISTORY + 1]);
    for (k, slot) in ring[1..HISTORY].iter_mut().rev().enumerate() {
        *slot = entry(k);
    }
    ring
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

/// What decides this decoder's output: its sources and tables. A store of decoded results is
/// valid only for the decoder that filled it (as larp's, GPL-3.0-or-later).
pub fn identity() -> [&'static [u8]; 5] {
    [
        include_bytes!("bcpack.rs"),
        include_bytes!("bcpack/avx2.rs"),
        include_bytes!("bcpack_bc2_tables.rs"),
        include_bytes!("bcpack-tables.bin"),
        if FAST.load(std::sync::atomic::Ordering::Relaxed) { b"fast-bcpack=0.2.0" } else { b"builtin" },
    ]
}

impl Tables {
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(include_bytes!("bcpack-tables.bin"))
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 2 B,
    /// 32 i16). Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let blank = ModelTable {
            buckets: [BucketEntry {
                last_slot: u16::MAX,
                ..Default::default()
            }; 16],
            window: [0; 256],
        };
        let mut models = Box::new([blank; MODELS]);
        for (m, table) in models.iter_mut().enumerate() {
            let freq: [u32; BUCKETS] = std::array::from_fn(|_| u32::from(r.u16()));
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut start = [1u32 << 16; BUCKETS + 1];
            let mut at = 0u32;
            for b in 0..used {
                if freq[b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[b] = at;
                at += freq[b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            for (window, b) in table.window.iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[1..].iter().filter(|&&s| s <= first).count() as u8;
            }
            for b in 0..used {
                table.buckets[b] = BucketEntry {
                    // Bucket 0 holds one symbol, so its quotient is always 0: no reciprocal.
                    recip: if b == 0 {
                        0
                    } else {
                        (1u64 << 32).div_ceil(u64::from(freq[b]))
                    },
                    eff_start: if b == 0 { 1 } else { start[b] as u16 },
                    eff_freq: (if b == 0 { freq[0] - 1 } else { freq[b] }) as u16,
                    last_slot: (start[b + 1] - 1) as u16,
                    base_sym: if b == 0 { 0 } else { 1 << (b - 1) },
                };
            }
        }
        let rank1 = r
            .bytes()
            .map(|v| u32::from(v & 15) | u32::from(v & 240) << 4);
        let rank3a = r.bytes();
        let rank3c = r.bytes();
        let rank4 = r.bytes();
        let rank5 = r.bytes();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            let mut p = Plain::default();
            for v in &mut p.ep[..ep] {
                *v = r.u8();
            }
            for v in &mut p.ix[..ix] {
                *v = r.u8();
            }
            p
        };
        let bc1 = ring(|_| ColorBlock::from_plain(plain(6, 16)));
        let bc3 = ring(|_| plain(8, 32));
        let bc4 = ring(|_| plain(2, 16));
        let bc5 = ring(|_| plain(4, 32));
        let bc6 = ring(|_| {
            // The endpoint entry's mode byte plays no part in decoding.
            r.u8();
            let mut ep = Bc6Ep::default();
            for v in ep.e.as_flattened_mut() {
                *v = r.u16();
            }
            let mut ix = Bc6Ix {
                mode: r.u8(),
                ..Default::default()
            };
            for v in &mut ix.ix {
                *v = r.u16() as i16;
            }
            (ep, ix)
        });
        let bc7 = ring(|_| {
            let mut ep = Bc7Ep {
                ctrl: r.u16(),
                ..Default::default()
            };
            for v in ep.rows.as_flattened_mut() {
                *v = r.u16();
            }
            let widths = [r.u8(), r.u8()];
            // 32 indices follow the widths. In every entry but the first
            // the word of pixel 0 equals the widths; it is an index all
            // the same, not a repeat to skip.
            let ix = widths.map(|width| {
                std::array::from_fn(|_| {
                    let v = r.u16();
                    match width {
                        1..=16 => ((v << (16 - width)) >> 8) as u8,
                        _ => 0,
                    }
                })
            });
            (ep, ix)
        });
        Ok(Tables {
            models,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc2: ring(|k| bc2_tables::DICTIONARY[k]),
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
            fast: fast_bcpack::Tables::parse(bytes).ok(),
        })
    }
}

/// Unpacks `src` (BC number `bc`, 1-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    if bc != 2
        && FAST.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(fast) = &tables.fast
        && fast_bcpack::decode(bc, src, dst, fast).is_ok()
    {
        return Ok(());
    }
    decode_impl(bc, src, dst, tables, avx2::usable())
}

static FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Decodes with Sergey Aksenov's fast-bcpack (MIT OR Apache-2.0), as VODKA does (vodka#470),
/// where it decodes: about a quarter less cpu for the same bytes on the title's BC1 and BC7
/// (#1985). BC2, which it does not read, and a stream it refuses go through this decoder.
pub fn use_fast(on: bool) {
    FAST.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn decode_impl(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    vector: bool,
) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        2 | 3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        2 => (&[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 7, 7], 2),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    let records_len = blocks * stride;
    with_records(records_len + RECORD_SLACK, |records| {
        if vector && avx2::usable() {
            Lanes::new(widths, per, src).run(tables, records, blocks, true)?;
        } else {
            let mut next = src.iter().copied();
            lanes(
                tables,
                widths,
                per,
                blocks,
                |_| next.next(),
                &mut records[..records_len],
            )?;
        }
        let records = records[..records_len].chunks_exact(stride);
        let out = dst.chunks_exact_mut(block);
        let t = tables;
        match bc {
            1 => bc1(records, out, t),
            2 => bc2(records, out, &t.bc2),
            3 => plain(records, out, &t.bc3, &BC3, bc3_pack, |s, ix| {
                pairs(&t.rank3a, &s[6..14], &mut ix[..16]);
                quads(&t.rank3c, &s[20..24], &mut ix[16..]);
            }),
            4 => plain(records, out, &t.bc4, &BC4, bc4_pack, |s, ix| {
                pairs(&t.rank4, &s[4..12], &mut ix[..16]);
            }),
            5 => plain(records, out, &t.bc5, &BC5, bc5_pack, |s, ix| {
                pairs(&t.rank5, &s[8..24], ix);
            }),
            6 => bc6(records, out, &t.bc6),
            _ => bc7(records, out, t),
        }
    })
}

fn with_records<R>(bytes: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    const LIMIT: usize = 1 << 20;
    if bytes > LIMIT {
        return f(&mut vec![0; bytes]);
    }
    thread_local! {
        static RECORDS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    RECORDS.with_borrow_mut(|records| {
        if records.len() < bytes {
            let capacity = bytes.next_power_of_two();
            records.resize(capacity, 0);
        }
        f(&mut records[..bytes])
    })
}

struct Lanes<'a> {
    src: &'a [u8],
    next: usize,
    n: usize,
    per: usize,
    x: [u32; 16],
    left: [u32; 16],
    latch: [u32; 16],
    out: [u32; 16],
    symbols: [u32; 16],
    width: [u8; 16],
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: [u8; 16],
    model: [u8; 16],
    latched: u32,
    holding: u32,
    need: u32,
    stalled: u32,
    payload: u32,
    done: u32,
    long: u32,
    reset: u32,
    idle: u32,
    bounds: [[u16; 16]; 8],
    freqs: [[u16; 16]; 9],
}

impl<'a> Lanes<'a> {
    fn new(widths: &[u8], per: usize, src: &'a [u8]) -> Self {
        let n = widths.len();
        let mut width = [0; 16];
        width[..n].copy_from_slice(widths);
        Self {
            src,
            next: 0,
            n,
            per,
            x: [0; 16],
            left: [0; 16],
            latch: [0; 16],
            out: [0; 16],
            symbols: [0; 16],
            width,
            phase: [0; 16],
            model: [0; 16],
            latched: 0,
            holding: 0,
            need: (1u32 << n) - 1,
            stalled: 0,
            payload: 0,
            done: 0,
            long: 0,
            reset: 0,
            idle: 0,
            bounds: [[0x7fff; 16]; 8],
            freqs: [[1; 16]; 9],
        }
    }

    fn run(
        &mut self,
        t: &Tables,
        records: &mut [u8],
        count: usize,
        final_chunk: bool,
    ) -> Result<(), Error> {
        assert!(avx2::usable(), "the vector lanes need AVX2 and POPCNT");
        assert!(records.len() >= count * self.n * self.per + RECORD_SLACK);
        // SAFETY: the processor has AVX2 and POPCNT, checked above.
        unsafe { avx2::run(self, t, records, count, final_chunk) }
    }

    #[inline(always)]
    fn step(&mut self, t: &Tables, j: usize) {
        let bit = 1 << j;
        if self.payload & bit == 0 {
            self.header(t, j);
            return;
        }
        let mut x = self.x[j];
        if x < LOW && self.latched & bit != 0 {
            self.latched &= !bit;
            self.left[j] = self.left[j].wrapping_sub(1);
            x = x << 8 | self.latch[j];
        }
        let drained = self.left[j] == 0;
        self.need = if drained || self.latched & bit != 0 {
            self.need & !bit
        } else {
            self.need | bit
        };
        if x > LOW {
            let (sym, next) = decode_symbol(&t.models[usize::from(self.model[j])], x);
            self.x[j] = next;
            self.out[j] = sym.into();
            self.holding |= bit;
        } else if !drained {
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            self.x[j] = x;
        } else {
            // The fragment ends; a byte read in this step does not reach the carried state.
            self.end(j);
        }
    }

    #[cold]
    fn end(&mut self, j: usize) {
        let bit = 1 << j;
        self.payload &= !bit;
        self.phase[j] = 0;
        self.need = if self.latched & bit == 0 {
            self.need | bit
        } else {
            self.need & !bit
        };
        if self.reset & bit != 0 {
            self.x[j] = 0;
        }
    }

    #[cold]
    fn header(&mut self, t: &Tables, j: usize) {
        let bit = 1 << j;
        if self.latched & bit == 0 {
            return;
        }
        let b = self.latch[j] as u8;
        self.latched &= !bit;
        self.need |= bit;
        let left = self.left[j];
        let (left, phase) = match self.phase[j] {
            0 => {
                let model = (self.width[j] - (b >> 6)) * 16 + (b & 15);
                self.model[j] = model;
                let mt = &t.models[usize::from(model)];
                for (k, bound) in self.bounds.iter_mut().enumerate() {
                    bound[j] = mt.buckets[k + 1].eff_start.wrapping_sub(1) ^ 0x8000;
                }
                for (k, freq) in self.freqs.iter_mut().enumerate() {
                    freq[j] = mt.buckets[k].eff_freq;
                }
                self.reset = if b & 0x10 != 0 {
                    self.reset | bit
                } else {
                    self.reset & !bit
                };
                self.long = if b & 0x20 != 0 {
                    self.long | bit
                } else {
                    self.long & !bit
                };
                (0, 1)
            }
            1 if self.long & bit != 0 => (b.into(), 2),
            1 => (u32::from(b) + 1, 3),
            _ => ((u32::from(b) << 8 | left) + 257, 3),
        };
        self.left[j] = left;
        self.phase[j] = phase;
        if phase == 3 {
            self.payload |= bit;
        }
    }
}


/// The bucket holding `slot`: the first whose last slot is not below it. The
/// window table gives the bucket of the window's first slot; the buckets that
/// end before `slot` are stepped over.
#[inline(always)]
fn bucket(model: &ModelTable, slot: u16) -> usize {
    let mut b = usize::from(model.window[usize::from(slot >> 8)]) & 15;
    while model.buckets[b].last_slot < slot {
        b = (b + 1) & 15;
    }
    b
}

/// The symbol and next state of state `x` (above [`LOW`]) under a model's
/// table. Bucket b > 0 holds 2^(b-1) symbols of frequency f[b] from its start
/// on; offsets and frequencies are below 2^16, where the reciprocal divides
/// exactly. Bucket 0 holds symbol 0 in slots 1 to f[0] - 1; slot 0 is never used.
#[inline(always)]
fn decode_symbol(model: &ModelTable, x: u32) -> (u8, u32) {
    let slot = x as u16;
    let e = &model.buckets[bucket(model, slot)];
    let offset = u32::from(slot).wrapping_sub(u32::from(e.eff_start));
    let q = ((u64::from(offset) * e.recip) >> 32) as u32;
    let sym = (u32::from(e.base_sym) + q) as u8;
    let next = (x >> 16)
        .wrapping_sub(q)
        .wrapping_mul(u32::from(e.eff_freq))
        .wrapping_add(offset);
    (sym, next)
}

/// Decodes `per` symbols per block on every lane into `records` (one record
/// of `widths.len() * per` symbols per block), taking input from `fetch`
/// (given the lane that takes the byte) in the order of the schedule: each
/// round the lanes step in order and take at most 8 bytes between them.
// shortcut: one lane step at a time (BC1 roughly 30-60 MB/s, BC7 15-20 MB/s
// on one core); if texture streaming needs more, run the schedule only to
// split the input per lane and decode the lanes apart.
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut l = Lanes::new(widths, per, &[]);
    let full = l.need;
    let stride = l.n * per;
    let (mut pos, mut at) = (0, 0);
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for j in 0..l.n {
            let bit = 1 << j;
            let before = taken;
            if l.stalled & bit == 0 {
                l.step(t, j);
            }
            let waiting = l.holding & l.done & bit != 0;
            // A lane that has delivered its last symbol takes no more bytes: they are the others'.
            let over = l.done & bit != 0 && pos + 1 == blocks * per;
            if l.need & bit != 0 && !waiting && !over && taken < ROUND_BYTES {
                // Past the end nothing arrives.
                if let Some(b) = fetch(j) {
                    l.latch[j] = b.into();
                    l.latched |= bit;
                    taken += 1;
                }
            }
            if (l.need & bit != 0 && before >= ROUND_BYTES) || waiting {
                l.stalled |= bit;
            } else {
                l.stalled &= !bit;
                if l.holding & bit != 0 {
                    l.holding &= !bit;
                    records[at + j * per] = l.out[j] as u8;
                    l.done |= bit;
                    moved = true;
                }
            }
        }
        if l.done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            l.done = 0;
            moved = true;
        }
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        l.idle = if taken > 0 || moved { 0 } else { l.idle + 1 };
        if l.idle > 3 {
            return Err(STUCK);
        }
    }
    Ok(())
}


fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]) as u8, interleave(s[2], s[3]) as u8)
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

fn interleave(a: u8, b: u8) -> u16 {
    let spread = |v: u8| {
        let v = u16::from(v);
        let v = (v | v << 4) & 0x0f0f;
        let v = (v | v << 2) & 0x3333;
        (v | v << 1) & 0x5555
    };
    spread(a) | spread(b) << 1
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
fn predict<'a, T: Copy>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    ring: &[T; HISTORY + 1],
    paired: bool,
    mut block: impl FnMut(&[u8], &T, &T, &mut [u8]) -> Result<T, Error>,
) -> Result<(), Error> {
    let mut history = Box::new(*ring);
    for (i, (s, out)) in records.zip(out).enumerate() {
        let (ep, ix) = references(s, paired);
        let slot = |r: usize| {
            if r == 0 {
                HISTORY
            } else {
                i.wrapping_sub(r) % HISTORY
            }
        };
        let v = block(s, &history[slot(ep)], &history[slot(ix)], out)?;
        history[i % HISTORY] = v;
    }
    Ok(())
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

struct Widths {
    ep: &'static [(usize, u32)],
    ix: [u8; 32],
    paired: bool,
}

const fn widths(ep: &'static [(usize, u32)], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

// Colour lanes carry each channel's two endpoints together.
const BC3: Widths = widths(
    &[
        (14, 5),
        (16, 6),
        (18, 5),
        (15, 5),
        (17, 6),
        (19, 5),
        (4, 8),
        (5, 8),
    ],
    16,
    16,
    true,
);
const BC4: Widths = widths(&[(2, 8), (3, 8)], 16, 0, false);
const BC5: Widths = widths(&[(4, 8), (5, 8), (6, 8), (7, 8)], 32, 0, true);

fn plain<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    ring: &[Plain; HISTORY + 1],
    w: &Widths,
    pack: fn(&Plain, &mut [u8]),
    indices: impl Fn(&[u8], &mut [u8; 32]),
) -> Result<(), Error> {
    predict(records, out, ring, w.paired, |s, ep, ix, block| {
        let mut v = Plain::default();
        for ((v, r), &(at, bits)) in v.ep.iter_mut().zip(&ep.ep).zip(w.ep) {
            *v = zz(s[at], bits).wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
        }
        indices(s, &mut v.ix);
        for ((v, r), bits) in v.ix.iter_mut().zip(&ix.ix).zip(w.ix) {
            *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
        }
        pack(&v, block);
        Ok(v)
    })
}

fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = v >> (2 * k) & 3;
        }
    }
}

fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

#[derive(Default, Clone, Copy)]
struct ColorBlock {
    endpoints: u64,
    indices: u32,
}

impl ColorBlock {
    const WIDTHS: u64 = 0x1f3f_1f1f_3f1f;

    fn from_plain(p: Plain) -> Self {
        let endpoints = u64::from_le_bytes(p.ep) & Self::WIDTHS;
        let indices = p.ix[..16]
            .iter()
            .enumerate()
            .fold(0, |n, (i, &v)| n | u32::from(v & 3) << (2 * i));
        Self { endpoints, indices }
    }

    fn write(self, out: &mut [u8]) {
        let rgb = |v: u64| (((v & 31) << 11) | ((v >> 3) & 0x7e0) | ((v >> 16) & 31)) as u16;
        let high = (self.indices >> 1) & 0x5555_5555;
        let codes = high | ((self.indices & 0x5555_5555) ^ high) << 1;
        out[..2].copy_from_slice(&rgb(self.endpoints).to_le_bytes());
        out[2..4].copy_from_slice(&rgb(self.endpoints >> 24).to_le_bytes());
        out[4..8].copy_from_slice(&codes.to_le_bytes());
    }
}

fn bc1<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    predict(records, out, &t.bc1, false, |s, ep, ix, block| {
        let raw = u64::from_le_bytes(s[2..10].try_into().unwrap());
        let signs = (raw & 0x0101_0101_0101) * 255;
        let delta = ((raw >> 1) ^ signs) & ColorBlock::WIDTHS;
        let endpoints = (ep.endpoints + delta) & ColorBlock::WIDTHS;
        let quad = |at: usize| t.rank1[usize::from(s[at])];
        let bits = quad(8) | quad(9) << 4 | quad(10) << 16 | quad(11) << 20;
        let carry = (bits & ix.indices & 0x5555_5555) << 1;
        let indices = bits ^ ix.indices ^ carry;
        let value = ColorBlock { endpoints, indices };
        value.write(block);
        Ok(value)
    })
}

const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let bits = (0..16).fold(0, |acc, p| {
        acc | BC1_CODE[usize::from(ix[p] & 3)] << (2 * p)
    });
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// BC4 half: endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let bits = (0..16).fold(0u64, |acc, p| {
        acc | BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p)
    });
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}

fn bc4_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix, out);
}

fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}

/// A BC2 block's state: its 16 alpha nibbles (kept with bias 8), the colour
/// endpoints R0 G0 B0 R1 G1 B1, and the 16 colour indices along the line.
type Bc2State = ([u8; 16], [u8; 6], [u8; 16]);

/// BC2: explicit 4-bit alpha, predicted by the endpoint reference, and colour
/// indices predicted by the index reference. A record is 30 symbols (15 lanes
/// of two): the two references (0-3), 16 alpha residuals (4-19), 6 colour
/// endpoint residuals (20-25) and 4 index residuals, one per 2x2 quad (26-29).
fn bc2<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    ring: &[Bc2State; HISTORY + 1],
) -> Result<(), Error> {
    predict(records, out, ring, true, |s, ep, ix, block| {
        let mut v: Bc2State = Default::default();
        for (p, a) in v.0.iter_mut().enumerate() {
            *a = ep.0[p].wrapping_add(zz(s[4 + p], 4)) & 15;
        }
        for c in 0..3 {
            let bits = if c == 1 { 6 } else { 5 };
            for e in 0..2 {
                let p = 3 * e + c;
                let residual = zz(s[20 + 2 * c + e], bits);
                v.1[p] = ep.1[p].wrapping_add(residual) & ((1u8 << bits) - 1);
            }
        }
        for q in 0..4 {
            let base = (q >> 1) * 8 + (q & 1) * 2;
            let rank = bc2_tables::RANK[usize::from(s[26 + q])];
            for (k, offset) in [0, 1, 4, 5].into_iter().enumerate() {
                let p = base + offset;
                v.2[p] = ix.2[p].wrapping_add(rank[k]) & 3;
            }
        }
        let alpha = (0..16).fold(0u64, |acc, p| acc | u64::from(v.0[p] ^ 8) << (4 * p));
        block[..8].copy_from_slice(&alpha.to_le_bytes());
        bc1_color(&v.1, &v.2, &mut block[8..]);
        Ok(v)
    })
}

fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    // Each byte interleaves two zigzag residuals. Extract the even and
    // odd bits once for each possible byte, shared by BC6 and BC7.
    const PAIRS: [[i16; 2]; 256] = {
        const fn residual(b: u8) -> i16 {
            let n = (b & 1) | (b >> 1 & 2) | (b >> 2 & 4) | (b >> 3 & 8);
            (n >> 1) as i16 ^ -((n & 1) as i16)
        }
        let mut table = [[0; 2]; 256];
        let mut i = 0;
        while i < 256 {
            table[i] = [residual(i as u8), residual((i >> 1) as u8)];
            i += 1;
        }
        table
    };
    let [even, odd] = PAIRS[b as usize];
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed).
fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| {
        if b == 0 || b > 16 {
            0
        } else {
            (v as u16) << (16 - b)
        }
    };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}


const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel rotation bits; only BC7 modes 4 and 5 have a rotation field.
fn rotation(ctrl: u16) -> usize {
    if matches!(ctrl & 7, 4 | 5) {
        usize::from(ctrl >> 3 & 3)
    } else {
        0
    }
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, rotation(ctrl));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

fn bc7<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    predict(records, out, &t.bc7, true, |s, (r, _), (_, rx), block| {
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let scale = prec.map(|bits| (0x1_0000u32 >> bits) as u16);
        for (row, values) in stored.into_iter().take(subsets).enumerate() {
            let base = &r.rows[if row < common { row } else { 0 }];
            ep.rows[row] = std::array::from_fn(|c| {
                let unit = scale[c / 2];
                let v = u16::from(values[c]);
                let delta = (v >> 1) ^ (v & 1).wrapping_neg();
                (base[c] & unit.wrapping_neg()).wrapping_add(delta.wrapping_mul(unit))
            });
        }
        let bits = BC7_INDEX[mode];
        let mut ix = Bc7Ix::default();
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            let bytes = offsets.map(|at| [s[at], s[at + 1]]);
            let residuals: [[i16; 2]; 8] =
                std::array::from_fn(|b| nibbles(bytes.as_flattened()[b], b < 6));
            let scale = 1u8 << (8 - bits[set]);
            let values = residuals.as_flattened();
            ix[set] = std::array::from_fn(|p| {
                let v = (values[p] as u8).wrapping_mul(scale);
                rx[set][p].wrapping_add(v) & scale.wrapping_neg()
            });
        }
        bc7_pack(&ep, &ix, prec, block);
        Ok((ep, ix))
    })
}

fn bc7_indices<const WIDTH: u32>(values: &[u8; 16], mut anchors: u32) -> u64 {
    let mut word = 0;
    for (p, &v) in values.iter().enumerate() {
        word |= u64::from(v >> (8 - WIDTH)) << (WIDTH * p as u32);
    }
    while anchors != 0 {
        let pixel = anchors.ilog2();
        let below = (1 << (WIDTH * (pixel + 1) - 1)) - 1;
        word = (word & below) | ((word >> 1) & !below);
        anchors ^= 1 << pixel;
    }
    word
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let width = u32::from(p) - u32::from(ch == 0 && pbits(mode));
        let mut channel = 0u64;
        for row in ep.rows.iter().take(subsets).rev() {
            let a = u64::from(row[2 * ch] >> (16 - width));
            let b = u64::from(row[2 * ch + 1] >> (16 - width));
            channel = (channel << (2 * width)) | (b << width) | a;
        }
        w.put(channel, ends as u32 * width);
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let anchors: u32 = match subsets {
        2 => 1 | (1 << ANCHOR2[part]),
        3 => 1 | (1 << ANCHOR3A[part]) | (1 << ANCHOR3B[part]),
        _ => 1,
    };
    let mut indices = |set: usize| {
        let bits = BC7_INDEX[usize::from(mode)][set];
        let values = &ix[set];
        let packed = match bits {
            2 => bc7_indices::<2>(values, anchors),
            3 => bc7_indices::<3>(values, anchors),
            4 => bc7_indices::<4>(values, anchors),
            _ => unreachable!(),
        };
        w.put(packed, 16 * u32::from(bits) - anchors.count_ones());
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}


/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn bc6<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    ring: &[(Bc6Ep, Bc6Ix); HISTORY + 1],
) -> Result<(), Error> {
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    predict(records, out, ring, true, |s, (r, _), (_, rx), block| {
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let wide = |at: usize| z(interleave(s[at], s[at + 1]));
        let e0 = [wide(4), wide(6), wide(8)];
        let e1 = [wide(10), wide(12), wide(14)];
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
        for (p, &v) in ix.ix.iter().enumerate() {
            let short = p == 0 || p == usize::from(anchor);
            let v = (v as u16).wrapping_add(1 << (bits - 1));
            w.put(v.into(), u32::from(bits) - u32::from(short));
        }
        block.copy_from_slice(&w.v.to_le_bytes());
        Ok((ep, ix))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lane's symbols as one fragment: uniform model, rANS from 2^24, no
    /// reset, so the lane keeps 2^24 when it ends.
    fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![0];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Interleaves per-lane fragments the way the decoder takes bytes. A lane
    /// that has finished still asks: a filler fragment (two payload bytes)
    /// brings its state to 2^24 with a byte latched, which parks it for good.
    fn stream(t: &Tables, widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
        let stride = widths.len() * per;
        let mut queues: Vec<std::collections::VecDeque<u8>> = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = records
                    .iter()
                    .flat_map(|r| r[j * per..j * per + per].to_vec())
                    .collect();
                let mut bytes = fragment(widths[j], &syms);
                bytes.extend([0, 1, 0, 0]);
                bytes.into()
            })
            .collect();
        let mut out = Vec::new();
        let mut check = vec![0; records.len() * stride];
        let fetch = |j: usize| {
            let b = queues[j]
                .pop_front()
                .expect("a parked lane asked for input");
            out.push(b);
            Some(b)
        };
        lanes(t, widths, per, records.len(), fetch, &mut check).unwrap();
        assert_eq!(check, records.concat());
        out
    }

    const BC2_LANES: [u8; 15] = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 7, 7];

    /// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
    /// code 0 (mode 6), the only one the synthetic tables define.
    fn random_records(widths: &[u8], per: usize, blocks: usize, bc7: bool) -> Vec<Vec<u8>> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        (0..blocks)
            .map(|_| {
                let mut r: Vec<u8> = (0..widths.len() * per)
                    .map(|k| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let alphabet = 1u32 << (widths[k / per] + 1);
                        (seed as u32 % alphabet) as u8
                    })
                    .collect();
                if bc7 {
                    r[30] = 0;
                    r[31] = 0;
                }
                r
            })
            .collect()
    }

    const BOUNDARY_LAYOUTS: [(u8, &[u8], usize); 7] = [
        (1, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        (2, &BC2_LANES, 2),
        (3, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        (4, &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        (5, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        (6, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        (7, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    ];

    const BOUNDARY_BLOCKS: [usize; 4] = [255, 256, 257, 1024];

    fn boundary_stream(t: &Tables, bc: u8, widths: &[u8], per: usize, blocks: usize) -> Vec<u8> {
        let mut records = random_records(widths, per, blocks, bc == 7);
        if bc == 6 {
            for r in &mut records {
                r[30] %= 14;
            }
        }
        stream(t, widths, per, &records)
    }

    #[test]
    fn fast_bcpack_decodes_as_this_decoder_with_the_builtin_tables() {
        let t = Tables::builtin().unwrap();
        let fast = t.fast.as_ref().expect("the builtin tables parse for fast-bcpack");
        for (bc, widths, per) in BOUNDARY_LAYOUTS {
            if bc == 2 {
                continue;
            }
            for blocks in BOUNDARY_BLOCKS {
                let block = if bc == 1 || bc == 4 { 8 } else { 16 };
                let src = boundary_stream(&t, bc, widths, per, blocks);
                let (mut ours, mut theirs) = (vec![0u8; blocks * block], vec![0u8; blocks * block]);
                let mine = decode_impl(bc, &src, &mut ours, &t, avx2::usable());
                let other = fast_bcpack::decode(bc, &src, &mut theirs, fast);
                assert_eq!(mine.is_ok(), other.is_ok(), "BC{bc}, {blocks} blocks");
                assert!(ours == theirs, "BC{bc}, {blocks} blocks");
            }
        }
    }
}

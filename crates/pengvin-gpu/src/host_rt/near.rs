use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::pool::CompactedSizeSlot;

pub(crate) const RADIUS: f32 = 64.0;
const HOLD: Duration = Duration::from_secs(3);
const EVERY: Duration = Duration::from_millis(250);
const MOST: u32 = 1 << 20;

pub(crate) type Box3 = [f32; 6];

#[derive(Clone, Default)]
pub(crate) enum Bounds {
    #[default]
    Unknown,
    Waiting(Arc<[Part]>),
    Known(Box3),
}

pub(crate) struct Part {
    pub(crate) slot: CompactedSizeSlot,
    pub(crate) form: Form,
    pub(crate) transformed: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Form {
    Quant24,
    Extremes,
}

impl Form {
    pub(crate) fn words(self) -> u32 {
        match self {
            Self::Quant24 => 8,
            Self::Extremes => 6,
        }
    }
}

pub(crate) const MARK: u32 = 1;

impl Part {
    fn read(&self) -> Option<Option<Box3>> {
        if u32::from_le_bytes(self.slot.read_bytes::<4>(0)?) != MARK {
            return None;
        }
        let got = match self.form {
            Form::Quant24 => quant24_box(&self.slot.read_bytes::<32>(4)?),
            Form::Extremes => extremes_box(&self.slot.read_bytes::<24>(4)?),
        };
        if !self.transformed {
            return Some(got);
        }
        let raw = self.slot.read_bytes::<48>(4 + u64::from(self.form.words()) * 4)?;
        let m: [f32; 12] = std::array::from_fn(|i| f32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap()));
        Some(got.map(|b| transformed(&m, b)).filter(|b| b.iter().all(|v| v.is_finite())))
    }
}

impl Bounds {
    pub(crate) fn known(&mut self) -> Option<Box3> {
        if let Self::Waiting(parts) = self {
            let mut total: Option<Box3> = None;
            let mut whole = true;
            for part in parts.iter() {
                match part.read()? {
                    Some(got) => total = Some(total.map_or(got, |t| union(t, got))),
                    None => whole = false,
                }
            }
            *self = total.filter(|_| whole).map_or(Self::Unknown, Self::Known);
        }
        match self {
            Self::Known(b) => Some(*b),
            _ => None,
        }
    }
}

fn extremes_box(raw: &[u8; 24]) -> Option<Box3> {
    let word = |i: usize| u32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap());
    let value = |key: u32| f32::from_bits(if key & 0x8000_0000 != 0 { key ^ 0x8000_0000 } else { !key });
    let b: Box3 = std::array::from_fn(|i| if i < 3 { -value(word(i + 3)) } else { value(word(i - 3)) });
    (b.iter().all(|v| v.is_finite()) && (0..3).all(|i| b[i] <= b[i + 3])).then_some(b)
}

fn quant24_box(header: &[u8; 32]) -> Option<Box3> {
    let f = |at: usize| f32::from_le_bytes(header[at..at + 4].try_into().unwrap());
    let (bias, scale) = ([f(0), f(4), f(8)], [f(16), f(20), f(24)]);
    if scale == [0.0; 3] {
        return None;
    }
    let widest = [16_777_215.0f32, 16_777_215.0, 65_535.0];
    let ends: [(f32, f32); 3] = std::array::from_fn(|i| {
        let (a, b) = (bias[i], bias[i] + scale[i] * widest[i]);
        (a.min(b), a.max(b))
    });
    let order = match u32::from_le_bytes(header[12..16].try_into().unwrap()) {
        0 => [2, 1, 0],
        1 => [1, 2, 0],
        _ => [0, 1, 2],
    };
    let b = [ends[order[0]].0, ends[order[1]].0, ends[order[2]].0, ends[order[0]].1, ends[order[1]].1, ends[order[2]].1];
    b.iter().all(|v| v.is_finite()).then_some(b)
}

pub(crate) fn reach_code(b: Box3) -> u8 {
    let far: f32 = (0..3).map(|i| b[i].abs().max(b[i + 3].abs()).powi(2)).sum::<f32>().sqrt();
    (4.0 * far.max(1.0).log2()).ceil().clamp(0.0, 62.0) as u8 + 1
}

fn union(a: Box3, b: Box3) -> Box3 {
    std::array::from_fn(|i| if i < 3 { a[i].min(b[i]) } else { a[i].max(b[i]) })
}

fn transformed(m: &[f32; 12], b: Box3) -> Box3 {
    let mut out = [0.0; 6];
    for i in 0..3 {
        let row = &m[i * 4..i * 4 + 4];
        let (mut lo, mut hi) = (row[3], row[3]);
        for j in 0..3 {
            let (p, q) = (row[j] * b[j], row[j] * b[j + 3]);
            lo += p.min(q);
            hi += p.max(q);
        }
        (out[i], out[i + 3]) = (lo, hi);
    }
    out
}

#[derive(Default)]
pub(crate) struct Near {
    seen: HashMap<u64, Instant>,
    read: HashMap<u64, Instant>,
    generation: u64,
}

impl Near {
    pub(crate) fn has(&self, blas: u64) -> bool {
        self.seen.contains_key(&blas)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn look(
        &mut self,
        tlas: u64,
        instances: u64,
        count: u32,
        now: Instant,
        read: impl FnOnce(u64, &mut [u8]) -> bool,
        bounds: impl FnMut(u64) -> Option<Box3>,
    ) {
        if instances == 0
            || count > MOST
            || self.read.get(&tlas).is_some_and(|at| now.duration_since(*at) < EVERY)
        {
            return;
        }
        self.read.retain(|_, at| now.duration_since(*at) < HOLD);
        self.read.insert(tlas, now);
        let mut raw = vec![0u8; count as usize * 64];
        if read(instances, &mut raw) {
            self.saw(raw.as_chunks::<64>().0, now, bounds);
        }
    }

    fn saw(&mut self, instances: &[[u8; 64]], now: Instant, mut bounds: impl FnMut(u64) -> Option<Box3>) {
        let mut changed = false;
        for blas in instances.iter().filter_map(|i| near_blas(i, &mut bounds)) {
            changed |= self.seen.insert(blas, now).is_none();
        }
        let before = self.seen.len();
        self.seen.retain(|_, at| now.duration_since(*at) < HOLD);
        if changed || self.seen.len() != before {
            self.generation += 1;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.read.clear();
        if !self.seen.is_empty() {
            self.seen.clear();
            self.generation += 1;
        }
    }
}

fn near_blas(instance: &[u8; 64], bounds: &mut impl FnMut(u64) -> Option<Box3>) -> Option<u64> {
    let word = |i: usize| u32::from_le_bytes(instance[i * 4..][..4].try_into().unwrap());
    let blas = u64::from(word(14)) | u64::from(word(15)) << 32;
    if blas == 0 || word(12) >> 24 == 0 {
        return None;
    }
    let m: [f32; 12] = std::array::from_fn(|i| f32::from_bits(word(i)));
    let b = bounds(blas).map_or([m[3], m[7], m[11], m[3], m[7], m[11]], |b| transformed(&m, b));
    let gap: f32 = (0..3).map(|i| (b[i].max(0.0) + (-b[i + 3]).max(0.0)).powi(2)).sum();
    (gap <= RADIUS * RADIUS).then_some(blas)
}

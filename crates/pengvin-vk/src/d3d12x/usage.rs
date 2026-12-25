use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const SLICES: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Slice {
    Rt,
    Textures,
    Targets,
    Buffers,
    Other,
}

static BY_USE: [AtomicU64; SLICES] = [const { AtomicU64::new(0) }; SLICES];

fn classify(dimension: u32, flags: u32, acceleration_structure: bool) -> Slice {
    match dimension {
        1 if acceleration_structure || flags & 0x100 != 0 => Slice::Rt,
        1 => Slice::Buffers,
        2..=4 if flags & 0x3 != 0 => Slice::Targets,
        2..=4 => Slice::Textures,
        _ => Slice::Other,
    }
}

pub struct Charge {
    slice: Slice,
    bytes: u64,
}

impl Charge {
    fn new(slice: Slice, bytes: u64) -> Self {
        BY_USE[slice as usize].fetch_add(bytes, Relaxed);
        Self { slice, bytes }
    }

    pub fn resource(dimension: u32, flags: u32, acceleration_structure: bool, bytes: u64) -> Self {
        Self::new(classify(dimension, flags, acceleration_structure), bytes)
    }

    pub fn acceleration_structure(bytes: u64) -> Self {
        Self::new(Slice::Rt, bytes)
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        BY_USE[self.slice as usize].fetch_sub(self.bytes, Relaxed);
    }
}

pub(crate) fn by_use() -> Option<(u64, [u64; SLICES])> {
    let (allocated, _) = super::accounts::heap_usage()?;
    let mut parts = BY_USE.each_ref().map(|bytes| bytes.load(Relaxed));
    let known = parts[..Slice::Other as usize].iter().sum::<u64>();
    parts[Slice::Other as usize] = allocated.saturating_sub(known);
    Some((allocated, parts))
}

pub(crate) mod buffer;

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use pengvin_probe::Mutex;
use pengvin_shader::indexed_abi::{HEAP_SAMPLERS, MAX_SAMPLERS, SAMP_MAGIC};
use pengvin_shader::spirv::NvkFeatures;

use super::slot::SAMPLER_INCREMENT;
use crate::vk::ffi::VkSampler;
use crate::vk::native_heap::NativeHeap;

pub(super) type Header = [u32; 8];

const WINDOW: u64 = 16 << 20;
const PITCH: u32 = 2;
const BLOCK_LINEAR: u32 = 3;
const NORMALIZED: u32 = 1 << 17;
const UNSIGNED: u32 = 6;

struct Samplers {
    headers: Box<[UnsafeCell<Header>]>,
    start: AtomicU64,
    end: AtomicU64,
    map: AtomicPtr<Header>,
}

struct Mirror {
    heap: &'static NativeHeap,
    buffers: bool,
    samplers: Samplers,
}

// SAFETY: a sampler's header is written once, before its handle is given to anyone; the map is of
// memory the driver keeps, and a slot is written only by the call the title makes to write it.
unsafe impl Send for Mirror {}
unsafe impl Sync for Mirror {}

static MIRROR: OnceLock<Mirror> = OnceLock::new();
static HEAPS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

pub(super) fn open(heap: &'static NativeHeap, features: NvkFeatures) {
    MIRROR.get_or_init(|| Mirror {
        heap,
        buffers: features.has(NvkFeatures::BUFFER_MIRROR),
        samplers: Samplers {
            headers: (0..MAX_SAMPLERS).map(|_| UnsafeCell::new([0; 8])).collect(),
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
            map: AtomicPtr::new(std::ptr::null_mut()),
        },
    });
}

pub(crate) fn is_open() -> bool {
    MIRROR.get().is_some()
}

pub(super) fn heap_made(kind: u32, start: u64, bytes: u64) {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if !heaps.contains(&(kind, start, bytes)) {
        heaps.push((kind, start, bytes));
    }
    bind(kind, start, bytes);
}

pub(super) fn ready() {
    for &(kind, start, bytes) in HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        bind(kind, start, bytes);
    }
}

fn bind(kind: u32, start: u64, bytes: u64) {
    let Some(mirror) = MIRROR.get() else { return };
    let bound = match kind {
        0 => mirror.heap.bind_resources(start, bytes, bytes.min(WINDOW)),
        1 => mirror.heap.bind_samplers(start, bytes).map(|map| {
            let samplers = &mirror.samplers;
            samplers.map.store(map, Ordering::Relaxed);
            samplers.end.store(start + bytes, Ordering::Relaxed);
            samplers.start.store(start, Ordering::Release);
            samplers_written(start, bytes);
        }),
        _ => return,
    };
    match bound {
        Ok(()) => tracing::info!(kind, start = format_args!("{start:#x}"), bytes, "descriptor heap given to the card's own tables"),
        Err(err) => tracing::error!(%err, kind, start = format_args!("{start:#x}"), bytes, "descriptor heap not given to the card: its textures read as zero"),
    }
}

pub(super) fn sampler_made(sampler: VkSampler, slot: u32) {
    let Some(mirror) = MIRROR.get() else { return };
    let Some(header) = mirror.samplers.headers.get(slot as usize) else { return };
    // SAFETY: `slot` is given once, under the lock of the slots, and read only through its handle.
    unsafe { *header.get() = mirror.heap.sampler(sampler) };
    if slot >= HEAP_SAMPLERS {
        tracing::warn!(slot, "a sampler past the card's table: a texture picked per lane reads it as another");
    } else if let Err(err) = mirror.heap.place_sampler(sampler, crate::vk::native_heap::SAMPLERS - HEAP_SAMPLERS + slot) {
        tracing::error!(%err, slot, "sampler not placed in the card's table");
    }
}

pub(super) fn samplers_written(at: u64, bytes: u64) {
    let Some(mirror) = MIRROR.get() else { return };
    let samplers = &mirror.samplers;
    let start = samplers.start.load(Ordering::Acquire);
    let end = samplers.end.load(Ordering::Relaxed);
    if start == 0 || at < start || at >= end {
        return;
    }
    let map = samplers.map.load(Ordering::Relaxed);
    let step = u64::from(SAMPLER_INCREMENT);
    for k in 0..bytes.min(end - at) / step {
        let slot = at + k * step;
        // SAFETY: inside the title's sampler heap, which the call that brought us here wrote.
        let [magic, index, ..] = unsafe { (slot as *const [u32; 4]).read_unaligned() };
        let index = if magic == SAMP_MAGIC { index as usize } else { 0 };
        let header = samplers.headers.get(index).map_or([0; 8], |h| unsafe { *h.get() });
        // SAFETY: the map holds one header for each slot of the heap.
        unsafe { map.add(((slot - start) / step) as usize).write_volatile(header) };
    }
}

#[inline]
pub(super) fn buffer_slot(words: &Header) -> Header {
    match MIRROR.get() {
        Some(mirror) if mirror.buffers => buffer::header(words),
        _ => *words,
    }
}

#[inline]
pub(super) fn is_texture(words: &Header) -> bool {
    matches!(words[3] >> 28, PITCH | BLOCK_LINEAR) && words[4] & NORMALIZED != 0
}

#[inline]
pub(super) fn is_unsigned(words: &Header) -> bool {
    is_texture(words) && words[3] >> 12 & 0xf == UNSIGNED
}

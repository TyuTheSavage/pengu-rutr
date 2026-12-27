use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Release}};

use pengvin_probe::Mutex;
use pengvin_shader::indexed_abi::{
    BINDING_GLOBALS, BINDING_SAMPLED_BASE, BINDING_SAMPLERS, BINDING_STORAGE_BASE, HEAP_POOL_AT, HEAP_POOL_SLOTS,
    HEAP_BUFFERS, HEAP_BUFFERS_AT, HEAP_SAMPLED_AT, HEAP_SLOTS, HEAP_STORAGE_AT, IMG_NUMBER_WORD, RuntimeGlobals, TOTAL_BINDINGS,
};
use pengvin_shader::spirv::{ROOT_SET, ROOTS_PER_KIND};

use super::Globals;
use crate::vk::ffi::*;
use crate::vk::heap::{Descriptor, DescriptorHeap, Placed, Roots, buffer};
use crate::vk::{SamplerDesc, VkContext, VkError};

const NULL: Descriptor = [0; 8];

const _: () = assert!(HEAP_POOL_SLOTS as u64 * 32 == crate::d3d12x::bindless_split::BINDLESS_POOL_BYTES);

pub(crate) struct Heap {
    pub(super) card: DescriptorHeap,
    views: Mutex<HashMap<VkImageView, [Descriptor; 2]>>,
    samplers: Mutex<HashMap<VkSampler, Descriptor>>,
    shown: Mutex<Vec<Descriptor>>,
    globals: Globals,
    pool: AtomicU64,
    pool_slots: AtomicU32,
    rows: Mutex<Vec<u32>>,
}

pub(crate) const ROOTS: Roots = Roots { set: ROOT_SET, each: ROOTS_PER_KIND, buffers_at: HEAP_BUFFERS_AT };
pub(crate) const ROOT_WORDS: usize = 3 * ROOTS_PER_KIND as usize;
const ROW: u32 = 256;

/// Descriptors of buffers one list names, given back once dropped: what the card reads them for has to be over.
pub(crate) struct Row {
    heap: &'static Heap,
    first: u32,
    used: u32,
}

impl Row {
    /// Where the buffer's descriptor lies after [`HEAP_BUFFERS_AT`], or `None` once the row is full.
    pub(crate) fn describe(&mut self, address: u64, bytes: u32) -> Option<u32> {
        if self.used == ROW {
            return None;
        }
        let at = self.first + self.used;
        self.used += 1;
        self.heap.card.write_image(HEAP_BUFFERS_AT + at, &buffer(address, bytes));
        Some(at)
    }
}

impl Drop for Row {
    fn drop(&mut self) {
        locked(&self.heap.rows).push(self.first);
    }
}

static HEAP: OnceLock<Heap> = OnceLock::new();

pub(crate) fn current() -> Option<&'static Heap> {
    HEAP.get()
}

pub(super) fn start(ctx: &'static VkContext, globals: Globals) -> Result<&'static Heap, VkError> {
    let placed = [
        Placed { first: BINDING_SAMPLED_BASE, count: BINDING_STORAGE_BASE - BINDING_SAMPLED_BASE, at: HEAP_SAMPLED_AT },
        Placed { first: BINDING_STORAGE_BASE, count: TOTAL_BINDINGS - BINDING_STORAGE_BASE, at: HEAP_STORAGE_AT },
    ];
    let card = DescriptorHeap::new(ctx, HEAP_SLOTS, BINDING_GLOBALS, BINDING_SAMPLERS, &placed, ROOTS)?;
    let heap = Heap {
        card,
        views: Mutex::default(),
        samplers: Mutex::default(),
        shown: Mutex::new(vec![NULL; HEAP_POOL_AT as usize]),
        globals,
        pool: AtomicU64::new(0),
        pool_slots: AtomicU32::new(0),
        // The first descriptor of all stays zeroes, a buffer of no bytes.
        rows: Mutex::new((1..HEAP_BUFFERS / ROW).rev().map(|row| row * ROW).collect()),
    };
    if HEAP.set(heap).is_err() {
        return Err(VkError::Unsupported("the descriptor heap was already made".into()));
    }
    tracing::info!(images = HEAP_SLOTS, pool = HEAP_POOL_SLOTS, "indexed descriptors: in the card's own table");
    Ok(HEAP.get().unwrap())
}

fn locked<T>(m: &Mutex<T>) -> pengvin_probe::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn place(storage: bool, slot: u32) -> u32 {
    slot + if storage { HEAP_STORAGE_AT } else { HEAP_SAMPLED_AT }
}

pub(crate) fn viewed(view: VkImageView, info: &VkImageViewCreateInfo, usage: VkFlags) {
    let Some(heap) = current() else { return };
    let kinds = [
        (VK_IMAGE_USAGE_SAMPLED_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        (VK_IMAGE_USAGE_STORAGE_BIT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
    ];
    if kinds.iter().all(|&(bit, _)| usage & bit == 0) {
        return;
    }
    let described = kinds.map(|(bit, kind)| {
        let made = (usage & bit != 0).then(|| heap.card.describe_image(info, kind));
        made.flatten().unwrap_or(NULL)
    });
    locked(&heap.views).insert(view, described);
}

pub(crate) fn unviewed(view: VkImageView) {
    if let Some(heap) = current() {
        locked(&heap.views).remove(&view);
    }
}

fn shown_buffer(words: &[u32; 8]) -> Option<Descriptor> {
    let [low, high, records, ..] = *words;
    let base = u64::from(low) | u64::from(high & 0xffff) << 32;
    let bytes = u64::from(records) * u64::from((high >> 16 & 0x3fff).max(1));
    (base != 0 && bytes != 0).then(|| buffer(crate::um::to_gpu_va(base), bytes.min(u64::from(u32::MAX)) as u32))
}

impl Heap {
    pub(super) fn sampled(&self, sampler: VkSampler, desc: &SamplerDesc) {
        if let Some(words) = self.card.describe_sampler(desc) {
            locked(&self.samplers).insert(sampler, words);
        }
    }

    pub(super) fn point_sampler(&self, slot: u32, sampler: VkSampler) {
        let words = locked(&self.samplers).get(&sampler).copied();
        match words {
            Some(words) => self.card.write_sampler(slot, &words),
            None => tracing::warn!(slot, "descriptor heap: a sampler nothing described"),
        }
    }

    pub(super) fn point(&self, storage: bool, slot: u32, view: Option<VkImageView>) {
        let described = view.and_then(|view| locked(&self.views).get(&view).copied());
        let words = described.map_or(NULL, |kinds| kinds[usize::from(storage)]);
        let at = place(storage, slot);
        locked(&self.shown)[at as usize] = words;
        self.card.write_image(at, &words);
    }

    pub(crate) fn images(&self) -> VkBuffer {
        self.card.images()
    }

    pub(crate) fn row(&'static self) -> Option<Row> {
        locked(&self.rows).pop().map(|first| Row { heap: self, first, used: 0 })
    }

    pub(crate) fn push_roots(&self, cmd: VkCommandBuffer, graphics: bool, first: usize, words: &[u32]) {
        self.card.push_roots(cmd, !graphics, first, words);
    }

    /// Fills `out`, one descriptor for each of the title's `slots`, with the image or the buffer the slot shows.
    pub(crate) fn mirror(&self, slots: impl Iterator<Item = [u32; 8]>, mut out: impl FnMut(usize, Descriptor)) {
        let shown = locked(&self.shown);
        for (i, words) in slots.enumerate() {
            out(i, if super::is_image_handle(&words) {
                shown.get(words[IMG_NUMBER_WORD] as usize).copied().unwrap_or(NULL)
            } else {
                shown_buffer(&words).unwrap_or(NULL)
            });
        }
    }

    pub(crate) fn mirrored_pool(&self, start: u64, slots: u32) {
        self.pool.store(start, Release);
        self.pool_slots.store(slots, Release);
    }

    fn globals(&self) -> Globals {
        let slots = self.pool_slots.load(Acquire);
        let pool = crate::um::to_gpu_va(self.pool.load(Acquire));
        let abi = RuntimeGlobals {
            mirror_va: if slots == 0 { 0 } else { pool.wrapping_sub(u64::from(HEAP_POOL_AT) * 32) },
            mirror_slots: slots,
            ..self.globals.abi
        };
        Globals { abi, ..self.globals }
    }

    pub(crate) fn with_shader<R>(&self, compute: bool, next: *const std::ffi::c_void, make: impl FnOnce(*const std::ffi::c_void, VkFlags) -> R) -> R {
        self.card.with_shader(compute, next, make)
    }

    pub(super) fn bind(&self, cmd: VkCommandBuffer) {
        self.card.bind(cmd, &self.globals());
    }
}

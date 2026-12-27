//! Ordering: writer stores slot then marks block dirty (a Release store to its own thread's word, or `fetch_or` on the shared one); a prologue swap (Acquire) that sees the dirty bit also sees the slot bytes.
//! Lock order: `clocks.prologue` -> `URGENT_QUEUE` (leaf) / `ENGINE` (leaf) -> lane / queue locks -> ring lock (leaf).
//! Urgent worker never takes `clocks.prologue` and drops `ENGINE` before `clocks.urgent_pool` or urgent lane lock.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Mutex, MutexGuard};

pub(crate) use crate::d3d12x::sync::UrgentSlotCopy;
use crate::d3d12x::descriptors::indexed::heap::{self, Heap};
use pengvin_shader::indexed_abi::{HEAP_POOL_AT, HEAP_POOL_SLOTS};
use crate::d3d12x::backend::{
    self, VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
    VkBuffer, VkBufferCopy,
    VkCommandBuffer, VkMemoryBarrier2,
};
use crate::vk::host::ProviderFacts;

// Mirror covers only MiB 0..10 of the placed shader-visible CBV/SRV/UAV heap; MiB 10.. is untouched (card writes / unhooked title writes).
pub(crate) const BINDLESS_POOL_BYTES: u64 = 10 << 20;
const BLOCK_SHIFT: u32 = 11;
const BLOCK: u64 = 1 << BLOCK_SHIFT;
const BLOCKS: usize = (BINDLESS_POOL_BYTES >> BLOCK_SHIFT) as usize;
const WORDS: usize = BLOCKS / 64;
const SLOT: u64 = 32;
const STAGING_BYTES: u64 = 16 << 20;
const REGION_ALIGN: u64 = 256;
const MAP_ALIGN: u64 = 64 << 10;

const _: () = assert!(BLOCKS == 5120 && WORDS == 80 && BLOCKS.is_multiple_of(64));
const _: () = assert!(BLOCK.is_multiple_of(SLOT) && STAGING_BYTES >= BINDLESS_POOL_BYTES);

const SUMMARY: usize = WORDS.div_ceil(64);

struct Mine {
    words: [AtomicU64; WORDS],
    summary: [AtomicU64; SUMMARY],
}

impl Mine {
    #[inline]
    fn mark_block(&self, block: u64) {
        let w = (block >> 6) as usize;
        let Some(word) = self.words.get(w) else {
            return;
        };
        word.store(word.load(Ordering::Relaxed) | 1 << (block & 63), Ordering::Release);
        let summary = &self.summary[w >> 6];
        summary.store(summary.load(Ordering::Relaxed) | 1 << (w & 63), Ordering::Release);
    }
}

struct Dirty {
    words: [AtomicU64; WORDS],
    threads: Mutex<Vec<Arc<Mine>>>,
}

thread_local! {
    static MINE: Arc<Mine> = {
        let mine = Arc::new(Mine {
            words: [const { AtomicU64::new(0) }; WORDS],
            summary: [const { AtomicU64::new(0) }; SUMMARY],
        });
        DIRTY.threads.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&mine));
        mine
    };
}

impl Dirty {
    const fn new() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; WORDS],
            threads: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    fn mark_slots_here(&self, offs: &mut impl Iterator<Item = u64>) {
        let marked = MINE.try_with(|mine| slot_blocks(&mut *offs, |b| mine.mark_block(b)));
        if marked.is_err() {
            slot_blocks(&mut *offs, |b| self.mark_block(b));
        }
    }

    #[inline]
    fn mark_block(&self, block: u64) {
        if let Some(w) = self.words.get((block >> 6) as usize) {
            w.fetch_or(1 << (block & 63), Ordering::Release);
        }
    }

    #[inline]
    #[cfg(test)]
    fn mark_slot(&self, off: u64) {
        slot_blocks(&mut std::iter::once(off), |b| self.mark_block(b));
    }

    fn mark_span(&self, from: u64, to: u64) {
        if from >= to {
            return;
        }
        let (first, last) = (from >> BLOCK_SHIFT, (to - 1) >> BLOCK_SHIFT);
        let mut b = first;
        while b <= last {
            let word = (b >> 6) as usize;
            let lo = b & 63;
            let hi = (last - (b & !63)).min(63);
            let mask = if hi - lo == 63 { u64::MAX } else { ((1u64 << (hi - lo + 1)) - 1) << lo };
            self.words[word].fetch_or(mask, Ordering::Release);
            b = (b & !63) + hi + 1;
        }
    }

    fn mark_all(&self) {
        for w in &self.words {
            w.store(u64::MAX, Ordering::Release);
        }
    }

    fn clear(&self) {
        for w in &self.words {
            w.store(0, Ordering::Release);
        }
        self.threads.lock().unwrap_or_else(|e| e.into_inner()).retain(|mine| {
            for w in mine.summary.iter().chain(&mine.words) {
                w.store(0, Ordering::Release);
            }
            Arc::strong_count(mine) > 1
        });
    }

    fn any(&self) -> bool {
        self.words.iter().any(|w| w.load(Ordering::Relaxed) != 0)
            || self
                .threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|mine| mine.summary.iter().any(|w| w.load(Ordering::Relaxed) != 0))
    }

    fn take(&self) -> [u64; WORDS] {
        let mut taken = std::array::from_fn(|i| {
            let word = &self.words[i];
            if word.load(Ordering::Acquire) == 0 {
                0
            } else {
                word.swap(0, Ordering::AcqRel)
            }
        });
        self.threads.lock().unwrap_or_else(|e| e.into_inner()).retain(|mine| {
            let gone = Arc::strong_count(mine) == 1;
            if gone {
                std::sync::atomic::fence(Ordering::Acquire);
            }
            for (half, summary) in mine.summary.iter().enumerate() {
                if summary.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let mut held = summary.swap(0, Ordering::AcqRel);
                while held != 0 {
                    let w = half * 64 + held.trailing_zeros() as usize;
                    held &= held - 1;
                    taken[w] |= mine.words[w].swap(0, Ordering::AcqRel);
                }
            }
            !gone
        });
        taken
    }

    fn put_back(&self, from: u64, len: u64) {
        self.mark_span(from, from + len);
    }
}

#[inline]
fn slot_blocks(offs: &mut impl Iterator<Item = u64>, mut mark: impl FnMut(u64)) {
    let mut prev = u64::MAX;
    for off in offs {
        let first = off >> BLOCK_SHIFT;
        let last = (off + SLOT - 1).min(BINDLESS_POOL_BYTES - 1) >> BLOCK_SHIFT;
        if first != prev {
            mark(first);
        }
        if last != first {
            mark(last);
        }
        prev = last;
    }
}

fn spans_of(words: &[u64; WORDS]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let tz = w.trailing_zeros();
            let ones = (w >> tz).trailing_ones();
            let start = (i as u64 * 64 + u64::from(tz)) << BLOCK_SHIFT;
            let len = u64::from(ones) << BLOCK_SHIFT;
            match out.last_mut() {
                Some((at, n)) if *at + *n == start => *n += len,
                _ => out.push((start, len)),
            }
            let done = tz + ones;
            w = if done >= 64 { 0 } else { w & (u64::MAX << done) };
        }
    }
    out
}

struct Ring {
    cap: u64,
    head: u64,
    tail: u64,
    live: VecDeque<(u64, u64, bool)>,
}

impl Ring {
    fn new(cap: u64) -> Self {
        Self { cap, head: 0, tail: 0, live: VecDeque::new() }
    }

    fn free(&self) -> u64 {
        self.cap - (self.head - self.tail)
    }

    fn room(&self, align: u64) -> u64 {
        let free = self.free();
        let pos = self.head % self.cap;
        let aligned = pos.next_multiple_of(align);
        let here = if aligned <= self.cap {
            (self.cap - aligned).min(free.saturating_sub(aligned - pos))
        } else {
            0
        };
        let wrapped = free.saturating_sub(self.cap - pos);
        here.max(wrapped)
    }

    fn alloc(&mut self, bytes: u64, align: u64) -> Option<(u64, u64)> {
        if bytes == 0 || bytes > self.cap {
            return None;
        }
        let pos = self.head % self.cap;
        let aligned = pos.next_multiple_of(align);
        let (offset, total) = if aligned + bytes <= self.cap {
            (aligned, aligned - pos + bytes)
        } else {
            (0, self.cap - pos + bytes)
        };
        if total > self.free() {
            return None;
        }
        let start = self.head;
        self.live.push_back((start, start + total, false));
        self.head += total;
        Some((offset, start))
    }

    fn release(&mut self, ticket: u64) {
        if let Some(e) = self.live.iter_mut().find(|e| e.0 == ticket) {
            e.2 = true;
        }
        while let Some(&(_, end, true)) = self.live.front() {
            self.tail = end;
            self.live.pop_front();
        }
    }
}

struct CardBuffers {
    _staging: Option<crate::vk::VkBufferAlloc>,
    card_buf: VkBuffer,
    card_mem: u64,
    card_cpu: *mut u8,
    staging_buf: VkBuffer,
    mapped: *mut u8,
    ring: Mutex<Ring>,
}

// SAFETY: `mapped` is the persistent mapping of `staging`. Its bytes are written only inside a region
// the ring handed to one caller, under `ENGINE`. `card_cpu` is written only by `heap_made`, under
// `ENGINE`, before any copy of the card's can write the same bytes.
unsafe impl Send for CardBuffers {}
unsafe impl Sync for CardBuffers {}

impl CardBuffers {
    fn make(vk: &backend::VkBackend) -> Result<Self, String> {
        use crate::vk::ffi::{
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        };
        let usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let local = host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let mapped = || {
            let host_info = vk.ctx.host();
            if !host_info.gfx11_0() && host_info.generation() != Some(pengvin_shader::HostGfx::Gfx10_3) {
                return None;
            }
            let kind = vk.ctx.find_memory_type(u32::MAX, local, 0)?;
            if !vk.ctx.device_local_fits(kind, STAGING_BYTES) {
                return None;
            }
            let allocated = vk.ctx.create_shared_buffer_in(STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local, false, 1u32 << kind).ok()?;
            if allocated.mapped.is_null() {
                return None;
            }
            Some(allocated)
        };
        let staging = match mapped() {
            Some(buffer) => buffer,
            None => {
                let buffer = vk.ctx.create_shared_buffer(STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, false)
                    .map_err(|e| format!("the staging ring: {e:?}"))?;
                if buffer.mapped.is_null() {
                    return Err("the staging ring is not mapped".into());
                }
                buffer
            }
        };
        let ring = Mutex::new(Ring::new(STAGING_BYTES));
        if let Some(heap) = heap::current() {
            return Ok(Self {
                card_buf: heap.images(),
                card_mem: 0,
                card_cpu: std::ptr::null_mut(),
                staging_buf: staging.buffer,
                mapped: staging.mapped,
                _staging: Some(staging),
                ring,
            });
        }
        let kept = crate::um::memory_for_keep_cpu(BINDLESS_POOL_BYTES as usize, crate::footprint::Site::BindlessPool)
            .ok_or("no memory for the copy the shaders read")?;
        let Some(card_buf) = kept.buffer(BINDLESS_POOL_BYTES, usage) else {
            crate::um::free_card_memory_for_keep_cpu(kept.memory);
            return Err("no buffer over the copy the shaders read".into());
        };
        Ok(Self {
            card_buf,
            card_mem: kept.memory,
            card_cpu: kept.cpu as *mut u8,
            staging_buf: staging.buffer,
            mapped: staging.mapped,
            _staging: Some(staging),
            ring: Mutex::new(Ring::new(STAGING_BYTES)),
        })
    }

    fn ring(&self) -> MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for CardBuffers {
    fn drop(&mut self) {
        let Some(vk) = backend::get() else {
            return;
        };
        if !self.card_cpu.is_null() {
            unsafe { (vk.ctx.dev.destroy_buffer)(vk.ctx.device, self.card_buf, std::ptr::null()) };
            crate::um::free_card_memory_for_keep_cpu(self.card_mem);
        }
    }
}

pub(crate) struct RingLease {
    bufs: Arc<CardBuffers>,
    ticket: u64,
}

impl Drop for RingLease {
    fn drop(&mut self) {
        self.bufs.ring().release(self.ticket);
    }
}

pub(crate) struct Commits {
    _lease: Option<RingLease>,
    _spilled: Option<crate::vk::VkBufferAlloc>,
    commit: u64,
    copied: Vec<VkBufferCopy>,
    pool_at: u64,
}

impl Commits {
    pub(crate) fn give_back(mut self) {
        self.commit = 0;
        for copy in &self.copied {
            DIRTY.put_back(copy.dstOffset - self.pool_at, copy.size);
        }
    }
}

impl Drop for Commits {
    fn drop(&mut self) {
        COMMITTED.fetch_max(self.commit, Ordering::Release);
    }
}

impl std::fmt::Debug for RingLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RingLease").field("ticket", &self.ticket).finish()
    }
}

#[derive(Default, Clone, Copy, Debug)]
struct Stats {
    prologues: u64,
    spans: u64,
    bytes: u64,
    spilled: u64,
    deferred: u64,
    urgent: u64,
    urgent_failed: u64,
}

struct Engine {
    pool_start: u64,
    bufs: Arc<CardBuffers>,
    /// The copy the card has is of what the slots show, in the driver's own table.
    heap: Option<&'static Heap>,
    redirected: bool,
    stats: Stats,
}

struct Prepared {
    regions: Vec<VkBufferCopy>,
    spilled: Option<(crate::vk::VkBufferAlloc, Vec<VkBufferCopy>)>,
    bytes: u64,
    lease: Option<RingLease>,
    commit: u64,
}

impl Engine {
    fn pool_at(&self) -> u64 {
        if self.heap.is_some() { u64::from(HEAP_POOL_AT) * SLOT } else { 0 }
    }

    unsafe fn copy_out(&self, at: u64, to: *mut u8, len: u64) {
        let from = (self.pool_start + at) as *const u8;
        match self.heap {
            Some(heap) => {
                let slots = (0..(len / SLOT) as usize).map(|i| unsafe { from.cast::<[u32; 8]>().add(i).read_unaligned() });
                heap.mirror(slots, |i, shown| unsafe { to.cast::<[u32; 8]>().add(i).write_unaligned(shown) });
            }
            None => unsafe { std::ptr::copy_nonoverlapping(from, to, len as usize) },
        }
    }

    fn prepare(&mut self, dirty: &Dirty, spill: impl FnOnce(u64) -> Option<crate::vk::VkBufferAlloc>) -> Prepared {
        let mut out = Prepared {
            regions: Vec::new(),
            spilled: None,
            bytes: 0,
            lease: None,
            commit: 0,
        };
        if !dirty.any() {
            return out;
        }
        let commit = STARTED.fetch_add(1, Ordering::SeqCst) + 1;
        let taken = dirty.take();
        let spans = spans_of(&taken);
        out.regions.reserve(spans.len());
        let total: u64 = spans.iter().map(|s| s.1).sum();
        let mut ring = self.bufs.ring();
        let room = (ring.room(REGION_ALIGN).min(total) >> BLOCK_SHIFT) << BLOCK_SHIFT;
        let got = if room == 0 { None } else { ring.alloc(room, REGION_ALIGN) };
        drop(ring);
        let (base, room) = got.map_or((0, 0), |(base, _)| (base, room));
        let first = self.pool_at();
        let mut used = 0u64;
        let mut rest = Vec::new();
        for &(at, len) in &spans {
            let take = len.min(room - used);
            if take != 0 {
                // SAFETY: `[pool_start + at, + take)` lies in the pool, which the title keeps mapped
                // while the heap lives (`heap_gone` runs under `ENGINE`). The ring region
                // `[base, base + room)` is ours alone until the lease is given back.
                unsafe { self.copy_out(at, self.bufs.mapped.add((base + used) as usize), take) };
                out.regions.push(VkBufferCopy { srcOffset: base + used, dstOffset: first + at, size: take });
                used += take;
            }
            if take < len {
                rest.push((at + take, len - take));
            }
        }
        out.bytes = used;
        out.lease = got.map(|(_, ticket)| RingLease { bufs: Arc::clone(&self.bufs), ticket });
        if rest.is_empty() {
            out.commit = commit;
        } else {
            let left = total - used;
            match spill(left) {
                Some(buffer) => {
                    let mut to = 0u64;
                    let regions = rest.iter().map(|&(at, len)| {
                        unsafe { self.copy_out(at, buffer.mapped.add(to as usize), len) };
                        to += len;
                        VkBufferCopy { srcOffset: to - len, dstOffset: first + at, size: len }
                    });
                    let regions = regions.collect();
                    out.spilled = Some((buffer, regions));
                    out.bytes += left;
                    out.commit = commit;
                    self.stats.spilled += left;
                }
                None => {
                    for (at, len) in rest {
                        dirty.put_back(at, len);
                    }
                    self.stats.deferred += left;
                }
            }
        }
        if out.bytes != 0 {
            self.stats.prologues += 1;
            self.stats.spans += (out.regions.len() + out.spilled.as_ref().map_or(0, |(_, regions)| regions.len())) as u64;
            self.stats.bytes += out.bytes;
        }
        out
    }

    fn urgent_lost(&mut self) {
        self.stats.urgent_failed += 1;
    }

    fn stage(&mut self, handle: u64, words: [u32; 8]) -> Option<StagedSlot> {
        let off = handle.checked_sub(self.pool_start).filter(|&o| o + SLOT <= BINDLESS_POOL_BYTES)?;
        let (at, ticket) = self.bufs.ring().alloc(SLOT, SLOT)?;
        // SAFETY: the 32-byte region at `at` was just handed to us by the ring.
        unsafe { (self.bufs.mapped.add(at as usize) as *mut [u32; 8]).write_unaligned(words) };
        self.stats.urgent += 1;
        Some(StagedSlot {
            copy: UrgentSlotCopy {
                src_buf: self.bufs.staging_buf,
                src_off: at,
                dst_buf: self.bufs.card_buf,
                dst_off: off,
                bytes: SLOT,
            },
            lease: RingLease { bufs: Arc::clone(&self.bufs), ticket },
        })
    }
}

static DIRTY: Dirty = Dirty::new();
static POOL_START: AtomicU64 = AtomicU64::new(0);
/// Whether shaders read the pool from the card's copy of its bytes.
static SPLIT: AtomicBool = AtomicBool::new(false);
/// The commit order. Taken by prologues and by urgent staging and submission, never by markers.
/// A leaf.
static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
static STARTED: AtomicU64 = AtomicU64::new(0);
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn engine() -> MutexGuard<'static, Option<Engine>> {
    ENGINE.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn mirrored() -> bool {
    SPLIT.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn followed() -> bool {
    POOL_START.load(Ordering::Acquire) != 0
}

#[inline]
pub(crate) fn contains(va: u64) -> bool {
    let start = POOL_START.load(Ordering::Acquire);
    start != 0 && mirrored() && va.wrapping_sub(start) < BINDLESS_POOL_BYTES
}

#[inline]
pub(crate) fn mark_dirty_slot(handle: u64) {
    mark_dirty_slots(std::iter::once(handle));
}

#[inline]
pub(crate) fn mark_dirty_slots(handles: impl Iterator<Item = u64>) {
    let start = POOL_START.load(Ordering::Acquire);
    if start == 0 {
        return;
    }
    DIRTY.mark_slots_here(
        &mut handles
            .map(|h| h.wrapping_sub(start))
            .filter(|&off| off < BINDLESS_POOL_BYTES),
    );
}

pub(crate) fn mark_dirty_range(start: u64, bytes: usize) {
    let pool = POOL_START.load(Ordering::Acquire);
    if pool == 0 || bytes == 0 {
        return;
    }
    if let Some((from, to)) = clamp(pool, start, bytes as u64) {
        DIRTY.mark_span(from, to);
    }
}

pub(crate) fn mark_all_dirty() {
    if POOL_START.load(Ordering::Acquire) != 0 {
        DIRTY.mark_all();
    }
}

fn clamp(pool: u64, start: u64, bytes: u64) -> Option<(u64, u64)> {
    let end = start.saturating_add(bytes);
    let from = start.max(pool);
    let to = end.min(pool + BINDLESS_POOL_BYTES);
    (from < to).then(|| (from - pool, to - pool))
}

static POOL_TABLE_SCAN: OnceLock<[crate::PoolTableScan; 2]> = OnceLock::new();

pub(crate) fn set_pool_table_scan(scan: crate::PoolTableScan, ahead: crate::PoolTableScan) {
    let _ = POOL_TABLE_SCAN.set([scan, ahead]);
}

#[inline]
pub(crate) fn uses_direct_table_scan() -> bool {
    POOL_TABLE_SCAN.get().is_some()
}

pub(crate) fn sync_table_writes() {
    let start = POOL_START.load(Ordering::Acquire);
    if start == 0 {
        return;
    }
    if let Some([scan, _]) = POOL_TABLE_SCAN.get() {
        scan(start, BINDLESS_POOL_BYTES, mark_dirty_slot, mark_all_dirty);
    } else {
        crate::d3d12x::slot_map::drain_tables();
    }
}

pub(crate) fn scan_table_writes_ahead() {
    let start = POOL_START.load(Ordering::Acquire);
    if start != 0
        && let Some([_, ahead]) = POOL_TABLE_SCAN.get()
    {
        ahead(start, BINDLESS_POOL_BYTES, mark_dirty_slot, mark_all_dirty);
    }
}

pub(crate) fn next_commit() -> u64 {
    std::sync::atomic::fence(Ordering::SeqCst);
    STARTED.load(Ordering::SeqCst) + 1
}

pub(crate) fn committed() -> u64 {
    if POOL_START.load(Ordering::Acquire) == 0 {
        return u64::MAX;
    }
    let Ok(_order) = ENGINE.try_lock() else {
        return COMMITTED.load(Ordering::Acquire);
    };
    let done = COMMITTED.load(Ordering::Acquire);
    if done == STARTED.load(Ordering::Acquire) && !DIRTY.any() { u64::MAX } else { done }
}

pub(crate) fn slot_reads() -> crate::vk::ffi::VkFlags64 {
    const DESCRIPTOR_BUFFER_READ: crate::vk::ffi::VkFlags64 = 1 << 41;
    let headers = if crate::d3d12x::descriptors::mirror::is_open() { DESCRIPTOR_BUFFER_READ } else { 0 };
    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | headers
}

#[inline]
pub(crate) fn any_dirty() -> bool {
    if POOL_START.load(Ordering::Acquire) == 0 {
        return false;
    }
    DIRTY.any()
}

pub(crate) fn heap_made(start: u64, size: u64, placed: bool) {
    if size < BINDLESS_POOL_BYTES || !placed {
        return;
    }
    if !crate::d3d12x::slot_map::rules() {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            "split bindless heap not engaged: the slot map does not see every title write that names a slot (a title hook missing), so the card copy could go stale"
        );
        return;
    }
    if !start.is_multiple_of(MAP_ALIGN) {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            "split bindless heap not engaged: the heap does not start on a 64 KiB page"
        );
        return;
    }
    let Some(vk) = backend::get() else {
        tracing::warn!("split bindless heap not engaged: no device yet");
        return;
    };
    engage(start, size, vk.ctx.host().provider, || CardBuffers::make(vk));
}

fn engage(start: u64, size: u64, provider: ProviderFacts, make: impl FnOnce() -> Result<CardBuffers, String>) {
    let heap = heap::current();
    if heap.is_none() && !provider.shows_device_memory {
        tracing::info!(
            start = format_args!("{start:#x}"),
            "split bindless heap not engaged: the provider shows no memory of ours at title addresses, so no shader could read a card copy"
        );
        return;
    }
    let mut e = engine();
    if let Some(old) = e.as_ref() {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            mirrored = format_args!("{:#x}", old.pool_start),
            "split bindless heap: a second shader-visible heap is not mirrored"
        );
        return;
    }
    let bufs = match make() {
        Ok(b) => Arc::new(b),
        Err(why) => {
            tracing::warn!(%why, "split bindless heap not engaged: a buffer was not made");
            return;
        }
    };
    // All under `ENGINE`, so no prologue copy can land between the steps. Writers see the pool from
    // the store on and mark what they write after it; the single CPU snapshot below reads after the
    // store, so every write is in the card copy, or marked, or both.
    let (memory, cpu) = (bufs.card_mem, bufs.card_cpu);
    POOL_START.store(start, Ordering::Release);
    SPLIT.store(heap.is_none(), Ordering::Release);
    let redirected = heap.is_none() && {
        // SAFETY: the pool is the title's mapped heap and `cpu` maps the whole 10 MiB card copy, which
        // no card work reads or writes yet.
        unsafe { std::ptr::copy_nonoverlapping(start as *const u8, cpu, BINDLESS_POOL_BYTES as usize) };
        // Drains the write-combined BAR writes before the card can read through the new mapping.
        std::sync::atomic::fence(Ordering::SeqCst);
        redirect(memory, start)
    };
    if heap.is_some() {
        DIRTY.mark_all();
    } else if !redirected {
        POOL_START.store(0, Ordering::Release);
        SPLIT.store(false, Ordering::Release);
        DIRTY.clear();
    }
    if let Some(heap) = heap {
        heap.mirrored_pool(start, HEAP_POOL_SLOTS);
    }
    *e = Some(Engine {
        pool_start: start,
        bufs,
        heap,
        redirected,
        stats: Stats::default(),
    });
    drop(e);
    if redirected || heap.is_some() {
        tracing::info!(
            start = format_args!("{start:#x}"),
            pool_mib = BINDLESS_POOL_BYTES >> 20,
            heap_mib = size >> 20,
            staging_mib = STAGING_BYTES >> 20,
            in_the_descriptor_heap = heap.is_some(),
            "split bindless heap: the pool is mirrored on the card"
        );
    }
}

fn redirect(memory: u64, start: u64) -> bool {
    let len = BINDLESS_POOL_BYTES as usize;
    let done = crate::um::map_gpu_only_keep_cpu(memory, 0, len, start as usize);
    let intact = crate::um::gpu_only_keep_cpu_intact(start as usize);
    if done {
        tracing::info!(
            start = format_args!("{start:#x}"),
            ?intact,
            "split bindless heap: the card reads MiB 0..9 of the heap from its own memory (map_gpu_only_keep_cpu)"
        );
    } else {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            "split bindless heap: map_gpu_only_keep_cpu refused; shaders keep reading the CPU heap and nothing is mirrored"
        );
    }
    done
}

fn restore(start: u64) {
    let intact = crate::um::gpu_only_keep_cpu_intact(start as usize);
    let restored = crate::um::restore_gpu_identity(start as usize, BINDLESS_POOL_BYTES as usize);
    tracing::info!(
        start = format_args!("{start:#x}"),
        ?intact,
        restored,
        "split bindless heap: the card reads the heap's own pages again (restore_gpu_identity)"
    );
}

pub(crate) fn heap_gone(start: u64) {
    let mut e = engine();
    if e.as_ref().is_none_or(|g| g.pool_start != start) {
        return;
    }
    POOL_START.store(0, Ordering::Release);
    SPLIT.store(false, Ordering::Release);
    DIRTY.clear();
    let gone = e.take().expect("checked above");
    if let Some(heap) = gone.heap {
        heap.mirrored_pool(0, 0);
    }
    if gone.redirected {
        restore(start);
    }
    drop(e);
    tracing::info!(
        start = format_args!("{start:#x}"),
        stats = ?gone.stats,
        "split bindless heap: the mirrored heap went"
    );
    crate::d3d12x::sync::retire_since(gone.bufs, crate::d3d12x::sync::now());
}

pub(crate) fn record_prologue_commits_synced(vk: &backend::VkBackend, cmd: VkCommandBuffer) -> Option<Commits> {
    if POOL_START.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut e = engine();
    let g = e.as_mut()?;
    let prepared = g.prepare(&DIRTY, |bytes| {
        let host = crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let buffer = vk.ctx.create_shared_buffer(bytes, crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, false).ok()?;
        (!buffer.mapped.is_null()).then_some(buffer)
    });
    if prepared.bytes == 0 {
        return None;
    }
    let (staging, card) = (g.bufs.staging_buf, g.bufs.card_buf);
    let stats = g.stats;
    let pool_at = g.pool_at();
    drop(e);
    super::pass_time::about(|| "descriptors".to_owned());
    super::pass_time::inner(cmd, super::pass_time::Inner::Uploads);
    super::pass_time::copied(cmd, prepared.bytes);
    let copy = |from: VkBuffer, regions: &[VkBufferCopy]| {
        if !regions.is_empty() {
            unsafe { (vk.ctx.dev.cmd_copy_buffer)(cmd, from, card, regions.len() as u32, regions.as_ptr()) };
        }
    };
    copy(staging, &prepared.regions);
    if let Some((buffer, regions)) = &prepared.spilled {
        copy(buffer.buffer, regions);
    }
    copied_barrier(vk, cmd, &commit_barrier());
    if stats.prologues.is_power_of_two() || prepared.spilled.is_some() {
        tracing::info!(
            prologues = stats.prologues,
            spans = stats.spans,
            kib = stats.bytes >> 10,
            spilled_kib = stats.spilled >> 10,
            deferred_kib = stats.deferred >> 10,
            urgent = stats.urgent,
            urgent_failed = stats.urgent_failed,
            "split bindless heap: prologue commits so far"
        );
    }
    tracing::trace!(spans = prepared.regions.len(), bytes = prepared.bytes, "split bindless heap: a prologue's commits");
    let mut copied = prepared.regions;
    let spilled = prepared.spilled.map(|(buffer, regions)| {
        copied.extend(regions);
        buffer
    });
    Some(Commits { _lease: prepared.lease, _spilled: spilled, commit: prepared.commit, copied, pool_at })
}

fn commit_barrier() -> VkMemoryBarrier2 {
    VkMemoryBarrier2::between(
        (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot_reads()),
    )
}

fn copied_barrier(vk: &backend::VkBackend, cmd: VkCommandBuffer, mem: &VkMemoryBarrier2) {
    unsafe { vk.ctx.barriers(cmd, std::slice::from_ref(mem), &[], &[]) };
}

#[derive(Debug)]
pub(crate) struct StagedSlot {
    pub copy: UrgentSlotCopy,
    pub lease: RingLease,
}

pub(crate) struct CommitOrder(MutexGuard<'static, Option<Engine>>);

pub(crate) fn lock_commit_order() -> CommitOrder {
    CommitOrder(engine())
}

impl CommitOrder {
    /// the pool, or the ring is full. The block's dirty bit is left as it is: a prologue recorded
    /// later waits for this copy and then copies the block's newest bytes.
    pub(crate) fn stage_single_slot(&mut self, handle: u64, words: [u32; 8]) -> Option<StagedSlot> {
        if !contains(handle) {
            return None;
        }
        self.0.as_mut()?.stage(handle, words)
    }

    pub(crate) fn urgent_failed(&mut self, handle: u64) {
        if let Some(g) = self.0.as_mut() {
            g.urgent_lost();
        }
        mark_dirty_slot(handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: u64 = 1 << 10;

    fn blocks_of(words: &[u64; WORDS]) -> Vec<u64> {
        (0..BLOCKS as u64).filter(|&b| words[(b >> 6) as usize] >> (b & 63) & 1 != 0).collect()
    }

    fn fake_bufs(staging: &mut [u8]) -> Arc<CardBuffers> {
        Arc::new(CardBuffers {
            _staging: None,
            card_buf: 0xCA4D,
            card_mem: 0x3E3,
            card_cpu: std::ptr::null_mut(),
            staging_buf: 0x57A6,
            mapped: staging.as_mut_ptr(),
            ring: Mutex::new(Ring::new(staging.len() as u64)),
        })
    }

    fn fake_engine(pool: &[u8], staging: &mut [u8]) -> Engine {
        Engine {
            pool_start: pool.as_ptr() as u64,
            bufs: fake_bufs(staging),
            heap: None,
            redirected: false,
            stats: Stats::default(),
        }
    }

    #[test]
    fn a_range_marks_every_block_it_covers_and_is_clamped_to_the_pool() {
        let pool = 0x10_0000_0000u64;
        assert_eq!(clamp(pool, pool - 4096, 8192), Some((0, 4096)));
        assert_eq!(clamp(pool, pool + BINDLESS_POOL_BYTES - 32, 4096), Some((BINDLESS_POOL_BYTES - 32, BINDLESS_POOL_BYTES)));
        assert_eq!(clamp(pool, pool + BINDLESS_POOL_BYTES, 4096), None, "MiB 10.. is never mirrored");
        assert_eq!(clamp(pool, pool + (20 << 20), 1 << 20), None);
        assert_eq!(clamp(pool, pool - 64, 64), None);

        let d = Dirty::new();
        d.mark_span(2048 + 100, 3 * 2048 + 1);
        assert_eq!(blocks_of(&d.take()), vec![1, 2, 3]);
        d.mark_span(60 * 2048, 200 * 2048);
        assert_eq!(blocks_of(&d.take()), (60..200).collect::<Vec<_>>());
        d.mark_span(0, BINDLESS_POOL_BYTES);
        assert!(d.take().iter().all(|&w| w == u64::MAX));
        d.mark_span(4096, 4096);
        assert!(!d.any(), "an empty range marks nothing");
    }

    #[test]
    fn the_ring_wraps_and_gives_back_in_order() {
        let mut r = Ring::new(64 * KIB);
        let (a_at, a) = r.alloc(40 * KIB, 256).unwrap();
        let (b_at, b) = r.alloc(20 * KIB, 256).unwrap();
        assert_eq!((a_at, b_at), (0, 40 * KIB));
        assert_eq!(r.room(256), 4 * KIB);
        assert!(r.alloc(8 * KIB, 256).is_none(), "full");
        r.release(b);
        assert_eq!(r.free(), 4 * KIB, "b waits behind a");
        r.release(a);
        assert_eq!(r.free(), 64 * KIB);
        let (c_at, c) = r.alloc(8 * KIB, 256).unwrap();
        assert_eq!(c_at, 0, "a region that does not fit before the end wraps to the start");
        assert_eq!(r.free(), 64 * KIB - 12 * KIB, "the 4 KiB of padding is counted until given back");
        r.release(c);
        assert_eq!(r.free(), 64 * KIB);
        assert!(r.alloc(65 * KIB, 256).is_none());
        assert!(r.alloc(0, 256).is_none());
    }

    #[test]
    fn a_prologue_stages_the_newest_bytes_of_each_dirty_span() {
        let mut pool = vec![0u8; BINDLESS_POOL_BYTES as usize];
        let mut staging = vec![0u8; STAGING_BYTES as usize];
        for (i, b) in pool.iter_mut().enumerate() {
            *b = (i * 7 + i / 2048) as u8;
        }
        let mut g = fake_engine(&pool, &mut staging);
        let d = Dirty::new();
        d.mark_all();
        let first = g.prepare(&d, |_| None);
        assert_eq!(first.bytes, BINDLESS_POOL_BYTES, "the first prologue mirrors the whole pool");
        assert_eq!(first.regions.len(), 1);
        drop(first);

        pool[5 * 2048 + 64..5 * 2048 + 96].fill(0xAB);
        d.mark_slot(5 * 2048 + 64);
        d.mark_slot(6 * 2048);
        d.mark_slot(9 * 2048);
        let p = g.prepare(&d, |_| None);
        assert_eq!(p.bytes, 6 * KIB);
        let spans: Vec<_> = p.regions.iter().map(|r| (r.dstOffset, r.size)).collect();
        assert_eq!(spans, vec![(10 * KIB, 4 * KIB), (18 * KIB, 2 * KIB)]);
        for r in &p.regions {
            let (s, o, n) = (r.srcOffset as usize, r.dstOffset as usize, r.size as usize);
            assert_eq!(&staging[s..s + n], &pool[o..o + n]);
        }
        assert_eq!(&staging[p.regions[0].srcOffset as usize + 64..][..32], &[0xAB; 32]);
        assert!(!d.any());
        assert!(g.prepare(&d, |_| None).regions.is_empty(), "nothing dirty, nothing staged");
    }

    #[test]
    fn a_full_ring_defers_the_rest_to_the_next_prologue() {
        let pool = vec![1u8; (24 * KIB) as usize];
        let mut staging = vec![0u8; (16 * KIB) as usize];
        let mut g = fake_engine(&pool, &mut staging);
        let d = Dirty::new();
        d.mark_span(0, 24 * KIB);
        let held = g.prepare(&d, |_| None);
        assert_eq!(held.bytes, 16 * KIB);
        assert_eq!(spans_of(&d.take()), vec![(16 * KIB, 8 * KIB)], "the part with no room stays dirty");
        d.mark_span(16 * KIB, 24 * KIB);
        let none = g.prepare(&d, |_| None);
        assert!(none.lease.is_none() && none.regions.is_empty());
        assert!(d.any(), "nothing staged, all of it kept");
        drop(held);
        let next = g.prepare(&d, |_| None);
        assert_eq!(next.bytes, 8 * KIB);
        assert_eq!(next.regions[0].dstOffset, 16 * KIB);
    }
}

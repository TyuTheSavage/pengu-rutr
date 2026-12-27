use crate::clock::Instant;
use crate::d3d12x::backend::VkImageView;
use crate::d3d12x::streamed_textures::handles;
use pengvin_probe::Mutex;
use smallvec::{SmallVec, smallvec};
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};
use std::time::Duration;

mod heads;
mod owed;
#[cfg(test)]
mod tests;

use crate::d3d12x::release_slots::{ViewGens, half, view_hash, view_shard_of};
use heads::Heads;
use owed::{Owed, Owing};

pub(crate) use crate::fast_hash::{FastHasher, FastMap};
pub(crate) type FastSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;
type Tsharp = [u32; 8];
type SlotGuard<'a> = pengvin_probe::MutexGuard<'a, SlotShard>;
type CountGuard<'a> = pengvin_probe::MutexGuard<'a, CountShard>;
type Group = SmallVec<[u64; 2]>;

const SLOT: u64 = 32;
const EVERY: Duration = Duration::from_secs(5);
const SHARDS: usize = 64;
const MAX_FAST_WRITERS: usize = 256;
const NONE_NODE: u32 = u32::MAX;
const PEEK_SLOTS: usize = 2048;
const ZEROED_PER_SHARD_CAP: usize = (1 << 20) / SHARDS;
const LOOKUPS: usize = 4096;
const KEPT_GONE: Duration = Duration::from_secs(60);
const HOLDER_PAGE: usize = 1 << 12;
const INDEX_LEVEL: u32 = 12;
const INDEX_FAN: usize = 1 << INDEX_LEVEL;
const INDEX_BLOCKS: u64 = 1 << (3 * INDEX_LEVEL);
const CACHE_SETS: usize = 4096;
const COPY_CACHE_SETS: usize = 256;
const TOGETHER: usize = 16;
const _: () = assert!(SHARDS <= u64::BITS as usize);

pub(crate) const GRACE: Duration = Duration::from_secs(1);
pub(crate) const HANDLE_IMAGE: u64 = handles::HANDLE;

static READER: AtomicBool = AtomicBool::new(false);
/// Whether the map's sources (the title's descriptor frees and its six table writers) are all hooked, set once before the title runs: with either missing every rule that judges by slots is off. False until the loader says otherwise.
static SOURCES_SEEN: AtomicBool = AtomicBool::new(false);
static INDEXED: AtomicBool = AtomicBool::new(false);
/// Epoch bumped with `SeqCst` at the start of every compact ring drain BEFORE reading shard counters; each write of ours stamps its 2 KiB block with it after `bump_view_gen`,
/// so a block with no stamp `>= prev_epoch` is exact in the ring's CPU-cached `(dst, words)` and needs no PCIe WC readback.
static DRAIN_EPOCH: AtomicU64 = AtomicU64::new(1);

static ASYMMETRIC: LazyLock<bool> = LazyLock::new(pengvin_linux::sys::process_barrier);
static FAST_WRITER_IDS: LazyLock<Mutex<FastWriterIds>> =
    LazyLock::new(|| Mutex::new(FastWriterIds::new()));
static TABLE_DRAIN: OnceLock<(fn(), fn() -> u64)> = OnceLock::new();
static TABLE_COPY_BATCH: OnceLock<crate::TableCopyBatch> = OnceLock::new();
static MAP: OnceLock<Box<SlotMap>> = OnceLock::new();
static LOOKS: OnceLock<std::thread::Thread> = OnceLock::new();

struct FastWriterIds {
    next: usize,
    free: Vec<usize>,
}

impl FastWriterIds {
    fn new() -> Self {
        Self {
            next: 0,
            free: Vec::new(),
        }
    }

    fn claim(&mut self) -> Option<usize> {
        if let Some(id) = self.free.pop() {
            return Some(id);
        }
        if self.next < MAX_FAST_WRITERS {
            let id = self.next;
            self.next += 1;
            return Some(id);
        }
        None
    }

    fn release(&mut self, id: usize) {
        self.free.push(id);
    }
}

struct FastWriterClaim(Option<usize>);

impl Drop for FastWriterClaim {
    fn drop(&mut self) {
        if let Some(id) = self.0.take() {
            FAST_WRITER_IDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(id);
        }
    }
}

thread_local! {
    static FAST_WRITER_ID: FastWriterClaim = FastWriterClaim(
        FAST_WRITER_IDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .claim()
    );
}

fn fast_writer_id() -> Option<usize> {
    FAST_WRITER_ID.try_with(|claim| claim.0).ok().flatten()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeldSlot {
    pub at: u64,
    pub words: Tsharp,
    pub view: VkImageView,
}

pub(crate) type HeldSlots = SmallVec<[HeldSlot; 2]>;

/// Different mip ranges can clamp to the same words. Follow the published
/// view when they separate. A table write with no known source has only words.
pub(crate) fn take_view(slots: &mut HeldSlots, words: &Tsharp, view: VkImageView) -> HeldSlots {
    let mut matched = SmallVec::new();
    slots.retain(|slot| {
        let hit = slot.words == *words && (slot.view == 0 || slot.view == view);
        if hit {
            matched.push(*slot);
        }
        !hit
    });
    matched
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HandleSlot {
    pub words: Tsharp,
    pub view: VkImageView,
    pub first: u32,
}

impl HandleSlot {
    fn record(self, handle: u64) -> Slot {
        let image = handle_image(handle);
        crate::d3d12x::release_slots::view_written(&self.words, handle, self.first, image);
        Slot::new(handle, image, self.first)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Verdict {
    Go,
    Named,
    Recent,
    Unsure,
    Behind,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Res {
    pub held_named: u64,
    pub held_named_bytes: u64,
    pub held_unnamed: u64,
    pub held_unnamed_bytes: u64,
    pub outside_only: u64,
    pub outside_only_bytes: u64,
    pub finer_than_named: u64,
    pub finer_than_named_bytes: u64,
    pub finer_paged_held_bytes: u64,
    pub finer_paged_unmapped_bytes: u64,
    pub unnamed_shown_no_witness: u64,
    pub unnamed_shown_no_witness_bytes: u64,
    pub unnamed_overlaps_other: u64,
    pub unnamed_overlaps_other_bytes: u64,
    pub unnamed_unmapped_bytes: u64,
    pub unnamed_witness_bytes: u64,
    pub pass_skipped_shown: u64,
    pub releases_paged: u64,
    pub releases_paged_bytes: u64,
    pub releases_whole: u64,
    pub releases_whole_bytes: u64,
    pub skipped_named_since: u64,
    pub rescans: u64,
    pub rescan_us_max: u64,
    pub rescan_fixed: u64,
    pub passes: u64,
    pub pass_ns_max: u64,
    pub full_ns_max: u64,
    pub release_age_ms_sum: u64,
    pub trim_candidates: u64,
    pub trim_scheduled: u64,
    pub trim_skip_unmapped_zero: u64,
    pub trim_skip_floor_none: u64,
    pub trim_skip_floor_zero: u64,
    pub trim_skip_no_plan: u64,
    pub borrowed_named_max: u32,
    pub destroyed_named_any: u64,
    pub released_kept: u64,
    pub kept: super::textures::ReleasedKept,
    pub adopted: u64,
    pub retired_on_last_slot: u64,
    pub released_unmapped_at_release: u64,
    pub released_borrowed_kept: u64,
    pub release_age_ms_max: u64,
    pub husks_pass: u64,
    pub husks_other: u64,
    pub husks_remade: u64,
    pub husks_empty: u64,
    pub pressure_passes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Slot {
    va: u64,
    image: u64,
    first: u32,
    outside: bool,
    has_view: bool,
}

const _: () = assert!(std::mem::size_of::<Slot>() == 24);
const _: () = assert!(std::mem::size_of::<Option<Slot>>() == 24);

impl Slot {
    fn new(va: u64, image: u64, first: u32) -> Self {
        Self {
            va,
            image,
            first,
            outside: false,
            has_view: false,
        }
    }

    fn placed(self, in_heap: bool) -> Self {
        Self {
            outside: !in_heap,
            ..self
        }
    }

    fn with_view(self, has_view: bool) -> Self {
        Self { has_view, ..self }
    }

    fn same_fields(self) -> (u64, u64, u32, bool) {
        (self.va, self.image, self.first, self.outside)
    }

    fn key(self) -> (u64, u32, bool) {
        (self.image, self.first, self.outside)
    }
}

#[derive(Clone, Copy)]
struct Heap {
    bytes: u64,
    visible: bool,
    placed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Why {
    Drain,
    Free,
    Scan(u64),
}

#[inline]
pub(crate) fn unnamed(at: u64) -> bool {
    MAP.get().is_some_and(|map| {
        keyed(at)
            && map.unknown.load(Ordering::Acquire) == 0
            && map.blocks.named(slot_block(at)) & slot_bit(at) == 0
    })
}

pub(crate) fn begin_table_drain() -> u64 {
    DRAIN_EPOCH.fetch_add(1, Ordering::SeqCst) + 1
}

pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        tracing::info!(
            grace_ms = GRACE.as_millis() as u64,
            "tracking descriptor slots and their image generations; images no resource owns are kept while a heap slot or a slot our view calls wrote names them, and let go once none has for the grace"
        );
        match pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "slot map", 0, || {
            crate::topology::pin_background_worker();
            looks();
        }) {
            Ok(_) => READER.store(true, Ordering::Release),
            Err(why) => {
                tracing::warn!(%why, "no residency worker; slot-based reclamation is disabled")
            }
        }
    });
}

pub(crate) fn set_sources_seen(frees: bool, tables: bool) {
    SOURCES_SEEN.store(frees && tables, Ordering::Release);
    if !(frees && tables) {
        tracing::warn!(
            frees,
            tables,
            "the slot map does not see every write that names an image (a hook of the title is not installed): the rules that judge by slots are off, the inferred death rule lets images go and a released texture goes at release; the slot map still never writes a title slot"
        );
    }
}

pub(crate) fn rules() -> bool {
    SOURCES_SEEN.load(Ordering::Acquire) && READER.load(Ordering::Acquire)
}

pub(super) fn tracks_slots() -> bool {
    rules() && MAP.get().is_some_and(|m| m.sure())
}

pub(crate) fn set_table_drain(drain: fn(), issued: fn() -> u64) {
    let _ = TABLE_DRAIN.set((drain, issued));
}

pub(crate) fn set_table_copy_hold(hold: crate::TableCopyHold, batch: crate::TableCopyBatch) {
    let _ = map().table_copy_hold.set(hold);
    let _ = TABLE_COPY_BATCH.set(batch);
}

pub(crate) fn with_rewrite_batch(mut rewrite: impl FnMut()) {
    let _gate = map().enter_rewrite_batch();
    match TABLE_COPY_BATCH.get() {
        Some(batch) => batch(&mut rewrite),
        None => rewrite(),
    }
}

fn issued() -> Option<u64> {
    let (_, issued) = TABLE_DRAIN.get()?;
    std::sync::atomic::fence(Ordering::SeqCst);
    Some(issued())
}

pub(crate) fn drain_tables() {
    if let Some((drain, _)) = TABLE_DRAIN.get() {
        drain();
    }
}

pub(crate) fn heaps_hold_indexed_handles() {
    INDEXED.store(true, Ordering::Relaxed);
}

pub(crate) fn heaps_hold_indexed() -> bool {
    INDEXED.load(Ordering::Relaxed)
}

pub(crate) fn plain_by_sign() -> bool {
    crate::d3d12x::backend::initialized().is_some() && !heaps_hold_indexed()
}

#[inline]
fn ahead<T>(at: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(at.cast());
    }
}

/// Maps a 32-byte slot address to one of `SHARDS` buckets: all 64 slots in an aligned 2 KiB block share a shard, so contiguous descriptor writes lock one shard per block.
fn shard_for(at: u64, region_shift: u32) -> usize {
    let region = at >> region_shift;
    let pair = (region ^ (region >> 5) ^ (region >> 10)) as usize & (SHARDS / 2 - 1);
    pair * 2 + (slot_block(at) as usize & 1)
}

fn image_shard_index(id: u64) -> usize {
    (id as usize) & (SHARDS - 1)
}

fn handle_shard_index(handle: u64) -> usize {
    ((handle.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize) & (SHARDS - 1)
}

fn slot_block(at: u64) -> u64 {
    at >> 11
}

fn slot_index(at: u64) -> usize {
    ((at >> 5) & 63) as usize
}

fn slot_bit(at: u64) -> u64 {
    1 << slot_index(at)
}

fn keyed(at: u64) -> bool {
    at.is_multiple_of(SLOT) && slot_block(at) < INDEX_BLOCKS
}

fn span_bits(first: u64, last: u64) -> u64 {
    (u64::MAX << slot_index(first)) & (u64::MAX >> (63 - slot_index(last)))
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (mask != 0).then(|| {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            i
        })
    })
}

fn words_of(bytes: &[u8]) -> Tsharp {
    std::array::from_fn(|w| u32::from_le_bytes(bytes[4 * w..4 * w + 4].try_into().unwrap()))
}

fn peek_words(at: u64) -> Option<Tsharp> {
    let mut bytes = [0u8; SLOT as usize];
    crate::d3d12x::crumbs::peek(at, &mut bytes).then(|| words_of(&bytes))
}

fn resolve(words: &Tsharp) -> Option<Slot> {
    if !crate::d3d12x::descriptors::held(words).is_image() {
        return None;
    }
    let (va, first, image) = crate::d3d12x::release_slots::view_of(words)?;
    Some(Slot::new(va, image, first))
}

fn heap_in_slice(heaps: &[(u64, Heap)], at: u64) -> Option<(u64, Heap)> {
    let idx = heaps.partition_point(|&(start, _)| start <= at);
    let (start, h) = *heaps.get(idx.checked_sub(1)?)?;
    (at >= start && at + SLOT <= start + h.bytes).then_some((start, h))
}

fn owed_ranges(heaps: &BTreeMap<u64, Heap>, owing: &Owing) -> Vec<(u64, u64)> {
    let whole = heaps.iter().map(|(&base, h)| (base, base + h.bytes));
    match owing {
        Owing::Whole => whole.collect(),
        Owing::Spans(spans) => whole
            .flat_map(move |(base, end)| {
                spans.iter().filter_map(move |&(from, to)| {
                    let (from, to) = (from.max(base), to.min(end));
                    (from < to).then(|| {
                        (
                            base + (from - base) / SLOT * SLOT,
                            (base + (to - base).div_ceil(SLOT) * SLOT).min(end),
                        )
                    })
                })
            })
            .collect(),
    }
}

/// Our writes to one 2 KiB block: a superset of the slots written at or after any later `prev_epoch`; bits only leave when their epoch is older than the one asked for.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Written {
    ep: u64,
    mask: u64,
    older_ep: u64,
    older: u64,
}

impl Written {
    fn read(cell: &[AtomicU64; 4]) -> Self {
        let [ep, mask, older_ep, older] = cell.each_ref().map(|w| w.load(Ordering::Relaxed));
        Self {
            ep,
            mask,
            older_ep,
            older,
        }
    }

    fn write(self, cell: &[AtomicU64; 4]) {
        for (w, v) in cell
            .iter()
            .zip([self.ep, self.mask, self.older_ep, self.older])
        {
            w.store(v, Ordering::Relaxed);
        }
    }

    fn mark(&mut self, ep: u64, bits: u64) {
        if ep > self.ep {
            if self.mask != 0 {
                self.older |= self.mask;
                self.older_ep = self.ep;
            }
            self.ep = ep;
            self.mask = 0;
        }
        self.mask |= bits;
    }

    fn since(&mut self, prev_epoch: u64) -> u64 {
        if self.older_ep < prev_epoch {
            self.older = 0;
        }
        self.older | if self.ep >= prev_epoch { self.mask } else { 0 }
    }
}

#[derive(Clone, Copy)]
struct SlotEntry {
    slot: Option<Slot>,
    prev: u32,
    next: u32,
}

const _: () = assert!(std::mem::size_of::<SlotEntry>() == 32);

impl SlotEntry {
    const EMPTY: Self = Self {
        slot: None,
        prev: NONE_NODE,
        next: NONE_NODE,
    };
}

#[repr(C, align(64))]
struct RowViews {
    seq: AtomicU64,
    image: [AtomicU64; 64],
    view: [AtomicU64; 64],
}

impl RowViews {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            image: std::array::from_fn(|_| AtomicU64::new(0)),
            view: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[inline]
    fn write(&self, i: usize, image: u64, view: VkImageView) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.image[i].store(image, Ordering::Relaxed);
        self.view[i].store(view, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn read_under_lock(&self, i: usize) -> VkImageView {
        self.view[i].load(Ordering::Relaxed)
    }

    #[inline]
    fn read_for(&self, i: usize, expect_image: u64) -> VkImageView {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let img = self.image[i].load(Ordering::Relaxed);
            let val = self.view[i].load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return if img == expect_image { val } else { 0 };
            }
        }
    }
}

#[repr(C, align(64))]
struct SlotRow {
    entries: [SlotEntry; 64],
    blk: u64,
    views: AtomicPtr<RowViews>,
}

const _: () = assert!(std::mem::offset_of!(SlotRow, entries) == 0);

impl SlotRow {
    fn new(blk: u64) -> Box<Self> {
        Box::new(Self {
            blk,
            entries: [SlotEntry::EMPTY; 64],
            views: AtomicPtr::new(std::ptr::null_mut()),
        })
    }

    #[inline]
    fn set_view(&self, i: usize, image: u64, view: VkImageView) -> bool {
        let mut ptr = self.views.load(Ordering::Relaxed);
        if ptr.is_null() {
            ptr = Box::into_raw(Box::new(RowViews::new()));
            self.views.store(ptr, Ordering::Release);
        }
        let rv = unsafe { &*ptr };
        let prev_view = rv.view[i].load(Ordering::Relaxed);
        if rv.image[i].load(Ordering::Relaxed) == image && prev_view == view {
            return false;
        }
        rv.write(i, image, view);
        prev_view == 0
    }

    #[inline]
    fn clear_view(&self, i: usize) -> bool {
        let ptr = self.views.load(Ordering::Relaxed);
        if !ptr.is_null() {
            let rv = unsafe { &*ptr };
            if rv.view[i].load(Ordering::Relaxed) != 0 {
                rv.write(i, 0, 0);
                return true;
            }
        }
        false
    }

    #[inline]
    fn view_under_lock(&self, i: usize) -> VkImageView {
        let ptr = self.views.load(Ordering::Relaxed);
        if ptr.is_null() {
            0
        } else {
            unsafe { &*ptr }.read_under_lock(i)
        }
    }

    #[inline]
    fn read_view_for(&self, i: usize, expect_image: u64) -> VkImageView {
        let ptr = self.views.load(Ordering::Acquire);
        if ptr.is_null() {
            0
        } else {
            unsafe { &*ptr }.read_for(i, expect_image)
        }
    }
}

impl Drop for SlotRow {
    fn drop(&mut self) {
        let ptr = *self.views.get_mut();
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

type SlotBlocks = Vec<Box<SlotRow>>;

#[derive(Default)]
#[repr(align(64))]
struct IndexBlock {
    named: AtomicU64,
    row: OnceLock<u32>,
    entries: AtomicPtr<SlotEntry>,
    ours: [AtomicU64; 4],
    spill: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<IndexBlock>() == 64);

type Page<T> = OnceLock<Box<[T]>>;
struct BlockIndex(Box<[Page<Page<IndexBlock>>]>);

fn level<T: Default>() -> Box<[T]> {
    std::iter::repeat_with(T::default).take(INDEX_FAN).collect()
}

impl IndexBlock {
    fn named(&self) -> u64 {
        self.named.load(Ordering::Acquire)
    }

    fn get(&self, rows: &[Box<SlotRow>], i: usize) -> Option<Slot> {
        rows[*self.row.get()? as usize].entries[i].slot
    }

    fn put(
        &self,
        rows: &mut SlotBlocks,
        blk: u64,
        i: usize,
        now: Option<Slot>,
    ) -> (Option<Slot>, Option<u32>) {
        let row = match self.row.get() {
            Some(&row) => row as usize,
            None => {
                if now.is_none() {
                    return (None, None);
                }
                self.row_made(rows, blk)
            }
        };
        let old = std::mem::replace(&mut rows[row].entries[i].slot, now);
        if old.is_some() != now.is_some() {
            let ord = if now.is_some() {
                Ordering::SeqCst
            } else {
                Ordering::Release
            };
            self.named.store(self.named() ^ (1 << i), ord);
        }
        (old, Some(((row as u32) << 6) | (i as u32)))
    }

    fn row_made(&self, rows: &mut SlotBlocks, blk: u64) -> usize {
        *self.row.get_or_init(|| {
            let row = SlotRow::new(blk);
            self.entries.store(row.entries.as_ptr().cast_mut(), Ordering::Release);
            rows.push(row);
            (rows.len() - 1) as u32
        }) as usize
    }

    fn mark(&self, ep: u64, bits: u64) {
        if self.ours[0].load(Ordering::Relaxed) == ep {
            let mask = &self.ours[1];
            mask.store(mask.load(Ordering::Relaxed) | bits, Ordering::Relaxed);
        } else {
            let mut ours = Written::read(&self.ours);
            ours.mark(ep, bits);
            ours.write(&self.ours);
        }
    }

    fn since(&self, prev_epoch: u64) -> u64 {
        let mut ours = Written::read(&self.ours);
        if self.spill.load(Ordering::Acquire) != 0 {
            ours.mark(
                DRAIN_EPOCH.load(Ordering::SeqCst),
                self.spill.swap(0, Ordering::Acquire),
            );
        }
        let raced = ours.since(prev_epoch);
        ours.write(&self.ours);
        raced
    }
}

impl BlockIndex {
    fn new() -> Self {
        Self(level())
    }

    #[inline]
    fn block(&self, blk: u64) -> Option<&IndexBlock> {
        let mid = self.0.get((blk >> (2 * INDEX_LEVEL)) as usize)?.get()?;
        let leaf = mid.get((blk >> INDEX_LEVEL) as usize & (INDEX_FAN - 1))?.get()?;
        leaf.get(blk as usize & (INDEX_FAN - 1))
    }

    fn block_made(&self, blk: u64) -> &IndexBlock {
        let mid = self.0[(blk >> (2 * INDEX_LEVEL)) as usize].get_or_init(level);
        let leaf = mid[(blk >> INDEX_LEVEL) as usize & (INDEX_FAN - 1)].get_or_init(level);
        &leaf[blk as usize & (INDEX_FAN - 1)]
    }

    #[inline]
    fn named(&self, blk: u64) -> u64 {
        self.block(blk).map_or(0, IndexBlock::named)
    }
}

struct HolderShards {
    pages: Box<[OnceLock<Box<[AtomicU64]>>]>,
}

impl HolderShards {
    fn new() -> Self {
        Self {
            pages: (0..handles::INDICES / HOLDER_PAGE)
                .map(|_| OnceLock::new())
                .collect(),
        }
    }

    fn gained(&self, index: usize, bit: u64) {
        let page = self.pages[index / HOLDER_PAGE]
            .get_or_init(|| (0..HOLDER_PAGE).map(|_| AtomicU64::new(0)).collect());
        page[index % HOLDER_PAGE].fetch_or(bit, Ordering::SeqCst);
    }

    fn lost(&self, index: usize, bit: u64) {
        if let Some(page) = self.pages[index / HOLDER_PAGE].get() {
            page[index % HOLDER_PAGE].fetch_and(!bit, Ordering::SeqCst);
        }
    }

    fn of(&self, index: usize) -> u64 {
        self.pages[index / HOLDER_PAGE]
            .get()
            .map_or(0, |page| page[index % HOLDER_PAGE].load(Ordering::SeqCst))
    }
}

#[derive(Default, Clone, Copy)]
struct ShardStats {
    view_writes: u64,
    view_writes_image: u64,
    copy_slots: u64,
    title_frees: u64,
    copied_dead_whole: u64,
}

impl ShardStats {
    fn viewed(&mut self, image: bool) {
        if pengvin_probe::ON {
            self.view_writes += 1;
            self.view_writes_image += u64::from(image);
        }
    }

    fn add(&mut self, other: Self) {
        self.view_writes += other.view_writes;
        self.view_writes_image += other.view_writes_image;
        self.copy_slots += other.copy_slots;
        self.title_frees += other.title_frees;
        self.copied_dead_whole += other.copied_dead_whole;
    }
}

#[derive(Default)]
struct Changes<T> {
    incs: T,
    decs: T,
}

type Counts = Changes<SmallVec<[Slot; 16]>>;

impl<T: Extend<Slot>> Changes<T> {
    fn changed(&mut self, old: Option<Slot>, now: Option<Slot>) {
        if old.map(Slot::key) != now.map(Slot::key) {
            if let Some(n) = now
                && n.image & HANDLE_IMAGE == 0
            {
                self.incs.extend(std::iter::once(n));
            }
            if let Some(o) = old
                && o.image & HANDLE_IMAGE == 0
            {
                self.decs.extend(std::iter::once(o));
            }
        }
    }
}

enum Write {
    Raw,
    View(VkImageView),
    Copy(VkImageView),
}

type SharedViews = Arc<RwLock<HashMap<u64, (u64, VkImageView), BuildHasherDefault<FastHasher<5>>>>>;

struct SlotShard {
    heaps: Arc<Vec<(u64, Heap)>>,
    index: Arc<BlockIndex>,
    rows: SlotBlocks,
    loose: FastMap<u64, Slot>,
    records: usize,
    outside: usize,
    written_all: u64,
    unknown: FastSet<u64>,
    unknown_count: Arc<AtomicUsize>,
    holders: Heads,
    loose_holders: FastMap<u64, SmallVec<[u64; 2]>>,
    views: SharedViews,
    view_count: Arc<AtomicUsize>,
    held: FastMap<usize, u32>,
    holder_shards: Arc<HolderShards>,
    bit: u64,
    stats: ShardStats,
}

impl SlotShard {
    fn new(
        index: Arc<BlockIndex>,
        holder_shards: Arc<HolderShards>,
        unknown_count: Arc<AtomicUsize>,
        views: SharedViews,
        view_count: Arc<AtomicUsize>,
        shard: usize,
    ) -> Self {
        Self {
            heaps: Arc::default(),
            index,
            rows: Vec::new(),
            loose: FastMap::default(),
            records: 0,
            outside: 0,
            written_all: 0,
            unknown: FastSet::default(),
            unknown_count,
            holders: Heads::new(),
            loose_holders: FastMap::default(),
            views,
            view_count,
            held: FastMap::default(),
            holder_shards,
            bit: 1 << shard,
            stats: ShardStats::default(),
        }
    }

    fn heap(&self, at: u64) -> Option<Heap> {
        heap_in_slice(&self.heaps, at).map(|(_, heap)| heap)
    }

    fn in_heap(&self, at: u64) -> bool {
        self.heap(at).is_some()
    }

    fn covers(&self, from: u64, to: u64) -> bool {
        heap_in_slice(&self.heaps, from).is_some_and(|(start, heap)| to <= start + heap.bytes)
    }

    fn get(&self, at: u64) -> Option<Slot> {
        if keyed(at) {
            self.index
                .block(slot_block(at))?
                .get(&self.rows, slot_index(at))
        } else {
            self.loose.get(&at).copied()
        }
    }

    fn view(&self, at: u64) -> VkImageView {
        if keyed(at) {
            return self
                .index
                .block(slot_block(at))
                .and_then(|block| block.row.get())
                .map_or(0, |&row| self.rows[row as usize].view_under_lock(slot_index(at)));
        }
        if self.view_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        self.views
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&at)
            .map_or(0, |&(_, view)| view)
    }

    fn holders_of(&self, id: u64) -> SmallVec<[u64; 4]> {
        let mut out = SmallVec::new();
        if let Some(head) = self.holders.get(id) {
            let mut cur = head;
            while cur != NONE_NODE {
                let row = &self.rows[(cur >> 6) as usize];
                let i = (cur & 63) as usize;
                out.push((row.blk << 11) + ((i as u64) << 5));
                cur = row.entries[i].next;
            }
        }
        if !self.loose_holders.is_empty()
            && let Some(loose) = self.loose_holders.get(&id)
        {
            out.extend_from_slice(loose);
        }
        out
    }

    #[inline]
    fn with_tracked_view(
        old: Option<Slot>,
        now: Option<Slot>,
        view: Option<VkImageView>,
    ) -> Option<Slot> {
        let n = now?;
        let has_view = if n.image & HANDLE_IMAGE == 0 {
            false
        } else if let Some(v) = view {
            v != 0
        } else if old.is_some_and(|o| o.image == n.image) {
            old.is_some_and(|o| o.has_view)
        } else {
            false
        };
        Some(n.with_view(has_view))
    }

    fn set(&mut self, at: u64, now: Option<Slot>, view: Option<VkImageView>) -> Option<Slot> {
        let (old, stored, node) = if !keyed(at) {
            let old = self.loose.get(&at).copied();
            let stored = Self::with_tracked_view(old, now, view);
            if old != stored {
                match stored {
                    Some(slot) => {
                        self.loose.insert(at, slot);
                    }
                    None => {
                        self.loose.remove(&at);
                    }
                }
            }
            (old, stored, None)
        } else if now.is_some() {
            let blk = slot_block(at);
            let block = self.index.block_made(blk);
            let i = slot_index(at);
            let old = block.get(&self.rows, i);
            let stored = Self::with_tracked_view(old, now, view);
            let node = if old != stored {
                block.put(&mut self.rows, blk, i, stored).1
            } else {
                block.row.get().map(|&r| (r << 6) | (i as u32))
            };
            (old, stored, node)
        } else {
            let blk = slot_block(at);
            let (old, node) = self
                .index
                .block(blk)
                .map_or((None, None), |block| {
                    block.put(&mut self.rows, blk, slot_index(at), None)
                });
            (old, None, node)
        };
        self.track(at, node, old, stored, view);
        old
    }

    #[inline]
    fn track(
        &mut self,
        at: u64,
        node: Option<u32>,
        old: Option<Slot>,
        now: Option<Slot>,
        view: Option<VkImageView>,
    ) {
        if old == now && view.is_none() {
            return;
        }
        self.records = self.records + usize::from(now.is_some()) - usize::from(old.is_some());
        self.outside = self.outside + usize::from(now.is_some_and(|slot| slot.outside))
            - usize::from(old.is_some_and(|slot| slot.outside));
        let (was, is) = (
            old.map_or(0, |slot| slot.image),
            now.map_or(0, |slot| slot.image),
        );
        let setting_new_view = is & HANDLE_IMAGE != 0 && view.is_some_and(|v| v != 0);
        if was != is {
            if was & HANDLE_IMAGE != 0 {
                if old.is_some_and(|slot| slot.has_view) && !setting_new_view {
                    let removed = if let Some(node) = node {
                        self.rows[(node >> 6) as usize].clear_view((node & 63) as usize)
                    } else {
                        self.views
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&at)
                            .is_some()
                    };
                    if removed {
                        let count = self.view_count.load(Ordering::Relaxed);
                        self.view_count.store(count - 1, Ordering::Release);
                    }
                }
                match node {
                    Some(node) => self.unhold_node(was, node),
                    None => self.unhold_loose(was, at),
                }
            }
            if is & HANDLE_IMAGE != 0 {
                match node {
                    Some(node) => self.hold_node(is, node),
                    None => self.hold_loose(is, at),
                }
            }
        }
        if is & HANDLE_IMAGE != 0
            && let Some(view) = view
        {
            if view == 0 {
                if was == is && old.is_some_and(|slot| slot.has_view) {
                    let removed = if let Some(node) = node {
                        self.rows[(node >> 6) as usize].clear_view((node & 63) as usize)
                    } else {
                        self.views
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&at)
                            .is_some()
                    };
                    if removed {
                        let count = self.view_count.load(Ordering::Relaxed);
                        self.view_count.store(count - 1, Ordering::Release);
                    }
                }
            } else {
                let inserted = if let Some(node) = node {
                    self.rows[(node >> 6) as usize].set_view((node & 63) as usize, is, view)
                } else {
                    self.views
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(at, (is, view))
                        .is_none()
                };
                if inserted {
                    let count = self.view_count.load(Ordering::Relaxed);
                    self.view_count.store(count + 1, Ordering::Release);
                }
            }
        }
    }

    fn put<T: Extend<Slot>>(
        &mut self,
        at: u64,
        now: Option<Slot>,
        view: Option<VkImageView>,
        counts: &mut Changes<T>,
    ) -> Option<Slot> {
        self.sure_of(at);
        let old = self.set(at, now, view);
        counts.changed(old, now);
        old
    }

    fn mark_held_gained(&mut self, handle: u64) {
        let index = handles::index_of(handle);
        let held = self.held.entry(index).or_default();
        *held += 1;
        if *held == 1 {
            self.holder_shards.gained(index, self.bit);
        }
    }

    fn mark_held_lost(&mut self, handle: u64) {
        let index = handles::index_of(handle);
        let Some(held) = self.held.get_mut(&index) else {
            return;
        };
        *held -= 1;
        if *held == 0 {
            self.held.remove(&index);
            self.holder_shards.lost(index, self.bit);
        }
    }

    #[inline]
    fn hold_node(&mut self, handle: u64, node: u32) {
        let prev_head = match self.holders.set(handle, node) {
            Some(old) => old,
            None => {
                if self.loose_holders.is_empty() || !self.loose_holders.contains_key(&handle) {
                    self.mark_held_gained(handle);
                }
                NONE_NODE
            }
        };
        let entry = &mut self.rows[(node >> 6) as usize].entries[(node & 63) as usize];
        entry.prev = NONE_NODE;
        entry.next = prev_head;
        if prev_head != NONE_NODE {
            self.rows[(prev_head >> 6) as usize].entries[(prev_head & 63) as usize].prev = node;
        }
    }

    #[inline]
    fn unhold_node(&mut self, handle: u64, node: u32) {
        let entry = &mut self.rows[(node >> 6) as usize].entries[(node & 63) as usize];
        let (prev, next) = (entry.prev, entry.next);
        entry.prev = NONE_NODE;
        entry.next = NONE_NODE;
        if prev != NONE_NODE {
            self.rows[(prev >> 6) as usize].entries[(prev & 63) as usize].next = next;
        } else if next != NONE_NODE {
            if self.holders.contains(handle) {
                self.holders.set(handle, next);
            }
        } else if self.holders.remove(handle)
            && (self.loose_holders.is_empty() || !self.loose_holders.contains_key(&handle))
        {
            self.mark_held_lost(handle);
        }
        if next != NONE_NODE {
            self.rows[(next >> 6) as usize].entries[(next & 63) as usize].prev = prev;
        }
    }

    #[cold]
    fn hold_loose(&mut self, handle: u64, at: u64) {
        if let Some(list) = self.loose_holders.get_mut(&handle) {
            list.push(at);
            return;
        }
        self.loose_holders.insert(handle, smallvec![at]);
        if !self.holders.contains(handle) {
            self.mark_held_gained(handle);
        }
    }

    #[cold]
    fn unhold_loose(&mut self, handle: u64, at: u64) {
        let Some(list) = self.loose_holders.get_mut(&handle) else {
            return;
        };
        if let Some(i) = list.iter().position(|&held| held == at) {
            list.swap_remove(i);
        }
        if !list.is_empty() {
            return;
        }
        self.loose_holders.remove(&handle);
        if !self.holders.contains(handle) {
            self.mark_held_lost(handle);
        }
    }

    fn unsure_of(&mut self, at: u64) {
        if self.unknown.insert(at) {
            self.unknown_count.fetch_add(1, Ordering::Release);
        }
    }

    fn sure_of(&mut self, at: u64) {
        if !self.unknown.is_empty() && self.unknown.remove(&at) {
            self.unknown_count.fetch_sub(1, Ordering::Release);
        }
    }

    fn forget_unknown(&mut self, start: u64, end: u64) {
        let before = self.unknown.len();
        self.unknown.retain(|at| !(start..end).contains(at));
        self.unknown_count
            .fetch_sub(before - self.unknown.len(), Ordering::Release);
    }

    fn unreadable(&mut self, at: u64, counts: &mut Counts) {
        let gone = self.get(at).is_some_and(|slot| slot.outside)
            && pengvin_linux::mem::SPACE.contains(&(at as usize))
            && pengvin_linux::mem::reservation(at as usize).is_none();
        if gone {
            self.put(at, None, None, counts);
        } else {
            self.unsure_of(at);
        }
    }

    fn mark_written(&mut self, at: u64) {
        if keyed(at) {
            self.index
                .block_made(slot_block(at))
                .mark(DRAIN_EPOCH.load(Ordering::SeqCst), slot_bit(at));
        } else {
            self.mark_range(at, at + SLOT);
        }
    }

    fn mark_range(&mut self, from: u64, to: u64) {
        let ep = DRAIN_EPOCH.load(Ordering::SeqCst);
        let mut at = from & !(SLOT - 1);
        while at < to {
            let blk = slot_block(at);
            let stop = to.min((blk + 1) << 11);
            let mask = span_bits(at, stop - 1);
            if blk >= INDEX_BLOCKS {
                self.written_all = self.written_all.max(ep);
            } else if blk == slot_block(from) {
                self.index.block_made(blk).mark(ep, mask);
            } else {
                self.index
                    .block_made(blk)
                    .spill
                    .fetch_or(mask, Ordering::Release);
            }
            at = stop;
        }
    }

    fn raced(&self, block: Option<&IndexBlock>, prev_epoch: u64) -> u64 {
        if self.written_all >= prev_epoch {
            return u64::MAX;
        }
        block.map_or(0, |block| block.since(prev_epoch))
    }
}

#[derive(Default)]
struct ImageEntry {
    handle: u64,
    current: bool,
    destroyed: bool,
    slots: u32,
    outside: u32,
    first: u32,
    other: Vec<(u32, u32)>,
    fell: Option<Instant>,
    watch: u32,
    watch_va: u64,
}

impl ImageEntry {
    fn live(&self) -> bool {
        self.current && !self.destroyed
    }

    fn finest(&self) -> Option<u32> {
        (self.slots != 0).then_some(self.first)
    }

    fn is_empty(&self) -> bool {
        !self.current && !self.destroyed && self.slots == 0 && self.fell.is_none()
    }

    fn named(&self) -> (u32, bool, Option<u32>) {
        (
            self.slots,
            self.slots != 0 && self.outside == self.slots,
            self.finest(),
        )
    }
}

#[derive(Default)]
struct CountShard {
    entries: HashMap<u64, ImageEntry, BuildHasherDefault<FastHasher<32>>>,
    zeroed: Vec<(u64, u64)>,
    lowered: Vec<(u64, u64, u32)>,
    lowered_any: Arc<AtomicBool>,
}

impl CountShard {
    fn apply(&mut self, slots: impl Iterator<Item = Slot>, inc: bool, fell: &mut Option<Instant>) {
        for slot in slots {
            if inc {
                self.inc(slot);
            } else {
                self.dec(slot, fell);
            }
        }
    }

    #[inline]
    fn inc(&mut self, slot: Slot) {
        let e = self.entries.entry(slot.image).or_default();
        if slot.first < e.watch {
            e.watch = slot.first;
            self.lowered.push((e.watch_va, e.handle, slot.first));
            self.lowered_any.store(true, Ordering::Release);
        }
        e.outside += u32::from(slot.outside);
        if e.slots == 0 {
            e.fell = None;
            e.first = slot.first;
        } else if e.first != slot.first {
            let mut level = slot.first;
            let mut count = 1;
            if level < e.first {
                std::mem::swap(&mut level, &mut e.first);
                count = e.slots - e.other.iter().map(|v| v.1).sum::<u32>();
            }
            match e.other.binary_search_by_key(&level, |v| v.0) {
                Ok(i) => e.other[i].1 += count,
                Err(i) => e.other.insert(i, (level, count)),
            }
        }
        e.slots += 1;
    }

    #[inline]
    fn dec(&mut self, slot: Slot, fell: &mut Option<Instant>) {
        let Entry::Occupied(mut entry) = self.entries.entry(slot.image) else {
            return;
        };
        let e = entry.get_mut();
        if e.slots == 0 {
            return;
        }
        e.slots -= 1;
        e.outside = e.outside.saturating_sub(u32::from(slot.outside));
        if !e.other.is_empty() {
            if slot.first == e.first {
                if e.slots == e.other.iter().map(|v| v.1).sum::<u32>() {
                    e.first = e.other.remove(0).0;
                }
            } else if let Ok(i) = e.other.binary_search_by_key(&slot.first, |v| v.0) {
                e.other[i].1 -= 1;
                if e.other[i].1 == 0 {
                    e.other.remove(i);
                }
            }
        }
        if e.slots != 0 {
            return;
        }
        if e.is_empty() {
            entry.remove();
            return;
        }
        e.fell = Some(*fell.get_or_insert_with(Instant::now));
        if self.zeroed.len() < ZEROED_PER_SHARD_CAP {
            self.zeroed.push((slot.va, slot.image));
        }
    }

    fn live_handle(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).filter(|e| e.live()).map(|e| e.handle)
    }
}

struct LockedCounts<'a> {
    shards: SmallVec<[usize; 4]>,
    guards: SmallVec<[CountGuard<'a>; 4]>,
}

impl LockedCounts<'_> {
    fn get(&self, id: u64) -> Option<&ImageEntry> {
        let at = self.shards.binary_search(&image_shard_index(id)).ok()?;
        self.guards[at].entries.get(&id)
    }

    fn entry(&mut self, id: u64) -> &mut ImageEntry {
        let at = self
            .shards
            .binary_search(&image_shard_index(id))
            .expect("its shard is locked");
        self.guards[at].entries.entry(id).or_default()
    }
}

#[derive(Default)]
/// Strict lock hierarchy (outer -> inner):
/// 1. `meta` (`Mutex<Meta>`)
/// 2. `slots[0..64]` (`Mutex<SlotShard>`, at most one locked at a time)
/// 3. `handles[0..64]` (`RwLock<HandleShard>`, at most one locked at a time)
/// 4. `counts[0..64]` (`Mutex<CountShard>`, locked in strictly ascending shard order when > 1)
/// 5. `release_slots` (pure leaf, never re-enters `slot_map`)
struct Meta {
    heaps: BTreeMap<u64, Heap>,
    res: Res,
    named_why: BTreeMap<String, u64>,
    gone: VecDeque<(Instant, u64, u64)>,
    alias_of: HashMap<u64, u64>,
    members: HashMap<u64, HashSet<u64>>,
}

impl Meta {
    fn group(&self, id: u64) -> Group {
        let mut group: Group = smallvec![id];
        if let Some(root) = self.alias_of.get(&id)
            && let Some(members) = self.members.get(root)
        {
            group.extend(members.iter().copied().filter(|&member| member != id));
        }
        group
    }

    fn leave_group(&mut self, id: u64) {
        let Some(root) = self.alias_of.remove(&id) else {
            return;
        };
        let Some(members) = self.members.get_mut(&root) else {
            return;
        };
        members.remove(&id);
        if members.len() <= 1 {
            if let Some(&last) = members.iter().next() {
                self.alias_of.remove(&last);
            }
            self.members.remove(&root);
        }
    }
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Cached {
    words: Tsharp,
    epoch: u64,
    slot: Option<Slot>,
}

const _: () = assert!(std::mem::size_of::<Option<Cached>>() == 64);

struct ResolveCache {
    gens: ViewGens,
    way: usize,
    sets: Box<[[Option<Cached>; 2]]>,
}

impl Default for ResolveCache {
    fn default() -> Self {
        Self {
            gens: ViewGens::NONE,
            way: 0,
            sets: vec![[None; 2]; CACHE_SETS].into_boxed_slice(),
        }
    }
}

struct CopyResolveCache {
    way: usize,
    sets: Box<[[Option<Cached>; 2]]>,
}

impl Default for CopyResolveCache {
    fn default() -> Self {
        Self {
            way: 0,
            sets: vec![[None; 2]; COPY_CACHE_SETS].into_boxed_slice(),
        }
    }
}

impl CopyResolveCache {
    #[inline]
    fn lookup(&mut self, words: &Tsharp) -> Option<Slot> {
        let hash = view_hash(&half(words));
        let shard = view_shard_of(hash);
        let known = crate::d3d12x::release_slots::known_gen(shard);
        let any = crate::d3d12x::release_slots::any_gen(shard);
        let current = |entry: &Cached| entry.epoch == if entry.slot.is_some() { known } else { any };
        let set = &mut self.sets[cache_index(words, hash) & (COPY_CACHE_SETS - 1)];
        for entry in set.iter().flatten() {
            if entry.words == *words && current(entry) {
                return entry.slot;
            }
        }
        let slot = crate::d3d12x::release_slots::view_of(words)
            .map(|(va, first, image)| Slot::new(va, image, first));
        let free = |entry: &Option<Cached>| entry.as_ref().is_none_or(|e| e.words == *words || !current(e));
        let way = set.iter().position(free).unwrap_or_else(|| {
            self.way ^= 1;
            self.way
        });
        set[way] = Some(Cached {
            words: *words,
            epoch: if slot.is_some() { known } else { any },
            slot,
        });
        slot
    }
}

thread_local! {
    static COPY_RESOLVE_CACHE: RefCell<CopyResolveCache> = RefCell::new(CopyResolveCache::default());
}

#[inline]
fn resolve_cached(words: &Tsharp) -> Option<Slot> {
    if !crate::d3d12x::descriptors::held(words).is_image() {
        return None;
    }
    match COPY_RESOLVE_CACHE.try_with(|cache| cache.borrow_mut().lookup(words)) {
        Ok(slot) => slot,
        Err(_) => crate::d3d12x::release_slots::view_of(words)
            .map(|(va, first, image)| Slot::new(va, image, first)),
    }
}

fn cache_index(w: &Tsharp, hash: u64) -> usize {
    let rest = (u64::from(w[4] ^ w[6]) | u64::from(w[5] ^ w[7]) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((hash >> 40) ^ (rest >> 48)) as usize & (CACHE_SETS - 1)
}

impl ResolveCache {
    #[cfg(test)]
    fn resolve(&mut self, words: &Tsharp) -> Option<Slot> {
        self.resolve_by(words, heaps_hold_indexed)
    }

    #[cfg(test)]
    fn resolve_by(&mut self, words: &Tsharp, indexed: impl FnOnce() -> bool) -> Option<Slot> {
        self.sync();
        self.lookup(words, indexed)
    }

    fn sync(&mut self) {
        self.gens.read();
    }

    #[inline]
    fn ahead_hashed(&self, words: &Tsharp) -> (u64, usize) {
        let hash = view_hash(&half(words));
        let idx = cache_index(words, hash);
        let set = &raw const self.sets[idx];
        ahead(set);
        ahead(set.cast::<Cached>().wrapping_add(1));
        (hash, idx)
    }

    #[inline]
    fn lookup(&mut self, words: &Tsharp, indexed: impl FnOnce() -> bool) -> Option<Slot> {
        if !crate::d3d12x::descriptors::held_by(words, indexed).is_image() {
            return None;
        }
        let hash = view_hash(&half(words));
        let idx = cache_index(words, hash);
        self.lookup_hashed(words, hash, idx)
    }

    #[inline]
    fn lookup_hashed(&mut self, words: &Tsharp, hash: u64, idx: usize) -> Option<Slot> {
        let shard = view_shard_of(hash);
        let (known, any) = (self.gens.known[shard], self.gens.any[shard]);
        let current = |entry: &Cached| entry.epoch == if entry.slot.is_some() { known } else { any };
        let set = &mut self.sets[idx];
        for entry in set.iter().flatten() {
            if entry.words == *words && current(entry) {
                return entry.slot;
            }
        }
        let slot = crate::d3d12x::release_slots::view_of(words)
            .map(|(va, first, image)| Slot::new(va, image, first));
        let free = |entry: &Option<Cached>| entry.as_ref().is_none_or(|e| e.words == *words || !current(e));
        let way = set.iter().position(free).unwrap_or_else(|| {
            self.way ^= 1;
            self.way
        });
        set[way] = Some(Cached {
            words: *words,
            epoch: if slot.is_some() { known } else { any },
            slot,
        });
        slot
    }
}

#[derive(Default)]
struct SlotPool {
    blocks: Vec<[Slot; 64]>,
    used: usize,
}

impl SlotPool {
    fn reset(&mut self) {
        self.used = 0;
    }

    #[inline]
    fn alloc(&mut self) -> u32 {
        let idx = self.used;
        self.used += 1;
        if idx == self.blocks.len() {
            self.blocks.push([Slot::default(); 64]);
        }
        idx as u32
    }
}

struct BlockWrites {
    blk: u64,
    seen: u64,
    images: u64,
    retry: u64,
    pool_idx: u32,
}

impl BlockWrites {
    fn new(blk: u64) -> Self {
        Self {
            blk,
            seen: 0,
            images: 0,
            retry: 0,
            pool_idx: u32::MAX,
        }
    }

    #[inline]
    fn plain(&mut self, bits: u64) {
        self.retry |= self.images & bits;
        self.seen |= bits;
    }

    #[inline]
    fn record(&mut self, at: u64, slot: Option<Slot>, pool: &mut SlotPool) {
        let bit = slot_bit(at);
        let idx = slot_index(at);
        if self.seen & bit == 0 {
            self.seen |= bit;
            if let Some(slot) = slot {
                if self.pool_idx == u32::MAX {
                    self.pool_idx = pool.alloc();
                }
                pool.blocks[self.pool_idx as usize][idx] = slot;
                self.images |= bit;
            }
        } else {
            let was_image = self.images & bit != 0;
            match slot {
                None => {
                    if was_image {
                        self.retry |= bit;
                    }
                }
                Some(slot) => {
                    if !was_image || pool.blocks[self.pool_idx as usize][idx] != slot {
                        self.retry |= bit;
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct Reader {
    buf: SmallVec<[u8; 64]>,
    blocks: SmallVec<[(usize, usize, usize, u64); 4]>,
    slots: SmallVec<[Option<Slot>; 2]>,
    counts: Counts,
}

struct Buckets<T> {
    used: u64,
    shards: Box<[Vec<T>; SHARDS]>,
}

impl<T> Default for Buckets<T> {
    fn default() -> Self {
        Self {
            used: 0,
            shards: Box::new(std::array::from_fn(|_| Vec::new())),
        }
    }
}

impl<T> Buckets<T> {
    #[inline]
    fn push(&mut self, shard: usize, value: T) -> usize {
        self.used |= 1 << shard;
        let list = &mut self.shards[shard];
        list.push(value);
        list.len() - 1
    }
}

impl Extend<Slot> for Buckets<Slot> {
    fn extend<I: IntoIterator<Item = Slot>>(&mut self, slots: I) {
        for slot in slots {
            self.push(image_shard_index(slot.image), slot);
        }
    }
}

impl Buckets<Slot> {
    fn flush(&mut self, map: &SlotMap, inc: bool) {
        let mut fell = None;
        for s in bits(std::mem::take(&mut self.used)) {
            map.lock_count(s)
                .apply(self.shards[s].drain(..), inc, &mut fell);
        }
    }
}

#[derive(Default)]
struct DrainScratch {
    changes: Changes<Buckets<Slot>>,
    blocks: Buckets<BlockWrites>,
    slot_pool: SlotPool,
    block_index: FastMap<u64, usize>,
    again: Vec<u64>,
    reader: Reader,
    cache: ResolveCache,
}

const FAST_SPILL_CAP: usize = 256;
const FAST_SPILL_MASK: usize = FAST_SPILL_CAP - 1;

#[repr(align(128))]
struct Padded<T>(T);

#[repr(align(128))]
struct FastSlot {
    /// `slot_block(from) + 1` while a lock-free non-image write is in flight, else `0`.
    active: AtomicU64,
    /// Monotonic count of fast writes by this thread; updated without `LOCK` and paired with
    /// `process_barrier()` in `reread`.
    view_gen: AtomicU64,
    /// Telemetry counters updated without `LOCK` by the owning thread only.
    fast_view_writes: AtomicU64,
    fast_copy_slots: AtomicU64,
    /// SPSC spill ring: owning thread advances `spill_tail` with `Release`; `drain_fast_spills`
    /// advances `spill_head` under `spill_drain`.
    spill_tail: AtomicUsize,
    spill_head: AtomicUsize,
    spill_ring: OnceLock<Box<[(AtomicU64, AtomicU64); FAST_SPILL_CAP]>>,
}

impl FastSlot {
    fn new() -> Self {
        Self {
            active: AtomicU64::new(0),
            view_gen: AtomicU64::new(0),
            fast_view_writes: AtomicU64::new(0),
            fast_copy_slots: AtomicU64::new(0),
            spill_tail: AtomicUsize::new(0),
            spill_head: AtomicUsize::new(0),
            spill_ring: OnceLock::new(),
        }
    }

    #[inline(always)]
    fn record_spill(&self, blk: u64, mask: u64, block: &IndexBlock) {
        let ring = self.spill_ring.get_or_init(|| {
            Box::new(std::array::from_fn(|_| {
                (AtomicU64::new(0), AtomicU64::new(0))
            }))
        });
        let tail = self.spill_tail.load(Ordering::Relaxed);
        let head = self.spill_head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) < FAST_SPILL_CAP {
            let entry = &ring[tail & FAST_SPILL_MASK];
            entry.0.store(blk, Ordering::Relaxed);
            entry.1.store(mask, Ordering::Relaxed);
            self.spill_tail.store(tail.wrapping_add(1), Ordering::Release);
        } else {
            block.spill.fetch_or(mask, Ordering::SeqCst);
        }
    }
}

struct ShardCell {
    view_gen: AtomicU64,
    view_count: Arc<AtomicUsize>,
    views: SharedViews,
    inner: Padded<Mutex<SlotShard>>,
}

#[derive(Default)]
struct FastGateState {
    batches: usize,
    active: usize,
}

struct RewriteBatchGuard<'a> {
    map: &'a SlotMap,
}

impl Drop for RewriteBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .map
            .fast_gate_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.batches -= 1;
        if state.batches == 0 && state.active == 0 && self.map.fast_gate.load(Ordering::Relaxed) {
            self.map.fast_gate.store(false, Ordering::Release);
        }
    }
}

struct FastRewriteGuard<'a> {
    map: &'a SlotMap,
}

impl Drop for FastRewriteGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .map
            .fast_gate_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.active -= 1;
        if state.batches == 0 && state.active == 0 && self.map.fast_gate.load(Ordering::Relaxed) {
            self.map.fast_gate.store(false, Ordering::Release);
        }
    }
}

#[derive(Default)]
struct Tallies {
    table_lost: AtomicU64,
    table_copies: AtomicU64,
    table_reread: AtomicU64,
    view_refused: AtomicU64,
    claims: [AtomicU64; 5],
    drains: AtomicU64,
    drain_ns: AtomicU64,
}

struct SlotMap {
    region_shift: u32,
    table_copy_hold: OnceLock<crate::TableCopyHold>,
    fast_gate: AtomicBool,
    fast_gate_state: Mutex<FastGateState>,
    spill_drain: Mutex<()>,
    fast_writers_hi: AtomicUsize,
    fast_slots: Box<[FastSlot; MAX_FAST_WRITERS]>,
    meta: Mutex<Meta>,
    slots: Box<[Padded<ShardCell>; SHARDS]>,
    handles: Box<[Padded<RwLock<FastMap<u64, u64>>>; SHARDS]>,
    counts: Box<[Padded<Mutex<CountShard>>; SHARDS]>,
    blocks: Arc<BlockIndex>,
    holder_shards: Arc<HolderShards>,
    unknown: Arc<AtomicUsize>,
    floor_lowered: Arc<AtomicBool>,
    next_id: AtomicU64,
    topology: AtomicU64,
    has_aliases: AtomicBool,
    owed: Owed,
    drained: AtomicU64,
    tallies: Tallies,
    scratch: Mutex<DrainScratch>,
}

fn map() -> &'static SlotMap {
    MAP.get_or_init(|| {
        SlotMap::for_device(
            crate::device_generation(),
            crate::settings::settings().rdna1_spread_slots,
        )
    })
}

impl SlotMap {
    #[cfg(test)]
    fn new() -> Box<Self> {
        Self::for_device(None, false)
    }

    fn for_device(generation: Option<pengvin_shader::HostGfx>, spread_rdna1: bool) -> Box<Self> {
        use pengvin_shader::HostGfx;

        let spread = matches!(generation, Some(HostGfx::Gfx10_3 | HostGfx::Gfx12))
            || (spread_rdna1 && generation == Some(HostGfx::Gfx10_1));
        let blocks = Arc::new(BlockIndex::new());
        let holder_shards = Arc::new(HolderShards::new());
        let unknown = Arc::new(AtomicUsize::new(0));
        let floor_lowered = Arc::new(AtomicBool::new(false));
        Box::new(Self {
            region_shift: if spread { 12 } else { 15 },
            table_copy_hold: OnceLock::new(),
            fast_gate: AtomicBool::new(false),
            fast_gate_state: Mutex::new(FastGateState::default()),
            spill_drain: Mutex::new(()),
            fast_writers_hi: AtomicUsize::new(0),
            fast_slots: Box::new(std::array::from_fn(|_| FastSlot::new())),
            meta: Mutex::new(Meta::default()),
            slots: Box::new(std::array::from_fn(|shard| {
                let view_count = Arc::new(AtomicUsize::new(0));
                let views: SharedViews = Arc::new(RwLock::default());
                Padded(ShardCell {
                    view_gen: AtomicU64::new(0),
                    view_count: Arc::clone(&view_count),
                    views: Arc::clone(&views),
                    inner: Padded(Mutex::new(SlotShard::new(
                        Arc::clone(&blocks),
                        Arc::clone(&holder_shards),
                        Arc::clone(&unknown),
                        views,
                        view_count,
                        shard,
                    ))),
                })
            })),
            handles: Box::new(std::array::from_fn(|_| Padded(RwLock::default()))),
            counts: Box::new(std::array::from_fn(|_| {
                Padded(Mutex::new(CountShard {
                    lowered_any: Arc::clone(&floor_lowered),
                    ..Default::default()
                }))
            })),
            blocks,
            holder_shards,
            unknown,
            floor_lowered,
            next_id: AtomicU64::new(0),
            topology: AtomicU64::new(0),
            has_aliases: AtomicBool::new(false),
            owed: Owed::new(),
            drained: AtomicU64::new(0),
            tallies: Tallies::default(),
            scratch: Mutex::default(),
        })
    }

    fn slot_shard(&self, at: u64) -> usize {
        shard_for(at, self.region_shift)
    }

    fn with_meta<R>(&self, f: impl FnOnce(&mut Meta) -> R) -> R {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut meta)
    }

    fn lock_slot(&self, shard: usize) -> SlotGuard<'_> {
        self.slots[shard]
            .0
            .inner
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn lock_count(&self, shard: usize) -> CountGuard<'_> {
        self.counts[shard]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn view_gen(&self, shard: usize) -> u64 {
        let mut vgen = self.slots[shard].0.view_gen.load(Ordering::Acquire);
        let hi = self
            .fast_writers_hi
            .load(Ordering::Acquire)
            .min(MAX_FAST_WRITERS);
        for slot in &self.fast_slots[..hi] {
            vgen = vgen.wrapping_add(slot.view_gen.load(Ordering::Acquire));
        }
        vgen
    }

    fn bump_view_gen(&self, shard: usize) {
        self.slots[shard].0.view_gen.fetch_add(1, Ordering::SeqCst);
    }

    fn drain_fast_spills(&self) {
        let _guard = self.spill_drain.lock().unwrap_or_else(|e| e.into_inner());
        let hi = self
            .fast_writers_hi
            .load(Ordering::Acquire)
            .min(MAX_FAST_WRITERS);
        for slot in &self.fast_slots[..hi] {
            let Some(ring) = slot.spill_ring.get() else {
                continue;
            };
            let mut head = slot.spill_head.load(Ordering::Relaxed);
            let tail = slot.spill_tail.load(Ordering::Acquire);
            if head == tail {
                continue;
            }
            let mut cur_blk = u64::MAX;
            let mut cur_mask = 0u64;
            while head != tail {
                let entry = &ring[head & FAST_SPILL_MASK];
                let blk = entry.0.load(Ordering::Relaxed);
                let mask = entry.1.load(Ordering::Relaxed);
                head = head.wrapping_add(1);
                if blk == cur_blk {
                    cur_mask |= mask;
                } else {
                    if cur_mask != 0
                        && let Some(block) = self.blocks.block(cur_blk)
                    {
                        block.spill.fetch_or(cur_mask, Ordering::Release);
                    }
                    cur_blk = blk;
                    cur_mask = mask;
                }
            }
            if cur_mask != 0
                && let Some(block) = self.blocks.block(cur_blk)
            {
                block.spill.fetch_or(cur_mask, Ordering::Release);
            }
            slot.spill_head.store(head, Ordering::Release);
        }
    }

    fn sure(&self) -> bool {
        self.owed.settled() && self.unknown.load(Ordering::Acquire) == 0
    }

    fn caught_up(&self) -> bool {
        self.sure() && issued() == Some(self.drained.load(Ordering::Acquire))
    }

    fn claims(&self, verdict: Verdict) -> u64 {
        self.tallies.claims[verdict as usize].load(Ordering::Relaxed)
    }

    fn tally(&self, slots: &mut SmallVec<[Slot; 16]>, inc: bool) {
        if slots.is_empty() {
            return;
        }
        slots.sort_unstable_by_key(|slot| image_shard_index(slot.image));
        let mut fell = None;
        for run in slots.chunk_by(|a, b| image_shard_index(a.image) == image_shard_index(b.image)) {
            self.lock_count(image_shard_index(run[0].image)).apply(
                run.iter().copied(),
                inc,
                &mut fell,
            );
        }
        slots.clear();
    }

    fn done(
        &self,
        shard: usize,
        mut slots: SlotGuard<'_>,
        from: u64,
        to: u64,
        counts: &mut Counts,
    ) {
        self.tally(&mut counts.incs, true);
        self.bump_view_gen(shard);
        slots.mark_range(from, to);
        drop(slots);
        self.tally(&mut counts.decs, false);
    }

    fn written_impl(&self, at: u64, words: &Tsharp, store: impl FnOnce()) -> bool {
        self.written_resolved(at, resolve_cached(words), store)
    }

    fn written_resolved(&self, at: u64, now: Option<Slot>, store: impl FnOnce()) -> bool {
        self.store_one(at, now, Write::Raw, store).is_some()
    }

    fn enter_rewrite_batch(&self) -> RewriteBatchGuard<'_> {
        let mut state = self.fast_gate_state.lock().unwrap_or_else(|e| e.into_inner());
        state.batches += 1;
        RewriteBatchGuard { map: self }
    }

    fn close_fast_writers(&self, at: u64) -> FastRewriteGuard<'_> {
        {
            let mut state = self.fast_gate_state.lock().unwrap_or_else(|e| e.into_inner());
            state.active += 1;
            if *ASYMMETRIC && !self.fast_gate.load(Ordering::Relaxed) {
                self.fast_gate.store(true, Ordering::Release);
                let _ = pengvin_linux::sys::process_barrier();
            }
        }
        self.wait_fast_writers(at);
        FastRewriteGuard { map: self }
    }

    fn wait_fast_writers(&self, at: u64) {
        let hi = self
            .fast_writers_hi
            .load(Ordering::Acquire)
            .min(MAX_FAST_WRITERS);
        let b0 = slot_block(at) + 1;
        let b1 = slot_block(at + SLOT - 1) + 1;
        for slot in &self.fast_slots[..hi] {
            loop {
                let v = slot.active.load(Ordering::Acquire);
                if v == 0 || (v != b0 && v != b1) {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }

    #[cold]
    fn reconcile_raced_non_image_range(&self, s: usize, from: u64, count: usize) {
        let mut shard = self.lock_slot(s);
        let to = from + count as u64 * SLOT;
        let all = shard.covers(from, to);
        let mut counts = Counts::default();
        for j in 0..count {
            let at = from + j as u64 * SLOT;
            let now = peek_words(at)
                .and_then(|words| resolve(&words))
                .map(|slot| slot.placed(all || shard.in_heap(at)));
            shard.put(at, now, None, &mut counts);
        }
        self.done(s, shard, from, to, &mut counts);
    }

    #[inline(always)]
    fn try_store_non_image_range_fast<F: FnOnce()>(
        &self,
        from: u64,
        count: usize,
        is_copy: bool,
        store: F,
    ) -> Result<(), F> {
        if !*ASYMMETRIC
            || !keyed(from)
            || self.unknown.load(Ordering::Acquire) != 0
            || self.fast_gate.load(Ordering::Relaxed)
        {
            return Err(store);
        }
        let Some(tid) = fast_writer_id() else {
            return Err(store);
        };
        let blk = slot_block(from);
        let block = self.blocks.block_made(blk);
        let mask = if count == 1 {
            slot_bit(from)
        } else {
            span_bits(from, from + (count as u64 - 1) * SLOT)
        };
        if block.named.load(Ordering::Acquire) & mask != 0 {
            return Err(store);
        }
        if tid + 1 > self.fast_writers_hi.load(Ordering::Relaxed) {
            self.fast_writers_hi.fetch_max(tid + 1, Ordering::Release);
        }
        let my_slot = &self.fast_slots[tid];
        my_slot.active.store(blk + 1, Ordering::Relaxed);
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        if self.fast_gate.load(Ordering::Relaxed) {
            my_slot.active.store(0, Ordering::Release);
            return Err(store);
        }
        store();
        my_slot.record_spill(blk, mask, block);
        let vgen = my_slot.view_gen.load(Ordering::Relaxed);
        my_slot
            .view_gen
            .store(vgen.wrapping_add(1), Ordering::Release);
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        let raced = block.named.load(Ordering::Relaxed) & mask != 0
            || self.unknown.load(Ordering::Relaxed) != 0;
        my_slot.active.store(0, Ordering::Release);
        if pengvin_probe::ON {
            let counter = if is_copy {
                &my_slot.fast_copy_slots
            } else {
                &my_slot.fast_view_writes
            };
            counter.store(
                counter.load(Ordering::Relaxed) + count as u64,
                Ordering::Relaxed,
            );
        }
        if raced {
            self.reconcile_raced_non_image_range(self.slot_shard(from), from, count);
        }
        Ok(())
    }

    #[inline(always)]
    fn store_one(
        &self,
        at: u64,
        slot: Option<Slot>,
        write: Write,
        mut store: impl FnOnce(),
    ) -> Option<bool> {
        if slot.is_none() {
            match self.try_store_non_image_range_fast(at, 1, matches!(write, Write::Copy(_)), store)
            {
                Ok(()) => return Some(false),
                Err(fallback) => store = fallback,
            }
        }
        let s = self.slot_shard(at);
        let block = if slot.is_none() && keyed(at) {
            self.blocks.block(slot_block(at))
        } else {
            None
        };
        let mut shard = self.lock_slot(s);
        if let Some(block) = block
            && shard.unknown.is_empty()
            && block.named() & slot_bit(at) == 0
        {
            match write {
                Write::Copy(_) => {
                    if pengvin_probe::ON {
                        shard.stats.copy_slots += 1;
                    }
                }
                _ => shard.stats.viewed(false),
            }
            store();
            self.bump_view_gen(s);
            block.mark(DRAIN_EPOCH.load(Ordering::SeqCst), slot_bit(at));
            return Some(false);
        }
        let heap = slot.and_then(|_| shard.heap(at));
        let now = slot.map(|slot| slot.placed(heap.is_some()));
        let old = match write {
            Write::Raw => {
                let old = shard.get(at);
                if let Some(n) = now {
                    let mut counts = self.lock_count(image_shard_index(n.image));
                    if counts.live_handle(n.image).is_none() {
                        self.tallies.view_refused.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    if old.map(Slot::key) != Some(n.key()) {
                        counts.inc(n);
                    }
                }
                if old.map(Slot::same_fields) != now.map(Slot::same_fields) {
                    shard.set(at, now, None);
                }
                old
            }
            Write::View(view) | Write::Copy(view) => {
                if let Some(n) = now
                    && n.image & HANDLE_IMAGE == 0
                {
                    let old = shard.get(at);
                    let mut counts = self.lock_count(image_shard_index(n.image));
                    if counts.live_handle(n.image).is_none() {
                        self.tallies.view_refused.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    if old.map(Slot::key) != Some(n.key()) {
                        counts.inc(n);
                    }
                }
                shard.set(at, now, Some(view))
            }
        };
        if matches!(write, Write::Copy(_)) {
            if pengvin_probe::ON {
                shard.stats.copy_slots += 1;
            }
        } else {
            shard.stats.viewed(now.is_some());
        }
        store();
        self.bump_view_gen(s);
        shard.mark_written(at);
        shard.sure_of(at);
        drop(shard);
        if let Some(o) = old
            && o.image & HANDLE_IMAGE == 0
            && Some(o.key()) != now.map(Slot::key)
        {
            self.lock_count(image_shard_index(o.image))
                .dec(o, &mut None);
        }
        Some(heap.is_some_and(|heap| heap.visible))
    }

    fn publish_view_impl(
        &self,
        at: u64,
        va: u64,
        first: u32,
        image: u64,
        store: impl FnOnce(),
    ) -> Option<bool> {
        self.publish_slot(at, Slot::new(va, image, first), 0, store)
    }

    fn publish_slot(
        &self,
        at: u64,
        slot: Slot,
        view: VkImageView,
        store: impl FnOnce(),
    ) -> Option<bool> {
        self.store_one(at, Some(slot), Write::View(view), store)
    }

    fn rewrite_impl(
        &self,
        old: &HeldSlot,
        id: u64,
        now: Option<(Slot, VkImageView)>,
        mut store: impl FnMut() -> bool,
    ) -> bool {
        let at = old.at;
        let s = self.slot_shard(at);
        let mut shard = self.lock_slot(s);
        if shard.get(at).is_none_or(|slot| slot.image != id) || shard.view(at) != old.view {
            return false;
        }
        let _fast_guard = self.close_fast_writers(at);
        let mut replace = || {
            if peek_words(at)? != old.words {
                return Some(false);
            }
            store().then_some(true)
        };
        let wrote = match self.table_copy_hold.get() {
            Some(hold) => hold(at, &mut replace),
            None => replace(),
        };
        match wrote {
            Some(true) => {}
            Some(false) => return false,
            None => {
                shard.unsure_of(at);
                return false;
            }
        }
        let in_heap = shard.in_heap(at);
        let mut counts = Counts::default();
        let view = now.map_or(0, |(_, view)| view);
        shard.put(
            at,
            now.map(|(slot, _)| slot.placed(in_heap)),
            Some(view),
            &mut counts,
        );
        self.done(s, shard, at, at + SLOT, &mut counts);
        true
    }

    fn each_holder(&self, id: u64, mut f: impl FnMut(usize, &mut SlotShard)) {
        let index = handles::index_of(id);
        let mut asked = 0u64;
        loop {
            let ask = self.holder_shards.of(index) & !asked;
            if ask == 0 {
                return;
            }
            asked |= ask;
            for s in bits(ask) {
                let mut shard = self.lock_slot(s);
                f(s, &mut shard);
            }
        }
    }

    fn read_holders(&self, id: u64) -> (HeldSlots, bool) {
        let mut out = HeldSlots::new();
        let mut complete = true;
        self.each_holder(id, |_, shard| {
            for at in shard.holders_of(id) {
                match peek_words(at) {
                    Some(words) => out.push(HeldSlot {
                        at,
                        words,
                        view: shard.view(at),
                    }),
                    None => {
                        complete = false;
                        shard.unsure_of(at);
                    }
                }
            }
        });
        (out, complete)
    }

    fn zero_slots_impl(&self, ids: &FastSet<u64>, store: impl Fn(u64) -> bool) -> FastSet<u64> {
        let mut held = Vec::new();
        for s in 0..SHARDS {
            let shard = self.lock_slot(s);
            let rows = shard.rows.iter().flat_map(|row| {
                let slots = row.entries.iter().zip(0u64..);
                slots.filter_map(|(entry, i)| Some(((row.blk << 11) + i * SLOT, entry.slot?)))
            });
            held.extend(rows.chain(shard.loose.iter().map(|(&at, &slot)| (at, slot))).filter(|(_, slot)| ids.contains(&slot.image)));
        }
        with_rewrite_batch(|| {
            for &(at, slot) in &held {
                match peek_words(at).filter(|words| resolve(words).is_some_and(|now| now.image == slot.image)) {
                    Some(words) => _ = self.rewrite_impl(&HeldSlot { at, words, view: 0 }, slot.image, None, || store(at)),
                    None => self.lock_slot(self.slot_shard(at)).unsure_of(at),
                }
            }
        });
        let named = |id| self.with_counts(&[id], |groups, counts| groups[0].iter().any(|&id| counts.get(id).is_some_and(|e| e.slots != 0)));
        ids.iter().copied().filter(|&id| named(id)).collect()
    }

    fn copied_slot(&self, src: u64, words: &Tsharp) -> Option<(Slot, VkImageView)> {
        let slot = resolve_cached(words)?;
        if slot.image & HANDLE_IMAGE == 0 {
            return Some((slot, 0));
        }
        if keyed(src) {
            let view = self
                .blocks
                .block(slot_block(src))
                .and_then(|block| {
                    let entries = block.entries.load(Ordering::Acquire);
                    (!entries.is_null()).then(|| unsafe { &*entries.cast::<SlotRow>() })
                })
                .map_or(0, |row| row.read_view_for(slot_index(src), slot.image));
            return Some((slot, view));
        }
        let s = self.slot_shard(src);
        if self.slots[s].0.view_count.load(Ordering::Acquire) == 0 {
            return Some((slot, 0));
        }
        let view = self.slots[s]
            .0
            .views
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&src)
            .filter(|&&(image, _)| image == slot.image)
            .map_or(0, |&(_, view)| view);
        Some((slot, view))
    }

    fn copy_impl(&self, dst: u64, src: u64, bytes: usize) {
        if bytes == SLOT as usize && !cfg!(feature = "diagnostics") {
            let words = unsafe { (src as *const Tsharp).read_unaligned() };
            let copy = self.copied_slot(src, &words);
            let view = copy.map_or(0, |(_, view)| view);
            if self
                .store_one(
                    dst,
                    copy.map(|(slot, _)| slot),
                    Write::Copy(view),
                    || unsafe {
                        (dst as *mut Tsharp).write_unaligned(words);
                    },
                )
                .is_none()
            {
                self.written_resolved(dst, None, || unsafe {
                    (dst as *mut Tsharp).write_unaligned([0; 8]);
                });
            }
            return;
        }
        let n = bytes / SLOT as usize;
        if n == 0 {
            return;
        }
        let mut moved: SmallVec<[u8; 1024]> = SmallVec::from_elem(0, n * SLOT as usize);
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, moved.as_mut_ptr(), moved.len()) };
        let mut resolved: SmallVec<[Option<(Slot, VkImageView)>; 32]> = moved
            .chunks_exact(SLOT as usize)
            .map(|piece| resolve_cached(&words_of(piece)).map(|slot| (slot, 0)))
            .collect();
        let mut start = 0;
        while start < n {
            let from = src + start as u64 * SLOT;
            let end = (start + 64 - slot_index(from)).min(n);
            let copies = &mut resolved[start..end];
            start = end;
            if keyed(from) {
                let row = self.blocks.block(slot_block(from)).and_then(|block| {
                    let entries = block.entries.load(Ordering::Acquire);
                    (!entries.is_null()).then(|| unsafe { &*entries.cast::<SlotRow>() })
                });
                let Some(row) = row else {
                    continue;
                };
                if row.views.load(Ordering::Acquire).is_null() {
                    continue;
                }
                let base_idx = slot_index(from);
                for (i, copy) in copies.iter_mut().enumerate() {
                    let Some((slot, view)) = copy else { continue };
                    if slot.image & HANDLE_IMAGE == 0 {
                        continue;
                    }
                    *view = row.read_view_for(base_idx + i, slot.image);
                }
                continue;
            }
            let source = self.slot_shard(from);
            if self.slots[source].0.view_count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut held = None;
            for (i, copy) in copies.iter_mut().enumerate() {
                let Some((slot, view)) = copy else { continue };
                if slot.image & HANDLE_IMAGE == 0 {
                    continue;
                }
                let at = from + i as u64 * SLOT;
                let views = held.get_or_insert_with(|| {
                    self.slots[source]
                        .0
                        .views
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                });
                if let Some(&(image, v)) = views.get(&at)
                    && image == slot.image
                {
                    *view = v;
                }
            }
        }
        self.copy_resolved(dst, src, &mut moved, &resolved);
    }

    fn copy_resolved(
        &self,
        dst: u64,
        src: u64,
        moved: &mut [u8],
        resolved: &[Option<(Slot, VkImageView)>],
    ) {
        let mut dead: SmallVec<[(u64, u64, u64); 2]> = SmallVec::new();
        let mut k = 0;
        while k < resolved.len() {
            let from = dst + k as u64 * SLOT;
            let end = k
                + (k..resolved.len())
                    .take_while(|&j| slot_block(dst + j as u64 * SLOT) == slot_block(from))
                    .count();
            let to = dst + end as u64 * SLOT;
            let copies = &resolved[k..end];
            let bytes = &mut moved[k * SLOT as usize..end * SLOT as usize];
            if copies.iter().all(Option::is_none)
                && self
                    .try_store_non_image_range_fast(from, end - k, true, || unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), from as *mut u8, bytes.len());
                    })
                    .is_ok()
            {
                k = end;
                continue;
            }
            let s = self.slot_shard(from);
            let mut shard = self.lock_slot(s);
            let mut counts = Counts::default();
            let quiet = copies.iter().all(Option::is_none)
                && shard.unknown.is_empty()
                && keyed(from)
                && self.blocks.named(slot_block(from)) & span_bits(from, to - SLOT) == 0;
            if !quiet {
                debug_assert!(copies.len() <= 64);
                let all = shard.covers(from, to);
                let mut dead_mask = 0u64;
                let mut whole: SmallVec<[(u8, Slot, bool); 16]> = SmallVec::new();
                for (j, &copy) in copies.iter().enumerate() {
                    if let Some((slot, _)) = copy
                        && slot.image & HANDLE_IMAGE == 0
                    {
                        let at = from + j as u64 * SLOT;
                        let placed = slot.placed(all || shard.in_heap(at));
                        let same_key = shard.get(at).map(Slot::key) == Some(placed.key());
                        whole.push((j as u8, placed, same_key));
                    }
                }
                if !whole.is_empty() {
                    whole.sort_unstable_by_key(|(_, slot, _)| image_shard_index(slot.image));
                    for run in whole.chunk_by(|a, b| {
                        image_shard_index(a.1.image) == image_shard_index(b.1.image)
                    }) {
                        let mut guard = self.lock_count(image_shard_index(run[0].1.image));
                        for &(j, placed, same_key) in run {
                            if guard.live_handle(placed.image).is_none() {
                                dead_mask |= 1u64 << j;
                                self.tallies.view_refused.fetch_add(1, Ordering::Relaxed);
                                if cfg!(feature = "diagnostics") {
                                    shard.stats.copied_dead_whole += 1;
                                    if shard.stats.copied_dead_whole <= 16 {
                                        let at = from + j as u64 * SLOT;
                                        dead.push((
                                            at,
                                            src + (k + j as usize) as u64 * SLOT,
                                            placed.image,
                                        ));
                                    }
                                }
                            } else if !same_key {
                                guard.inc(placed);
                            }
                        }
                    }
                }
                for (j, &copy) in copies.iter().enumerate() {
                    let at = from + j as u64 * SLOT;
                    if (dead_mask >> j) & 1 != 0 {
                        bytes[j * SLOT as usize..(j + 1) * SLOT as usize].fill(0);
                        shard.put(at, None, Some(0), &mut counts);
                        continue;
                    }
                    let now = copy.map(|(slot, _)| slot.placed(all || shard.in_heap(at)));
                    if let Some(slot) = now
                        && slot.image & HANDLE_IMAGE == 0
                    {
                        shard.sure_of(at);
                        let old = shard.set(at, Some(slot), Some(0));
                        if let Some(o) = old
                            && o.image & HANDLE_IMAGE == 0
                            && o.key() != slot.key()
                        {
                            counts.decs.push(o);
                        }
                    } else {
                        shard.put(at, now, copy.map(|(_, view)| view), &mut counts);
                    }
                }
            }
            if pengvin_probe::ON {
                shard.stats.copy_slots += (end - k) as u64;
            }
            debug_assert!(counts.incs.is_empty());
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), from as *mut u8, bytes.len()) };
            self.done(s, shard, from, to, &mut counts);
            k = end;
        }
        static DEAD_LOGGED: AtomicU64 = AtomicU64::new(0);
        for (at, from, image) in dead {
            if DEAD_LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    dst = format_args!("{at:#x}"),
                    src = format_args!("{from:#x}"),
                    image = format_args!("{image:#x}"),
                    frame = crate::frame::current(),
                    "texture residency: a descriptor copy nulled a T# of a whole image already destroyed"
                );
            }
        }
    }

    fn reread(
        &self,
        addrs: &[u64],
        why: Why,
        reader: &mut Reader,
        mut cache: Option<&mut ResolveCache>,
    ) -> Option<u64> {
        let Reader {
            buf,
            blocks,
            slots,
            counts,
        } = reader;
        let mut fixed = 0;
        let mut rest = addrs;
        while let Some(&base) = rest.first() {
            let limit = base.saturating_add(PEEK_SLOTS as u64 * SLOT);
            let n = 1 + rest
                .windows(2)
                .take_while(|w| {
                    w[1].saturating_add(SLOT) <= limit
                        && (w[0] + SLOT == w[1] || w[0] >> 12 == w[1] >> 12)
                })
                .count();
            let (run, tail) = rest.split_at(n);
            rest = tail;
            blocks.clear();
            let mut from = 0;
            for group in run.chunk_by(|a, b| a >> 11 == b >> 11) {
                let s = self.slot_shard(group[0]);
                blocks.push((from, from + group.len(), s, self.view_gen(s)));
                from += group.len();
            }
            let bytes = (run[n - 1] - base + SLOT) as usize;
            if buf.len() < bytes {
                buf.resize(bytes, 0);
            }
            let read = crate::d3d12x::crumbs::peek(base, &mut buf[..bytes]);
            slots.clear();
            if read {
                if let Some(cache) = &mut cache {
                    cache.sync();
                }
                let indexed = heaps_hold_indexed();
                slots.extend(run.iter().map(|&at| {
                    let off = (at - base) as usize;
                    let words = words_of(&buf[off..off + SLOT as usize]);
                    match &mut cache {
                        Some(cache) => cache.lookup(&words, || indexed),
                        None => resolve(&words),
                    }
                }));
            } else {
                slots.resize(n, None);
            }
            let mut own = [0u8; SHARDS];
            for &(from, to, s, before) in blocks.iter() {
                let ats = &run[from..to];
                let (first, end) = (ats[0], ats[ats.len() - 1] + SLOT);
                let mut shard = self.lock_slot(s);
                if let Why::Scan(topology) = why
                    && self.topology.load(Ordering::Acquire) != topology
                {
                    return None;
                }
                let mut check_gen = before.wrapping_add(u64::from(own[s]));
                if !read || self.view_gen(s) != check_gen {
                    check_gen = self.view_gen(s);
                    let mut local = [0u8; 2048 + SLOT as usize];
                    let bytes = &mut local[..(end - first) as usize];
                    if crate::d3d12x::crumbs::peek(first, bytes) {
                        for (k, &at) in ats.iter().enumerate() {
                            let off = (at - first) as usize;
                            slots[from + k] = resolve(&words_of(&bytes[off..off + SLOT as usize]));
                        }
                    } else if matches!(why, Why::Scan(_)) {
                        self.owed.span(first, end);
                        continue;
                    } else {
                        let mut wrote_image = false;
                        for &at in ats {
                            if let Some(words) = peek_words(at) {
                                let next =
                                    resolve(&words).map(|slot| slot.placed(shard.in_heap(at)));
                                wrote_image |= next.is_some();
                                shard.put(at, next, None, counts);
                            } else {
                                shard.unreadable(at, counts);
                            }
                            if why == Why::Free {
                                shard.mark_written(at);
                            }
                        }
                        if wrote_image {
                            if *ASYMMETRIC {
                                let _ = pengvin_linux::sys::process_barrier();
                            }
                            if self.view_gen(s) != check_gen {
                                for &at in ats {
                                    if let Some(words) = peek_words(at) {
                                        let next = resolve(&words)
                                            .map(|slot| slot.placed(shard.in_heap(at)));
                                        shard.put(at, next, None, counts);
                                    }
                                }
                            }
                        }
                        self.tally(&mut counts.incs, true);
                        self.bump_view_gen(s);
                        own[s] += 1;
                        continue;
                    }
                }
                let now = &slots[from..to];
                let known = shard.unknown.is_empty();
                let direct = known && ats.iter().all(|&at| keyed(at));
                let block = self.blocks.block(slot_block(first));
                if why != Why::Free && direct && now.iter().all(Option::is_none) {
                    let named = block.map_or(0, IndexBlock::named);
                    if named & span_bits(first, end - 1) == 0 {
                        continue;
                    }
                }
                let all = shard.covers(first, end);
                let mut wrote_image = false;
                for (&at, &slot) in ats.iter().zip(now) {
                    let unknown = matches!(why, Why::Scan(_)) && shard.unknown.contains(&at);
                    let next = slot.map(|slot| slot.placed(all || shard.in_heap(at)));
                    wrote_image |= next.is_some();
                    let old = shard.put(at, next, None, counts);
                    fixed += u64::from(old.map(|o| o.image) != next.map(|n| n.image));
                    if why == Why::Free || (matches!(why, Why::Scan(_)) && (old != next || unknown))
                    {
                        shard.mark_written(at);
                    }
                }
                if wrote_image {
                    if *ASYMMETRIC {
                        let _ = pengvin_linux::sys::process_barrier();
                    }
                    if self.view_gen(s) != check_gen {
                        for &at in ats {
                            if let Some(words) = peek_words(at) {
                                let next = resolve(&words)
                                    .map(|slot| slot.placed(all || shard.in_heap(at)));
                                shard.put(at, next, None, counts);
                            }
                        }
                    }
                }
                self.tally(&mut counts.incs, true);
                self.bump_view_gen(s);
                own[s] += 1;
            }
        }
        Some(fixed)
    }

    fn title_freed_impl(&self, at: u64) {
        if pengvin_probe::ON {
            self.lock_slot(self.slot_shard(at)).stats.title_frees += 1;
        }
        let mut reader = Reader::default();
        self.reread(&[at], Why::Free, &mut reader, None);
        self.tally(&mut reader.counts.decs, false);
    }

    fn table_copied_impl(
        &self,
        copies: &[(u64, Tsharp)],
        plain: &[u64],
        lost: u64,
        next: u64,
        prev_epoch: u64,
        stragglers: &[u64],
    ) -> usize {
        let started = pengvin_probe::ON.then(Instant::now);
        if lost != 0 {
            self.tallies.table_lost.fetch_add(lost, Ordering::Relaxed);
            self.owed.whole();
            wake();
        }
        let reread = if copies.is_empty() && plain.is_empty() && stragglers.is_empty() {
            0
        } else {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.drain(copies, plain, prev_epoch, stragglers, &mut scratch)
        };
        self.drained.store(next, Ordering::Release);
        if let Some(started) = started {
            let t = &self.tallies;
            t.table_copies
                .fetch_add((copies.len() + plain.len()) as u64, Ordering::Relaxed);
            t.table_reread.fetch_add(reread as u64, Ordering::Relaxed);
            t.drains.fetch_add(1, Ordering::Relaxed);
            t.drain_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        reread
    }

    fn drain(
        &self,
        copies: &[(u64, Tsharp)],
        plain: &[u64],
        prev_epoch: u64,
        stragglers: &[u64],
        scratch: &mut DrainScratch,
    ) -> usize {
        scratch.again.clear();
        if prev_epoch == 0 {
            scratch.again.extend(
                copies
                    .iter()
                    .map(|copy| copy.0)
                    .chain(plain.iter().copied())
                    .chain(stragglers.iter().copied()),
            );
        } else {
            self.apply_copies(copies, plain, prev_epoch, stragglers, scratch);
        }
        let DrainScratch {
            again,
            reader,
            cache,
            ..
        } = scratch;
        again.sort_unstable();
        again.dedup();
        self.reread(again.as_slice(), Why::Drain, reader, Some(cache));
        self.tally(&mut reader.counts.decs, false);
        scratch.changes.decs.flush(self, false);
        again.len()
    }

    fn apply_copies(
        &self,
        copies: &[(u64, Tsharp)],
        plain: &[u64],
        prev_epoch: u64,
        stragglers: &[u64],
        scratch: &mut DrainScratch,
    ) {
        let DrainScratch {
            blocks,
            slot_pool,
            block_index,
            again,
            changes,
            cache,
            ..
        } = scratch;
        block_index.clear();
        slot_pool.reset();
        cache.sync();
        let indexed = heaps_hold_indexed();
        let mut opened = |blocks: &mut Buckets<BlockWrites>, at: u64| {
            let (blk, s) = (slot_block(at), self.slot_shard(at));
            let index = *block_index.entry(blk).or_insert_with(|| {
                if let Some(block) = self.blocks.block(blk) {
                    ahead(block);
                }
                blocks.push(s, BlockWrites::new(blk))
            });
            (s, index)
        };
        let (mut blk, mut place) = (u64::MAX, (0, 0));
        let mut last_words: Option<Tsharp> = None;
        let mut last_slot: Option<Slot> = None;
        let mut hashed = [(0u64, 0usize); TOGETHER];
        for together in copies.chunks(TOGETHER) {
            for (h, (_, words)) in hashed.iter_mut().zip(together) {
                if crate::d3d12x::descriptors::held_by(words, || indexed).is_image() {
                    *h = cache.ahead_hashed(words);
                } else {
                    *h = (0, usize::MAX);
                }
            }
            for ((at, words), &(hash, idx)) in together.iter().zip(&hashed) {
                if !keyed(*at) {
                    again.push(*at);
                    continue;
                }
                if slot_block(*at) != blk {
                    blk = slot_block(*at);
                    place = opened(blocks, *at);
                }
                let resolved = if idx == usize::MAX {
                    None
                } else if last_words.as_ref() == Some(words) {
                    last_slot
                } else {
                    let s = cache.lookup_hashed(words, hash, idx);
                    last_words = Some(*words);
                    last_slot = s;
                    s
                };
                blocks.shards[place.0][place.1].record(*at, resolved, slot_pool);
            }
        }
        for run in plain.chunk_by(|a, b| slot_block(*a) == slot_block(*b)) {
            let (mut mask, mut off) = (0, 0);
            for &at in run {
                mask |= slot_bit(at);
                off |= at & (SLOT - 1);
            }
            if off != 0 || slot_block(run[0]) >= INDEX_BLOCKS {
                again.extend_from_slice(run);
                continue;
            }
            let (s, index) = opened(blocks, run[0]);
            blocks.shards[s][index].plain(mask);
        }
        for &dst in stragglers {
            match block_index.get(&slot_block(dst)) {
                Some(&i) if keyed(dst) => {
                    blocks.shards[self.slot_shard(dst)][i].retry |= slot_bit(dst)
                }
                _ => again.push(dst),
            }
        }
        self.drain_fast_spills();
        let unknown_empty = self.unknown.load(Ordering::Acquire) == 0;
        for writes in bits(blocks.used).flat_map(|s| &blocks.shards[s]) {
            let Some(block) = self.blocks.block(writes.blk) else {
                continue;
            };
            let entries = block.entries.load(Ordering::Relaxed);
            if entries.is_null() {
                continue;
            }
            let touched = writes.images | writes.seen & block.named();
            let lines = (touched | touched >> 1) & 0x5555_5555_5555_5555;
            bits(lines).for_each(|i| ahead(entries.wrapping_add(i)));
        }
        let mut active_blocks: SmallVec<[(usize, Option<&IndexBlock>); 16]> = SmallVec::new();
        let mut newly_named_blocks: SmallVec<[(u64, u64); 32]> = SmallVec::new();
        for s in bits(std::mem::take(&mut blocks.used)) {
            let list = &mut blocks.shards[s];
            active_blocks.clear();
            for (idx, writes) in list.iter().enumerate() {
                let block = self.blocks.block(writes.blk);
                if unknown_empty
                    && writes.images == 0
                    && writes.retry == 0
                    && block.map_or(0, IndexBlock::named) & writes.seen == 0
                {
                    continue;
                }
                active_blocks.push((idx, block));
            }
            for run in active_blocks.chunks(2) {
                let mut shard = self.lock_slot(s);
                let mut changed = false;
                let shard_known = shard.unknown.is_empty();
                for &(idx, block) in run {
                    let writes = &list[idx];
                    let block = block.or_else(|| self.blocks.block(writes.blk));
                    let base = writes.blk << 11;
                    let redo = writes.retry | (writes.seen & shard.raced(block, prev_epoch));
                    if redo != 0 {
                        again.extend(bits(redo).map(|i| base + i as u64 * SLOT));
                    }
                    let apply = writes.seen & !redo;
                    let named = block.map_or(0, IndexBlock::named);
                    let active =
                        apply & (writes.images | named | if shard_known { 0 } else { u64::MAX });
                    if active == 0 {
                        continue;
                    }
                    let writes_images = writes.images & active;
                    let all = shard.covers(
                        base + u64::from(active.trailing_zeros()) * SLOT,
                        base + u64::from(64 - active.leading_zeros()) * SLOT,
                    );
                    let (block_ref, row) = if writes_images != 0 {
                        let b = block.unwrap_or_else(|| self.blocks.block_made(writes.blk));
                        let r = b.row_made(&mut shard.rows, writes.blk);
                        (b, r)
                    } else if let Some(b) = block
                        && let Some(&r) = b.row.get()
                    {
                        (b, r as usize)
                    } else {
                        for i in bits(active) {
                            shard.sure_of(base + i as u64 * SLOT);
                        }
                        continue;
                    };
                    let pool_slots = (writes.pool_idx != u32::MAX)
                        .then(|| &slot_pool.blocks[writes.pool_idx as usize]);
                    let mut new_named = named;
                    let mut newly_named = 0u64;
                    let node_base = (row as u32) << 6;
                    if let Some(slots) = pool_slots {
                        for i in bits(writes_images) {
                            if slots[i].image & HANDLE_IMAGE != 0 {
                                ahead(shard.holders.line(slots[i].image));
                            }
                        }
                    }
                    for i in bits(active & named) {
                        let entry = &shard.rows[row].entries[i];
                        for node in [entry.prev, entry.next] {
                            if node != NONE_NODE {
                                ahead(&shard.rows[(node >> 6) as usize].entries[(node & 63) as usize]);
                            }
                        }
                    }
                    for i in bits(active) {
                        let at = base + i as u64 * SLOT;
                        if !shard_known {
                            shard.sure_of(at);
                        }
                        let bit = 1u64 << i;
                        let now = if writes.images & bit != 0 {
                            Some(pool_slots.unwrap()[i].placed(all || shard.in_heap(at)))
                        } else {
                            None
                        };
                        let old = shard.rows[row].entries[i].slot;
                        if old.map(Slot::same_fields) == now.map(Slot::same_fields) {
                            continue;
                        }
                        let stored = SlotShard::with_tracked_view(old, now, None);
                        shard.rows[row].entries[i].slot = stored;
                        if stored.is_some() {
                            if new_named & bit == 0 {
                                newly_named |= bit;
                            }
                            new_named |= bit;
                        } else {
                            new_named &= !bit;
                        }
                        shard.track(at, Some(node_base | (i as u32)), old, stored, None);
                        changes.changed(old, stored);
                        changed = true;
                    }
                    if new_named != named {
                        block_ref.named.store(new_named, Ordering::Release);
                    }
                    if newly_named != 0 {
                        newly_named_blocks.push((writes.blk, newly_named));
                    }
                }
                changes.incs.flush(self, true);
                if changed {
                    self.bump_view_gen(s);
                }
            }
            list.clear();
        }
        if !newly_named_blocks.is_empty() {
            if *ASYMMETRIC {
                let _ = pengvin_linux::sys::process_barrier();
            }
            self.drain_fast_spills();
            for &(blk, newly_named) in &newly_named_blocks {
                if let Some(block) = self.blocks.block(blk) {
                    let late = block.spill.load(Ordering::Acquire) & newly_named;
                    if late != 0 {
                        let base = blk << 11;
                        again.extend(bits(late).map(|i| base + i as u64 * SLOT));
                    }
                }
            }
        }
    }

    fn rescan_impl(&self) -> bool {
        let started = Instant::now();
        drain_tables();
        let (through, owing, topology, ranges) = self.with_meta(|m| {
            let (through, owing) = self.owed.take();
            let ranges = owing
                .as_ref()
                .map_or_else(Vec::new, |owing| owed_ranges(&m.heaps, owing));
            (
                through,
                owing,
                self.topology.load(Ordering::Acquire),
                ranges,
            )
        });
        let mut reader = Reader::default();
        let fixed = self.scan(&ranges, topology, &mut reader);
        if fixed.is_none()
            && let Some(owing) = owing
        {
            self.owed.again(owing);
        }
        let mut pending = Vec::new();
        for s in 0..SHARDS {
            pending.extend(self.lock_slot(s).unknown.iter().copied());
        }
        pending.sort_unstable();
        self.reread(&pending, Why::Free, &mut reader, None);
        self.tally(&mut reader.counts.decs, false);
        self.owed.settle(through);
        let us = started.elapsed().as_micros() as u64;
        let fixed = fixed.unwrap_or(0);
        self.with_meta(|m| {
            m.res.rescans += 1;
            m.res.rescan_us_max = m.res.rescan_us_max.max(us);
            m.res.rescan_fixed += fixed;
        });
        let sure = self.sure();
        let kib = ranges.iter().map(|r| r.1 - r.0).sum::<u64>() >> 10;
        tracing::debug!(us, fixed, sure, kib, "slot map: heap reconciliation");
        sure
    }

    fn scan(&self, ranges: &[(u64, u64)], topology: u64, reader: &mut Reader) -> Option<u64> {
        let mut cache = ResolveCache::default();
        let mut addrs = Vec::with_capacity(PEEK_SLOTS);
        let mut fixed = 0;
        for &(from, end) in ranges {
            for at in (from..end).step_by(PEEK_SLOTS * SLOT as usize) {
                addrs.clear();
                addrs.extend((at..end.min(at + PEEK_SLOTS as u64 * SLOT)).step_by(SLOT as usize));
                let got = self.reread(&addrs, Why::Scan(topology), reader, Some(&mut cache));
                self.tally(&mut reader.counts.decs, false);
                fixed += got?;
            }
        }
        Some(fixed)
    }

    fn retopologize(&self, m: &Meta, start: u64, end: u64, made: bool) {
        self.topology.fetch_add(1, Ordering::Release);
        let heaps = Arc::new(
            m.heaps
                .iter()
                .map(|(&at, &heap)| (at, heap))
                .collect::<Vec<_>>(),
        );
        let mut owned = vec![Vec::new(); SHARDS];
        for blk in slot_block(start)..=slot_block(end - 1) {
            if blk < INDEX_BLOCKS {
                owned[self.slot_shard(blk << 11)].push(blk);
            }
        }
        for (s, blocks) in owned.into_iter().enumerate() {
            let mut shard = self.lock_slot(s);
            shard.heaps = Arc::clone(&heaps);
            shard.written_all = DRAIN_EPOCH.load(Ordering::SeqCst);
            self.bump_view_gen(s);
            if !made {
                shard.forget_unknown(start, end);
            }
            if shard.records == 0 {
                continue;
            }
            let within = |at: &u64| (start..end).contains(at);
            let mut ats: Vec<u64> = shard.loose.keys().copied().filter(within).collect();
            for blk in blocks {
                let named = self.blocks.named(blk);
                ats.extend(
                    bits(named)
                        .map(|i| (blk << 11) + i as u64 * SLOT)
                        .filter(within),
                );
            }
            let mut counts = Counts::default();
            for at in ats {
                let Some(old) = shard.get(at).filter(|old| old.outside == made) else {
                    continue;
                };
                let now = made.then_some(Slot {
                    outside: false,
                    ..old
                });
                shard.set(at, now, None);
                counts.changed(Some(old), now);
            }
            self.tally(&mut counts.incs, true);
            self.tally(&mut counts.decs, false);
        }
    }

    fn heap_made_impl(&self, start: u64, heap: Heap) {
        self.with_meta(|m| {
            m.heaps.insert(start, heap);
            if heap.placed {
                self.owed.span(start, start + heap.bytes);
            }
            self.retopologize(m, start, start + heap.bytes, true);
        });
    }

    fn heap_gone_impl(&self, start: u64) {
        self.with_meta(|m| {
            if let Some(heap) = m.heaps.remove(&start) {
                self.retopologize(m, start, start + heap.bytes, false);
            }
        });
    }

    fn image_id_impl(&self, handle: u64) -> u64 {
        let live = self.handles[handle_shard_index(handle)].0.read();
        live.unwrap_or_else(|e| e.into_inner())
            .get(&handle)
            .copied()
            .unwrap_or_default()
    }

    fn image_born_impl(&self, handle: u64) -> u64 {
        let shard = &self.handles[handle_shard_index(handle)].0;
        let mut live = shard.write().unwrap_or_else(|e| e.into_inner());
        let id = self.next_id.fetch_add(1, Ordering::Relaxed).checked_add(1);
        let id = id.expect("image identity exhausted");
        let before = live.insert(handle, id);
        {
            let mut counts = self.lock_count(image_shard_index(id));
            let e = counts.entries.entry(id).or_default();
            e.handle = handle;
            e.current = true;
            e.destroyed = false;
        }
        if let Some(old) = before {
            let mut counts = self.lock_count(image_shard_index(old));
            if let Some(e) = counts.entries.get_mut(&old) {
                e.current = false;
                if e.is_empty() {
                    counts.entries.remove(&old);
                }
            }
        }
        id
    }

    fn gone_impl(&self, images: &[u64]) {
        let now = Instant::now();
        let gone: Vec<_> = images
            .iter()
            .map(|&handle| {
                let id = self.image_id_impl(handle);
                self.lock_count(image_shard_index(id))
                    .entries
                    .entry(id)
                    .or_default()
                    .destroyed = true;
                (now, id, handle)
            })
            .collect();
        self.with_meta(|m| m.gone.extend(gone));
    }

    fn forget_gone_impl(&self) {
        let now = Instant::now();
        loop {
            let batch: Vec<(u64, u64)> = self.with_meta(|m| {
                let mut out = Vec::new();
                while out.len() < LOOKUPS
                    && let Some(&(at, id, handle)) = m.gone.front()
                    && now.duration_since(at) >= KEPT_GONE
                {
                    m.gone.pop_front();
                    m.leave_group(id);
                    out.push((id, handle));
                }
                if m.alias_of.is_empty() {
                    self.has_aliases.store(false, Ordering::Release);
                }
                out
            });
            if batch.is_empty() {
                return;
            }
            for &(id, handle) in &batch {
                if handle != 0 {
                    let shard = &self.handles[handle_shard_index(handle)].0;
                    let mut live = shard.write().unwrap_or_else(|e| e.into_inner());
                    if live.get(&handle) == Some(&id) {
                        live.remove(&handle);
                    }
                }
                let mut counts = self.lock_count(image_shard_index(id));
                if let Some(e) = counts.entries.get_mut(&id) {
                    e.current = false;
                    e.destroyed = false;
                    e.fell = None;
                    e.handle = 0;
                    if e.is_empty() {
                        counts.entries.remove(&id);
                    }
                }
            }
            let ids: Vec<u64> = batch.iter().map(|&(id, _)| id).collect();
            crate::d3d12x::release_slots::forget(&ids);
        }
    }

    fn take_zeroed_impl(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for s in 0..SHARDS {
            let mut counts = self.lock_count(s);
            let zeroed = std::mem::take(&mut counts.zeroed);
            out.extend(zeroed.into_iter().filter_map(|(va, id)| {
                counts
                    .entries
                    .get(&id)
                    .filter(|e| e.current)
                    .map(|e| (va, e.handle))
            }));
        }
        out
    }

    fn queue_zeroed_impl(&self, images: Vec<(u64, u64)>) {
        let mut ids: Vec<(usize, u64, u64)> = images
            .into_iter()
            .map(|(va, handle)| {
                let id = self.image_id_impl(handle);
                (image_shard_index(id), va, id)
            })
            .collect();
        ids.sort_unstable_by_key(|id| id.0);
        for run in ids.chunk_by(|a, b| a.0 == b.0) {
            let mut counts = self.lock_count(run[0].0);
            counts
                .zeroed
                .extend(run.iter().map(|&(_, va, id)| (va, id)));
        }
    }

    fn named_of_impl(&self, images: &[u64]) -> Vec<(u32, bool, Option<u32>)> {
        let mut ids: Vec<(usize, u64, usize)> = images
            .iter()
            .enumerate()
            .filter_map(|(i, &handle)| {
                let id = self.image_id_impl(handle);
                (id != 0).then(|| (image_shard_index(id), id, i))
            })
            .collect();
        ids.sort_unstable_by_key(|id| id.0);
        let mut out = vec![(0, false, None); images.len()];
        for run in ids.chunk_by(|a, b| a.0 == b.0) {
            let counts = self.lock_count(run[0].0);
            for &(_, id, i) in run {
                if let Some(e) = counts.entries.get(&id) {
                    out[i] = e.named();
                }
            }
        }
        out
    }

    fn destroyed_any_impl(&self, image: u64, why: &str) -> (u32, u64) {
        let id = self.image_id_impl(image);
        let n = self
            .lock_count(image_shard_index(id))
            .entries
            .get(&id)
            .map_or(0, |e| e.slots);
        if n == 0 {
            return (0, 0);
        }
        let total = self.with_meta(|m| {
            m.res.destroyed_named_any += 1;
            *m.named_why.entry(why.to_owned()).or_default() += 1;
            m.res.destroyed_named_any
        });
        (n, total)
    }

    fn shared_descriptor_impl(&self, a: u64, b: u64) {
        if a == b {
            return;
        }
        self.with_meta(|m| {
            let live = |id| {
                self.lock_count(image_shard_index(id))
                    .live_handle(id)
                    .is_some()
            };
            if !live(a) || !live(b) {
                return;
            }
            let mut x = m.alias_of.get(&a).copied().unwrap_or(a);
            let mut y = m.alias_of.get(&b).copied().unwrap_or(b);
            if x == y {
                return;
            }
            if m.members.get(&x).map_or(1, HashSet::len) < m.members.get(&y).map_or(1, HashSet::len)
            {
                std::mem::swap(&mut x, &mut y);
            }
            let joined = m.members.remove(&y).unwrap_or_else(|| HashSet::from([y]));
            let group = m.members.entry(x).or_insert_with(|| HashSet::from([x]));
            m.alias_of.insert(x, x);
            for member in joined {
                m.alias_of.insert(member, x);
                group.insert(member);
            }
            let all: Vec<u64> = group.iter().copied().collect();
            self.has_aliases.store(true, Ordering::Release);
            self.tell_watched(all);
        });
    }

    fn tell_watched(&self, images: impl IntoIterator<Item = u64>) {
        for id in images {
            let mut counts = self.lock_count(image_shard_index(id));
            let Some(e) = counts.entries.get_mut(&id).filter(|e| e.watch != 0) else {
                continue;
            };
            e.watch = 0;
            let told = (e.watch_va, e.handle, 0);
            counts.lowered.push(told);
            self.floor_lowered.store(true, Ordering::Release);
        }
    }

    fn watch_floor_impl(&self, handle: u64, va: u64) -> Option<u32> {
        let id = self.image_id_impl(handle);
        if id == 0 {
            return None;
        }
        self.watch_image(id, va, || self.caught_up())
    }

    fn watch_image(&self, id: u64, va: u64, caught_up: impl Fn() -> bool) -> Option<u32> {
        let aliased = || {
            self.has_aliases.load(Ordering::Acquire)
                && self.with_meta(|m| m.alias_of.contains_key(&id))
        };
        if aliased() {
            return None;
        }
        let floor = {
            let mut counts = self.lock_count(image_shard_index(id));
            if counts.live_handle(id).is_none() || !caught_up() {
                return None;
            }
            let e = counts.entries.get_mut(&id)?;
            e.watch = e.finest().unwrap_or(u32::MAX);
            e.watch_va = va;
            e.watch
        };
        (!aliased()).then_some(floor)
    }

    fn take_lowered_impl(&self) -> Vec<(u64, u64, u32)> {
        if !self.floor_lowered.swap(false, Ordering::AcqRel) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for s in 0..SHARDS {
            out.append(&mut self.lock_count(s).lowered);
        }
        out
    }

    fn lock_counts(&self, ids: impl Iterator<Item = u64>) -> LockedCounts<'_> {
        let mut shards: SmallVec<[usize; 4]> = ids.map(image_shard_index).collect();
        shards.sort_unstable();
        shards.dedup();
        let guards = shards.iter().map(|&s| self.lock_count(s)).collect();
        LockedCounts { shards, guards }
    }

    fn with_counts<R>(
        &self,
        ids: &[u64],
        f: impl FnOnce(&[Group], &mut LockedCounts<'_>) -> R,
    ) -> R {
        let run = |groups: Vec<Group>| {
            f(
                &groups,
                &mut self.lock_counts(groups.iter().flatten().copied()),
            )
        };
        if self.has_aliases.load(Ordering::Acquire) {
            self.with_meta(|m| run(ids.iter().map(|&id| m.group(id)).collect()))
        } else {
            run(ids.iter().map(|&id| -> Group { smallvec![id] }).collect())
        }
    }

    fn trim_floor_impl(&self, handle: u64) -> Option<u32> {
        let id = self.image_id_impl(handle);
        if id == 0 {
            return None;
        }
        self.with_counts(&[id], |groups, counts| {
            if !counts.get(id).is_some_and(ImageEntry::live) || !self.caught_up() {
                return None;
            }
            let group = &groups[0];
            let finest = group
                .iter()
                .filter_map(|&member| counts.get(member)?.finest())
                .min();
            Some(match finest {
                Some(_) if group.len() > 1 => 0,
                finest => finest.unwrap_or(u32::MAX),
            })
        })
    }

    fn verdict(
        &self,
        id: u64,
        group: &[u64],
        counts: &LockedCounts<'_>,
        (seq_then, seq_now): (u64, u64),
        now: Instant,
        caught_up: bool,
    ) -> Verdict {
        let entries = || group.iter().filter_map(|&member| counts.get(member));
        if id == 0 || !counts.get(id).is_some_and(|e| e.current) || !self.sure() {
            Verdict::Unsure
        } else if entries().any(|e| e.slots != 0) {
            Verdict::Named
        } else if seq_now != seq_then
            || entries()
                .filter_map(|e| e.fell)
                .max()
                .is_some_and(|since| now.duration_since(since) < GRACE)
        {
            Verdict::Recent
        } else if !caught_up {
            Verdict::Behind
        } else {
            Verdict::Go
        }
    }

    fn claim_all_impl(&self, images: &[u64], seq_then: u64, seq_now: u64) -> Verdict {
        self.claim_all_with(images, seq_then, seq_now, self.caught_up())
    }

    fn claim_all_with(
        &self,
        images: &[u64],
        seq_then: u64,
        seq_now: u64,
        caught_up: bool,
    ) -> Verdict {
        if images.is_empty() {
            return Verdict::Go;
        }
        let now = Instant::now();
        let ids: SmallVec<[u64; 4]> = images
            .iter()
            .map(|&handle| self.image_id_impl(handle))
            .collect();
        let verdict = self.with_counts(&ids, |groups, counts| {
            let verdict = ids
                .iter()
                .zip(groups)
                .map(|(&id, group)| {
                    self.verdict(id, group, counts, (seq_then, seq_now), now, caught_up)
                })
                .find(|&verdict| verdict != Verdict::Go)
                .unwrap_or(Verdict::Go);
            if verdict == Verdict::Go {
                for &id in &ids {
                    let e = counts.entry(id);
                    e.destroyed = true;
                    e.fell = None;
                }
            }
            verdict
        });
        if verdict != Verdict::Go {
            self.tallies.claims[verdict as usize].fetch_add(1, Ordering::Relaxed);
        }
        verdict
    }

    fn totals(&self) -> (ShardStats, usize, usize) {
        let mut stats = ShardStats::default();
        let (mut records, mut outside) = (0, 0);
        for s in 0..SHARDS {
            let shard = self.lock_slot(s);
            stats.add(shard.stats);
            records += shard.records;
            outside += shard.outside;
        }
        let hi = self
            .fast_writers_hi
            .load(Ordering::Acquire)
            .min(MAX_FAST_WRITERS);
        for slot in &self.fast_slots[..hi] {
            stats.view_writes += slot.fast_view_writes.load(Ordering::Relaxed);
            stats.copy_slots += slot.fast_copy_slots.load(Ordering::Relaxed);
        }
        (stats, records - outside, outside)
    }

    fn holders_total(&self) -> (usize, usize) {
        let mut ids: FastSet<u64> = FastSet::default();
        let mut slots = 0;
        for s in 0..SHARDS {
            let shard = self.lock_slot(s);
            ids.extend(shard.holders.iter().map(|(handle, _)| handle));
            ids.extend(shard.loose_holders.keys().copied());
            for (_, head) in shard.holders.iter() {
                let mut cur = head;
                while cur != NONE_NODE {
                    slots += 1;
                    cur = shard.rows[(cur >> 6) as usize].entries[(cur & 63) as usize].next;
                }
            }
            slots += shard.loose_holders.values().map(SmallVec::len).sum::<usize>();
        }
        (ids.len(), slots)
    }
}

/// A view call of ours stores `words` at `handle`; `store` does the store, under the shard's lock.
/// Refused (false, nothing stored) when `words` name an image already let go ([`claim_all`]): the
/// caller makes the view again.
pub(crate) fn written(handle: u64, words: &Tsharp, store: impl FnOnce()) -> bool {
    map().written_impl(handle, words, store)
}

pub(crate) fn written_non_image(handle: u64, store: impl FnOnce()) -> bool {
    map().written_resolved(handle, None, store)
}

/// Stores at `at` words the map follows under no image (a streamed texture handle's set-0 index, NV06 g): what the map recorded there goes with its image's count, and the words are not resolved, since a Store view may have held the same index.
pub(crate) fn cleared(at: u64, store: impl FnOnce()) {
    map().written_resolved(at, None, store);
}

pub(crate) fn publish_view(
    handle: u64,
    va: u64,
    first: u32,
    image: u64,
    store: impl FnOnce(),
) -> Option<bool> {
    map().publish_view_impl(handle, va, first, image, store)
}

pub(crate) fn handle_image(handle: u64) -> u64 {
    debug_assert!(handles::is_handle(handle));
    handle
}

/// The title can copy the words without telling us the view. Keep the handle as
/// the image key for those copies, and the exact view for the slot we write here.
pub(crate) fn publish_handle_view(
    at: u64,
    slot: HandleSlot,
    handle: u64,
    store: impl FnOnce(),
) -> bool {
    map()
        .publish_slot(at, slot.record(handle), slot.view, store)
        .expect("handle image publish is not gated on CountShard")
}

/// Under the shard lock check both the words and the view we read. The title
/// can have copied a different view there since. A refused store marks it unknown.
pub(crate) fn rewrite_handle_slot(
    old: &HeldSlot,
    now: Option<HandleSlot>,
    handle: u64,
    store: impl FnMut() -> bool,
) -> bool {
    let now = now.map(|slot| (slot.record(handle), slot.view));
    map().rewrite_impl(old, handle_image(handle), now, store)
}

pub(crate) fn read_holders(handle: u64) -> (HeldSlots, bool) {
    map().read_holders(handle_image(handle))
}

pub(crate) fn copy(dst: u64, src: u64, bytes: usize) {
    map().copy_impl(dst, src, bytes);
}

pub(crate) fn take_zeroed() -> Vec<(u64, u64)> {
    map().take_zeroed_impl()
}

pub(crate) fn queue_zeroed(images: Vec<(u64, u64)>) {
    map().queue_zeroed_impl(images);
}

pub(crate) fn counts_of(images: &[u64]) -> Vec<u32> {
    named_of(images).into_iter().map(|named| named.0).collect()
}

pub(crate) fn named_of(images: &[u64]) -> Vec<(u32, bool, Option<u32>)> {
    map().named_of_impl(images)
}

pub(crate) fn shared_descriptor(a: u64, b: u64) {
    if a != b {
        map().shared_descriptor_impl(a, b);
    }
}

pub(crate) fn trim_floor(handle: u64) -> Option<u32> {
    map().trim_floor_impl(handle)
}

/// The floor and the watch are set under one hold of the image's counts, so no slot is counted between the two. `None` when the image is not tracked, table writes are not all applied, a holder is not known, or it shares a descriptor.
pub(crate) fn watch_floor(handle: u64, va: u64) -> Option<u32> {
    map().watch_floor_impl(handle, va)
}

pub(crate) fn take_lowered() -> Vec<(u64, u64, u32)> {
    map().take_lowered_impl()
}

pub(crate) fn wake() {
    if let Some(t) = LOOKS.get() {
        t.unpark();
    }
}

pub(crate) fn claim_all(images: &[u64], seq_then: u64, seq_now: u64) -> Verdict {
    map().claim_all_impl(images, seq_then, seq_now)
}

pub(crate) fn zero_slots(ids: FastSet<u64>) -> FastSet<u64> {
    drain_tables();
    let left = map().zero_slots_impl(&ids, |at| {
        // SAFETY: a slot the title named in a view call or copy; a page it made read-only since refuses the store.
        let stored = unsafe { pengvin_linux::title::write_unchecked(at as usize, &[0; SLOT as usize]) }.is_ok();
        if stored {
            crate::d3d12x::bindless_split::mark_dirty_slot(at);
        }
        stored
    });
    if map().caught_up() { left } else { ids }
}

pub(crate) fn title_freed(at: u64) {
    crate::d3d12x::bindless_split::mark_dirty_slot(at);
    map().title_freed_impl(at);
}

pub(crate) fn destroyed_any(image: u64, why: &str) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    let (n, total) = map().destroyed_any_impl(image, why);
    if n != 0 && total <= 16 {
        tracing::warn!(
            image = format_args!("{image:#x}"),
            slots = n,
            why,
            "texture residency: an image a slot names is taken out"
        );
    }
}

pub(crate) fn gone(images: &[u64]) {
    map().gone_impl(images);
}

pub(crate) fn image_born(image: u64) {
    map().image_born_impl(image);
}

pub(crate) fn image_id(handle: u64) -> u64 {
    map().image_id_impl(handle)
}

pub(crate) fn live_image(id: u64) -> Option<u64> {
    map().lock_count(image_shard_index(id)).live_handle(id)
}

pub(crate) fn res_pass(f: impl FnOnce(&mut Res)) {
    map().with_meta(|m| f(&mut m.res));
}

pub(crate) fn res_note(f: impl FnOnce(&mut Res)) {
    if cfg!(feature = "diagnostics") {
        res_pass(f);
    }
}

pub(crate) fn heap_made(desc: [u32; 4], start: u64, bytes: u64, placed: bool) {
    if desc[0] != 0 || bytes == 0 {
        return;
    }
    let heap = Heap {
        bytes,
        visible: desc[2] & 1 != 0,
        placed,
    };
    tracing::info!(
        start = format_args!("{start:#x}"),
        end = format_args!("{:#x}", start + bytes),
        mb = bytes >> 20,
        shader_visible = heap.visible,
        placed,
        "slot map: a CBV/SRV/UAV heap"
    );
    map().heap_made_impl(start, heap);
    if placed {
        wake();
    }
}

pub(crate) fn heaps_now() -> (usize, u64) {
    map().with_meta(|m| (m.heaps.len(), m.heaps.values().map(|h| h.bytes).sum()))
}

pub(crate) fn heap_gone(kind: u32, start: u64) {
    if kind == 0 {
        map().heap_gone_impl(start);
    }
}

pub(crate) fn table_copied_compact(
    copies: &[(u64, Tsharp)],
    plain: &[u64],
    lost: u64,
    next: u64,
    prev_epoch: u64,
    stragglers: &[u64],
) {
    use crate::d3d12x::bindless_split;
    if bindless_split::followed() && !bindless_split::uses_direct_table_scan() {
        if lost != 0 {
            bindless_split::mark_all_dirty();
        }
        bindless_split::mark_dirty_slots(
            copies.iter().map(|r| r.0).chain(plain.iter().copied()).chain(stragglers.iter().copied()),
        );
    }
    map().table_copied_impl(copies, plain, lost, next, prev_epoch, stragglers);
}

fn next_rescan_delay(streak: u32, pressured: bool) -> Duration {
    if pressured {
        Duration::from_millis(if streak <= 4 { 250 } else { 500 })
    } else {
        (Duration::from_millis(250) * (1u32 << streak.saturating_sub(1).min(3)))
            .min(Duration::from_secs(2))
    }
}

const HURRIED_PASSES: u32 = 20;

fn looks() {
    let _ = LOOKS.set(std::thread::current());
    let begun = Instant::now();
    let mut due = begun + EVERY;
    let mut rescan_due = begun;
    let mut rescan_streak = 0u32;
    let mut pass_due = begun;
    let mut residency = super::textures::Residency::default();
    let mut hurried = 0;
    loop {
        if crate::d3d12x::lost().is_some() {
            return;
        }
        let now = Instant::now();
        if map().sure() {
            rescan_streak = 0;
        } else if now >= rescan_due {
            if map().rescan_impl() {
                rescan_streak = 0;
            } else {
                rescan_streak = rescan_streak.saturating_add(1);
                let pressured = super::accounts::refresh_budget().tight()
                    || crate::vk::memory::images_used_and_resident().0 > residency.pools.cap;
                rescan_due = Instant::now() + next_rescan_delay(rescan_streak, pressured);
            }
        }
        if now >= due {
            super::textures::residency_census();
            tell_residency(begun, &residency.pools);
            map().forget_gone_impl();
            due = Instant::now() + EVERY;
        }
        if now >= pass_due {
            crate::d3d12x::streamed::retry_pins();
            if rules() {
                super::textures::residency_pass(&mut residency);
            }
            pass_due = Instant::now() + Duration::from_millis(250);
            if !super::textures::UNMAPPED_NAMED.load(Ordering::Relaxed) {
                hurried = 0;
            } else if hurried < HURRIED_PASSES {
                hurried += 1;
                pass_due = Instant::now() + Duration::from_millis(20);
                rescan_due = pass_due;
            }
            tell_totals();
        }
        if rules() {
            crate::d3d12x::textures::service_floors();
        }
        let mut wake = due.min(pass_due);
        if !map().sure() {
            wake = wake.min(rescan_due);
        }
        std::thread::park_timeout(wake.duration_since(Instant::now()));
    }
}

fn tell_totals() {
    if !pengvin_probe::attached() {
        return;
    }
    let m = map();
    let (stats, ..) = m.totals();
    let t = &m.tallies;
    pengvin_probe::total!(
        "a table write noted",
        t.table_copies.load(Ordering::Relaxed)
    );
    pengvin_probe::total!(
        "table copies reread",
        t.table_reread.load(Ordering::Relaxed)
    );
    pengvin_probe::total!("table copies lost", t.table_lost.load(Ordering::Relaxed));
    pengvin_probe::total!("view writes", stats.view_writes);
    pengvin_probe::total!("view writes naming an image", stats.view_writes_image);
    pengvin_probe::total!("descriptor slots copied", stats.copy_slots);
    pengvin_probe::total!("table ring drains", t.drains.load(Ordering::Relaxed));
    pengvin_probe::total!("table ring drain ns", t.drain_ns.load(Ordering::Relaxed));
    pengvin_probe::total!("slot map rescans", m.with_meta(|meta| meta.res.rescans));
    pengvin_probe::total!("title frees", stats.title_frees);
    pengvin_probe::total!("null views", crate::d3d12x::views::null_views());
}

fn tell_residency(begun: Instant, pools: &pengvin_vk::residency::ImageBudget) {
    let m = map();
    let r = m.with_meta(|meta| meta.res);
    let space = crate::vk::memory::space_gauge().unwrap_or_default();
    let mb = |b: u64| b >> 20;
    let us = |ns: u64| ns / 1000;
    tracing::info!(
        seconds = begun.elapsed().as_secs(),
        frame = crate::frame::current(),
        held_named = r.held_named,
        held_named_mb = mb(r.held_named_bytes),
        held_unnamed = r.held_unnamed,
        held_unnamed_mb = mb(r.held_unnamed_bytes),
        outside_only = r.outside_only,
        outside_only_mb = mb(r.outside_only_bytes),
        finer_than_named = r.finer_than_named,
        finer_than_named_mb = mb(r.finer_than_named_bytes),
        finer_paged_held_mb = mb(r.finer_paged_held_bytes),
        finer_paged_unmapped_mb = mb(r.finer_paged_unmapped_bytes),
        unnamed_shown_no_witness = r.unnamed_shown_no_witness,
        unnamed_shown_no_witness_mb = mb(r.unnamed_shown_no_witness_bytes),
        unnamed_overlaps_other = r.unnamed_overlaps_other,
        unnamed_overlaps_other_mb = mb(r.unnamed_overlaps_other_bytes),
        unnamed_unmapped_mb = mb(r.unnamed_unmapped_bytes),
        unnamed_witness_mb = mb(r.unnamed_witness_bytes),
        pass_skipped_shown = r.pass_skipped_shown,
        releases_paged = r.releases_paged,
        releases_paged_mb = mb(r.releases_paged_bytes),
        releases_whole = r.releases_whole,
        releases_whole_mb = mb(r.releases_whole_bytes),
        skipped_named_since = r.skipped_named_since,
        claims_named = m.claims(Verdict::Named),
        claims_recent = m.claims(Verdict::Recent),
        claims_unsure = m.claims(Verdict::Unsure),
        claims_behind = m.claims(Verdict::Behind),
        rescans = r.rescans,
        rescan_ms_max = r.rescan_us_max / 1000,
        rescan_fixed = r.rescan_fixed,
        table_lost = m.tallies.table_lost.load(Ordering::Relaxed),
        view_refused = m.tallies.view_refused.load(Ordering::Relaxed),
        trim_candidates = r.trim_candidates,
        trim_scheduled = r.trim_scheduled,
        trim_skip_unmapped_zero = r.trim_skip_unmapped_zero,
        trim_skip_floor_none = r.trim_skip_floor_none,
        trim_skip_floor_zero = r.trim_skip_floor_zero,
        trim_skip_no_plan = r.trim_skip_no_plan,
        passes = r.passes,
        pass_us_max = us(r.pass_ns_max),
        full_pass_us_max = us(r.full_ns_max),
        pools_used_mb = mb(pools.used),
        cache_cap_mb = mb(pools.cap),
        cache_mb = mb(r.held_unnamed_bytes),
        release_age_ms_mean = r
            .release_age_ms_sum
            .checked_div(r.releases_paged + r.releases_whole)
            .unwrap_or(0),
        release_age_ms_max = r.release_age_ms_max,
        null_views = crate::d3d12x::views::null_views(),
        released_named = r.kept.judged,
        released_named_mb = mb(r.kept.judged_bytes),
        retired_on_last_slot = r.retired_on_last_slot,
        husks_pass = r.husks_pass,
        kept_total = r.kept.images,
        kept_total_mb = mb(r.kept.bytes),
        kept_unmapped = r.kept.unmapped,
        kept_unmapped_mb = mb(r.kept.unmapped_bytes),
        kept_reused = r.kept.reused,
        kept_reused_mb = mb(r.kept.reused_bytes),
        kept_card_only = r.kept.card_only,
        kept_card_only_mb = mb(r.kept.card_only_bytes),
        resolved_by_half = crate::d3d12x::release_slots::resolved_by_half(),
        pressure_passes = r.pressure_passes,
        slot_claims_complete = m.sure(),
        unknown_slots = m.unknown.load(Ordering::Acquire),
        heap_scan_complete = m.owed.settled(),
        space_used_mb = space.0 >> 20,
        space_capacity_mb = space.1 >> 20,
        space_largest_free_mb = space.2 >> 20,
        space_refused = crate::vk::memory::space_refused(),
        "texture residency: held images named / unnamed by a slot, those only slots outside the heaps name, releases at count 0 and those refused, table ring losses and rescans, NV06 streamed handles named and the slots naming them"
    );
    if cfg!(feature = "diagnostics") {
        tell_residency_diagnostics(m, &r);
    }
}

fn tell_residency_diagnostics(m: &SlotMap, r: &Res) {
    let (stats, map_slots, outside_slots) = m.totals();
    let (handle_images, handle_slots) = m.holders_total();
    let named_why = m.with_meta(|meta| {
        meta.named_why
            .iter()
            .map(|(why, n)| format!("{why}: {n}"))
            .collect::<Vec<_>>()
            .join("; ")
    });
    tracing::info!(
        map_slots,
        outside_slots,
        handle_images,
        handle_slots,
        copied_dead_whole = stats.copied_dead_whole,
        destroyed_named_any = r.destroyed_named_any,
        destroyed_named_why = named_why,
        borrowed_named_max = r.borrowed_named_max,
        released_kept = r.released_kept,
        released_borrowed_kept = r.released_borrowed_kept,
        released_unmapped_at_release = r.released_unmapped_at_release,
        adopted = r.adopted,
        husks_other = r.husks_other,
        husks_remade = r.husks_remade,
        husks_empty = r.husks_empty,
        "texture residency, diagnostics: slots the map holds, copies naming destroyed images, images a slot names taken out and why, and the title's releases and husks by outcome"
    );
}

//! Card memory for the NV05 pager's blocks of placed chunks.
//!
//! A block of placed chunks (2 MiB, the pager backing's block) has its window-B view moved to card
//! memory once, when the block is made or first holds placed chunks ([`bind`]), and kept so for as
//! long as it holds them: the card reads its own memory at the title's B addresses, the title's
//! CPU keeps its RAM at window A (`um::map_gpu_only_keep_cpu`). The card memory comes in slabs of
//! up to [`SLAB`] bytes of resizable-BAR memory with a CPU mapping (`um::pager_memory`) and a
//! buffer over it for copies; a block takes one [`BLOCK`] of a slab, aligned. [`unbind`] shows the
//! card the RAM again and gives the block's card memory back once the submissions active then have
//! finished, and the uploads staged before then are done.
//!
//! The bytes reach card memory by the card's copies at the next prologue, before the next
//! submission's work and after the earlier work of the prologue's lane ([`record`]); every
//! submission with work waits for the prologue before it.
//! - At a placement ([`place`]) the card copies the chunk from window A, which it reads through
//!   the identity buffers (the app shows it A, which the title asked for without GPU access), as
//!   it is when the copy runs: nothing of the card reads a chunk's extent before its placement
//!   (the pager hands an extent out again only after the submissions active at its release
//!   finish and the uploads taken by then are done). The title's threads copy nothing. Some pieces
//!   are copied on the CPU through the slab's mapping at once instead ([`copy_fenced`]): a piece
//!   the card cannot read at A (CPU-only, or under no identity buffer, or whose show at A the
//!   driver refused); and every piece placed while a list with a memory wait the card runs was
//!   sent and the card has not passed it (`d3d12x::queue::card_waits_running`), since a memory
//!   write the title makes after the placement may let that list run with no prologue between.
//!   The title may reset or drop such a list while the card still holds it, so the queue counts it
//!   until the card reaches its point. Every other list goes with a prologue recorded at its send,
//!   after the placements before it.
//! - A write of the title's after placement is [`stage`]d (its bytes snapshotted), so earlier work
//!   of the lane reads the old bytes and later work the new ones. While a list with a memory wait
//!   the card runs is out, the bytes also go to card memory at once, as a placement's do.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::d3d12x::accounts::BudgetSample;
use crate::um::{GTT_BIND_FLOOR, PagerHeap, PagerRequest};
use crate::vk::sent::idle;

pengvin_core::switch!(SMALL_BLOCK_RESERVE = "dev.gpu.small_block_reserve", Nvk, Live,
    "Keeps 8 empty blocks ready on the card for streamed models instead of 32, and makes more as soon as they run low.");

pengvin_core::switch!(STREAMED_RETURNS = "dev.gpu.streamed_returns", Always, Live,
    "Streamed models that fell into RAM go back to the card once it has room. Off, each stays in RAM until the title frees it.");

pengvin_core::switch!(STREAMED_SHARE = "dev.gpu.streamed_share", NvidiaAndNvk, Live,
    "Streamed models keep an eighth of a full card and other memory leaves it instead. Off, they are the first to leave.");

/// A block of the pager's backing, moved whole.
pub const BLOCK: usize = 2 << 20;
/// Card memory made at once.
pub const SLAB: usize = 64 << 20;
const BLOCKS_PER_SLAB: u32 = (SLAB / BLOCK) as u32;
const GROWTH: u64 = SLAB as u64;
const REUSE_HEADROOM: u64 = 1 << 30;
const REUSE_LIMIT: u64 = 2 << 30;
const SHORT_AT_MOST: Duration = Duration::from_secs(2);
pub const SPARE_BLOCKS: usize = GROWTH as usize / BLOCK;
const FEW_BLOCKS: usize = 8;
static REFILLER: OnceLock<std::thread::Thread> = OnceLock::new();
/// The smallest staging buffer made for an upload.
const STAGING_MIN: u64 = 4 << 20;

#[derive(Default)]
pub struct StockBudget {
    sampled: Option<Instant>,
    limit: usize,
}

fn room_for_stock(mut sample: BudgetSample, idle: u64, bytes: u64) -> bool {
    sample.gtt_used = sample.gtt_used.saturating_sub(idle).saturating_add(bytes);
    sample.gtt_total != 0 && sample.reclaim() == 0
}

fn host_room() -> i64 {
    pengvin_linux::mem::available() as i64 - REUSE_HEADROOM as i64
}

impl StockBudget {
    pub fn limit(&mut self, idle: usize, integrated: bool) -> usize {
        let now = Instant::now();
        let interval = Duration::from_millis(if integrated { 50 } else { 250 });
        if self.sampled.is_some_and(|t| now.duration_since(t) < interval) {
            return self.limit;
        }
        let sample = crate::d3d12x::accounts::refresh_budget_sample(Duration::ZERO);
        self.sampled = Some(now);
        if integrated {
            let threshold = if self.limit == 0 { 2 * GROWTH } else { GROWTH };
            self.limit = if room_for_stock(sample, idle as u64, threshold) { GROWTH as usize } else { 0 };
        } else {
            let host = (host_room() + idle as i64).max(0) as u64;
            let gtt = if sample.gtt_total == 0 {
                u64::MAX
            } else {
                sample.gtt_total.saturating_add(idle as u64).saturating_sub(sample.gtt_used)
            };
            let ceiling = |margin| {
                let free = gtt.saturating_sub(margin);
                let small = free.saturating_sub(GTT_BIND_FLOOR).min(GROWTH);
                let available = free.saturating_sub(REUSE_HEADROOM).max(small).min(host.saturating_sub(margin));
                (available / GROWTH * GROWTH) as usize
            };
            self.limit = self.limit.clamp(ceiling(GROWTH), ceiling(0));
        }
        self.limit
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pressure {
    Open,
    OnDemand,
    #[default]
    Tight,
    Drain,
}

#[derive(Default)]
struct Growth {
    paused: bool,
    recovering: Option<Instant>,
}

impl Growth {
    fn limit(&mut self, now: Instant, room: u64) -> u64 {
        if room < BLOCK as u64 || (self.paused && room / GROWTH <= 2) {
            self.paused = true;
            self.recovering = None;
            return 0;
        }
        if self.paused {
            let since = *self.recovering.get_or_insert(now);
            if now.duration_since(since) < Duration::from_secs(1) {
                return 0;
            }
            self.paused = false;
        }
        if self.recovering.is_some_and(|t| now.duration_since(t) < Duration::from_secs(3)) {
            return room.min(GROWTH);
        }
        self.recovering = None;
        room
    }
}

const STARVED_HOLD: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Budget {
    pressure: Pressure,
    sampled: Option<Instant>,
    preallocation: Growth,
    placement: Growth,
    above_floor: bool,
    ceiling: u64,
    retain: u64,
    share: u64,
    starved: bool,
    starved_until: Option<Instant>,
    short: Option<Instant>,
}

fn share_of(heap: &PagerHeap) -> u64 {
    if STREAMED_SHARE.on() { heap.capacity / 8 / GROWTH * GROWTH } else { 0 }
}

impl Budget {
    fn update(
        &mut self,
        now: Instant,
        sample: BudgetSample,
        heap: Option<PagerHeap>,
        issued: u64,
        pager_card: bool,
        restorable: u64,
        held: u64,
        waiting: u64,
        promote_reserve: u64,
    ) {
        let previous = self.sampled.replace(now);
        let recently_above = std::mem::take(&mut self.above_floor)
            && previous.is_some_and(|at| now.saturating_duration_since(at) < Duration::from_millis(200));
        self.ceiling = issued;
        self.retain = 0;
        let gtt_tight = sample.gtt_deficit() != 0;
        let gtt_free = sample.gtt_total.saturating_sub(sample.gtt_used);
        self.share = heap.as_ref().map_or(0, share_of);
        let waiting_now = waiting >= GROWTH;
        if waiting_now {
            self.starved_until = Some(now + STARVED_HOLD);
        }
        let starved = waiting_now || self.starved_until.is_some_and(|until| now < until);
        if !starved {
            self.starved_until = None;
        }
        self.starved = starved;
        let starved_floor = (self.share / 4 / GROWTH) * GROWTH;
        let target_share = if starved { starved_floor } else { self.share };
        let lack = target_share.saturating_sub(held);
        let mut placement_room = 0;
        let mut owed = 0;
        let mut short = sample.displaced() != 0;
        let mut starved_drain = false;
        let (room, urgent, evicting) = heap.as_ref().map_or((0, false, sample.displaced() != 0), |card| {
            let heap = card.budget;
            let free = sample.card_free(heap.free);
            let room = heap.beyond(sample, heap.reserve);
            let floor = heap.headroom + GROWTH;
            let promote_floor = promote_reserve.max(2 * heap.headroom).max(floor) + GROWTH;
            self.above_floor = free >= floor;
            starved_drain = waiting_now && free < promote_floor && held > starved_floor;
            short |= free < heap.headroom / 2 || starved_drain;
            if pager_card && lack != 0 {
                owed = lack.min(card.room(sample, PagerRequest::Share)) / GROWTH * GROWTH;
            }
            if self.above_floor && pager_card {
                let request = if restorable > room { PagerRequest::Restore } else { PagerRequest::Bind };
                placement_room = card.room(sample, request);
            }
            let urgent = free < floor
                && (free < heap.headroom || !recently_above || sample.evicted_vram != 0 || gtt_tight);
            // Evicted bytes can stay charged long after a slab is freed. Leave room to page
            // them back in, then stay Tight. Chasing the growth reserve evicts live chunks
            // that cannot move back to the card until the title releases them.
            let evicting = sample.displaced() != 0
                && free < heap.reserve
                && free.saturating_sub(sample.evicted_vram) < floor;
            (if free < floor { 0 } else { room }, urgent, evicting)
        });
        if gtt_tight
            && sample.gtt_total <= 16 << 30
            && gtt_free >= REUSE_HEADROOM
            && sample.vram_total >= 11 << 30
            && sample.evicted_vram == 0
            && room >= REUSE_HEADROOM + GROWTH
            && heap.as_ref().is_some_and(|heap| heap.rdna == crate::vk::host::Rdna::Rdna2)
        {
            self.retain = issued.min(REUSE_LIMIT.saturating_sub(issued)) / GROWTH * GROWTH;
        }
        self.short = if short { self.short.or(Some(now)) } else { None };
        let waited = self.short.is_some_and(|since| now.duration_since(since) >= SHORT_AT_MOST);
        let keeps = !waited && self.share != 0 && held <= self.share;
        let room = if starved { 0 } else { room };
        let preallocate = self.preallocation.limit(now, if gtt_tight { 0 } else { room });
        let place = self.placement.limit(now, if starved { 0 } else { placement_room });
        let place = place.min(room.max(if starved { 0 } else { restorable }));
        self.pressure = if (urgent || evicting || starved_drain) && !keeps {
            Pressure::Drain
        } else if preallocate != 0 {
            self.ceiling += preallocate;
            Pressure::Open
        } else if place != 0 {
            self.ceiling += place;
            Pressure::OnDemand
        } else if owed != 0 {
            self.ceiling += owed;
            Pressure::OnDemand
        } else {
            Pressure::Tight
        };
    }

    fn admits(&self, after: u64) -> bool {
        after <= self.ceiling && self.sampled.is_some_and(|at| at.elapsed() < Duration::from_millis(500))
    }
}

/// One block of a slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grant {
    slab: u32,
    index: u32,
}

struct Slab {
    blocks: u32,
    memory: u64,
    cpu: usize,
    buffer: u64,
    /// Its blocks whose CPU mapping was faulted in ([`prefault`]), a bit each: a block's before the
    /// CPU's first copy into it, not when the slab is made, since the card makes most copies and
    /// the CPU may make none, and only that block, since a copy never crosses a block's end.
    faulted: u32,
    /// Given back to the driver ([`release_free_slabs`]): its memory and buffer are gone and none
    /// of its blocks is free, bound or retiring.
    gone: bool,
    /// A bind or unbind in this slab was refused by the driver, so its card memory can never be freed.
    stuck: bool,
}

const _: () = assert!(BLOCKS_PER_SLAB <= u32::BITS, "a bit of `Slab::faulted` per block");

/// A page of the CPU mapping: the unit of its first-touch faults.
const PAGE: usize = 4 << 10;

/// This thread's minor page faults so far (`getrusage(RUSAGE_THREAD)`); 0 if the call fails.
fn minor_faults() -> u64 {
    // SAFETY: an all-zero `rusage` is valid, and `getrusage` only writes it.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid out pointer for the call.
    if unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) } != 0 {
        return 0;
    }
    u.ru_minflt as u64
}

/// Reads one byte of each page of `[at, at + len)`, lowest first, so the whole CPU mapping is
/// faulted in before any copy. The kernel maps card memory a page per fault and maps ahead only
/// upward (TTM's fault-around), while glibc's copy for some offsets walks downward: unfaulted,
/// such a copy takes a fault per 4 KiB. Returns the faults taken.
///
/// # Safety
/// `[at, at + len)` is readable.
unsafe fn prefault(at: usize, len: usize) -> u64 {
    let before = minor_faults();
    let mut page = at;
    while page < at + len {
        // SAFETY: the caller's; a byte read takes any address.
        std::hint::black_box(unsafe { std::ptr::read_volatile(page as *const u8) });
        page += PAGE;
    }
    minor_faults().saturating_sub(before)
}

/// A copy waiting for the card: what it copies and where it goes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Write {
    /// Window-B address of its first byte.
    b: usize,
    slab: u32,
    /// Offset in the slab.
    offset: u64,
    data: Data,
}

/// What a waiting copy copies.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Data {
    /// A title write's bytes as they were when staged, copied from a staging buffer.
    Bytes(Vec<u8>),
    /// A placed chunk's piece: the bytes at window-A address `a` as they are when the copy runs,
    /// read through the identity buffer `buffer` at `offset`.
    Title { a: usize, buffer: u64, offset: u64, len: usize },
}

impl Write {
    fn len(&self) -> usize {
        match &self.data {
            Data::Bytes(bytes) => bytes.len(),
            Data::Title { len, .. } => *len,
        }
    }

    fn is_title(&self) -> bool {
        matches!(self.data, Data::Title { .. })
    }
}

/// Where [`place`] sent a placed chunk's bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    /// Bytes the card will copy from window A at the next prologue.
    pub card: u64,
    /// Bytes copied on the CPU at once: the card cannot read them at window A.
    pub cpu: u64,
    /// Bytes in no bound block: the card reads RAM there.
    pub outside: u64,
}

/// What the card memory did and holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Slabs made (total) and the bytes of those held now; slabs given back to the driver
    /// (total), and slabs made inside [`bind`] (on the binding thread: the reserve ran out).
    pub slabs: u64,
    pub slab_bytes: u64,
    pub slabs_freed: u64,
    pub slabs_made_in_bind: u64,
    pub pressure: Pressure,
    pub starved: bool,
    pub waiting_bytes: u64,
    pub cold_waiting_bytes: u64,
    pub budget_skips: u64,
    /// The blocks' prefaults, made before the CPU's first copy into each: first-touch faults taken
    /// (one per 64 KiB expected: the kernel maps ahead 16 pages) and the time they took, in all.
    pub prefault_faults: u64,
    pub prefault_us: u64,
    /// Blocks bound now, and free in the slabs, and waiting for the card before reuse.
    pub bound: u64,
    pub free: u64,
    pub retiring: u64,
    /// Binds and unbinds made (totals), binds the driver refused, slabs that could not be made,
    /// and unbinds the driver refused. The card memory of each refused bind and refused unbind is
    /// kept out of use for good, a block each.
    pub binds: u64,
    pub unbinds: u64,
    pub refused: u64,
    pub no_memory: u64,
    pub stuck: u64,
    /// Writes staged and their bytes (totals), dropped by a release before they were sent, and
    /// staged now.
    pub staged: u64,
    pub staged_bytes: u64,
    pub cancelled: u64,
    pub pending: u64,
    /// Uploads recorded (prologues carrying waiting copies) and the bytes they copy, title writes'
    /// and placed chunks' (totals), and uploads whose staging buffer could not be made (their
    /// copies wait for the next).
    pub uploads: u64,
    pub uploaded_bytes: u64,
    pub upload_failed: u64,
    /// Placed chunks' pieces (totals) and their bytes: waiting for the card's copy, and copied on
    /// the CPU at once (the card cannot read them at A, or a card memory wait was out).
    pub placed_card: u64,
    pub placed_card_bytes: u64,
    pub placed_cpu: u64,
    pub placed_cpu_bytes: u64,
    pub bind_ns: u64,
    pub slowest_bind_ns: u64,
}

#[derive(Default)]
struct Store {
    budget: Budget,
    issued: u64,
    allocating: u64,
    restore_limit: u64,
    slabs: Vec<Slab>,
    /// Free blocks, by slab and index.
    free: BTreeSet<(u32, u32)>,
    /// Bound blocks by window-B address.
    bound: BTreeMap<usize, Grant>,
    pending: Vec<Write>,
    /// Uploads taken and not done yet, by id; the next id.
    outstanding: BTreeSet<u64>,
    /// The window-B ranges released while each upload not done yet was out: a recording that
    /// fails puts back only the writes none of them covers.
    cut: BTreeMap<u64, Vec<(usize, usize)>>,
    next_upload: u64,
    /// Blocks unbound whose submissions finished, waiting for uploads up to an id.
    parked: Vec<(Grant, u64)>,
    /// Staging buffers free for the next upload.
    staging: Vec<crate::vk::VkBufferAlloc>,
    /// Slab currently being evacuated under `Pressure::Drain`, one slab at a time so we wait for
    /// it to retire and free before touching another.
    draining_slab: Option<u32>,
    counts: Counts,
}

impl Store {
    fn restorable(&self) -> u64 {
        self.restore_limit.saturating_sub(self.counts.slab_bytes)
    }

    fn next_slab(&self) -> Option<usize> {
        let issued = self.issued + self.allocating;
        let room = self.budget.ceiling.saturating_sub(issued);
        let bytes = (room.min(SLAB as u64) as usize / BLOCK) * BLOCK;
        (bytes != 0 && self.budget.admits(issued + bytes as u64)).then_some(bytes)
    }

    fn reserve_slab(&mut self) -> Option<usize> {
        let bytes = self.next_slab()?;
        self.allocating += bytes as u64;
        Some(bytes)
    }

    fn finish_slab(&mut self, bytes: usize, slab: Option<Slab>) -> bool {
        self.allocating -= bytes as u64;
        if let Some(slab) = slab {
            self.add_slab(slab);
            true
        } else {
            self.counts.no_memory += 1;
            self.budget.ceiling = self.issued;
            false
        }
    }

    fn add_slab(&mut self, slab: Slab) {
        let blocks = slab.blocks;
        let id = if let Some(i) = self.slabs.iter().position(|s| s.gone) {
            self.slabs[i] = slab;
            i as u32
        } else {
            self.slabs.push(slab);
            (self.slabs.len() - 1) as u32
        };
        self.free.extend((0..blocks).map(|i| (id, i)));
        self.counts.slabs += 1;
        let bytes = u64::from(blocks) * BLOCK as u64;
        self.counts.slab_bytes += bytes;
        self.issued += bytes;
    }

    fn retained_bytes(&self) -> u64 {
        if self.budget.retain != 0 && self.budget.admits(self.issued) {
            self.budget.retain
        } else {
            0
        }
    }

    fn take(&mut self, pressure: Pressure) -> Option<Grant> {
        if pressure == Pressure::Drain {
            return None;
        }
        let skip_empty = pressure == Pressure::Tight && self.counts.slab_bytes > self.retained_bytes();
        let mut best = None;
        let mut free = self.free.iter().map(|&(slab, _)| slab).peekable();
        while let Some(slab) = free.next() {
            let mut n = 1;
            while free.next_if_eq(&slab).is_some() {
                n += 1;
            }
            let empty = n == self.slabs[slab as usize].blocks;
            if empty && skip_empty {
                continue;
            }
            let rank = (empty, n, slab);
            if best.is_none_or(|current| rank < current) {
                best = Some(rank);
            }
            if !empty && n == 1 {
                break;
            }
        }
        let (_, _, slab) = best?;
        let &(slab, index) = self.free.range((slab, 0)..(slab + 1, 0)).next()?;
        self.free.remove(&(slab, index));
        Some(Grant { slab, index })
    }

    /// After the driver bound block `g` under window-B `b`, or refused to. Refused, `g` is kept
    /// out of use for good: the redirect waits for a later flush of the card's binds, which may
    /// still put it under `b`, so `g` must back nothing else and its slab must stay.
    fn after_bind(&mut self, b: usize, g: Grant, bound: bool) {
        if bound {
            assert!(self.bound.insert(b, g).is_none(), "pager vram: {b:#x} bound twice");
            self.counts.binds += 1;
        } else {
            self.slabs[g.slab as usize].stuck = true;
            self.counts.refused += 1;
        }
    }

    /// Window-B addresses of bound blocks in the one slab currently chosen for evacuation under
    /// `Pressure::Drain`. Picks the sparsest cleanly-drainable slab (fewest bound blocks, no stuck
    /// blocks, preferring slabs with no pending title writes) and holds onto it until its blocks
    /// have all been unbound, then waits while it retires and is freed before picking another.
    fn drain_slab_blocks(&mut self) -> Vec<usize> {
        if self.budget.pressure != Pressure::Drain {
            self.draining_slab = None;
            return Vec::new();
        }
        if let Some(id) = self.draining_slab {
            let slab = &self.slabs[id as usize];
            if slab.gone || slab.stuck {
                self.draining_slab = None;
            } else {
                let bound: Vec<usize> = self.bound.iter().filter(|&(_, g)| g.slab == id).map(|(&b, _)| b).collect();
                // Still draining this slab, or waiting for its unbound blocks to finish retiring and free.
                return bound;
            }
        }
        if self.counts.retiring != 0 {
            return Vec::new();
        }
        // If any slab is already completely free, `release_free_slabs` can return it with zero live evictions.
        if self.slabs.iter().enumerate().any(|(id, slab)| {
            !slab.gone && self.free.range((id as u32, 0)..(id as u32 + 1, 0)).count() == slab.blocks as usize
        }) {
            return Vec::new();
        }
        let mut bound_counts = vec![0u32; self.slabs.len()];
        for g in self.bound.values() {
            bound_counts[g.slab as usize] += 1;
        }
        let mut best: Option<(bool, u32, std::cmp::Reverse<u32>, u32)> = None;
        for (id, slab) in self.slabs.iter().enumerate() {
            let n = bound_counts[id];
            if slab.gone || slab.stuck || n == 0 {
                continue;
            }
            let id = id as u32;
            let has_staged_write = self.pending.iter().any(|w| w.slab == id && !w.is_title());
            let rank = (has_staged_write, n, std::cmp::Reverse(id), id);
            if best.is_none_or(|cur| rank < cur) {
                best = Some(rank);
            }
        }
        let Some((_, _, _, id)) = best else {
            return Vec::new();
        };
        self.draining_slab = Some(id);
        self.bound.iter().filter(|&(_, g)| g.slab == id).map(|(&b, _)| b).collect()
    }

    fn give(&mut self, g: Grant) {
        assert!(self.free.insert((g.slab, g.index)), "pager vram: block {g:?} given back twice");
    }

    fn offset(g: Grant) -> u64 {
        u64::from(g.index) * BLOCK as u64
    }

    fn holding(&self, b: usize) -> Option<(usize, Grant)> {
        self.bound.range(..=b).next_back().filter(|&(&at, _)| b < at + BLOCK).map(|(&at, &g)| (at, g))
    }

    /// The pieces of `[b, b + len)` that bound blocks hold, split at block ends, as `(window-B
    /// address, length, slab, offset in the slab)`; bytes in no bound block are left out.
    fn held_pieces(&self, b: usize, len: usize) -> Vec<(usize, usize, u32, u64)> {
        let mut pieces = Vec::new();
        let mut at = b;
        let end = b + len;
        while at < end {
            let Some((start, g)) = self.holding(at) else {
                at = self.bound.range(at + 1..end).next().map_or(end, |(&s, _)| s);
                continue;
            };
            let piece_end = end.min(start + BLOCK);
            pieces.push((at, piece_end - at, g.slab, Self::offset(g) + (at - start) as u64));
            at = piece_end;
        }
        pieces
    }

    /// Splits `[b, b + bytes.len())` into the pieces bound blocks hold and stages them; bytes in
    /// no bound block are left. Returns the bytes staged.
    fn stage(&mut self, b: usize, bytes: &[u8]) -> u64 {
        let mut staged = 0;
        for (at, len, slab, offset) in self.held_pieces(b, bytes.len()) {
            let piece = &bytes[at - b..at - b + len];
            self.pending.push(Write { b: at, slab, offset, data: Data::Bytes(piece.to_vec()) });
            staged += len as u64;
        }
        if staged != 0 {
            self.counts.staged += 1;
            self.counts.staged_bytes += staged;
        }
        staged
    }

    /// The placed chunk at window-B `[b, b + len)`, window-A `a`: each piece a bound block holds
    /// waits for the card's copy from A, read through the identity buffer `source` gives for the
    /// piece's A range; a piece without one is copied on the CPU now.
    ///
    /// # Safety
    /// `[a, a + len)` is readable, and each slab's CPU mapping writable.
    unsafe fn place(
        &mut self,
        a: usize,
        b: usize,
        len: usize,
        source: impl Fn(usize, usize) -> Option<(u64, u64)>,
    ) -> Placed {
        let mut placed = Placed::default();
        for (at, piece, slab, offset) in self.held_pieces(b, len) {
            let from = a + (at - b);
            if let Some((buffer, at_buffer)) = source(from, piece) {
                let data = Data::Title { a: from, buffer, offset: at_buffer, len: piece };
                self.pending.push(Write { b: at, slab, offset, data });
                placed.card += piece as u64;
                self.counts.placed_card += 1;
                self.counts.placed_card_bytes += piece as u64;
            } else {
                // SAFETY: the caller's.
                unsafe { self.copy_on_cpu(from, slab, offset, piece) };
                placed.cpu += piece as u64;
                self.counts.placed_cpu += 1;
                self.counts.placed_cpu_bytes += piece as u64;
            }
        }
        placed.outside = len as u64 - placed.card - placed.cpu;
        placed
    }

    /// Copies `len` bytes from `from` into slab `slab` at `offset` through its CPU mapping,
    /// faulting the block's mapping in first if the CPU never copied into that block.
    ///
    /// # Safety
    /// `[from, from + len)` is readable, the slab's CPU mapping writable, and the piece in one block.
    unsafe fn copy_on_cpu(&mut self, from: usize, slab: u32, offset: u64, len: usize) {
        let block = (offset / BLOCK as u64) as u32;
        let s = &mut self.slabs[slab as usize];
        if s.faulted & (1 << block) == 0 {
            let started = std::time::Instant::now();
            let faults = unsafe { prefault(s.cpu + block as usize * BLOCK, BLOCK) };
            s.faulted |= 1 << block;
            self.counts.prefault_faults += faults;
            self.counts.prefault_us += started.elapsed().as_micros() as u64;
        }
        let to = self.slabs[slab as usize].cpu + offset as usize;
        // SAFETY: the caller's; `to` lies in the slab, which spans the piece (pieces end at blocks).
        unsafe { copy_fenced(from, to, len) };
    }

    /// Before an upload takes the waiting placed pieces: a block's first commit stages the card's
    /// half of its show at A for the next queue point, and a placement can come after that queue
    /// point's flush and before the upload, so each piece's A range is bound for the card first
    /// (`reveal`, true when the card maps all of it). A piece the driver would not show the card
    /// is copied on the CPU now instead, since the card's copy would read nothing there. Returns
    /// those pieces.
    ///
    /// # Safety
    /// Each waiting piece's window-A range is readable (a release drops it first), and each slab's
    /// CPU mapping writable.
    unsafe fn reveal_sources(&mut self, reveal: impl Fn(usize, usize) -> bool) -> u64 {
        let mut refused = 0;
        let mut i = 0;
        while i < self.pending.len() {
            let w = &self.pending[i];
            match w.data {
                Data::Title { a, len, .. } if !reveal(a, len) => {
                    let (slab, offset) = (w.slab, w.offset);
                    self.pending.remove(i);
                    // SAFETY: the caller's.
                    unsafe { self.copy_on_cpu(a, slab, offset, len) };
                    self.counts.placed_card -= 1;
                    self.counts.placed_card_bytes -= len as u64;
                    self.counts.placed_cpu += 1;
                    self.counts.placed_cpu_bytes += len as u64;
                    refused += 1;
                }
                _ => i += 1,
            }
        }
        refused
    }

    fn cancel(&mut self, b: usize, len: usize) -> u64 {
        let over = |w: &Write| w.b < b + len && b < w.b + w.len();
        for &id in &self.outstanding {
            self.cut.entry(id).or_default().push((b, len));
        }
        let before = self.pending.len();
        self.pending.retain(|w| !over(w));
        let gone = (before - self.pending.len()) as u64;
        self.counts.cancelled += gone;
        gone
    }

    /// Upload `id`'s recording failed: its `writes` wait again, in front of any staged since (the
    /// order of the copies holds), less those over a range released meanwhile.
    fn requeue(&mut self, id: u64, writes: Vec<Write>) {
        let cut = self.cut.remove(&id).unwrap_or_default();
        let mut writes = writes;
        let before = writes.len();
        writes.retain(|w| !cut.iter().any(|&(b, len)| w.b < b + len && b < w.b + w.len()));
        self.counts.cancelled += (before - writes.len()) as u64;
        let later = std::mem::replace(&mut self.pending, writes);
        self.pending.extend(later);
    }

    /// Whether every upload taken before id `upto` is done.
    fn done_through(&self, upto: u64) -> bool {
        self.outstanding.first().is_none_or(|&first| first >= upto)
    }

    /// Frees the parked blocks whose uploads are done.
    fn unpark(&mut self) {
        let mut i = 0;
        while i < self.parked.len() {
            let (g, upto) = self.parked[i];
            if self.done_through(upto) {
                self.parked.swap_remove(i);
                self.counts.retiring -= 1;
                self.give(g);
            } else {
                i += 1;
            }
        }
    }
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);
/// Whether writes are staged (a prologue has work).
static STAGED: AtomicBool = AtomicBool::new(false);

fn store<T>(f: impl FnOnce(&mut Store) -> T) -> T {
    f(STORE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Store::default))
}

/// Makes a slab: card memory with a CPU mapping and a copy buffer over it.
fn make_slab(bytes: usize, request: PagerRequest) -> Option<Slab> {
    let (memory, cpu) = crate::um::pager_memory(bytes, request)?;
    let blocks = (bytes / BLOCK) as u32;
    match crate::um::keep_cpu_buffer(memory, bytes as u64, crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
        Some(buffer) => Some(Slab { blocks, memory, cpu, buffer, faulted: 0, gone: false, stuck: false }),
        None => {
            crate::um::free_card_memory_for_keep_cpu(memory);
            None
        }
    }
}

/// What [`bind`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bind {
    /// The card reads a block of card memory there.
    Bound,
    Budget,
    /// No free block and no card memory for a slab: nothing was asked of the driver, and the card
    /// reads the RAM there.
    NoMemory,
    /// The driver refused the redirect, which may still land at a later flush of the card's binds:
    /// what the card reads there is not known until the RAM is shown again, and that card memory
    /// is kept out of use.
    Refused,
}

pub fn refresh_budget(pager_card: bool) -> Pressure {
    let issued = store(|s| s.issued);
    let sample = crate::d3d12x::accounts::refresh_budget();
    let heap = crate::um::pager_heap();
    let waiting = crate::um::geometry_waiting();
    let promote_reserve = crate::um::residency_reserve();
    store(|s| {
        use pengvin_core::diagnostics::perf::shared::Gauge;
        pengvin_core::diagnostics::perf::title::gauge(Gauge::PagerBytes, s.counts.slab_bytes);
        pengvin_core::diagnostics::perf::title::gauge(Gauge::PagerSkips, s.counts.budget_skips);
        s.budget.update(
            Instant::now(),
            sample,
            heap,
            issued,
            pager_card,
            s.restorable(),
            s.counts.slab_bytes,
            waiting,
            promote_reserve,
        );
        if s.budget.pressure != Pressure::Drain {
            s.draining_slab = None;
        }
        s.budget.pressure
    })
}

pub fn drain_slab_blocks() -> Vec<usize> {
    store(Store::drain_slab_blocks)
}

pub fn cold_pool_limit(integrated: bool) -> usize {
    let sample = crate::d3d12x::accounts::ram_side_budget();
    let shortage = if integrated {
        sample.reclaim()
    } else {
        sample.ram_side_room().min(host_room()).min(0).unsigned_abs()
    };
    shortage.min(GROWTH).div_ceil(BLOCK as u64) as usize
}

pub fn can_pregrow_pools(integrated: bool) -> bool {
    let sample = crate::d3d12x::accounts::refresh_budget_sample(Duration::ZERO);
    if integrated {
        room_for_stock(sample, 0, GROWTH)
    } else {
        sample.ram_side_room().min(host_room()) >= GROWTH as i64
    }
}

pub fn can_pregrow() -> bool {
    store(|s| {
        s.budget.pressure == Pressure::Open
            && (!s.free.is_empty() || s.next_slab().is_some())
    })
}

pub fn spare_blocks() -> usize {
    if SMALL_BLOCK_RESERVE.on() { FEW_BLOCKS } else { SPARE_BLOCKS }
}

pub fn refills_here() {
    let _ = REFILLER.set(std::thread::current());
}

fn runs_low() -> bool {
    SMALL_BLOCK_RESERVE.on() && store(|s| s.free.len() < FEW_BLOCKS)
}

pub fn refill_if_low() {
    if runs_low() {
        keep_free(FEW_BLOCKS);
    }
}

fn grant() -> Result<Grant, Bind> {
    enum Source {
        Free(Grant),
        Grow(usize, PagerRequest),
        Budget,
    }
    let source = store(|s| {
        if let Some(g) = s.take(s.budget.pressure) {
            Source::Free(g)
        } else if let Some(bytes) = s.reserve_slab() {
            let request = if s.counts.slab_bytes + s.allocating <= s.budget.share {
                PagerRequest::Share
            } else if s.budget.pressure == Pressure::OnDemand && s.allocating <= s.restorable() {
                PagerRequest::Restore
            } else {
                PagerRequest::Bind
            };
            Source::Grow(bytes, request)
        } else {
            s.counts.budget_skips += 1;
            Source::Budget
        }
    });
    let (bytes, request) = match source {
        Source::Free(g) => {
            if runs_low() && let Some(refiller) = REFILLER.get() {
                refiller.unpark();
            }
            return Ok(g);
        }
        Source::Grow(bytes, request) => (bytes, request),
        Source::Budget => return Err(Bind::Budget),
    };
    let slab = make_slab(bytes, request);
    store(|s| {
        if !s.finish_slab(bytes, slab) {
            return Err(Bind::NoMemory);
        }
        s.counts.slabs_made_in_bind += 1;
        s.take(s.budget.pressure).ok_or_else(|| {
            s.counts.budget_skips += 1;
            Bind::Budget
        })
    })
}

pub fn bind(b: usize) -> Bind {
    let began = idle::asked_ns();
    let bound = bind_block(b);
    if began != 0 {
        let ns = idle::asked_ns().saturating_sub(began);
        store(|s| {
            s.counts.bind_ns += ns;
            s.counts.slowest_bind_ns = s.counts.slowest_bind_ns.max(ns);
        });
    }
    bound
}

fn bind_block(b: usize) -> Bind {
    match grant() {
        Ok(g) => show_block(g, b),
        Err(why) => why,
    }
}

pub struct Reserved(Grant);

pub fn reserve() -> Result<Reserved, Bind> {
    grant().map(Reserved)
}

/// # Safety
/// `[a, a + BLOCK)` is readable, and no write into it is told before this returns.
pub unsafe fn bind_live(Reserved(g): Reserved, a: usize, b: usize) -> Bind {
    let to = store(|s| s.slabs[g.slab as usize].cpu) + Store::offset(g) as usize;
    unsafe { copy_fenced(a, to, BLOCK) };
    show_block(g, b)
}

pub fn returns_one() -> bool {
    let (pressure, keeps, fills) = store(|s| {
        let target_share = if s.budget.starved { (s.budget.share / 4 / GROWTH) * GROWTH } else { s.budget.share };
        let held = s.counts.slab_bytes;
        (s.budget.pressure, held < target_share, held <= target_share && !s.free.is_empty())
    });
    STREAMED_RETURNS.on()
        && ((fills && pressure != Pressure::Drain)
            || (matches!(pressure, Pressure::Open | Pressure::OnDemand)
                && (keeps || crate::um::take_streamed_room(BLOCK as u64))))
}

pub fn wait_in_ram(blocks: usize) {
    const ROOM: u64 = 4 * GROWTH;
    let (waits, owed) = crate::um::pager_heap().filter(|_| blocks != 0).map_or((0, 0), |heap| {
        let (held, share, starved) = store(|s| (s.counts.slab_bytes, s.budget.share, s.budget.starved));
        let asked = (blocks * BLOCK) as u64;
        let target_share = if starved { (share / 4 / GROWTH) * GROWTH } else { share };
        let owed = target_share.saturating_sub(held).min(asked.next_multiple_of(GROWTH));
        let waits = if starved { 0 } else { (heap.capacity / 6).saturating_sub(held).min(ROOM).min(asked) };
        (waits, owed)
    });
    crate::um::streamed_wait(waits, owed);
}

fn show_block(g: Grant, b: usize) -> Bind {
    let memory = store(|s| s.slabs[g.slab as usize].memory);
    let bound = if crate::um::joins_binds() {
        crate::um::map_gpu_only_at_queue_point(memory, Store::offset(g), BLOCK, b)
    } else {
        crate::um::map_gpu_only_keep_cpu(memory, Store::offset(g), BLOCK, b)
    };
    let refused = store(|s| {
        s.after_bind(b, g, bound);
        s.counts.refused
    });
    if bound {
        return Bind::Bound;
    }
    if refused <= 32 || refused.is_power_of_two() {
        tracing::error!(
            b = format_args!("{b:#x}"),
            times = refused,
            "pager vram: the driver refused to bind card memory under a block of placed chunks; that card memory is kept out of use"
        );
    }
    Bind::Refused
}

/// Makes slabs until at least `blocks` blocks are free, off the threads that bind: a bind then
/// takes a free block and makes no slab ([`bind`] makes one only when none is free). Returns the
/// slabs made; stops at the first that could not be made.
pub fn keep_free(blocks: usize) -> u64 {
    let mut made = 0;
    while let Some(bytes) = store(|s| {
        if s.free.len() >= blocks { return None; }
        s.reserve_slab()
    }) {
        let slab = make_slab(bytes, PagerRequest::Prefetch);
        if !store(|s| s.finish_slab(bytes, slab)) {
            break;
        }
        made += 1;
    }
    made
}

/// The slabs to give back: those every block of which is free (none bound, none retiring), from
/// the last slot, while at least `keep` free blocks stay. Taken out of the free list and marked
/// gone; their memory and buffer are returned for the caller to free.
fn take_free_slabs(s: &mut Store, keep: usize, most: usize) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let retain = s.retained_bytes();
    for id in (0..s.slabs.len() as u32).rev() {
        if out.len() == most || s.free.len() <= keep || s.counts.slab_bytes <= retain {
            break;
        }
        let blocks = s.slabs[id as usize].blocks;
        if s.slabs[id as usize].gone
            || s.free.len() - keep < blocks as usize
            || s.free.range((id, 0)..(id + 1, 0)).count() != blocks as usize
        {
            continue;
        }
        for i in 0..blocks {
            s.free.remove(&(id, i));
        }
        let slab = &mut s.slabs[id as usize];
        slab.gone = true;
        if s.draining_slab == Some(id) {
            s.draining_slab = None;
        }
        out.push((slab.memory, slab.buffer));
        s.counts.slabs_freed += 1;
        if s.budget.pressure == Pressure::Drain {
            s.restore_limit = s.restore_limit.max(s.counts.slab_bytes);
        }
        s.counts.slab_bytes -= u64::from(blocks) * BLOCK as u64;
    }
    out
}

/// Gives back to the driver up to `most` slabs whose blocks are all free, keeping at least `keep`
/// free blocks for binds. A block reaches the free list only once the submissions active at its
/// unbind have finished and the uploads taken by then are done ([`unbind`]), so nothing of the
/// card reads or writes a slab given back. Returns the slabs given back.
pub fn release_free_slabs(keep: usize, most: usize) -> usize {
    let gone = store(|s| take_free_slabs(s, keep, most));
    for &(memory, buffer) in &gone {
        crate::um::destroy_keep_cpu_buffer(buffer);
        crate::um::free_card_memory_for_keep_cpu(memory);
    }
    gone.len()
}

/// Card memory of a block unbound, given back once the card is done with it.
struct Retired(Grant, u64);

impl Drop for Retired {
    fn drop(&mut self) {
        let (g, upto) = (self.0, self.1);
        store(|s| {
            s.parked.push((g, upto));
            s.unpark();
        });
    }
}

/// What [`unbind`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unbound {
    /// The card reads the RAM there again.
    Restored,
    /// No block was bound there.
    NotBound,
    /// The driver refused: the card still reads the card memory, kept out of use for good.
    Refused,
}

/// Shows the card the RAM again at the block at `b` ([`bind`]'s), its staged writes dropped; the
/// card memory is reused once the submissions active now have finished and the uploads taken by
/// now are done. A refused unbind is counted and logged.
pub fn unbind(b: usize) -> Unbound {
    // Keep `b` in `bound` until `restore_gpu_identity` finishes so concurrent `place()` / `stage()`
    // on a live block continues mirroring to VRAM while window B still points there.
    if !store(|s| s.bound.contains_key(&b)) {
        return Unbound::NotBound;
    }
    let restored = crate::um::restore_gpu_identity(b, BLOCK);
    let (unbound, retired) = let_go(b, restored);
    if let Some(retired) = retired {
        crate::d3d12x::sync::retire_submitted(retired);
    }
    unbound
}

pub fn unbind_all(blocks: &[usize]) -> Vec<Unbound> {
    if blocks.len() < 2 || !crate::um::joins_binds() || !store(|s| blocks.iter().all(|b| s.bound.contains_key(b))) {
        return blocks.iter().map(|&b| unbind(b)).collect();
    }
    let ranges: Vec<(usize, usize)> = blocks.iter().map(|&b| (b, BLOCK)).collect();
    let restored = crate::um::restore_gpu_identities(&ranges);
    let (unbound, retired): (Vec<_>, Vec<_>) = blocks.iter().zip(restored).map(|(&b, restored)| let_go(b, restored)).unzip();
    let retired: Vec<Retired> = retired.into_iter().flatten().collect();
    if !retired.is_empty() {
        crate::d3d12x::sync::retire_submitted(retired);
    }
    unbound
}

fn let_go(b: usize, restored: bool) -> (Unbound, Option<Retired>) {
    let Some((g, upto)) = store(|s| {
        let g = s.bound.remove(&b)?;
        s.cancel(b, BLOCK);
        STAGED.store(!s.pending.is_empty(), Ordering::Release);
        s.counts.unbinds += 1;
        if restored {
            s.counts.retiring += 1;
        } else {
            s.slabs[g.slab as usize].stuck = true;
            s.counts.stuck += 1;
        }
        Some((g, s.next_upload))
    }) else {
        return (Unbound::NotBound, None);
    };
    if restored {
        (Unbound::Restored, Some(Retired(g, upto)))
    } else {
        tracing::error!(
            b = format_args!("{b:#x}"),
            "pager vram: the card could not be given the RAM back under a block; its card memory is kept out of use"
        );
        (Unbound::Refused, None)
    }
}

/// The CPU address (write-combined) of window-B byte `b` in its bound block, if one holds it.
pub fn cpu_of(b: usize) -> Option<usize> {
    store(|s| {
        let (start, g) = s.holding(b)?;
        Some(s.slabs[g.slab as usize].cpu + Store::offset(g) as usize + (b - start))
    })
}

/// Whether a bound block holds window-B address `va`.
pub fn covers(va: usize) -> bool {
    store(|s| s.holding(va).is_some())
}

/// Copies `len` bytes from `from` into write-combined memory at `to`, then fences the stores so
/// they are seen before whatever follows (a submission).
///
/// # Safety
/// Both ranges are mapped, readable and writable respectively, and do not overlap.
unsafe fn copy_fenced(from: usize, to: usize, len: usize) {
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
    // SAFETY: a store fence has no precondition (x86_64 always has SSE).
    unsafe { std::arch::x86_64::_mm_sfence() };
}

/// The title placed the chunk at window-A `[a, a + len)`, whose window-B twin starts at `b`: the
/// card copies each piece a bound block holds from A at the next prologue. A piece is copied on
/// the CPU now instead when the card cannot read it at A (CPU-only, or under no identity buffer),
/// or while a list with a memory wait the card runs is out: the title may release that wait by a
/// memory write after this placement, and the list's prologue went before it. The title's writes
/// into it from now on must be [`stage`]d, after this.
///
/// # Safety
/// `[a, a + len)` is the live chunk, readable until a release [`cancel`]s it.
pub unsafe fn place(a: usize, b: usize, len: usize) -> Placed {
    // A CPU-only range is in no page table of the card's: an identity buffer over it reads nothing.
    let source = |at: usize, len: usize| {
        if crate::um::cpu_only_touches(at, len) || crate::um::waits_later(at, len) {
            return None;
        }
        crate::um::transfer_buffer_at(at as u64, len as u64)
    };
    let placed = store(|s| {
        // SAFETY: the caller's; slabs' CPU mappings are writable for the process.
        unsafe { place_in(s, &STAGED, crate::d3d12x::queue::card_waits_running, a, b, len, source) }
    });
    if crate::um::joins_binds() && crate::d3d12x::queue::card_waits_running() {
        crate::um::flush_pending_reveals_overlapping(b, len);
    }
    placed
}

/// [`place`] into `s`, `staged` its [`STAGED`] and `card_waits` its `card_waits_running`.
///
/// # Safety
/// `[a, a + len)` is readable, and each slab's CPU mapping in `s` writable.
unsafe fn place_in(
    s: &mut Store,
    staged: &AtomicBool,
    card_waits: impl FnOnce() -> bool,
    a: usize,
    b: usize,
    len: usize,
    source: impl Fn(usize, usize) -> Option<(u64, u64)>,
) -> Placed {
    // `staged` is set before the queue's count is read, and the queue counts a list with a memory
    // wait the card runs before its submission reads `STAGED` (all four SeqCst): either this
    // placement sees the list and copies on the CPU, or the list's submission sees these copies
    // staged and records them before its work.
    staged.store(true, Ordering::SeqCst);
    let card = !card_waits();
    if !card {
        // The CPU copies below stage nothing: a submission from now on records a prologue, which
        // waits for this lock, only for writes staged before.
        staged.store(!s.pending.is_empty(), Ordering::Release);
    }
    // SAFETY: the caller's.
    let placed = unsafe { s.place(a, b, len, |at, n| if card { source(at, n) } else { None }) };
    staged.store(!s.pending.is_empty(), Ordering::Release);
    placed
}

/// Stages `bytes`, the title's bytes of window-B range `[b, b + bytes.len())` now, for the card's
/// copy at the next prologue. While a list with a memory wait the card runs is out, they also go
/// to card memory now: the title may release that wait by a later memory write, with no prologue
/// between. Bytes in no bound block are left. Returns the bytes staged.
pub fn stage(b: usize, bytes: &[u8]) -> u64 {
    store(|s| {
        // SAFETY: slabs' CPU mappings are writable for the process.
        unsafe { stage_in(s, &STAGED, crate::d3d12x::queue::card_waits_running, b, bytes) }
    })
}

/// [`stage`] into `s`, `staged` its [`STAGED`] and `card_waits` its `card_waits_running`, with
/// [`place_in`]'s handshake: either this write sees the list counted and goes to card memory now,
/// or the list's submission sees the write staged and records its copy before its work.
///
/// # Safety
/// Each slab's CPU mapping in `s` is writable.
unsafe fn stage_in(
    s: &mut Store,
    staged: &AtomicBool,
    card_waits: impl FnOnce() -> bool,
    b: usize,
    bytes: &[u8],
) -> u64 {
    staged.store(true, Ordering::SeqCst);
    let card_waits = card_waits();
    let n = s.stage(b, bytes);
    if card_waits {
        // The write stays staged too, so card memory still ends at the latest bytes once copies
        // of the range taken earlier have landed.
        for (at, len, slab, offset) in s.held_pieces(b, bytes.len()) {
            // SAFETY: the piece lies in `bytes`; the caller's for the slab.
            unsafe { s.copy_on_cpu(bytes.as_ptr() as usize + (at - b), slab, offset, len) };
        }
    }
    staged.store(!s.pending.is_empty(), Ordering::Release);
    n
}

/// Drops the staged writes not sent yet over `[b, b + len)` (a release); returns how many.
pub fn cancel(b: usize, len: usize) -> u64 {
    store(|s| {
        let gone = s.cancel(b, len);
        STAGED.store(!s.pending.is_empty(), Ordering::Release);
        gone
    })
}

/// The id the next upload will take: every upload taken before a release has an id under it.
pub fn uploads_taken() -> u64 {
    store(|s| s.next_upload)
}

/// Whether every upload with an id under `upto` is done (its prologue finished on the card).
pub fn uploads_done_through(upto: u64) -> bool {
    store(|s| s.done_through(upto))
}

/// Keeps `thing` until the submissions active now have finished, then drops it (on whichever
/// thread retires them: its drop must be quick).
pub fn after_active_submits<T: Send + 'static>(thing: T) {
    crate::d3d12x::sync::retire_submitted(thing);
}

pub fn counts() -> Counts {
    let waiting_bytes = crate::um::geometry_waiting();
    let cold_waiting_bytes = crate::um::cold_geometry_waiting();
    store(|s| Counts {
        pressure: s.budget.pressure,
        starved: s.budget.starved,
        waiting_bytes,
        cold_waiting_bytes,
        bound: s.bound.len() as u64,
        free: s.free.len() as u64,
        pending: s.pending.len() as u64,
        ..s.counts
    })
}

/// Whether writes wait for a prologue. SeqCst: see [`place_in`].
pub(crate) fn staged() -> bool {
    STAGED.load(Ordering::SeqCst)
}

pub(crate) fn waiting_bytes() -> u64 {
    if !staged() {
        return 0;
    }
    store(|s| s.pending.iter().map(|w| w.len() as u64).sum())
}

/// A recorded upload: its staging buffer and id, kept until its prologue finished on the card.
pub(crate) struct Upload {
    id: u64,
    staging: Option<crate::vk::VkBufferAlloc>,
    writes: Vec<Write>,
}

impl Upload {
    pub(crate) fn recorded(&mut self) {
        self.writes = Vec::new();
    }

    pub(crate) fn give_back(mut self) {
        let writes = std::mem::take(&mut self.writes);
        store(|s| {
            s.requeue(self.id, writes);
            STAGED.store(!s.pending.is_empty(), Ordering::Release);
            s.counts.upload_failed += 1;
        });
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let staging = self.staging.take();
        store(|s| {
            s.outstanding.remove(&self.id);
            s.cut.remove(&self.id);
            if let Some(b) = staging {
                s.staging.push(b);
            }
            s.unpark();
        });
    }
}

impl std::fmt::Debug for Upload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Upload").field("id", &self.id).finish()
    }
}

/// One step of an upload's recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// A full memory barrier: every earlier command's reads/writes before copies (leading), or
    /// copies before every later command's reads/writes (trailing).
    FullBarrier,
    /// A copy-to-copy barrier between overlapping writes into the same slab range.
    CopyBarrier,
    /// A copy of `len` bytes from `src` into slab `slab` at `to`.
    Copy { src: Src, slab: u32, to: u64, len: u64 },
}

/// Where a copy reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    /// The upload's staging buffer at this offset: a title write's snapshot.
    Staging(u64),
    /// An identity buffer at this offset: a placed chunk's bytes at window A.
    Title { buffer: u64, offset: u64 },
}

/// The steps of an upload of `writes`, in order: a barrier first (the lane's earlier work, which
/// may read the old bytes, before the copies), a barrier between a copy and an earlier one it
/// overlaps (one copy's regions must not overlap, and the later write wins), and one last (the
/// copies before the work after). The staging buffer holds the title writes' bytes back to back;
/// the second number is their total, the third every byte copied.
fn plan(writes: &[Write]) -> (Vec<Step>, u64, u64) {
    let mut steps = vec![Step::FullBarrier];
    let mut since: Vec<(u32, u64, u64)> = Vec::new();
    let (mut from, mut all) = (0u64, 0u64);
    for w in writes {
        let len = w.len() as u64;
        let end = w.offset + len;
        if since.iter().any(|&(slab, at, e)| slab == w.slab && at < end && w.offset < e) {
            steps.push(Step::CopyBarrier);
            since.clear();
        }
        since.push((w.slab, w.offset, end));
        let src = match w.data {
            Data::Bytes(_) => {
                from += len;
                Src::Staging(from - len)
            }
            Data::Title { buffer, offset, .. } => Src::Title { buffer, offset },
        };
        steps.push(Step::Copy { src, slab: w.slab, to: w.offset, len });
        all += len;
    }
    steps.push(Step::FullBarrier);
    (steps, from, all)
}

/// Records the waiting copies into `cmd` (a prologue's, recorded before the submission it goes
/// with): `None` when none wait, or when the title writes' staging buffer could not be made (they
/// all stay waiting).
pub(crate) fn record(vk: &crate::d3d12x::backend::VkBackend, cmd: crate::vk::ffi::VkCommandBuffer) -> Option<Upload> {
    if !staged() {
        return None;
    }
    if crate::um::joins_binds() {
        crate::um::flush_at_queue_point();
    }
    let (writes, spare, id, buffers) = store(|s| {
        // SAFETY: a waiting piece's chunk is live (a release cancels its piece under this lock);
        // slabs' CPU mappings are writable.
        unsafe { s.reveal_sources(|a, len| crate::um::flush_pending_reveals_overlapping(a, len) == 0) };
        let writes = std::mem::take(&mut s.pending);
        STAGED.store(false, Ordering::Release);
        let total: u64 = writes.iter().filter(|w| !w.is_title()).map(|w| w.len() as u64).sum();
        let spare = (total != 0)
            .then(|| s.staging.iter().position(|b| b.size >= total).map(|i| s.staging.swap_remove(i)))
            .flatten();
        let id = s.next_upload;
        s.next_upload += 1;
        s.outstanding.insert(id);
        let buffers: Vec<u64> = s.slabs.iter().map(|slab| slab.buffer).collect();
        (writes, spare, id, buffers)
    });
    if writes.is_empty() {
        drop(Upload { id, staging: spare, writes });
        return None;
    }
    let (steps, total, all) = plan(&writes);
    let staging = match spare {
        Some(b) => Some(b),
        None if total == 0 => None,
        None => {
            use crate::vk::ffi::{VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT};
            let size = total.max(STAGING_MIN).next_power_of_two();
            match vk.ctx.create_shared_buffer(
                size,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                false,
            ) {
                Ok(b) if !b.mapped.is_null() => Some(b),
                _ => {
                    store(|s| {
                        s.requeue(id, writes);
                        STAGED.store(!s.pending.is_empty(), Ordering::Release);
                        s.counts.upload_failed += 1;
                    });
                    tracing::error!(bytes = total, "pager vram: no staging buffer for the title's writes; they wait for the next prologue");
                    drop(Upload { id, staging: None, writes: Vec::new() });
                    return None;
                }
            }
        }
    };
    if let Some(staging) = &staging {
        let mut at = 0usize;
        for w in &writes {
            if let Data::Bytes(bytes) = &w.data {
                // SAFETY: the staging buffer is mapped for at least `total` bytes and ours until
                // the upload drops, after its prologue finished.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped.add(at), bytes.len()) };
                at += bytes.len();
            }
        }
    }
    crate::d3d12x::pass_time::about(|| "streamed blocks".to_owned());
    crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Uploads);
    crate::d3d12x::pass_time::copied(cmd, all);
    let mut regions: Vec<crate::d3d12x::backend::VkBufferCopy> = Vec::with_capacity(steps.len().min(32));
    let mut cur_pair: Option<(u64, u64)> = None;
    let flush_copies = |pair: &mut Option<(u64, u64)>, regs: &mut Vec<crate::d3d12x::backend::VkBufferCopy>| {
        if let Some((src_buf, dst_buf)) = pair.take()
            && !regs.is_empty()
        {
            // SAFETY: every buffer lives past the prologue (slabs and identity buffers for the
            // process, the staging buffer in the upload), and every region lies in each.
            unsafe { (vk.ctx.dev.cmd_copy_buffer)(cmd, src_buf, dst_buf, regs.len() as u32, regs.as_ptr()) };
            regs.clear();
        }
    };
    for step in steps {
        match step {
            Step::FullBarrier => {
                flush_copies(&mut cur_pair, &mut regions);
                crate::d3d12x::sync::memory_barrier(cmd);
            }
            Step::CopyBarrier => {
                flush_copies(&mut cur_pair, &mut regions);
                crate::d3d12x::barriers::emit(
                    cmd,
                    crate::d3d12x::backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    crate::d3d12x::backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    crate::d3d12x::backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    crate::d3d12x::backend::VK_ACCESS_2_TRANSFER_READ_BIT
                        | crate::d3d12x::backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                );
            }
            Step::Copy { src, slab, to, len } => {
                let (src_buf, src_offset) = match src {
                    Src::Staging(from) => (staging.as_ref().expect("a staging buffer for staged bytes").buffer, from),
                    Src::Title { buffer, offset } => (buffer, offset),
                };
                let dst_buf = buffers[slab as usize];
                if cur_pair != Some((src_buf, dst_buf)) {
                    flush_copies(&mut cur_pair, &mut regions);
                    cur_pair = Some((src_buf, dst_buf));
                }
                regions.push(crate::d3d12x::backend::VkBufferCopy { srcOffset: src_offset, dstOffset: to, size: len });
            }
        }
    }
    flush_copies(&mut cur_pair, &mut regions);
    store(|s| {
        s.counts.uploads += 1;
        s.counts.uploaded_bytes += all;
    });
    Some(Upload { id, staging, writes })
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: usize = 0x1_8000_0000;

    fn slab(memory: u64, buffer: u64) -> Slab {
        Slab { blocks: BLOCKS_PER_SLAB, memory, cpu: 0x7000_0000, buffer, faulted: 0, gone: false, stuck: false }
    }

    fn store_with(bound: &[usize]) -> Store {
        let mut s = Store::default();
        s.add_slab(slab(1, 9));
        for &b in bound {
            let g = s.take(Pressure::Open).unwrap();
            s.bound.insert(b, g);
        }
        s
    }

    #[test]
    fn only_slabs_with_every_block_free_go_back_and_the_kept_free_blocks_stay() {
        let mut s = Store::default();
        for m in 1..=3 {
            s.add_slab(slab(m, m + 100));
        }
        let per = BLOCKS_PER_SLAB as usize;
        // A block of slab 0 bound, one of slab 2 retiring (out of the free list): only slab 1 is
        // all free.
        let g = s.take(Pressure::Open).unwrap();
        assert_eq!(g.slab, 0);
        s.bound.insert(B, g);
        assert!(s.free.remove(&(2, 5)));
        assert_eq!(take_free_slabs(&mut s, 0, 8), [(2, 102)]);
        assert_eq!(s.free.len(), 3 * per - 2 - per);
        assert!(s.slabs[1].gone && !s.slabs[2].gone);
        assert_eq!((s.counts.slabs_freed, s.counts.slab_bytes), (1, 2 * SLAB as u64));
        assert!(take_free_slabs(&mut s, 0, 8).is_empty(), "a slab goes once");
        // Slab 2 all free again: kept while the free blocks would fall under `keep`.
        s.free.insert((2, 5));
        assert!(take_free_slabs(&mut s, per, 8).is_empty());
        assert_eq!(take_free_slabs(&mut s, 0, 8), [(3, 103)]);
        // A bind never takes a block of a slab gone.
        while let Some(g) = s.take(Pressure::Open) {
            assert_eq!(g.slab, 0);
        }
    }

    #[test]
    fn a_write_is_staged_only_where_a_bound_block_holds_it_and_split_at_block_ends() {
        // Blocks at B and B + 2 blocks: the block between is RAM.
        let mut s = store_with(&[B, B + 2 * BLOCK]);
        let bytes: Vec<u8> = (0..=255u8).cycle().take(3 * BLOCK).collect();
        let staged = s.stage(B + BLOCK - 16, &bytes[..2 * BLOCK]);
        assert_eq!(staged, 16 + (BLOCK as u64 - 16), "the block's tail and the third block's head");
        let ends: Vec<(usize, u32, u64, usize)> =
            s.pending.iter().map(|w| (w.b, w.slab, w.offset, w.len())).collect();
        assert_eq!(
            ends,
            [(B + BLOCK - 16, 0, BLOCK as u64 - 16, 16), (B + 2 * BLOCK, 0, BLOCK as u64, BLOCK - 16)]
        );
        let Data::Bytes(kept) = &s.pending[1].data else { panic!("a title write stages its bytes") };
        assert_eq!(kept[..4], bytes[BLOCK + 16..BLOCK + 20], "the bytes as they were when staged");
        assert_eq!(s.stage(B + BLOCK, &bytes[..BLOCK]), 0, "a RAM block stages nothing");
        assert_eq!(s.cancel(B + 2 * BLOCK + 100, 1), 1, "a release drops the writes it overlaps");
        assert_eq!(s.pending.len(), 1);
    }

    #[test]
    fn an_upload_is_fenced_before_and_after_and_between_overlapping_copies() {
        let w = |slab, offset, len| Write { b: 0, slab, offset, data: Data::Bytes(vec![0; len]) };
        let title = |slab, offset, len| Write {
            b: 0,
            slab,
            offset,
            data: Data::Title { a: 0x1000, buffer: 7, offset: 0x40, len: len as usize },
        };
        let (steps, total, all) =
            plan(&[w(0, 0, 16), title(1, 0, 16), w(0, 32, 8), title(0, 8, 8), w(0, 100, 4), w(1, 4, 4)]);
        use Step::*;
        let t = Src::Title { buffer: 7, offset: 0x40 };
        assert_eq!(
            steps,
            [
                FullBarrier,
                Copy { src: Src::Staging(0), slab: 0, to: 0, len: 16 },
                Copy { src: t, slab: 1, to: 0, len: 16 },
                Copy { src: Src::Staging(16), slab: 0, to: 32, len: 8 },
                CopyBarrier,
                Copy { src: t, slab: 0, to: 8, len: 8 },
                Copy { src: Src::Staging(24), slab: 0, to: 100, len: 4 },
                Copy { src: Src::Staging(28), slab: 1, to: 4, len: 4 },
                FullBarrier,
            ]
        );
        assert_eq!((total, all), (32, 56), "only title writes take staging room");
    }

    #[test]
    fn a_placed_piece_waits_for_the_card_only_under_an_identity_buffer_and_with_no_card_memory_wait() {
        let a: Vec<u8> = (0..=255u8).cycle().take(3 * BLOCK).collect();
        let a0 = a.as_ptr() as usize;
        // An identity buffer (7) covers A's first block only.
        let source = |at: usize, len: usize| (at + len <= a0 + BLOCK).then_some((7, (at - a0) as u64));
        // Blocks at B and B + 2 blocks in card memory (slab blocks 0 and 1); the block between is
        // RAM. The chunk runs from block 0's last 16 bytes, across the RAM block, to block 2's
        // first 16. `card_waits` is what the queue's count says.
        let place = |card_waits: bool| {
            let mut card = vec![0u8; 2 * BLOCK];
            let mut s = store_with(&[B, B + 2 * BLOCK]);
            s.slabs[0].cpu = card.as_mut_ptr() as usize;
            s.slabs[0].faulted = u32::MAX;
            let staged = AtomicBool::new(false);
            let count = || {
                assert!(staged.load(Ordering::SeqCst), "shown staged before the count is read");
                card_waits
            };
            // SAFETY: the A range lies in `a`, the card copy in `card`.
            let placed = unsafe { place_in(&mut s, &staged, count, a0 + BLOCK - 16, B + BLOCK - 16, BLOCK + 32, source) };
            (s, card, placed, staged.into_inner())
        };

        let (mut s, card, placed, staged) = place(false);
        assert_eq!(placed, Placed { card: 16, cpu: 16, outside: BLOCK as u64 });
        assert!(staged, "the next submission records the card's copy");
        assert_eq!(
            s.pending,
            [Write {
                b: B + BLOCK - 16,
                slab: 0,
                offset: BLOCK as u64 - 16,
                data: Data::Title { a: a0 + BLOCK - 16, buffer: 7, offset: BLOCK as u64 - 16, len: 16 },
            }]
        );
        assert!(card[BLOCK - 16..BLOCK].iter().all(|&b| b == 0), "the card's piece is not copied on the CPU");
        assert_eq!(card[BLOCK..BLOCK + 16], a[2 * BLOCK..2 * BLOCK + 16], "the piece no identity buffer covers is");
        assert_eq!(s.cancel(B + BLOCK - 1, 1), 1, "a release drops the waiting piece");
        assert!(s.pending.is_empty());

        // A list waiting on memory on the card may run: nothing waits for a prologue.
        let (s, card, placed, staged) = place(true);
        assert_eq!(placed, Placed { card: 0, cpu: 32, outside: BLOCK as u64 });
        assert!(s.pending.is_empty(), "no piece waits for the card");
        assert!(!staged);
        assert_eq!(card[BLOCK - 16..BLOCK], a[BLOCK - 16..BLOCK], "the piece under the identity buffer is copied now");
        assert_eq!(card[BLOCK..BLOCK + 16], a[2 * BLOCK..2 * BLOCK + 16]);
    }

    #[test]
    fn unbound_card_memory_is_reused_only_after_the_uploads_taken_before_are_done() {
        let mut s = store_with(&[B]);
        let free = s.free.len();
        s.outstanding.extend([3, 5]);
        s.next_upload = 6;
        let g = s.bound.remove(&B).unwrap();
        s.counts.retiring = 1;
        s.parked.push((g, 6));
        s.unpark();
        assert_eq!(s.free.len(), free, "uploads 3 and 5 may still write it");
        s.outstanding.remove(&3);
        s.unpark();
        assert_eq!(s.free.len(), free);
        s.outstanding.remove(&5);
        s.unpark();
        assert_eq!((s.free.len(), s.counts.retiring), (free + 1, 0));
        assert!(s.done_through(6));
        s.outstanding.insert(6);
        assert!(s.done_through(6), "an upload taken after does not hold it");
    }
}

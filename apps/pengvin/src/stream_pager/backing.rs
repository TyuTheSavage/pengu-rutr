//! The pager's backing, made once and kept (NV05 static windows).
//!
//! The windows are backed in blocks of [`GRAIN`] bytes, aligned to window A's base: the first
//! commit that touches a block makes one provider pool for it and shows it at A and at B (each
//! show bound at once), and from then on the block stays made and shown for the life of the
//! process. A decommit only tells what was made from those bytes that they went (ray-tracing
//! structures, our images) and hands the extent back to the allocator; a later commit over
//! backed blocks makes no provider, driver or kernel call. Once the footprint stops growing the
//! pager makes no pool, show, hide or bind call at all, so the card's page tables over the
//! windows stop changing.
//!
//! Every block made of a pool is shown at B, whatever kind of chunk made it: the allocator packs
//! the CPU's (virtual) chunks from the bottom of the window and the GPU's (physical) from the top,
//! so blocks are of one kind but where the two meet. With card memory the allocator
//! keeps the kinds in blocks of their own, and a block of placed chunks is shown whole and its
//! B view bound to card memory once ([`ProviderBacking::place_in_vram`]); it is unbound before
//! its views go, or when RAM chunks take it over idle.
//!
//! A reused extent holds what its last user left in it, as the title's own pager hands out
//! recycled pool pages; a block's first commit holds zeros (a new pool).
//!
//! The footprint is held to a soft cap: past it, a commit that needs new blocks first gives back
//! the blocks no extent uses, those idle longest first (hidden at both windows, pool freed), and
//! when that is not enough it goes past the cap, counted, rather than be refused.

use super::{BTreeMap, Host, PAGE, StreamPagerOwner};
use crate::title::assets;
use std::ops::Range;
use std::time::Instant;
use pengvin_game::pager::Kind;
use pengvin_gpu::{gpu_only, host_rt::Hider, pager_vram::Pressure, um};
use pengvin_linux::mem;

/// The backing block: one provider pool, one driver page of the patched RADV (its pools are
/// made of pages of `um`'s 2 MiB grain), shown whole at A and B.
pub(crate) const GRAIN: usize = 2 << 20;

pub(crate) trait Views {
    fn pool(&mut self, len: usize) -> Option<u32>;
    /// A block's pool whose one memory is the card's, while the card has room for it.
    fn card_block(&mut self) -> Option<u32>;
    /// Whether a block's pool got its one memory on the card.
    fn lives_on_card(&self, pool: u32) -> bool;
    fn shared_streaming_pool(&mut self, _len: usize) -> Option<u32> {
        None
    }
    /// Shows bytes `[offset, offset + len)` of `pool` at `at`.
    fn show(&mut self, pool: u32, offset: usize, at: usize, len: usize) -> bool;
    fn show_later(&mut self, pool: u32, offset: usize, at: usize, len: usize) -> bool {
        self.show(pool, offset, at, len)
    }
    fn card_needs(&mut self, _at: usize, _len: usize) {}
    fn hide(&mut self, at: usize, len: usize) -> bool;
    fn discard(&mut self, pool: u32);
    /// The title let `[at, at + len)` of a view go, though it stays shown: what was made from
    /// those bytes ends, as at an unmapping; our images there are told when `images` (window B's
    /// are told by the allocation table's return, `PagerAllocations::retire`).
    fn let_go(&mut self, at: usize, len: usize, images: bool);
    /// The title was handed `[at, at + len)` of a view again over kept backing, as at a mapping.
    fn handed_again(&mut self, at: usize, len: usize);
    fn commit_ram(&mut self, _at: usize, _len: usize) -> bool {
        false
    }
    fn free_ram(&mut self, _at: usize, _len: usize) -> bool {
        false
    }
    fn keep_from_card(&mut self, _at: usize, _len: usize, _kept: bool) {}
    /// Moves the card's view of the whole block at window-B address `b` (shown at B) to card
    /// memory.
    fn bind_vram(&mut self, b: usize) -> pengvin_gpu::pager_vram::Bind;
    fn bind_live(&mut self, a: usize, b: usize) -> pengvin_gpu::pager_vram::Bind;
    /// Shows the card the block's RAM again at `b`; false when the card memory would not go.
    fn unbind_vram(&mut self, b: usize) -> bool;
    fn unbind_many(&mut self, blocks: &[usize]) -> Vec<bool> {
        blocks.iter().map(|&b| self.unbind_vram(b)).collect()
    }
    fn shows_whole(&self) -> bool {
        false
    }
    /// Window-B addresses of bound blocks in the slab chosen for evacuation under `Pressure::Drain`.
    fn drain_vram_blocks(&self) -> Vec<usize> {
        Vec::new()
    }
}

pub(crate) struct UnifiedMemory;

/// Pools made ahead by a thread of ours (`StockPlan::refill`), 64 KiB and block-sized, so that a commit
/// on a title thread takes one and only maps it: making a pool asks the driver for its pages and
/// maps its store for the CPU, which on the title's thread under its pager lock held the other
/// title threads (bench 20261209-235023: 81 ms of each 100 ms of hitch frames).
static STOCK: std::sync::Mutex<[Vec<u32>; 2]> = std::sync::Mutex::new([Vec::new(), Vec::new()]);
/// Blocks in card memory made ahead the same way, where the card's blocks live there.
static CARD_STOCK: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
const CARD_AHEAD: usize = 32;

/// Bytes the card is short of for the blocks made ahead. While it is, idle blocks there are given back
/// and none are made ahead.
pub(super) fn card_shortage() -> usize {
    um::card_home_shortage((CARD_AHEAD * GRAIN) as u64) as usize
}

pub(super) fn stray_limit() -> usize {
    const AT_ONCE: usize = 8;
    if um::home_fits((AT_ONCE * GRAIN) as u64) { AT_ONCE } else { 0 }
}

fn make_card_block() -> Option<u32> {
    um::pool(GRAIN as u64, true, true, um::Origin::TitlePages).map(|(id, _)| id)
}

/// Pools taken from the stock, and made on the spot because it was empty.
static STOCK_TAKEN: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn stock_slot(len: usize) -> Option<usize> {
    match len {
        PAGE => Some(0),
        GRAIN => Some(1),
        _ => None,
    }
}

/// Upper targets for the steady reserve: 64 KiB pools for the sparse pages of
/// reserved ranges (about two seconds of the first stop's), and 128 blocks for the blocks title
/// threads make past what is grown at load.
pub(crate) const STOCK_TARGET: [usize; 2] = [2048, 128];

/// A block's part of a run of reserved pages goes through a block not made yet when it fills at
/// least this many of the block's 32 pages (a quarter): at the first stop of the bench of
/// 20261210-010019, blocks made whole for 1 to 3 mapped pages held 4.3 GiB of the 6.1 GiB of
/// blocks with reserved pages, for about 180 MiB of pages; blocks with 8 or more held 1.2 GiB
/// for about 670 MiB.
const DENSE: usize = 8;

/// Only the pool maker changes the target. An empty stock before its first fill is
/// expected. After that, a burst consuming half of either reserve within a poll
/// doubles that reserve for the rest of the run. No live pools are taken back.
pub(super) struct StockPlan {
    budget: pengvin_gpu::pager_vram::StockBudget,
    target: [usize; 2],
    started: bool,
    adaptive: bool,
    previous_blocks: Option<usize>,
}

impl StockPlan {
    pub(super) fn new(adaptive: bool) -> Self {
        let target = if adaptive { [512, 64] } else { STOCK_TARGET };
        Self { budget: Default::default(), target, started: false, adaptive, previous_blocks: None }
    }

    fn refill_target(&mut self, have: [usize; 2]) -> [usize; 2] {
        if self.started {
            for ((target, left), max) in self.target.iter_mut().zip(have).zip(STOCK_TARGET) {
                if left <= *target / 2 {
                    *target = (*target * 2).min(max);
                }
            }
        }
        self.started = true;
        self.target
    }

    pub(super) fn refill(&mut self, extra_blocks: usize, integrated: bool) -> bool {
        let have = stock_levels();
        let idle = have[0] * PAGE + have[1] * GRAIN;
        let budget = self.budget.limit(idle, integrated);
        let [pages, blocks] = self.refill_target(have);
        let page_limit = pages.min(budget / 2 / PAGE);
        let block_limit = (budget - page_limit * PAGE) / GRAIN;
        self.started = page_limit == pages && block_limit >= blocks;
        if have[0] > page_limit || have[1] > block_limit {
            let unused = {
                let mut stock = STOCK.lock().unwrap_or_else(|e| e.into_inner());
                let mut trim = |slot: usize, limit: usize| {
                    let keep = stock[slot].len().min(limit);
                    stock[slot].split_off(keep)
                };
                [trim(0, page_limit), trim(1, block_limit)]
            };
            for id in unused.into_iter().flatten() {
                um::pool_gone(id);
            }
        }
        let mut made = false;
        let mut target = [page_limit, (blocks + extra_blocks).min(block_limit)];
        let mut available = have[1].min(block_limit);
        if let Some(previous) = self.previous_blocks {
            let demand = previous.saturating_sub(have[1]);
            let reserve = (blocks / 4).max(demand.saturating_mul(2));
            let step = demand.clamp(1, blocks / 16);
            target[1] = target[1].min(reserve).min(have[1] + step);
        }
        for (slot, len) in [(0, PAGE), (1, GRAIN)] {
            for _ in have[slot]..target[slot] {
                let Some((id, _)) = um::pool(len as u64, false, true, um::Origin::TitlePages) else {
                    break;
                };
                STOCK.lock().unwrap_or_else(|e| e.into_inner())[slot].push(id);
                made = true;
                if slot == 1 {
                    available += 1;
                }
            }
        }
        let ready = CARD_STOCK.lock().unwrap_or_else(|e| e.into_inner()).len();
        for _ in ready..if um::shared() { CARD_AHEAD } else { 0 } {
            if card_shortage() != 0 {
                break;
            }
            let Some(id) = make_card_block() else { break };
            CARD_STOCK.lock().unwrap_or_else(|e| e.into_inner()).push(id);
        }
        if self.previous_blocks.is_some() || (self.adaptive && extra_blocks != 0 && !integrated && available > blocks) {
            self.previous_blocks = Some(available);
        }
        made && (self.previous_blocks.is_none() || available < blocks / 8 || have[0] < page_limit)
    }
}

/// What a page of a recorded mapping cost: backed through blocks shown already (no call), a
/// kept page pool handed again, backed through blocks shown or made for it, or let go.
#[derive(Clone, Copy)]
enum MapPart {
    Block,
    Kept,
    Made,
    LetGo,
    Pool,
}

/// Pages and ns by [`MapPart`].
static MAP_TIMES: [[std::sync::atomic::AtomicU64; 2]; 5] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 5];

fn map_time(part: MapPart, pages: u64, started: std::time::Instant) {
    let t = &MAP_TIMES[part as usize];
    t[0].fetch_add(pages, std::sync::atomic::Ordering::Relaxed);
    t[1].fetch_add(
        started.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Pages and ns of recorded mappings by part: block, kept, made, let go, pool (totals).
pub(crate) fn map_times() -> [[u64; 2]; 5] {
    MAP_TIMES.each_ref().map(|t| {
        t.each_ref()
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
    })
}

/// Adds `page` of the reserved range at `start` to the last run when it follows it, else starts
/// a run.
fn push_run(runs: &mut Vec<(usize, usize, usize)>, start: usize, page: usize) {
    match runs.last_mut() {
        Some((s, first, pages)) if *s == start && *first + *pages * PAGE == page => *pages += 1,
        _ => runs.push((start, page, 1)),
    }
}

fn stock_levels() -> [usize; 2] {
    STOCK.lock().unwrap_or_else(|e| e.into_inner()).each_ref().map(Vec::len)
}

/// Pools in the stock now, and the totals taken from it and made on the spot.
pub(crate) fn stock_counts() -> ([usize; 2], [u64; 2]) {
    (
        stock_levels(),
        STOCK_TAKEN
            .each_ref()
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed)),
    )
}

impl Views for UnifiedMemory {
    fn shared_streaming_pool(&mut self, len: usize) -> Option<u32> {
        um::shared_streaming_pool(len as u64)
    }

    fn pool(&mut self, len: usize) -> Option<u32> {
        if let Some(slot) = stock_slot(len)
            && let Some(id) = STOCK.lock().unwrap_or_else(|e| e.into_inner())[slot].pop()
        {
            STOCK_TAKEN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(id);
        }
        STOCK_TAKEN[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        um::pool(len as u64, false, true, um::Origin::TitlePages).map(|(id, _)| id)
    }

    fn card_block(&mut self) -> Option<u32> {
        let ready = CARD_STOCK.lock().unwrap_or_else(|e| e.into_inner()).pop();
        ready.or_else(make_card_block)
    }

    fn lives_on_card(&self, pool: u32) -> bool {
        um::lives_on_card(pool)
    }

    /// The CPU's view is mapped at once; the card's is staged for the next queue point (the
    /// title's next submission binds it before its work runs), as the stock pager's page-mapping
    /// copies were applied by our queue and not on the title's thread under its pager lock.
    fn show(&mut self, pool: u32, offset: usize, at: usize, len: usize) -> bool {
        um::defer_in_order(|| um::show_pages(pool, offset as u64, len, at))
    }

    fn show_later(&mut self, pool: u32, offset: usize, at: usize, len: usize) -> bool {
        if um::joins_binds() {
            return self.show(pool, offset, at, len);
        }
        um::show_pages_later(pool, offset as u64, len, at)
    }

    fn card_needs(&mut self, at: usize, len: usize) {
        um::card_needs(at, len);
    }

    fn hide(&mut self, at: usize, len: usize) -> bool {
        um::hide_pages(at, len, Hider::Release)
            // A refused CPU map may have installed some store rows before UM recorded the view.
            && mem::unmap(at, len).is_ok()
            && um::flush_pending_reveals_overlapping(at, len) == 0
    }

    fn discard(&mut self, pool: u32) {
        um::pool_gone(pool);
    }

    fn let_go(&mut self, at: usize, len: usize, images: bool) {
        pengvin_gpu::host_rt::release_range(
            at as u64,
            len as u64,
            pengvin_gpu::host_rt::Freed::Pages(Hider::Release),
        );
        if images {
            pengvin_gpu::texture_unmapped(at as u64, len as u64);
        }
    }

    fn handed_again(&mut self, at: usize, len: usize) {
        um::notify_mapped(at as u64, len as u64);
    }

    fn commit_ram(&mut self, at: usize, len: usize) -> bool {
        mem::commit(at, len, mem::Access::ReadWrite)
            .inspect_err(|why| tracing::error!(at = format_args!("{at:#x}"), len, %why, "stream pager: RAM for the CPU's chunks was refused"))
            .is_ok()
    }

    fn free_ram(&mut self, at: usize, len: usize) -> bool {
        mem::decommit(at, len).is_ok()
    }

    fn keep_from_card(&mut self, at: usize, len: usize, kept: bool) {
        um::keep_from_card(at, len, kept);
    }

    fn bind_vram(&mut self, b: usize) -> pengvin_gpu::pager_vram::Bind {
        pengvin_gpu::pager_vram::bind(b)
    }

    fn bind_live(&mut self, a: usize, b: usize) -> pengvin_gpu::pager_vram::Bind {
        super::vram::bind_live(a, b)
    }

    fn unbind_vram(&mut self, b: usize) -> bool {
        shows_ram(b, pengvin_gpu::pager_vram::unbind(b))
    }

    fn unbind_many(&mut self, blocks: &[usize]) -> Vec<bool> {
        blocks.iter().zip(pengvin_gpu::pager_vram::unbind_all(blocks)).map(|(&b, unbound)| shows_ram(b, unbound)).collect()
    }

    fn shows_whole(&self) -> bool {
        um::shows_whole_blocks()
    }

    fn drain_vram_blocks(&self) -> Vec<usize> {
        pengvin_gpu::pager_vram::drain_slab_blocks()
    }
}

fn shows_ram(b: usize, unbound: pengvin_gpu::pager_vram::Unbound) -> bool {
    match unbound {
        pengvin_gpu::pager_vram::Unbound::Restored => true,
        pengvin_gpu::pager_vram::Unbound::Refused => false,
        pengvin_gpu::pager_vram::Unbound::NotBound => {
            // The backing's account and the card memory's disagree: the card shows RAM there,
            // which is what an unbind wants, but a bind was lost somewhere.
            tracing::error!(
                b = format_args!("{b:#x}"),
                "stream pager: a block marked in card memory had none bound"
            );
            true
        }
    }
}

#[derive(Clone)]
struct Mapping {
    len: usize,
    /// A range of the title's GPU sub-allocator: its address only, backed page by page as the
    /// title records mappings of it (`map_pages`), as the stock pager mapped pool pages there.
    reserved: bool,
    /// The 64 KiB pages of a reserved range the title mapped, by index from its start.
    mapped: std::collections::BTreeSet<u32>,
}

/// One page pool of a reserved range.
#[derive(Clone, Copy, Debug)]
struct PagePool {
    pool: u32,
    live: bool,
    idle_since: u64,
}

/// One backing block.
#[derive(Clone, Copy, Debug)]
struct Block {
    pool: Option<u32>,
    /// The pool's one memory is the card's.
    homed: bool,
    shared_streaming: bool,
    /// 64 KiB pages of live extents in it.
    live: u32,
    /// When it last became unused, by the backing's own clock.
    idle_since: u64,
    /// The kind of the commit that made it (with card memory on, of its last commit: one kind's
    /// live pages at a time).
    kind: Kind,
    /// The card reads card memory under it, not its pool (placed chunks).
    vram: bool,
    /// Kept with its pool until teardown, and passed over by hand-outs ([`Host::refuses`]): its
    /// views could not be taken away, the driver would not take its card memory back, or the
    /// driver refused to bind card memory under it (which may still land).
    stuck: bool,
    /// Its 64 KiB pages shown at A and B (bit per page): a block's pool is made whole, and shown
    /// where hand-outs are committed and where reserved ranges map pages, then kept shown.
    shown: u32,
    /// Whether anything was ever committed in it (a block grown ahead may never be).
    used: bool,
    /// When it last held no live page (made, or its last live page dropped); `None` while it holds
    /// any. A block of placed chunks empty for [`VRAM_IDLE`] gives its card memory back
    /// ([`ProviderBacking::reclaim_vram`]).
    emptied: Option<Instant>,
    /// Its card memory was given back by [`ProviderBacking::reclaim_vram`] and not bound since.
    reclaimed: bool,
}

/// How long a block of placed chunks stays bound to card memory with no live chunk before
/// [`ProviderBacking::reclaim_vram`] gives that memory back. Long against any submission (the
/// card cannot still read a chunk released that long ago) and against the title's churn: a
/// block emptied and filled again within it keeps its card memory and binds nothing.
pub(crate) const VRAM_IDLE: std::time::Duration = std::time::Duration::from_secs(10);

/// How long no bind is asked of the driver after it refused one: placed chunks' blocks stay in RAM
/// meanwhile. A refusal that lasts (no room for the redirect under memory pressure) then sticks one
/// block a pause, not every block one hand-out tries on its way through the window.
pub(crate) const VRAM_BIND_PAUSE: std::time::Duration = std::time::Duration::from_secs(10);

pub(crate) struct ProviderBacking<V = UnifiedMemory> {
    views: V,
    cpu: Range<usize>,
    card: Range<usize>,
    live: BTreeMap<usize, Mapping>,
    blocks: BTreeMap<usize, Block>,
    /// Bytes of the blocks and page pools made now.
    backed: usize,
    /// 64 KiB pools of single pages of reserved ranges, by window-A address. None is made any
    /// more (reserved pages are backed through blocks); kept for the trimmer and for showing a
    /// block over one.
    pages: BTreeMap<usize, PagePool>,
    cap: usize,
    clock: u64,
    rollback_failed: bool,
    reserve_next: bool,
    /// Placed chunks' blocks are bound to card memory at B.
    vram: bool,
    cpu_in_ram: bool,
    /// Blocks for the card are card memory, at A and B alike.
    homed: bool,
    /// When the driver last refused a bind ([`VRAM_BIND_PAUSE`]).
    bind_refused: Option<Instant>,
    counts: BackingCounts,
    /// Pools the trimmer is hiding outside the owner's lock.
    retiring: std::sync::Arc<Retiring>,
}

/// What the backing did since it was made, for the `stats: pager` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BackingCounts {
    /// Pools made (one per backing block) and pools given back.
    pub made: u64,
    pub gone: u64,
    /// Pools the provider refused to make.
    pub refused_pools: u64,
    /// Views the provider refused to show or to hide.
    pub refused_shows: u64,
    pub refused_hides: u64,
    /// Provider calls of the backing: pools made and given back, shows and hides.
    pub calls: u64,
    /// Commits served from kept backing alone (no call), and commits that made blocks.
    pub kept_commits: u64,
    pub growing_commits: u64,
    /// Commits that met the cap, blocks given back for it, and commits that went past it (the
    /// cap is soft: the commit is made all the same).
    pub cap_hits: u64,
    pub evicted: u64,
    pub cap_refused: u64,
    /// Extents committed now, and their bytes.
    pub live: u64,
    pub live_bytes: u64,
    /// Backing blocks now, their bytes, those made for GPU chunks, and those kept for good.
    pub backed_blocks: u64,
    pub backed_bytes: u64,
    pub backed_gpu_bytes: u64,
    pub backed_ram_bytes: u64,
    pub stuck: u64,
    /// The cap on backed bytes.
    pub cap: u64,
    /// Whether a failed rollback sealed further commitments.
    pub sealed: bool,
    /// Reserved ranges made (address only), and their pages mapped now.
    pub reserved_commits: u64,
    pub reserved_mapped_pages: u64,
    /// Page pools made for reserved ranges (kept), now.
    pub page_pools: u64,
    /// Blocks made and shown whole ahead of the hand-outs, at load.
    pub pregrown: u64,
    /// Bytes backed now by what they hold: blocks never used (grown ahead), blocks idle after
    /// use, blocks with live hand-outs only, blocks with mapped reserved pages, page pools.
    pub footprint: [u64; 5],
    /// Blocks with mapped reserved pages by how many (1, 2-3, 4-7, 8-15, 16-31, 32): blocks,
    /// reserved pages, and of the blocks those that also hold other live pages.
    pub reserved_blocks: [[u64; 3]; 6],
    /// Blocks now by kind (CPU, placed, range), and of them those in card memory.
    pub kinds: [u64; 3],
    pub vram_blocks: u64,
    /// Card memory binds and unbinds of blocks (totals), binds that failed (with no card memory,
    /// or within [`VRAM_BIND_PAUSE`], the block stays in RAM; refused by the driver, the block is
    /// stuck and the commit refused), unbinds that failed (the block is stuck), and commits
    /// refused because their block held live pages of the other memory.
    pub vram_binds: u64,
    pub vram_unbinds: u64,
    pub vram_bind_failed: u64,
    pub vram_unbind_failed: u64,
    pub vram_mixed: u64,
    /// Blocks of placed chunks unbound by [`ProviderBacking::reclaim_vram`] (total), and of
    /// them blocks bound again since (a commit came back to a reclaimed block).
    pub vram_reclaimed: u64,
    pub vram_rebound: u64,
}

impl<V: Views> ProviderBacking<V> {
    fn new(
        views: V,
        cpu: Range<usize>,
        card: Range<usize>,
        cap: usize,
    ) -> Result<Self, &'static str> {
        let len = cpu
            .end
            .checked_sub(cpu.start)
            .ok_or("reversed CPU window")?;
        let card_len = card
            .end
            .checked_sub(card.start)
            .ok_or("reversed card window")?;
        if len == 0 || card_len != len {
            return Err("empty or unequal windows");
        }
        if !(cpu.start | card.start | len).is_multiple_of(PAGE) {
            return Err("window base or size is not pager-page aligned");
        }
        if cpu != card && cpu.start < card.end && card.start < cpu.end {
            return Err("distinct windows overlap");
        }
        Ok(Self {
            views,
            cpu,
            card,
            live: BTreeMap::new(),
            blocks: BTreeMap::new(),
            backed: 0,
            pages: BTreeMap::new(),
            cap: cap.max(GRAIN),
            clock: 0,
            rollback_failed: false,
            reserve_next: false,
            vram: false,
            cpu_in_ram: false,
            homed: false,
            bind_refused: None,
            counts: BackingCounts::default(),
            retiring: std::sync::Arc::default(),
        })
    }

    /// What the backing did and holds now.
    pub(crate) fn counts(&self) -> BackingCounts {
        let mut counts = BackingCounts {
            live: self.live.len() as u64,
            sealed: self.rollback_failed,
            cap: self.cap as u64,
            ..self.counts
        };
        // What the blocks hold: reserved pages mapped in each block (those holding any), and the
        // rest by use, for the stats line's footprint.
        let mut reserved: BTreeMap<usize, u32> = BTreeMap::new();
        if counts.reserved_commits != 0 {
            for (&start, mapping) in self.live.iter().filter(|(_, m)| m.reserved) {
                counts.reserved_mapped_pages += mapping.mapped.len() as u64;
                for &index in &mapping.mapped {
                    let at = start + index as usize * PAGE;
                    *reserved.entry(self.blocks_of(at, PAGE).start).or_default() += 1;
                }
            }
        }
        for (&index, block) in &self.blocks {
            let bytes = self.block_range(index).len() as u64;
            counts.backed_blocks += 1;
            counts.backed_bytes += bytes;
            if block.kind == Kind::Gpu {
                counts.backed_gpu_bytes += bytes;
            }
            if block.pool.is_none() {
                counts.backed_ram_bytes += bytes;
            }
            counts.stuck += u64::from(block.stuck);
            counts.kinds[block.kind.class()] += 1;
            counts.vram_blocks += u64::from(block.vram);
            match reserved.get(&index) {
                Some(&pages) => {
                    let bucket = (32 - pages.max(1).leading_zeros() as usize - 1).min(5);
                    counts.reserved_blocks[bucket][0] += 1;
                    counts.reserved_blocks[bucket][1] += u64::from(pages);
                    counts.reserved_blocks[bucket][2] += u64::from(block.live > pages);
                    counts.footprint[3] += bytes;
                }
                None if block.live > 0 => counts.footprint[2] += bytes,
                None if block.used => counts.footprint[1] += bytes,
                None => counts.footprint[0] += bytes,
            }
        }
        counts.footprint[4] = (self.pages.len() * PAGE) as u64;
        counts.page_pools = self.pages.len() as u64;
        counts.backed_bytes += (self.pages.len() * PAGE) as u64;
        counts.backed_gpu_bytes += (self.pages.len() * PAGE) as u64;
        counts
    }

    /// The window A range of block `index`.
    fn block_range(&self, index: usize) -> Range<usize> {
        let start = self.cpu.start + index * GRAIN;
        start..(start + GRAIN).min(self.cpu.end)
    }

    /// The blocks `[at, at + len)` lies in.
    fn blocks_of(&self, at: usize, len: usize) -> Range<usize> {
        (at - self.cpu.start) / GRAIN..(at + len - self.cpu.start).div_ceil(GRAIN)
    }

    fn twin(&self, at: usize) -> usize {
        self.card.start + (at - self.cpu.start)
    }

    fn handed_again(&mut self, at: usize, len: usize) {
        self.views.handed_again(at, len);
        let twin = self.twin(at);
        if twin != at {
            self.views.handed_again(twin, len);
        }
    }

    fn let_go(&mut self, at: usize, len: usize) {
        self.views.let_go(at, len, true);
        let twin = self.twin(at);
        if twin != at {
            self.views.let_go(twin, len, false);
        }
    }

    fn show_both(&mut self, pool: u32, offset: usize, at: usize, len: usize, later: bool) -> Result<(), bool> {
        let twin = self.twin(at);
        let shown_cpu = if later && twin != at {
            self.counts.calls += 1;
            let shown = self.views.show_later(pool, offset, at, len);
            self.counts.refused_shows += u64::from(!shown);
            shown
        } else {
            self.show(pool, offset, at, len)
        };
        let tried_twin = shown_cpu && twin != at;
        if shown_cpu && (!tried_twin || self.show(pool, offset, twin, len)) {
            return Ok(());
        }
        let hidden_twin = !tried_twin || self.hide(twin, len);
        let hidden = self.hide(at, len) && hidden_twin;
        if !hidden {
            self.rollback_failed = true;
            tracing::error!(at, len, pool, "stream pager could not roll back a view");
        }
        Err(hidden)
    }

    fn show(&mut self, pool: u32, offset: usize, at: usize, len: usize) -> bool {
        self.counts.calls += 1;
        let shown = self.views.show(pool, offset, at, len);
        self.counts.refused_shows += u64::from(!shown);
        shown
    }

    fn hide(&mut self, at: usize, len: usize) -> bool {
        self.counts.calls += 1;
        let hidden = self.views.hide(at, len);
        self.counts.refused_hides += u64::from(!hidden);
        hidden
    }

    fn discard(&mut self, pool: u32) {
        self.counts.calls += 1;
        self.views.discard(pool);
        self.counts.gone += 1;
    }

    /// Makes block `index`'s pool (shown nowhere yet: [`Self::show_part`] shows it).
    fn make(&mut self, index: usize, kind: Kind) -> bool {
        let len = self.block_range(index).len();
        let shared = self.wants_vram(kind).then(|| self.views.shared_streaming_pool(len)).flatten();
        let pool = if self.wants_ram(kind) {
            None
        } else {
            self.counts.calls += 1;
            let made = if len == GRAIN && self.wants_home(kind) {
                self.views.card_block()
            } else {
                shared.or_else(|| self.views.pool(len))
            };
            let Some(pool) = made else {
                self.counts.refused_pools += 1;
                return false;
            };
            self.counts.made += 1;
            Some(pool)
        };
        self.backed += len;
        self.blocks.insert(
            index,
            Block {
                pool,
                homed: self.homed && pool.is_some_and(|pool| self.views.lives_on_card(pool)),
                shared_streaming: shared.is_some(),
                live: 0,
                idle_since: self.clock,
                kind,
                vram: false,
                stuck: false,
                shown: 0,
                used: false,
                emptied: Some(Instant::now()),
                reclaimed: false,
            },
        );
        true
    }

    /// Binds placed chunks' blocks to card memory at B from now on:
    /// only before any block is made, and only with distinct windows (A stays the RAM).
    pub(crate) fn place_in_vram(&mut self) -> bool {
        if !self.blocks.is_empty() || self.cpu == self.card {
            return false;
        }
        self.vram = true;
        true
    }

    pub(crate) fn keep_cpu_chunks_in_ram(&mut self) -> bool {
        self.cpu_in_ram = self.blocks.is_empty() && self.cpu != self.card;
        self.cpu_in_ram
    }

    pub(crate) fn wants_ram(&self, kind: Kind) -> bool {
        self.cpu_in_ram && kind == Kind::Cpu
    }

    /// Makes the card's blocks in card memory from now on: only before any block is made.
    pub(crate) fn home_on_card(&mut self) -> bool {
        self.homed = self.blocks.is_empty();
        self.homed
    }

    fn wants_home(&self, kind: Kind) -> bool {
        self.homed && kind != Kind::Cpu
    }

    /// The kind the pages a reserved range maps are backed as: a range's.
    fn reserved_kind(&self) -> Kind {
        if self.vram || self.homed { Kind::Range } else { Kind::Gpu }
    }

    /// Whether a block holding chunks of `kind` is in card memory.
    fn wants_vram(&self, kind: Kind) -> bool {
        self.vram && kind == Kind::Gpu
    }

    /// Binds block `index` (shown whole) to card memory at B. A block with no card memory to bind
    /// keeps its RAM there: the card reads the title's bytes, and placements in it copy nothing.
    /// So does one within [`VRAM_BIND_PAUSE`] of a bind the driver refused, with no bind asked. A
    /// block whose bind the driver refused is stuck: the redirect may still land at a later flush
    /// of the card's binds, so what the card reads there is not known.
    fn bind_block(&mut self, index: usize) -> bool {
        if self.blocks[&index].shared_streaming {
            return true;
        }
        use pengvin_gpu::pager_vram::Bind;
        let range = self.block_range(index);
        let paused = self.bind_refused.is_some_and(|at| at.elapsed() < VRAM_BIND_PAUSE);
        let bind = if range.len() == GRAIN && !paused {
            let b = self.twin(range.start);
            if self.blocks[&index].live == 0 { self.views.bind_vram(b) } else { self.views.bind_live(range.start, b) }
        } else {
            Bind::NoMemory
        };
        if bind == Bind::Budget {
            return false;
        }
        self.counts.calls += 1;
        if bind != Bind::Bound {
            self.counts.vram_bind_failed += 1;
            let n = self.counts.vram_bind_failed;
            let say = n <= 32 || n.is_power_of_two();
            if bind == Bind::Refused {
                self.bind_refused = Some(Instant::now());
                self.blocks.get_mut(&index).unwrap().stuck = true;
                if say {
                    tracing::error!(
                        at = format_args!("{:#x}", range.start),
                        times = n,
                        "stream pager: the driver refused to bind card memory under a block of placed chunks; the block is kept, hand-outs pass over it, and no bind is asked for a while"
                    );
                }
            } else if say {
                tracing::warn!(
                    at = format_args!("{:#x}", range.start),
                    times = n,
                    "stream pager: a block of placed chunks could not be bound to card memory; it stays in RAM"
                );
            }
            return false;
        }
        self.counts.vram_binds += 1;
        let block = self.blocks.get_mut(&index).unwrap();
        block.vram = true;
        if block.reclaimed {
            block.reclaimed = false;
            self.counts.vram_rebound += 1;
        }
        true
    }

    pub(crate) fn reclaim_vram(&mut self, now: Instant, most: usize, pressure: Pressure) -> usize {
        let idle: Vec<usize> = self
            .blocks
            .iter()
            .filter(|(_, b)| {
                b.vram && b.live == 0 && !b.stuck && match pressure {
                    Pressure::Drain => true,
                    Pressure::Tight | Pressure::OnDemand if !b.used => true,
                    _ => b.used && b.emptied.is_some_and(|t| now.saturating_duration_since(t) >= VRAM_IDLE),
                }
            })
            .map(|(&index, _)| index)
            .take(most)
            .collect();
        let mut done = self.reclaim(&idle);
        // Under Drain, once no empty blocks remain, evacuate the bound live blocks of the
        // sparsest slab back to RAM so `release_free_slabs` can actually return VRAM to the driver.
        if pressure == Pressure::Drain && done < most {
            let sparse: Vec<usize> = self
                .views
                .drain_vram_blocks()
                .into_iter()
                .filter(|b| self.card.contains(b) && (b - self.card.start).is_multiple_of(GRAIN))
                .map(|b| (b - self.card.start) / GRAIN)
                .filter(|index| self.blocks.get(index).is_some_and(|block| block.vram && !block.stuck))
                .take(most - done)
                .collect();
            done += self.reclaim(&sparse);
        }
        done
    }

    fn in_ram(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.blocks.iter().filter(|&(&index, block)| {
            self.wants_vram(block.kind)
                && block.live != 0
                && block.pool.is_some()
                && block.shown == u32::MAX
                && !(block.vram || block.stuck || block.shared_streaming)
                && self.block_range(index).len() == GRAIN
        }).map(|(&index, block)| (index, block.live))
    }

    pub(crate) fn blocks_in_ram(&self) -> usize {
        self.in_ram().count()
    }

    pub(crate) fn return_block(&mut self) -> bool {
        let fullest = self.in_ram().max_by_key(|&(_, live)| live);
        fullest.is_some_and(|(index, _)| self.bind_block(index))
    }

    fn reclaim(&mut self, indices: &[usize]) -> usize {
        let blocks: Vec<usize> = indices.iter().map(|index| self.card.start + index * GRAIN).collect();
        let unbound = self.views.unbind_many(&blocks);
        let mut done = 0;
        for (&index, unbound) in indices.iter().zip(unbound) {
            if self.unbound(index, unbound) {
                self.blocks.get_mut(&index).unwrap().reclaimed = true;
                self.counts.vram_reclaimed += 1;
                done += 1;
            }
        }
        done
    }

    /// Shows the card block `index`'s RAM again. A block whose card memory would not go is stuck:
    /// the RAM may still be shown there at a later flush of the card's binds, so what the card
    /// reads there is not known, and the card memory is kept out of use.
    fn unbind_block(&mut self, index: usize) -> bool {
        let unbound = self.views.unbind_vram(self.card.start + index * GRAIN);
        self.unbound(index, unbound)
    }

    fn unbound(&mut self, index: usize, unbound: bool) -> bool {
        let at = self.block_range(index).start;
        let block = self.blocks.get_mut(&index).unwrap();
        self.counts.calls += 1;
        if !unbound {
            block.stuck = true;
            self.counts.vram_unbind_failed += 1;
            tracing::error!(
                at = format_args!("{at:#x}"),
                "stream pager: the driver would not take back a block's card memory; the block is kept, and hand-outs pass over it"
            );
            return false;
        }
        block.vram = false;
        self.counts.vram_unbinds += 1;
        true
    }

    /// With card memory on, readies the made blocks of `blocks` for a commit of `kind`: a block
    /// holding live pages of the other memory refuses it (counted, logged); an idle one in card
    /// memory that RAM chunks now use is unbound. Blocks wanting card memory are bound after
    /// their show.
    fn ready_memory(&mut self, blocks: Range<usize>, kind: Kind) -> bool {
        if self.homed {
            for index in blocks {
                let at = self.block_range(index).start;
                let Some(&Block { live: 0, idle_since, kind: held, .. }) = self.blocks.get(&index) else {
                    continue;
                };
                if self.wants_home(held) != self.wants_home(kind) {
                    // It is made again in the other memory.
                    self.trim(Victim::Block(index, idle_since));
                } else if held != kind {
                    self.blocks.get_mut(&index).unwrap().kind = kind;
                    mem::far::read_through(at, GRAIN, kind == Kind::Gpu);
                }
            }
            return true;
        }
        if !self.vram && !self.cpu_in_ram {
            return true;
        }
        let want = self.wants_vram(kind);
        let ram = self.wants_ram(kind);
        for index in blocks {
            let Some(&block) = self.blocks.get(&index) else {
                continue;
            };
            // A block of placed chunks left in RAM by a refused bind takes more of them there.
            if block.live > 0 && (self.wants_vram(block.kind) != want || block.pool.is_none() != ram) {
                self.counts.vram_mixed += 1;
                tracing::error!(
                    at = format_args!("{:#x}", self.block_range(index).start),
                    ?kind,
                    held = ?block.kind,
                    "stream pager: a commit into a block holding live chunks of the other memory is refused"
                );
                return false;
            }
            if block.shared_streaming && !want || block.pool.is_none() != ram {
                if !self.trim(Victim::Block(index, block.idle_since)) {
                    return false;
                }
                continue;
            }
            if block.vram && !want && !self.unbind_block(index) {
                return false;
            }
            if !want && self.wants_vram(block.kind) {
                let range = self.block_range(index);
                self.views.card_needs(range.start, range.len());
            }
            self.blocks.get_mut(&index).unwrap().kind = kind;
        }
        true
    }

    /// The runs `(first page, pages)` of the pages of block `index` in `[from, to)` whose shown
    /// bit is `shown`.
    fn runs(&self, index: usize, from: usize, to: usize, shown: bool) -> Vec<(u32, u32)> {
        let start = self.block_range(index).start;
        let mask = self.blocks[&index].shown;
        let (first, last) = (((from - start) / PAGE) as u32, ((to - start) / PAGE) as u32);
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for page in first..last {
            if (mask >> page & 1 == 1) == shown {
                match runs.last_mut() {
                    Some((f, n)) if *f + *n == page => *n += 1,
                    _ => runs.push((page, 1)),
                }
            }
        }
        runs
    }

    /// Shows the pages of block `index` in `[from, to)` not shown yet, at A and B, first taking
    /// away idle page pools there. True when every page is shown.
    fn show_part(&mut self, index: usize, from: usize, to: usize) -> bool {
        let start = self.block_range(index).start;
        let pool = self.blocks[&index].pool;
        let later = self.wants_vram(self.blocks[&index].kind);
        for (first, pages) in self.runs(index, from, to, false) {
            let at = start + first as usize * PAGE;
            let twin = self.twin(at);
            let len = pages as usize * PAGE;
            if !self.retiring.wait(at, len) {
                self.counts.refused_shows += 1;
                return false;
            }
            let inside: Vec<usize> = self.pages.range(at..at + len).map(|(&a, _)| a).collect();
            for page in inside {
                if self.pages[&page].live || !self.unmake_page(page) {
                    tracing::error!(
                        page,
                        "stream pager: a live page pool where a block is shown"
                    );
                    return false;
                }
            }
            let shown = match pool {
                Some(pool) => self.show_both(pool, first as usize * PAGE, at, len, later).is_ok(),
                None => {
                    self.counts.calls += 1;
                    let committed = self.views.commit_ram(at, len);
                    if committed {
                        self.views.keep_from_card(twin, len, true);
                        self.views.handed_again(at, len);
                    }
                    committed
                }
            };
            if !shown {
                return false;
            }
            // The card only reads placed chunks, or the title never looks at what it writes there.
            if self.homed && self.blocks[&index].kind == Kind::Gpu {
                mem::far::read_through(at, len, true);
            }
            let bits = if pages == 32 {
                u32::MAX
            } else {
                ((1u32 << pages) - 1) << first
            };
            self.blocks.get_mut(&index).unwrap().shown |= bits;
        }
        true
    }

    /// Backs `[at, at + len)` for a chunk of `kind`: makes the blocks it lacks, shows the pages
    /// not shown yet (kept shown after), tells the pages shown already as handed out again, and
    /// counts its pages as live.
    fn back(&mut self, at: usize, len: usize, kind: Kind) -> bool {
        let blocks = self.blocks_of(at, len);
        if self.refuses(at, len) {
            return false;
        }
        if !self.ready_memory(blocks.clone(), kind) {
            return false;
        }
        let want_vram = self.wants_vram(kind);
        let missing: Vec<usize> = blocks
            .clone()
            .filter(|index| !self.blocks.contains_key(index))
            .collect();
        if !missing.is_empty() {
            let need = missing.iter().map(|&i| self.block_range(i).len()).sum();
            if !self.room(need) {
                // The cap is soft: a refused commit is a refused hand-out, which the title's GPU
                // sub-allocator does not survive (run 20261209-203244: CreatePlacedResource of
                // address 0, an assert). Past the cap the footprint grows, and is counted.
                self.counts.cap_refused += 1;
            }
            for &index in &missing {
                if !self.make(index, kind) {
                    return false;
                }
            }
        }
        let calls = self.counts.calls;
        for index in blocks.clone() {
            let range = self.block_range(index);
            let (from, to) = (range.start.max(at), range.end.min(at + len));
            // The pages shown already are handed out again; the new ones are told by their show.
            for (first, pages) in self.runs(index, from, to, true) {
                let page = range.start + first as usize * PAGE;
                let bytes = pages as usize * PAGE;
                self.handed_again(page, bytes);
            }
            // A block in card memory is bound whole: shown whole first.
            let whole = want_vram
                || self.wants_ram(kind)
                || self.views.shows_whole() && self.pages.range(range.clone()).next().is_none();
            let (show_from, show_to) = if whole { (range.start, range.end) } else { (from, to) };
            if !self.show_part(index, show_from, show_to) {
                return false;
            }
            // A block with no card memory to bind keeps its RAM at B, where the card reads the
            // title's bytes; one holding live chunks there binds only once they are gone, since
            // the card memory would not hold them. One whose bind the driver refused is stuck: the
            // commit is refused, and the hand-out passes over it.
            let block = self.blocks[&index];
            if want_vram
                && !block.vram
                && block.live == 0
                && !self.bind_block(index)
                && self.blocks[&index].stuck
            {
                return false;
            }
        }
        if self.counts.calls == calls {
            self.counts.kept_commits += 1;
        } else {
            self.counts.growing_commits += 1;
        }
        for index in blocks {
            let range = self.block_range(index);
            let pages = (range.end.min(at + len) - range.start.max(at)) / PAGE;
            let block = self.blocks.get_mut(&index).unwrap();
            block.live += pages as u32;
            block.used = true;
            block.emptied = None;
        }
        true
    }

    /// `[at, at + len)` holds no live page any more; a block left with none becomes idle.
    fn drop_pages(&mut self, at: usize, len: usize) {
        self.clock += 1;
        for index in self.blocks_of(at, len) {
            let range = self.block_range(index);
            let pages = (range.end.min(at + len) - range.start.max(at)) / PAGE;
            let Some(block) = self.blocks.get_mut(&index) else {
                continue;
            };
            block.live = block.live.saturating_sub(pages as u32);
            if block.live == 0 {
                block.idle_since = self.clock;
                block.emptied.get_or_insert_with(Instant::now);
            }
        }
    }

    /// The title recorded a mapping (`map`) or unmapping of `[at, at + len)` in a command context:
    /// in a reserved range of its GPU sub-allocator, the pages it maps are backed and the pages it
    /// unmaps are let go. Elsewhere nothing changes (a hand-out of a resource map is backed whole
    /// when it is handed out). Pages are backed through blocks, as any hand-out: a run of pages
    /// shown already (grown ahead by our thread) costs no call; one not shown yet is shown with one
    /// call per window and block for the run, never a pool per 64 KiB page (bench of
    /// 20261210-003704: 100 to 550 us a page). Pages let go are told once per run. Returns the
    /// pages that changed.
    pub(crate) fn map_pages(&mut self, at: usize, len: usize, map: bool) -> u64 {
        let end = at.saturating_add(len);
        let mut page = at & !(PAGE - 1);
        let mut changed = 0;
        // Runs of consecutive pages of one reserved range: (range start, first page, pages).
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        while page < end {
            let holder = self
                .live
                .range(..=page)
                .next_back()
                .filter(|(start, mapping)| mapping.reserved && page < **start + mapping.len)
                .map(|(&start, _)| start);
            let Some(start) = holder else {
                page += PAGE;
                continue;
            };
            let index = ((page - start) / PAGE) as u32;
            let mapped = self.live[&start].mapped.contains(&index);
            if map && !mapped {
                if let Some(pool) = self.pages.get_mut(&page) {
                    // A page pool kept from before: handed again as it stands.
                    let started = std::time::Instant::now();
                    pool.live = true;
                    self.counts.kept_commits += 1;
                    self.handed_again(page, PAGE);
                    self.live.get_mut(&start).unwrap().mapped.insert(index);
                    changed += 1;
                    map_time(MapPart::Kept, 1, started);
                } else {
                    push_run(&mut runs, start, page);
                }
            } else if !map && mapped {
                self.live.get_mut(&start).unwrap().mapped.remove(&index);
                self.let_page_go(page);
                push_run(&mut runs, start, page);
                changed += 1;
            }
            page += PAGE;
        }
        for (start, first, pages) in runs {
            let started = std::time::Instant::now();
            let bytes = pages * PAGE;
            if map {
                // Each block's part of the run on its own: through the block where the part fills
                // at least DENSE of its pages; else page by page, through the block where it shows
                // that page already (no call, no memory more), else a 64 KiB pool from the stock.
                // A block made for hand-outs is not shown more for a few reserved pages: the bench
                // of 20261210-010744 had 0.8 to 1.5 GiB of blocks held for one reserved page.
                let end = first + bytes;
                let mut at = first;
                let mut refused = false;
                while at < end {
                    let index = self.blocks_of(at, PAGE).start;
                    let to = self.block_range(index).end.min(end);
                    let n = (to - at) / PAGE;
                    let started = std::time::Instant::now();
                    let calls = self.counts.calls;
                    let kind = self.reserved_kind();
                    let part = if n >= DENSE || (at..to).step_by(PAGE).all(|p| self.shown_at(p)) {
                        if !self.back(at, to - at, kind) {
                            refused = true;
                            break;
                        }
                        if self.counts.calls == calls {
                            MapPart::Block
                        } else {
                            MapPart::Made
                        }
                    } else {
                        let mut page = at;
                        while page < to {
                            let backed = if self.shown_at(page) {
                                self.back(page, PAGE, kind)
                            } else {
                                if !self.room(PAGE) {
                                    self.counts.cap_refused += 1;
                                }
                                self.make_page(page)
                            };
                            if !backed {
                                break;
                            }
                            page += PAGE;
                        }
                        if page < to {
                            // The pages made before the refusal stay mapped.
                            let base = ((at - start) / PAGE) as u32;
                            let made = ((page - at) / PAGE) as u32;
                            let mapped = &mut self.live.get_mut(&start).unwrap().mapped;
                            mapped.extend(base..base + made);
                            changed += u64::from(made);
                            refused = true;
                            break;
                        }
                        MapPart::Pool
                    };
                    let base = ((at - start) / PAGE) as u32;
                    let mapped = &mut self.live.get_mut(&start).unwrap().mapped;
                    mapped.extend(base..base + n as u32);
                    changed += n as u64;
                    map_time(part, n as u64, started);
                    at = to;
                }
                if refused {
                    break;
                }
            } else {
                self.let_go(first, bytes);
                map_time(MapPart::LetGo, pages as u64, started);
            }
        }
        changed
    }

    /// A mapped page of a reserved range holds nothing live any more: its page pool or its
    /// block's page becomes idle (kept).
    fn let_page_go(&mut self, page: usize) {
        if let Some(pool) = self.pages.get_mut(&page) {
            self.clock += 1;
            pool.live = false;
            pool.idle_since = self.clock;
        } else {
            self.drop_pages(page, PAGE);
        }
    }

    /// The next commit is of a reserved range (its address only).
    pub(crate) fn reserve_next(&mut self) {
        self.reserve_next = true;
    }

    pub(crate) fn clear_reserve(&mut self) {
        self.reserve_next = false;
    }

    /// Whether a made block shows the 64 KiB page at `at` already.
    fn shown_at(&self, at: usize) -> bool {
        let index = self.blocks_of(at, PAGE).start;
        self.blocks.get(&index).is_some_and(|block| {
            block.shown >> ((at - self.block_range(index).start) / PAGE) & 1 == 1
        })
    }

    /// Backs the page at `at` of a reserved range alone: a 64 KiB pool (from the stock our
    /// thread keeps) shown at A and B.
    fn make_page(&mut self, at: usize) -> bool {
        if !self.retiring.wait(at, PAGE) {
            self.counts.refused_shows += 1;
            return false;
        }
        self.counts.calls += 1;
        let Some(pool) = self.views.pool(PAGE) else {
            self.counts.refused_pools += 1;
            return false;
        };
        self.counts.made += 1;
        if let Err(hidden) = self.show_both(pool, 0, at, PAGE, false) {
            if hidden {
                self.discard(pool);
            }
            return false;
        }
        self.backed += PAGE;
        self.pages.insert(
            at,
            PagePool {
                pool,
                live: true,
                idle_since: self.clock,
            },
        );
        true
    }

    /// Takes a page pool away from both windows and frees it.
    fn unmake_page(&mut self, at: usize) -> bool {
        let page = self.pages[&at];
        let twin = self.twin(at);
        let hidden_twin = twin == at || self.hide(twin, PAGE);
        let hidden_cpu = self.hide(at, PAGE);
        if !hidden_cpu || !hidden_twin {
            tracing::error!(
                at,
                pool = page.pool,
                "stream pager could not retire a page view"
            );
            return false;
        }
        self.pages.remove(&at);
        self.backed -= PAGE;
        self.discard(page.pool);
        true
    }

    /// Whether `need` more bytes of blocks fit under the cap. Nothing is given back here: that
    /// would put hides and frees on the title's thread under its pager lock (the bench of
    /// 20261209-231358 lost 439 ms a second of turning to it); [`Self::trim_candidates`] and
    /// [`Self::trim`] do it from a thread of ours. Past the cap the commit is made all the same.
    fn room(&mut self, need: usize) -> bool {
        if self.backed + need <= self.cap {
            return true;
        }
        self.counts.cap_hits += 1;
        if self.counts.cap_hits.is_power_of_two() {
            tracing::warn!(
                cap_mib = self.cap >> 20,
                backed_mib = self.backed >> 20,
                need_mib = need >> 20,
                hits = self.counts.cap_hits,
                evicted = self.counts.evicted,
                "NV05 pager backing is past its cap: the trimmer gives back unused backing, idle longest first"
            );
        }
        false
    }

    /// Makes and shows whole the next block of `kind`'s end of the window that is not made yet
    /// (CPU chunks pack from the bottom, GPU chunks from the top), ahead of the hand-outs: what
    /// the title then commits there makes no pool and no show. False when there is none left to
    /// make or it could not be made.
    ///
    /// With card memory on, a block grown ahead for placed chunks is bound here, on our thread.
    /// Bound at its first commit instead, a bind took a title thread up to 35 ms in the load's
    /// burst, and the kernel moved no less of the title's memory out of card memory.
    pub(crate) fn pregrow(&mut self, kind: Kind) -> bool {
        if self.backed + GRAIN > self.cap {
            return false;
        }
        let count = self.blocks_of(self.cpu.start, self.cpu.len()).end;
        let free = |index: &usize| !self.blocks.contains_key(index) && !self.under_reserve(*index);
        let next = if kind == Kind::Gpu {
            (0..count).rev().find(free)
        } else {
            (0..count).find(free)
        };
        let Some(index) = next else {
            return false;
        };
        if self.block_range(index).len() != GRAIN || !self.make(index, kind) {
            return false;
        }
        let range = self.block_range(index);
        let shown = self.show_part(index, range.start, range.end)
            && (!self.wants_vram(kind) || self.bind_block(index));
        self.counts.pregrown += u64::from(shown);
        shown
    }

    /// Whether a live reserved range lies over block `index`: its pages are mapped later, as a
    /// range's, so no block is grown there ahead of them.
    fn under_reserve(&self, index: usize) -> bool {
        let range = self.block_range(index);
        self.live
            .range(..range.end)
            .rev()
            .take_while(|&(&start, mapping)| start + mapping.len > range.start)
            .any(|(_, mapping)| mapping.reserved)
    }

    /// Bytes backed now, and the cap.
    pub(crate) fn backed(&self) -> (usize, usize) {
        (self.backed, self.cap)
    }

    pub(crate) fn set_cap(&mut self, cap: usize) {
        self.cap = cap.max(GRAIN);
    }

    /// Up to `limit` blocks never used or long unused (or any idle block when `urgent`), whose
    /// memory is the card's (`on_card`) or RAM.
    pub(crate) fn cold_blocks(&self, limit: usize, on_card: bool, ram_short: bool, urgent: bool) -> Vec<Victim> {
        let now = Instant::now();
        let mut idle: Vec<_> = self.blocks.iter()
            .filter(|(_, b)| {
                b.live == 0 && !b.stuck && b.homed == on_card && (ram_short || b.pool.is_some())
                    && (urgent || !b.used || b.emptied.is_some_and(|t| now.saturating_duration_since(t) >= VRAM_IDLE))
            })
            .collect();
        if idle.len() > limit {
            idle.select_nth_unstable_by_key(limit, |&(&index, b)| {
                let cpu = b.kind != Kind::Gpu;
                let far_end = if cpu { usize::MAX - index } else { index };
                (b.used.then_some(b.idle_since), b.vram, cpu, far_end)
            });
            idle.truncate(limit);
        }
        idle.into_iter().map(|(&index, b)| Victim::Block(index, b.idle_since)).collect()
    }

    pub(crate) fn strays(&self, limit: usize) -> Vec<Victim> {
        if !self.homed {
            return Vec::new();
        }
        self.blocks
            .iter()
            .filter(|&(&index, b)| {
                b.live == 0 && !b.stuck && !b.homed && self.wants_home(b.kind) && self.block_range(index).len() == GRAIN
            })
            .take(limit)
            .map(|(&index, b)| Victim::Block(index, b.idle_since))
            .collect()
    }

    /// Up to `n` idle pools (blocks no live page uses, page pools not mapped), idle longest
    /// first, for [`Self::trim`].
    pub(crate) fn trim_candidates(&self, n: usize) -> Vec<Victim> {
        let idle: Vec<Victim> = self
            .blocks
            .iter()
            .filter(|(_, block)| block.live == 0 && !block.stuck)
            .map(|(&index, block)| Victim::Block(index, block.idle_since))
            .chain(
                self.pages
                    .iter()
                    .filter(|(_, page)| !page.live)
                    .map(|(&at, page)| Victim::Page(at, page.idle_since)),
            )
            .collect();
        Victim::oldest(idle, n)
    }

    /// Takes `victim` out of the backing if it is still idle since the same time, for
    /// [`retire`] to hide and free outside the owner's lock: its addresses are marked retiring, and
    /// a show over them waits until they are hidden ([`Self::show_part`]).
    pub(crate) fn detach(&mut self, victim: Victim) -> Option<Detached> {
        let (range, pool, runs, block) = match victim {
            Victim::Block(index, since) => {
                let block = *self
                    .blocks
                    .get(&index)
                    .filter(|b| b.live == 0 && !b.stuck && b.idle_since == since)?;
                // The card is given the RAM back before the views go (its card memory is reused
                // once the submissions active now have finished).
                if block.vram && !self.unbind_block(index) {
                    return None;
                }
                let block = self.blocks[&index];
                let range = self.block_range(index);
                let runs: Vec<(usize, usize)> = self
                    .runs(index, range.start, range.end, true)
                    .into_iter()
                    .map(|(first, pages)| {
                        (range.start + first as usize * PAGE, pages as usize * PAGE)
                    })
                    .collect();
                self.blocks.remove(&index);
                (range, block.pool, runs, Some((index, block)))
            }
            Victim::Page(at, since) => {
                let page = *self
                    .pages
                    .get(&at)
                    .filter(|p| !p.live && p.idle_since == since)?;
                self.pages.remove(&at);
                (at..at + PAGE, Some(page.pool), vec![(at, PAGE)], None)
            }
        };
        let twin = self.twin(range.start);
        let mut views = Vec::with_capacity(runs.len() * 2);
        for (at, len) in runs {
            let twin = self.twin(at);
            if twin != at && pool.is_some() {
                views.push((twin, len));
            }
            views.push((at, len));
        }
        self.backed -= range.len();
        self.counts.calls += views.len() as u64 + 1;
        self.counts.gone += 1;
        self.counts.evicted += 1;
        self.retiring.add(range.clone());
        Some(Detached {
            victim,
            range,
            pool,
            twin,
            views,
            block,
            retiring: self.retiring.clone(),
        })
    }

    /// Puts back a detached pool whose views would not all go: a block is kept, marked stuck and
    /// never tried again; a page pool is kept idle. Its addresses stop retiring.
    pub(crate) fn reattach(&mut self, detached: Detached) {
        self.backed += detached.range.len();
        self.counts.evicted -= 1;
        self.counts.gone -= 1;
        self.counts.refused_hides += 1;
        match (detached.victim, detached.block) {
            (_, Some((index, block))) => {
                tracing::error!(
                    at = detached.range.start,
                    pool = ?block.pool,
                    "stream pager could not retire a view"
                );
                self.blocks.insert(
                    index,
                    Block {
                        stuck: true,
                        ..block
                    },
                );
            }
            (Victim::Page(at, since), None) => {
                let Some(pool) = detached.pool else {
                    unreachable!("a detached page pool carries its pool")
                };
                tracing::error!(
                    at,
                    pool,
                    "stream pager could not retire a page view"
                );
                self.pages.insert(
                    at,
                    PagePool {
                        pool,
                        live: false,
                        idle_since: since,
                    },
                );
            }
            (Victim::Block(..), None) => unreachable!("a detached block carries its block"),
        }
        detached.retiring.remove(&detached.range);
    }

    /// Gives back `victim` if it is still idle since the same time: hidden at both windows, its
    /// pool freed, all under the caller's hold ([`Self::detach`], [`retire`], [`Self::reattach`]
    /// in one). True when it went.
    pub(crate) fn trim(&mut self, victim: Victim) -> bool {
        let Some(detached) = self.detach(victim) else {
            return false;
        };
        match retire(&mut self.views, detached) {
            Ok(()) => true,
            Err(detached) => {
                self.reattach(*detached);
                false
            }
        }
    }
}

/// A pool the trimmer took out of the backing ([`ProviderBacking::detach`]): what [`retire`]
/// hides and frees without the owner's lock.
pub(crate) struct Detached {
    victim: Victim,
    /// Its window-A addresses, retiring until hidden.
    range: Range<usize>,
    pool: Option<u32>,
    twin: usize,
    /// Its shown views (card's first, as they were taken away before), `(at, len)`.
    views: Vec<(usize, usize)>,
    block: Option<(usize, Block)>,
    retiring: std::sync::Arc<Retiring>,
}

/// Hides a detached pool's views and frees its pool, holding no lock of the pager's, so no title
/// thread waits behind a hide. Its addresses stop retiring once hidden. A view that would not go
/// hands the pool back, for [`ProviderBacking::reattach`] under the owner's lock (its addresses
/// stay retiring, marked failed, until then).
pub(crate) fn retire<V: Views>(views: &mut V, detached: Detached) -> Result<(), Box<Detached>> {
    for &(at, len) in &detached.views {
        let hidden = if detached.pool.is_some() { views.hide(at, len) } else { views.free_ram(at, len) };
        if !hidden {
            detached.retiring.fail(&detached.range);
            return Err(Box::new(detached));
        }
    }
    if let Some(pool) = detached.pool {
        views.discard(pool);
    } else {
        views.keep_from_card(detached.twin, detached.range.len(), false);
    }
    detached.retiring.remove(&detached.range);
    Ok(())
}

/// Addresses of pools being hidden outside the owner's lock; a show there waits until they are.
#[derive(Default)]
pub(crate) struct Retiring {
    count: std::sync::atomic::AtomicUsize,
    /// Ranges, and whether their hide failed.
    ranges: std::sync::Mutex<Vec<(Range<usize>, bool)>>,
    hidden: std::sync::Condvar,
}

impl Retiring {
    fn add(&self, range: Range<usize>) {
        self.ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((range, false));
        self.count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    fn remove(&self, range: &Range<usize>) {
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = ranges.iter().position(|(r, _)| r == range) {
            ranges.swap_remove(i);
            self.count.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
        drop(ranges);
        self.hidden.notify_all();
    }

    fn fail(&self, range: &Range<usize>) {
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = ranges.iter_mut().find(|(r, _)| r == range) {
            entry.1 = true;
        }
        drop(ranges);
        self.hidden.notify_all();
    }

    /// Waits until nothing in `[at, at + len)` is being hidden; false when a hide there failed
    /// (nothing may be shown there).
    fn wait(&self, at: usize, len: usize) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return true;
        }
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match ranges
                .iter()
                .find(|(r, _)| r.start < at + len && at < r.end)
            {
                None => return true,
                Some(&(_, true)) => return false,
                Some(_) => {}
            }
            ranges = self
                .hidden
                .wait_timeout(ranges, std::time::Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// An idle pool the trimmer may give back: a block by index, or a page pool by address, with when
/// it became idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Victim {
    Block(usize, u64),
    Page(usize, u64),
}

impl Victim {
    fn oldest(mut idle: Vec<Self>, n: usize) -> Vec<Self> {
        let n = n.min(idle.len());
        if n == 0 {
            return Vec::new();
        }
        idle.select_nth_unstable_by_key(n - 1, Victim::since);
        idle.truncate(n);
        idle.sort_unstable_by_key(Victim::since);
        idle
    }

    fn since(&self) -> u64 {
        match *self {
            Victim::Block(_, since) | Victim::Page(_, since) => since,
        }
    }
}

/// Which boot window a refusal names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    /// Window A, the CPU's.
    Cpu,
    /// Window B, the card's (the GPU-only twin), or the one window when A and B are one.
    Card,
}

/// Why NV05 refused the boot windows. Each names the check that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The boot left window A's or B's base or the size at zero, or a window's end overflows.
    Missing,
    /// The windows' shape ([`ProviderBacking::new`]).
    Shape(&'static str),
    /// A window is not wholly in the title's address space.
    OutsideTitleSpace(Window),
    /// A window is not in one reservation of the title's, reserved and uncommitted.
    NotTitleReserved(Window),
    /// Window A shares bytes with a CPU-only reservation but runs past its ends.
    CpuPartlyCpuOnly,
    /// Window A lies inside a larger CPU-only reservation.
    CpuInsideCpuOnly,
    /// Window A touches a GPU-only twin: the CPU could not read its own view.
    CpuTouchesGpuOnly,
    /// The window the card reads touches CPU-only memory, whose mappings it is never shown.
    CardTouchesCpuOnly,
    /// Window B runs across a GPU-only twin's boundary.
    CardPartlyGpuOnly,
    /// The allocator could not be made over window A.
    Allocator,
    /// Window B could not be registered as the GPU-only twin.
    Twin,
    /// DirectStorage refused the allocation table (a writer already admitted in window A).
    Registration,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let window = |w: &Window| match w {
            Window::Cpu => "window A (CPU)",
            Window::Card => "window B (card)",
        };
        match self {
            Self::Missing => write!(f, "the boot left a pager window's base or size at zero"),
            Self::Shape(why) => write!(f, "window shape: {why}"),
            Self::OutsideTitleSpace(w) => {
                write!(
                    f,
                    "{} is not wholly in the title's address space",
                    window(w)
                )
            }
            Self::NotTitleReserved(w) => write!(
                f,
                "{} is not in one uncommitted reservation of the title's",
                window(w)
            ),
            Self::CpuPartlyCpuOnly => write!(
                f,
                "window A overlaps a CPU-only reservation without being exactly it"
            ),
            Self::CpuInsideCpuOnly => {
                write!(f, "window A lies inside a larger CPU-only reservation")
            }
            Self::CpuTouchesGpuOnly => write!(f, "window A touches a GPU-only twin"),
            Self::CardTouchesCpuOnly => {
                write!(f, "the window the card reads touches CPU-only memory")
            }
            Self::CardPartlyGpuOnly => {
                write!(f, "window B runs across a GPU-only twin's boundary")
            }
            Self::Allocator => write!(f, "the allocator could not be made over window A"),
            Self::Twin => write!(f, "window B could not be registered as the GPU-only twin"),
            Self::Registration => write!(
                f,
                "DirectStorage refused the allocation table (a writer already in window A)"
            ),
        }
    }
}

/// What [`admit`] reads of one boot window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    pub in_title_space: bool,
    pub title_reserved: bool,
    /// Any byte of it in a CPU-only reservation; it is exactly one; it lies wholly in one.
    pub cpu_only_touches: bool,
    pub cpu_only_is: bool,
    pub cpu_only_holds: bool,
    /// Any byte of it in a GPU-only twin; it lies wholly in one.
    pub gpu_only_touches: bool,
    pub gpu_only_holds: bool,
}

impl Facts {
    fn of(range: &Range<usize>) -> (Facts, Option<mem::Info>) {
        let reservation = mem::query(range.start);
        let title_reserved = reservation.as_ref().is_some_and(|info| {
            info.reservation.owner == mem::Owner::Title
                && info.state == mem::State::Reserved
                && range.end <= info.run.end
                && range.end <= info.reservation.range.end
        });
        let (at, len) = (range.start, range.len());
        let facts = Facts {
            in_title_space: range.start >= um::SPACE.0 && range.end <= um::SPACE.1,
            title_reserved,
            cpu_only_touches: um::cpu_only_touches(at, len),
            cpu_only_is: um::cpu_only_is(at, len),
            cpu_only_holds: um::cpu_only_holds(at, len),
            gpu_only_touches: gpu_only::touches(at, len),
            gpu_only_holds: gpu_only::contains(at, len),
        };
        (facts, reservation)
    }
}

/// Whether the boot windows can be taken. Window A is the CPU's view, and the title reserves it
/// without GPU access (`XMemVirtualAlloc` protection 0x4, flags 0x21: registered CPU-only), so it is
/// taken when it is exactly that reservation, or touches none; a part of one is refused. The window
/// the card reads (B, or the one window when they are one) must touch no CPU-only memory, and B
/// must not run across a GPU-only twin's boundary.
pub(crate) fn admit(cpu: &Facts, card: &Facts, shared: bool) -> Result<(), Refusal> {
    for (window, facts) in [(Window::Cpu, cpu), (Window::Card, card)] {
        if !facts.in_title_space {
            return Err(Refusal::OutsideTitleSpace(window));
        }
        if !facts.title_reserved {
            return Err(Refusal::NotTitleReserved(window));
        }
    }
    if cpu.gpu_only_touches {
        return Err(Refusal::CpuTouchesGpuOnly);
    }
    if shared {
        return if cpu.cpu_only_touches {
            Err(Refusal::CardTouchesCpuOnly)
        } else {
            Ok(())
        };
    }
    if cpu.cpu_only_touches && !cpu.cpu_only_is {
        return Err(if cpu.cpu_only_holds {
            Refusal::CpuInsideCpuOnly
        } else {
            Refusal::CpuPartlyCpuOnly
        });
    }
    if card.cpu_only_touches {
        return Err(Refusal::CardTouchesCpuOnly);
    }
    if card.gpu_only_touches && !card.gpu_only_holds {
        return Err(Refusal::CardPartlyGpuOnly);
    }
    Ok(())
}

impl StreamPagerOwner<ProviderBacking> {
    /// Take exclusive use of the title's reserved windows for the pager's lifetime.
    /// The title publishes the same bases: equal for a shared window, distinct for a GPU twin.
    pub(crate) fn from_windows(
        cpu: Range<usize>,
        card: Range<usize>,
        cap: usize,
    ) -> Result<Self, Refusal> {
        let backing = ProviderBacking::new(UnifiedMemory, cpu.clone(), card.clone(), cap)
            .map_err(Refusal::Shape)?;
        let read = |window: &str, range: &Range<usize>| {
            let (facts, reservation) = Facts::of(range);
            tracing::info!(
                window,
                start = %format_args!("{:#x}", range.start),
                end = %format_args!("{:#x}", range.end),
                ?facts,
                ?reservation,
                "NV05 pager boot window"
            );
            facts
        };
        let cpu_facts = read("A (CPU)", &cpu);
        let card_facts = read("B (card)", &card);
        admit(&cpu_facts, &card_facts, cpu == card)?;
        let owner = Self::new(backing, cpu.clone()).ok_or(Refusal::Allocator)?;
        // Landings in A and hand-outs given back are told at B, where the title's textures are.
        if cpu != card && !owner.allocations.set_twin(card.start) {
            return Err(Refusal::Twin);
        }
        let added_twin = cpu != card && !card_facts.gpu_only_holds;
        if added_twin && !gpu_only::register(card.start, card.len()) {
            return Err(Refusal::Twin);
        }
        if !owner.register() {
            if added_twin {
                gpu_only::release(card.start, card.len());
            }
            return Err(Refusal::Registration);
        }
        assets::open(cpu);
        Ok(owner)
    }
}

impl<V: Views> Host for ProviderBacking<V> {
    fn commit(&mut self, at: usize, len: usize, kind: Kind) -> bool {
        if self.rollback_failed
            || len == 0
            || !(at | len).is_multiple_of(PAGE)
            || at < self.cpu.start
            || at.checked_add(len).is_none_or(|end| end > self.cpu.end)
            || self
                .live
                .range(..at + len)
                .next_back()
                .is_some_and(|(&start, mapping)| start + mapping.len > at)
        {
            return false;
        }
        // Before a reserved range takes the address: pages mapped later in a block refused for
        // good would not map, and the title holds the range by then. So the blocks under it are
        // readied now as for its pages (a range's, in RAM): one in card memory gives it back, and
        // one whose card memory would not go is stuck, and passed over.
        if self.refuses(at, len) {
            return false;
        }
        let reserved = self.reserve_next;
        if reserved {
            if !self.ready_memory(self.blocks_of(at, len), self.reserved_kind()) {
                return false;
            }
            self.reserve_next = false;
            self.counts.reserved_commits += 1;
        } else if !self.back(at, len, kind) {
            return false;
        }
        self.counts.live_bytes += len as u64;
        self.live.insert(
            at,
            Mapping {
                len,
                reserved,
                mapped: Default::default(),
            },
        );
        true
    }

    fn decommit(&mut self, at: usize, len: usize) -> bool {
        if self.live.get(&at).is_none_or(|mapping| mapping.len != len) {
            return false;
        }
        let mapping = self.live.remove(&at).unwrap();
        self.counts.live_bytes -= len as u64;
        if mapping.reserved {
            for page in mapping.mapped {
                self.let_page_go(at + page as usize * PAGE);
            }
        } else {
            self.drop_pages(at, len);
        }
        self.let_go(at, len);
        true
    }

    fn written(&self, _: usize, _: usize) -> bool {
        // The allocation owner closes admission and drains its holds before returning backing.
        false
    }

    fn refuses(&self, at: usize, len: usize) -> bool {
        at >= self.cpu.start
            && self
                .blocks_of(at, len)
                .any(|index| self.blocks.get(&index).is_some_and(|block| block.stuck))
    }

    fn released(&mut self, at: usize, len: usize) {
        assets::released(at, len);
    }

    fn unmapped(&mut self, _: usize, _: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use pengvin_gpu::pager_vram::Bind;

    const A: usize = 0x1000_0000;
    const B: usize = 0x2000_0000;
    const WINDOW: usize = 4 * GRAIN;

    #[derive(Default)]
    struct Fake {
        pools: Vec<u32>,
        /// The pools made in card memory.
        on_card: Vec<u32>,
        shown: BTreeMap<usize, (u32, usize)>,
        next: u32,
        refuse_pool: bool,
        refuse_show: Option<usize>,
        refuse_hide: Option<usize>,
        let_go: Vec<(usize, usize)>,
        handed: Vec<(usize, usize)>,
        /// Window-B blocks in card memory now, and every bind and unbind in order.
        bound: std::collections::BTreeSet<usize>,
        vram_calls: Vec<(bool, usize)>,
        /// No card memory for a bind.
        refuse_bind: bool,
        /// The driver refuses the bind at this window-B block, or every bind.
        driver_refuses_bind: Option<usize>,
        driver_refuses_every_bind: bool,
        /// Binds asked of the driver, refused or not.
        bind_asks: usize,
        refuse_unbind: bool,
        /// Window-B addresses returned by `drain_vram_blocks` under `Pressure::Drain`.
        drain_blocks: Vec<usize>,
    }

    impl Fake {
        /// Whether `[at, at + len)` is shown whole by the views shown now.
        fn shows(&self, at: usize, len: usize) -> bool {
            let mut next = at;
            for (&start, &(_, n)) in self.shown.range(..at + len) {
                if start <= next && next < start + n {
                    next = start + n;
                }
            }
            next >= at + len
        }
    }

    impl Views for Fake {
        fn pool(&mut self, _: usize) -> Option<u32> {
            if self.refuse_pool {
                return None;
            }
            self.next += 1;
            self.pools.push(self.next);
            Some(self.next)
        }

        fn card_block(&mut self) -> Option<u32> {
            let pool = self.pool(GRAIN);
            self.on_card.extend(pool);
            pool
        }

        fn lives_on_card(&self, pool: u32) -> bool {
            self.on_card.contains(&pool)
        }

        fn show(&mut self, pool: u32, _: usize, at: usize, len: usize) -> bool {
            assert!(self.shown.insert(at, (pool, len)).is_none());
            self.refuse_show != Some(at)
        }

        fn hide(&mut self, at: usize, len: usize) -> bool {
            assert!(
                !self.bound.iter().any(|&b| b < at + len && at < b + GRAIN),
                "a view hidden under card memory still bound"
            );
            if self.refuse_hide == Some(at) {
                return false;
            }
            self.shown.remove(&at);
            true
        }

        fn discard(&mut self, pool: u32) {
            assert!(!self.shown.values().any(|&(id, _)| id == pool));
            self.pools.retain(|&id| id != pool);
        }

        fn let_go(&mut self, at: usize, len: usize, _: bool) {
            self.let_go.push((at, len));
        }

        fn handed_again(&mut self, at: usize, len: usize) {
            self.handed.push((at, len));
        }

        fn bind_vram(&mut self, b: usize) -> Bind {
            // As `um::map_gpu_only_keep_cpu`: the whole block shown, not bound already.
            assert!(self.shows(b, GRAIN), "a bind over a block not shown whole at B");
            assert!(!self.bound.contains(&b), "bound twice");
            if self.refuse_bind {
                return Bind::NoMemory;
            }
            self.bind_asks += 1;
            if self.driver_refuses_every_bind || self.driver_refuses_bind == Some(b) {
                return Bind::Refused;
            }
            self.vram_calls.push((true, b));
            assert!(self.bound.insert(b));
            Bind::Bound
        }

        fn bind_live(&mut self, _a: usize, b: usize) -> Bind {
            self.bind_vram(b)
        }

        fn unbind_vram(&mut self, b: usize) -> bool {
            assert!(self.bound.contains(&b), "an unbind of a block not bound");
            if self.refuse_unbind {
                return false;
            }
            self.vram_calls.push((false, b));
            self.bound.remove(&b)
        }

        fn drain_vram_blocks(&self) -> Vec<usize> {
            self.drain_blocks.iter().copied().filter(|b| self.bound.contains(b)).collect()
        }
    }

    fn backing(card: usize, cap: usize, views: Fake) -> ProviderBacking<Fake> {
        ProviderBacking::new(views, A..A + WINDOW, card..card + WINDOW, cap).unwrap()
    }

    fn block(index: usize) -> usize {
        A + index * GRAIN
    }

    /// A reserved window of the title's, touching neither registry.
    const PLAIN: Facts = Facts {
        in_title_space: true,
        title_reserved: true,
        cpu_only_touches: false,
        cpu_only_is: false,
        cpu_only_holds: false,
        gpu_only_touches: false,
        gpu_only_holds: false,
    };
    /// Window A as the title reserves it: exactly its CPU-only reservation.
    const CPU_ONLY: Facts = Facts {
        cpu_only_touches: true,
        cpu_only_is: true,
        cpu_only_holds: true,
        ..PLAIN
    };
    /// Window B as the title reserves it: the GPU-only twin.
    const TWIN: Facts = Facts {
        gpu_only_touches: true,
        gpu_only_holds: true,
        ..PLAIN
    };

    #[test]
    fn nv05_takes_window_a_as_exactly_its_cpu_only_reservation() {
        assert_eq!(admit(&CPU_ONLY, &TWIN, false), Ok(()));
        // The twin not yet registered: from_windows registers it.
        assert_eq!(admit(&CPU_ONLY, &PLAIN, false), Ok(()));
        // A not CPU-only at all is ordinary title memory.
        assert_eq!(admit(&PLAIN, &TWIN, false), Ok(()));
        // One window for both views, touching neither registry.
        assert_eq!(admit(&PLAIN, &PLAIN, true), Ok(()));
    }

    #[test]
    fn nv05_past_its_cap_commits_and_the_trimmer_gives_back_the_longest_idle() {
        let mut host = backing(B, 2 * GRAIN, Fake::default());
        assert!(host.commit(block(0), PAGE, Kind::Cpu));
        assert!(host.commit(block(1), PAGE, Kind::Gpu));
        assert!(host.decommit(block(1), PAGE));
        assert!(host.decommit(block(0), PAGE));
        // A commit past the cap is made all the same, counted, and nothing is hidden here.
        assert!(host.commit(block(2), PAGE, Kind::Gpu));
        let counts = host.counts();
        assert_eq!(
            (counts.cap_hits, counts.cap_refused, counts.evicted),
            (1, 1, 0)
        );
        assert_eq!(host.backed(), (3 * GRAIN, 2 * GRAIN));
        // The trimmer's candidates: idle blocks, idle longest first (block 1 went first).
        let victims = host.trim_candidates(8);
        assert_eq!(
            victims
                .iter()
                .map(|v| match v {
                    Victim::Block(i, _) => *i,
                    Victim::Page(..) => usize::MAX,
                })
                .collect::<Vec<_>>(),
            [1, 0]
        );
        assert!(host.trim(victims[0]));
        assert!(!host.views.shown.contains_key(&block(1)));
        assert!(!host.views.shown.contains_key(&(B + GRAIN)));
        assert_eq!(host.views.pools, [1, 3]);
        assert_eq!(host.backed().0, 2 * GRAIN);
        // A victim that came back into use is not taken.
        assert!(host.commit(block(0), PAGE, Kind::Cpu));
        assert!(!host.trim(victims[1]));
        assert_eq!(host.counts().evicted, 1);
    }

    #[test]
    fn nv05_backs_a_reserved_range_only_where_the_title_maps_it() {
        let mut host = backing(B, WINDOW, Fake::default());
        host.reserve_next();
        assert!(host.commit(block(0), 3 * GRAIN, Kind::Gpu));
        assert!(host.views.pools.is_empty(), "an address only");
        assert_eq!(host.counts().reserved_commits, 1);
        // Three pages where no block is made: sparse, a 64 KiB pool each, at A and B.
        let page = block(1) + PAGE;
        assert_eq!(host.map_pages(page, 3 * PAGE, true), 3);
        assert_eq!(host.views.pools, [1, 2, 3]);
        assert_eq!(host.views.shown.get(&page), Some(&(1, PAGE)));
        assert_eq!(host.views.shown.get(&(B + GRAIN + PAGE)), Some(&(1, PAGE)));
        assert_eq!(host.map_pages(page, PAGE, true), 0, "mapped already");
        let counts = host.counts();
        assert_eq!((counts.reserved_mapped_pages, counts.page_pools), (3, 3));
        assert_eq!(counts.backed_bytes, 3 * PAGE as u64);
        assert_eq!(counts.footprint, [0, 0, 0, 0, 3 * PAGE as u64]);
        // Eight pages of a block not made: dense, through the block, one show a window.
        assert_eq!(host.map_pages(block(2), 8 * PAGE, true), 8);
        assert_eq!(host.views.pools, [1, 2, 3, 4]);
        assert_eq!(host.views.shown.get(&block(2)), Some(&(4, 8 * PAGE)));
        assert_eq!(host.counts().reserved_blocks[3], [1, 8, 0]);
        // One more page of that block, which it does not show: a pool, the block not shown more.
        assert_eq!(host.map_pages(block(2) + 20 * PAGE, PAGE, true), 1);
        assert_eq!(host.views.pools.len(), 5);
        assert_eq!(host.blocks[&2].live, 8);
        // A page it shows: through it, no call.
        let calls = host.counts().calls;
        assert_eq!(host.map_pages(block(2) + 9 * PAGE, PAGE, false), 0);
        assert_eq!(host.counts().calls, calls);
        // Unmapping lets the pages go, told once for each run at each window; the pools stay,
        // idle, and a map again makes no call.
        assert_eq!(host.map_pages(block(1), 3 * PAGE, false), 2);
        assert_eq!(
            host.views.let_go,
            [(page, 2 * PAGE), (B + GRAIN + PAGE, 2 * PAGE)]
        );
        let calls = host.counts().calls;
        assert_eq!(host.map_pages(page, PAGE, true), 1);
        assert_eq!(host.counts().calls, calls);
        // Outside any reserved range nothing changes.
        assert!(host.commit(block(3), PAGE, Kind::Gpu));
        assert_eq!(host.map_pages(block(3), PAGE, true), 0);
        // The range goes back with pages still mapped: they are let go with it.
        assert!(host.decommit(block(0), 3 * GRAIN));
        assert_eq!(host.counts().reserved_mapped_pages, 0);
        assert!(!host.pages[&page].live);
        assert_eq!(host.blocks[&2].live, 0);
        // A block shown there later for another hand-out first takes the idle page pools away.
        assert!(host.commit(block(1), 4 * PAGE, Kind::Cpu));
        assert!(host.pages.range(block(1)..block(2)).next().is_none());
    }

    #[test]
    fn nv05_trims_outside_the_lock_and_a_show_there_waits_for_the_hide() {
        for refused in [false, true] {
            let mut host = backing(B, GRAIN, Fake::default());
            assert!(host.commit(block(0), PAGE, Kind::Gpu));
            assert!(host.decommit(block(0), PAGE));
            let victim = host.trim_candidates(1)[0];
            let detached = host.detach(victim).unwrap();
            assert!(host.detach(victim).is_none());
            let mut views = Fake {
                shown: std::mem::take(&mut host.views.shown),
                pools: std::mem::take(&mut host.views.pools),
                refuse_hide: refused.then_some(B),
                ..Fake::default()
            };
            let (ready, start) = std::sync::mpsc::sync_channel(0);
            let hider = std::thread::spawn(move || {
                start.recv().unwrap();
                let hidden = retire(&mut views, detached).is_ok();
                assert_eq!(hidden, views.shown.is_empty() && views.pools.is_empty());
                hidden
            });
            ready.send(()).unwrap();
            let reused = host.commit(block(0), PAGE, Kind::Gpu);
            assert_eq!(hider.join().unwrap(), !refused);
            assert_eq!(reused, !refused);
        }
    }

    fn vram_backing(views: Fake) -> ProviderBacking<Fake> {
        let mut host = backing(B, WINDOW, views);
        assert!(host.place_in_vram());
        host
    }

    #[test]
    fn vram_binds_a_placed_block_once_shown_whole_and_ram_kinds_never() {
        let mut host = vram_backing(Fake::default());
        assert!(host.commit(block(3) + PAGE, PAGE, Kind::Gpu));
        let b3 = B + 3 * GRAIN;
        assert_eq!(host.views.vram_calls, [(true, b3)]);
        assert!(host.views.shows(b3, GRAIN), "shown whole at B for the bind");
        assert!(host.views.shows(block(3), GRAIN), "and at A");
        // Another placed chunk there: no bind more, no call at all.
        let calls = host.counts().calls;
        assert!(host.commit(block(3) + 4 * PAGE, PAGE, Kind::Gpu));
        assert_eq!(host.counts().calls, calls);
        // Virtual chunks and ranges stay RAM, shown only where committed.
        assert!(host.commit(block(0), PAGE, Kind::Cpu));
        assert!(host.commit(block(1), PAGE, Kind::Range));
        assert_eq!(host.views.vram_calls.len(), 1);
        assert!(!host.views.shows(B + GRAIN, 2 * PAGE));
        let counts = host.counts();
        assert_eq!(counts.kinds, [1, 1, 1]);
        assert_eq!((counts.vram_blocks, counts.vram_binds), (1, 1));
        // A reserved range's mapped pages are a range's: RAM.
        host.reserve_next();
        assert!(host.commit(block(2), GRAIN, Kind::Range));
        assert_eq!(host.map_pages(block(2), 8 * PAGE, true), 8);
        assert_eq!(host.views.vram_calls.len(), 1);
        assert_eq!(host.blocks[&2].kind, Kind::Range);
    }

    #[test]
    fn vram_a_block_changing_memory_is_unbound_or_bound_and_never_mixed_while_live() {
        let mut host = vram_backing(Fake::default());
        let b1 = B + GRAIN;
        assert!(host.commit(block(1), PAGE, Kind::Gpu));
        // A virtual chunk into a block with a live placed chunk is refused, loudly.
        assert!(!host.commit(block(1) + PAGE, PAGE, Kind::Cpu));
        assert_eq!(host.counts().vram_mixed, 1);
        assert!(host.decommit(block(1), PAGE));
        // Idle: the virtual chunk takes it, the card reads its RAM again.
        assert!(host.commit(block(1) + PAGE, PAGE, Kind::Cpu));
        assert_eq!(host.views.vram_calls, [(true, b1), (false, b1)]);
        assert!(!host.commit(block(1), PAGE, Kind::Gpu), "the other way round too");
        assert!(host.decommit(block(1) + PAGE, PAGE));
        assert!(host.commit(block(1), PAGE, Kind::Gpu));
        assert_eq!(host.views.vram_calls, [(true, b1), (false, b1), (true, b1)]);
        let counts = host.counts();
        assert_eq!((counts.vram_binds, counts.vram_unbinds, counts.vram_mixed), (2, 1, 2));
        assert_eq!(counts.kinds, [0, 1, 0]);
    }

    #[test]
    fn vram_an_evicted_block_is_unbound_before_its_views_go() {
        let mut host = vram_backing(Fake::default());
        assert!(host.commit(block(2), PAGE, Kind::Gpu));
        assert!(host.decommit(block(2), PAGE));
        // The fake's hide refuses a view still under card memory.
        let victim = host.trim_candidates(1)[0];
        assert!(host.trim(victim));
        assert_eq!(host.views.vram_calls, [(true, B + 2 * GRAIN), (false, B + 2 * GRAIN)]);
        assert!(host.views.shown.is_empty());
        // A block whose card memory would not go is kept for good, bound, its views shown.
        let mut host = vram_backing(Fake { refuse_unbind: true, ..Fake::default() });
        assert!(host.commit(block(2), PAGE, Kind::Gpu));
        assert!(host.decommit(block(2), PAGE));
        let victim = host.trim_candidates(1)[0];
        assert!(!host.trim(victim));
        let counts = host.counts();
        assert_eq!((counts.vram_unbind_failed, counts.stuck, counts.evicted), (1, 1, 0));
        assert!(host.trim_candidates(1).is_empty());
        // The card may read its card memory or its RAM there: it takes no chunk of either kind,
        // refused for good, and the driver is not asked again.
        let calls = host.views.vram_calls.len();
        assert!(!host.commit(block(2), PAGE, Kind::Gpu), "nothing more there");
        assert!(!host.commit(block(2) + PAGE, PAGE, Kind::Cpu));
        assert!(host.refuses(block(2) + PAGE, PAGE));
        assert_eq!(host.views.vram_calls.len(), calls);
        assert_eq!(host.counts().vram_unbind_failed, 1);
    }

    #[test]
    fn vram_a_block_that_cannot_be_bound_stays_in_ram_and_pregrow_binds() {
        let mut host = vram_backing(Fake { refuse_bind: true, ..Fake::default() });
        // The commit holds, the block in RAM at B; a second placed chunk there joins it without
        // a bind, since card memory would not hold the first.
        assert!(host.commit(block(3), PAGE, Kind::Gpu));
        assert!(host.views.shows(block(3), GRAIN), "the card reads the block's RAM");
        assert!(host.commit(block(3) + PAGE, PAGE, Kind::Gpu));
        assert_eq!(host.counts().vram_bind_failed, 1);
        // Once empty, the next placed chunk tries the bind again.
        assert!(host.decommit(block(3), PAGE));
        assert!(host.decommit(block(3) + PAGE, PAGE));
        assert!(host.commit(block(3), PAGE, Kind::Gpu));
        assert_eq!(host.counts().vram_bind_failed, 2);
        assert!(!host.pregrow(Kind::Gpu));
        assert_eq!(host.counts().vram_bind_failed, 3);
        assert_eq!(host.counts().vram_blocks, 0);
        // Grown ahead for placed chunks: made, shown whole and bound on our thread.
        let mut host = vram_backing(Fake::default());
        assert!(host.pregrow(Kind::Gpu));
        assert_eq!(host.views.vram_calls, [(true, B + 3 * GRAIN)]);
        let calls = host.counts().calls;
        assert!(host.commit(block(3) + PAGE, PAGE, Kind::Gpu));
        assert_eq!(host.counts().calls, calls, "a commit there makes no call");
        assert!(host.pregrow(Kind::Cpu));
        assert_eq!(host.views.vram_calls.len(), 1);
    }
}

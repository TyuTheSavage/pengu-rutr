//! The feed sends changed 4-byte words in full so a CPU pointer cannot keep part of a card
//! counter, and a card byte in a word the CPU changed takes RAM's value. What it does not do:
//! a word the CPU rewrites with its last sent value can keep the card's; and what the card writes
//! never comes back to RAM.

use std::collections::{BTreeMap, HashMap, HashSet, btree_map::Entry};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

use super::ffi::*;

mod card;
mod census;
mod parallel;
mod shadows;
pub(crate) mod watch;

pub use card::{On, VkCopies};
use shadows::{FxHashMap, HolderBlockCache, Shadows};
pub use watch::Dirty;

pub const PAGE: u64 = pengvin_linux::mem::PAGE as u64;

const MAX_REGIONS: usize = 65536;

const MAX_PAGE_RUNS: usize = 16;

pengvin_core::switch!(FEED_EXACT = "dev.gpu.feed_exact", Nvidia, Live,
    "The copy of title memory sends only the words the CPU changed: without it, a 4 KiB page changed in more than 16 places is sent from the first to the last, over what the card wrote between them.",
    suspect, fix);
pengvin_core::switch!(FEED_WRITTEN_PAGES = "dev.gpu.feed_written_pages", Never, Live,
    "The copy of title memory sends whole every page the CPU wrote, so a word rewritten with its last value replaces what the card left there.",
    probe);

fn page_runs_cap() -> usize {
    if FEED_EXACT.on() { PAGE as usize / 8 } else { MAX_PAGE_RUNS }
}

/// Minimum contiguous all-zero run that uses `vkCmdFillBuffer` instead of the single
/// `vkCmdCopyBuffer` staging path, preventing scattered single-page fills (e.g. RADV SDMA).
const MIN_ZERO_FILL: u64 = 16 * PAGE;

const MAX_ZERO_FILL: u64 = 256 << 20;

const READ_CHUNK_PAGES: usize = 64;

const SAY: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub at: u64,
    pub end: u64,
    pub pool: u64,
    pub delta: u64,
}

impl View {
    fn offset(&self, at: u64) -> u64 {
        at.wrapping_add(self.delta)
    }
}

fn shared(views: &[View]) -> (u64, u64) {
    let shown = views.iter().map(|v| v.end - v.at).sum();
    let mut runs: Vec<(u64, u64, u64)> = views
        .iter()
        .map(|v| (v.pool, v.offset(v.at), v.offset(v.at) + (v.end - v.at)))
        .collect();
    runs.sort_unstable();
    let mut distinct = 0;
    let mut open: Option<(u64, u64, u64)> = None;
    for (pool, from, to) in runs {
        match &mut open {
            Some((p, _, end)) if *p == pool && from <= *end => *end = (*end).max(to),
            _ => {
                if let Some((_, f, e)) = open {
                    distinct += e - f;
                }
                open = Some((pool, from, to));
            }
        }
    }
    if let Some((_, f, e)) = open {
        distinct += e - f;
    }
    (shown, distinct)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    Given(u64, u64),
    /// `[at, at + len)` is bound to the piece `[from, from + len)` holds: a page that takes
    /// `from`'s shadow is not sent whole over what the card wrote through `from`.
    Joined { at: u64, from: u64, len: u64 },
    Fresh(u64, u64),
    Taken(u64, u64),
    /// The CPU rewrote `[at, end)`, even where the bytes match the shadow.
    Announced { at: u64, end: u64 },
}

pub enum PageRun {
    Direct { ptr: *const u8, pages: usize },
    Fallback,
    Missing,
}

pub trait Title {
    /// The second generation is the table's store generation before reading the CPU views.
    fn cpu_generation(&self) -> Option<(u64, u64)> {
        None
    }
    fn cpu(&self) -> Vec<View>;
    /// Equal `Some` generations must identify the same card views for this feed.
    /// `None` disables caching.
    fn card_generation(&self) -> Option<u64> {
        None
    }
    fn card(&self, at: u64, end: u64) -> Vec<View>;
    fn read(&self, pool: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult>;
    fn changed_page_run(
        &self,
        _pool: u64,
        _offset: u64,
        _max_pages: usize,
    ) -> Result<PageRun, VkResult> {
        Ok(PageRun::Fallback)
    }
    fn read_changed(&self, pool: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult> {
        self.read(pool, offset, out)
    }
    /// For a pool range `[offset, end)`, returns `Some((is_hole, run_end))` where
    /// `[offset, run_end)` is either a sparse hole of guaranteed zeros (`is_hole = true`) or
    /// resident data (`is_hole = false`), or `None` if `pool` is no longer present.
    fn sparse_run(&self, _pool: u64, _offset: u64, end: u64) -> Option<(bool, u64)> {
        Some((false, end))
    }
    fn write_pool(&self, _pool: u64, _offset: u64, _bytes: &[u8]) -> Result<bool, VkResult> {
        Ok(false)
    }
    /// The card memory and offset in it that `page` is bound to, the same for every address that
    /// shares the piece.
    fn piece_of(&self, _page: u64) -> Option<(u64, u64)> {
        None
    }
    /// If `page` is bound to card memory, returns `(end, memory, delta)` where every address `a`
    /// in `[page, end)` maps to `(memory, a.wrapping_add(delta))`.
    fn piece_run(&self, page: u64) -> Option<(u64, u64, u64)> {
        let (memory, offset) = self.piece_of(page)?;
        Some((page.saturating_add(PAGE), memory, offset.wrapping_sub(page)))
    }
    /// Bytes of card memory bound to addresses when `card` was last published.
    fn piece_bytes(&self) -> u64 {
        0
    }
}

pub type Held<'a> = &'a dyn Fn(&mut dyn FnMut(&dyn Title));

pub type Lanes<'a> = &'a dyn Fn() -> Result<Vec<(VkSemaphore, u64)>, VkResult>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Written {
    Pages(Vec<u64>),
    Partial { pages: Vec<u64>, unwatched: Vec<Range<u64>> },
    All,
}

pub struct WatchRun {
    at: u64,
    end: u64,
    listed: Option<u64>,
    stores: u64,
}

impl WatchRun {
    pub fn range(&self) -> Range<u64> {
        self.at..self.end
    }

    #[cfg(test)]
    fn new(at: u64, end: u64) -> Self {
        Self { at, end, listed: None, stores: pengvin_linux::mem::Table::store_generation() }
    }
}

pub trait Watch {
    fn written(&mut self, run: &mut WatchRun) -> Written;

    fn written_batch(
        &mut self,
        runs: &mut [WatchRun],
        emit: &mut dyn FnMut(usize, Written),
    ) {
        for (idx, run) in runs.iter_mut().enumerate() {
            emit(idx, self.written(run));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub from: u64,
    pub at: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendResult {
    Ok,
    Wait(VkSemaphore, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flushed {
    Ready(Option<(VkSemaphore, u64)>),
    Wait(VkSemaphore, u64),
}

pub trait Copies {
    fn budget(&self) -> usize;

    /// Reserves a host-cached staging slice of up to `want` bytes (at least `min_len`) directly
    /// inside the copy ring so `Pages::stage` can write into it once without a separate host buffer.
    fn reserve_direct(
        &mut self,
        _want: usize,
        _min_len: usize,
    ) -> Result<Option<(u64, *mut u8, usize)>, VkResult> {
        Ok(None)
    }

    /// Submits a batch whose bytes were already staged into `[at, at + len)` via `reserve_direct`.
    fn send_direct(
        &mut self,
        _at: u64,
        _len: u64,
        _regions: &[Region],
        _zeros: &[(u64, u64)],
        _waits: &[(VkSemaphore, u64)],
        _signal: u64,
    ) -> Result<SendResult, VkResult> {
        Err(VK_ERROR_INITIALIZATION_FAILED)
    }

    fn send(
        &mut self,
        staged: &[u8],
        regions: &[Region],
        zeros: &[(u64, u64)],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Whole,
    Handoff,
    Announced,
    Changed {
        pool: u64,
        offset: u64,
        unwatched: bool,
    },
}

impl Kind {
    fn batched(self) -> bool {
        matches!(self, Self::Whole | Self::Handoff | Self::Changed { unwatched: true, .. })
    }

    fn mark(self) -> Option<(u64, u64, bool)> {
        match self {
            Self::Changed {
                pool,
                offset,
                unwatched,
            } => Some((pool, offset, unwatched)),
            _ => None,
        }
    }
}

pub struct FeedSnapshot {
    pub shadowed: Vec<(u64, u64)>,
    pub held: Duration,
}

#[derive(Default)]
struct WholePages {
    leaves: BTreeMap<u64, u64>,
    len: usize,
}

impl WholePages {
    const SPAN: u64 = 64 * PAGE;

    fn leaf(page: u64) -> u64 {
        page - page % Self::SPAN
    }

    fn bit(page: u64) -> u64 {
        1 << (page % Self::SPAN / PAGE)
    }

    fn insert(&mut self, page: u64) {
        debug_assert!(page.is_multiple_of(PAGE));
        let mask = self.leaves.entry(Self::leaf(page)).or_default();
        let bit = Self::bit(page);
        self.len += usize::from(*mask & bit == 0);
        *mask |= bit;
    }

    fn remove(&mut self, page: u64) {
        if !page.is_multiple_of(PAGE) {
            return;
        }
        if let Entry::Occupied(mut leaf) = self.leaves.entry(Self::leaf(page)) {
            let bit = Self::bit(page);
            let mask = leaf.get_mut();
            self.len -= usize::from(*mask & bit != 0);
            *mask &= !bit;
            if *mask == 0 {
                leaf.remove();
            }
        }
    }

    fn contains(&self, page: u64) -> bool {
        page.is_multiple_of(PAGE)
            && self
                .leaves
                .get(&Self::leaf(page))
                .is_some_and(|mask| mask & Self::bit(page) != 0)
    }

    fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    fn over(&self, at: u64, end: u64) -> impl Iterator<Item = u64> + '_ {
        self.leaves
            .range(Self::leaf(at)..=Self::leaf(end))
            .flat_map(|(&base, &bits)| {
                let mut mask = bits;
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let page = base + u64::from(mask.trailing_zeros()) * PAGE;
                    mask &= mask - 1;
                    Some(page)
                })
            })
            .filter(move |&page| at <= page && page < end)
    }
}

#[derive(Default)]
struct Pages {
    shadows: Shadows,
    claimed: Ranges,
    initialized: Ranges,
    announced: Ranges,
    /// Landed bytes, or staged spans from in-place shadow updates whose send failed, that the
    /// card has not been sent, at each address with a copy of them. They move with the copy and
    /// are forgotten with it, so they name the piece's bytes whatever a bind does. An address
    /// with no copy is sent whole or takes a copy, and what it owes, by a `Joined`.
    owed: Ranges,
    whole: WholePages,
    carry: Marked,
    cpu_generation: Option<(u64, u64)>,
    views: Vec<View>,
    card_views: Option<(u64, Vec<View>)>,
    watch_runs: Vec<WatchRun>,
    watch_ranges: Vec<Range<usize>>,
    counts: Counts,
    reported: Counts,
    interval_watch_flushes: u64,
    interval_watch_asks: u64,
    interval_watch: Duration,
    census: census::Census,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Kinds {
    pub heap: u64,
    pub textures: u64,
    pub combined: u64,
    pub rest: u64,
}

impl Kinds {
    pub fn of(
        shadowed: &[(u64, u64)],
        heap: &[(u64, u64)],
        textures: &[(u64, u64)],
        combined: &[(u64, u64)],
    ) -> Self {
        let shadowed = page_runs(shadowed);
        let heap = overlap(&shadowed, &page_runs(heap));
        let textures = subtract(&overlap(&shadowed, &page_runs(textures)), &heap);
        let combined = subtract(
            &subtract(&overlap(&shadowed, &page_runs(combined)), &heap),
            &textures,
        );
        let in_heap = count(&heap);
        let in_textures = count(&textures);
        let in_combined = count(&combined);
        Self {
            heap: in_heap,
            textures: in_textures,
            combined: in_combined,
            rest: count(&shadowed) - in_heap - in_textures - in_combined,
        }
    }
}

#[derive(Default)]
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    fn insert(&mut self, at: u64, end: u64) {
        if at >= end {
            return;
        }
        let first = self.0.partition_point(|&(_, to)| to < at);
        let last = first + self.0[first..].partition_point(|&(from, _)| from <= end);
        let mut range = (at, end);
        if first < last {
            range = (at.min(self.0[first].0), end.max(self.0[last - 1].1));
        }
        self.0.splice(first..last, [range]);
    }

    fn remove(&mut self, at: u64, end: u64) {
        if at >= end {
            return;
        }
        let first = self.0.partition_point(|&(_, to)| to <= at);
        let last = first + self.0[first..].partition_point(|&(from, _)| from < end);
        if first < last {
            let from = self.0[first].0;
            let to = self.0[last - 1].1;
            let left = (from < at).then_some((from, at));
            let right = (to > end).then_some((end, to));
            self.0.splice(first..last, left.into_iter().chain(right));
        }
    }

    fn over(&self, at: u64, end: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        let first = self.0.partition_point(|&(_, to)| to <= at);
        self.0[first..]
            .iter()
            .take_while(move |&&(from, _)| from < end)
            .map(move |&(from, to)| (from.max(at), to.min(end)))
    }

    fn contains(&self, at: u64) -> bool {
        let first = self.0.partition_point(|&(_, to)| to <= at);
        self.0.get(first).is_some_and(|&(from, _)| from <= at)
    }

    #[cfg(target_arch = "x86_64")]
    fn reaches(&self, from: &mut usize, page: u64) -> bool {
        while self.0.get(*from).is_some_and(|&(_, end)| end <= page) {
            *from += 1;
        }
        self.0.get(*from).is_some_and(|&(at, _)| at < page + PAGE)
    }
}

fn page_runs(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut sorted: Vec<_> = ranges
        .iter()
        .filter_map(|&(at, end)| page_range(at, end))
        .collect();
    sorted.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (at, end) in sorted {
        match runs.last_mut() {
            Some(last) if last.1 >= at => last.1 = last.1.max(end),
            _ => runs.push((at, end)),
        }
    }
    runs
}

fn page_range(at: u64, end: u64) -> Option<(u64, u64)> {
    (end > at).then_some((at & !(PAGE - 1), end.saturating_add(PAGE - 1) & !(PAGE - 1)))
}

fn overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        let (at, end) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if at < end {
            out.push((at, end));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn subtract(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut j = 0;
    for &(mut at, end) in a {
        while j < b.len() && b[j].1 <= at {
            j += 1;
        }
        while j < b.len() && b[j].0 < end {
            if b[j].0 > at {
                out.push((at, b[j].0));
            }
            at = b[j].1.max(at);
            if at >= end {
                break;
            }
            j += 1;
        }
        if at < end {
            out.push((at, end));
        }
    }
    out
}

fn count(runs: &[(u64, u64)]) -> u64 {
    runs.iter().map(|&(at, end)| (end - at) / PAGE).sum()
}

pub fn written_unseen(store: pengvin_linux::mem::Store, offset: u64, len: u64) {
    let provider =
        crate::console_side::context().and_then(|ctx| ctx.title_provider().ok());
    if let Some(provider) = provider {
        provider.wrote_unseen(store, offset, len);
    }
}

/// The title's owner ranges for the feed's census (`feed/census.rs`), as `tell` reads them.
fn owners() -> census::Owners {
    census::Owners::new(
        &crate::um::asked_heap(),
        &crate::console_side::source_memory(),
        &crate::um::asked_combined(),
    )
}

pub(crate) fn tell(when: &str) {
    if !pengvin_probe::ON && when != crate::AT_DEVICE_LOSS {
        return;
    }
    let Some(provider) =
        crate::console_side::context().and_then(|ctx| ctx.title_provider().ok())
    else {
        return;
    };
    let Some(snap) = provider.feed_snapshot() else {
        return;
    };
    let heap = crate::um::asked_heap();
    let textures = crate::console_side::source_memory();
    let combined = crate::um::asked_combined();
    let kinds = Kinds::of(&snap.shadowed, &heap, &textures, &combined);
    let mib = |pages: u64| (pages * PAGE) >> 20;
    let held_us = snap.held.as_micros() as u64;
    tracing::info!(
        when,
        shadow_mib = mib(kinds.heap + kinds.textures + kinds.combined + kinds.rest),
        heap_mib = mib(kinds.heap),
        textures_mib = mib(kinds.textures),
        combined_mib = mib(kinds.combined),
        rest_mib = mib(kinds.rest),
        held_us,
        "title memory: the feed's shadow by kind"
    );
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub copies: u64,
    pub whole: u64,
    pub compared: u64,
    pub bytes: u64,
    pub unwatched: u64,
    pub unwatched_preads: u64,
    pub unwatched_lookups: u64,
    pub unwatched_subs: u64,
    pub unread: u64,
}

// Page range and the start of its bytes in the upload.
type Segment = (u64, u64, usize);

struct Shadow {
    page: u64,
    shows: (u64, u64),
    segments: Range<usize>,
    slot: Option<u32>,
    nonzero: bool,
}

enum Upload<'a> {
    Host { bytes: &'a mut Vec<u8>, budget: usize },
    Ring { at: u64, ptr: *mut u8, cap: usize, len: usize },
}

impl Upload<'_> {
    fn budget(&self) -> usize {
        match self {
            Self::Host { budget, .. } => *budget,
            Self::Ring { cap, .. } => *cap,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Host { bytes, .. } => bytes.len(),
            Self::Ring { len, .. } => *len,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Host { bytes, .. } => bytes,
            Self::Ring { ptr, len, .. } => {
                // SAFETY: `ptr` was reserved from `Copies::reserve_direct` for `cap >= len`
                // and remains valid and unmodified until the submitted copy completes.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
        }
    }

    fn reserve(&mut self, end: usize) -> *mut u8 {
        match self {
            Self::Host { bytes, .. } => {
                bytes.reserve(end - bytes.len());
                bytes.as_mut_ptr()
            }
            Self::Ring { ptr, cap, .. } => {
                assert!(end <= *cap);
                *ptr
            }
        }
    }

    unsafe fn set_len(&mut self, end: usize) {
        match self {
            Self::Host { bytes, .. } => unsafe { bytes.set_len(end) },
            Self::Ring { len, .. } => *len = end,
        }
    }

    fn append(&mut self, bytes: &[u8]) -> usize {
        let from = self.len();
        let end = from + bytes.len();
        let dest = self.reserve(end);
        // SAFETY: `[from..end)` fits in the reserved staging slice.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest.add(from), bytes.len());
            self.set_len(end);
        }
        from
    }

    fn send(
        &self,
        copies: &mut impl Copies,
        batch: &Batch,
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult> {
        let Batch { regions, zeros, .. } = batch;
        match self {
            Self::Host { bytes, .. } => copies.send(bytes, regions, zeros, waits, signal),
            Self::Ring { at, len, .. } => copies.send_direct(*at, *len as u64, regions, zeros, waits, signal),
        }
    }
}

#[derive(Default)]
struct Batch {
    regions: Vec<Region>,
    zeros: Vec<(u64, u64)>,
    zero_bytes: u64,
    shadows: Vec<Shadow>,
    maybe_zero_slots: Vec<(u64, (u64, u64), u32)>,
    in_place_pages: Vec<u64>,
    segments: Vec<Segment>,
    zero_shadows: Vec<View>,
    initialized: Vec<u64>,
    dropped: Vec<u64>,
    counts: Counts,
    landed: Vec<u64>,
    alias_patches: Vec<(u64, Shadow)>,
}

/// A page to send, how, and the pool bytes it showed when planned.
type Work = (u64, Kind, Option<(u64, u64)>);

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct ParMeta {
    view: View,
    page: u64,
    kind: Kind,
    shadow_slot: u32,
    direct_eligible: bool,
    in_place: bool,
}

#[cfg(target_arch = "x86_64")]
impl ParMeta {
    fn shows(&self) -> (u64, u64) {
        (self.view.pool, self.view.offset(self.page))
    }

    fn shadow(&self, segments: Range<usize>, nonzero: bool) -> Shadow {
        Shadow {
            page: self.page,
            shows: self.shows(),
            segments,
            slot: Some(self.shadow_slot),
            nonzero,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Par {
    jobs: Vec<parallel::DiffJob>,
    metas: Vec<ParMeta>,
    chunk_ptrs: Vec<usize>,
    copies: Vec<parallel::PatchJob>,
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct ParRun {
    start: usize,
    skip_until: usize,
    all_changed: Option<bool>,
    pool_alias: Option<(u64, bool)>,
    piece_run: PieceRun,
    page_run: Option<(u64, u64, u64, usize)>,
}

#[derive(Default)]
struct Scratch {
    batch: Batch,
    stage: StageScratch,
    read_buf: Vec<u8>,
    now: Vec<u8>,
    diff: Ranges,
    work_raw: Vec<(u64, Kind)>,
    work_extra: Vec<(u64, Kind)>,
    #[cfg(target_arch = "x86_64")]
    par: Par,
    patch_exclusive: Vec<(u32, Range<usize>)>,
    patch_jobs: Vec<parallel::PatchJob>,
}

#[derive(Default)]
struct Planned {
    card: Vec<View>,
    card_generation: Option<u64>,
    work: Vec<Work>,
    saw_unwatched: bool,
    unwatched_ranges: u64,
}

impl Planned {
    fn refresh_card(&mut self, title: &dyn Title) {
        // A bind can change both the view and its piece between batches.
        let generation = title.card_generation();
        if generation.is_none() || generation != self.card_generation {
            self.card = title.card(0, u64::MAX);
            self.card_generation = generation;
        }
    }
}

#[derive(Default)]
struct StageScratch {
    /// End of the current contiguous `Kind::Whole` run in `work`, cached across batches of one
    /// flush so multi-batch uploads do not re-scan remaining work.
    whole_run_end: u64,
    staged: FxHashMap<(u64, u64), Range<usize>>,
    staged_zeros: FxHashMap<u64, Ranges>,
    staged_nonzeros: FxHashMap<u64, Ranges>,
    other_ranges: FxHashMap<u64, Ranges>,
}

type Views<'a> = std::iter::Peekable<std::iter::Copied<std::slice::Iter<'a, View>>>;

struct StagePage<'a> {
    view: View,
    page: u64,
    kind: Kind,
    piece: Option<(u64, u64)>,
    shadow_slot: Option<u32>,
    runs: &'a [(u64, u64)],
}

struct Staging<'a, 'buf> {
    upload: &'a mut Upload<'buf>,
    title: &'a dyn Title,
    work: &'a [Work],
    views: Views<'a>,
    next: usize,
    batch: &'a mut Batch,
    scratch: &'a mut StageScratch,
    saw_unwatched: bool,
    read_unwatched_counted: bool,
    holder_block_cache: HolderBlockCache,
    sparse: Sparse,
}

#[derive(Default)]
struct Sparse {
    pool: u64,
    start: u64,
    end: u64,
    hole: bool,
}

impl Sparse {
    fn run(&mut self, title: &dyn Title, pool: u64, at: u64, len: u64) -> Option<(bool, u64)> {
        if self.pool != pool || at < self.start || at >= self.end {
            let (hole, end) = title.sparse_run(pool, at, at + len)?;
            *self = Self {
                pool,
                start: at,
                end,
                hole,
            };
        }
        Some((self.hole, self.end))
    }

    fn splits(&self, pool: u64, at: u64) -> bool {
        self.pool == pool
            && if self.hole {
                at >= self.start && at < self.end
            } else {
                at >= self.end
            }
    }
}

#[derive(Default)]
struct PieceRun(Option<(u64, u64, u64)>);

impl PieceRun {
    fn at(&mut self, title: &dyn Title, page: u64) -> Option<(u64, u64, u64)> {
        if self.0.is_none_or(|(end, _, _)| page >= end) {
            self.0 = title.piece_run(page);
        }
        self.0
    }
}

impl StageScratch {
    fn clear_batch(&mut self) {
        self.staged.clear();
        for ranges in self.staged_zeros.values_mut() {
            ranges.0.clear();
        }
        for ranges in self.staged_nonzeros.values_mut() {
            ranges.0.clear();
        }
        for ranges in self.other_ranges.values_mut() {
            ranges.0.clear();
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn note_others(
        &mut self,
        title: &dyn Title,
        work: &[Work],
        named: impl Iterator<Item = (u64, u64)>,
    ) -> bool {
        let mut noted = false;
        let mut piece_run = PieceRun::default();
        for &(page, kind, _) in work {
            if !matches!(
                kind,
                Kind::Changed {
                    unwatched: false,
                    ..
                }
            ) && let Some((_, mem, delta)) = piece_run.at(title, page)
            {
                let at = page.wrapping_add(delta);
                self.other_ranges
                    .entry(mem)
                    .or_default()
                    .insert(at, at.saturating_add(PAGE));
                noted = true;
            }
        }
        for (at, end) in named {
            let mut cur = at;
            while cur < end {
                let Some((run_end, mem, delta)) = title.piece_run(cur) else {
                    cur = cur.saturating_add(PAGE);
                    continue;
                };
                let stop = run_end.min(end).max(cur.saturating_add(PAGE));
                let lo = cur.wrapping_add(delta);
                self.other_ranges
                    .entry(mem)
                    .or_default()
                    .insert(lo, lo.saturating_add(stop - cur));
                noted = true;
                cur = stop;
            }
        }
        noted
    }

    fn has_zero_page(&self, memory: u64, offset: u64) -> bool {
        self.staged_zeros
            .get(&memory)
            .is_some_and(|ranges| ranges.contains(offset))
    }

    fn overlaps_any(&self, memory: u64, lo: u64, hi: u64) -> bool {
        self.staged_zeros
            .get(&memory)
            .is_some_and(|ranges| ranges.over(lo, hi).next().is_some())
            || self
                .staged_nonzeros
                .get(&memory)
                .is_some_and(|ranges| ranges.over(lo, hi).next().is_some())
    }

    fn record_zero(&mut self, memory: u64, lo: u64, hi: u64) {
        self.staged_zeros.entry(memory).or_default().insert(lo, hi);
    }

    fn record_nonzero(&mut self, memory: u64, offset: u64) {
        self.staged_nonzeros
            .entry(memory)
            .or_default()
            .insert(offset, offset + PAGE);
    }
}

impl Batch {
    fn begin(&mut self, counts: Counts) {
        self.counts = counts;
        self.zero_bytes = 0;
        self.regions.clear();
        self.zeros.clear();
        self.shadows.clear();
        self.maybe_zero_slots.clear();
        self.in_place_pages.clear();
        self.segments.clear();
        self.landed.clear();
        self.alias_patches.clear();
        self.zero_shadows.clear();
        self.initialized.clear();
        self.dropped.clear();
    }

    fn has_card_work(&self) -> bool {
        !self.regions.is_empty() || !self.zeros.is_empty()
    }

    fn region_count(&self) -> usize {
        self.regions.len() + self.zeros.len()
    }

    fn extends_zero(&self, at: u64) -> bool {
        self.zeros
            .last()
            .is_some_and(|&(prev, len)| prev + len == at && len < MAX_ZERO_FILL)
    }

    /// Maximum zero-fill bytes that can be appended starting at `at` without exceeding
    /// `MAX_REGIONS` or the per-batch zero-fill cap (4x staging budget, minimum `MIN_ZERO_FILL`),
    /// bounding both single-submit size and `Shown` lock hold time on resident-zero runs.
    fn zero_room(&self, at: u64, budget: usize) -> u64 {
        let tail = self
            .zeros
            .last()
            .filter(|&&(prev, len)| prev + len == at && len < MAX_ZERO_FILL)
            .map_or(0, |&(_, len)| MAX_ZERO_FILL - len);
        let extra_slots = MAX_REGIONS.saturating_sub(self.region_count()) as u64;
        let region_room = tail.saturating_add(extra_slots.saturating_mul(MAX_ZERO_FILL));
        let cap = (budget as u64).saturating_mul(4).max(MIN_ZERO_FILL);
        let budget_room = cap.saturating_sub(self.zero_bytes);
        region_room.min(budget_room)
    }

    fn push_zero(&mut self, mut at: u64, mut len: u64) {
        self.zero_bytes = self.zero_bytes.saturating_add(len);
        while len > 0 {
            if let Some(last) = self.zeros.last_mut()
                && last.0 + last.1 == at
                && last.1 < MAX_ZERO_FILL
            {
                let add = len.min(MAX_ZERO_FILL - last.1);
                last.1 += add;
                at += add;
                len -= add;
                continue;
            }
            let chunk = len.min(MAX_ZERO_FILL);
            self.zeros.push((at, chunk));
            at += chunk;
            len -= chunk;
        }
    }

    fn push_zero_shadow(&mut self, view: View, at: u64, end: u64) {
        match self.zero_shadows.last_mut() {
            Some(last) if last.end == at && last.pool == view.pool && last.delta == view.delta => {
                last.end = end;
            }
            _ => self.zero_shadows.push(View { at, end, ..view }),
        }
    }

    #[inline]
    fn push_region(&mut self, from: u64, at: u64, len: u64) {
        match self.regions.last_mut() {
            Some(last) if last.from + last.len == from && last.at + last.len == at => {
                last.len += len
            }
            _ => self.regions.push(Region { from, at, len }),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn push_runs(
        &mut self,
        page: u64,
        runs: &[(u16, u16)],
        mut from: usize,
        kept: bool,
    ) -> Range<usize> {
        let first = self.segments.len();
        for &(start, end) in runs {
            let (start, end) = (u64::from(start), u64::from(end));
            if kept {
                self.segments.push((start, end, from));
            }
            self.push_region(from as u64, page + start, end - start);
            from += (end - start) as usize;
        }
        first..self.segments.len()
    }

    fn count(&mut self, kind: Kind) {
        match kind {
            Kind::Whole => self.counts.whole += 1,
            Kind::Changed { .. } | Kind::Handoff => self.counts.compared += 1,
            Kind::Announced => {}
        }
    }

    fn zeroed(&mut self, view: View, at: u64, end: u64, claimed: bool) {
        self.counts.whole += (end - at) / PAGE;
        if claimed {
            self.initialized.extend((at..end).step_by(PAGE as usize));
        } else {
            self.push_zero_shadow(view, at, end);
        }
    }
}

fn pages(at: u64, end: u64) -> impl Iterator<Item = u64> {
    let first = at - at % PAGE;
    (first..end).step_by(PAGE as usize)
}

fn changed_capped(was: &[u8], now: &[u8], max_runs: Option<usize>, runs: &mut Vec<(u64, u64)>) {
    debug_assert_eq!(was.len(), now.len());
    runs.clear();
    #[cfg(target_arch = "x86_64")]
    if was.len() == PAGE as usize && now.len() == PAGE as usize && is_x86_feature_detected!("avx2")
    {
        // SAFETY: the CPU supports AVX2 and both inputs are complete pages.
        return unsafe { changed_page_avx2(was, now, max_runs, runs) };
    }

    let mut collapsed = false;
    let mut refine = |base: usize, old: &[u8], new: &[u8]| {
        for (i, (a, b)) in old.chunks(4).zip(new.chunks(4)).enumerate() {
            if a == b {
                continue;
            }
            let start = (base + i * 4) as u64;
            let end = start + b.len() as u64;
            if let Some(last) = runs.last_mut()
                && (collapsed || last.1 == start)
            {
                last.1 = end;
            } else if max_runs == Some(runs.len()) {
                runs.truncate(1);
                runs[0].1 = end;
                collapsed = true;
            } else {
                runs.push((start, end));
            }
        }
    };
    let (old, old_tail) = was.as_chunks::<32>();
    let (new, new_tail) = now.as_chunks::<32>();
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        if a != b {
            refine(i * 32, a, b);
        }
    }
    refine(new.len() * 32, old_tail, new_tail);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_page_avx2(
    was: &[u8],
    now: &[u8],
    max_runs: Option<usize>,
    runs: &mut Vec<(u64, u64)>,
) {
    use std::arch::x86_64::{
        _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
    };

    let mut collapsed = false;
    let (old, _) = was.as_chunks::<128>();
    let (new, _) = now.as_chunks::<128>();
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        let mut equal = 0u32;
        for j in 0..4 {
            // SAFETY: each unaligned 32-byte load stays within its 128-byte chunk.
            let (x, y) = unsafe {
                (
                    _mm256_loadu_si256(a.as_ptr().add(j * 32).cast()),
                    _mm256_loadu_si256(b.as_ptr().add(j * 32).cast()),
                )
            };
            let lanes = _mm256_cmpeq_epi32(x, y);
            equal |= (_mm256_movemask_ps(_mm256_castsi256_ps(lanes)) as u32) << (j * 8);
        }

        push_changed(!equal, (i * 128) as u64, max_runs, &mut collapsed, runs);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn push_changed(
    mut changed: u32,
    base: u64,
    max_runs: Option<usize>,
    collapsed: &mut bool,
    runs: &mut Vec<(u64, u64)>,
) {
    while changed != 0 {
        if *collapsed {
            runs[0].1 = base + u64::from(32 - changed.leading_zeros()) * 4;
            break;
        }
        let first = changed.trailing_zeros();
        let last = first + (changed >> first).trailing_ones();
        let start = base + u64::from(first) * 4;
        let end = base + u64::from(last) * 4;
        if let Some(prev) = runs.last_mut()
            && prev.1 == start
        {
            prev.1 = end;
        } else if max_runs == Some(runs.len()) {
            runs.truncate(1);
            runs[0].1 = end;
            *collapsed = true;
        } else {
            runs.push((start, end));
        }
        changed &= u32::MAX.unbounded_shl(last);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_and_snapshot_page_avx2<const IN_PLACE: bool>(
    src: *const u8,
    was: *mut u8,
    out: &mut [u8],
    max_runs: Option<usize>,
    runs: &mut Vec<(u64, u64)>,
) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_or_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256,
        _mm256_xor_si256,
    };

    // A nested fn does not inherit the outer `target_feature`, and `ymm_reg` needs AVX enabled
    // here; `inline(always)` cannot be combined with `target_feature`, but the only caller is
    // the AVX2 function above, so plain `inline` still inlines it.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sample32(ptr: *const u8) -> __m256i {
        let val: __m256i;
        // SAFETY: `ptr` is readable for 32 bytes; inline asm avoids LLVM data-race assumptions
        // and `vmovdqu` has zero penalty on 32-byte aligned pool pages while staying safe on
        // unaligned test buffers.
        unsafe {
            core::arch::asm!(
                "vmovdqu {val}, ymmword ptr [{ptr}]",
                ptr = in(reg) ptr,
                val = lateout(ymm_reg) val,
                options(nostack, readonly, preserves_flags),
            );
        }
        val
    }
    debug_assert_eq!(out.len(), PAGE as usize);
    runs.clear();
    let was_ptr = was.cast_const();
    let out_ptr = out.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let mut changed_nonzero = zero;
    let mut collapsed = false;
    let mut written_blocks = 0u32;
    for i in 0..32usize {
        let base = i * 128;
        // SAFETY: `base + 128 <= PAGE`, `src` is 32-byte aligned and readable for `PAGE` bytes.
        let (s0, s1, s2, s3) = unsafe {
            (
                sample32(src.add(base)),
                sample32(src.add(base + 32)),
                sample32(src.add(base + 64)),
                sample32(src.add(base + 96)),
            )
        };
        let (w0, w1, w2, w3) = unsafe {
            (
                _mm256_loadu_si256(was_ptr.add(base).cast()),
                _mm256_loadu_si256(was_ptr.add(base + 32).cast()),
                _mm256_loadu_si256(was_ptr.add(base + 64).cast()),
                _mm256_loadu_si256(was_ptr.add(base + 96).cast()),
            )
        };
        let d0 = _mm256_xor_si256(s0, w0);
        let d1 = _mm256_xor_si256(s1, w1);
        let d2 = _mm256_xor_si256(s2, w2);
        let d3 = _mm256_xor_si256(s3, w3);
        let any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
        if _mm256_testz_si256(any, any) != 0 {
            continue;
        }
        changed_nonzero = _mm256_or_si256(
            changed_nonzero,
            _mm256_or_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s2, s3)),
        );
        // SAFETY: `base + 128 <= out.len()`. When `IN_PLACE`, `was` is an exclusively owned,
        // pairwise-disjoint shadow page of `PAGE` bytes whose cache lines are already L1-hot.
        unsafe {
            _mm256_storeu_si256(out_ptr.add(base).cast(), s0);
            _mm256_storeu_si256(out_ptr.add(base + 32).cast(), s1);
            _mm256_storeu_si256(out_ptr.add(base + 64).cast(), s2);
            _mm256_storeu_si256(out_ptr.add(base + 96).cast(), s3);
            if IN_PLACE {
                _mm256_storeu_si256(was.add(base).cast(), s0);
                _mm256_storeu_si256(was.add(base + 32).cast(), s1);
                _mm256_storeu_si256(was.add(base + 64).cast(), s2);
                _mm256_storeu_si256(was.add(base + 96).cast(), s3);
            }
        }
        written_blocks |= 1u32 << i;

        let equal = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d0, zero))) as u32)
            | ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d1, zero))) as u32) << 8)
            | ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d2, zero))) as u32) << 16)
            | ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d3, zero))) as u32) << 24);
        push_changed(!equal, base as u64, max_runs, &mut collapsed, runs);
    }
    if collapsed {
        let first_block = (runs[0].0 / 128) as usize;
        let last_block = ((runs[0].1 - 1) / 128) as usize;
        for b in first_block..=last_block {
            if written_blocks & (1u32 << b) == 0 {
                let base = b * 128;
                // SAFETY: unchanged block in `[0..PAGE)` was not modified even when `IN_PLACE`.
                let src_block = unsafe { std::slice::from_raw_parts(was_ptr.add(base), 128) };
                out[base..base + 128].copy_from_slice(src_block);
            }
        }
    }
    _mm256_testz_si256(changed_nonzero, changed_nonzero) == 0
}

/// The pool offsets the CPU wrote since the last flush, by pool, each with whether it was found
/// without the watch.
type Marked = Vec<(u64, u64, bool)>;

/// The bytes of pages that may join an initialized piece, read before the CPU's writes are
/// scanned, with the pool page each shows.
type Baselines = HashMap<u64, ((u64, u64), Vec<u8>)>;

/// What a `Taken` earlier in a bind would wipe from the source of a later `Joined`, and the
/// sources the bind gives a new piece.
#[derive(Default)]
struct Kept {
    slots: HashMap<u64, (u32, (u64, u64))>,
    initialized: HashSet<u64>,
    fresh: Ranges,
    owed: Ranges,
}

fn runs(views: &[View]) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for view in views {
        match runs.last_mut() {
            Some(last) if last.1 >= view.at => last.1 = last.1.max(view.end),
            _ => runs.push((view.at, view.end)),
        }
    }
    runs
}

fn read_view(card: &[View], page: u64) -> Option<View> {
    let i = card.partition_point(|view| view.end <= page);
    card.get(i).copied().filter(|view| view.at <= page)
}

impl Pages {
    fn changes(
        &mut self,
        changes: &[Change],
        title: &dyn Title,
        written: &Marked,
        baselines: &Baselines,
    ) {
        // Holds are kept to one bind, which ends with its `Given` entries, so an earlier bind's
        // `Taken` cannot lend a replaced pool's shadow to a later one.
        let mut start = 0;
        while start < changes.len() {
            let mut end = start;
            while end < changes.len() && !matches!(changes[end], Change::Given(..)) {
                end += 1;
            }
            while end < changes.len() && matches!(changes[end], Change::Given(..)) {
                end += 1;
            }
            self.change_batch(&changes[start..end], title, written, baselines);
            start = end;
        }
    }

    fn change_batch(
        &mut self,
        changes: &[Change],
        title: &dyn Title,
        written: &Marked,
        baselines: &Baselines,
    ) {
        // The piece still holds what was sent through a source its bind took away. A source the
        // bind gives a new piece lends nothing it holds by its `Joined`: an earlier `Joined` may
        // have given it its new piece's shadow, which the old piece's joiners must not take.
        let mut wiped = Ranges::default();
        let mut kept = Kept::default();
        for &change in changes {
            match change {
                Change::Taken(at, len) => {
                    wiped.insert(at, at.saturating_add(len));
                }
                Change::Joined { from, len, .. } => {
                    for src in (from..from + len).step_by(PAGE as usize) {
                        if kept.slots.contains_key(&src)
                            || kept.initialized.contains(&src)
                            || wiped.over(src, src + PAGE).next().is_none()
                        {
                            continue;
                        }
                        if let Some(held) = self.shadows.hold(src).zip(self.shadows.shows(src)) {
                            kept.slots.insert(src, held);
                            for (at, end) in self.owed.over(src, src + PAGE) {
                                kept.owed.insert(at, end);
                            }
                        } else if self.initialized.contains(src) {
                            kept.initialized.insert(src);
                        }
                    }
                }
                Change::Fresh(at, len) => kept.fresh.insert(at, at.saturating_add(len)),
                Change::Given(..) | Change::Announced { .. } => {}
            }
        }
        for &change in changes {
            self.change(change, title, &kept, written, baselines, false);
        }
        // A holder the bind leaves in place was sent everything its piece was. One the bind took
        // away may have been passed over by the flush the bind interrupted, so its copy is lent
        // last, to the pages no other holder gave one.
        for &change in changes {
            if matches!(change, Change::Joined { .. }) {
                self.change(change, title, &kept, written, baselines, true);
            }
        }
        for (slot, _) in kept.slots.into_values() {
            self.shadows.let_go(slot);
        }
    }

    fn change(
        &mut self,
        change: Change,
        title: &dyn Title,
        kept: &Kept,
        written: &Marked,
        baselines: &Baselines,
        lent: bool,
    ) {
        match change {
            Change::Announced { .. } => {}
            Change::Given(at, len) => {
                for view in title.card(at, at.saturating_add(len)) {
                    for page in pages(view.at, view.end) {
                        if !self.shadows.contains(page) && !self.initialized.contains(page) {
                            self.whole.insert(page);
                        }
                    }
                }
            }
            Change::Joined { at, from, len } => {
                // A page another holder already gave a shadow keeps it, so a page bound to a piece
                // with several holders takes, slice by slice, the first that has one.
                for offset in (0..len).step_by(PAGE as usize) {
                    let (src, dst) = (from + offset, at + offset);
                    let taken = kept.slots.contains_key(&src) || kept.initialized.contains(&src);
                    if taken != lent || self.shadows.contains(dst) || self.initialized.contains(dst)
                    {
                        continue;
                    }
                    let fresh = kept.fresh.over(src, src + PAGE).next().is_some();
                    let held = kept.slots.get(&src);
                    let slot = match held {
                        Some(&held) => Some(held),
                        None if fresh => None,
                        None => self.shadows.slot(src).zip(self.shadows.shows(src)),
                    };
                    if let Some((slot, shows)) = slot {
                        self.shadows.adopt(dst, slot, shows);
                        self.whole.remove(dst);
                        let owed = if held.is_some() {
                            &kept.owed
                        } else {
                            &self.owed
                        };
                        let owed: Vec<(u64, u64)> = owed.over(src, src + PAGE).collect();
                        for (lo, hi) in owed {
                            self.owed.insert(lo - src + dst, hi - src + dst);
                        }
                    } else if kept.initialized.contains(&src)
                        || (!fresh && self.initialized.contains(src))
                    {
                        if self.claimed.contains(dst) {
                            self.initialized.insert(dst, dst + PAGE);
                            self.whole.remove(dst);
                        } else {
                            self.taken_as_sent(dst, written, baselines);
                        }
                    }
                }
            }
            Change::Fresh(at, len) => {
                let end = at.saturating_add(len);
                self.forget(at, end);
                for view in title.card(at, end) {
                    for page in pages(view.at, view.end) {
                        self.whole.insert(page);
                    }
                }
            }
            Change::Taken(at, len) => {
                let end = at.saturating_add(len);
                self.forget(at, end);
                let owed: Vec<u64> = self.whole.over(at, end).collect();
                for page in owed {
                    self.whole.remove(page);
                }
            }
        }
    }

    /// `page` joined a piece whose bytes the feed keeps no copy of: the pool's bytes read before
    /// the scan are taken as sent, so the CPU's later writes are compared with them. A write
    /// before the read is found by the scan, and such a page is left to be sent whole.
    fn taken_as_sent(&mut self, page: u64, written: &Marked, baselines: &Baselines) {
        let Some(((pool, offset), bytes)) = baselines.get(&page) else {
            return;
        };
        let pending = written
            .binary_search_by_key(&(*pool, *offset), |&(pool, offset, _)| (pool, offset))
            .is_ok();
        if pending || self.announced.over(page, page + PAGE).next().is_some() {
            return;
        }
        self.shadows.insert(page, (*pool, *offset), bytes);
        self.whole.remove(page);
    }

    fn baselines(&self, changes: &[Change], title: &dyn Title) -> Baselines {
        let mut read = Baselines::new();
        if self.initialized.0.is_empty() {
            return read;
        }
        // A page that keeps its copy through the changes takes no holder's.
        let mut cleared = Ranges::default();
        for &change in changes {
            if let Change::Fresh(at, len) | Change::Taken(at, len) = change {
                cleared.insert(at, at.saturating_add(len));
            }
        }
        let mut now = [0u8; PAGE as usize];
        for &change in changes {
            let Change::Joined { at, from, len } = change else {
                continue;
            };
            for offset in (0..len).step_by(PAGE as usize) {
                let (src, dst) = (from + offset, at + offset);
                if read.contains_key(&dst)
                    || ((self.shadows.contains(dst) || self.initialized.contains(dst))
                        && !cleared.contains(dst))
                    || self.claimed.contains(dst)
                    || !self.initialized.contains(src)
                {
                    continue;
                }
                let views = title.card(dst, dst + PAGE);
                let [view] = views.as_slice() else { continue };
                if view.at != dst || view.end != dst + PAGE {
                    continue;
                }
                if let Ok(true) = title.read(view.pool, view.offset(dst), &mut now) {
                    read.insert(dst, ((view.pool, view.offset(dst)), now.to_vec()));
                }
            }
        }
        read
    }

    /// Bytes landed in `pool` past the watch: every copy of them is owed them.
    /// Claimed pages (`initialized`) lack a copy to mark. `Provider::claim` has no production caller.
    fn landed(&mut self, pool: u64, from: u64, to: u64) {
        let holders: Vec<(u64, u64)> = self.shadows.holders(pool, from, to).collect();
        for (offset, page) in holders {
            let (lo, hi) = (from.max(offset), to.min(offset + PAGE));
            self.owed.insert(page + (lo - offset), page + (hi - offset));
        }
    }

    fn forget(&mut self, at: u64, end: u64) {
        self.owed.remove(at, end);
        self.initialized.remove(at, end);
        let gone: Vec<u64> = self.shadows.over(at, end).collect();
        for page in gone {
            self.shadows.remove(page);
        }
    }

    fn watch_views(&self, views: Vec<View>) -> Vec<View> {
        if self.claimed.0.is_empty() {
            return views;
        }
        let mut kept = Vec::new();
        for mut view in views {
            for (at, end) in self.claimed.over(view.at, view.end) {
                if view.at < at {
                    kept.push(View { end: at, ..view });
                }
                view.at = end;
            }
            if view.at < view.end {
                kept.push(view);
            }
        }
        kept
    }

    fn written(&mut self, title: &dyn Title, watch: &mut dyn Watch) -> (Marked, bool, u64) {
        let mut found = std::mem::take(&mut self.carry);
        let mut sorted = found.is_empty();
        let mut prev_key: Option<(u64, u64)> = None;
        let mut saw_unwatched = found.iter().any(|&(_, _, unwatched)| unwatched);
        let mut unwatched_ranges = 0u64;
        let generation = title.cpu_generation();
        if generation.is_none() || generation != self.cpu_generation {
            let stores = generation
                .map(|(_, stores)| stores)
                .unwrap_or_else(pengvin_linux::mem::Table::store_generation);
            self.views = self.watch_views(title.cpu());
            let mut asks: Vec<(WatchRun, Range<usize>)> = Vec::new();
            let mut next = 0;
            for (at, end) in runs(&self.views) {
                let first = next;
                while next < self.views.len() && self.views[next].at < end {
                    next += 1;
                }
                asks.push((WatchRun { at, end, listed: None, stores }, first..next));
            }
            let views = &self.views;
            asks.sort_unstable_by_key(|(run, range)| {
                let first = &views[range.start];
                (first.pool, first.offset(run.at))
            });
            self.watch_runs.clear();
            self.watch_ranges.clear();
            self.watch_runs.reserve(asks.len());
            self.watch_ranges.reserve(asks.len());
            for (run, range) in asks {
                self.watch_runs.push(run);
                self.watch_ranges.push(range);
            }
            self.cpu_generation = generation;
        }
        if pengvin_probe::ON && !self.views.is_empty() {
            self.interval_watch_flushes += 1;
        }
        let started = pengvin_probe::ON.then(Instant::now);
        let ask_count = self.watch_runs.len() as u64;
        let all_views = &self.views;
        let watch_ranges = &self.watch_ranges;
        {
            let _reading = pengvin_probe::span!("feed: watched pages are read");
            watch.written_batch(&mut self.watch_runs, &mut |idx, listed| {
                let views = &all_views[watch_ranges[idx].clone()];
                let mut mark = |view: &View, page: u64, unwatched: bool| {
                    let key = (view.pool, view.offset(page));
                    if sorted {
                        if prev_key.is_some_and(|prev| prev >= key) {
                            sorted = false;
                        } else {
                            prev_key = Some(key);
                        }
                    }
                    found.push((key.0, key.1, unwatched));
                };
                let (listed, unwatched) = match listed {
                    Written::Pages(listed) => (listed, Vec::new()),
                    Written::Partial { pages, unwatched } => (pages, unwatched),
                    Written::All => {
                        saw_unwatched = true;
                        unwatched_ranges += 1;
                        for view in views {
                            pages(view.at, view.end).for_each(|page| mark(view, page, true));
                        }
                        return;
                    }
                };
                saw_unwatched |= !unwatched.is_empty();
                unwatched_ranges += unwatched.len() as u64;
                for range in unwatched {
                    let first = views.partition_point(|view| view.end <= range.start);
                    for view in views[first..].iter().take_while(|view| view.at < range.end) {
                        pages(view.at.max(range.start), view.end.min(range.end))
                            .for_each(|page| mark(view, page, true));
                    }
                }
                let mut views = views.iter().peekable();
                for page in listed {
                    while views.next_if(|view| view.end <= page).is_some() {}
                    if let Some(view) = views.peek().filter(|view| view.at <= page) {
                        mark(view, page, false);
                    }
                }
            });
        }
        if let Some(started) = started {
            self.interval_watch += started.elapsed();
            self.interval_watch_asks += ask_count;
        }
        if !sorted {
            found.sort_by_key(|&(pool, offset, _)| (pool, offset));
            found.dedup_by(|a, b| {
                let same = (a.0, a.1) == (b.0, b.1);
                if same {
                    b.2 |= a.2;
                }
                same
            });
        }
        (found, saw_unwatched, unwatched_ranges)
    }

    fn patch_shadow(&mut self, page: u64, shows: (u64, u64), at: usize, wrote: &[u8]) {
        let mut bytes = self
            .shadows
            .get(page)
            .expect("a page with a copy")
            .to_vec();
        bytes[at..at + wrote.len()].copy_from_slice(wrote);
        self.shadows.insert(page, shows, &bytes);
    }

    fn take_card_views(&mut self, generation: Option<u64>) -> Option<Vec<View>> {
        self.card_views
            .take()
            .filter(|(cached, _)| Some(*cached) == generation)
            .map(|(_, views)| views)
    }

    fn wrote_span(&mut self, title: &dyn Title, at: u64, bytes: &[u8]) -> Result<u64, VkResult> {
        let end = at.saturating_add(bytes.len() as u64);
        let mut stored = 0;
        for view in title.card(at, end) {
            let (from, to) = (view.at.max(at), view.end.min(end));
            if from >= to {
                continue;
            }
            let src = &bytes[(from - at) as usize..(to - at) as usize];
            if title.write_pool(view.pool, view.offset(from), src)? {
                stored += to - from;
                self.card_wrote(title, view, from, src);
            }
        }
        Ok(stored)
    }

    fn card_wrote(&mut self, title: &dyn Title, view: View, from: u64, src: &[u8]) {
        let to = from + src.len() as u64;
        let generation = title.card_generation();
        let mut card = self.take_card_views(generation);
        let mut page = from - from % PAGE;
        while page < to {
            let (lo, hi) = (from.max(page), to.min(page + PAGE));
            let wrote = &src[(lo - from) as usize..(hi - from) as usize];
            let shows = (view.pool, view.offset(page));
            // `stage` compares a page only through its first view (`view.at <= page`), so patch a
            // copy only when that read view shows `(view.pool, view.offset(page))`.
            if self.shadows.contains(page) {
                let matches_read = view.at <= page
                    || read_view(card.get_or_insert_with(|| title.card(0, u64::MAX)), page)
                        .is_some_and(|first| (first.pool, first.offset(page)) == shows);
                if matches_read {
                    self.patch_shadow(page, shows, (lo - page) as usize, wrote);
                }
            }
            if let Some(piece) = title.piece_of(page) {
                let card = card.get_or_insert_with(|| title.card(0, u64::MAX));
                for other in card.iter().filter(|other| other.pool == view.pool) {
                    let alias = shows.1.wrapping_sub(other.delta);
                    let Some(alias_hi) = alias.checked_add(hi - page) else {
                        continue;
                    };
                    let alias_lo = alias + (lo - page);
                    let clip_lo = alias_lo.max(other.at);
                    let clip_hi = alias_hi.min(other.end);
                    if alias != page
                        && alias.is_multiple_of(PAGE)
                        && clip_lo < clip_hi
                        && self.shadows.contains(alias)
                        && read_view(card, alias)
                            .is_some_and(|first| (first.pool, first.offset(alias)) == shows)
                        && title.piece_of(alias) == Some(piece)
                    {
                        let start = (clip_lo - alias_lo) as usize;
                        let end = (clip_hi - alias_lo) as usize;
                        self.patch_shadow(
                            alias,
                            shows,
                            (clip_lo - alias) as usize,
                            &wrote[start..end],
                        );
                    }
                }
            }
            page += PAGE;
        }
        self.card_views = generation.zip(card);
    }

    fn work_into(
        &mut self,
        changes: &[Change],
        title: &dyn Title,
        watch: &mut dyn Watch,
        planned: &mut Planned,
        work_raw: &mut Vec<(u64, Kind)>,
        work_extra: &mut Vec<(u64, Kind)>,
    ) {
        let baselines = self.baselines(changes, title);
        let (mut written, saw_unwatched, unwatched_ranges) = self.written(title, watch);
        self.changes(changes, title, &written, &baselines);
        if FEED_WRITTEN_PAGES.on() {
            let watched = written.iter().filter(|mark| !mark.2);
            let mut rewritten: Vec<u64> =
                watched.flat_map(|&(pool, offset, _)| self.shadows.holders(pool, offset, offset + PAGE).map(|(_, page)| page)).collect();
            rewritten.sort_unstable();
            for page in rewritten {
                self.announced.insert(page, page + PAGE);
            }
        }
        work_raw.clear();
        work_extra.clear();
        work_extra.extend(self.whole.over(0, u64::MAX).map(|page| (page, Kind::Whole)));
        for &(at, end) in &self.claimed.0 {
            work_extra.extend(self.shadows.over(at, end).map(|page| (page, Kind::Handoff)));
        }
        if pengvin_probe::ON {
            self.census.owners(false, owners);
            for &(page, kind) in work_extra.iter() {
                let row = self.census.row(page);
                census::Census::bump(if matches!(kind, Kind::Whole) {
                    &row.whole
                } else {
                    &row.handoff
                });
            }
        }
        let card_generation = title.card_generation();
        let card_views = self
            .take_card_views(card_generation)
            .unwrap_or_else(|| title.card(0, u64::MAX));
        let key = |&(pool, offset, _): &(u64, u64, bool)| (pool, offset);
        let sparse = written.len() < card_views.len();
        let mut lower = (0, 0);
        let mut upper = (0, 0);
        let has_whole = !self.whole.is_empty();
        let has_claimed = !self.claimed.0.is_empty();
        let has_owed = !self.owed.0.is_empty();
        let mut work_sorted = true;
        let mut prev_work_page: Option<u64> = None;
        let mut shadow_cursor = self.shadows.cursor();
        let mut claimed_idx = 0usize;
        for view in &card_views {
            let from = view.offset(view.at);
            // A copy of other bytes than the address shows is forgotten by a change not yet read.
            if has_owed {
                for (at, end) in self.owed.over(view.at, view.end) {
                    for page in pages(at, end) {
                        if self.shadows.shows(page) == Some((view.pool, view.offset(page))) {
                            work_extra.push((page, Kind::Announced));
                            if pengvin_probe::ON {
                                census::Census::bump(&self.census.row(page).announced);
                            }
                        }
                    }
                }
            }
            let end = from + (view.end - view.at);
            // A miss leaves a clean gap between dirty keys. Views can revisit it in any order.
            if sparse && (view.pool, from) > lower && (view.pool, end) <= upper {
                continue;
            }
            let first = written.partition_point(|mark| key(mark) < (view.pool, from));
            if sparse
                && written
                    .get(first)
                    .is_none_or(|mark| key(mark) >= (view.pool, end))
            {
                lower = written[..first].last().map_or((0, 0), key);
                upper = written.get(first).map_or((u64::MAX, u64::MAX), key);
                continue;
            }
            if has_claimed {
                while claimed_idx < self.claimed.0.len()
                    && self.claimed.0[claimed_idx].1 <= view.at
                {
                    claimed_idx += 1;
                }
            }
            let view_has_claimed = has_claimed
                && claimed_idx < self.claimed.0.len()
                && self.claimed.0[claimed_idx].0 < view.end;
            let view_has_whole = has_whole && self.whole.over(view.at, view.end).next().is_some();
            let mut local_claimed = claimed_idx;
            for &(pool, offset, unwatched) in &written[first..] {
                if pool != view.pool || offset >= end {
                    break;
                }
                let page = offset.wrapping_sub(view.delta);
                if shadow_cursor.slot(page).is_none() {
                    continue;
                }
                if view_has_whole && self.whole.contains(page) {
                    if pengvin_probe::ON {
                        census::Census::bump(&self.census.row(page).covered_by_whole);
                    }
                    continue;
                }
                if view_has_claimed {
                    while local_claimed < self.claimed.0.len()
                        && self.claimed.0[local_claimed].1 <= page
                    {
                        local_claimed += 1;
                    }
                    if local_claimed < self.claimed.0.len()
                        && self.claimed.0[local_claimed].0 <= page
                    {
                        if pengvin_probe::ON {
                            census::Census::bump(&self.census.row(page).covered_by_claim);
                        }
                        continue;
                    }
                }
                if work_sorted {
                    if prev_work_page.is_some_and(|prev| prev >= page) {
                        work_sorted = false;
                    } else {
                        prev_work_page = Some(page);
                    }
                }
                if pengvin_probe::ON {
                    let row = self.census.row(page);
                    census::Census::bump(&row.changed);
                    if unwatched {
                        census::Census::bump(&row.changed_unwatched);
                    }
                }
                work_raw.push((
                    page,
                    Kind::Changed {
                        pool,
                        offset,
                        unwatched,
                    },
                ));
            }
        }
        written.clear();
        self.carry = written;
        if !self.announced.0.is_empty() {
            self.announced = Ranges(overlap(&self.announced.0, &runs(&card_views)));
            for (at, end) in page_runs(&self.announced.0) {
                work_extra.extend(pages(at, end).map(|page| (page, Kind::Announced)));
            }
        }
        if work_sorted && !work_extra.is_empty() {
            work_extra
                .sort_unstable_by_key(|&(page, kind)| (page, matches!(kind, Kind::Announced)));
            work_extra.dedup_by_key(|&mut (page, _)| page);
        } else {
            work_raw.append(work_extra);
            if !work_sorted {
                work_raw.sort_by_key(|&(page, kind)| (page, matches!(kind, Kind::Announced)));
                work_raw.dedup_by_key(|&mut (page, _)| page);
            }
        }
        planned.work.clear();
        planned.work.reserve(work_raw.len() + work_extra.len());
        let mut views = card_views.iter().peekable();
        let mut push = |page: u64, kind: Kind| {
            while views.next_if(|view| view.end <= page).is_some() {}
            let view = views.peek().filter(|view| view.at <= page);
            planned
                .work
                .push((page, kind, view.map(|view| (view.pool, view.offset(page)))));
        };
        let mut extra = work_extra.iter().copied().peekable();
        for &(page, kind) in work_raw.iter() {
            while let Some((at, other)) = extra.next_if(|&(at, _)| at < page) {
                push(at, other);
            }
            extra.next_if(|&(at, _)| at == page);
            push(page, kind);
        }
        for (page, kind) in extra {
            push(page, kind);
        }
        planned.card = card_views;
        planned.card_generation = card_generation;
        planned.saw_unwatched = saw_unwatched;
        planned.unwatched_ranges = unwatched_ranges;
    }

    fn named(&self, page: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.announced
            .over(page, page + PAGE)
            .chain(self.owed.over(page, page + PAGE))
    }

    fn read_announced(
        &self,
        title: &dyn Title,
        view: &View,
        page: u64,
        now: &mut [u8],
    ) -> Result<Option<Ranges>, VkResult> {
        let mut runs = Ranges::default();
        for (at, end) in self.named(page) {
            runs.insert(at - page, end - page);
        }
        for &(start, stop) in &runs.0 {
            if !title.read(
                view.pool,
                view.offset(page + start),
                &mut now[start as usize..stop as usize],
            )? {
                return Ok(None);
            }
        }
        Ok(Some(runs))
    }

    fn diff_page<'a>(
        &self,
        page: u64,
        kind: Kind,
        now: &[u8],
        runs: &'a mut Ranges,
    ) -> &'a [(u64, u64)] {
        if matches!(kind, Kind::Whole) {
            return &[(0, PAGE)];
        }
        let was = self
            .shadows
            .get(page)
            .expect("a compared page has a shadow");
        let max_runs = matches!(kind, Kind::Changed { .. }).then(page_runs_cap);
        changed_capped(was, now, max_runs, &mut runs.0);
        if max_runs.is_some() && runs.0.is_empty() {
            self.census.unchanged(page);
        }
        if !self.announced.0.is_empty() || !self.owed.0.is_empty() {
            for (at, end) in self.named(page) {
                runs.insert(at - page, end - page);
            }
        }
        &runs.0
    }

    fn stage(
        &mut self,
        title: &dyn Title,
        planned: &mut Planned,
        next: usize,
        upload: &mut Upload<'_>,
        buffers: &mut Scratch,
    ) -> Result<usize, VkResult> {
        let Scratch {
            batch,
            stage: scratch,
            read_buf,
            now: page_copy,
            diff,
            #[cfg(target_arch = "x86_64")]
            par,
            ..
        } = buffers;
        let Some(&(first_page, _, _)) = planned.work.get(next) else {
            return Ok(next);
        };
        planned.refresh_card(title);
        let first = planned.card.partition_point(|view| view.end <= first_page);
        // Two regions of one copy must not write the same card bytes, so a run already staged
        // through another address of the same piece is not staged again. That address's copy
        // takes the staged bytes, which a CPU write between the two reads may have changed.
        scratch.clear_batch();
        let mut out = Staging {
            upload,
            title,
            work: &planned.work,
            views: planned.card[first..].iter().copied().peekable(),
            next,
            batch,
            scratch,
            saw_unwatched: false,
            read_unwatched_counted: false,
            holder_block_cache: None,
            sparse: Sparse::default(),
        };
        let mut read_pool = 0u64;
        let mut read_delta = 0u64;
        let mut read_base = 0u64;
        let mut read_pages = 0usize;
        let mut piece_run = PieceRun::default();
        let mut shadow_cursor = self.shadows.cursor();
        let no_named = self.announced.0.is_empty() && self.owed.0.is_empty();
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "x86_64")]
        let mut par_run = ParRun {
            start: next,
            ..ParRun::default()
        };
        while let Some(&(page, kind, planned)) = out.work.get(out.next) {
            let unwatched = matches!(
                kind,
                Kind::Changed {
                    unwatched: true,
                    ..
                }
            );
            while out.views.next_if(|view| view.end <= page).is_some() {}
            let Some(&view) = out.views.peek().filter(|view| view.at <= page) else {
                out.saw_unwatched |= unwatched;
                out.batch.dropped.push(page);
                out.next += 1;
                continue;
            };
            // A bind since the plan gave the address other bytes: the plan's reason to send does
            // not hold for them, and the bind's changes say what they need.
            if planned != Some((view.pool, view.offset(page))) {
                self.carry.extend(kind.mark());
                out.next += 1;
                continue;
            }
            if matches!(kind, Kind::Whole)
                && let Some(staged) = self.stage_hole(&mut out, view, page, page_copy)
            {
                if !staged {
                    break;
                }
                continue;
            }

            let piece = piece_run
                .at(title, page)
                .map(|(_, mem, delta)| (mem, page.wrapping_add(delta)));
            let announced;
            let (runs, now, shadow_slot) = if !kind.batched() {
                #[cfg(target_arch = "x86_64")]
                if has_avx2
                    && out.next >= par_run.skip_until
                    && matches!(
                        kind,
                        Kind::Changed {
                            unwatched: false,
                            ..
                        }
                    )
                    && out.work.len().saturating_sub(out.next) >= 32
                {
                    let staged =
                        self.stage_parallel(&mut out, par, &mut par_run, page_copy, diff)?;
                    shadow_cursor = self.shadows.cursor();
                    match staged {
                        Some(true) => {
                            piece_run = PieceRun::default();
                            continue;
                        }
                        Some(false) => break,
                        None => {}
                    }
                }

                let mut shadow_slot = None;
                // A full named page reads through the mapping instead of `pread` and skips the diff,
                // still sending the whole page even when it matches the CPU shadow.
                let runs = if !no_named
                    && self.named(page).any(|range| range == (page, page + PAGE))
                {
                    title
                        .read_changed(view.pool, view.offset(page), page_copy)?
                        .then_some(&[(0, PAGE)][..])
                } else if matches!(kind, Kind::Announced) {
                    announced = self.read_announced(title, &view, page, page_copy)?;
                    announced.as_ref().map(|runs| runs.0.as_slice())
                } else {
                    #[cfg(target_arch = "x86_64")]
                    let fused = if has_avx2
                        && matches!(kind, Kind::Changed { .. })
                        && (no_named || self.named(page).next().is_none())
                    {
                        match title.changed_page_run(view.pool, view.offset(page), 1)? {
                            PageRun::Direct { ptr: src, .. } => {
                                let (slot, was) = shadow_cursor
                                    .get(page)
                                    .expect("a compared page has a shadow");
                                shadow_slot = Some(slot);
                                // SAFETY: AVX2 verified; `src` is 32-byte aligned and valid under `Shown`.
                                unsafe {
                                    diff_and_snapshot_page_avx2::<false>(
                                        src,
                                        was.as_ptr() as *mut u8,
                                        page_copy,
                                        Some(page_runs_cap()),
                                        &mut diff.0,
                                    );
                                }
                                Some(Some(diff.0.as_slice()))
                            }
                            PageRun::Missing => Some(None),
                            PageRun::Fallback => None,
                        }
                    } else {
                        None
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let fused: Option<Option<&[(u64, u64)]>> = None;
                    match fused {
                        Some(res) => res,
                        None => title
                            .read_changed(view.pool, view.offset(page), page_copy)?
                            .then(|| self.diff_page(page, kind, page_copy, diff)),
                    }
                };
                let Some(runs) = runs else {
                    out.batch.counts.unread += 1;
                    out.batch.dropped.push(page);
                    out.next += 1;
                    continue;
                };
                (runs, &page_copy[..], shadow_slot)
            } else {
                // Batched contiguous `title.read` into `read_buf`.
                let in_cache = read_pages > 0
                    && view.pool == read_pool
                    && view.delta == read_delta
                    && page >= read_base
                    && page < read_base + (read_pages as u64) * PAGE;
                if !in_cache {
                    let mut run = 1usize;
                    while run < READ_CHUNK_PAGES
                        && let Some(&(p, k, source)) = out.work.get(out.next + run)
                        && p == page + (run as u64) * PAGE
                        && k.batched()
                        && source == Some((view.pool, view.offset(p)))
                        && p + PAGE <= view.end
                        && !(matches!(k, Kind::Whole)
                            && out.sparse.splits(view.pool, view.offset(p)))
                    {
                        run += 1;
                    }
                    let need = run * PAGE as usize;
                    if read_buf.len() < need {
                        read_buf.resize(need, 0);
                    }
                    let at = view.offset(page);
                    read_pages = if title.read(view.pool, at, &mut read_buf[..need])? {
                        run
                    } else if run > 1
                        && title.read(view.pool, at, &mut read_buf[..PAGE as usize])?
                    {
                        1
                    } else {
                        0
                    };
                    out.read_unwatched_counted = unwatched && read_pages > 0;
                    if unwatched {
                        out.saw_unwatched = true;
                        out.batch.counts.unwatched_preads += 1;
                    }
                    if read_pages == 0 {
                        out.batch.counts.unread += 1;
                        out.batch.dropped.push(page);
                        out.next += 1;
                        continue;
                    }
                    read_pool = view.pool;
                    read_delta = view.delta;
                    read_base = page;
                }
                let buf_at = (page - read_base) as usize;
                let now = &read_buf[buf_at..buf_at + PAGE as usize];

                // Resident all-zero `Kind::Whole` run: emit GPU zero-fill only when extending an
                // active fill or covering >= `MIN_ZERO_FILL` contiguous all-zero pages, so scattered
                // single zero pages stay on the single `vkCmdCopyBuffer` path.
                if matches!(kind, Kind::Whole)
                    && shadows::zero(now)
                    && !piece.is_some_and(|piece| out.scratch.staged.contains_key(&piece))
                {
                    if piece.is_some_and(|(mem, off)| out.scratch.has_zero_page(mem, off)) {
                        out.batch
                            .zeroed(view, page, page + PAGE, self.claimed.contains(page));
                        out.next += 1;
                        continue;
                    }
                    let min_pages = (MIN_ZERO_FILL / PAGE) as usize;
                    let use_fill = out.batch.extends_zero(page)
                        || (read_pages - buf_at / PAGE as usize >= min_pages
                            && (1..min_pages).all(|i| {
                                let p = page + (i as u64) * PAGE;
                                let off = buf_at + i * PAGE as usize;
                                matches!(
                                    out.work.get(out.next + i),
                                    Some(&(at, Kind::Whole, _)) if at == p
                                ) && shadows::zero(&read_buf[off..off + PAGE as usize])
                                    && !title.piece_of(p).is_some_and(|look| {
                                        out.scratch.staged.contains_key(&look)
                                            || out.scratch.has_zero_page(look.0, look.1)
                                    })
                            }));
                    if use_fill {
                        let room = (out.batch.zero_room(page, out.upload.budget()) / PAGE) * PAGE;
                        if room == 0 && out.batch.has_card_work() {
                            break;
                        }
                        if room >= PAGE {
                            if let Some((mem, off)) = piece {
                                out.scratch.record_zero(mem, off, off + PAGE);
                            }
                            out.batch.push_zero(page, PAGE);
                            out.batch
                                .zeroed(view, page, page + PAGE, self.claimed.contains(page));
                            out.next += 1;
                            continue;
                        }
                    }
                }
                (self.diff_page(page, kind, now, diff), now, None)
            };
            let input = StagePage {
                view,
                page,
                kind,
                piece,
                shadow_slot,
                runs,
            };
            if !self.stage_one(input, now, &mut out) {
                break;
            }
            out.next += 1;
        }
        if out.saw_unwatched {
            out.batch.counts.unwatched_lookups += 1;
        }
        Ok(out.next)
    }

    fn stage_hole(
        &self,
        out: &mut Staging<'_, '_>,
        view: View,
        page: u64,
        now: &mut [u8],
    ) -> Option<bool> {
        // Fast path for contiguous `Kind::Whole` sparse memfd holes: skip `pread` and emit
        // coalesced GPU zero-fills for runs >= `MIN_ZERO_FILL` (or extending an active fill).
        // `scratch.whole_run_end` persists across batches so multi-batch flushes stay O(N).
        if page >= out.scratch.whole_run_end {
            let mut whole_count = 1usize;
            while let Some(&(p, Kind::Whole, source)) = out.work.get(out.next + whole_count)
                && p == page + (whole_count as u64) * PAGE
                && p < view.end
                && source == Some((view.pool, view.offset(p)))
            {
                whole_count += 1;
            }
            out.scratch.whole_run_end = page + (whole_count as u64) * PAGE;
        }
        let view_whole_end = out.scratch.whole_run_end.min(view.end);
        let pool_off = view.offset(page);
        let span = view_whole_end - page;
        let Some((true, hole_end)) = out.sparse.run(out.title, view.pool, pool_off, span) else {
            return None;
        };
        let hole_pages = hole_end.saturating_sub(pool_off) / PAGE;
        if hole_pages == 0 {
            return None;
        }
        let mut chunk_end = (page + hole_pages * PAGE)
            .min(view_whole_end)
            .min(page.saturating_add(MAX_ZERO_FILL));
        let claimed = self.claimed.contains(page);
        if let Some((at, end)) = self.claimed.over(page, chunk_end).next() {
            chunk_end = chunk_end.min(if claimed { end } else { at });
        }
        // Round down to whole pages in case a claimed boundary or end was unaligned.
        chunk_end = page + ((chunk_end - page) / PAGE) * PAGE;
        let piece_run = out.title.piece_run(page);
        let mut fill = None;
        match piece_run {
            // Unbound piece: only fill if this extends an active fill or reaches
            // `MIN_ZERO_FILL` (not possible for a single unbound page unless
            // extending an active fill).
            None => {
                if out.batch.extends_zero(page) {
                    chunk_end = page + PAGE;
                    fill = Some(None);
                }
            }
            Some((piece_end, mem, delta)) => {
                chunk_end = page + ((chunk_end.min(piece_end) - page) / PAGE) * PAGE;
                let run_len = chunk_end - page;
                let piece_lo = page.wrapping_add(delta);
                if out.scratch.has_zero_page(mem, piece_lo) {
                    out.batch.zeroed(view, page, page + PAGE, claimed);
                    out.next += 1;
                    return Some(true);
                }
                if run_len >= PAGE
                    && (run_len >= MIN_ZERO_FILL || out.batch.extends_zero(page))
                    && !out
                        .scratch
                        .overlaps_any(mem, piece_lo, piece_lo.wrapping_add(run_len))
                {
                    fill = Some(Some((mem, piece_lo)));
                }
            }
        }
        if let Some(piece) = fill {
            let room = (out.batch.zero_room(page, out.upload.budget()) / PAGE) * PAGE;
            let len = (chunk_end - page).min(room);
            if len > 0 && (len >= MIN_ZERO_FILL || out.batch.extends_zero(page)) {
                if let Some((mem, lo)) = piece {
                    out.scratch.record_zero(mem, lo, lo + len);
                }
                out.batch.push_zero(page, len);
                out.batch.zeroed(view, page, page + len, claimed);
                out.next += (len / PAGE) as usize;
                return Some(true);
            }
            if out.batch.has_card_work() {
                return Some(false);
            }
        }
        // Small (< MIN_ZERO_FILL) hole or alias overlap: stage zero bytes through the
        // normal single `vkCmdCopyBuffer` path without calling `title.read`.
        now.fill(0);
        let input = StagePage {
            view,
            page,
            kind: Kind::Whole,
            piece: piece_run.map(|(_, mem, delta)| (mem, page.wrapping_add(delta))),
            shadow_slot: None,
            runs: &[(0, PAGE)],
        };
        let staged = self.stage_one(input, now, out);
        if staged {
            out.next += 1;
        }
        Some(staged)
    }

    #[cfg(target_arch = "x86_64")]
    fn stage_parallel(
        &mut self,
        out: &mut Staging<'_, '_>,
        par: &mut Par,
        run: &mut ParRun,
        now: &mut [u8],
        diff: &mut Ranges,
    ) -> Result<Option<bool>, VkResult> {
        const PAR_MIN_PAGES: usize = 32;
        const PAR_CHUNK: usize = 4096;
        const MIN_DIRECT_CHUNK: usize = 512;
        let title = out.title;
        let all_changed = *run.all_changed.get_or_insert_with(|| {
            !out.scratch.note_others(
                title,
                &out.work[run.start..],
                self.announced.0.iter().chain(&self.owed.0).copied(),
            )
        });
        let room_bytes = out.upload.budget().saturating_sub(out.upload.len());
        let room_regions = MAX_REGIONS.saturating_sub(out.batch.region_count());
        let max_direct = (room_bytes / PAGE as usize).min(room_regions / page_runs_cap());
        let mut all_direct_eligible = matches!(out.upload, Upload::Ring { .. }) && max_direct >= MIN_DIRECT_CHUNK;
        let mut chunk_limit = if all_direct_eligible {
            PAR_CHUNK.min(max_direct)
        } else {
            PAR_CHUNK
        };
        let Par {
            jobs,
            metas,
            chunk_ptrs,
            copies,
        } = par;
        let page = out.work[out.next].0;
        let mut announced_idx = self.announced.0.partition_point(|&(_, end)| end <= page);
        let mut owed_idx = self.owed.0.partition_point(|&(_, end)| end <= page);
        let mut meta_cache: shadows::BlockMetaRefCache<'_> = None;
        let mut cursor = self.shadows.cursor();
        let mut views = out.views.clone();
        let mut scan = out.next;
        jobs.clear();
        metas.clear();
        while jobs.len() < chunk_limit
            && let Some(&(p, k, planned)) = out.work.get(scan)
        {
            if !matches!(
                k,
                Kind::Changed {
                    unwatched: false,
                    ..
                }
            ) {
                break;
            }
            while views.next_if(|v| v.end <= p).is_some() {}
            let Some(&v) = views.peek().filter(|v| v.at <= p) else {
                break;
            };
            let shows = (v.pool, v.offset(p));
            if planned != Some(shows)
                || self.announced.reaches(&mut announced_idx, p)
                || self.owed.reaches(&mut owed_idx, p)
            {
                break;
            }
            let src = match run.page_run {
                Some((pool, start, end, ptr))
                    if pool == v.pool && shows.1 >= start && shows.1 < end =>
                {
                    ptr + (shows.1 - start) as usize
                }
                _ => {
                    let most = ((v.end - p) / PAGE) as usize;
                    match title.changed_page_run(v.pool, shows.1, most)? {
                        PageRun::Direct { ptr, pages } => {
                            let end = shows.1 + (pages as u64) * PAGE;
                            run.page_run = Some((v.pool, shows.1, end, ptr as usize));
                            ptr as usize
                        }
                        PageRun::Fallback | PageRun::Missing => {
                            run.page_run = None;
                            break;
                        }
                    }
                }
            };
            let slot = cursor.slot(p).expect("a compared page has a shadow");
            let pool_aliased = match run.pool_alias {
                Some((pool, aliased)) if pool == shows.0 => aliased,
                _ => {
                    let aliased = self.shadows.pool_has_aliases(shows.0);
                    run.pool_alias = Some((shows.0, aliased));
                    aliased
                }
            };
            let (has_alias, in_place_slot) = self.shadows.page_fast_info(
                p,
                shows,
                slot,
                pool_aliased,
                all_direct_eligible,
                &mut meta_cache,
            );
            let direct_eligible = !has_alias
                && (all_changed
                    || run.piece_run.at(title, p).is_none_or(|(_, mem, delta)| {
                        out.scratch
                            .other_ranges
                            .get(&mem)
                            .is_none_or(|ranges| !ranges.contains(p.wrapping_add(delta)))
                    }));
            if all_direct_eligible && !direct_eligible {
                if jobs.len() >= PAR_MIN_PAGES {
                    break;
                }
                all_direct_eligible = false;
                chunk_limit = PAR_CHUNK;
                for (job, meta) in jobs.iter_mut().zip(metas.iter_mut()) {
                    job.in_place = false;
                    meta.in_place = false;
                }
            }
            let in_place = all_direct_eligible && direct_eligible && in_place_slot;
            jobs.push(parallel::DiffJob {
                src,
                was: 0,
                in_place,
            });
            metas.push(ParMeta {
                view: v,
                page: p,
                kind: k,
                shadow_slot: slot,
                direct_eligible,
                in_place,
            });
            scan += 1;
        }
        if jobs.len() < PAR_MIN_PAGES {
            run.skip_until = scan.max(out.next + 1);
            return Ok(None);
        }
        let census = &self.census;
        if all_direct_eligible && let Upload::Ring { ptr, len, cap, .. } = out.upload {
            self.shadows.fill_chunk_ptrs_mut(chunk_ptrs);
            for (job, meta) in jobs.iter_mut().zip(metas.iter()) {
                job.was = Shadows::slot_ptr_from_chunks(chunk_ptrs, meta.shadow_slot);
            }
            // SAFETY: AVX2 verified; `src` stays valid under `Shown`; `was` comes
            // from one borrow of `self.shadows.chunks` with pairwise-disjoint
            // exclusive slots for `in_place` jobs; `jobs.len() <= max_direct`
            // guarantees worker writes into `ptr` stay inside `cap`.
            unsafe {
                parallel::run_diff_batch(
                    jobs,
                    Some((*ptr as usize, *len)),
                    |entries, outs, _, final_len| {
                        assert!(final_len <= *cap);
                        *len = final_len;
                        out.batch.counts.compared += entries.len() as u64;
                        for (meta, entry) in metas.iter().zip(entries) {
                            if entry.runs_len == 0 {
                                census.unchanged(meta.page);
                                continue;
                            }
                            let runs = entry.runs(outs[entry.worker()]);
                            let from = entry.bytes_off as usize;
                            if meta.in_place {
                                out.batch.in_place_pages.push(meta.page);
                                out.batch.push_runs(meta.page, runs, from, false);
                                if !entry.nonzero() {
                                    out.batch.maybe_zero_slots.push((
                                        meta.page,
                                        meta.shows(),
                                        meta.shadow_slot,
                                    ));
                                }
                            } else {
                                let segments = out.batch.push_runs(meta.page, runs, from, true);
                                out.batch
                                    .shadows
                                    .push(meta.shadow(segments, entry.nonzero()));
                            }
                        }
                        out.next += entries.len();
                    },
                );
            }
            out.views = views;
            return Ok(Some(true));
        }
        for (job, meta) in jobs.iter_mut().zip(metas.iter()) {
            job.was = self.shadows.bytes(meta.shadow_slot).as_ptr() as usize;
        }
        let mut budget_full = false;
        // SAFETY: AVX2 verified; `src` pointers stay valid under `Shown` lock and
        // `was` pointers stay valid & immutable in `&self.shadows` across dispatch.
        unsafe {
            parallel::run_diff_batch(jobs, None, |entries, outs, pool, _| {
                copies.clear();
                let mut pending_len = out.upload.len();
                let flush_staged = |upload: &mut Upload<'_>, to: usize, copies: &mut Vec<parallel::PatchJob>| {
                    if copies.is_empty() {
                        return;
                    }
                    let added = to - upload.len();
                    let dst = upload.reserve(to) as usize;
                    for job in &mut *copies {
                        job.dst += dst;
                    }
                    if added >= (512 << 10) && copies.len() >= 12 {
                        // SAFETY: `copies` write pairwise-disjoint slices covering
                        // `[cur_len..target_len)` inside reserved staging memory
                        // from live immutable `outs` buffers.
                        pool.run_patch(copies);
                    } else {
                        // SAFETY: same disjoint coverage of `[cur_len..target_len)`.
                        for job in &*copies {
                            std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
                        }
                    }
                    upload.set_len(to);
                    copies.clear();
                };
                for (meta, entry) in metas.iter().zip(entries) {
                    if entry.runs_len == 0 {
                        census.unchanged(meta.page);
                        let touched = !meta.direct_eligible
                            && title.piece_of(meta.page).is_some_and(|p| {
                                (!out.scratch.staged.is_empty()
                                    && out.scratch.staged.contains_key(&p))
                                    || (!out.scratch.staged_zeros.is_empty()
                                        && out.scratch.has_zero_page(p.0, p.1))
                            });
                        if !touched {
                            out.batch.counts.compared += 1;
                            out.next += 1;
                            continue;
                        }
                    }
                    let chunk = outs[entry.worker()];
                    let runs = entry.runs(chunk);
                    if meta.direct_eligible && !runs.is_empty() {
                        let bytes: usize = runs.iter().map(|&(s, e)| usize::from(e - s)).sum();
                        if (out.batch.has_card_work() || !copies.is_empty())
                            && (pending_len + bytes > out.upload.budget()
                                || out.batch.region_count() + runs.len() > MAX_REGIONS)
                        {
                            budget_full = true;
                            break;
                        }
                        out.batch.counts.compared += 1;
                        // SAFETY: `entry.bytes_off..entry.bytes_off + bytes` is in-bounds of `chunk.bytes`.
                        let src = chunk.bytes.as_ptr().add(entry.bytes_off as usize) as usize;
                        match copies.last_mut() {
                            Some(last)
                                if last.dst + last.len == pending_len && last.src + last.len == src =>
                            {
                                last.len += bytes;
                            }
                            _ => copies.push(parallel::PatchJob { dst: pending_len, src, len: bytes }),
                        }
                        let segments = out.batch.push_runs(meta.page, runs, pending_len, true);
                        out.batch
                            .shadows
                            .push(meta.shadow(segments, entry.nonzero()));
                        pending_len += bytes;
                        out.next += 1;
                        continue;
                    }
                    flush_staged(out.upload, pending_len, copies);
                    diff.0.clear();
                    let mut from = entry.bytes_off as usize;
                    for &(s, e) in runs {
                        let (s, e) = (usize::from(s), usize::from(e));
                        now[s..e].copy_from_slice(&chunk.bytes[from..from + e - s]);
                        from += e - s;
                        diff.0.push((s as u64, e as u64));
                    }
                    let input = StagePage {
                        view: meta.view,
                        page: meta.page,
                        kind: meta.kind,
                        piece: title.piece_of(meta.page),
                        shadow_slot: Some(meta.shadow_slot),
                        runs: &diff.0,
                    };
                    if !self.stage_one(input, now, out) {
                        budget_full = true;
                        break;
                    }
                    pending_len = out.upload.len();
                    out.next += 1;
                }
                flush_staged(out.upload, pending_len, copies);
            });
        }
        out.views = views;
        Ok(Some(!budget_full))
    }

    fn initializes(&self, kind: Kind, page: u64) -> bool {
        matches!(kind, Kind::Handoff)
            || (matches!(kind, Kind::Whole) && self.claimed.contains(page))
    }

    fn stage_one(&self, input: StagePage<'_>, now: &[u8], out: &mut Staging<'_, '_>) -> bool {
        let StagePage {
            view,
            page,
            kind,
            piece,
            shadow_slot,
            runs,
        } = input;
        if matches!(
            kind,
            Kind::Changed {
                unwatched: true,
                ..
            }
        ) {
            out.saw_unwatched = true;
            if !out.read_unwatched_counted {
                out.read_unwatched_counted = true;
                out.batch.counts.unwatched_preads += 1;
            }
        }
        let keep_shadow = || !matches!(kind, Kind::Announced) || self.shadows.contains(page);
        if !out.scratch.staged_zeros.is_empty()
            && piece.is_some_and(|(mem, off)| out.scratch.has_zero_page(mem, off))
        {
            out.batch.count(kind);
            if self.initializes(kind, page) {
                out.batch.initialized.push(page);
            } else if keep_shadow() {
                out.batch.push_zero_shadow(view, page, page + PAGE);
            }
            return true;
        }
        let piece_entry = piece.map(|p| out.scratch.staged.entry(p));
        let before = match &piece_entry {
            Some(std::collections::hash_map::Entry::Occupied(entry)) => Some(entry.get().clone()),
            _ => None,
        };
        let remaining;
        let send = match &before {
            Some(before) => {
                let mut prev: Vec<_> = out.batch.segments[before.clone()]
                    .iter()
                    .map(|&(start, end, _)| (start, end))
                    .collect();
                prev.sort_unstable();
                remaining = subtract(runs, &prev);
                remaining.as_slice()
            }
            None => runs,
        };
        let bytes: usize = send
            .iter()
            .map(|&(start, end)| (end - start) as usize)
            .sum();
        if out.batch.has_card_work()
            && (out.upload.len() + bytes > out.upload.budget()
                || out.batch.region_count() + send.len() > MAX_REGIONS)
        {
            return false;
        }
        out.batch.count(kind);
        let segments = if send.is_empty() {
            before.unwrap_or(0..0)
        } else {
            let first = out.batch.segments.len();
            if let Some(before) = before {
                out.batch.segments.extend_from_within(before);
            }
            for &(start, end) in send {
                let from = out.upload.append(&now[start as usize..end as usize]);
                out.batch.segments.push((start, end, from));
                out.batch.push_region(from as u64, page + start, end - start);
            }
            let segments = first..out.batch.segments.len();
            if let Some(entry) = piece_entry {
                let (mem, off) = *entry.key();
                entry.insert_entry(segments.clone());
                // A later sparse fill can alias any copy. Its page stays in whole until sent().
                if !self.whole.is_empty() {
                    out.scratch.record_nonzero(mem, off);
                }
            }
            segments
        };
        if !send.is_empty()
            && let Some(piece) = piece
        {
            let shows = (view.pool, view.offset(page));
            if self.shadows.has_other_holders_cached(
                page,
                shows,
                shadow_slot,
                &mut out.holder_block_cache,
            ) {
                for (_, alias) in self.shadows.holders(shows.0, shows.1, shows.1 + PAGE) {
                    if alias != page && out.title.piece_of(alias) == Some(piece) {
                        let patch = Shadow {
                            page: alias,
                            shows,
                            segments: segments.end - send.len()..segments.end,
                            slot: None,
                            nonzero: false,
                        };
                        out.batch.alias_patches.push((page, patch));
                    }
                }
            }
        }
        if !self.owed.0.is_empty() && self.owed.over(page, page + PAGE).next().is_some() {
            out.batch.landed.push(page);
        }
        if self.initializes(kind, page) {
            out.batch.initialized.push(page);
        } else if !segments.is_empty() && keep_shadow() {
            out.batch.shadows.push(Shadow {
                page,
                shows: (view.pool, view.offset(page)),
                segments,
                slot: shadow_slot,
                nonzero: false,
            });
        }
        true
    }

    /// Keeps in-place shadow snapshots after an unsent batch and marks only the staged spans as
    /// owed, so the retry picks up newer CPU writes without overwriting card writes in the gaps.
    fn retry_in_place(&mut self, batch: &Batch) {
        let mut regions = batch.regions.iter().peekable();
        for &page in &batch.in_place_pages {
            while regions.next_if(|r| r.at + r.len <= page).is_some() {}
            while let Some(r) = regions.peek().filter(|r| r.at < page + PAGE) {
                let end = r.at + r.len;
                self.owed.insert(page.max(r.at), (page + PAGE).min(end));
                if end > page + PAGE {
                    break;
                }
                regions.next();
            }
        }
    }

    fn sent(
        &mut self,
        batch: &mut Batch,
        staged: &[u8],
        patch_exclusive: &mut Vec<(u32, Range<usize>)>,
        patch_jobs: &mut Vec<parallel::PatchJob>,
    ) {
        for page in batch.landed.drain(..) {
            self.owed.remove(page, page + PAGE);
        }
        self.counts = batch.counts;
        self.counts.bytes += staged.len() as u64;
        let mut had_whole = !self.whole.is_empty();
        for page in batch.dropped.drain(..) {
            if had_whole {
                self.whole.remove(page);
            }
            if self.claimed.contains(page) {
                self.shadows.remove(page);
            }
        }
        for page in batch.initialized.drain(..) {
            if had_whole {
                self.whole.remove(page);
            }
            self.shadows.remove(page);
            self.initialized.insert(page, page + PAGE);
        }
        for view in batch.zero_shadows.drain(..) {
            if had_whole {
                for page in pages(view.at, view.end) {
                    self.whole.remove(page);
                }
                had_whole = !self.whole.is_empty();
            }
            for page in pages(view.at, view.end) {
                self.shadows.insert_zero(page, (view.pool, view.offset(page)));
            }
        }
        for (page, shows, slot) in batch.maybe_zero_slots.drain(..) {
            if shadows::zero(self.shadows.bytes(slot)) {
                self.shadows.insert_zero(page, shows);
            }
        }
        // A combined patch skips the alias loop that clears owed ranges.
        if self.owed.0.is_empty() {
            batch.alias_patches.retain(|(source, patch)| {
                let find = |page| batch.shadows.binary_search_by_key(&page, |s| s.page);
                let (Ok(a), Ok(b)) = (find(*source), find(patch.page)) else {
                    return true;
                };
                let first = &batch.shadows[a];
                let other = &batch.shadows[b];
                if first.segments != patch.segments
                    || other.segments != patch.segments
                    || other.shows != patch.shows
                    || !self.shadows.patch_pair(
                        (first.page, first.slot),
                        (other.page, other.slot),
                        patch.shows,
                        &batch.segments[patch.segments.clone()],
                        staged,
                    )
                {
                    return true;
                }
                batch.shadows[a].segments = 0..0;
                batch.shadows[b].segments = 0..0;
                false
            });
        }
        const PAR_MIN_PATCHES: usize = 32;
        let wide = batch.shadows.len() >= PAR_MIN_PATCHES;
        patch_exclusive.clear();
        patch_jobs.clear();
        let mut made_cache: shadows::MadeBlockCache = None;
        for shadow in batch.shadows.drain(..) {
            if had_whole {
                self.whole.remove(shadow.page);
            }
            if shadow.segments.is_empty() {
                continue;
            }
            let segs = &batch.segments[shadow.segments.clone()];
            if wide
                && let Some(slot) = self.shadows.can_parallel_patch(
                    shadow.page,
                    shadow.shows,
                    shadow.slot,
                    segs,
                    staged,
                    shadow.nonzero,
                    &mut made_cache,
                )
            {
                patch_exclusive.push((slot, shadow.segments));
            } else {
                self.shadows
                    .patch_known(shadow.page, shadow.shows, shadow.slot, segs, staged);
                made_cache = None;
            }
        }
        if !patch_exclusive.is_empty() {
            let staged_base = staged.as_ptr() as usize;
            for &(slot, ref segs) in patch_exclusive.iter() {
                let dst_base = self.shadows.slot_ptr_mut(slot) as usize;
                for &(start, end, from) in &batch.segments[segs.clone()] {
                    patch_jobs.push(parallel::PatchJob {
                        dst: dst_base + start as usize,
                        src: staged_base + from,
                        len: (end - start) as usize,
                    });
                }
            }
            // SAFETY: Every slot in `patch_exclusive` is owned exclusively (`holders == 1`) by
            // a distinct deduplicated page in `batch.shadows`, so all `dst` ranges are
            // pairwise disjoint, and `staged` is immutable and non-overlapping.
            unsafe { parallel::run_patch_batch(patch_jobs) };
        }
        for (_, patch) in batch.alias_patches.drain(..) {
            if self.shadows.shows(patch.page) != Some(patch.shows) {
                continue;
            }
            let runs = &batch.segments[patch.segments];
            self.shadows
                .patch_known(patch.page, patch.shows, patch.slot, runs, staged);
            for &(start, end, _) in runs {
                self.owed.remove(patch.page + start, patch.page + end);
            }
        }
    }

    fn say(
        &mut self,
        before: Counts,
        (shown, distinct, pieces): (u64, u64, u64),
    ) {
        let c = self.counts;
        let last = std::mem::replace(&mut self.reported, c);
        let watch_flushes = std::mem::take(&mut self.interval_watch_flushes);
        let watch_asks = std::mem::take(&mut self.interval_watch_asks);
        let watch_elapsed = std::mem::take(&mut self.interval_watch);
        tracing::info!(
            shadow_mib = (self.shadows.len() as u64 * PAGE) >> 20,
            shadow_held_mib = self.shadows.held() >> 20,
            shadow_zero_mib = self.shadows.zeros() >> 20,
            shadow_chunks_mib = self.shadows.chunks_held() >> 20,
            card_shown_mib = shown >> 20,
            card_distinct_mib = distinct >> 20,
            card_pieces_mib = pieces >> 20,
            owed_pages = self.whole.len,
            copies = c.copies,
            sent_mib = c.bytes >> 20,
            whole_pages = c.whole,
            compared_pages = c.compared,
            unwatched = c.unwatched,
            unwatched_preads = c.unwatched_preads,
            unwatched_lookups = c.unwatched_lookups,
            unwatched_preads_sub = c.unwatched_preads - before.unwatched_preads,
            unwatched_lookups_sub = c.unwatched_lookups - before.unwatched_lookups,
            unwatched_preads_10s = c.unwatched_preads - last.unwatched_preads,
            unwatched_lookups_10s = c.unwatched_lookups - last.unwatched_lookups,
            unwatched_subs_10s = c.unwatched_subs - last.unwatched_subs,
            unread_pages = c.unread,
            watch_flushes_10s = watch_flushes,
            watch_asks_10s = watch_asks,
            watch_ms_10s = watch_elapsed.as_secs_f64() * 1000.0,
            "title memory: the feed"
        );
        if pengvin_probe::ON {
            for (class, counts) in census::CLASSES.iter().zip(self.census.take()) {
                let [
                    whole,
                    handoff,
                    announced,
                    changed,
                    changed_unwatched,
                    covered_by_whole,
                    covered_by_claim,
                    compared_unchanged,
                ] = counts;
                tracing::info!(
                    class,
                    whole,
                    handoff,
                    announced,
                    changed,
                    changed_unwatched,
                    covered_by_whole,
                    covered_by_claim,
                    compared_unchanged,
                    "title memory: the feed's owner census (10 s)"
                );
            }
            self.census.owners(true, owners);
        }
    }

    fn unsent(&mut self, work: &[Work]) {
        self.announced.remove(0, work[0].0);
        self.carry
            .extend(work.iter().filter_map(|&(_, kind, _)| kind.mark()));
    }
}

struct Inner<C, W> {
    copies: C,
    watch: W,
    pages: Pages,
    scratch: Scratch,
    host: Vec<u8>,
    planned: Planned,
    value: u64,
    said: Option<Instant>,
}

pub struct Feed<C: Copies = VkCopies, W: Watch = Dirty> {
    clock: VkSemaphore,
    last: Arc<AtomicU64>,
    inner: Mutex<Inner<C, W>>,
    landed: Mutex<Vec<(u64, u64, u64)>>,
}

#[derive(Clone)]
pub(super) struct Point {
    clock: VkSemaphore,
    last: Arc<AtomicU64>,
}

impl Point {
    pub fn wait(&self) -> Option<(VkSemaphore, u64)> {
        let value = self.last.load(Ordering::Acquire);
        (value != 0).then_some((self.clock, value))
    }
}

impl<C: Copies, W: Watch> Feed<C, W> {
    pub fn new(copies: C, watch: W, clock: VkSemaphore) -> Self {
        assert!(copies.budget() >= PAGE as usize, "a copy holds a page");
        Self {
            clock,
            last: Arc::new(AtomicU64::new(0)),
            landed: Mutex::default(),
            inner: Mutex::new(Inner {
                copies,
                watch,
                pages: Pages::default(),
                scratch: Scratch {
                    now: vec![0; PAGE as usize],
                    ..Scratch::default()
                },
                host: Vec::new(),
                planned: Planned::default(),
                value: 0,
                said: None,
            }),
        }
    }

    fn inner(&self) -> pengvin_probe::MutexGuard<'_, Inner<C, W>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn claim(&self, at: u64, end: u64) {
        assert!(at.is_multiple_of(PAGE) && end.is_multiple_of(PAGE));
        let mut inner = self.inner();
        inner.pages.claimed.insert(at, end);
        inner.pages.cpu_generation = None;
    }

    pub fn card_wrote(&self, at: u64, bytes: &[u8], held: Held<'_>) -> Result<u64, VkResult> {
        let mut inner = self.inner();
        let pages = &mut inner.pages;
        let mut stored = Ok(0);
        held(&mut |title| stored = pages.wrote_span(title, at, bytes));
        stored
    }

    /// Batched [`Self::card_wrote`]: acquires `Feed::inner` and `held` in bounded chunks,
    /// returning per-span outcomes and continuing past individual span errors so one failure
    /// never drops later spans.
    pub fn card_wrote_batch(
        &self,
        spans: &[(u64, &[u8])],
        held: Held<'_>,
    ) -> Vec<Result<u64, VkResult>> {
        const CARD_WROTE_BATCH_CAP: usize = 32;
        let mut results = Vec::with_capacity(spans.len());
        for chunk in spans.chunks(CARD_WROTE_BATCH_CAP) {
            let mut inner = self.inner();
            let pages = &mut inner.pages;
            held(&mut |title| {
                for &(at, bytes) in chunk {
                    results.push(pages.wrote_span(title, at, bytes));
                }
            });
        }
        results
    }

    pub fn wrote_pool(&self, pool: u64, offset: u64, len: u64) {
        let mut landed = self.landed.lock().unwrap_or_else(|e| e.into_inner());
        landed.push((pool, offset, offset.saturating_add(len)));
    }

    pub(super) fn point(&self) -> Point {
        Point {
            clock: self.clock,
            last: self.last.clone(),
        }
    }

    pub fn wait(&self) -> Option<(VkSemaphore, u64)> {
        match self.last.load(Ordering::Acquire) {
            0 => None,
            value => Some((self.clock, value)),
        }
    }

    pub fn flush(
        &self,
        changes: &dyn Fn() -> (Vec<Change>, Option<(VkSemaphore, u64)>),
        lanes: Lanes<'_>,
        held: Held<'_>,
    ) -> Result<Flushed, VkResult> {
        struct FlushTimer(Option<u64>);
        impl Drop for FlushTimer {
            fn drop(&mut self) {
                crate::light::Counter::FeedHost.since(self.0);
            }
        }

        let _flushing = pengvin_probe::span!("feed: title memory goes to the card");
        let mut inner = self.inner();
        let _timer = FlushTimer(crate::light::start());
        let (mut changes, bind) = changes();
        let Inner {
            copies,
            watch,
            pages,
            scratch,
            host,
            planned,
            value,
            said,
        } = &mut *inner;
        for (pool, offset, end) in
            std::mem::take(&mut *self.landed.lock().unwrap_or_else(|e| e.into_inner()))
        {
            pages.landed(pool, offset, end);
        }
        // A taken or fresh view loses only earlier announcements, including retries. A join needs
        // all surviving writes before it can take the pool's current bytes as sent.
        changes.retain(|&change| {
            match change {
                Change::Announced { at, end } => {
                    pages.announced.insert(at, end);
                    return false;
                }
                Change::Taken(at, len) | Change::Fresh(at, len) => {
                    pages.announced.remove(at, at.saturating_add(len));
                }
                _ => {}
            }
            true
        });
        let before = pages.counts;
        {
            let _working = pengvin_probe::span!("feed: the pages owed are worked out");
            held(&mut |title| {
                pages.work_into(
                    &changes,
                    title,
                    watch,
                    planned,
                    &mut scratch.work_raw,
                    &mut scratch.work_extra,
                )
            });
        }
        let budget = copies.budget();
        let mut waits: Vec<(VkSemaphore, u64)> = Vec::new();
        let mut behind = None;
        let mut next = 0;
        scratch.stage.whole_run_end = 0;
        scratch.stage.staged_zeros.clear();
        scratch.stage.staged_nonzeros.clear();
        scratch.read_buf.clear();
        scratch.read_buf.shrink_to(2 * budget);
        let fault = 'copy: {
            while next < planned.work.len() {
                scratch.batch.begin(pages.counts);
                let rem_bytes = planned
                    .work
                    .len()
                    .saturating_sub(next)
                    .saturating_mul(PAGE as usize);
                let want = budget.min(rem_bytes).max(PAGE as usize);
                let mut upload = match copies.reserve_direct(want, PAGE as usize) {
                    Ok(Some((at, ptr, cap))) if !ptr.is_null() && cap >= PAGE as usize => {
                        Upload::Ring { at, ptr, cap, len: 0 }
                    }
                    Ok(Some(_)) => break 'copy Some(Err(VK_ERROR_INITIALIZATION_FAILED)),
                    Ok(None) => {
                        host.clear();
                        Upload::Host { bytes: host, budget }
                    }
                    Err(result) => break 'copy Some(Err(result)),
                };
                let mut staged = Ok(next);
                let asked = pengvin_probe::now();
                {
                    let _staging = pengvin_probe::span!("feed: a batch of pages is staged");
                    held(&mut |title| {
                        staged = pages.stage(title, planned, next, &mut upload, scratch)
                    });
                }
                let after = match staged {
                    Ok(after) => after,
                    Err(result) => break 'copy Some(Err(result)),
                };
                let Scratch {
                    batch,
                    patch_exclusive,
                    patch_jobs,
                    ..
                } = scratch;
                if batch.has_card_work() {
                    let base = match behind {
                        Some(base) => base,
                        None => match lanes() {
                            Ok(points) => {
                                waits.extend(bind);
                                waits.extend(points);
                                *behind.insert(waits.len())
                            }
                            Err(result) => break 'copy Some(Err(result)),
                        },
                    };
                    waits.truncate(base);
                    if *value != 0 {
                        waits.push((self.clock, *value));
                    }
                    let staged_len = upload.len() as u64;
                    let sent = {
                        let _sending = pengvin_probe::span!("feed: a batch of pages is sent");
                        upload.send(copies, batch, &waits, *value + 1)
                    };
                    match sent {
                        Ok(SendResult::Ok) => {}
                        Ok(SendResult::Wait(sem, val)) => {
                            break 'copy Some(Ok(Flushed::Wait(sem, val)));
                        }
                        Err(result) => break 'copy Some(Err(result)),
                    }
                    *value += 1;
                    self.last.store(*value, Ordering::Release);
                    batch.counts.copies += 1;
                    if staged_len != 0 {
                        pengvin_probe::emit!(Move {
                            cause: pengvin_probe::facts::Cause::Upload,
                            what: *value,
                            bytes: staged_len,
                            from: pengvin_probe::facts::Place::Ram,
                            to: pengvin_probe::facts::Place::Vram,
                            asked,
                            done: 0,
                        });
                    }
                }
                let _keeping = pengvin_probe::span!("feed: a batch's pages are kept as sent");
                pages.sent(batch, upload.bytes(), patch_exclusive, patch_jobs);
                next = after;
            }
            None
        };
        if let Some(fault) = fault {
            pages.retry_in_place(&scratch.batch);
            pages.unsent(&planned.work[next..]);
            return fault;
        }
        pages.announced = Ranges::default();
        if planned.saw_unwatched {
            pages.counts.unwatched += planned.unwatched_ranges;
            pages.counts.unwatched_subs += 1;
            pages.counts.unwatched_lookups += 1;
        }
        if pengvin_probe::ON
            && (pages.counts.copies != before.copies || planned.saw_unwatched)
            && said.is_none_or(|said| said.elapsed() >= SAY)
        {
            *said = Some(Instant::now());
            let mut shown = (0, 0, 0);
            held(&mut |title| {
                planned.refresh_card(title);
                let (all, distinct) = shared(&planned.card);
                shown = (all, distinct, title.piece_bytes());
            });
            pages.say(before, shown);
        }
        pages.card_views = planned
            .card_generation
            .map(|generation| (generation, std::mem::take(&mut planned.card)));
        Ok(Flushed::Ready(self.wait()))
    }

    pub fn counts(&self) -> (usize, usize, Counts) {
        let inner = self.inner();
        let pages = &inner.pages;
        (pages.shadows.len(), pages.whole.len, pages.counts)
    }

    pub fn shadowed(&self) -> (Vec<(u64, u64)>, Duration) {
        let inner = self.inner();
        let started = Instant::now();
        let runs = inner.pages.shadows.runs();
        (runs, started.elapsed())
    }

    pub fn snapshot(&self) -> FeedSnapshot {
        let inner = self.inner();
        let started = Instant::now();
        let shadowed = inner.pages.shadows.runs();
        FeedSnapshot {
            shadowed,
            held: started.elapsed(),
        }
    }

    #[cfg(test)]
    pub(crate) fn shadow_held(&self) -> u64 {
        self.inner().pages.shadows.held()
    }

    pub fn is_locked(&self) -> bool {
        self.inner.try_lock().is_err()
    }
}

impl<W: Watch> Feed<VkCopies, W> {
    /// Copies land in the arena's buffers `arena` from now on.
    pub(super) fn arena_grew(&self, arena: super::arena::Pieces) {
        self.inner().copies.set_arena(arena);
    }

    /// # Safety
    ///
    /// As [`VkCopies::destroy`].
    pub unsafe fn destroy(&self) {
        self.last.store(0, Ordering::Release);
        unsafe { self.inner().copies.destroy() };
    }
}

#[cfg(test)]
mod tests;

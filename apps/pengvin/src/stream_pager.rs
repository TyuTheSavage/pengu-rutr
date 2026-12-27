//! Runtime ownership of streamed pager memory under the default feed.

mod backing;
mod external;
mod held;
pub(crate) mod ledger;
mod lifetimes;
pub(crate) mod startup;
mod title_writes;
pub(crate) mod vram;
#[cfg(test)]
use backing::GRAIN;
mod stats;

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

use pengvin_game::{
    hooks::StreamedChunks,
    pager::{self, Chunk, Counters, Host, Kind, PAGE, Pager, SLOT},
};
use pengvin_hle::{PagerAllocation, PagerAllocations};
use pengvin_linux::crash::external::{given_back, handed_out};

fn preflight(
    verified: pengvin_game::hooks::VerifiedHooks,
) -> anyhow::Result<(
    &'static pengvin_game::hooks::StreamPager,
    &'static StreamedChunks,
)> {
    let hooks = verified.get();
    let pager = hooks
        .stream_pager
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing stream pager hook group"))?;
    let placement = hooks
        .streamed
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing streamed placement hook group"))?;
    Ok((pager, placement))
}

const MAP_HEADER: usize = 16;
const MAP_CHUNK: usize = 24;

fn map_len(bytes: &[u8]) -> Option<usize> {
    Some(MAP_HEADER + MAP_CHUNK * (usize::from(*bytes.first()?) + usize::from(*bytes.get(1)?)))
}

fn map_chunks(bytes: &[u8]) -> Option<impl Iterator<Item = (usize, u64)> + '_> {
    Some(
        bytes
            .get(MAP_HEADER..map_len(bytes)?)?
            .as_chunks::<MAP_CHUNK>()
            .0
            .iter()
            .map(|chunk| {
                let address = usize::from_le_bytes(chunk[8..16].try_into().unwrap());
                let size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
                (address, size)
            }),
    )
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Source {
    Map,
    Tiny,
    Range,
}

struct Handout {
    id: PagerAllocation,
    len: usize,
    chunk: Chunk,
    source: Source,
    /// Parts the title gave back while the rest stays in use, `(start, end)`, merged. The
    /// hand-out goes back whole once they cover it.
    released: Vec<(usize, usize)>,
    stock: [u64; 2],
}

impl Handout {
    fn cost(&self) -> Cost {
        let range = u64::from(self.source == Source::Range);
        Cost {
            bytes: self.len as u64,
            gpu: u64::from(self.chunk.physical.is_some()),
            tiny: u64::from(self.source == Source::Tiny),
            ranges: range,
            range_bytes: range * self.len as u64,
            partial: u64::from(!self.released.is_empty()),
            part_bytes: self.released.iter().map(|&(s, e)| (e - s) as u64).sum(),
            stock: self.stock,
        }
    }

    fn trim(&mut self, keep: usize) -> Handout {
        let prefix = Handout {
            len: keep,
            chunk: self.chunk.resized(keep as u64),
            released: std::mem::take(&mut self.released),
            ..*self
        };
        std::mem::replace(self, prefix)
    }
}

#[derive(Clone, Copy, Default)]
struct Cost {
    bytes: u64,
    gpu: u64,
    tiny: u64,
    ranges: u64,
    range_bytes: u64,
    partial: u64,
    part_bytes: u64,
    stock: [u64; 2],
}

impl Cost {
    fn fields(&mut self) -> [&mut u64; 9] {
        let Cost {
            bytes,
            gpu,
            tiny,
            ranges,
            range_bytes,
            partial,
            part_bytes,
            stock: [held, waste],
        } = self;
        [
            bytes,
            gpu,
            tiny,
            ranges,
            range_bytes,
            partial,
            part_bytes,
            held,
            waste,
        ]
    }

    fn add(&mut self, mut other: Cost) {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .for_each(|(a, b)| *a += *b);
    }

    fn sub(&mut self, mut other: Cost) {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .for_each(|(a, b)| *a -= *b);
    }
}

/// The counters a hand-out outside the title's streaming budget is made and given back under: the
/// title's own pager never counted those ranges, so neither its used count nor its budget is
/// touched.
#[derive(Default)]
struct Unbudgeted(u64);

impl Counters for Unbudgeted {
    fn used(&self) -> u64 {
        self.0
    }
    fn set_used(&mut self, used: u64) {
        self.0 = used;
    }
    fn budget(&self) -> u64 {
        u64::MAX
    }
    fn starve(&mut self) {}
    fn peak(&mut self) {}
}

/// Adds `[start, end)` to merged, sorted `parts`; false when it overlaps a part already there.
fn add_part(parts: &mut Vec<(usize, usize)>, start: usize, end: usize) -> bool {
    if parts.iter().any(|&(s, e)| start < e && s < end) {
        return false;
    }
    parts.push((start, end));
    parts.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
    for &(s, e) in parts.iter() {
        match merged.last_mut() {
            Some(last) if last.1 == s => last.1 = e,
            _ => merged.push((s, e)),
        }
    }
    *parts = merged;
    true
}

/// Why a released chunk was left with the owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// Its address is 0.
    Null,
    /// No live hand-out starts at its address.
    NotHandedOut,
    /// The map names it twice.
    Twice,
    /// It was handed out as the other kind (virtual against physical).
    OtherKind,
    /// Its size needs another committed extent than the one handed out.
    OtherSize,
    /// Its size is in the other size class (slots against a block).
    OtherSizeClass,
    /// Its page count does not fit the hand-out.
    Trim,
    /// The map has a page count and no virtual chunk (the count is not read).
    PageCountWithoutVirtual,
}

/// A live hand-out, as a refusal names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Holder {
    pub start: usize,
    pub len: usize,
    pub size: u64,
    pub gpu: bool,
    pub tiny: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RefusedChunk {
    /// The chunk's place in the map (virtuals first).
    pub index: usize,
    pub at: usize,
    pub size: u64,
    pub gpu: bool,
    pub why: Refused,
    /// The live hand-out holding `at`, if any.
    pub holder: Option<Holder>,
}

/// What [`StreamPagerOwner::free_map_reporting`] gave back and left.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReleaseReport {
    pub returned: usize,
    /// Parts of live hand-outs given back (each counted once; one that completed its hand-out
    /// also counts that hand-out in `returned`).
    pub parts: usize,
    pub refused: Vec<RefusedChunk>,
}

struct Return {
    at: usize,
    keep: usize,
    handout: Handout,
    /// A placed physical chunk's (card memory): true once the card's work that may read
    /// its card copy has finished, so the extent may be handed out and copied over again.
    fence: Option<Passed>,
    /// Whether it ever waited for its fence.
    waited: bool,
}

/// Whether a reuse fence has passed.
pub(crate) type Passed = Box<dyn Fn() -> bool + Send>;
/// Makes a reuse fence at a release: it passes once the card's work active then has finished.
pub(crate) type Fence = Box<dyn Fn() -> Passed + Send>;

/// What [`StreamPagerOwner::census`] counts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Census {
    pub tally: pager::Tally,
    /// The allocator's own count of what is handed out (blocks rounded to 64 KiB, small pages).
    pub counted: u64,
    /// Bytes of the arena in no hand-out and in no resting block.
    pub free: u64,
    /// Live hand-outs, their committed bytes, how many are the GPU's and how many tiny.
    pub handouts: u64,
    pub handout_bytes: u64,
    pub gpu: u64,
    pub tiny: u64,
    /// Returns waiting for their writers to drain, and blocks waiting for a decommit.
    pub retiring: u64,
    pub resting: u64,
    pub breaches: u64,
    /// Hand-outs partly given back, the bytes given back of them (held until the rest goes),
    /// and the ranges handed out to the title's GPU sub-allocator.
    pub partial: u64,
    pub part_bytes: u64,
    pub ranges: u64,
    /// Returns of placed chunks that waited for the card before reuse (total), and waiting now.
    pub reuse_waits: u64,
    pub fenced: u64,
    /// 2 MiB regions held in part by each kind (CPU, placed, range; kinds kept apart only).
    pub regions: [u64; 3],
}

pub(crate) struct StreamPagerOwner<H: Host> {
    pager: Pager<H>,
    arena: Range<usize>,
    allocations: Arc<PagerAllocations>,
    live: BTreeMap<usize, Handout>,
    counts: Cost,
    pending: Vec<Return>,
    stopping: bool,
    /// With kinds kept apart (card memory): a placed chunk given back is not handed out
    /// again before this fence, made at its release, passes.
    fence: Option<Fence>,
    reuse_waits: u64,
    cpu_chunks_apart: bool,
}

/// The stock block allocator's account of a block or range of `size` bytes: its bytes (64 KiB
/// rounded) and the rest of the power of two of pages it took.
fn stock_block(size: u64) -> [u64; 2] {
    let bytes = pager::round64k(size).max(PAGE as u64);
    let pow2 = (bytes / PAGE as u64).next_power_of_two() * PAGE as u64;
    [bytes, pow2 - bytes]
}

impl<H: Host> StreamPagerOwner<H> {
    pub(crate) fn new(host: H, arena: Range<usize>) -> Option<Self> {
        let len = arena.end.checked_sub(arena.start)?;
        if !arena.start.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
            return None;
        }
        u32::try_from(len / PAGE).ok()?;
        Some(Self {
            pager: Pager::new(host, arena.start, len),
            allocations: Arc::new(PagerAllocations::new(arena.clone())?),
            arena,
            live: BTreeMap::new(),
            counts: Cost::default(),
            pending: Vec::new(),
            stopping: false,
            fence: None,
            reuse_waits: 0,
            cpu_chunks_apart: false,
        })
    }

    /// Keeps virtual chunks, placed chunks and ranges in 2 MiB blocks of their own
    /// (card memory), and holds each placed chunk given back from reuse until `fence`'s
    /// fence passes. Only before the first hand-out: false after it.
    pub(crate) fn keep_kinds_apart(&mut self, fence: Fence) -> bool {
        if !self.pager.segregate(Kind::Range) {
            return false;
        }
        self.fence = Some(fence);
        true
    }

    pub(crate) fn keep_cpu_chunks_apart(&mut self) -> bool {
        self.cpu_chunks_apart = self.pager.segregate(Kind::Gpu);
        self.cpu_chunks_apart
    }

    pub(crate) fn keep_cpu_chunks_out_of_card(&mut self) -> bool {
        self.cpu_chunks_apart = self.pager.segregated();
        self.cpu_chunks_apart
    }

    fn virtual_chunk(&self, size: u64, requested: bool) -> Chunk {
        if self.cpu_chunks_apart && !requested {
            Chunk::virtual_for_card(size, self.pager.range_kind())
        } else {
            Chunk::new(size, None)
        }
    }

    /// The kind physical chunks of a hand-out are made as: a range's, or a resource map's.
    fn physical(&self, in_ram: bool) -> Kind {
        if in_ram {
            if self.cpu_chunks_apart { self.pager.range_kind() } else { Kind::Cpu }
        } else {
            Kind::Gpu
        }
    }

    /// The stock block allocator's totals as it would keep them: bytes and leftover.
    pub(crate) fn stock_totals(&self) -> [u64; 2] {
        self.counts.stock
    }

    /// Live bytes of the GPU sub-allocator's ranges: they come out of the stock pager's one
    /// physical pool too, so streaming is admitted only into what they leave.
    pub(crate) fn range_bytes(&self) -> u64 {
        self.counts.range_bytes
    }

    fn reprice<T>(&mut self, at: usize, change: impl FnOnce(&mut Handout) -> T) -> T {
        let handout = self.live.get_mut(&at).unwrap();
        self.counts.sub(handout.cost());
        let out = change(handout);
        self.counts.add(handout.cost());
        out
    }

    /// What the owner holds now and what its allocator did so far, for the `stats: pager` line.
    pub(crate) fn census(&self) -> Census {
        Census {
            tally: self.pager.tally(),
            counted: self.pager.counted(),
            free: self.pager.free_bytes(),
            retiring: self.pending.len() as u64,
            resting: self.pager.resting() as u64,
            breaches: self.pager.breaches().0,
            reuse_waits: self.reuse_waits,
            fenced: self
                .pending
                .iter()
                .filter(|r| r.fence.as_ref().is_some_and(|f| !f()))
                .count() as u64,
            regions: self.pager.partial_regions(),
            handouts: self.live.len() as u64,
            handout_bytes: self.counts.bytes,
            gpu: self.counts.gpu,
            tiny: self.counts.tiny,
            ranges: self.counts.ranges,
            partial: self.counts.partial,
            part_bytes: self.counts.part_bytes,
        }
    }

    /// Register once, before the first map address is exposed to the title.
    pub(crate) fn register(&self) -> bool {
        pengvin_hle::register_pager_allocations(self.allocations.clone())
    }

    /// Decode the retail map, allocate its complete shape, then publish the
    /// destination fields and first-destination header alias together. `in_ram`: its physical
    /// chunks are ones the card never reads from its own memory (an external allocation's, which
    /// no placement names and so no card copy fills, or a texture dictionary's, placed `host_only`):
    /// they go to CPU blocks, never in card memory, where the card reads the title's bytes.
    pub(crate) fn allocate(
        &mut self,
        counters: &mut impl Counters,
        map: &mut [u8],
        in_ram: bool,
        requested: bool,
    ) -> bool {
        let Some(chunks) = map_chunks(map) else {
            return false;
        };
        let virtuals = usize::from(map[0]);
        let chunks: Vec<_> = chunks
            .enumerate()
            .map(|(i, (_, size))| {
                if i < virtuals { self.virtual_chunk(size, requested) } else { Chunk::new(size, Some(self.physical(in_ram))) }
            })
            .collect();
        if chunks.is_empty() {
            return false;
        }
        let Some(addresses) = self.alloc_map(counters, &chunks) else {
            return false;
        };
        map[8..16].copy_from_slice(&addresses[0].to_le_bytes());
        for (i, at) in addresses.into_iter().enumerate() {
            let field = MAP_HEADER + i * MAP_CHUNK + 8;
            map[field..field + 8].copy_from_slice(&at.to_le_bytes());
        }
        true
    }

    pub(crate) fn release(
        &mut self,
        counters: &mut impl Counters,
        map: &[u8],
    ) -> Option<ReleaseReport> {
        let chunks = map_chunks(map)?;
        let kept = u16::from_le_bytes(map[2..4].try_into().unwrap());
        Some(self.release_chunks(counters, chunks, usize::from(map[0]), kept))
    }

    fn alloc_map(&mut self, counters: &mut impl Counters, chunks: &[Chunk]) -> Option<Vec<usize>> {
        self.settle(counters);
        self.hand_out(counters, chunks, Source::Map)
    }

    /// A range of `size` bytes for the title's GPU sub-allocator (in place of the stock
    /// pager's block allocator, `+0x43c4830`): a physical hand-out outside the streaming budget,
    /// a range whose pages the title maps itself, a part at a time,
    /// by recording mappings (as the stock pager mapped pool pages only there): a block-sized range
    /// is handed out as an address only, through `reserve`, which tells the host the next commit
    /// is one; a smaller one is backed whole like any slot hand-out.
    pub(crate) fn allocate_range(
        &mut self,
        counters: &mut impl Counters,
        size: u64,
        reserve: impl FnOnce(&mut H),
    ) -> Option<usize> {
        self.settle(counters);
        if size >= pager::BIG {
            reserve(self.pager.host_mut());
        }
        let chunk = Chunk::new(size, Some(self.pager.range_kind()));
        Some(self.hand_out(&mut Unbudgeted::default(), &[chunk], Source::Range)?[0])
    }

    /// The return of a range [`Self::allocate_range`] handed out (`+0x41dbe0`).
    pub(crate) fn release_range(
        &mut self,
        counters: &mut impl Counters,
        at: usize,
        size: u64,
    ) -> ReleaseReport {
        self.release_chunks(counters, [(at, size)], 0, 0)
    }

    fn hand_out(
        &mut self,
        counters: &mut impl Counters,
        chunks: &[Chunk],
        source: Source,
    ) -> Option<Vec<usize>> {
        if self.stopping
            || chunks
                .iter()
                .any(|c| pager::backing_len(c.size).is_none_or(|len| len > self.arena.len()))
        {
            return None;
        }
        let addresses = self.pager.alloc_map(counters, chunks)?;
        for (&at, &chunk) in addresses.iter().zip(chunks) {
            let len = pager::backing_len(chunk.size).unwrap();
            // The allocator owns the extent already. A disagreement means
            // two owners claim the same bytes and cannot be safely continued.
            let id = self
                .allocations
                .publish(at..at + len)
                .expect("pager hand-out must own an unused range");
            let handout = Handout {
                id,
                len,
                chunk,
                source,
                released: Vec::new(),
                stock: if source == Source::Range || chunk.size >= pager::BIG {
                    stock_block(chunk.size)
                } else {
                    [0; 2]
                },
            };
            self.counts.add(handout.cost());
            assert!(self.live.insert(at, handout).is_none());
            handed_out(at, len);
            if self.fence.is_some() {
                ledger::handed_out(at, chunk.size as usize, source != Source::Range && chunk.physical == Some(Kind::Gpu));
            }
        }
        Some(addresses)
    }

    /// Allocate a tiny chunk directly, without giving stock slab code a page to subdivide.
    /// `in_ram`: a physical one the card never reads from its own memory, in a CPU block as
    /// [`Self::allocate`]'s are.
    fn allocate_tiny(
        &mut self,
        counters: &mut impl Counters,
        size: u64,
        gpu: bool,
        in_ram: bool,
        requested: bool,
    ) -> Option<usize> {
        if !(1..=0x800).contains(&size) {
            return None;
        }
        let chunk = if gpu {
            Chunk::new(size, Some(self.physical(in_ram)))
        } else {
            self.virtual_chunk(size, requested)
        };
        self.settle(counters);
        Some(self.hand_out(counters, &[chunk], Source::Tiny)?[0])
    }

    /// None delegates an out-of-arena address to its stock owner. An in-arena
    /// return must name a direct tiny hand-out, never a slab backing or slot interior.
    fn release_tiny(&mut self, counters: &mut impl Counters, at: usize) -> Option<bool> {
        if !self.arena.contains(&at) {
            return None;
        }
        let Some(handout) = self
            .live
            .get(&at)
            .filter(|handout| handout.source == Source::Tiny)
        else {
            return Some(false);
        };
        let chunks = [(at, handout.chunk.size)];
        Some(
            self.release_chunks(
                counters,
                chunks,
                usize::from(handout.chunk.physical.is_none()),
                0,
            )
            .refused
            .is_empty(),
        )
    }

    fn release_chunks(
        &mut self,
        counters: &mut impl Counters,
        chunks: impl IntoIterator<Item = (usize, u64)>,
        virtuals: usize,
        kept: u16,
    ) -> ReleaseReport {
        let mut report = ReleaseReport::default();
        // A page count trims the last virtual chunk; with none, it names nothing.
        let mut kept_count = kept;
        if kept_count != 0 && virtuals == 0 {
            report.refused.push(RefusedChunk {
                index: 0,
                at: 0,
                size: u64::from(kept),
                gpu: false,
                why: Refused::PageCountWithoutVirtual,
                holder: None,
            });
            kept_count = 0;
        }
        let mut seen = BTreeSet::new();
        for (i, (at, size)) in chunks.into_iter().enumerate() {
            let gpu = i >= virtuals;
            let kept = if i + 1 == virtuals { kept_count } else { 0 };
            let keep = usize::from(kept) * SLOT;
            let why = match self.live.get(&at) {
                _ if at == 0 => Some(Refused::Null),
                _ if seen.contains(&at) => Some(Refused::Twice),
                None => Some(Refused::NotHandedOut),
                Some(handout) if handout.chunk.physical.is_some() != gpu => {
                    Some(Refused::OtherKind)
                }
                Some(handout) if pager::backing_len(size) != Some(handout.len) => {
                    Some(Refused::OtherSize)
                }
                Some(handout) if (size < pager::BIG) != (handout.chunk.size < pager::BIG) => {
                    Some(Refused::OtherSizeClass)
                }
                Some(handout) if kept != 0 && (keep > handout.len || handout.len > PAGE) => {
                    Some(Refused::Trim)
                }
                Some(_) => None,
            };
            // A part of a live hand-out, given back while the rest stays in use: the title's pager
            // returns any page-aligned part of a chunk (the head, the tail, a middle piece).
            let start = match why {
                None => Ok(Some(at)),
                Some(Refused::NotHandedOut | Refused::OtherSize | Refused::OtherSizeClass)
                    if kept == 0 =>
                {
                    self.release_part(at, size, gpu)
                        .inspect(|_| report.parts += 1)
                }
                Some(why) => Err(why),
            };
            match start {
                Ok(Some(start)) => {
                    seen.insert(start);
                    if keep != self.live[&start].len {
                        self.queue_return(start, keep);
                        report.returned += 1;
                    }
                }
                Ok(None) => {}
                Err(why) => report.refused.push(RefusedChunk {
                    index: i,
                    at,
                    size,
                    gpu,
                    why,
                    holder: self.holder(at),
                }),
            }
        }
        self.settle(counters);
        report
    }

    fn queue_return(&mut self, at: usize, keep: usize) {
        let handout = if keep == 0 {
            let handout = self.live.remove(&at).unwrap();
            self.counts.sub(handout.cost());
            handout
        } else {
            self.reprice(at, |handout| handout.trim(keep))
        };
        if self.fence.is_some() && handout.chunk.physical.is_some() {
            ledger::releasing(at, handout.len);
        }
        given_back(at + keep, handout.len - keep);
        assert!(self.allocations.close_tail(handout.id, keep));
        self.pending.push(Return {
            at,
            keep,
            fence: self.reuse_fence(handout.chunk.kind()),
            handout,
            waited: false,
        });
    }

    /// Records `[at, at + size)` (rounded out to whole 4 KiB slots) as given back from the live
    /// hand-out holding it. `Some(start)` when the parts now cover that hand-out, which then goes
    /// back whole; `None` while some of it stays in use. A part outside one hand-out, of the other
    /// kind, not slot-aligned or given back twice is refused.
    fn release_part(&mut self, at: usize, size: u64, gpu: bool) -> Result<Option<usize>, Refused> {
        let (start, handout) = self.holding(at).ok_or(Refused::NotHandedOut)?;
        if handout.chunk.physical.is_some() != gpu {
            return Err(Refused::OtherKind);
        }
        let whole = (start, start + handout.len);
        let end = usize::try_from(size)
            .ok()
            .filter(|&len| len != 0 && at.is_multiple_of(SLOT))
            .and_then(|len| at.checked_add(len.next_multiple_of(SLOT)))
            .filter(|&end| end <= whole.1)
            .ok_or(Refused::OtherSize)?;
        if handout.released.is_empty() && (at, end) == whole {
            // The whole hand-out named with another size: not a part.
            return Err(Refused::OtherSizeClass);
        }
        let returned = self.reprice(start, |handout| {
            add_part(&mut handout.released, at, end)
                .then(|| (handout.released == [whole]).then_some(start))
                .ok_or(Refused::Twice)
        })?;
        given_back(at, end - at);
        Ok(returned)
    }

    fn holding(&self, at: usize) -> Option<(usize, &Handout)> {
        let (&start, handout) = self.live.range(..=at).next_back()?;
        (at < start + handout.len).then_some((start, handout))
    }

    /// The live hand-out holding `at`: its start, committed length, size and kind.
    pub(crate) fn holder(&self, at: usize) -> Option<Holder> {
        self.holding(at).map(|(start, handout)| Holder {
            start,
            len: handout.len,
            size: handout.chunk.size,
            gpu: handout.chunk.physical.is_some(),
            tiny: handout.source == Source::Tiny,
        })
    }

    /// The reuse fence of a chunk of `kind` given back now: a placed physical chunk's, with kinds
    /// kept apart (the card may still read its card copy).
    fn reuse_fence(&self, kind: pager::Kind) -> Option<Passed> {
        if kind == pager::Kind::Gpu {
            self.fence.as_ref().map(|make| make())
        } else {
            None
        }
    }

    fn settle(&mut self, counters: &mut impl Counters) {
        // A subsequent free of a prefix must follow its pending trim.
        let mut waiting = BTreeSet::new();
        let mut waits = 0;
        self.pending.retain_mut(|item| {
            if waiting.contains(&item.at) {
                return true;
            }
            if item.fence.as_ref().is_some_and(|passed| !passed()) {
                waits += u64::from(!std::mem::replace(&mut item.waited, true));
                waiting.insert(item.at);
                return true;
            }
            let Return {
                at,
                keep,
                ref handout,
                ..
            } = *item;
            let give_back = || {
                // Given back as the kind it was handed out as.
                if handout.source == Source::Range {
                    self.pager
                        .free_chunk(&mut Unbudgeted::default(), at, handout.chunk, 0);
                } else {
                    self.pager
                        .free_chunk(counters, at, handout.chunk, (keep / SLOT) as u16);
                }
                // A refused OS decommit remains reserved by Pager itself.
                // This completes logical retirement, without reopening admission.
                true
            };
            let returned = if keep == 0 {
                self.allocations.retire(handout.id, give_back)
            } else {
                self.allocations.trim(handout.id, keep, give_back)
            };
            if !returned {
                waiting.insert(at);
            }
            !returned
        });
        self.reuse_waits += waits;
    }

    fn seal(&mut self) {
        self.allocations.seal();
        self.stopping = true;
    }
}

impl<H: Host> Drop for StreamPagerOwner<H> {
    fn drop(&mut self) {
        // Registered arenas stay reserved for process lifetime. Abrupt owner
        // loss must not admit a new writer against abandoned backing.
        self.allocations.seal();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pengvin_linux::mem::{self, Access, Owner, Place};

    struct Backing {
        base: usize,
        refuse: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for Backing {
        fn drop(&mut self) {
            mem::release(self.base).unwrap();
        }
    }

    impl Host for Backing {
        fn commit(&mut self, at: usize, len: usize, _: pager::Kind) -> bool {
            mem::commit(at, len, Access::ReadWrite).is_ok()
        }

        fn decommit(&mut self, at: usize, len: usize) -> bool {
            !self.refuse.load(std::sync::atomic::Ordering::Relaxed)
                && mem::decommit(at, len).is_ok()
        }

        fn written(&self, _: usize, _: usize) -> bool {
            false
        }

        fn refuses(&self, _: usize, _: usize) -> bool {
            false
        }

        fn released(&mut self, _: usize, _: usize) {}
        fn unmapped(&mut self, _: usize, _: usize) {}
    }

    #[derive(Default)]
    pub(super) struct Budget(u64);

    impl Counters for Budget {
        fn used(&self) -> u64 {
            self.0
        }
        fn set_used(&mut self, used: u64) {
            self.0 = used;
        }
        fn budget(&self) -> u64 {
            16 * PAGE as u64
        }
        fn starve(&mut self) {}
        fn peak(&mut self) {}
    }

    fn owner(pages: usize, refuse: bool) -> StreamPagerOwner<Backing> {
        let len = pages * PAGE;
        let base = mem::reserve(Place::Anywhere, len, PAGE, Owner::Title).unwrap();
        StreamPagerOwner::new(
            Backing {
                base,
                refuse: Arc::new(std::sync::atomic::AtomicBool::new(refuse)),
            },
            base..base + len,
        )
        .unwrap()
    }

    pub(super) fn streamed() -> StreamedChunks {
        StreamedChunks {
            place: dummy(),
            place_caller: pengvin_game::hooks::CallSite {
                rva: 0,
                bytes: &[0; 5],
            },
            release: dummy(),
            release_map: dummy(),
            allocate_tiny: pengvin_game::hooks::CallSite {
                rva: 0,
                bytes: &[0; 5],
            },
            release_tiny: pengvin_game::hooks::CallSite {
                rva: 0,
                bytes: &[0; 5],
            },
            mark_tiny: pengvin_game::hooks::CallSite {
                rva: 0,
                bytes: &[0; 5],
            },
            slab_free: dummy(),
            slab_free_slot: 0,
            window_a: 0,
            window_size: 0,
            window_b: 0,
            vertex_copy_fills: [dummy(); 3],
        }
    }

    fn dummy() -> pengvin_game::hooks::Function {
        pengvin_game::hooks::Function {
            rva: 0,
            entry: &[],
            rip_relative: &[],
        }
    }

    fn placed(at: usize, len: usize) -> [u8; 40] {
        let mut bytes = [0; 40];
        bytes[1] = 1;
        bytes[24..32].copy_from_slice(&at.to_le_bytes());
        bytes[32..40].copy_from_slice(&len.to_le_bytes());
        bytes
    }

    #[test]
    fn streamed_pager_tiny_release_requires_explicit_origin_and_drains_writers() {
        let mut owner = owner(1, false);
        let mut budget = Budget::default();
        let shape = [Chunk::new(0x800, Some(Kind::Gpu))];
        let ordinary = owner.alloc_map(&mut budget, &shape).unwrap()[0];
        assert_eq!(owner.release_tiny(&mut budget, ordinary), Some(false));
        let at = owner
            .allocate_tiny(&mut budget, 0x800, true, false, false)
            .unwrap();
        let hold = owner.allocations.hold_range(at..at + 0x800).unwrap();
        let id = hold.allocation();
        assert_eq!(owner.release_tiny(&mut budget, at + 0x100), Some(false));
        let outside = owner.arena.end;
        assert_eq!(owner.release_tiny(&mut budget, outside), None);
        assert_eq!(owner.release_tiny(&mut budget, at), Some(true));
        assert_eq!(owner.release_tiny(&mut budget, at), Some(false));
        assert!(owner.allocations.hold_range(at..at + 1).is_none());
        assert_ne!(
            owner.allocate_tiny(&mut budget, 0x800, true, false, false),
            Some(at)
        );
        drop(hold);
        assert_eq!(
            owner.allocate_tiny(&mut budget, 0x800, true, false, false),
            Some(at)
        );
        assert_ne!(
            owner
                .allocations
                .hold_range(at..at + 1)
                .unwrap()
                .allocation(),
            id
        );
    }

    fn small(owner: &mut StreamPagerOwner<Backing>, budget: &mut Budget, slots: usize) -> usize {
        let shape = [Chunk::new((slots * SLOT) as u64, None)];
        owner.alloc_map(budget, &shape).unwrap()[0]
    }

    fn give_back(
        owner: &mut StreamPagerOwner<Backing>,
        budget: &mut Budget,
        at: usize,
        slots: usize,
    ) -> ReleaseReport {
        owner.release_chunks(budget, [(at, (slots * SLOT) as u64)], 1, 0)
    }

    #[test]
    fn streamed_pager_takes_back_parts_of_a_hand_out_in_any_order() {
        // Tail then head (run 20261209-200358: 0x18f420000+0xc000 given back as +0x5000+0x7000,
        // then +0+0x5000), head then tail, and a middle piece between them.
        for order in [[(5, 7), (0, 5)], [(0, 5), (5, 7)]] {
            let mut owner = owner(1, false);
            let mut budget = Budget::default();
            let at = small(&mut owner, &mut budget, 12);
            let (first, second) = (order[0], order[1]);
            let report = give_back(&mut owner, &mut budget, at + first.0 * SLOT, first.1);
            assert_eq!(
                (report.parts, report.returned, report.refused.len()),
                (1, 0, 0)
            );
            // Still in use: its other part is admitted, the slots are not handed out again.
            let rest = at + second.0 * SLOT;
            assert!(owner.allocations.hold_range(rest..rest + SLOT).is_some());
            assert_eq!(owner.census().partial, 1);
            assert_eq!(owner.census().part_bytes, (first.1 * SLOT) as u64);
            let report = give_back(&mut owner, &mut budget, rest, second.1);
            assert_eq!(
                (report.parts, report.returned, report.refused.len()),
                (1, 1, 0)
            );
            assert!(owner.allocations.hold_range(at..at + SLOT).is_none());
            assert_eq!(owner.census().handouts, 0);
            assert_eq!(budget.used(), 0);
            assert_eq!(
                small(&mut owner, &mut budget, 12),
                at,
                "its slots are free again"
            );
        }
        let mut owner = owner(1, false);
        let mut budget = Budget::default();
        let at = small(&mut owner, &mut budget, 12);
        for (from, slots) in [(4, 4), (0, 4)] {
            assert_eq!(
                give_back(&mut owner, &mut budget, at + from * SLOT, slots).returned,
                0
            );
        }
        assert_eq!(owner.census().part_bytes, (8 * SLOT) as u64);
        assert_eq!(
            give_back(&mut owner, &mut budget, at + 8 * SLOT, 4).returned,
            1
        );
        assert_eq!(owner.census().handouts, 0);
    }

    #[test]
    fn streamed_pager_round_trips_retail_map_fields() {
        let mut owner = owner(2, false);
        let mut budget = Budget::default();
        let mut map = [0u8; MAP_HEADER + 2 * MAP_CHUNK];
        map[..2].copy_from_slice(&[1, 1]);
        map[16..24].copy_from_slice(&123u64.to_le_bytes());
        map[32..40].copy_from_slice(&(SLOT as u64).to_le_bytes());
        map[56..64].copy_from_slice(&(SLOT as u64).to_le_bytes());
        assert!(owner.allocate(&mut budget, &mut map, false, true));
        let first = usize::from_le_bytes(map[24..32].try_into().unwrap());
        assert_eq!(map[8..16], first.to_le_bytes());
        assert_eq!(map[16..24], 123u64.to_le_bytes());
        let ranges = streamed()
            .placement_ranges(&map, owner.arena.clone())
            .unwrap();
        assert_eq!(ranges.len(), 1);
        let range = ranges[0].clone();
        assert_ne!(range.start, first);
        assert_eq!(range.len(), SLOT);
        let handout = &owner.live[&range.start];
        assert!(handout.chunk.physical.is_some());
        let placement = owner.allocations.hold_range(range).unwrap();
        assert_eq!(placement.allocation(), handout.id);
        assert_eq!(owner.release(&mut budget, &map).unwrap().refused, []);
        assert_eq!(budget.used(), PAGE as u64);
        drop(placement);
        owner.settle(&mut budget);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn streamed_pager_waits_for_writers_and_uploads_before_reusing_a_slot() {
        let (mut owner, uploads_done, _) = fenced_owner(3);
        let mut budget = Budget::default();
        let small = [Chunk::new(SLOT as u64, Some(Kind::Gpu))];
        let at = owner.alloc_map(&mut budget, &small).unwrap()[0];
        let writer = owner.allocations.hold_range(at..at + SLOT).unwrap();
        let original = writer.allocation();
        assert!(
            owner
                .release_chunks(&mut budget, [(at, SLOT as u64)], 0, 0)
                .refused
                .is_empty()
        );
        assert!(owner.allocations.hold_range(at..at + SLOT).is_none());
        let adjacent = owner.alloc_map(&mut budget, &small).unwrap()[0];
        assert_eq!(adjacent, at + SLOT);
        assert_eq!(owner.census().fenced, 1);
        uploads_done.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            owner.alloc_map(&mut budget, &small).unwrap()[0],
            at + 2 * SLOT
        );
        drop(writer);
        assert_eq!(owner.alloc_map(&mut budget, &small).unwrap()[0], at);
        let reused = owner.allocations.hold_range(at..at + SLOT).unwrap();
        assert_ne!(reused.allocation(), original);
    }

    /// An owner of `regions` 2 MiB regions keeping the kinds apart, its reuse fence passed when
    /// the gate is open; and how many fences were made.
    fn fenced_owner(
        regions: usize,
    ) -> (
        StreamPagerOwner<Backing>,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<std::sync::atomic::AtomicU64>,
    ) {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        let mut owner = owner(regions * GRAIN / PAGE, false);
        let gate = Arc::new(AtomicBool::new(false));
        let made = Arc::new(AtomicU64::new(0));
        let (g, m) = (gate.clone(), made.clone());
        assert!(owner.keep_kinds_apart(Box::new(move || {
            m.fetch_add(1, Relaxed);
            let g = g.clone();
            Box::new(move || g.load(Relaxed))
        })));
        (owner, gate, made)
    }

    fn physical(owner: &mut StreamPagerOwner<Backing>, budget: &mut Budget) -> usize {
        let shape = [Chunk::new(PAGE as u64, Some(Kind::Gpu))];
        owner.alloc_map(budget, &shape).unwrap()[0]
    }

    fn give_physical(owner: &mut StreamPagerOwner<Backing>, budget: &mut Budget, at: usize) {
        assert!(
            owner
                .release_chunks(budget, [(at, PAGE as u64)], 0, 0)
                .refused
                .is_empty()
        );
    }

    #[test]
    fn a_placed_chunk_given_back_is_handed_out_again_only_past_its_reuse_fence() {
        use std::sync::atomic::Ordering::Relaxed;
        // Three regions: one for each kind.
        let (mut owner, gate, made) = fenced_owner(3);
        let mut budget = Budget::default();
        let at = physical(&mut owner, &mut budget);
        give_physical(&mut owner, &mut budget, at);
        assert_eq!(made.load(Relaxed), 1, "a fence made at its release");
        let census = owner.census();
        assert_eq!((census.fenced, census.reuse_waits), (1, 1));
        // The title's no longer: not held, not handed out again either.
        assert!(owner.allocations.hold_range(at..at + PAGE).is_none());
        let other = physical(&mut owner, &mut budget);
        assert_ne!(other, at);
        assert_eq!(
            owner.census().reuse_waits,
            1,
            "a wait is counted once per chunk"
        );
        gate.store(true, Relaxed);
        let again = physical(&mut owner, &mut budget);
        assert_eq!(again, at, "past its fence it is free again");
        assert_eq!(owner.census().fenced, 0);
        // Virtual chunks and ranges are RAM the card never reads from card memory: no fence.
        gate.store(false, Relaxed);
        let shape = [Chunk::new(PAGE as u64, None)];
        let virt = owner.alloc_map(&mut budget, &shape).unwrap()[0];
        assert!(
            owner
                .release_chunks(&mut budget, [(virt, PAGE as u64)], 1, 0)
                .refused
                .is_empty()
        );
        assert_eq!(owner.alloc_map(&mut budget, &shape).unwrap()[0], virt);
        let range = owner
            .allocate_range(&mut budget, PAGE as u64, |_| {})
            .unwrap();
        owner.release_range(&mut budget, range, PAGE as u64);
        assert_eq!(
            owner.allocate_range(&mut budget, PAGE as u64, |_| {}),
            Some(range)
        );
        assert_eq!(made.load(Relaxed), 1);
    }

    #[test]
    fn an_external_allocations_chunk_goes_to_a_cpu_block_and_back_as_one_with_no_fence() {
        use std::sync::atomic::Ordering::Relaxed;
        let (mut owner, _gate, made) = fenced_owner(3);
        let mut budget = Budget::default();
        let region =
            |at: usize, owner: &StreamPagerOwner<Backing>| (at - owner.arena.start) / GRAIN;
        // A map as the loader's branch for external allocations writes it: one physical chunk.
        let mut external = placed(0, 2 * PAGE);
        external[24..32].fill(0);
        assert!(owner.allocate(&mut budget, &mut external, true, true));
        let at = usize::from_le_bytes(external[24..32].try_into().unwrap());
        // The same map not marked: a placed chunk's, in the region kept for them (card memory).
        let mut unmarked = placed(0, 2 * PAGE);
        assert!(owner.allocate(&mut budget, &mut unmarked, false, true));
        let placed_at = usize::from_le_bytes(unmarked[24..32].try_into().unwrap());
        let shape = [Chunk::new(PAGE as u64, None)];
        let virt = owner.alloc_map(&mut budget, &shape).unwrap()[0];
        assert_eq!(
            region(placed_at, &owner),
            2,
            "placed chunks pack from the top"
        );
        assert_eq!(
            region(at, &owner),
            region(virt, &owner),
            "with the CPU's chunks"
        );
        assert_eq!(owner.census().regions, [1, 1, 0]);
        // Given back as the CPU block's it is: no reuse fence (no card copy), no broken invariant,
        // and handed out at once again.
        let report = owner.release(&mut budget, &external).unwrap();
        assert_eq!((report.returned, report.refused.len()), (1, 0));
        assert_eq!(made.load(Relaxed), 0);
        assert_eq!(owner.census().breaches, 0);
        let mut again = placed(0, 2 * PAGE);
        assert!(owner.allocate(&mut budget, &mut again, true, true));
        assert_eq!(usize::from_le_bytes(again[24..32].try_into().unwrap()), at);
        assert_eq!(owner.census().breaches, 0);
        // A tiny one: with the CPU's chunks too, where an unmarked tiny physical chunk is with
        // the placed ones; back through the tiny return with no fence.
        let tiny = owner.allocate_tiny(&mut budget, 0x800, true, true, false).unwrap();
        let tiny_placed = owner
            .allocate_tiny(&mut budget, 0x800, true, false, false)
            .unwrap();
        assert_eq!(region(tiny, &owner), region(virt, &owner));
        assert_eq!(region(tiny_placed, &owner), 2);
        assert_eq!(owner.release_tiny(&mut budget, tiny), Some(true));
        assert_eq!((made.load(Relaxed), owner.census().breaches), (0, 0));
    }
}

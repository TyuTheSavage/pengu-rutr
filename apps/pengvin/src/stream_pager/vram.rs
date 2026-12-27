//! Placed chunks in card memory.
//!
//! The backing binds each 2 MiB block that holds placed (physical) chunks to card memory at window
//! B, once, when the block is made for them (`backing::ProviderBacking::place_in_vram`); window A
//! stays the RAM the title reads and writes. Virtual chunks and the GPU sub-allocator's ranges
//! never share a block with placed chunks (the allocator keeps the kinds apart) and stay RAM at A
//! and B.
//!
//! What the card reads at B is then card memory, which holds what we put there:
//! - each placed chunk's bytes, copied from A when final ([`place`], from [`super::ledger`]):
//!   at placement, and for `map_data` and `post_fixup` at their fix-up site's call;
//! - each write the title makes into a live chunk after that, told by [`written`]: the bytes are
//!   snapshotted and copied by the card at the start of the next queue submission
//!   (`pengvin_gpu::pager_vram`'s upload, recorded into the submission's prologue).
//!
//! A released chunk's staged writes are dropped ([`released`]), and its extent is handed out
//! again only after the submissions active at its release have finished (the owner's reuse
//! fence). `dev.pager_drift` compares each released chunk's card copy with A ([`compare`]).
//! The `stats: pager_vram` line ([`line`]) says what all of it did.

use super::ledger::{self, BLOCK, FAMILIES, Ledger, Tally, Windows};
use pengvin_game::hooks::PlaceFamily;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pengvin_core::switch!(TOLD_LANDINGS = "dev.gpu.told_landings", Nvk, Live,
    "Sends the card what is loaded from disk into a streamed model it already copied.");

/// The backing's block.
const GRAIN: usize = super::backing::GRAIN;

/// Writes told ([`written`]) and their bytes, and staged writes a release dropped.
static WRITTEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CANCELLED: AtomicU64 = AtomicU64::new(0);
static LANDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The pieces of `[at, at + len)` split at the `grain`-sized blocks of a window based at `base`.
fn pieces(at: usize, len: usize, base: usize, grain: usize) -> Vec<Range<usize>> {
    let end = at + len;
    let mut out = Vec::new();
    let mut from = at;
    while from < end {
        let to = (base + ((from - base) / grain + 1) * grain).min(end);
        out.push(from..to);
        from = to;
    }
    out
}

/// Bytes of the 4 KiB blocks of `[at, at + len)` (from `at`) whose card memory, as `dst` gives
/// it, differs from the bytes at `at`. Pieces no card memory holds are not compared.
///
/// # Safety
/// `[at, at + len)` is readable, and each address `dst` gives is readable for its piece.
unsafe fn differing(
    at: usize,
    len: usize,
    base: usize,
    grain: usize,
    dst: impl Fn(usize) -> Option<usize>,
) -> u64 {
    let end = at + len;
    let mut changed = 0;
    let mut block = at;
    while block < end {
        let stop = (block + BLOCK).min(end);
        let differs = pieces(block, stop - block, base, grain).into_iter().any(|piece| {
            dst(piece.start).is_some_and(|to| {
                // SAFETY: the caller's.
                let (a, c) = unsafe {
                    (
                        std::slice::from_raw_parts(piece.start as *const u8, piece.len()),
                        std::slice::from_raw_parts(to as *const u8, piece.len()),
                    )
                };
                a != c
            })
        });
        if differs {
            changed += (stop - block) as u64;
        }
        block = stop;
    }
    changed
}

/// The card memory under window-A address `a` (its write-combined CPU address).
fn card_of(w: &Windows, a: usize) -> Option<usize> {
    pengvin_gpu::pager_vram::cpu_of(w.b_of(a))
}

/// The live chunk `[at, at + len)` is final: the card copies its bytes into card memory at the
/// next prologue (`pengvin_gpu::pager_vram::place`), counted under `site` (0 placement, 1 fix-up,
/// 2 a later placement).
pub(super) fn place(placement: ledger::Placement, site: usize) {
    let Some(w) = ledger::windows() else {
        return;
    };
    // Marked and queued under the ledger's lock: a write told from now on is staged behind this
    // copy, and a release (which takes the record out under it, then cancels) comes either before
    // (nothing queued) or after (it drops the copy).
    ledger::ledger(|l| {
        let Some(record) = l.record_mut(placement) else { return };
        let (at, len) = (placement.at, record.len);
        let placed = unsafe { pengvin_gpu::pager_vram::place(at, w.b_of(at), len) };
        let (done, outside) = (placed.card + placed.cpu, placed.outside);
        record.copied = done != 0;
        let t = &mut l.tally;
        t.vram_copies[site] += u64::from(done != 0);
        t.vram_copy_bytes += done;
        if outside != 0 {
            t.vram_outside += 1;
            t.vram_outside_bytes += outside;
        }
    });
}

pub(super) fn bind_live(a: usize, b: usize) -> pengvin_gpu::pager_vram::Bind {
    use pengvin_gpu::pager_vram::{BLOCK, Bind, bind_live, reserve};
    let card = match reserve() {
        Ok(card) => card,
        Err(why) => return why,
    };
    ledger::ledger(|l| {
        let bound = unsafe { bind_live(card, a, b) };
        if bound == Bind::Bound {
            l.returned(a..a + BLOCK);
        }
        bound
    })
}

/// What a title write of `[at_a, at_a + len)` stages: each part a live placed chunk with a card
/// copy holds there, as `(window-B address, window-A part)`. Nothing with card memory off, nor
/// outside window A.
fn to_stage(l: &Ledger, w: &Windows, vram: bool, at_a: usize, len: usize) -> Vec<(usize, Range<usize>)> {
    if len == 0 || !vram || !w.overlaps_a(at_a, len) {
        return Vec::new();
    }
    l.copied_parts(at_a..at_a.saturating_add(len)).into_iter().map(|part| (w.b_of(part.start), part)).collect()
}

/// The bytes of a title write of `[at_a, at_a + len)` that land in physical chunks in card memory
/// no placement has named (no record, so no card copy): the card never sees them. None with card
/// memory off, nor outside window A.
fn unplaced_written(l: &Ledger, w: &Windows, vram: bool, at_a: usize, len: usize) -> u64 {
    if len == 0 || !vram || !w.overlaps_a(at_a, len) {
        return 0;
    }
    l.unplaced_in(at_a..at_a.saturating_add(len))
}

/// The title wrote `[at_a, at_a + len)` (window A), from any thread: the bytes that live placed
/// chunks with a card copy hold there are snapshotted now and copied by the card before the next
/// queue submission's work. Anywhere else, nothing. Returns the bytes written into physical
/// chunks in card memory with no placement (which the card never sees), for the writer's count.
pub(crate) fn written(at_a: usize, len: usize) -> u64 {
    // The explicit-writeback hook tells writes anywhere in the title: those outside window A are
    // left before the ledger's lock.
    let vram = ledger::switches().vram;
    let Some(w) = ledger::windows().filter(|w| vram && len != 0 && w.overlaps_a(at_a, len)) else {
        return 0;
    };
    WRITTEN[0].fetch_add(1, Relaxed);
    WRITTEN[1].fetch_add(len as u64, Relaxed);
    // Staged under the ledger's lock: a release takes the record out under it and then drops the
    // staged writes, so none is staged for a chunk already released.
    ledger::ledger(|l| {
        for (b, part) in to_stage(l, w, vram, at_a, len) {
            // SAFETY: a live placed chunk's bytes in window A.
            let bytes = unsafe { std::slice::from_raw_parts(part.start as *const u8, part.len()) };
            pengvin_gpu::pager_vram::stage(b, bytes);
        }
        unplaced_written(l, w, vram, at_a, len)
    })
}

pub(super) fn landed(at: usize, len: usize) {
    if !TOLD_LANDINGS.on() {
        return;
    }
    let Some(w) = ledger::windows().filter(|w| len != 0 && w.overlaps_a(at, len)) else {
        return;
    };
    ledger::ledger(|l| {
        for (b, part) in to_stage(l, w, ledger::switches().vram, at, len) {
            let bytes = unsafe { std::slice::from_raw_parts(part.start as *const u8, part.len()) };
            LANDED[0].fetch_add(1, Relaxed);
            LANDED[1].fetch_add(pengvin_gpu::pager_vram::stage(b, bytes), Relaxed);
        }
    });
}

pub(crate) fn late_landings() -> [u64; 2] {
    LANDED.each_ref().map(|n| n.load(Relaxed))
}

pub(crate) fn title_lock_times() -> [u64; 3] {
    super::held::title_times()
}

/// A chunk with a card copy was released (its record taken out): its copies waiting and not sent
/// (its placement's, its writes') are dropped. Whether there were any, or uploads not yet done
/// may still be filling its card copy.
pub(super) fn released(at: usize, len: usize) -> bool {
    let Some(w) = ledger::windows() else {
        return false;
    };
    let gone = pengvin_gpu::pager_vram::cancel(w.b_of(at), len);
    CANCELLED.fetch_add(gone, Relaxed);
    // A copy an upload took may not have run yet: the card copy is not the title's bytes until then.
    gone != 0 || !pengvin_gpu::pager_vram::uploads_done_through(pengvin_gpu::pager_vram::uploads_taken())
}

/// `dev.pager_drift`: a released chunk's card copy compared with its bytes at window A by
/// 4 KiB block; `pending`, it had writes staged and not sent.
pub(super) fn compare(at: usize, len: usize, family: PlaceFamily, pending: bool) {
    let Some(w) = ledger::windows() else {
        return;
    };
    // SAFETY: the chunk is the title's until the owner takes it back after this; its card memory
    // is bound while its block holds it.
    let changed = unsafe { differing(at, len, w.a.start, GRAIN, |a| card_of(w, a)) };
    ledger::ledger(|l| l.vram_drift(family, changed, pending));
}

/// What the line reads of the owner: its backing's counts, and its reuse fence's.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Blocks {
    pub backing: super::backing::BackingCounts,
    pub reuse_waits: u64,
    pub fenced: u64,
    /// The allocator's 2 MiB regions held in part, by kind (CPU, placed, range).
    pub regions: [u64; 3],
}

/// The numbers the line reads.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Sample {
    blocks: Blocks,
    card: pengvin_gpu::pager_vram::Counts,
    tally: Tally,
    written: [u64; 2],
    cancelled: u64,
    writers: super::title_writes::Counts,
    /// Physical chunks in card memory left unplaced past [`ledger::UNPLACED_AGE`] now, and their
    /// bytes.
    unplaced: (u64, u64),
    /// External allocations: chunks announced to the allocation, handed out in RAM by the map
    /// allocation and by the tiny one, announced and not allocated next
    /// ([`super::external::counts`]).
    /// Texture dictionaries' and BVH stores' physical chunks the same way, and the bytes of each
    /// store's handed out in RAM (`[external, txd, bvh, bvh2]`).
    external: [[u64; 5]; 4],
}

pub(super) fn sample(tally: &Tally, unplaced: (u64, u64), blocks: Blocks) -> Sample {
    Sample {
        blocks,
        card: pengvin_gpu::pager_vram::counts(),
        tally: *tally,
        written: WRITTEN.each_ref().map(|n| n.load(Relaxed)),
        cancelled: CANCELLED.load(Relaxed),
        writers: super::title_writes::counts(),
        unplaced,
        external: super::external::counts(),
    }
}

fn sum(v: &[u64; FAMILIES]) -> u64 {
    v.iter().sum()
}

/// The `stats: pager_vram` line: totals since the start, but what is held now. The title-write
/// hooks' fields: `written` what all of them told inside window A; `unmaps`/`decodes` the CPU map
/// unmap's and the software decoders' runs, `glass` the three cracked-glass vertex builds' runs,
/// `*_told` the ranges they told (window A or not) and their KiB, `*_outside_a` those outside
/// window A, `*_in_b` of them those in window B (the GPU-only twin, which no CPU write can reach:
/// 0), `unmap_read_only`/`unmap_bink` the unmaps left out, `decode_failed`/`decode_no_advance` the
/// decodes that wrote nothing.
///
/// Placed chunks' pieces and their MiB (`placed`, `placed_mib`): copied by the card at a prologue
/// (`card`), and on the CPU (`cpu`): where the card cannot read window A (CPU-only, or under no
/// identity buffer, at once; or a show the driver refused, when the upload is recorded), and every
/// piece placed while a list with a memory wait the card runs was out.
///
/// Card memory kept out of use for good, a block each: binds the driver refused (`refused`) and
/// unbinds it refused (`stuck`).
///
/// Card memory nothing fills (0 when all is well): `written_unplaced` the writes told (any hook)
/// that landed in physical chunks in card memory no placement named, and their KiB
/// (`written_unplaced_kib`), by writer (`written_unplaced_by`: the explicit writeback, the three
/// record stores, the glass builds, the unmap, the decoders); `unplaced_in_vram_now` the
/// physical chunks in card memory still unplaced more than 2 s after their hand-out, now, their
/// KiB (`unplaced_in_vram_kib`) and the most KiB ever so (`unplaced_in_vram_peak_kib`).
/// External allocations (totals): allocations of an external request's one physical chunk the streaming
/// allocator was entered for (`external_asked`: a request the title allocates again counts
/// again); chunks handed out in CPU blocks, never in card memory, by the map allocation
/// (`external_in_ram`) and by the tiny one (`external_in_ram_tiny`), together `external_asked`
/// but for hand-outs the owner refused; and chunks announced that the thread's next allocation
/// was not (`external_dropped`, 0 unless the allocator's code is not what was read).
/// Texture dictionaries (totals), whose placements get no card copy: requests the streaming
/// allocator was entered for with physical chunks (`txd_asked`), their physical chunks handed out
/// in CPU blocks by the map allocation (`txd_in_ram`) and the tiny one (`txd_in_ram_tiny`), their
/// MiB (`txd_in_ram_mib`), and requests some of whose chunks were not allocated as announced
/// (`txd_dropped`, left in card memory as before: 0 unless the allocator's order is not what
/// was read).
///
/// Card memory over time: blocks of placed chunks empty for 10 s whose card memory was given back
/// (`reclaimed`, totals) and binds of such blocks again (`rebound`); slabs given back to the
/// driver (`slabs_freed`) and slabs made inside a bind for want of a free block
/// (`slabs_made_in_bind`, on the binding thread: 0 while the reclaimer's reserve holds).
pub(super) fn line(s: &Sample, window_ms: u64) -> String {
    let (b, c, t) = (&s.blocks.backing, &s.card, &s.tally);
    let mib = |n: u64| n >> 20;
    let kib = |n: u64| n >> 10;
    let w = &s.writers;
    let (dm, ds) = (&w.decode_multi, &w.decode_single);
    let glass = [&w.glass_initial, &w.glass_rebuild, &w.glass_tracked];
    let glass_sum = |f: fn(&super::title_writes::SiteCounts) -> u64| glass.iter().map(|g| f(g)).sum::<u64>();
    let unplaced = w.unplaced.iter().fold((0, 0), |(n, b), &(gn, gb)| (n + gn, b + gb));
    let unplaced_by = super::title_writes::WRITERS
        .iter()
        .zip(&w.unplaced)
        .map(|(name, (n, _))| format!("{name}:{n}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "stats: pager_vram blocks=cpu:{},placed:{},range:{} partial_regions=cpu:{},placed:{},range:{} \
         vram_blocks={} slabs={} slab_mib={} pressure={:?} starved={} waiting_mib={} cold_waiting_mib={} budget_skips={} prefault_faults={} prefault_ms={} \
         bound={} free={} retiring={} binds={} unbinds={} bind_failed={} unbind_failed={} mixed={} \
         no_memory={} refused={} stuck={} copies=placement:{},post_fixup:{},late:{} copy_mib={} \
         placed=card:{},cpu:{} placed_mib=card:{},cpu:{} \
         outside={} outside_kib={} written={} written_kib={} \
         unmaps={} unmap_told={} unmap_told_kib={} unmap_outside_a={} unmap_in_b={} \
         unmap_read_only={} unmap_bink={} \
         decodes=multi:{},single:{} decode_told={} decode_told_kib={} decode_outside_a={} \
         decode_in_b={} decode_failed={} decode_no_advance={} \
         glass=initial:{},rebuild:{},tracked:{} glass_told={} glass_told_kib={} glass_outside_a={} \
         glass_in_b={} written_unplaced={} written_unplaced_kib={} written_unplaced_by={} \
         unplaced_in_vram_now={} unplaced_in_vram_kib={} unplaced_in_vram_peak_kib={} \
         external_asked={} external_in_ram={} external_in_ram_tiny={} \
         external_dropped={} \
         txd_asked={} txd_in_ram={} txd_in_ram_tiny={} txd_in_ram_mib={} txd_dropped={} \
         bvh_asked={} bvh_in_ram={} bvh_in_ram_tiny={} bvh_in_ram_mib={} bvh_dropped={} \
         bvh2_asked={} bvh2_in_ram={} bvh2_in_ram_tiny={} bvh2_in_ram_mib={} bvh2_dropped={} \
         staged={} staged_kib={} staged_now={} \
         cancelled={} uploads={} upload_mib={} upload_failed={} reuse_waits={} fenced={} \
         unretired={} stale_vram={} maps_unread={} \
         drift_compared={} drift_chunks={} drift_kib={} drift_pending={} \
         hash_compared={} hash_drift_chunks={} hash_drift_kib={} \
         reclaimed={} rebound={} slabs_freed={} slabs_made_in_bind={} \
         window_ms={window_ms}",
        b.kinds[0],
        b.kinds[1],
        b.kinds[2],
        s.blocks.regions[0],
        s.blocks.regions[1],
        s.blocks.regions[2],
        b.vram_blocks,
        c.slabs,
        mib(c.slab_bytes),
        c.pressure,
        c.starved,
        mib(c.waiting_bytes),
        mib(c.cold_waiting_bytes),
        c.budget_skips,
        c.prefault_faults,
        c.prefault_us / 1000,
        c.bound,
        c.free,
        c.retiring,
        b.vram_binds,
        b.vram_unbinds,
        b.vram_bind_failed,
        b.vram_unbind_failed,
        b.vram_mixed,
        c.no_memory,
        c.refused,
        c.stuck,
        t.vram_copies[0],
        t.vram_copies[1],
        t.vram_copies[2],
        mib(t.vram_copy_bytes),
        c.placed_card,
        c.placed_cpu,
        mib(c.placed_card_bytes),
        mib(c.placed_cpu_bytes),
        t.vram_outside,
        kib(t.vram_outside_bytes),
        s.written[0],
        kib(s.written[1]),
        w.unmap.runs,
        w.unmap.told,
        kib(w.unmap.told_bytes),
        w.unmap.outside_a,
        w.unmap.in_b,
        w.unmap_read_only,
        w.unmap_bink,
        dm.runs,
        ds.runs,
        dm.told + ds.told,
        kib(dm.told_bytes + ds.told_bytes),
        dm.outside_a + ds.outside_a,
        dm.in_b + ds.in_b,
        w.decode_failed,
        w.decode_no_advance,
        w.glass_initial.runs,
        w.glass_rebuild.runs,
        w.glass_tracked.runs,
        glass_sum(|g| g.told),
        kib(glass_sum(|g| g.told_bytes)),
        glass_sum(|g| g.outside_a),
        glass_sum(|g| g.in_b),
        unplaced.0,
        kib(unplaced.1),
        unplaced_by,
        s.unplaced.0,
        kib(s.unplaced.1),
        kib(t.unplaced_peak_bytes),
        s.external[0][0],
        s.external[0][1],
        s.external[0][2],
        s.external[0][3],
        s.external[1][0],
        s.external[1][1],
        s.external[1][2],
        mib(s.external[1][4]),
        s.external[1][3],
        s.external[2][0],
        s.external[2][1],
        s.external[2][2],
        mib(s.external[2][4]),
        s.external[2][3],
        s.external[3][0],
        s.external[3][1],
        s.external[3][2],
        mib(s.external[3][4]),
        s.external[3][3],
        c.staged,
        kib(c.staged_bytes),
        c.pending,
        s.cancelled,
        c.uploads,
        mib(c.uploaded_bytes),
        c.upload_failed,
        s.blocks.reuse_waits,
        s.blocks.fenced,
        t.unretired,
        t.stale_vram,
        t.maps_unread,
        sum(&t.vram_compared),
        ledger::by_family(&t.vram_drift_chunks, |n| n),
        ledger::by_family(&t.vram_drift_bytes, kib),
        t.vram_drift_pending,
        sum(&t.hash_compared),
        ledger::by_family(&t.hash_drift_chunks, |n| n),
        ledger::by_family(&t.hash_drift_bytes, kib),
        b.vram_reclaimed,
        b.vram_rebound,
        c.slabs_freed,
        c.slabs_made_in_bind,
    )
}

pub(super) fn report(stats: &super::stats::Sample, window_ms: u64) {
    if !ledger::on() {
        return;
    }
    let blocks = Blocks {
        backing: stats.backing,
        reuse_waits: stats.census.reuse_waits,
        fenced: stats.census.fenced,
        regions: stats.census.regions,
    };
    let now = std::time::Instant::now();
    let (tally, unplaced) = ledger::ledger(|l| (l.tally, l.unplaced_after(now)));
    tracing::info!("{}", line(&sample(&tally, unplaced, blocks), window_ms));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_write_stages_only_the_card_copied_parts_at_their_window_b_address() {
        let w = Windows { a: 0x10_0000..0x20_0000, b: 0x7_0010_0000 };
        let mut l = Ledger::default();
        // Placed and copied, held for its fix-up (no copy yet), copied again.
        l.placed(0x10_0000, 0x1000, true);
        l.placed(0x10_1000, 0x1000, false);
        l.placed(0x10_2000, 0x1000, true);
        type CopyCase<'a> = (&'a str, bool, usize, usize, &'a [(usize, Range<usize>)]);
        let cases: [CopyCase<'_>; 6] = [
            ("inside one copy", true, 0x10_0010, 0x10, &[(0x7_0010_0010, 0x10_0010..0x10_0020)]),
            (
                "across all three",
                true,
                0x10_0800,
                0x2000,
                &[(0x7_0010_0800, 0x10_0800..0x10_1000), (0x7_0010_2000, 0x10_2000..0x10_2800)],
            ),
            ("the held chunk alone", true, 0x10_1000, 0x1000, &[]),
            ("card memory off", false, 0x10_0010, 0x10, &[]),
            ("outside window A", true, 0x30_0000, 0x10, &[]),
            ("nothing written", true, 0x10_0010, 0, &[]),
        ];
        for (name, vram, at, len, want) in cases {
            assert_eq!(to_stage(&l, &w, vram, at, len), want, "{name}");
        }
    }
}

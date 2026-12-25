//! Decisions and registry removal happen under unified memory's state lock; readers take none, and a half-written slot reads as no slot (the card is shown more, never less).

use pengvin_probe::{Mutex, MutexGuard};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const SLOTS: usize = 32;

struct Slot {
    start: AtomicUsize,
    end: AtomicUsize,
}

pub(crate) struct Registry {
    slots: [Slot; SLOTS],
    filled: AtomicUsize,
    buckets: AtomicU64,
    min_start: AtomicUsize,
    max_end: AtomicUsize,
    write: Mutex<()>,
}

const BUCKET_SHIFT: u32 = 30;

#[inline]
const fn bucket_mask(start: usize, end: usize) -> u64 {
    let raw_lo = start >> BUCKET_SHIFT;
    let raw_hi = end.saturating_sub(1) >> BUCKET_SHIFT;
    let lo = if raw_lo < 63 { raw_lo } else { 63 };
    let hi = if raw_hi < 63 { raw_hi } else { 63 };
    let width = hi - lo + 1;
    if width >= 64 {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << lo
    }
}

impl Registry {
    pub(crate) const fn new() -> Registry {
        Registry {
            slots: [const {
                Slot {
                    start: AtomicUsize::new(0),
                    end: AtomicUsize::new(0),
                }
            }; SLOTS],
            filled: AtomicUsize::new(0),
            buckets: AtomicU64::new(0),
            min_start: AtomicUsize::new(usize::MAX),
            max_end: AtomicUsize::new(0),
            write: Mutex::new(()),
        }
    }

    fn refresh_summary(&self) {
        let mut buckets = 0u64;
        let mut min_start = usize::MAX;
        let mut max_end = 0usize;
        for slot in &self.slots {
            let start = slot.start.load(Ordering::Relaxed);
            if start != 0 {
                let end = slot.end.load(Ordering::Relaxed);
                buckets |= bucket_mask(start, end);
                min_start = min_start.min(start);
                max_end = max_end.max(end);
            }
        }
        self.min_start.store(min_start, Ordering::Release);
        self.max_end.store(max_end, Ordering::Release);
        self.buckets.store(buckets, Ordering::Release);
    }

    fn vacant(&self) -> Option<(usize, &Slot)> {
        let i = self.filled.load(Ordering::Relaxed).trailing_ones() as usize;
        self.slots.get(i).map(|slot| (i, slot))
    }

    #[inline]
    fn occupied(&self) -> impl Iterator<Item = &Slot> {
        let mut mask = self.filled.load(Ordering::Acquire);
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(&self.slots[i])
        })
    }

    pub(crate) fn add(&self, at: usize, len: usize) -> bool {
        let Some(end) = at.checked_add(len).filter(|_| at != 0 && len != 0) else {
            return false;
        };
        let _write = self.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.touches(at, len) {
            return false;
        }
        let Some((i, slot)) = self.vacant() else {
            return false;
        };
        self.min_start.fetch_min(at, Ordering::Release);
        self.max_end.fetch_max(end, Ordering::Release);
        self.buckets.fetch_or(bucket_mask(at, end), Ordering::Release);
        slot.end.store(end, Ordering::Relaxed);
        slot.start.store(at, Ordering::Release);
        self.filled.fetch_or(1 << i, Ordering::Release);
        true
    }

    pub(crate) fn carve(&self, at: usize, len: usize) -> Vec<(usize, usize)> {
        if len == 0 || self.filled.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let _write = self.write.lock().unwrap_or_else(|e| e.into_inner());
        let cut_end = at.saturating_add(len);
        let mut gone = Vec::new();
        let mut keep = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            let start = slot.start.load(Ordering::Acquire);
            let slot_end = slot.end.load(Ordering::Relaxed);
            if start != 0 && start < cut_end && at < slot_end {
                slot.start.store(0, Ordering::Release);
                slot.end.store(0, Ordering::Relaxed);
                self.filled.fetch_and(!(1 << i), Ordering::Release);
                let ov_start = start.max(at);
                let ov_end = slot_end.min(cut_end);
                gone.push((ov_start, ov_end - ov_start));
                if start < at {
                    keep.push((start, at));
                }
                if cut_end < slot_end {
                    keep.push((cut_end, slot_end));
                }
            }
        }
        for (s, e) in keep {
            if let Some((i, slot)) = self.vacant() {
                slot.end.store(e, Ordering::Relaxed);
                slot.start.store(s, Ordering::Release);
                self.filled.fetch_or(1 << i, Ordering::Release);
            } else {
                gone.push((s, e - s));
            }
        }
        if !gone.is_empty() {
            self.refresh_summary();
        }
        gone
    }

    pub(crate) fn holds(&self, at: usize, len: usize) -> bool {
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        self.occupied().any(|slot| {
            let start = slot.start.load(Ordering::Acquire);
            start != 0 && start <= at && end <= slot.end.load(Ordering::Relaxed)
        })
    }

    /// Whether `[at, at + len)` is exactly one registered range, no more and no less.
    pub(crate) fn is(&self, at: usize, len: usize) -> bool {
        let Some(end) = at.checked_add(len).filter(|_| at != 0 && len != 0) else {
            return false;
        };
        self.occupied().any(|slot| {
            slot.start.load(Ordering::Acquire) == at && slot.end.load(Ordering::Relaxed) == end
        })
    }

    /// Whether any byte of `[at, at + len)` (at least one byte) is in a registered range.
    #[inline]
    pub(crate) fn touches(&self, at: usize, len: usize) -> bool {
        let buckets = self.buckets.load(Ordering::Acquire);
        if buckets == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        if at >= self.max_end.load(Ordering::Acquire)
            || end <= self.min_start.load(Ordering::Acquire)
            || (buckets & bucket_mask(at, end)) == 0
        {
            return false;
        }
        self.occupied().any(|slot| {
            let start = slot.start.load(Ordering::Acquire);
            start != 0 && start < end && at < slot.end.load(Ordering::Relaxed)
        })
    }
}

pub(crate) static REGISTRY: Registry = Registry::new();

static UNHELD: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

fn unheld() -> MutexGuard<'static, BTreeMap<usize, usize>> {
    UNHELD.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn leave_unheld(at: usize, len: usize) {
    unheld().insert(at, len);
}

pub(crate) fn unheld_covers(at: usize, len: usize) -> bool {
    unheld().range(..=at).next_back().is_some_and(|(&start, &held)| at.saturating_add(len) <= start + held)
}

pub(crate) fn drop_unheld(at: usize, len: usize) {
    let mut unheld = unheld();
    while let Some(start) = unheld
        .range(..at.saturating_add(len))
        .next_back()
        .filter(|&(&start, &held)| start + held > at)
        .map(|(&start, _)| start)
    {
        unheld.remove(&start);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CardStep {
    Reveal,
    Free,
    Queue,
    Keep,
}

pub(crate) fn card_step(cpu_only: bool, defer: bool, changed: bool) -> CardStep {
    match (cpu_only, defer, changed) {
        (true, _, _) => CardStep::Keep,
        (false, false, true) => CardStep::Reveal,
        (false, false, false) => CardStep::Free,
        (false, true, true) => CardStep::Queue,
        (false, true, false) => CardStep::Keep,
    }
}

static LEFT_OUT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn left_out(shown: bool, len: usize) {
    if !pengvin_probe::ON {
        return;
    }
    let n = LEFT_OUT[usize::from(!shown)].fetch_add(1, Ordering::Relaxed) + 1;
    let bytes = LEFT_OUT[2].fetch_add(len as u64, Ordering::Relaxed) + len as u64;
    if n.is_power_of_two() {
        tracing::info!(
            shows = LEFT_OUT[0].load(Ordering::Relaxed),
            hides = LEFT_OUT[1].load(Ordering::Relaxed),
            mb = bytes >> 20,
            "page mappings in title memory the card never reaches, left out of the card's page table"
        );
    }
}

pub fn left_out_totals() -> [u64; 3] {
    [0, 1, 2].map(|i| LEFT_OUT[i].load(Ordering::Relaxed))
}

static REACHED: AtomicU64 = AtomicU64::new(0);
static KEPT_FROM_CARD: AtomicU64 = AtomicU64::new(0);
static MAPPED_FOR_CARD: AtomicU64 = AtomicU64::new(0);

fn told(counter: &AtomicU64) -> Option<u64> {
    let times = counter.fetch_add(1, Ordering::Relaxed) + 1;
    (times <= 32 || times.is_power_of_two()).then_some(times)
}

pub(crate) fn kept_from_card(what: &str, at: u64, len: u64) {
    if let Some(times) = told(&KEPT_FROM_CARD) {
        tracing::error!(
            what,
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            frame = crate::frame::current(),
            times,
            "the card is given an address in a streamed chunk kept in the CPU's memory alone; it does not read the chunk there"
        );
    }
}

pub(crate) fn mapped_for_card(at: usize, len: usize) {
    if let Some(times) = told(&MAPPED_FOR_CARD) {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            times,
            "title pages kept out of the card's memory are mapped where the title asked for GPU access; the card does not read them there"
        );
    }
}

pub(crate) fn reached(what: &str, at: u64, len: u64) {
    if let Some(times) = told(&REACHED) {
        tracing::error!(
            what,
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            times,
            "the card is given an address in title memory asked for without GPU access, whose page mappings it is not shown"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: usize = 0x1_4180_0000;
    const GPU: usize = 0x7_4180_0000;
    const RES: usize = 0x6_0000_0000;
    const PAGE: usize = 64 << 10;

    #[test]
    fn a_registered_reservation_holds_its_pages_and_no_other() {
        let r = Registry::new();
        assert!(!r.holds(CPU, PAGE));
        assert!(r.add(CPU, RES));
        assert!(r.holds(CPU, PAGE));
        assert!(r.holds(CPU + RES - PAGE, PAGE));
        assert!(r.holds(CPU, RES));
        assert!(!r.holds(CPU - PAGE, 2 * PAGE));
        assert!(!r.holds(CPU + RES - PAGE, 2 * PAGE));
        assert!(r.touches(CPU - PAGE, 2 * PAGE));
        // Only the whole reservation is it.
        assert!(r.is(CPU, RES));
        assert!(!r.is(CPU, RES - PAGE));
        assert!(!r.is(CPU + PAGE, RES - PAGE));
        assert!(!r.is(CPU - PAGE, RES + PAGE));
        assert!(!r.is(CPU, 0));
        // The card's twin reservation is not held.
        assert!(!r.holds(GPU, PAGE));
        assert!(!r.touches(GPU, RES));
        assert!(!r.touches(CPU + RES, PAGE));
        assert!(r.touches(CPU + RES - 1, 0));
    }
}

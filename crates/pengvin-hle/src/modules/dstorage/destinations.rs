//! Title-memory address destinations held by accepted DirectStorage requests.
//!
//! Pager registration and new address-writer admission share this lock. Page-list destinations
//! and read-buffer destinations are excluded: page lists resolve at landing and may change during
//! a write, while NV06's `Held` contract owns the lifetime of its buffers.

use super::pager_allocations::{PagerAllocationHold, PagerAllocations};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LIVE: Mutex<Option<HashMap<u64, Range<usize>>>> = Mutex::new(None);

static PAGER: OnceLock<Arc<PagerAllocations>> = OnceLock::new();
static ON_LANDING: OnceLock<fn(usize, usize)> = OnceLock::new();

pub fn on_pager_landing(tell: fn(usize, usize)) {
    let _ = ON_LANDING.set(tell);
}

/// Address leases inside the registered pager arena: held, and refused (the range is in no live
/// hand-out whole, or the arena is sealed; the request then fails).
static PAGER_LEASES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How many address leases inside the pager arena were held and refused since the start.
pub fn pager_leases() -> [u64; 2] {
    PAGER_LEASES
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

/// How many landings and how many hand-out returns in the registered pager arena were told at
/// its twin (window B) too, since the start; zeros without a pager or a twin.
pub fn pager_twin_notices() -> [u64; 2] {
    PAGER.get().map_or([0; 2], |pager| pager.twin_notices())
}

/// A destination given in the pager's window B, which the CPU cannot write: its address in window
/// A, the same pages' CPU view (on the console the storage engine writes through the card's
/// address; here the CPU lands the bytes). None outside window B.
pub(super) fn pager_cpu_view(at: usize, len: usize) -> Option<usize> {
    PAGER.get()?.cpu_view(at, len)
}

/// How many destinations given in window B were written at window A.
pub fn pager_cpu_views() -> u64 {
    PAGER.get().map_or(0, |pager| pager.cpu_views())
}

/// A landing of `[at, at + len)` in title memory, told at its own address already: the part of it
/// in the registered pager's arena (window A) is told at its twin (window B) too, where the
/// title's textures are. Nothing without a pager or a twin.
pub(super) fn landed(at: usize, len: usize) {
    if let Some(pager) = PAGER.get()
        && let Some(end) = at.checked_add(len)
    {
        if pager.landed(at..end)
            && let Some(tell) = ON_LANDING.get()
        {
            tell(at, len);
        }
    }
}

/// Register the pager arena before publishing any hand-outs. Refuses an
/// arena that overlaps an already admitted title-memory writer.
pub fn register_pager_allocations(pager: Arc<PagerAllocations>) -> bool {
    let live = LIVE.lock().unwrap_or_else(|error| error.into_inner());
    if live
        .as_ref()
        .is_some_and(|ranges| ranges.values().any(|range| pager.overlaps(range.clone())))
    {
        return false;
    }
    PAGER.set(pager).is_ok()
}

pub(super) struct Lease {
    legacy: Option<u64>,
    _pager: Option<PagerAllocationHold>,
}

impl Lease {
    pub(super) fn address(at: usize, len: usize) -> Result<Option<Self>, ()> {
        if len == 0 {
            return Ok(None);
        }
        let end = at.checked_add(len).ok_or(())?;
        let range = at..end;
        let mut live = LIVE.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(pager) = PAGER.get().filter(|pager| pager.overlaps(range.clone())) {
            drop(live);
            let hold = pager.hold_range(range);
            PAGER_LEASES[usize::from(hold.is_none())]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let hold = hold.ok_or(())?;
            return Ok(Some(Self {
                legacy: None,
                _pager: Some(hold),
            }));
        }
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        live.get_or_insert_with(HashMap::new).insert(id, range);
        Ok(Some(Self {
            legacy: Some(id),
            _pager: None,
        }))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(id) = self.legacy
            && let Some(live) = LIVE
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .as_mut()
        {
            live.remove(&id);
        }
    }
}

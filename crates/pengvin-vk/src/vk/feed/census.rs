//! The feed's owner census (profiling builds only, `pengvin_probe::ON`).
//!
//! Issue #2601 measures the feed's planning and staging cost, and finds ~45 % of `Changed` page
//! compares with no changed byte, but not which title memory the pages belong to. Before any
//! skip logic can be justified, the census counts, per owner class of the page (the classes
//! and their precedence are those of `Kinds`: the title heap, then streamed textures, then
//! combined memory, then the rest):
//!
//! - the pages `Pages::work` plans as `Whole`, `Handoff`, `Announced` and `Changed`, and the
//!   `Changed` candidates from unwatched views;
//! - the written pages it does not plan because `Whole` or a claimed range already covers them;
//! - the `Changed` compares that found no changed byte.
//!
//! It changes no decision of the feed. Counters are relaxed atomics because the parallel diff
//! reports through shared references; the owner ranges are refreshed once per report.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Owner classes in report order; `Kinds::of` gives a page to the first class that holds it.
pub(super) const CLASSES: [&str; 4] = ["heap", "textures", "combined", "rest"];

/// Sorted, merged `[start, end)` ranges of each owner class but `rest`, rounded out to whole
/// pages as `Kinds::of` rounds them, so a page partly held by an owner belongs to it.
#[derive(Default)]
pub(super) struct Owners {
    ranges: [Vec<(u64, u64)>; 3],
}

impl Owners {
    pub(super) fn new(
        heap: &[(u64, u64)],
        textures: &[(u64, u64)],
        combined: &[(u64, u64)],
    ) -> Self {
        Self {
            ranges: [
                super::page_runs(heap),
                super::page_runs(textures),
                super::page_runs(combined),
            ],
        }
    }

    /// The index in [`CLASSES`] of the class that owns `page`.
    pub(super) fn class(&self, page: u64) -> usize {
        for (i, ranges) in self.ranges.iter().enumerate() {
            let at = ranges.partition_point(|&(_, end)| end <= page);
            if ranges.get(at).is_some_and(|&(start, _)| start <= page) {
                return i;
            }
        }
        CLASSES.len() - 1
    }
}

#[derive(Default)]
pub(super) struct Row {
    pub whole: AtomicU64,
    pub handoff: AtomicU64,
    pub announced: AtomicU64,
    pub changed: AtomicU64,
    pub changed_unwatched: AtomicU64,
    pub covered_by_whole: AtomicU64,
    pub covered_by_claim: AtomicU64,
    pub compared_unchanged: AtomicU64,
}

#[derive(Default)]
pub(super) struct Census {
    owners: Owners,
    owners_set: bool,
    rows: [Row; 4],
}

impl Census {
    pub(super) fn row(&self, page: u64) -> &Row {
        &self.rows[self.owners.class(page)]
    }

    pub(super) fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Relaxed);
    }

    pub(super) fn unchanged(&self, page: u64) {
        if pengvin_probe::ON {
            Self::bump(&self.row(page).compared_unchanged);
        }
    }

    /// Takes new owner ranges (`fetch` reads the title's maps) when none were taken yet;
    /// `refresh` forces it.
    pub(super) fn owners(&mut self, refresh: bool, fetch: impl FnOnce() -> Owners) {
        if refresh || !self.owners_set {
            self.owners = fetch();
            self.owners_set = true;
        }
    }

    /// The counts since the last take, per class, and zeroes them.
    pub(super) fn take(&self) -> [[u64; 8]; 4] {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        std::array::from_fn(|i| {
            let r = &self.rows[i];
            [
                take(&r.whole),
                take(&r.handoff),
                take(&r.announced),
                take(&r.changed),
                take(&r.changed_unwatched),
                take(&r.covered_by_whole),
                take(&r.covered_by_claim),
                take(&r.compared_unchanged),
            ]
        })
    }
}

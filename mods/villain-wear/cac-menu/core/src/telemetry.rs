//! Counters for a hook that is entered from the title's threads: how often, from which threads, whether
//! two entries overlap in time, how many are in flight at once, and how often consecutive entries come
//! from different threads. Lock-free (atomics only), so recording never blocks or allocates on the
//! title's thread and the same code is tested here with real concurrent threads.
//!
//! Built after the first runtime run showed the every-frame hook entered from five different thread ids
//! within 100 ms: this tells sequential migration from overlapping execution.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

/// Distinct threads tracked; further ones are only counted in `unlisted`.
pub const MAX_THREADS: usize = 16;

/// Upper edges (exclusive) of the timing buckets, in microseconds; the last bucket is open-ended.
/// Under 1 ms between two entries means a second callback within the same frame.
const EDGES_US: [u64; 6] = [100, 1_000, 4_000, 8_000, 16_000, 33_000];
const BUCKETS: usize = EDGES_US.len() + 1;

/// A lock-free histogram of durations.
pub struct Histogram {
    buckets: [AtomicU64; BUCKETS],
}

impl Histogram {
    pub const fn new() -> Histogram {
        const ZERO: AtomicU64 = AtomicU64::new(0);
        Histogram { buckets: [ZERO; BUCKETS] }
    }

    pub fn record_ns(&self, ns: u64) {
        let us = ns / 1_000;
        let i = EDGES_US.iter().position(|&e| us < e).unwrap_or(BUCKETS - 1);
        self.buckets[i].fetch_add(1, SeqCst);
    }

    pub fn counts(&self) -> [u64; BUCKETS] {
        let mut out = [0; BUCKETS];
        for (o, b) in out.iter_mut().zip(&self.buckets) {
            *o = b.load(SeqCst);
        }
        out
    }

    /// `<0.1ms:3 <1ms:0 <4ms:7 <8ms:2 <16ms:560 <33ms:30 >=33ms:1`
    pub fn line(&self) -> String {
        let c = self.counts();
        let mut parts: Vec<String> = EDGES_US
            .iter()
            .zip(&c)
            .map(|(e, n)| format!("<{}ms:{n}", *e as f64 / 1000.0))
            .collect();
        parts.push(format!(">={}ms:{}", EDGES_US[BUCKETS - 2] / 1000, c[BUCKETS - 1]));
        parts.join(" ")
    }
}

impl Default for Histogram {
    fn default() -> Self {
        Histogram::new()
    }
}

struct Slot {
    tid: AtomicU32,
    count: AtomicU64,
    /// Entries of this thread that are in flight now (more than 1 means re-entry).
    inflight: AtomicU32,
}

pub struct FrameStats {
    entered: AtomicU64,
    overlapped: AtomicU64,
    recursive: AtomicU64,
    in_flight: AtomicU32,
    high_water: AtomicU32,
    migrations: AtomicU64,
    last_tid: AtomicU32,
    /// Entries that gave way to another entry (the caller reports them with `note_lost`).
    lost: AtomicU64,
    unlisted: AtomicU64,
    /// Time from the end of one entry to the start of the next (only entries that did not overlap).
    pub gap: Histogram,
    /// Time spent inside an entry.
    pub busy: Histogram,
    last_exit_ns: AtomicU64,
    slots: [Slot; MAX_THREADS],
}

/// What one entry learned when it was recorded.
#[derive(Debug, PartialEq, Eq)]
pub struct Entry {
    /// 1-based number of this entry over all threads.
    pub seq: u64,
    /// The first entry ever seen from this thread.
    pub first_on_thread: bool,
    /// The previous entry came from this other thread.
    pub migrated_from: Option<u32>,
    /// Another thread's entry was still in flight when this one began.
    pub overlapped_with: Option<u32>,
    /// This thread's own earlier entry was still in flight (the hook was re-entered).
    pub recursive: bool,
    /// The thread's slot; pass it to `exit`. `None` for a thread beyond `MAX_THREADS`.
    pub slot: Option<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub entered: u64,
    pub overlapped: u64,
    pub recursive: u64,
    /// Entries that found the work already being done and returned at once.
    pub lost: u64,
    pub high_water: u32,
    pub migrations: u64,
    pub unlisted: u64,
    /// `(thread id, entries)` in the order the threads were first seen.
    pub threads: Vec<(u32, u64)>,
}

impl FrameStats {
    pub const fn new() -> FrameStats {
        const SLOT: Slot = Slot {
            tid: AtomicU32::new(0),
            count: AtomicU64::new(0),
            inflight: AtomicU32::new(0),
        };
        FrameStats {
            entered: AtomicU64::new(0),
            overlapped: AtomicU64::new(0),
            recursive: AtomicU64::new(0),
            in_flight: AtomicU32::new(0),
            high_water: AtomicU32::new(0),
            migrations: AtomicU64::new(0),
            last_tid: AtomicU32::new(0),
            lost: AtomicU64::new(0),
            unlisted: AtomicU64::new(0),
            gap: Histogram::new(),
            busy: Histogram::new(),
            last_exit_ns: AtomicU64::new(0),
            slots: [SLOT; MAX_THREADS],
        }
    }

    /// Records the start of an entry from thread `tid` (never 0). Pair every call with `exit(entry.slot)`.
    ///
    /// Overlap is judged from per-thread in-flight counts, not from "who entered last": another thread
    /// has an entry in flight at the moment this one counts itself in. Two entries beginning at the same
    /// instant each see the other, so both report an overlap.
    pub fn enter(&self, tid: u32) -> Entry {
        debug_assert!(tid != 0);
        let seq = self.entered.fetch_add(1, SeqCst) + 1;
        let now = self.in_flight.fetch_add(1, SeqCst) + 1;
        self.high_water.fetch_max(now, SeqCst);
        let previous = self.last_tid.swap(tid, SeqCst);
        let migrated_from = (previous != 0 && previous != tid).then_some(previous);
        if migrated_from.is_some() {
            self.migrations.fetch_add(1, SeqCst);
        }
        let mut first_on_thread = false;
        let mut slot = None;
        for (i, s) in self.slots.iter().enumerate() {
            let cur = s.tid.load(SeqCst);
            let mine = if cur == tid {
                true
            } else if cur == 0 {
                match s.tid.compare_exchange(0, tid, SeqCst, SeqCst) {
                    Ok(_) => {
                        first_on_thread = true;
                        true
                    }
                    Err(won) => won == tid,
                }
            } else {
                false
            };
            if mine {
                s.count.fetch_add(1, SeqCst);
                slot = Some(i);
                break;
            }
        }
        let (overlapped_with, recursive) = match slot {
            Some(i) => {
                let own_before = self.slots[i].inflight.fetch_add(1, SeqCst);
                let other = self
                    .slots
                    .iter()
                    .enumerate()
                    .find(|(j, s)| *j != i && s.inflight.load(SeqCst) > 0)
                    .map(|(_, s)| s.tid.load(SeqCst));
                (other, own_before > 0)
            }
            None => {
                self.unlisted.fetch_add(1, SeqCst);
                // Beyond the table: only the total tells (some other entry was in flight).
                (if now > 1 { Some(0) } else { None }, false)
            }
        };
        if overlapped_with.is_some() {
            self.overlapped.fetch_add(1, SeqCst);
        }
        if recursive {
            self.recursive.fetch_add(1, SeqCst);
        }
        Entry { seq, first_on_thread, migrated_from, overlapped_with, recursive, slot }
    }

    /// Records the end of an entry; `slot` is `Entry::slot`.
    pub fn exit(&self, slot: Option<usize>) {
        if let Some(i) = slot {
            self.slots[i].inflight.fetch_sub(1, SeqCst);
        }
        self.in_flight.fetch_sub(1, SeqCst);
    }

    /// `enter` plus the gap since the previous entry ended, measured on the caller's clock (`now_ns`,
    /// any monotonic nanosecond count). Only an entry that overlaps nobody records a gap.
    pub fn enter_at(&self, tid: u32, now_ns: u64) -> Entry {
        let e = self.enter(tid);
        let last = self.last_exit_ns.load(SeqCst);
        if e.overlapped_with.is_none() && !e.recursive && last > 0 {
            self.gap.record_ns(now_ns.saturating_sub(last));
        }
        e
    }

    /// `exit` plus the time the entry took.
    pub fn exit_at(&self, slot: Option<usize>, started_ns: u64, now_ns: u64) {
        self.busy.record_ns(now_ns.saturating_sub(started_ns));
        self.last_exit_ns.fetch_max(now_ns.max(1), SeqCst);
        self.exit(slot);
    }

    /// Counts an entry that returned at once because another was doing the work.
    pub fn note_lost(&self) {
        self.lost.fetch_add(1, SeqCst);
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            entered: self.entered.load(SeqCst),
            overlapped: self.overlapped.load(SeqCst),
            recursive: self.recursive.load(SeqCst),
            lost: self.lost.load(SeqCst),
            high_water: self.high_water.load(SeqCst),
            migrations: self.migrations.load(SeqCst),
            unlisted: self.unlisted.load(SeqCst),
            threads: self.slots.iter().filter(|s| s.tid.load(SeqCst) != 0).map(|s| (s.tid.load(SeqCst), s.count.load(SeqCst))).collect(),
        }
    }
}

impl Default for FrameStats {
    fn default() -> Self {
        FrameStats::new()
    }
}

impl Snapshot {
    /// One log line.
    pub fn line(&self) -> String {
        let threads: Vec<String> = self.threads.iter().map(|(t, c)| format!("{t}:{c}")).collect();
        format!(
            "{} entries, {} overlapped (another thread inside), {} re-entered, {} gave way to a running entry, in-flight high water {}, {} thread changes between entries, threads [{}]{}",
            self.entered,
            self.overlapped,
            self.recursive,
            self.lost,
            self.high_water,
            self.migrations,
            threads.join(" "),
            if self.unlisted > 0 { format!(" (+{} entries from unlisted threads)", self.unlisted) } else { String::new() }
        )
    }
}

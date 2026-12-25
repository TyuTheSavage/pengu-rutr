use std::sync::atomic::{AtomicU64, Ordering};

use pengvin_probe::Mutex;

const SPANS_MAX: usize = 1024;

pub(super) enum Owing {
    Spans(Vec<(u64, u64)>),
    Whole,
}

impl Owing {
    fn add(&mut self, mut start: u64, mut end: u64) {
        let Self::Spans(spans) = self else { return };
        let lo = spans.partition_point(|&(_, e)| e < start);
        let hi = spans.partition_point(|&(s, _)| s <= end);
        if lo < hi {
            start = start.min(spans[lo].0);
            end = end.max(spans[hi - 1].1);
        }
        spans.splice(lo..hi, [(start, end)]);
        if spans.len() > SPANS_MAX {
            *self = Self::Whole;
        }
    }
}

pub(super) struct Owed {
    raised: AtomicU64,
    settled: AtomicU64,
    ledger: Mutex<Option<Owing>>,
}

impl Owed {
    pub(super) fn new() -> Self {
        Self {
            raised: AtomicU64::new(0),
            settled: AtomicU64::new(0),
            ledger: Mutex::new(None),
        }
    }

    fn raise(&self, f: impl FnOnce(&mut Owing)) {
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        f(ledger.get_or_insert_with(|| Owing::Spans(Vec::new())));
        self.raised.fetch_add(1, Ordering::Release);
    }

    pub(super) fn span(&self, start: u64, end: u64) {
        if start < end {
            self.raise(|ledger| ledger.add(start, end));
        }
    }

    pub(super) fn whole(&self) {
        self.again(Owing::Whole);
    }

    pub(super) fn again(&self, owing: Owing) {
        self.raise(|ledger| match owing {
            Owing::Whole => *ledger = Owing::Whole,
            Owing::Spans(spans) => spans.into_iter().for_each(|(s, e)| ledger.add(s, e)),
        });
    }

    pub(super) fn settled(&self) -> bool {
        self.settled.load(Ordering::Acquire) == self.raised.load(Ordering::Acquire)
    }

    pub(super) fn take(&self) -> (u64, Option<Owing>) {
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        let through = self.raised.load(Ordering::Acquire);
        (through, ledger.take())
    }

    pub(super) fn settle(&self, through: u64) {
        self.settled.fetch_max(through, Ordering::Release);
    }
}

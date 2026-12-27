//! An entry says what an address range shows the card; later entries cut earlier overlapping ones, and all reach the driver as one `bind` that applies all or none.

use std::any::Any;
use std::collections::BTreeMap;
use pengvin_probe::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const STRIPE_SHIFT: u32 = 25; // 32 MiB per stripe, matching RADV VA stripes.

fn stripe_mask(at: u64, end: u64) -> u64 {
    if end <= at {
        return 0;
    }
    let first = at >> STRIPE_SHIFT;
    let last = (end - 1) >> STRIPE_SHIFT;
    if last.saturating_sub(first) >= 63 {
        return u64::MAX;
    }
    let lo = (first & 63) as u32;
    let hi = (last & 63) as u32;
    if lo <= hi {
        let n = hi - lo + 1;
        if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << lo }
    } else {
        let low_bits = if hi + 1 == 64 { u64::MAX } else { (1u64 << (hi + 1)) - 1 };
        let high_bits = u64::MAX << lo;
        low_bits | high_bits
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shadow {
    Follows,
    Zero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Name {
    Pool(u64),
    Memory(u64),
    Plain(u64),
}

impl Name {
    pub(crate) fn id(self) -> u64 {
        match self {
            Self::Pool(id) | Self::Memory(id) | Self::Plain(id) => id,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Nothing,
    Pages {
        name: Name,
        offset: u64,
        shadow: Shadow,
    },
}

impl Source {
    fn skip(self, by: u64) -> Self {
        match self {
            Source::Nothing => Source::Nothing,
            Source::Pages {
                name,
                offset,
                shadow,
            } => Source::Pages {
                name,
                offset: offset + by,
                shadow,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bind {
    pub at: u64,
    pub len: u64,
    pub source: Source,
}

impl Bind {
    pub(crate) fn end(&self) -> u64 {
        self.at + self.len
    }

    fn joins(&self, next: &Bind) -> bool {
        self.end() == next.at && self.source.skip(self.len) == next.source
    }
}

/// `VK_ERROR_DEVICE_LOST`.
const DEVICE_LOST: i32 = -4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindFailed {
    pub entry: Bind,
    pub result: i32,
}

impl BindFailed {
    pub(crate) fn lost(&self) -> bool {
        self.result == DEVICE_LOST
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    Next,
    List(u64),
    /// A synchronous bind whose addresses are not yet published to unrelated queue-point
    /// submissions (such as a fresh `own_leaving` image block or a `keep_cpu` redirect).
    /// Overlapping ranges still serialize and overlapping flushes still wait on it.
    Private(u64),
    Later,
}

impl Order {
    pub(crate) fn at_queue_point(self) -> bool {
        !matches!(self, Self::Private(_) | Self::Later)
    }
}

#[derive(Clone, Copy, Debug)]
struct Waiting {
    end: u64,
    source: Source,
    order: Order,
}

#[derive(Default)]
struct Entries(BTreeMap<u64, Waiting>);

impl Entries {
    fn put(&mut self, bind: Bind, order: Order) {
        self.cut(bind.at, bind.end());
        self.0.insert(
            bind.at,
            Waiting {
                end: bind.end(),
                source: bind.source,
                order,
            },
        );
    }

    fn put_under(&mut self, bind: Bind, order: Order) {
        let mut at = bind.at;
        let mut gaps = Vec::new();
        let before = self
            .0
            .range(..at)
            .next_back()
            .map(|(_, w)| w.end)
            .filter(|&end| end > at);
        if let Some(end) = before {
            at = end.min(bind.end());
        }
        for (&start, waiting) in self.0.range(at..bind.end()) {
            if start > at {
                gaps.push((at, start));
            }
            at = at.max(waiting.end);
        }
        if at < bind.end() {
            gaps.push((at, bind.end()));
        }
        for (from, to) in gaps {
            let source = bind.source.skip(from - bind.at);
            self.0.insert(
                from,
                Waiting {
                    end: to,
                    source,
                    order,
                },
            );
        }
    }

    fn cut(&mut self, at: u64, end: u64) {
        if let Some((&start, waiting)) = self.0.range_mut(..at).next_back()
            && waiting.end > at
        {
            let old_end = std::mem::replace(&mut waiting.end, at);
            if old_end > end {
                let tail = Waiting {
                    end: old_end,
                    source: waiting.source.skip(end - start),
                    order: waiting.order,
                };
                self.0.insert(end, tail);
            }
        }
        let inside: Vec<u64> = self.0.range(at..end).map(|(&start, _)| start).collect();
        for start in inside {
            let waiting = self.0.remove(&start).expect("an entry found a moment ago");
            if waiting.end > end {
                let tail = Waiting {
                    end: waiting.end,
                    source: waiting.source.skip(end - start),
                    order: waiting.order,
                };
                self.0.insert(end, tail);
            }
        }
    }

    fn take(&mut self, at: u64, end: u64, which: impl Fn(Order) -> bool) -> Vec<(Bind, Order)> {
        let taken: Vec<(Bind, Order)> = self.over(at, end).filter(|&(_, order)| which(order)).collect();
        for (bind, _) in &taken {
            self.0.remove(&bind.at);
        }
        taken
    }

    fn over(&self, at: u64, end: u64) -> impl Iterator<Item = (Bind, Order)> + '_ {
        let first = self.0.range(..at).next_back().filter(|(_, w)| w.end > at);
        first
            .into_iter()
            .chain(self.0.range(at..end))
            .map(|(&start, w)| {
                (
                    Bind {
                        at: start,
                        len: w.end - start,
                        source: w.source,
                    },
                    w.order,
                )
            })
    }

    fn need(&mut self, at: u64, end: u64) -> bool {
        let later: Vec<u64> = self
            .over(at, end)
            .filter(|&(_, order)| order == Order::Later)
            .map(|(bind, _)| bind.at)
            .collect();
        for start in &later {
            self.0.get_mut(start).expect("an entry found a moment ago").order = Order::Next;
        }
        !later.is_empty()
    }

    fn has(&self, order: Order) -> bool {
        self.0.values().any(|w| w.order == order)
    }
}

fn joined(binds: impl IntoIterator<Item = Bind>) -> Vec<Bind> {
    let mut out: Vec<Bind> = Vec::new();
    for bind in binds {
        match out.last_mut() {
            Some(last) if last.joins(&bind) => last.len += bind.len,
            _ => out.push(bind),
        }
    }
    out
}

struct Active {
    id: u64,
    taken: Vec<(Bind, Order)>,
}

#[derive(Default)]
struct Queue {
    entries: Entries,
    in_flight: Vec<Active>,
    kept: Vec<(Order, Box<dyn Any + Send>)>,
    next_flight: u64,
    waiters: usize,
}

impl Queue {
    fn in_flight_has(&self, order: Order) -> bool {
        self.in_flight
            .iter()
            .any(|flight| flight.taken.iter().any(|&(_, o)| o == order))
    }

    fn conflicts(&self, at: u64, end: u64, which: &impl Fn(Order) -> bool) -> bool {
        if self.in_flight.is_empty() {
            return false;
        }
        // Visibility conflict: an in-flight entry already matches this flush's range and filter,
        // so the caller must not return before that bind has landed in the driver.
        let matching_flight = self.in_flight.iter().any(|flight| {
            flight
                .taken
                .iter()
                .any(|&(b, order)| b.at < end && b.end() > at && which(order))
        });
        if matching_flight {
            return true;
        }
        // Ordering conflict: a queued entry we would bind now overlaps an older in-flight bind,
        // so it must wait rather than overtake the older bind in the driver.
        self.entries
            .over(at, end)
            .filter(|&(_, order)| which(order))
            .any(|(cand, _)| {
                self.in_flight.iter().any(|flight| {
                    flight
                        .taken
                        .iter()
                        .any(|&(b, _)| b.at < cand.end() && b.end() > cand.at)
                })
            })
    }
}

/// The card's part of a range is decided under one lock: `applied` runs under the same lock the entries leave under.
pub(crate) struct Pending {
    queue: Mutex<Option<Queue>>,
    waiting: AtomicUsize,
    public_waiting: AtomicUsize,
    busy_stripes: AtomicU64,
    done: Condvar,
    #[cfg(test)]
    contended: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

impl Pending {
    pub(crate) const fn new() -> Self {
        Self {
            queue: Mutex::new(None),
            waiting: AtomicUsize::new(0),
            public_waiting: AtomicUsize::new(0),
            busy_stripes: AtomicU64::new(0),
            done: Condvar::new(),
            #[cfg(test)]
            contended: Mutex::new(None),
        }
    }

    fn queue(&self) -> pengvin_probe::MutexGuard<'_, Option<Queue>> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn count(&self, queue: &Queue) {
        let in_flight: usize = queue.in_flight.iter().map(|flight| flight.taken.len()).sum();
        let n = queue.entries.0.len() + in_flight + queue.kept.len();
        let mut public = queue.kept.iter().filter(|(order, _)| order.at_queue_point()).count();
        let mut stripes = 0u64;
        for (&at, waiting) in &queue.entries.0 {
            if waiting.order.at_queue_point() {
                public += 1;
            }
            stripes |= stripe_mask(at, waiting.end);
        }
        for flight in &queue.in_flight {
            for &(bind, order) in &flight.taken {
                if order.at_queue_point() {
                    public += 1;
                }
                stripes |= stripe_mask(bind.at, bind.end());
            }
        }
        self.busy_stripes.store(stripes, Ordering::Release);
        self.waiting.store(n, Ordering::Release);
        self.public_waiting.store(public, Ordering::Release);
    }

    pub(crate) fn stage(&self, bind: Bind, order: Order, kept: Option<Box<dyn Any + Send>>) {
        let mut queue = self.queue();
        let queue = queue.get_or_insert_with(Queue::default);
        if bind.len != 0 {
            queue.entries.put(bind, order);
        }
        if let Some(kept) = kept {
            queue.kept.push((order, kept));
        }
        self.count(queue);
    }

    pub(crate) fn keep(&self, order: Order, things: Box<dyn Any + Send>) {
        self.stage(
            Bind {
                at: 0,
                len: 0,
                source: Source::Nothing,
            },
            order,
            Some(things),
        );
    }

    pub(crate) fn stage_later(&self, bind: Bind, most: usize) {
        let mut queue = self.queue();
        let queue = queue.get_or_insert_with(Queue::default);
        let replaces = queue.entries.over(bind.at, bind.end()).next().is_some();
        let later = queue.entries.0.values().filter(|w| w.order == Order::Later).count();
        let order = if replaces || later >= most { Order::Next } else { Order::Later };
        queue.entries.put(bind, order);
        self.count(queue);
    }

    pub(crate) fn waits_later(&self, at: u64, end: u64) -> bool {
        if (self.busy_stripes.load(Ordering::Acquire) & stripe_mask(at, end)) == 0 {
            return false;
        }
        self.queue()
            .as_ref()
            .is_some_and(|queue| queue.entries.over(at, end).any(|(_, order)| order == Order::Later))
    }

    pub(crate) fn first_later(&self) -> Option<(u64, u64)> {
        if !self.busy() {
            return None;
        }
        self.queue()
            .as_ref()?
            .entries
            .0
            .iter()
            .find(|(_, w)| w.order == Order::Later)
            .map(|(&at, w)| (at, w.end))
    }

    pub(crate) fn needed(&self, at: u64, end: u64) {
        if (self.busy_stripes.load(Ordering::Acquire) & stripe_mask(at, end)) == 0 {
            return;
        }
        if let Some(queue) = self.queue().as_mut()
            && queue.entries.need(at, end)
        {
            self.count(queue);
        }
    }

    pub(crate) fn requeue(&self, from: Order, to: Order) {
        let mut queue = self.queue();
        let Some(queue) = queue.as_mut() else {
            return;
        };
        for waiting in queue.entries.0.values_mut().filter(|w| w.order == from) {
            waiting.order = to;
        }
        for flight in &mut queue.in_flight {
            for (_, order) in flight.taken.iter_mut().filter(|(_, order)| *order == from) {
                *order = to;
            }
        }
        for (order, _) in queue.kept.iter_mut().filter(|(order, _)| *order == from) {
            *order = to;
        }
        self.count(queue);
    }

    /// The ranges to bind apart for what waits over a range or is being bound there: entries that meet in a card page
    /// of `page` bytes are one, and those that show nothing are first.
    pub(crate) fn apart(&self, over: Option<(u64, u64)>, page: u64, which: impl Fn(Order) -> bool) -> Vec<(u64, u64)> {
        let (at, end) = over.unwrap_or((0, u64::MAX));
        let queue = self.queue();
        let mut waiting: Vec<Bind> = queue
            .iter()
            .flat_map(|queue| {
                let flying = queue.in_flight.iter().flat_map(|flight| flight.taken.iter().copied());
                queue.entries.over(at, end).chain(flying.filter(move |(bind, _)| bind.at < end && bind.end() > at))
            })
            .filter(|&(_, order)| which(order))
            .map(|(bind, _)| bind)
            .collect();
        waiting.sort_by_key(|bind| bind.at);
        let mut ranges: Vec<(u64, u64, bool)> = Vec::new();
        for bind in waiting {
            let shows = bind.source != Source::Nothing;
            match ranges.last_mut() {
                Some((_, end, any)) if bind.at / page <= (*end - 1) / page => {
                    *end = bind.end().max(*end);
                    *any |= shows;
                }
                _ => ranges.push((bind.at, bind.end(), shows)),
            }
        }
        ranges.sort_by_key(|&(_, _, shows)| shows);
        ranges.into_iter().map(|(at, end, _)| (at, end)).collect()
    }

    pub(crate) fn busy(&self) -> bool {
        self.waiting.load(Ordering::Acquire) != 0
    }

    pub(crate) fn public_len(&self) -> usize {
        self.public_waiting.load(Ordering::Acquire)
    }

    pub(crate) fn public_busy(&self) -> bool {
        self.public_waiting.load(Ordering::Acquire) != 0
    }

    pub(crate) fn will_show(&self, at: u64, end: u64, bound: impl Fn(u64, u64) -> bool) -> bool {
        if (self.busy_stripes.load(Ordering::Acquire) & stripe_mask(at, end)) == 0 {
            return bound(at, end);
        }
        let mut queue = self.queue();
        let Some(queue) = queue.as_mut() else {
            return bound(at, end);
        };
        if queue.entries.need(at, end) {
            self.count(queue);
        }
        let flying = queue
            .in_flight
            .iter()
            .flat_map(|flight| flight.taken.iter().copied())
            .filter(|(b, _)| b.at < end && b.end() > at);
        let over: Vec<(Bind, Order)> = queue.entries.over(at, end).chain(flying).collect();
        let mut gaps = vec![(at, end)];
        for (bind, _) in over {
            let mut left = Vec::new();
            for (a, b) in gaps {
                if bind.end() <= a || bind.at >= b {
                    left.push((a, b));
                    continue;
                }
                if bind.source == Source::Nothing {
                    return false;
                }
                if a < bind.at {
                    left.push((a, bind.at));
                }
                if bind.end() < b {
                    left.push((bind.end(), b));
                }
            }
            gaps = left;
        }
        gaps.into_iter().all(|(a, b)| bound(a, b))
    }

    pub(crate) fn flush(
        &self,
        over: Option<(u64, u64)>,
        which: impl Fn(Order) -> bool,
        bind: impl FnOnce(&[Bind]) -> Result<(), (usize, i32)>,
        applied: impl FnOnce(&[Bind]),
    ) -> Result<usize, BindFailed> {
        if !self.busy() {
            return Ok(0);
        }
        let (at, end) = over.unwrap_or((0, u64::MAX));
        let (flight_id, batch) = {
            let mut guard = self.queue();
            loop {
                let Some(queue) = guard.as_mut() else {
                    return Ok(0);
                };
                if queue.conflicts(at, end, &which) {
                    #[cfg(test)]
                    if let Some(tell) = self.contended.lock().unwrap().take() {
                        let _ = tell.send(());
                    }
                    queue.waiters += 1;
                    guard = self.done.wait(guard).unwrap_or_else(|e| e.into_inner());
                    if let Some(queue) = guard.as_mut() {
                        queue.waiters -= 1;
                    }
                    continue;
                }
                let taken = queue.entries.take(at, end, &which);
                if taken.is_empty() {
                    let (gone, stay): (Vec<_>, Vec<_>) = std::mem::take(&mut queue.kept)
                        .into_iter()
                        .partition(|&(order, _)| {
                            which(order) && !queue.entries.has(order) && !queue.in_flight_has(order)
                        });
                    queue.kept = stay;
                    self.count(queue);
                    drop(guard);
                    // After the lock: dropping a pool may ask whether entries wait.
                    drop(gone);
                    return Ok(0);
                }
                let batch = joined(taken.iter().map(|&(bind, _)| bind));
                let flight_id = queue.next_flight;
                queue.next_flight += 1;
                queue.in_flight.push(Active {
                    id: flight_id,
                    taken,
                });
                self.count(queue);
                break (flight_id, batch);
            }
        };
        let done = bind(&batch);
        let (gone, notify) = {
            let mut guard = self.queue();
            let queue = guard.get_or_insert_with(Queue::default);
            let active = queue
                .in_flight
                .iter()
                .position(|flight| flight.id == flight_id)
                .map(|index| queue.in_flight.swap_remove(index));
            let mut gone = Vec::new();
            match done {
                Ok(()) => {
                    applied(&batch);
                    let (go, stay): (Vec<_>, Vec<_>) = std::mem::take(&mut queue.kept)
                        .into_iter()
                        .partition(|&(order, _)| {
                            which(order) && !queue.entries.has(order) && !queue.in_flight_has(order)
                        });
                    queue.kept = stay;
                    gone = go;
                }
                Err(_) => {
                    if let Some(flight) = active {
                        for (bind, order) in flight.taken {
                            queue.entries.put_under(bind, order);
                        }
                    }
                }
            }
            self.count(queue);
            (gone, queue.waiters > 0)
        };
        if notify {
            self.done.notify_all();
        }
        // After the locks: dropping a pool may ask whether entries wait.
        drop(gone);
        match done {
            Ok(()) => Ok(batch.len()),
            Err((index, result)) => {
                let entry = batch.get(index).copied().unwrap_or(batch[0]);
                Err(BindFailed { entry, result })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const P: u64 = 0x1_0000;

    fn pages(pages: u64, at: u64, len: u64, offset: u64) -> Bind {
        Bind {
            at,
            len,
            source: Source::Pages {
                name: Name::Pool(pages),
                offset,
                shadow: Shadow::Follows,
            },
        }
    }

    fn nothing(at: u64, len: u64) -> Bind {
        Bind {
            at,
            len,
            source: Source::Nothing,
        }
    }

    fn flush_all(pending: &Pending) -> Vec<Bind> {
        let mut seen = Vec::new();
        pending
            .flush(
                None,
                |order| order == Order::Next,
                |batch| {
                    seen.extend_from_slice(batch);
                    Ok(())
                },
                |_| {},
            )
            .expect("the driver takes the batch");
        seen
    }

    #[test]
    fn the_batch_shows_each_page_what_its_last_entry_said() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..200 {
            let pending = Pending::new();
            let mut model: [Option<Source>; 64] = [None; 64];
            for _ in 0..12 {
                let at = next(64);
                let len = 1 + next(64 - at);
                let bind = if next(3) == 0 {
                    nothing(at * P, len * P)
                } else {
                    pages(1 + next(3), at * P, len * P, next(16) * P)
                };
                pending.stage(bind, Order::Next, None);
                for page in at..at + len {
                    model[page as usize] = Some(bind.source.skip((page - at) * P));
                }
            }
            let mut seen: [Option<Source>; 64] = [None; 64];
            let batch = flush_all(&pending);
            for pair in batch.windows(2) {
                assert!(pair[0].end() <= pair[1].at, "entries overlap: {pair:?}");
            }
            for bind in batch {
                for page in bind.at / P..bind.end() / P {
                    seen[page as usize] = Some(bind.source.skip(page * P - bind.at));
                }
            }
            assert_eq!(seen, model);
        }
    }

    #[test]
    fn a_reach_binds_what_waits_over_its_range_and_only_that() {
        let pending = Pending::new();
        pending.stage(pages(1, 0, P, 0), Order::Next, None);
        pending.stage(pages(1, 8 * P, P, P), Order::Next, None);
        let mut batch = Vec::new();
        let mut applied = Vec::new();
        let bound = pending.flush(
            Some((0, P)),
            |order| order == Order::Next,
            |b| {
                batch.extend_from_slice(b);
                Ok(())
            },
            |b| applied.extend_from_slice(b),
        );
        assert_eq!(bound, Ok(1));
        assert_eq!(batch, vec![pages(1, 0, P, 0)]);
        assert_eq!(applied, batch);
        assert!(
            pending.busy(),
            "the entry at 8 pages still waits for the next queue point"
        );
        assert_eq!(flush_all(&pending), vec![pages(1, 8 * P, P, P)]);
    }

    #[test]
    fn a_second_flush_waits_for_the_bind_in_flight_and_binds_nothing_again() {
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        let pending = Pending::new();
        let pool = Arc::new(());
        pending.stage(pages(1, 0, P, 0), Order::Next, Some(Box::new(Arc::clone(&pool))));
        let bound = AtomicBool::new(false);
        let gate = Mutex::new(());
        let (entered, in_bind) = mpsc::channel();
        let (waiting_or_done, second_arrived) = mpsc::channel();
        std::thread::scope(|scope| {
            let held = gate.lock().unwrap();
            let first = scope.spawn(|| {
                pending.flush(
                    None,
                    |_| true,
                    |_| {
                        entered.send(()).unwrap();
                        drop(gate.lock());
                        assert_eq!(Arc::strong_count(&pool), 2, "kept while the driver is told");
                        bound.store(true, Ordering::SeqCst);
                        Ok(())
                    },
                    |_| {},
                )
            });
            in_bind.recv().unwrap();
            assert!(pending.busy(), "an entry being bound still counts as waiting");
            *pending.contended.lock().unwrap() = Some(waiting_or_done.clone());
            let second = scope.spawn(|| {
                let again = pending.flush(
                    None,
                    |_| true,
                    |_| panic!("the entry is bound once"),
                    |_| {},
                );
                let after_first = bound.load(Ordering::SeqCst);
                let _ = waiting_or_done.send(());
                assert!(after_first, "answered while the first bind was in flight");
                again
            });
            second_arrived.recv().unwrap();
            drop(held);
            assert_eq!(first.join().unwrap(), Ok(1));
            assert_eq!(second.join().unwrap(), Ok(0));
        });
        assert_eq!(Arc::strong_count(&pool), 1);
        assert!(!pending.busy());
    }

    struct ReleaseOnDrop(Option<std::sync::mpsc::Sender<()>>);

    impl ReleaseOnDrop {
        fn release(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.release();
        }
    }

    const TEST_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

    #[test]
    fn an_overlapping_flush_waits_for_an_earlier_in_flight_bind_across_orders() {
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;

        struct ClearContended<'a>(&'a Pending);
        impl Drop for ClearContended<'_> {
            fn drop(&mut self) {
                let _ = self.0.contended.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
        }

        let pending = Pending::new();
        pending.stage(pages(1, 0, 2 * P, 0), Order::Private(1), None);
        let first_done = AtomicBool::new(false);
        let worker_timed_out = AtomicBool::new(false);
        let (in_first, first_entered) = mpsc::channel();
        let (release_first, first_go) = mpsc::channel();
        let (waiting, second_waiting) = mpsc::channel();
        std::thread::scope(|scope| {
            let pending = &pending;
            let first_done = &first_done;
            let worker_timed_out = &worker_timed_out;
            let mut release_first = ReleaseOnDrop(Some(release_first));
            let first = scope.spawn(move || {
                pending.flush(
                    None,
                    |o| o == Order::Private(1),
                    |_| {
                        let _ = in_first.send(());
                        if first_go.recv_timeout(TEST_WAIT).is_err() {
                            worker_timed_out.store(true, Ordering::Release);
                        }
                        first_done.store(true, Ordering::SeqCst);
                        Ok(())
                    },
                    |_| {},
                )
            });
            first_entered
                .recv_timeout(TEST_WAIT)
                .expect("first bind never entered driver callback");
            pending.stage(pages(2, P, 2 * P, 0), Order::Next, None);
            *pending.contended.lock().unwrap() = Some(waiting);
            let second = scope.spawn(|| {
                let _clear = ClearContended(pending);
                pending.flush(
                    None,
                    Order::at_queue_point,
                    |batch| {
                        assert!(
                            first_done.load(Ordering::SeqCst),
                            "overlapping bind must not overtake in-flight bind"
                        );
                        assert_eq!(batch, [pages(2, P, 2 * P, 0)]);
                        Ok(())
                    },
                    |_| {},
                )
            });
            let waited = second_waiting.recv_timeout(TEST_WAIT);
            release_first.release();
            let first_res = first.join();
            let second_res = second.join();
            assert!(
                waited.is_ok(),
                "second flush did not block on overlapping in-flight bind: {waited:?} (second={second_res:?})"
            );
            assert_eq!(first_res.unwrap(), Ok(1));
            assert_eq!(second_res.unwrap(), Ok(1));
        });
        assert!(
            !worker_timed_out.load(Ordering::Acquire),
            "first bind timed out waiting for release"
        );
        assert!(!pending.busy());
    }
}

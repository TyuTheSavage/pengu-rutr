use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Weak};
use pengvin_probe::Mutex;

use super::{Premise, Premises, locked};

pub(super) struct Memory {
    pub(super) at: *mut u8,
    len: usize,
    cap: usize,
    shelf: Weak<Shelf>,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read once out of
// its `Arc`, when no request holds it and requests that did not fail have
// covered every byte ([`Buffers::ended`]): what no request wrote is never read.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

impl Memory {
    /// # Safety
    /// No request writes them: `self` is out of its `Arc`, so no [`Hold`]
    /// names it. Requests have written every byte: the memory is not zeroed
    /// when taken.
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `taken`'s allocation, live while `self` is; the caller's
        // word that nothing writes it and every byte was written.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let raw = Raw {
            at: self.at,
            len: self.len,
            cap: self.cap,
        };
        match self.shelf.upgrade() {
            Some(shelf) => {
                shelf.read_bytes.fetch_sub(self.len as u64, Relaxed);
                shelf.bury(raw)
            }
            None => drop(raw),
        }
    }
}

struct Raw {
    at: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: plain heap memory no one writes or reads any more, only freed.
unsafe impl Send for Raw {}

impl Drop for Raw {
    fn drop(&mut self) {
        super::spare::give(self.at, self.cap);
    }
}

pub(super) const KEPT: usize = 1024;
pub(super) const KEPT_BYTES: usize = 64 << 20;

pub(super) const GONE_RANGES: usize = 4096;

#[derive(Default)]
pub(super) struct Gone {
    at: BTreeMap<usize, usize>,
}

impl Gone {
    pub(super) fn add(&mut self, start: usize, len: usize) {
        let end = start.saturating_add(len);
        cover(&mut self.at, start, end);
        if self.at.len() <= GONE_RANGES {
            return;
        }
        let (&s, &e) = self.at.range(..=start).next_back().expect("just added");
        let before = self.at.range(..s).next_back().map(|(&a, &b)| (a, b));
        let after = self.at.range(e..).next().map(|(&a, &b)| (a, b));
        let (from, to) = match (before, after) {
            (Some(b), Some(a)) if s - b.1 <= a.0 - e => (b.0, e),
            (Some(_), Some(a)) => (s, a.1),
            (Some(b), None) => (b.0, e),
            (None, Some(a)) => (s, a.1),
            (None, None) => return,
        };
        cover(&mut self.at, from, to);
    }

    pub(super) fn meets(&self, at: usize, end: usize) -> bool {
        self.at
            .range(..end)
            .next_back()
            .is_some_and(|(_, &e)| e > at)
    }

    pub(super) fn len(&self) -> usize {
        self.at.len()
    }
}

#[derive(Default)]
struct Graves {
    at: BTreeMap<usize, Grave>,
    kept: VecDeque<usize>,
    bytes: usize,
    gone: Gone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Past {
    No,
    Grave,
    Gone,
}

struct Grave {
    len: usize,
    raw: Option<Raw>,
}

pub struct Hold {
    pub(super) shelf: Arc<Shelf>,
    pub(super) memory: Option<Arc<Memory>>,
    pub(super) from: usize,
    pub(super) len: usize,
    /// When the reading worker stamped this buffer complete (instrumentation).
    run_end: Option<std::time::Instant>,
}

impl Hold {
    pub fn at(&self) -> *mut u8 {
        self.memory
            .as_ref()
            .map_or(std::ptr::null_mut(), |m| m.at.wrapping_add(self.from))
    }

    pub fn stamp_run_end(&mut self) {
        self.run_end = Some(std::time::Instant::now());
    }

    pub fn run_end(&self) -> Option<std::time::Instant> {
        self.run_end
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        if let Some(memory) = self.memory.take() {
            self.shelf.unrun(memory, self.from, self.len);
        }
    }
}

pub enum Destination {
    Title,
    Buffer(Hold),
    Refused,
}

pub(super) const BUFFER_SHARDS: usize = 64;

pub(super) fn buffer_shard_of(start: usize) -> usize {
    ((start >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as usize) >> (usize::BITS - 6))
        & (BUFFER_SHARDS - 1)
}

#[inline]
fn span_excludes(min: usize, max: usize, at: usize, len: usize) -> bool {
    if min >= max {
        return true;
    }
    let end = at.saturating_add(len);
    (len > 0 && end <= min) || (len == 0 && at < min) || at >= max
}

#[repr(align(64))]
pub(super) struct BufferShard {
    count: AtomicUsize,
    min_addr: AtomicUsize,
    max_end: AtomicUsize,
    pub(super) buffers: Mutex<Buffers>,
}

impl BufferShard {
    fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            min_addr: AtomicUsize::new(usize::MAX),
            max_end: AtomicUsize::new(0),
            buffers: Mutex::new(Buffers::default()),
        }
    }

    fn outside_span(&self, at: usize, len: usize) -> bool {
        if self.count.load(Acquire) == 0 {
            return true;
        }
        span_excludes(
            self.min_addr.load(Acquire),
            self.max_end.load(Acquire),
            at,
            len,
        )
    }
}

pub(super) enum Refusal {
    Released,
    Complete,
    Outside,
}

#[derive(Default)]
pub(super) struct Buffers {
    at: BTreeMap<usize, Buffer>,
}

struct Buffer {
    handle: u64,
    change: Option<u64>,
    offset: u64,
    memory: Arc<Memory>,
    retired: bool,
    landed: BTreeMap<usize, usize>,
    failure: Option<Failure>,
}

#[derive(Clone, Copy)]
enum Failure {
    Read,
    Cancelled,
}

impl Buffer {
    fn complete(&self) -> bool {
        self.landed.len() == 1 && self.landed.first_key_value() == Some((&0, &self.memory.len))
    }
}

pub(super) struct Whole {
    pub(super) handle: u64,
    pub(super) change: Option<u64>,
    pub(super) offset: u64,
    pub(super) memory: Memory,
    failure: Option<Failure>,
}

impl Whole {
    pub(super) fn failed(&self) -> bool {
        self.failure.is_some()
    }
}

impl Buffers {
    fn ended(&mut self, start: usize, was_complete: bool) -> (Option<Whole>, usize) {
        let Some(b) = self.at.get(&start).filter(|b| b.complete()) else {
            return (None, 0);
        };
        let waits = Arc::strong_count(&b.memory) - 1;
        if waits != 0 {
            return (None, if was_complete { 0 } else { waits });
        }
        let b = self.at.remove(&start).unwrap();
        let memory = Arc::into_inner(b.memory).expect("last request ended under shard lock");
        (Some(Whole { handle: b.handle, change: b.change, offset: b.offset, memory, failure: b.failure }), 0)
    }

    fn span(&self) -> (usize, usize) {
        let Some((&min, _)) = self.at.first_key_value() else { return (usize::MAX, 0) };
        let (&last, b) = self.at.last_key_value().unwrap();
        (min, last + b.memory.len)
    }
}

pub(super) struct Shelf {
    pub(super) shards: [BufferShard; BUFFER_SHARDS],
    min_addr: AtomicUsize,
    max_end: AtomicUsize,
    pub(super) buffered: AtomicU64,
    unrun: AtomicBool,
    unrun_list: Mutex<Vec<(u64, u64, usize)>>,
    pub(super) premises: Premises,
    graves: Mutex<Graves>,
    pub(super) graves_len: AtomicU64,
    pub(super) gone: AtomicBool,
    pub(super) freed_refused: AtomicU64,
    pub(super) past_graves: AtomicU64,
    pub(super) read_bytes: AtomicU64,
    pub(super) grave_bytes: AtomicU64,
}

impl Shelf {
    pub(super) fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| BufferShard::new()),
            min_addr: AtomicUsize::new(usize::MAX),
            max_end: AtomicUsize::new(0),
            buffered: AtomicU64::new(0),
            unrun: AtomicBool::new(false),
            unrun_list: Mutex::new(Vec::new()),
            premises: Premises::new(),
            graves: Mutex::new(Graves::default()),
            graves_len: AtomicU64::new(0),
            gone: AtomicBool::new(false),
            freed_refused: AtomicU64::new(0),
            past_graves: AtomicU64::new(0),
            read_bytes: AtomicU64::new(0),
            grave_bytes: AtomicU64::new(0),
        }
    }

    pub(super) fn read(
        self: &Arc<Self>,
        handle: u64,
        change: Option<u64>,
        offset: u64,
        len: usize,
    ) -> *mut u8 {
        let at = super::spare::take(len);
        self.read_bytes.fetch_add(len as u64, Relaxed);
        let memory = Arc::new(Memory {
            at,
            len,
            cap: super::spare::capacity(len),
            shelf: Arc::downgrade(self),
        });
        let buffer = Buffer { handle, change, offset, memory, retired: false, landed: BTreeMap::new(), failure: None };
        let start = at as usize;
        let end = start + len;
        self.min_addr.fetch_min(start, Release);
        self.max_end.fetch_max(end, Release);
        let shard = &self.shards[buffer_shard_of(start)];
        {
            let mut buffers = locked(&shard.buffers);
            buffers.at.insert(start, buffer);
            shard.min_addr.fetch_min(start, Release);
            shard.max_end.fetch_max(end, Release);
            shard.count.fetch_add(1, Release);
        }
        self.buffered.fetch_add(1, Release);
        at
    }

    fn outside_span(&self, at: usize, len: usize) -> bool {
        span_excludes(
            self.min_addr.load(Acquire),
            self.max_end.load(Acquire),
            at,
            len,
        )
    }

    pub(super) fn lookup(self: &Arc<Self>, at: usize, len: usize) -> Result<Destination, Refusal> {
        if self.outside_span(at, len) {
            return Ok(Destination::Title);
        }
        let end = at.saturating_add(len.max(1));
        let primary = buffer_shard_of(at);
        for i in std::iter::once(primary).chain((0..BUFFER_SHARDS).filter(|&s| s != primary)) {
            let shard = &self.shards[i];
            if shard.outside_span(at, len) {
                continue;
            }
            let buffers = locked(&shard.buffers);
            let Some((&start, b)) = buffers.at.range(..end).next_back() else { continue };
            let limit = start + b.memory.len;
            if limit <= at {
                continue;
            }
            if b.retired {
                return Err(Refusal::Released);
            }
            if b.complete() {
                return Err(Refusal::Complete);
            }
            if at < start || end > limit {
                return Err(Refusal::Outside);
            }
            return Ok(Destination::Buffer(Hold {
                shelf: self.clone(),
                memory: Some(b.memory.clone()),
                from: at - start,
                len,
                run_end: None,
            }));
        }
        match self.past(at, end) {
            Past::Grave => Err(Refusal::Released),
            Past::Gone => {
                self.past_graves.fetch_add(1, Relaxed);
                Ok(Destination::Title)
            }
            Past::No => Ok(Destination::Title),
        }
    }

    pub(super) fn past(&self, at: usize, end: usize) -> Past {
        if self.graves_len.load(Relaxed) == 0 && !self.gone.load(Relaxed) {
            return Past::No;
        }
        let graves = locked(&self.graves);
        if graves
            .at
            .range(..end)
            .next_back()
            .is_some_and(|(&a, g)| a + g.len > at)
        {
            Past::Grave
        } else if graves.gone.meets(at, end) {
            Past::Gone
        } else {
            Past::No
        }
    }

    pub(super) fn retire(&self, handle: u64, change: u64, start: usize) {
        let shard = &self.shards[buffer_shard_of(start)];
        let mut buffers = locked(&shard.buffers);
        let Some(b) = buffers.at.get_mut(&start) else { return };
        if b.handle != handle || b.change != Some(change) {
            return;
        }
        b.retired = true;
        self.abandoned(shard, &mut buffers, start);
    }

    fn abandoned(&self, shard: &BufferShard, buffers: &mut Buffers, start: usize) {
        let b = &buffers.at[&start];
        if b.retired && Arc::strong_count(&b.memory) == 1 {
            let b = buffers.at.remove(&start).unwrap();
            self.closed(shard, buffers, start, b.memory.len);
        }
    }

    fn closed(&self, shard: &BufferShard, buffers: &Buffers, start: usize, len: usize) {
        let (min, max) = buffers.span();
        let mut graves = locked(&self.graves);
        graves.at.insert(start, Grave { len, raw: None });
        self.graves_len.store(graves.at.len() as u64, Release);
        shard.min_addr.store(min, Release);
        shard.max_end.store(max, Release);
        shard.count.fetch_sub(1, Release);
        self.buffered.fetch_sub(1, Release);
    }

    fn bury(&self, raw: Raw) {
        let mut freed = Vec::new();
        {
            let mut graves = locked(&self.graves);
            let Graves {
                at,
                kept,
                bytes,
                gone,
            } = &mut *graves;
            match at.get_mut(&(raw.at as usize)) {
                Some(grave @ Grave { raw: None, .. }) => {
                    kept.push_back(raw.at as usize);
                    *bytes += raw.len;
                    grave.raw = Some(raw);
                }
                _ => freed.push(raw),
            }
            while kept.len() > KEPT || *bytes > KEPT_BYTES {
                let Some(start) = kept.pop_front() else { break };
                if let Some(raw) = at.remove(&start).and_then(|g| g.raw) {
                    *bytes -= raw.len;
                    gone.add(start, raw.len);
                    freed.push(raw);
                }
            }
            self.gone.store(gone.len() > 0, Release);
            self.graves_len.store(at.len() as u64, Release);
            self.grave_bytes.store(*bytes as u64, Relaxed);
        }
        drop(freed);
    }

    pub(super) fn end(
        &self,
        memory: Arc<Memory>,
        from: usize,
        len: usize,
        ok: Option<bool>,
    ) -> Option<Whole> {
        let start = memory.at as usize;
        let shard = &self.shards[buffer_shard_of(start)];
        let (whole, handle, size, past, twice, waits) = {
            let mut buffers = locked(&shard.buffers);
            let b = buffers.at.get_mut(&start)?;
            let (size, handle) = (b.memory.len, b.handle);
            let past = from + len > size;
            let was_complete = b.complete();
            let mut twice = false;
            if !past && len > 0 {
                if !was_complete {
                    twice = cover(&mut b.landed, from, from + len) && ok.is_some();
                }
                match ok {
                    None => b.failure = Some(Failure::Cancelled),
                    Some(false) if b.failure.is_none() => b.failure = Some(Failure::Read),
                    _ => {}
                }
            }
            drop(memory);
            let (whole, waits) = buffers.ended(start, was_complete);
            if whole.is_some() {
                self.closed(shard, &buffers, start, size);
            } else {
                self.abandoned(shard, &mut buffers, start);
            }
            (whole, handle, size, past, twice, waits)
        };
        if past {
            self.premises.count(Premise::Outside, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of \
                     {size:#x} runs past it"
                )
            });
        }
        if twice {
            self.premises.count(Premise::Outside, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of \
                     {size:#x} brings bytes that had landed (requests that overlap): counted once"
                )
            });
        }
        if waits > 0 {
            self.premises.count(Premise::Outside, || {
                format!(
                    "every byte of handle {handle:#x}'s buffer of {size:#x} landed while {waits} \
                     request(s) bringing bytes of it again still hold it (requests that overlap): \
                     it waits for them"
                )
            });
        }
        let whole = whole?;
        match whole.failure {
            Some(Failure::Cancelled) => self.premises.count(Premise::Unlanded, || {
                format!(
                    "a request into handle {handle:#x}'s buffer was dropped unrun: its levels \
                     are not uploaded"
                )
            }),
            Some(Failure::Read) => self.premises.count(Premise::Unlanded, || {
                format!(
                    "a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"
                )
            }),
            None => {}
        }
        Some(whole)
    }

    fn unrun(&self, memory: Arc<Memory>, from: usize, len: usize) {
        let Some(whole) = self.end(memory, from, len, None) else {
            return;
        };
        if let Some(change) = whole.change {
            let mut unrun = locked(&self.unrun_list);
            unrun.push((whole.handle, change, whole.memory.at as usize));
            self.unrun.store(true, Release);
        }
        drop(whole);
    }

    pub(super) fn has_unrun(&self) -> bool {
        self.unrun.load(Acquire)
    }

    pub(super) fn take_unrun(&self) -> Vec<(u64, u64, usize)> {
        if !self.has_unrun() {
            return Vec::new();
        }
        let mut unrun = locked(&self.unrun_list);
        self.unrun.store(false, Relaxed);
        std::mem::take(&mut *unrun)
    }
}

fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> bool {
    let (mut start, mut end, mut twice) = (from, to, false);
    while let Some((&s, &e)) = landed.range(..=to).next_back().filter(|&(_, &e)| e >= from) {
        landed.remove(&s);
        twice |= s < to && e > from;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    twice
}

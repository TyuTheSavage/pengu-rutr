//! Lock order: handle shard -> kept; handle shard -> ops; buffer shard -> graves; shelf unrun is a leaf. What is let go under a handle shard or kept lock is dropped after it.
//! The uploads, card copies and exchanges are one queue in queued order ([`Streamed::take`]): a change's uploads precede its completion, which follows the previous change's.
//!
//! Adapted from Vesuvite's `larp-gpu` `mips.rs` and `mips/` at `21bddfb`
//! (GPL-3.0-or-later; see `THIRD-PARTY.md`).

mod buffers;
pub mod handles;
pub mod kept;
pub mod spare;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Mutex, MutexGuard};

pub use buffers::{Destination, Hold};

use buffers::{Memory, Refusal, Shelf, Whole};
use handles::{HANDLE, Slots, is_handle};
use kept::{Content, Name, Room, Store};

pub use pengvin_core::gpu::streamed::{Kind, Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnshownWhy {
    NoChange,
    NoTexture,
    Lost,
    NotIssued,
    NotLanded,
    Detiled,
    Landed,
}

impl UnshownWhy {
    pub const ALL: [UnshownWhy; 7] = [
        UnshownWhy::NoChange,
        UnshownWhy::NoTexture,
        UnshownWhy::Lost,
        UnshownWhy::NotIssued,
        UnshownWhy::NotLanded,
        UnshownWhy::Detiled,
        UnshownWhy::Landed,
    ];

    pub fn name(self) -> &'static str {
        match self {
            UnshownWhy::NoChange => "no_change",
            UnshownWhy::NoTexture => "no_texture",
            UnshownWhy::Lost => "lost",
            UnshownWhy::NotIssued => "not_issued",
            UnshownWhy::NotLanded => "not_landed",
            UnshownWhy::Detiled => "detiled",
            UnshownWhy::Landed => "landed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Premise {
    Unknown,
    Stale,
    Outside,
    Unlanded,
    NoChange,
    OtherKind,
    Place,
}

impl Premise {
    pub const ALL: [Premise; 7] = [
        Premise::Unknown,
        Premise::Stale,
        Premise::Outside,
        Premise::Unlanded,
        Premise::NoChange,
        Premise::OtherKind,
        Premise::Place,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Premise::Unknown => "unknown handle",
            Premise::Stale => "stale handle",
            Premise::Outside => "bytes outside a buffer",
            Premise::Unlanded => "reads not landed",
            Premise::NoChange => "no change open",
            Premise::OtherKind => "handle of another kind",
            Premise::Place => "levels out of place",
        }
    }
}

pub struct CopyRange {
    pub levels: std::ops::Range<u32>,
    pub slices: u32,
}

pub enum Op<T, U> {
    Upload { into: Arc<T>, upload: U },
    Copy {
        from: Arc<T>,
        into: Arc<T>,
        range: CopyRange,
    },
    Shows {
        handle: u64,
        first: u32,
        texture: Arc<T>,
        queued: std::time::Instant,
    },
}

pub struct Landed<T> {
    pub handle: u64,
    pub texture: Arc<T>,
    pub new: (u32, u32),
    pub offset: u64,
    pub run_end: Option<std::time::Instant>,
    change: u64,
    memory: Memory,
}

impl<T> Landed<T> {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `memory` is out of its `Arc` (`Buffers::ended`), so no hold
        // names it and no request writes it; it is whole and not failed
        // (`Streamed::landed`), so requests wrote every byte.
        unsafe { self.memory.bytes() }
    }
}

#[derive(PartialEq, Eq)]
enum Phase {
    Reading,
    Making,
    Issued,
}

struct Change<T> {
    id: u64,
    new: (u32, u32),
    texture: Option<Arc<T>>,
    open: smallvec::SmallVec<[usize; 1]>,
    phase: Phase,
    lost: bool,
    done: BTreeSet<(u32, u32)>,
    found: bool,
}

impl<T> Change<T> {
    fn closed(&mut self, at: usize) {
        let i = self.open.iter().position(|&start| start == at).unwrap();
        self.open.swap_remove(i);
    }
}

struct Record<T, D> {
    data: D,
    range: Range,
    shown: Option<(u32, Arc<T>)>,
    shown_whole: bool,
    /// A growth was dropped to keep the complete texture shown: the levels between `target`
    /// and the shown ones are held by no texture.
    dropped_growth: bool,
    target: u32,
    changes: VecDeque<Change<T>>,
    next_change: u64,
    content: Option<Content>,
    born: Option<std::time::Instant>,
}

impl<T, D> Record<T, D> {
    fn new(range: Range) -> Self where D: Default {
        Self {
            range,
            shown: None,
            shown_whole: false,
            dropped_growth: false,
            target: range.levels,
            changes: VecDeque::new(),
            next_change: 0,
            content: None,
            born: cfg!(feature = "diagnostics").then(std::time::Instant::now),
            data: D::default(),
        }
    }

    fn name(&self, first: u32) -> Option<Name> {
        self.content.map(|content| Name { content, first })
    }

    fn level_delta(&self, first: u32) -> (u32, u32) {
        let before = self.target;
        if first < before
            && self.range.desc[0] == 4
            && (!self.shown_whole
                || self.shown.as_ref().is_none_or(|(base, _)| *base > before)
                || self.changes.iter().any(|c| c.new.0 > before))
        {
            return (first, self.range.levels.max(first));
        }
        // After a dropped growth, the next change also brings the levels it never delivered,
        // even when it asks for the same first level again.
        let held = match &self.shown {
            Some((base, _)) if self.dropped_growth && *base > first => {
                (*base).min(self.range.levels)
            }
            _ => before,
        };
        (first, held.max(first))
    }

    fn begin(&mut self, first: u32, texture: Option<Arc<T>>, found: bool) {
        let new = if found { (first, first) } else { self.level_delta(first) };
        self.changes.push_back(Change {
            id: self.next_change,
            new,
            texture,
            open: Default::default(),
            phase: Phase::Reading,
            lost: false,
            done: BTreeSet::new(),
            found,
        });
        self.next_change += 1;
        self.target = first;
    }

    fn open_change(&mut self) -> Option<&mut Change<T>> {
        self.changes.iter_mut().find(|c| c.phase == Phase::Reading)
    }

    fn change(&mut self, id: u64) -> Option<&mut Change<T>> {
        let index = id.checked_sub(self.changes.front()?.id)?;
        self.changes.get_mut(index as usize)
    }
}

const HANDLE_SHARDS: usize = 64;

fn handle_shard_of(handle: u64) -> usize {
    (handle as usize) & (HANDLE_SHARDS - 1)
}

struct ShardSlots<T, D> {
    slots: Slots<Record<T, D>>,
    gone_textures: Vec<Arc<T>>,
}

#[repr(align(64))]
struct HandleShard<T, D> {
    limit: usize,
    lock: Mutex<ShardSlots<T, D>>,
}

struct Handles<T, D> {
    shards: [HandleShard<T, D>; HANDLE_SHARDS],
    next_shard: AtomicUsize,
    free_shards: AtomicU64,
}

impl<T, D> Handles<T, D> {
    fn with_limit(limit: usize) -> Self {
        let base_limit = limit / HANDLE_SHARDS;
        let extra = limit % HANDLE_SHARDS;
        Self {
            shards: std::array::from_fn(|s| {
                let slots = Slots::with_shard(
                    s as u32,
                    HANDLE_SHARDS as u32,
                    base_limit + usize::from(s < extra),
                );
                HandleShard {
                    limit: slots.limit(),
                    lock: Mutex::new(ShardSlots {
                        slots,
                        gone_textures: Vec::new(),
                    }),
                }
            }),
            next_shard: AtomicUsize::new(0),
            free_shards: AtomicU64::new(0),
        }
    }

    fn shard(&self, handle: u64) -> &Mutex<ShardSlots<T, D>> {
        &self.shards[handle_shard_of(handle)].lock
    }
}

struct Premises {
    counts: [AtomicU64; 7],
    said: [AtomicBool; 7],
}

impl Premises {
    fn new() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            said: std::array::from_fn(|_| AtomicBool::new(false)),
        }
    }

    fn count(&self, kind: Premise, what: impl FnOnce() -> String) {
        let i = kind as usize;
        self.counts[i].fetch_add(1, Relaxed);
        if !self.said[i].swap(true, Relaxed) {
            tracing::warn!("streamed textures: {} (said once): {}", kind.name(), what());
        }
    }
}

/// Latency stage ids for the always-on streaming stage folds (`Streamed::stage_fold`):
/// per-read queue wait, gate-blocked time inside that wait (per-lane running gate
/// totals booked from submit to take, so gate stages are subsets of queue wait),
/// read+decode run, landed→detiled, op-queued→recorded, recorded→submitted.
pub const STAGE_QUEUE: u8 = 0;
pub const STAGE_GATE_SPAN: u8 = 1;
pub const STAGE_GATE_DRAWING: u8 = 2;
pub const STAGE_GATE_BUDGET: u8 = 3;
pub const STAGE_GATE_STAGING: u8 = 4;
pub const STAGE_RUN: u8 = 5;
pub const STAGE_LANDED_DETILE: u8 = 6;
pub const STAGE_OPQ_REC: u8 = 7;
pub const STAGE_REC_SUB: u8 = 8;
pub const STAGE_COUNT: usize = 9;

pub struct Streamed<T, U, D = ()> {
    handles: Handles<T, D>,
    kept: OnceLock<Mutex<Store<T>>>,
    shelf: Arc<Shelf>,
    ops: Mutex<Vec<Op<T, U>>>,
    partial_shows: AtomicU64,
    stage_n: [AtomicU64; STAGE_COUNT],
    stage_sum: [AtomicU64; STAGE_COUNT],
}

#[derive(Debug)]
pub enum Unshown<T> {
    Dead,
    NoTexture,
    NotIssued,
    Reads,
    NoChange,
    Shown(Arc<T>),
}

#[track_caller]
fn locked<X>(lock: &Mutex<X>) -> MutexGuard<'_, X> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T, U, D: Default> Default for Streamed<T, U, D> {
    fn default() -> Self {
        Self::with_limit(1 << 24)
    }
}

fn missing_pieces(done: &BTreeSet<(u32, u32)>, (first, end): (u32, u32), slices: u32) -> usize {
    (first..end)
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .filter(|p| !done.contains(p))
        .count()
}

// A complete, unshifted 2D read can replace missing retained mips or slices.
// Keep the normal delta until all replacement pieces have landed.
fn read_levels<T>(
    range: &Range,
    shown_whole: bool,
    shown_first: Option<u32>,
    front_id: Option<u64>,
    c: &Change<T>,
    offset: u64,
    len: usize,
) -> (u32, u32) {
    if offset == 0
        && len as u64 >= range.size
        && range.kind == Kind::InPlace
        && !range.shifted
        && !c.found
        && c.new.0 < c.new.1
        && c.new.1 < range.levels
        && range.desc[0] == 3
        && (!shown_whole
            || shown_first.is_none_or(|base| base > c.new.1)
            || front_id.is_some_and(|id| id != c.id))
    {
        return (c.new.0, range.levels);
    }
    c.new
}

fn record_pieces<T>(
    c: &mut Change<T>,
    new: (u32, u32),
    levels: u32,
    slices: u32,
    done: impl IntoIterator<Item = (u32, u32)>,
) {
    c.done.extend(done);
    if new.1 > c.new.1 && missing_pieces(&c.done, (new.0, new.1.min(levels)), slices) == 0 {
        c.new = new;
    }
}

impl<T, U, D: Default> Streamed<T, U, D> {
    fn with_limit(limit: usize) -> Self {
        Self {
            handles: Handles::with_limit(limit),
            kept: OnceLock::new(),
            shelf: Arc::new(Shelf::new()),
            ops: Mutex::new(Vec::new()),
            partial_shows: AtomicU64::new(0),
            stage_n: std::array::from_fn(|_| AtomicU64::new(0)),
            stage_sum: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn with_kept<R>(&self, f: impl FnOnce(&mut Store<T>) -> R) -> Option<R> {
        Some(f(&mut locked(self.kept.get()?)))
    }

    fn queue_show(&self, handle: u64, first: u32, texture: Arc<T>, upload: Option<U>) {
        let mut ops = locked(&self.ops);
        if let Some(upload) = upload {
            ops.push(Op::Upload { into: texture.clone(), upload });
        }
        ops.push(Op::Shows { handle, first, texture, queued: std::time::Instant::now() });
    }

    fn flush_ops(&self, pending: Vec<Op<T, U>>) {
        if !pending.is_empty() {
            let mut ops = locked(&self.ops);
            if ops.is_empty() {
                *ops = pending;
            } else {
                ops.extend(pending);
            }
        }
    }

    fn drain_unrun(&self) {
        for (handle, id, at) in self.shelf.take_unrun() {
            self.finish(handle, id, |c, _| c.closed(at));
        }
    }

    fn finish<R>(
        &self,
        handle: u64,
        id: u64,
        finish: impl FnOnce(&mut Change<T>, &mut Vec<Op<T, U>>) -> R,
    ) -> Option<R> {
        self.visit(handle, |h| {
            let r = h.slots.get(handle).ok()?;
            let mut ops = Vec::new();
            let result = finish(r.change(id)?, &mut ops);
            self.advance(handle, r, &mut h.gone_textures, ops);
            Some(result)
        })
    }

    #[track_caller]
    fn visit<R>(&self, handle: u64, f: impl FnOnce(&mut ShardSlots<T, D>) -> R) -> R {
        let mut h = locked(self.handles.shard(handle));
        let r = f(&mut h);
        let textures = std::mem::take(&mut h.gone_textures);
        drop(h);
        drop(textures);
        r
    }

    #[track_caller]
    fn with_shard<R>(&self, handle: u64, f: impl FnOnce(&mut ShardSlots<T, D>) -> R) -> R {
        self.drain_unrun();
        self.visit(handle, f)
    }

    pub fn data<R>(&self, handle: u64, f: impl FnOnce(Kind, &mut D) -> R) -> Option<R> {
        let mut h = locked(self.handles.shard(handle));
        let r = h.slots.get(handle).ok()?;
        Some(f(r.range.kind, &mut r.data))
    }

    #[track_caller]
    fn try_insert_in(
        &self,
        shard_idx: usize,
        record: &mut Option<Record<T, D>>,
        f: &mut impl FnMut(u64),
    ) -> Result<u64, ()> {
        let mut h = locked(&self.handles.shards[shard_idx].lock);
        let result = h.slots.insert(record.take().expect("record present"));
        if !h.slots.has_free() {
            self.handles.free_shards.fetch_and(!(1u64 << shard_idx), Release);
        }
        let handle = result.map_err(|rec| *record = Some(rec))?;
        f(handle);
        Ok(handle)
    }

    #[track_caller]
    fn insert_with(
        &self,
        record: Record<T, D>,
        mut f: impl FnMut(u64),
    ) -> Result<u64, Box<Record<T, D>>> {
        self.drain_unrun();
        let mut slot = Some(record);
        let start = self.handles.next_shard.fetch_add(1, Relaxed) & (HANDLE_SHARDS - 1);
        let free = self.handles.free_shards.load(Acquire);
        if free != 0 {
            let s = (start + (free.rotate_right(start as u32).trailing_zeros() as usize))
                & (HANDLE_SHARDS - 1);
            if let Ok(out) = self.try_insert_in(s, &mut slot, &mut f) {
                return Ok(out);
            }
        }
        for offset in 0..HANDLE_SHARDS {
            let s = (start + offset) & (HANDLE_SHARDS - 1);
            if self.handles.shards[s].limit == 0 {
                continue;
            }
            if let Ok(out) = self.try_insert_in(s, &mut slot, &mut f) {
                return Ok(out);
            }
        }
        Err(Box::new(slot.expect("record still present")))
    }

    pub fn premise(&self, kind: Premise, what: impl FnOnce() -> String) {
        self.shelf.premises.count(kind, what);
    }

    pub fn premises(&self) -> [u64; 7] {
        std::array::from_fn(|i| self.shelf.premises.counts[i].load(Relaxed))
    }

    pub fn buffered(&self) -> u64 {
        self.shelf.buffered.load(Relaxed)
    }

    pub fn freed_refused(&self) -> u64 {
        self.shelf.freed_refused.load(Relaxed)
    }

    pub fn past_graves(&self) -> u64 {
        self.shelf.past_graves.load(Relaxed)
    }

    pub fn read_bytes(&self) -> u64 {
        self.shelf.read_bytes.load(Relaxed)
    }

    pub fn grave_bytes(&self) -> u64 {
        self.shelf.grave_bytes.load(Relaxed)
    }

    pub fn partial_shows(&self) -> u64 {
        self.partial_shows.load(Relaxed)
    }

    pub fn unshown(&self, handles: &[u64]) -> Vec<Unshown<T>> {
        handles
            .iter()
            .map(|&handle| {
                let mut h = locked(&self.handles.shards[handle_shard_of(handle)].lock);
                let Ok(r) = h.slots.get(handle) else {
                    return Unshown::Dead;
                };
                if let Some((_, texture)) = &r.shown {
                    return Unshown::Shown(texture.clone());
                }
                match r.changes.front() {
                    None => Unshown::NoChange,
                    Some(c) if c.texture.is_none() => Unshown::NoTexture,
                    Some(c) if c.phase == Phase::Reading => Unshown::NotIssued,
                    Some(c) if !c.open.is_empty() => Unshown::Reads,
                    Some(_) => Unshown::NoChange,
                }
            })
            .collect()
    }

    pub fn hand_out(&self, range: &Range, texture: Option<Arc<T>>) -> u64 {
        if range.kind == Kind::Loaded {
            let texinfo = range.texinfo;
            self.premise(Premise::OtherKind, || {
                format!("texinfo {texinfo:#x}: a loaded range handed out as a mip range")
            });
            return HANDLE;
        }
        let mut record = Record::new(*range);
        record.begin(range.first, texture, false);
        match self.insert_with(record, |_| {}) {
            Ok(handle) => handle,
            Err(record) => {
                self.premise(Premise::Unknown, || {
                    "every handle index is in use: a handle of no record is handed out".into()
                });
                drop(record);
                HANDLE
            }
        }
    }

    pub fn hand_out_loaded(
        &self,
        range: &Range,
        texture: Option<Arc<T>>,
        upload: Option<U>,
    ) -> u64 {
        let mut record = Record::new(Range { kind: Kind::Loaded, ..*range });
        record.shown = texture.clone().map(|t| (range.first, t));
        // An upload or texture not queued goes after the handles' lock.
        let mut texture = texture;
        let mut upload = upload;
        let handle = match self.insert_with(record, |handle| {
            if let Some(texture) = texture.take() {
                self.queue_show(handle, range.first, texture, upload.take());
            }
        }) {
            Ok(handle) => handle,
            Err(record) => {
                self.premise(Premise::Unknown, || {
                    "every handle index is in use: a handle of no record is handed out".into()
                });
                drop(record);
                HANDLE
            }
        };
        drop(texture);
        drop(upload);
        handle
    }

    fn mip_record<'a>(
        &self,
        slots: &'a mut Slots<Record<T, D>>,
        handle: u64,
    ) -> Result<&'a mut Record<T, D>, Premise> {
        slots.get(handle).and_then(|r| {
            if r.range.kind == Kind::Loaded {
                Err(Premise::OtherKind)
            } else {
                Ok(r)
            }
        })
    }

    pub fn set_levels(&self, handle: u64, first: u32, texture: Option<Arc<T>>) {
        self.with_shard(handle, |h| {
            let record = h.slots.get(handle).and_then(|r| match r.range.kind {
                Kind::InPlace => Ok(r),
                Kind::Whole | Kind::Loaded => Err(Premise::OtherKind),
            });
            match record {
                Err(kind) => {
                    self.premise(kind, || format!("set_levels({handle:#x}, {first})"));
                    h.gone_textures.extend(texture);
                }
                Ok(r) => r.begin(first, texture, false),
            }
        });
    }

    pub fn keep_textures(
        &self,
        cap: u64,
        bytes_of: fn(&T) -> Option<kept::Keep>,
        given: fn(&T) -> bool,
        share_shown: bool,
    ) {
        if cap == 0 {
            return;
        }
        let mut store = Store::new(cap, bytes_of, given);
        store.share_shown(share_shown);
        let _ = self.kept.set(Mutex::new(store));
    }

    pub fn kept_look(&self, room: Option<Room>) -> (u64, u64) {
        let mut gone = Vec::new();
        self.with_kept(|store| {
            store.look(room, &mut gone);
            (store.card_bytes(), store.short())
        })
        .unwrap_or_default()
    }

    pub fn kept_stats(&self) -> Option<kept::Stats> {
        self.with_kept(|store| store.stats())
    }

    pub fn named(&self, handle: u64, content: Content) {
        self.with_shard(handle, |h| match self.mip_record(&mut h.slots, handle) {
            Ok(r) => r.content = Some(content),
            Err(kind) => self.premise(kind, || format!("named({handle:#x})")),
        });
    }

    pub fn hand_out_kept(&self, range: &Range, content: Content) -> Option<u64> {
        if range.kind == Kind::Loaded {
            return None;
        }
        let name = Name { content, first: range.first };
        let mut gone = Vec::new();
        let texture = self.with_kept(|store| store.find(name, &range.desc, &mut gone))??;
        drop(gone);
        let mut record = Record::new(*range);
        record.content = Some(content);
        record.begin(range.first, Some(texture), true);
        match self.insert_with(record, |_| {}) {
            Ok(handle) => Some(handle),
            Err(record) => {
                let mut gone = Vec::new();
                self.let_go(&record, &mut gone);
                drop(gone);
                drop(record);
                None
            }
        }
    }

    /// Shows `texture`, a copy of what `handle` shows from level `first` made again whole, once
    /// `upload` has written it: the Upload and Shows a loaded texture is shown by. The texture
    /// shown is never written. Refused (false; texture and upload dropped after the lock) unless
    /// the handle is a mip range that shows a texture from `first` and has no change.
    pub fn restage(&self, handle: u64, first: u32, texture: Arc<T>, upload: U) -> bool {
        let mut texture = Some(texture);
        let mut upload = Some(upload);
        let done = self.with_shard(handle, |h| {
            let Ok(r) = self.mip_record(&mut h.slots, handle) else {
                return false;
            };
            if !r.changes.is_empty() || r.shown.as_ref().is_none_or(|(f, _)| *f != first) {
                return false;
            }
            let (Some(texture), Some(upload)) = (texture.take(), upload.take()) else {
                return false;
            };
            self.queue_show(handle, first, texture.clone(), Some(upload));
            self.show(r, first, texture, true, &mut h.gone_textures);
            true
        });
        drop(texture);
        drop(upload);
        done
    }

    pub fn resting(&self, which: impl Fn(&T) -> bool) -> Vec<(u64, Arc<T>)> {
        let mut out = Vec::new();
        for shard in &self.handles.shards {
            let slots = locked(&shard.lock);
            out.extend(slots.slots.each().filter_map(|(handle, r)| {
                let (_, texture) = r.shown.as_ref().filter(|_| r.changes.is_empty())?;
                which(texture).then(|| (handle, texture.clone()))
            }));
        }
        out
    }

    pub fn may_move(&self, handle: u64, from: &Arc<T>) -> bool {
        self.with_shard(handle, |h| {
            let Ok(r) = h.slots.get(handle) else {
                return false;
            };
            let Some(first) = r.shown.as_ref().filter(|(_, t)| Arc::ptr_eq(t, from)).map(|(first, _)| *first) else {
                return false;
            };
            r.changes.is_empty()
                && first < r.range.levels
                && r.range.slices != 0
                && r.name(first).is_none_or(|name| self.with_kept(|store| store.alone(name, from)).unwrap_or(true))
        })
    }

    pub fn moves(&self, handle: u64, from: &Arc<T>, into: &Arc<T>) -> bool {
        self.with_shard(handle, |h| {
            let Ok(r) = h.slots.get(handle) else {
                return false;
            };
            let (levels, slices) = (r.range.levels, r.range.slices);
            let Some(first) = r.shown.as_ref().filter(|(_, t)| Arc::ptr_eq(t, from)).map(|(first, _)| *first) else {
                return false;
            };
            if !r.changes.is_empty() || first >= levels || slices == 0 {
                return false;
            }
            let copy = Op::Copy { from: from.clone(), into: into.clone(), range: CopyRange { levels: first..levels, slices } };
            let shows = Op::Shows { handle, first, texture: into.clone(), queued: std::time::Instant::now() };
            let queue = || locked(&self.ops).extend([copy, shows]);
            let queued = match r.name(first).filter(|_| self.kept.get().is_some()) {
                Some(name) => self.with_kept(|store| store.moves(name, from, into, queue)).unwrap_or(false),
                None => {
                    queue();
                    true
                }
            };
            if queued && let Some((_, old)) = r.shown.replace((first, into.clone())) {
                h.gone_textures.push(old);
            }
            queued
        })
    }

    pub fn drop_kept(&self, which: impl Fn(&T) -> bool) -> u64 {
        let mut gone = Vec::new();
        self.with_kept(|store| store.drop_kept(which, &mut gone)).unwrap_or(0)
    }

    pub fn set_levels_kept(&self, handle: u64, first: u32) -> bool {
        if self.kept.get().is_none() {
            return false;
        }
        self.with_shard(handle, |h| {
            let Ok(r) = h.slots.get(handle) else {
                return false;
            };
            if r.range.kind != Kind::InPlace {
                return false;
            }
            let Some(name) = r.name(first) else {
                return false;
            };
            let Some(texture) = self
                .with_kept(|store| store.find(name, &r.range.desc, &mut h.gone_textures))
                .flatten()
            else {
                return false;
            };
            r.begin(first, Some(texture), true);
            true
        })
    }

    pub fn wants_reads(&self, handle: u64) -> bool {
        self.with_shard(handle, |h| match self.mip_record(&mut h.slots, handle) {
            Ok(r) => r.open_change().is_none_or(|c| !c.found),
            Err(_) => true,
        })
    }

    pub fn read_into(&self, handle: u64, offset: u64, len: u64) -> *mut u8 {
        if len == 0 {
            self.premise(Premise::Place, || {
                format!("read_into({handle:#x}, {offset:#x}, 0): a read of no bytes")
            });
            return std::ptr::NonNull::<u8>::dangling().as_ptr();
        }
        let reserve = |id| self.shelf.read(handle, id, offset, len as usize);
        self.with_shard(handle, |h| match self.mip_record(&mut h.slots, handle) {
            Err(kind) => {
                self.premise(kind, || {
                    format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
                });
                reserve(None)
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    self.premise(Premise::Place, || {
                        format!(
                            "a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range \
                             of {size:#x} bytes"
                        )
                    });
                }
                match r.open_change() {
                    Some(c) => {
                        let at = reserve(Some(c.id));
                        c.open.push(at as usize);
                        at
                    }
                    None => {
                        self.premise(Premise::NoChange, || {
                            format!(
                                "read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"
                            )
                        });
                        reserve(None)
                    }
                }
            }
        })
    }

    #[cfg(test)]
    pub fn issued(&self, handle: u64) {
        self.issued_unless(handle, |_| false);
    }

    pub fn issued_unless(
        &self,
        handle: u64,
        unmade: impl Fn(&T) -> bool,
    ) -> Option<(u64, Arc<T>)> {
        self.with_shard(handle, |h| {
            let r = match self.mip_record(&mut h.slots, handle) {
                Ok(r) => r,
                Err(kind) => {
                    self.premise(kind, || format!("issued({handle:#x})"));
                    return None;
                }
            };
            let Some(c) = r.open_change() else {
                self.premise(Premise::NoChange, || {
                    format!("issued({handle:#x}) with no change open")
                });
                return None;
            };
            let making = c
                .texture
                .as_ref()
                .filter(|t| c.open.is_empty() && !c.found && unmade(t))
                .map(|t| (c.id, t.clone()));
            c.phase = if making.is_some() { Phase::Making } else { Phase::Issued };
            self.advance(handle, r, &mut h.gone_textures, Vec::new());
            making
        })
    }

    pub fn made(&self, handle: u64, change: u64, ok: bool) {
        self.drain_unrun();
        self.finish(handle, change, |c, _| {
            c.phase = Phase::Issued;
            c.lost |= !ok;
        });
    }

    pub fn making(&self, handle: u64) -> Option<(u64, Arc<T>)> {
        self.with_shard(handle, |h| {
            let r = h.slots.get(handle).ok()?;
            let c = r.changes.iter().find(|c| c.phase == Phase::Making)?;
            Some((c.id, c.texture.clone()?))
        })
    }

    pub fn reads_pending(&self, handle: u64) -> bool {
        self.with_shard(handle, |h| match self.mip_record(&mut h.slots, handle) {
            Ok(r) => r.changes.iter().any(|c| !c.open.is_empty()),
            Err(kind) => {
                self.premise(kind, || format!("reads_pending({handle:#x})"));
                false
            }
        })
    }

    pub fn kind(&self, handle: u64) -> Option<Kind> {
        if !is_handle(handle) {
            return None;
        }
        self.with_shard(handle, |h| match h.slots.get(handle) {
            Ok(r) => Some(r.range.kind),
            Err(kind) => {
                self.premise(kind, || format!("kind({handle:#x})"));
                None
            }
        })
    }

    pub fn shown(&self, handle: u64) -> Option<(u32, Arc<T>)> {
        self.with_shard(handle, |h| match h.slots.get(handle) {
            Ok(r) => r.shown.clone(),
            Err(kind) => {
                self.premise(kind, || format!("shown({handle:#x})"));
                None
            }
        })
    }

    pub fn unshown_why(&self, handle: u64) -> Option<(UnshownWhy, Option<std::time::Duration>)> {
        self.with_shard(handle, |h| {
            let r = h.slots.get(handle).ok()?;
            let why = match r.changes.front() {
                _ if r.shown.is_some() => UnshownWhy::Landed,
                None => UnshownWhy::NoChange,
                Some(c) if c.texture.is_none() => UnshownWhy::NoTexture,
                Some(c) if c.lost => UnshownWhy::Lost,
                Some(c) if c.phase == Phase::Reading => UnshownWhy::NotIssued,
                Some(c) if !c.open.is_empty() => UnshownWhy::NotLanded,
                Some(_) => UnshownWhy::Detiled,
            };
            Some((why, r.born.map(|born| born.elapsed())))
        })
    }

    pub fn release(&self, handle: u64) -> Option<D> {
        let record = self.with_shard(handle, |h| {
            if let Err(kind) = h.slots.get(handle) {
                self.premise(kind, || format!("release({handle:#x})"));
                return None;
            }
            let record = h.slots.remove(handle)?;
            if record.changes.iter().any(|c| !c.open.is_empty()) {
                self.premise(Premise::Unlanded, || {
                    format!("handle {handle:#x} released with reads still to land (dropped as they land)")
                });
            }
            if h.slots.has_free() {
                self.handles.free_shards.fetch_or(1u64 << handle_shard_of(handle), Release);
            }
            self.let_go(&record, &mut h.gone_textures);
            Some(record)
        })?;
        for c in record.changes {
            for at in c.open {
                self.shelf.retire(handle, c.id, at);
            }
        }
        Some(record.data)
    }

    pub fn destination(&self, at: usize, len: usize) -> Destination {
        if is_handle(at as u64) {
            self.premise(Premise::Outside, || {
                format!("a read names {at:#x}+{len:#x}: a handle, as its destination")
            });
            return Destination::Refused;
        }
        match self.shelf.lookup(at, len) {
            Ok(dest) => dest,
            Err(reason) => {
                if matches!(reason, Refusal::Released) && self.shelf.freed_refused.fetch_add(1, Relaxed) == 0 {
                    tracing::warn!(
                        "streamed textures: a storage request names {at:#x}+{len:#x}, a read buffer \
                         let go; it is refused, nothing written (said once; counted as freed_refused)"
                    );
                }
                self.premise(Premise::Outside, || {
                    if matches!(reason, Refusal::Released) {
                        format!(
                            "a read into {at:#x}+{len:#x} names a read buffer let go (the title kept \
                             its address past its read?): refused"
                        )
                    } else if matches!(reason, Refusal::Complete) {
                        format!(
                            "a read into {at:#x}+{len:#x} names a buffer every byte of which has landed"
                        )
                    } else {
                        format!("a read into {at:#x}+{len:#x} runs past a handle's buffer")
                    }
                });
                Destination::Refused
            }
        }
    }

    pub fn landed(&self, into: Destination, ok: bool) -> Option<Landed<T>> {
        let Destination::Buffer(mut hold) = into else {
            return None;
        };
        if !Arc::ptr_eq(&hold.shelf, &self.shelf) {
            self.premise(Premise::Outside, || {
                "a request into another model's read buffer landed here".into()
            });
            return None;
        }
        let run_end = hold.run_end();
        let memory = hold.memory.take()?;
        let whole = self.shelf.end(memory, hold.from, hold.len, Some(ok))?;
        let failed = whole.failed();
        let Whole { handle, change, offset, memory, .. } = whole;
        let change = change?;
        self.drain_unrun();
        let at = memory.at as usize;
        let mut memory = Some(memory);
        self.visit(handle, |h| {
            let r = h.slots.get(handle).ok()?;
            let ops = Vec::new();
            let range = r.range;
            let shown_whole = r.shown_whole;
            let shown_first = r.shown.as_ref().map(|(base, _)| *base);
            let front_id = r.changes.front().map(|front| front.id);
            let c = r.change(change)?;
            let result = if !failed && let Some(texture) = &c.texture {
                // SAFETY: `memory` is whole and unaliased (checked in `landed` above).
                let len = memory.as_ref().map_or(0, |m| unsafe { m.bytes().len() });
                let new = read_levels(&range, shown_whole, shown_first, front_id, c, offset, len);
                Some(Landed {
                    handle,
                    texture: texture.clone(),
                    new,
                    offset,
                    run_end,
                    change,
                    memory: memory.take()?,
                })
            } else {
                c.closed(at);
                None
            };
            self.advance(handle, r, &mut h.gone_textures, ops);
            Some(result)
        })?
    }

    pub fn detiled(
        &self,
        landed: Landed<T>,
        done: impl IntoIterator<Item = (u32, u32)>,
        upload: Option<U>,
    ) {
        self.end_read(landed, Some(done), upload);
    }

    pub fn unstaged(&self, landed: Landed<T>) {
        self.end_read(landed, None::<std::iter::Empty<_>>, None);
    }

    fn end_read(
        &self,
        landed: Landed<T>,
        done: Option<impl IntoIterator<Item = (u32, u32)>>,
        mut upload: Option<U>,
    ) {
        let Landed { handle, change, memory, texture, new, .. } = landed;
        let at = memory.at as usize;
        self.drain_unrun();
        self.visit(handle, |h| {
            let Ok(r) = h.slots.get(handle) else { return };
            let (levels, slices) = (r.range.levels, r.range.slices);
            let mut ops = Vec::new();
            let Some(c) = r.change(change) else { return };
            if let Some(upload) = upload.take() {
                ops.push(Op::Upload { into: texture.clone(), upload });
            }
            if let Some(done) = done {
                record_pieces(c, new, levels, slices, done);
            } else {
                c.lost = true;
            }
            c.closed(at);
            self.advance(handle, r, &mut h.gone_textures, ops);
        });
    }

    pub fn take(&self) -> Vec<Op<T, U>> {
        self.drain_unrun();
        std::mem::take(&mut *locked(&self.ops))
    }

    pub fn stage_fold(&self, stage: u8, ns: u64) {
        if let (Some(n), Some(s)) = (self.stage_n.get(usize::from(stage)), self.stage_sum.get(usize::from(stage))) {
            n.fetch_add(1, Relaxed);
            s.fetch_add(ns, Relaxed);
        }
    }

    pub fn stage_stats(&self) -> [(u64, u64); STAGE_COUNT] {
        std::array::from_fn(|i| (self.stage_n[i].load(Relaxed), self.stage_sum[i].load(Relaxed)))
    }

    pub fn ops_len(&self) -> usize {
        locked(&self.ops).len()
    }

    pub fn queued(&self) -> bool {
        self.shelf.has_unrun() || !locked(&self.ops).is_empty()
    }

    /// since, in their order: the caller holds what orders the takes (the title's prologue lock),
    /// so no take came between and the queue's order stands.
    pub fn requeue(&self, mut ops: Vec<Op<T, U>>) {
        if ops.is_empty() {
            return;
        }
        let mut queue = locked(&self.ops);
        ops.append(&mut queue);
        *queue = ops;
    }

    fn advance(
        &self,
        handle: u64,
        r: &mut Record<T, D>,
        gone: &mut Vec<Arc<T>>,
        mut pending: Vec<Op<T, U>>,
    ) {
        while let Some(c) = r.changes.pop_front_if(|c| c.phase == Phase::Issued && c.open.is_empty()) {
            self.complete(handle, r, c, gone, &mut pending);
        }
        self.flush_ops(pending);
    }

    fn complete(
        &self,
        handle: u64,
        r: &mut Record<T, D>,
        c: Change<T>,
        gone: &mut Vec<Arc<T>>,
        pending: &mut Vec<Op<T, U>>,
    ) {
        let Some(texture) = c.texture else { return };
        if c.lost {
            gone.push(texture);
            return;
        }
        if c.found {
            return self.complete_found(handle, r, c.new.0, texture, gone, pending);
        }
        let (levels, slices) = (r.range.levels, r.range.slices);
        let missing = missing_pieces(&c.done, (c.new.0, c.new.1.min(levels)), slices);
        if missing > 0 {
            self.premise(Premise::Place, || {
                format!(
                    "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it \
                     brings were in no read whole: not uploaded",
                    c.new.0, c.new.1
                )
            });
        }
        if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, _)| *first == c.new.0) {
            gone.push(texture);
            return;
        }
        let mut whole = missing == 0;
        let mut copy = None;
        // Levels between this change and the shown ones that no texture holds.
        let mut gap = false;
        let lowest = c.new.1;
        if lowest < levels && slices != 0 {
            match &r.shown {
                Some((shown_first, old)) => {
                    let shown_first = *shown_first;
                    let start = lowest.max(shown_first);
                    if lowest < shown_first {
                        whole = false;
                        gap = r.dropped_growth;
                        let n = u64::from(start.min(levels) - lowest) * u64::from(slices);
                        self.premise(Premise::Place, || {
                            format!(
                                "handle {handle:#x} keeps {n} (level, slice) pieces from level \
                                 {lowest} that the texture it shows (from {shown_first}) does not \
                                 hold (a change with no texture came before): not uploaded"
                            )
                        });
                    }
                    if start < levels {
                        whole &= r.shown_whole;
                        copy = Some((old.clone(), CopyRange { levels: start..levels, slices }));
                    }
                }
                None => {
                    whole = false;
                    let first = c.new.0;
                    self.premise(Premise::Place, || {
                        format!(
                            "handle {handle:#x} keeps levels from {first} it never held (its first \
                             change brought none): not uploaded"
                        )
                    });
                }
            }
        }
        // Preserve a complete texture when a growth missed a requested level or slice, or
        // leaves a retained level no texture holds (and for 3D volumes, whenever the result
        // would be incomplete). Initial 2D uploads can still show.
        let keep_existing = (r.shown_whole && (missing > 0 || gap || c.new.0 >= levels))
            || (r.range.desc[0] == 4 && (!whole || c.new.0 >= levels));
        if keep_existing {
            r.dropped_growth |= c.new.0 < c.new.1;
            gone.push(texture);
            return;
        }
        if let Some((from, range)) = copy {
            pending.push(Op::Copy {
                from,
                into: texture.clone(),
                range,
            });
        }
        pending.push(Op::Shows {
            handle,
            first: c.new.0,
            texture: texture.clone(),
            queued: std::time::Instant::now(),
        });
        if !whole {
            self.partial_shows.fetch_add(1, Relaxed);
        }
        if let (Some(name), true) = (r.name(c.new.0), whole)
            && self.kept.get().is_some()
        {
            // Flush Upload/Copy/Shows before publishing into `kept` so another handle handed
            // out from `kept` can never queue `Op::Shows` ahead of this texture's writes.
            self.flush_ops(std::mem::take(pending));
            self.with_kept(|store| {
                store.enter(name, r.range.desc, &texture, gone);
            });
        }
        self.show(r, c.new.0, texture, whole, gone);
    }

    fn complete_found(
        &self,
        handle: u64,
        r: &mut Record<T, D>,
        first: u32,
        texture: Arc<T>,
        gone: &mut Vec<Arc<T>>,
        pending: &mut Vec<Op<T, U>>,
    ) {
        if r.shown
            .as_ref()
            .is_some_and(|(f, t)| *f == first && Arc::ptr_eq(t, &texture))
        {
            if let Some(name) = r.name(first) {
                self.with_kept(|store| store.release(name, &texture, gone));
            }
            gone.push(texture);
            return;
        }
        pending.push(Op::Shows {
            handle,
            first,
            texture: texture.clone(),
            queued: std::time::Instant::now(),
        });
        self.show(r, first, texture, true, gone);
    }

    fn show(
        &self,
        r: &mut Record<T, D>,
        first: u32,
        texture: Arc<T>,
        whole: bool,
        gone: &mut Vec<Arc<T>>,
    ) {
        r.shown_whole = whole;
        r.dropped_growth = false;
        if let Some((old_first, old)) = r.shown.replace((first, texture)) {
            if let Some(name) = r.name(old_first) {
                self.with_kept(|store| store.release(name, &old, gone));
            }
            gone.push(old);
        }
    }

    fn let_go(&self, r: &Record<T, D>, gone: &mut Vec<Arc<T>>) {
        self.with_kept(|store| {
            if let Some((first, t)) = &r.shown
                && let Some(name) = r.name(*first)
            {
                store.release(name, t, gone);
            }
            for c in r.changes.iter().filter(|c| c.found) {
                if let (Some(t), Some(name)) = (&c.texture, r.name(c.new.0)) {
                    store.release(name, t, gone);
                }
            }
        });
    }
}

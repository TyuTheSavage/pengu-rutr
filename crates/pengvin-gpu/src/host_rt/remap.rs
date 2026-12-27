use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crate::d3d12x::sync;
use crate::host_rt::gone::Holds;
use crate::host_rt::kernels::{REMAP_ROW_LEFT, REMAP_ROW_RAM, REMAP_ROW_REACH_SHIFT, RemapStats};
use crate::host_rt::pool::{OwnedAs, RemapTableBuf, RowUpdates, hash_remap_rows, probes, remap_row};
use crate::host_rt::{range_contains, take_range};
use crate::vk::ffi::VkCommandBuffer;

pub(crate) trait Structure: Clone {
    fn bda(&self) -> u64;
    /// Whether `self` and `other` are the same live structure (same address and ownership handle): replacing leaves table and pinned set unchanged.
    fn same_as(&self, _other: &Self) -> bool {
        false
    }
}

impl Structure for Arc<OwnedAs> {
    fn bda(&self) -> u64 {
        let reach = u64::from(self.reach.load(std::sync::atomic::Ordering::Relaxed)) << REMAP_ROW_REACH_SHIFT;
        self.bda | reach | if self.in_ram() == Some(true) { REMAP_ROW_RAM } else { 0 }
    }

    fn same_as(&self, other: &Self) -> bool {
        Arc::ptr_eq(self, other)
    }
}

pub(crate) trait Table: Clone {
    fn cap(&self) -> u32;
    fn write(&self, slots: &[[u64; 2]], updates: &RowUpdates);
    fn stats(&self) -> RemapStats;
    fn alone(&self) -> bool;
}

impl Table for RemapTableBuf {
    fn cap(&self) -> u32 {
        self.cap
    }

    fn write(&self, slots: &[[u64; 2]], updates: &RowUpdates) {
        RemapTableBuf::write_hashed(self, slots, updates);
    }

    fn stats(&self) -> RemapStats {
        self.read_stats()
    }

    fn alone(&self) -> bool {
        RemapTableBuf::alone(self)
    }
}

pub(crate) trait Card {
    fn reached(&self, lane: usize) -> u64;
    fn current(&self, cmd: VkCommandBuffer) -> u64;
    fn micros(&self) -> u64;
}

enum Step<S, T> {
    Built(u64, S),
    Unbuilt(u64),
    Tlas(u64, T, u64, Weak<Named>),
    Sent(Arc<AtomicBool>),
}

/// The snapshot a top tree's instances were resolved from, 0 before its list is submitted. What stood in it is kept as long as this is.
#[derive(Default)]
pub(crate) struct Named(AtomicU64);

struct Recording<S, T> {
    turn: u64,
    steps: Vec<Step<S, T>>,
    given: Option<Given>,
}

#[derive(Clone, Copy)]
struct Given {
    tick: u64,
    micros: u64,
    held: Holds,
}

impl Given {
    fn at_fill(given: Option<Given>, card: &impl Card) -> (u64, u64, Holds) {
        given.map_or((0, 0, Holds::default()), |g| (g.tick, card.micros().saturating_sub(g.micros), g.held))
    }
}

#[derive(Clone, Copy, Default)]
struct Readers {
    points: sync::Points,
    unclocked: bool,
}

impl Readers {
    fn sent(&mut self, lane: usize, point: u64) {
        if point == 0 {
            self.unclocked = true;
        } else {
            self.points[lane] = self.points[lane].max(point);
        }
    }

    fn passed(&self, mut reached: impl FnMut(usize) -> u64) -> bool {
        self.points.iter().enumerate().all(|(lane, &point)| point == 0 || reached(lane) >= point)
    }
}

struct Entry<T> {
    tlas_va: u64,
    cmd: VkCommandBuffer,
    turn: u64,
    table: T,
    resolved: u64,
    readers: Readers,
    recorded: u64,
    filled: u64,
    given: u64,
    waited_us: u64,
    held: Holds,
}

impl<T: Table> Entry<T> {
    fn tail(&self) -> Tail {
        Tail {
            tlas_va: self.tlas_va,
            stats: self.table.stats(),
            recorded: self.recorded,
            filled: self.filled,
            given: self.given,
            waited_us: self.waited_us,
            held: self.held,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tail {
    pub tlas_va: u64,
    pub stats: RemapStats,
    pub recorded: u64,
    pub filled: u64,
    pub given: u64,
    pub waited_us: u64,
    pub held: Holds,
}

fn update_row(
    slots: &mut [[u64; 2]],
    updates: &mut RowUpdates,
    va: u64,
    value: Option<u64>,
) -> bool {
    if va == 0 {
        return true;
    }
    let mask = slots.len() - 1;
    let Some(at) = probes(va, slots.len()).find(|&i| {
        let key = slots[i][0];
        key == 0 || key >= va
    }) else {
        return false;
    };
    if slots[at][0] == 0 || slots[at][0] == va && value.is_some() {
        updates.touch(at);
        slots[at] = value.map_or([0; 2], |bda| [va, bda]);
        return true;
    }
    if value.is_none() && slots[at][0] != va {
        return true;
    }
    let mut moved = [[0u64; 2]; 16];
    let mut count = 0;
    let mut pos = at;
    while slots[pos][0] != 0 {
        if count == moved.len() {
            return false;
        }
        updates.touch(pos);
        let row = std::mem::take(&mut slots[pos]);
        if row[0] != va {
            moved[count] = row;
            count += 1;
        }
        pos = (pos + 1) & mask;
    }
    updates.touch(pos);
    if let Some(bda) = value {
        if count == moved.len() {
            return false;
        }
        moved[count] = [va, bda];
        count += 1;
    }
    let rows = &mut moved[..count];
    rows.sort_unstable_by_key(|r| r[0]);
    if hash_remap_rows(
        slots,
        rows.iter().map(|&[va, bda]| (va, bda & !REMAP_ROW_LEFT)),
    ) != 0
    {
        return false;
    }
    for &[key, bda] in rows.iter() {
        if bda & REMAP_ROW_LEFT != 0 {
            let Some(index) = remap_row(slots, key) else {
                return false;
            };
            slots[index][1] = bda;
        }
    }
    true
}

struct Resident<S> {
    structure: S,
    bda: u64,
    first_snapshot: u64,
}

struct FillCache<S> {
    visible: BTreeMap<u64, Resident<S>>,
    retired: Vec<(Resident<S>, u64)>,
    snapshot: u64,
    active: Vec<u64>,
    changes: Vec<u64>,
    uploads: RowUpdates,
    rebuild: bool,
    slots: Vec<[u64; 2]>,
    cap: u32,
    unplaced: usize,
    valid: bool,
}

impl<S> Default for FillCache<S> {
    fn default() -> Self {
        Self {
            visible: BTreeMap::new(),
            retired: Vec::new(),
            snapshot: 0,
            active: Vec::new(),
            changes: Vec::new(),
            uploads: RowUpdates::default(),
            rebuild: true,
            slots: Vec::new(),
            cap: 0,
            unplaced: 0,
            valid: false,
        }
    }
}

impl<S: Structure> FillCache<S> {
    fn changed(&mut self, va: u64) {
        if !self.rebuild {
            if self.changes.len() >= self.visible.len().div_ceil(16) {
                self.rebuild = true;
            } else {
                self.changes.push(va);
            }
        }
    }

    fn has(&self, va: u64, s: &S) -> bool {
        self.visible
            .get(&va)
            .is_some_and(|r| r.structure.same_as(s))
    }

    fn built(&mut self, va: u64, s: &S, left: &mut BTreeMap<u64, S>, dead: &mut Vec<S>) {
        if !self.has(va, s) {
            self.install(va, s.clone(), left, dead);
        }
    }

    fn unbuilt(&mut self, va: u64, left: &mut BTreeMap<u64, S>, dead: &mut Vec<S>) {
        self.remove(&va);
        dead.extend(left.remove(&va));
    }

    fn install(&mut self, va: u64, s: S, left: &mut BTreeMap<u64, S>, dead: &mut Vec<S>) {
        let row = Resident {
            bda: s.bda(),
            structure: s,
            first_snapshot: self.snapshot + 1,
        };
        if let Some(old) = self.visible.insert(va, row) {
            ended(left, va, &old.structure, dead);
            self.retired.push((old, self.snapshot));
        }
        self.changed(va);
        self.valid = false;
    }

    fn remove(&mut self, va: &u64) {
        if let Some(old) = self.visible.remove(va) {
            self.changed(*va);
            self.retired.push((old, self.snapshot));
            self.valid = false;
        }
    }

    fn remove_range(&mut self, start: u64, len: u64) {
        for (va, old) in take_range(&mut self.visible, start, len) {
            self.changed(va);
            self.retired.push((old, self.snapshot));
            self.valid = false;
        }
    }

    fn collect<T>(&mut self, pending: &[Entry<T>], tops: &[Weak<Named>], dropped: &mut Vec<S>) {
        if self.retired.is_empty() {
            return;
        }
        if pending.is_empty() && tops.is_empty() {
            dropped.extend(self.retired.drain(..).map(|(old, _)| old.structure));
            return;
        }
        let active = &mut self.active;
        active.clear();
        active.extend(pending.iter().map(|e| e.resolved));
        active.extend(tops.iter().filter_map(|top| Some(top.upgrade()?.0.load(Ordering::Relaxed))));
        active.sort_unstable();
        let mut i = 0;
        while i < self.retired.len() {
            let (old, last_snapshot) = &self.retired[i];
            let first = active.partition_point(|&v| v < old.first_snapshot);
            if active.get(first).is_some_and(|v| v <= last_snapshot) {
                i += 1;
            } else {
                let (old, _) = self.retired.swap_remove(i);
                dropped.push(old.structure);
            }
        }
    }

    fn mark(&mut self, va: u64) {
        if let Some(slot) = remap_row(&self.slots, va) {
            self.uploads.touch(slot);
            self.slots[slot][1] |= REMAP_ROW_LEFT;
        }
    }

    fn patch(&mut self, left: &BTreeMap<u64, S>) -> bool {
        self.changes.iter().all(|va| {
            let value = self.visible.get(va).map(|r| {
                let marked = left.get(va).is_some_and(|s| r.structure.same_as(s));
                if marked {
                    r.bda | REMAP_ROW_LEFT
                } else {
                    r.bda
                }
            });
            update_row(&mut self.slots, &mut self.uploads, *va, value)
        })
    }

    fn fill<T: Table>(&mut self, left: &BTreeMap<u64, S>, unplaced: &mut u64, table: &T) -> u64 {
        let cap = table.cap();
        if !self.valid || self.cap != cap {
            if self.rebuild || self.cap != cap || self.unplaced != 0 || !self.patch(left) {
                self.slots.clear();
                self.slots.resize(cap as usize, [0u64; 2]);
                self.uploads.reset(self.slots.len());
                let rows = self.visible.iter().map(|(&va, r)| (va, r.bda));
                self.unplaced = hash_remap_rows(&mut self.slots, rows);
                for (&va, s) in left {
                    if self.has(va, s) {
                        self.mark(va);
                    }
                }
            }
            self.rebuild = false;
            self.changes.clear();
            if !self.valid {
                self.snapshot += 1;
            }
            self.cap = cap;
            self.valid = true;
        }
        table.write(&self.slots, &self.uploads);
        *unplaced += self.unplaced as u64;
        self.snapshot
    }
}

/// A table is filled at submission with BLASes submitted before it and those recorded earlier in its own submission.
pub(crate) struct Ledger<S, T> {
    pending: Vec<Entry<T>>,
    /// The top trees that keep what they name: rays reach it through them long after their build.
    tops: Vec<Weak<Named>>,
    left: BTreeMap<u64, S>,
    recorded: HashMap<VkCommandBuffer, Recording<S, T>>,
    unplaced: u64,
    dead: Vec<S>,
    read: Vec<Tail>,
    cache: FillCache<S>,
    clock: u64,
}

impl<S, T> Default for Ledger<S, T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            tops: Vec::new(),
            left: BTreeMap::new(),
            recorded: HashMap::new(),
            unplaced: 0,
            dead: Vec::new(),
            read: Vec::new(),
            cache: FillCache::default(),
            clock: 0,
        }
    }
}

fn named(top: &Weak<Named>, resolved: u64) -> u64 {
    if let Some(top) = top.upgrade() {
        top.0.store(resolved, Ordering::Relaxed);
    }
    resolved
}

fn ended<S: Structure>(left: &mut BTreeMap<u64, S>, va: u64, old: &S, dead: &mut Vec<S>) {
    if left.get(&va).is_some_and(|s| s.same_as(old)) {
        dead.extend(left.remove(&va));
    }
}

impl<S: Structure, T: Table> Ledger<S, T> {
    pub(crate) fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn note(&mut self, cmd: VkCommandBuffer, turn: u64, step: Step<S, T>) {
        let r = self.recorded.entry(cmd).or_insert_with(|| Recording { turn, steps: Vec::new(), given: None });
        if r.turn != turn {
            *r = Recording { turn, steps: Vec::new(), given: None };
        }
        r.steps.push(step);
    }

    pub(crate) fn built(&mut self, cmd: VkCommandBuffer, turn: u64, va: u64, s: S) -> u64 {
        let recorded = self.tick();
        if turn != 0 {
            self.note(cmd, turn, Step::Built(va, s));
        } else {
            self.cache.built(va, &s, &mut self.left, &mut self.dead);
        }
        recorded
    }

    /// Sets `sent` once the list is submitted.
    pub(super) fn when_sent(&mut self, cmd: VkCommandBuffer, turn: u64, sent: Arc<AtomicBool>) {
        if turn != 0 {
            return self.note(cmd, turn, Step::Sent(sent));
        }
        sent.store(true, Ordering::Relaxed);
    }

    pub(crate) fn unbuilt(&mut self, cmd: VkCommandBuffer, turn: u64, va: u64) {
        if turn != 0 {
            return self.note(cmd, turn, Step::Unbuilt(va));
        }
        self.cache.unbuilt(va, &mut self.left, &mut self.dead);
    }

    pub(crate) fn freed(&mut self, start: u64, len: u64) -> u64 {
        self.cache.remove_range(start, len);
        if !self.left.is_empty() {
            self.dead.extend(take_range(&mut self.left, start, len).into_iter().map(|(_, s)| s));
        }
        for r in self.recorded.values_mut() {
            r.steps.retain(|step| !matches!(step, Step::Built(va, _) if range_contains(start, len, *va)));
        }
        self.tick()
    }

    /// The title left the structure `s` at `va` behind: rows naming it are marked `REMAP_ROW_LEFT` until it stops standing there.
    pub(crate) fn left(&mut self, va: u64, s: S) {
        self.cache.changed(va);
        if self.cache.valid && self.cache.has(va, &s) {
            self.cache.mark(va);
        }
        if let Some(old) = self.left.insert(va, s) {
            self.dead.push(old);
        }
    }

    pub(crate) fn visible(&self) -> usize {
        self.cache.visible.len()
    }

    pub(super) fn standing(&self, cmd: VkCommandBuffer, turn: u64) -> impl Fn(u64) -> bool + '_ {
        let mut own = HashMap::new();
        if let Some(r) = self.recorded.get(&cmd).filter(|r| turn != 0 && r.turn == turn) {
            for step in &r.steps {
                match step {
                    Step::Built(va, _) => own.insert(*va, true),
                    Step::Unbuilt(va) => own.insert(*va, false),
                    Step::Tlas(..) | Step::Sent(_) => None,
                };
            }
        }
        let cache = &self.cache;
        move |va| {
            own.get(&va).copied().unwrap_or_else(|| {
                if cache.valid { remap_row(&cache.slots, va).is_some() } else { cache.visible.contains_key(&va) }
            })
        }
    }

    pub(crate) fn restamp(&mut self, va: u64, s: &S) {
        if self.cache.has(va, s)
            && let Some(r) = self.cache.visible.get_mut(&va)
        {
            r.bda = s.bda();
            self.cache.changed(va);
            self.cache.valid = false;
        }
    }

    pub(super) fn previous_tlas(&self, cmd: VkCommandBuffer, turn: u64) -> Option<&T> {
        let r = self.recorded.get(&cmd)?;
        match r.steps.iter().rfind(|step| !matches!(step, Step::Sent(_)))? {
            Step::Tlas(_, table, ..) if turn != 0 && r.turn == turn => Some(table),
            _ => None,
        }
    }

    /// Called once nothing in the build's recording can fail; the table is filled at submission and holds what it resolves until it ran.
    pub(crate) fn tlas(&mut self, cmd: VkCommandBuffer, turn: u64, tlas_va: u64, table: T, top: Option<&Arc<Named>>) {
        let recorded = self.tick();
        let top = top.map_or_else(Weak::new, |top| {
            let top = Arc::downgrade(top);
            if !self.tops.iter().any(|kept| kept.ptr_eq(&top)) {
                self.tops.push(Weak::clone(&top));
            }
            top
        });
        if turn != 0 {
            return self.note(cmd, turn, Step::Tlas(tlas_va, table, recorded, top));
        }
        let resolved = named(&top, self.cache.fill(&self.left, &mut self.unplaced, &table));
        self.pending.push(Entry {
            tlas_va,
            cmd,
            turn,
            table,
            resolved,
            readers: Readers::default(),
            recorded,
            filled: recorded,
            given: recorded,
            waited_us: 0,
            held: Holds::default(),
        });
    }

    pub(crate) fn given(&mut self, cmds: &[VkCommandBuffer], card: &impl Card) -> bool {
        let Self { recorded, clock, .. } = self;
        let mut now: Option<(u64, u64)> = None;
        for cmd in cmds {
            let Some(r) = recorded.get_mut(cmd) else { continue };
            if card.current(*cmd) != r.turn {
                continue;
            }
            let (tick, micros) = *now.get_or_insert_with(|| {
                *clock += 1;
                (*clock, card.micros())
            });
            r.given = Some(Given { tick, micros, held: Holds::default() });
        }
        now.is_some()
    }

    pub(crate) fn held(&mut self, cmds: &[VkCommandBuffer], by: Holds) {
        for cmd in cmds {
            if let Some(g) = self.recorded.get_mut(cmd).and_then(|r| r.given.as_mut()) {
                g.held = g.held.with(by);
            }
        }
    }

    pub(crate) fn waiting(&self) -> bool {
        !self.recorded.is_empty()
    }

    pub(crate) fn submitting(
        &mut self,
        lane: usize,
        cmds: &[VkCommandBuffer],
        point: u64,
        card: &impl Card,
    ) {
        let Self {
            pending,
            tops: _,
            left,
            recorded,
            unplaced,
            dead,
            read,
            cache,
            clock,
        } = self;
        let mut readers = Readers::default();
        readers.sent(lane, point);
        for &cmd in cmds {
            let Some(r) = recorded.get(&cmd) else { continue };
            if card.current(cmd) != r.turn {
                continue;
            }
            let mut running = None;
            for step in &r.steps {
                match step {
                    Step::Built(va, s) => cache.built(*va, s, left, dead),
                    Step::Unbuilt(va) => cache.unbuilt(*va, left, dead),
                    Step::Sent(sent) => sent.store(true, Ordering::Relaxed),
                    Step::Tlas(tlas_va, table, at_recording, top) => {
                        match pending.iter_mut().find(|e| e.recorded == *at_recording) {
                            // Sent again while the card may still read the table: it stays as
                            // it is, and this execution counts into the same tail, read after it.
                            Some(e) if *running.get_or_insert_with(|| {
                                e.readers.unclocked || !e.readers.passed(|l| card.reached(l))
                            }) => e.readers.sent(lane, point),
                            Some(e) => {
                                // The last execution finished and was not collected yet: its
                                // tail is read now, before the fill zeroes it.
                                read.push(e.tail());
                                e.resolved = named(top, cache.fill(left, unplaced, table));
                                e.readers = readers;
                                *clock += 1;
                                e.filled = *clock;
                                (e.given, e.waited_us, e.held) = Given::at_fill(r.given, card);
                            }
                            None => {
                                *clock += 1;
                                let (given, waited_us, held) = Given::at_fill(r.given, card);
                                pending.push(Entry {
                                    tlas_va: *tlas_va,
                                    cmd,
                                    turn: r.turn,
                                    table: table.clone(),
                                    resolved: named(top, cache.fill(left, unplaced, table)),
                                    readers,
                                    recorded: *at_recording,
                                    filled: *clock,
                                    given,
                                    waited_us,
                                    held,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    /// Rows that found no room in their table so far: instances on them count as missing.
    pub(crate) fn unplaced(&self) -> u64 {
        self.unplaced
    }

    /// A one-shot recording (turn 0) is the card's until its recorder lets go; one sent with no clock, until its command buffer is recorded again.
    #[cfg(test)]
    pub(crate) fn collect(&mut self, card: &impl Card) -> Vec<Tail> {
        self.collect_with_tables(card).0
    }

    pub(crate) fn collect_with_tables(&mut self, card: &impl Card) -> (Vec<Tail>, Vec<T>, Vec<S>) {
        let mut dropped = std::mem::take(&mut self.dead);
        self.recorded.retain(|&cmd, r| card.current(cmd) == r.turn);
        let mut stood = [None; sync::LANES];
        let mut reached = |lane: usize| *stood[lane].get_or_insert_with(|| card.reached(lane));
        let mut read = std::mem::take(&mut self.read);
        let mut tables = Vec::new();
        let finished = self.pending.extract_if(.., |e| {
            if e.turn == 0 {
                e.table.alone()
            } else {
                e.readers.passed(&mut reached)
                    && (!e.readers.unclocked || (card.current(e.cmd) != e.turn && e.table.alone()))
            }
        });
        for e in finished {
            read.push(e.tail());
            tables.push(e.table);
        }
        self.tops.retain(|top| top.strong_count() > 0);
        self.cache.collect(&self.pending, &self.tops, &mut dropped);
        (read, tables, dropped)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }
}

pub(crate) struct Shared<S, T> {
    ledger: pengvin_probe::Mutex<Ledger<S, T>>,
    waiting: std::sync::atomic::AtomicBool,
}

impl<S, T> Default for Shared<S, T> {
    fn default() -> Self {
        Self { ledger: pengvin_probe::Mutex::new(Ledger::default()), waiting: Default::default() }
    }
}

pub(crate) struct Locked<'a, S: Structure, T: Table> {
    guard: pengvin_probe::MutexGuard<'a, Ledger<S, T>>,
    waiting: &'a std::sync::atomic::AtomicBool,
}

impl<S: Structure, T: Table> Shared<S, T> {
    pub(crate) fn lock(&self) -> Locked<'_, S, T> {
        Locked { guard: self.ledger.lock().unwrap_or_else(|e| e.into_inner()), waiting: &self.waiting }
    }

    /// Whether any recording waits for its submission (without the lock: it may be just stale).
    pub(crate) fn waiting(&self) -> bool {
        self.waiting.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl<S: Structure, T: Table> std::ops::Deref for Locked<'_, S, T> {
    type Target = Ledger<S, T>;
    fn deref(&self) -> &Ledger<S, T> {
        &self.guard
    }
}

impl<S: Structure, T: Table> std::ops::DerefMut for Locked<'_, S, T> {
    fn deref_mut(&mut self) -> &mut Ledger<S, T> {
        &mut self.guard
    }
}

impl<S: Structure, T: Table> Drop for Locked<'_, S, T> {
    fn drop(&mut self) {
        self.waiting.store(self.guard.waiting(), std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use pengvin_probe::Mutex;

    use super::*;

    const CMD: VkCommandBuffer = 0x10;
    const TLAS: u64 = 0x1_0010_0000;

    #[derive(Clone, Default)]
    struct Fake(Arc<Mutex<Faked>>);

    #[derive(Default)]
    struct Faked {
        stats: RemapStats,
        rows: Vec<u64>,
        fills: usize,
    }

    impl Fake {
        fn counts(&self, missing: u32) {
            let s = &mut self.0.lock().unwrap().stats;
            s.misses += missing;
            s.missing += missing;
            s.first_missing.get_or_insert((0, 0x1_0004_0000));
        }

        fn rows(&self) -> Vec<u64> {
            self.0.lock().unwrap().rows.clone()
        }
    }

    impl Table for Fake {
        fn cap(&self) -> u32 {
            64
        }

        fn write(&self, slots: &[[u64; 2]], _: &RowUpdates) {
            let mut f = self.0.lock().unwrap();
            f.rows = slots.iter().map(|s| s[0]).filter(|&va| va != 0).collect();
            f.rows.sort_unstable();
            f.stats = RemapStats::default();
            f.fills += 1;
        }

        fn stats(&self) -> RemapStats {
            self.0.lock().unwrap().stats
        }

        fn alone(&self) -> bool {
            Arc::strong_count(&self.0) == 1
        }
    }

    impl Structure for Arc<u64> {
        fn bda(&self) -> u64 {
            **self
        }

        fn same_as(&self, other: &Self) -> bool {
            Arc::ptr_eq(self, other)
        }
    }

    #[derive(Default)]
    struct Done {
        turns: HashMap<VkCommandBuffer, u64>,
        lanes: HashMap<usize, u64>,
        micros: u64,
    }

    impl Done {
        fn rec(&mut self, cmd: VkCommandBuffer, turn: u64) -> &mut Self {
            self.turns.insert(cmd, turn);
            self
        }

        fn reach(&mut self, lane: usize, point: u64) {
            self.lanes.insert(lane, point);
        }
    }

    impl Card for Done {
        fn reached(&self, lane: usize) -> u64 {
            self.lanes.get(&lane).copied().unwrap_or(0)
        }

        fn current(&self, cmd: VkCommandBuffer) -> u64 {
            self.turns.get(&cmd).copied().unwrap_or(0)
        }

        fn micros(&self) -> u64 {
            self.micros
        }
    }

    #[test]
    fn a_table_is_not_read_while_its_recording_is_unfinished_though_its_pins_were_dropped() {
        let mut ledger: Ledger<Arc<u64>, Fake> = Ledger::default();
        let table = Fake::default();
        let pinned = table.clone();
        ledger.tlas(CMD, 1, TLAS, table.clone(), None);
        drop(pinned);
        let mut card = Done::default();
        card.rec(CMD, 1);
        ledger.submitting(0, &[CMD], 1, &card);
        assert!(ledger.collect(&card).is_empty(), "read before the card finished");
        assert_eq!(ledger.len(), 1);
        assert!(Arc::strong_count(&table.0) > 1, "the table left the ledger before the card finished");
        table.counts(1);
        card.reach(0, 1);
        let read = ledger.collect(&card);
        assert_eq!(read.len(), 1);
        assert_eq!((read[0].tlas_va, read[0].stats.missing), (TLAS, 1));
        assert_eq!(ledger.len(), 0);
    }

    #[test]
    fn a_tlas_holds_the_structures_it_resolved_until_its_recording_finished() {
        let mut ledger: Ledger<Arc<u64>, Fake> = Ledger::default();
        let blas = Arc::new(0x1_0000_0000u64);
        let freed = Arc::downgrade(&blas);
        ledger.built(CMD, 0, 0x1_0000_0000, Arc::clone(&blas));
        ledger.tlas(CMD, 1, TLAS, Fake::default(), None);
        let mut card = Done::default();
        card.rec(CMD, 1);
        ledger.submitting(0, &[CMD], 1, &card);
        ledger.freed(0x1_0000_0000, 1);
        drop(blas);
        ledger.collect(&card);
        assert!(freed.upgrade().is_some(), "the structure left before the card finished the build");
        card.reach(0, 1);
        ledger.collect(&card);
        assert!(freed.upgrade().is_none(), "the structure outlived its build's recording");
    }

    const LIST_A: VkCommandBuffer = 0xa0;
    const LIST_B: VkCommandBuffer = 0xb0;
    const X: u64 = 0x1_0000_0000;
    const Y: u64 = 0x1_0001_0000;

    fn blas(va: u64) -> Arc<u64> {
        Arc::new(va)
    }

    #[test]
    fn a_blas_recorded_after_the_tlas_but_submitted_before_it_is_in_its_table() {
        let mut ledger: Ledger<Arc<u64>, Fake> = Ledger::default();
        let table = Fake::default();
        ledger.tlas(LIST_A, 1, TLAS, table.clone(), None);
        ledger.built(LIST_B, 2, X, blas(X));
        let mut card = Done::default();
        card.rec(LIST_A, 1).rec(LIST_B, 2);
        ledger.submitting(0, &[LIST_B], 1, &card);
        ledger.submitting(0, &[LIST_A], 2, &card);
        assert_eq!(table.rows(), [X]);
    }

    #[test]
    fn a_blas_recorded_before_the_tlas_but_submitted_after_it_is_not_in_its_table() {
        let mut ledger: Ledger<Arc<u64>, Fake> = Ledger::default();
        let table = Fake::default();
        ledger.built(LIST_B, 1, X, blas(X));
        ledger.tlas(LIST_A, 2, TLAS, table.clone(), None);
        let mut card = Done::default();
        card.rec(LIST_B, 1).rec(LIST_A, 2);
        ledger.submitting(0, &[LIST_A], 1, &card);
        ledger.submitting(0, &[LIST_B], 2, &card);
        assert_eq!(table.rows(), Vec::<u64>::new());
    }

    #[test]
    fn a_structure_freed_or_unbuilt_before_the_tlas_is_submitted_is_not_in_its_table() {
        let mut ledger: Ledger<Arc<u64>, Fake> = Ledger::default();
        let mut card = Done::default();
        card.rec(LIST_B, 1).rec(LIST_A, 2);
        ledger.built(LIST_B, 1, X, blas(X));
        ledger.built(LIST_B, 1, Y, blas(Y));
        ledger.submitting(0, &[LIST_B], 1, &card);
        let table = Fake::default();
        ledger.tlas(LIST_A, 2, TLAS, table.clone(), None);
        ledger.freed(X, 1);
        ledger.unbuilt(LIST_B, 3, Y);
        card.rec(LIST_B, 3);
        ledger.submitting(1, &[LIST_B], 1, &card);
        ledger.submitting(0, &[LIST_A], 2, &card);
        assert_eq!(table.rows(), Vec::<u64>::new());
    }
}

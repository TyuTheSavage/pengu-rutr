
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use pengvin_probe::Mutex;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::context::VkQueueHandle;
use super::feed::Change;
use super::ffi::*;
use super::host::{ArenaFacts, ArenaMissing};

pub const SPAN: u64 = pengvin_linux::mem::SPACE.end as u64;

pub const IDLE: Duration = Duration::from_secs(2);

pub const CHUNK: u64 = 64 << 20;

const BIND_BLOCK: u64 = 2 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub memory: VkDeviceMemory,
    pub offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bind {
    pub at: u64,
    pub size: u64,
    pub piece: Option<Piece>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Copy {
    pub at: u64,
    pub size: u64,
    pub to: Piece,
}

/// The most holes the arena is cut around. With holes, the arena is sparse buffers at consecutive
/// card addresses, and title heaps are shown in the holes between them from RAM, which only the
/// title's own addresses reach.
pub const HOLES: usize = 3;

/// The most buffers the arena takes: one more than its holes, and one for each heap in a hole
/// the card holds after all.
const PARTS: usize = 8;

/// The arena's sparse buffers, by the offsets each one holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pieces {
    /// Each buffer's first and end offsets in the arena, in order; the first starts at 0, and a
    /// hole is the gap between one buffer's end and the next one's start.
    parts: [(u64, u64, VkBuffer); PARTS],
    count: usize,
}

impl Pieces {
    pub const fn whole(buffer: VkBuffer) -> Self {
        let mut parts = [(0, 0, VK_NULL_HANDLE); PARTS];
        parts[0] = (0, u64::MAX, buffer);
        Self { parts, count: 1 }
    }

    /// `parts` in offset order, each `(first, end, buffer)`, the first from 0; the last one's end
    /// is as far as the arena reaches.
    pub fn split(parts: &[(u64, u64, VkBuffer)]) -> Self {
        assert!(!parts.is_empty() && parts.len() <= HOLES + 1, "{} arena buffers", parts.len());
        let mut all = Self::whole(parts[0].2);
        all.parts[..parts.len()].copy_from_slice(parts);
        all.count = parts.len();
        all
    }

    /// Whether the arena is cut around holes.
    pub fn cut(&self) -> bool {
        self.count > 1
    }

    pub fn buffers(&self) -> impl Iterator<Item = VkBuffer> + '_ {
        self.parts[..self.count].iter().map(|&(_, _, buffer)| buffer)
    }

    /// The buffer that holds `len` bytes at `offset`, and their offset in it; a range that
    /// reaches into a hole is in none.
    pub fn place(&self, offset: u64, len: u64) -> Result<(VkBuffer, u64), VkResult> {
        let end = offset.checked_add(len).ok_or(VK_ERROR_MEMORY_MAP_FAILED)?;
        self.parts[..self.count]
            .iter()
            .find(|&&(first, last, _)| first <= offset && end <= last)
            .map(|&(first, _, buffer)| (buffer, offset - first))
            .ok_or(VK_ERROR_MEMORY_MAP_FAILED)
    }

    pub fn reach(&self, offset: u64, len: u64) -> Option<(VkBuffer, u64, u64)> {
        self.parts[..self.count]
            .iter()
            .find(|&&(first, last, _)| first <= offset && offset < last)
            .map(|&(first, last, buffer)| (buffer, offset - first, len.min(last - offset)))
    }

    /// `len` bytes at `offset`, cut where they cross from one buffer into the next: each
    /// `(buffer, offset in it, bytes of the range before it, len)`, in order. Refused if any byte
    /// is in a hole.
    pub fn spread(
        &self,
        offset: u64,
        len: u64,
    ) -> Result<impl Iterator<Item = (VkBuffer, u64, u64, u64)> + '_, VkResult> {
        let end = offset.checked_add(len).ok_or(VK_ERROR_MEMORY_MAP_FAILED)?;
        if len == 0 {
            self.place(offset, 0)?;
        }
        let mut reached = offset;
        for &(first, last, _) in &self.parts[..self.count] {
            if first <= reached && reached < last {
                reached = end.min(last);
            }
        }
        if reached < end {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        Ok(self.parts[..self.count].iter().filter_map(move |&(first, last, buffer)| {
            let lo = offset.max(first);
            let hi = end.min(last);
            (lo < hi).then(|| (buffer, lo - first, lo - offset, hi - lo))
        }))
    }

    /// Whether these buffers came after `older`'s: a hole filled since only adds one.
    pub fn newer_than(&self, older: &Self) -> bool {
        self.count > older.count
    }

    /// The holes between the buffers, in order.
    fn holes(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.parts[..self.count].windows(2).map(|pair| (pair[0].1, pair[1].0))
    }

    /// Whether `first..end` is all in one hole.
    fn in_hole(&self, first: u64, end: u64) -> bool {
        self.hole(first, end).is_some()
    }

    /// The part before the hole `first..end` is in.
    fn hole(&self, first: u64, end: u64) -> Option<usize> {
        (first < end)
            .then(|| self.parts[..self.count].windows(2).position(|pair| pair[0].1 <= first && end <= pair[1].0))
            .flatten()
    }

    /// Puts `buffer` at `first..end`, in a hole; false if that is not all in one hole, or the
    /// arena has as many buffers as it takes.
    fn fill(&mut self, first: u64, end: u64, buffer: VkBuffer) -> bool {
        let Some(before) = self.hole(first, end) else {
            return false;
        };
        if self.count == PARTS {
            return false;
        }
        self.parts.copy_within(before + 1..self.count, before + 2);
        self.parts[before + 1] = (first, end, buffer);
        self.count += 1;
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PoolPage {
    pub pool: u64,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Renewal {
    Discard,
    Copy,
}

struct Held {
    piece: Piece,
    pool: Option<PoolPage>,
    stale: Option<(Instant, Renewal)>,
}

struct Shared {
    piece: Piece,
    pages: BTreeSet<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreshPage {
    page: u64,
    piece: Piece,
    pool: Option<PoolPage>,
    copied: bool,
    allocated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DemotedPage {
    page: u64,
    old_pool: PoolPage,
}

#[derive(Debug, Default)]
pub(super) struct Plan {
    retire: HashMap<u64, (Instant, Renewal)>,
    fresh: Vec<FreshPage>,
    reclaimed: Vec<u64>,
    demoted: Vec<DemotedPage>,
    promoted: Vec<(u64, PoolPage)>,
    /// `(at, from, len)` in bytes, one for each other holder of the piece `at` is bound to: a
    /// holder that hid a slice, or left in this bind, still has the shadow of what was sent there.
    joined: Vec<(u64, u64, u64)>,
    cleared: Vec<u64>,
    pub behind_lanes: bool,
}

impl Plan {
    pub fn needs_bind(&self) -> bool {
        !self.fresh.is_empty() || !self.cleared.is_empty()
    }

    /// Every `Fresh` comes before every `Joined`, so a page bound anew forgets what it showed
    /// before and only then takes its holders' shadows.
    fn changes(&self, page: u64) -> impl Iterator<Item = Change> + '_ {
        let fresh = self
            .fresh
            .iter()
            .filter(|f| !f.copied)
            .map(move |f| Change::Fresh(f.page * page, page));
        let joined = self
            .joined
            .iter()
            .map(|&(at, from, len)| Change::Joined { at, from, len });
        let taken = self
            .cleared
            .iter()
            .map(move |&at| Change::Taken(at * page, page));
        fresh.chain(joined).chain(taken)
    }

    pub fn copies(&self, page: u64) -> Vec<Copy> {
        self.fresh
            .iter()
            .filter(|f| f.copied)
            .map(|f| Copy {
                at: f.page * page,
                size: page,
                to: f.piece,
            })
            .collect()
    }

    pub fn binds(&self, page: u64) -> Vec<Bind> {
        let mut pages: Vec<(u64, Option<Piece>)> = self
            .fresh
            .iter()
            .map(|f| (f.page, Some(f.piece)))
            .collect();
        pages.extend(self.cleared.iter().map(|&at| (at, None)));
        pages.sort_unstable_by_key(|&(at, _)| at);
        let mut binds: Vec<Bind> = Vec::new();
        for (index, piece) in pages {
            let at = index * page;
            if let Some(last) = binds.last_mut()
                && last.at + last.size == at
                && !at.is_multiple_of(BIND_BLOCK)
                && match (last.piece, piece) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.memory == b.memory && a.offset + last.size == b.offset,
                    _ => false,
                }
            {
                last.size += page;
            } else {
                binds.push(Bind {
                    at,
                    size: page,
                    piece,
                });
            }
        }
        binds
    }
}

/// The arena's pieces (64 KiB each) by list. `held` has one `(title address, stale)` for each held
/// piece: a piece shared by pool pages is told once, at its lowest address; `stale` means the
/// title unmapped it and it waits out the idle window.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    pub chunks: u64,
    pub free: u64,
    pub leaving: u64,
    pub pooled: u64,
    pub held: Vec<(u64, bool)>,
    /// Imports of the title's RAM, and their bytes (shared mode).
    pub imports: u64,
    pub imported_bytes: u64,
    pub home_bytes: u64,
    pub wait: Duration,
    pub copy: Duration,
}

impl Footprint {
    pub fn in_no_list(&self) -> u64 {
        self.chunks.saturating_sub(self.held.len() as u64 + self.free + self.leaving)
    }

    /// `[held, stale]` for each of `buckets` buckets of title addresses.
    pub fn by_bucket(&self, buckets: usize, bucket: impl Fn(u64) -> usize) -> Vec<[u64; 2]> {
        let mut rows = vec![[0; 2]; buckets];
        for &(at, stale) in &self.held {
            let row = &mut rows[bucket(at).min(buckets.saturating_sub(1))];
            row[0] += 1;
            row[1] += u64::from(stale);
        }
        rows
    }
}

/// What `Table::footprint` copies under the lock: each held page as `(title address, pool page,
/// stale)`, in address order. `split` groups the pool-backed ones outside it.
pub struct Counted {
    chunks: u64,
    free: u64,
    leaving: u64,
    pooled: u64,
    imports: u64,
    imported_bytes: u64,
    home_bytes: u64,
    pages: Vec<(u64, Option<PoolPage>, bool)>,
}

impl Counted {
    pub fn split(self) -> Footprint {
        let mut held = Vec::with_capacity(self.pages.len());
        let mut shared: HashMap<PoolPage, (u64, bool)> = HashMap::new();
        for (at, pool, stale) in self.pages {
            match pool {
                None => held.push((at, stale)),
                Some(pool) => {
                    let piece = shared.entry(pool).or_insert((at, true));
                    piece.1 &= stale;
                }
            }
        }
        held.extend(shared.into_values());
        Footprint {
            chunks: self.chunks,
            free: self.free,
            leaving: self.leaving,
            pooled: self.pooled,
            held,
            imports: self.imports,
            imported_bytes: self.imported_bytes,
            home_bytes: self.home_bytes,
            wait: Duration::ZERO,
            copy: Duration::ZERO,
        }
    }
}

struct Table {
    page: u64,
    idle: Duration,
    held: BTreeMap<u64, Held>,
    shared: HashMap<PoolPage, Shared>,
    unmapped: VecDeque<(Instant, u64)>,
    free: Vec<Piece>,
    leaving: VecDeque<(u64, Piece)>,
    chunks: HashMap<VkDeviceMemory, usize>,
    imports: HashMap<VkDeviceMemory, Import>,
    /// The import of each `(pool, chunk offset)`.
    homes: HashMap<(u64, u64), VkDeviceMemory>,
    past: Option<Option<Instant>>,
}

/// The chunk offset of a card home, which is a whole pool and stays in `Table::homes` while it lives.
const WHOLE: u64 = u64::MAX;

/// One [`CHUNK`] of a pool's RAM, or what there is of it, imported; or a card home.
struct Import {
    home: (u64, u64),
    bytes: u64,
    /// The pool pages in `shared` that point into it.
    held: usize,
    /// The bind that took the last of them.
    left: u64,
}

/// Where a pool's bytes are in the pools' file.
pub(super) struct PoolFile {
    pub fd: Arc<OwnedFd>,
    pub start: u64,
    pub bytes: u64,
}

pub(super) struct Grant {
    pub from: u64,
    pub end: u64,
    pub pool: Option<PoolPage>,
}

#[derive(Default)]
pub(super) struct Batch {
    pub give: Vec<(u64, u64)>,
    pub changes: Vec<Change>,
    pub grants: Vec<Grant>,
    pub retire: Vec<(std::ops::Range<u64>, Renewal)>,
    /// Unbinds what no address shows now, not once it has been idle.
    pub clear: bool,
    /// The pool of each grant, in shared mode.
    pub files: HashMap<u64, PoolFile>,
}

impl Table {
    fn new(page: u64, idle: Duration) -> Self {
        Self {
            page,
            idle,
            held: BTreeMap::new(),
            shared: HashMap::new(),
            unmapped: VecDeque::new(),
            free: Vec::new(),
            leaving: VecDeque::new(),
            chunks: HashMap::new(),
            imports: HashMap::new(),
            homes: HashMap::new(),
            past: None,
        }
    }

    fn settled(&self, since: Instant) -> bool {
        self.past.flatten().is_some_and(|at| since <= at)
    }

    pub fn page(&self) -> u64 {
        self.page
    }

    pub fn footprint(&self) -> Counted {
        let pages = self
            .held
            .iter()
            .map(|(page, held)| (page * self.page, held.pool, held.stale.is_some()))
            .collect();
        let of = |card_home: bool| self.imports.values().filter(move |import| (import.home.1 == WHOLE) == card_home).map(|import| import.bytes);
        Counted {
            chunks: self.chunks.values().sum::<usize>() as u64,
            free: self.free.len() as u64,
            leaving: self.leaving.iter().filter(|(_, piece)| !self.imports.contains_key(&piece.memory)).count() as u64,
            pooled: self.shared.len() as u64,
            imports: of(false).count() as u64,
            imported_bytes: of(false).sum(),
            home_bytes: of(true).sum(),
            pages,
        }
    }

    fn retirements(&self, batch: &Batch, now: Instant) -> HashMap<u64, (Instant, Renewal)> {
        let mut changes = HashMap::new();
        for (pages, kind) in &batch.retire {
            for (&page, held) in self.held.range(pages.clone()) {
                let since = held.stale.map_or(now, |(since, _)| since);
                changes.insert(page, (since, *kind));
            }
        }
        changes
    }

    fn retire(&mut self, changes: HashMap<u64, (Instant, Renewal)>) {
        for (page, stale) in changes {
            if let Some(held) = self.held.get_mut(&page)
                && held.stale.replace(stale).is_none()
            {
                self.unmapped.push_back((stale.0, page));
            }
        }
    }

    pub fn stock(&mut self, memory: VkDeviceMemory, bytes: u64) {
        let count = (bytes / self.page) as usize;
        *self.chunks.entry(memory).or_insert(0) += count;
        let pieces = (0..bytes / self.page).rev();
        self.free.extend(pieces.map(|k| Piece {
            memory,
            offset: k * self.page,
        }));
    }

    pub fn oldest_leaving(&self) -> Option<u64> {
        self.leaving.front().map(|&(value, _)| value)
    }

    pub fn reclaim_chunks(&mut self, keep_spare: usize) -> Vec<VkDeviceMemory> {
        if self.chunks.len() <= keep_spare {
            return Vec::new();
        }
        let mut counts: HashMap<VkDeviceMemory, usize> = HashMap::new();
        for piece in &self.free {
            *counts.entry(piece.memory).or_insert(0) += 1;
        }
        let mut empty: Vec<VkDeviceMemory> = self
            .chunks
            .iter()
            .filter_map(|(&mem, &total)| {
                (total > 0 && counts.get(&mem).copied() == Some(total)).then_some(mem)
            })
            .collect();
        if empty.len() <= keep_spare {
            return Vec::new();
        }
        empty.sort_unstable();
        let drop_count = empty.len() - keep_spare;
        let freed: Vec<VkDeviceMemory> = empty.into_iter().take(drop_count).collect();
        for &mem in &freed {
            self.chunks.remove(&mem);
        }
        self.free.retain(|piece| !freed.contains(&piece.memory));
        freed
    }

    /// The imports the card is done with, to be freed; `picked` are pages a plan under way points into.
    fn settle(&mut self, reached: u64, picked: &[FreshPage]) -> Vec<VkDeviceMemory> {
        let mut gone = Vec::new();
        while let Some(&(value, piece)) = self.leaving.front() {
            if value > reached {
                break;
            }
            self.leaving.pop_front();
            let Some(import) = self.imports.get(&piece.memory) else {
                self.free.push(piece);
                continue;
            };
            let alive = import.home.1 == WHOLE && self.homes.contains_key(&import.home);
            if import.held == 0 && !alive && import.left == value && !picked.iter().any(|f| f.piece.memory == piece.memory) {
                self.homes.remove(&import.home);
                self.imports.remove(&piece.memory);
                gone.push(piece.memory);
            }
        }
        gone
    }

    /// Where pool page `at` is: in its card home, or in the title's own RAM, importing its chunk the first time.
    fn home(&mut self, at: PoolPage, file: &PoolFile, picked: &[FreshPage], card: &mut impl Card) -> Result<Piece, VkResult> {
        if let Some(&memory) = self.homes.get(&(at.pool, WHOLE)) {
            return Ok(Piece { memory, offset: at.offset });
        }
        let chunk = at.offset / CHUNK * CHUNK;
        let home = (at.pool, chunk);
        let memory = match self.homes.get(&home) {
            Some(&memory) => memory,
            None => {
                let bytes = CHUNK.min(file.bytes - chunk);
                let memory = loop {
                    match card.import_ram(file.fd.as_raw_fd(), file.start + chunk, bytes, self.leaving.is_empty()) {
                        // What is already leaving may be what there is no RAM for.
                        Err(VK_ERROR_OUT_OF_HOST_MEMORY) if !self.leaving.is_empty() => {
                            let reached = card.wait_for(self.leaving[0].0)?;
                            self.settle(reached, picked).into_iter().for_each(|gone| card.free_memory(gone));
                        }
                        made => break made?,
                    }
                };
                self.imports.insert(memory, Import { home, bytes, held: 0, left: 0 });
                self.homes.insert(home, memory);
                memory
            }
        };
        Ok(Piece { memory, offset: at.offset - chunk })
    }

    pub fn plan_with_card(
        &mut self,
        batch: &Batch,
        now: Instant,
        card: &mut impl Card,
    ) -> Result<Plan, VkResult> {
        let mut plan = Plan {
            retire: self.retirements(batch, now),
            ..Plan::default()
        };
        // The title's own RAM holds what the card wrote, so nothing is ever copied.
        let shared = card.shared();
        let mut wanted: Vec<(u64, Option<PoolPage>, bool)> = Vec::new();
        let mut reclaimed: Vec<(u64, PoolPage)> = Vec::new();
        let mut demoting: Vec<(u64, PoolPage)> = Vec::new();
        let mut promoting: Vec<(u64, PoolPage)> = Vec::new();
        let mut renewed: HashSet<PoolPage> = HashSet::new();
        let has_other_holder = |table: &Table, pool: PoolPage, page: u64| -> bool {
            table
                .shared
                .get(&pool)
                .is_some_and(|s| s.pages.iter().any(|&p| p != page))
        };
        for &Grant { from, end, pool: wanted_pool } in &batch.grants {
            let page = from / self.page;
            let held = self.held.get(&page);
            let stale = plan.retire.get(&page).copied().or_else(|| held?.stale);
            match held {
                Some(held) if stale.is_none() && held.pool == wanted_pool => {
                    if let Some(shared) = wanted_pool.and_then(|pool| self.shared.get(&pool)) {
                        let shift = from - page * self.page;
                        for &other in shared.pages.iter().filter(|&&p| p != page) {
                            plan.joined
                                .push((from, other * self.page + shift, end - from));
                        }
                    }
                }
                Some(held) if stale.is_none() && held.pool.is_none() => {
                    if let Some(pool) = wanted_pool {
                        promoting.push((page, pool));
                    }
                }
                Some(held)
                    if stale.is_none()
                        && wanted_pool.is_none()
                        && held
                            .pool
                            .is_some_and(|p| !has_other_holder(self, p, page)) =>
                {
                    if let Some(old_pool) = held.pool {
                        demoting.push((page, old_pool));
                    }
                }
                Some(held)
                    if held.pool.is_some()
                        && held.pool == wanted_pool
                        && held
                            .pool
                            .is_some_and(|p| has_other_holder(self, p, page)) =>
                {
                    if let Some(pool) = wanted_pool {
                        reclaimed.push((page, pool));
                    }
                }
                Some(held) => {
                    plan.behind_lanes |= !stale.is_some_and(|(since, _)| self.settled(since));
                    let copy_if_new = !shared
                        && (matches!(stale, Some((_, Renewal::Copy))) || (stale.is_none() && wanted_pool.is_none()));
                    if let Some(pool) = held.pool.filter(|&p| Some(p) == wanted_pool) {
                        renewed.insert(pool);
                    }
                    wanted.push((page, wanted_pool, copy_if_new));
                }
                None => wanted.push((page, wanted_pool, false)),
            }
        }
        let asked: HashSet<PoolPage> = wanted.iter().filter_map(|&(_, pool, _)| pool).collect();
        demoting.sort_unstable_by_key(|&(page, _)| page);
        demoting.dedup_by_key(|&mut (page, _)| page);
        for (page, old_pool) in demoting {
            if asked.contains(&old_pool) {
                // Another address takes the piece, so this one copies out of it.
                plan.behind_lanes = true;
                wanted.push((page, None, true));
            } else {
                plan.demoted.push(DemotedPage { page, old_pool });
            }
        }

        // Each pool page asked for in this batch: its piece (`None` until one is allocated) and
        // the pages whose shadows every other address bound to it takes. A new piece's is the
        // page whose bytes are copied into it, if any.
        let mut decided: HashMap<PoolPage, (Option<Piece>, Vec<u64>)> = HashMap::new();
        promoting.sort_unstable_by_key(|&(page, _)| page);
        promoting.dedup_by_key(|&mut (page, _)| page);
        for (page, pool) in promoting {
            let kept = self.shared.contains_key(&pool) && !renewed.contains(&pool);
            // Rebinding a private page to a piece the pool page already has would drop what the
            // card wrote through it, so it stays private.
            if kept || decided.contains_key(&pool) {
                continue;
            }
            decided.insert(pool, (Some(self.held[&page].piece), vec![page]));
            plan.promoted.push((page, pool));
        }
        wanted.sort_unstable_by_key(|&(page, _, _)| page);
        wanted.dedup_by_key(|&mut (page, _, _)| page);
        reclaimed.sort_unstable_by_key(|&(page, _)| page);
        reclaimed.dedup_by_key(|&mut (page, _)| page);

        for &(page, pool) in &reclaimed {
            plan.reclaimed.push(page);
            if let Some(shared) = self.shared.get(&pool) {
                for &other in shared.pages.iter().filter(|&&p| p != page) {
                    plan.joined
                        .push((page * self.page, other * self.page, self.page));
                }
            }
        }

        let mut copying: HashSet<PoolPage> = HashSet::new();
        for &(page, pool, copy_if_new) in &wanted {
            let Some(pool) = pool else { continue };
            let kept = self.shared.get(&pool).filter(|_| !renewed.contains(&pool));
            let decision = decided.entry(pool).or_insert_with(|| match kept {
                Some(shared) => (Some(shared.piece), shared.pages.iter().copied().collect()),
                None => (None, Vec::new()),
            });
            // Only the first page copied into a new shared piece keeps what the card wrote
            // through it: keeping every one would take a copy per range.
            if copy_if_new && decision.0.is_none() && copying.insert(pool) {
                decision.1 = vec![page];
            }
        }
        for &(page, pool, copy_if_new) in &wanted {
            let own = [page];
            let (known, sources) = match pool.and_then(|pool| decided.get(&pool)) {
                Some((known, sources)) => (*known, sources.as_slice()),
                None => (None, &own[..]),
            };
            let copied = copy_if_new && sources == own;
            for &from in sources.iter().filter(|&&from| from != page) {
                plan.joined
                    .push((page * self.page, from * self.page, self.page));
            }
            let (piece, allocated) = match known {
                Some(piece) => (piece, false),
                None => {
                    let made = match pool.filter(|_| shared) {
                        Some(at) => self.home(at, &batch.files[&at.pool], &plan.fresh, card).map(|piece| (piece, false)),
                        None => self.piece(card).map(|piece| (piece, true)),
                    };
                    match made {
                        Ok(made) => made,
                        Err(result) => {
                            self.undo(plan);
                            return Err(result);
                        }
                    }
                }
            };
            if let Some(decision) = pool.and_then(|pool| decided.get_mut(&pool)) {
                decision.0 = Some(piece);
            }
            plan.fresh.push(FreshPage {
                page,
                piece,
                pool,
                copied,
                allocated,
            });
        }
        let due = self.unmapped.iter().copied().chain(
            plan.retire.iter().filter_map(|(&page, &(since, _))| {
                self.held[&page].stale.is_none().then_some((since, page))
            }),
        );
        for (since, page) in due {
            if !batch.clear && now.saturating_duration_since(since) < self.idle {
                break;
            }
            let settled = self.settled(since);
            if !batch.clear && !settled && self.past.is_some() {
                break;
            }
            let idle = plan.retire.get(&page).is_some_and(|&(when, _)| when == since)
                || self.held.get(&page).is_some_and(|held| held.stale.is_some_and(|(since_old, _)| since_old == since));
            if idle
                && wanted.binary_search_by_key(&page, |&(p, _, _)| p).is_err()
                && reclaimed.binary_search_by_key(&page, |&(p, _)| p).is_err()
            {
                plan.behind_lanes |= !settled;
                plan.cleared.push(page);
            }
        }
        plan.cleared.sort_unstable();
        plan.cleared.dedup();
        Ok(plan)
    }

    fn piece(&mut self, card: &mut impl Card) -> Result<Piece, VkResult> {
        if self.free.is_empty() {
            let bytes = CHUNK.div_ceil(self.page) * self.page;
            match card.memory(bytes) {
                Ok(memory) => self.stock(memory, bytes),
                Err(VK_ERROR_DEVICE_LOST) => return Err(VK_ERROR_DEVICE_LOST),
                Err(result) => {
                    while self.free.is_empty() {
                        let leaving_at = self.oldest_leaving().ok_or(result)?;
                        let reached = card.wait_for(leaving_at)?;
                        self.settle(reached, &[]);
                    }
                }
            }
        }
        self.free.pop().ok_or(VK_ERROR_OUT_OF_DEVICE_MEMORY)
    }

    fn release(&mut self, page: u64, old: Held, value: u64, left: &mut Vec<PoolPage>) {
        match old.pool {
            Some(pool) => {
                if let Some(shared) = self.shared.get_mut(&pool) {
                    shared.pages.remove(&page);
                }
                left.push(pool);
            }
            None => self.leaving.push_back((value, old.piece)),
        }
    }

    fn attach(&mut self, pool: PoolPage, page: u64, piece: Piece, value: u64) {
        match self.shared.entry(pool) {
            Entry::Occupied(mut entry) if entry.get().piece == piece => {
                entry.get_mut().pages.insert(page);
            }
            Entry::Occupied(mut entry) => {
                debug_assert!(entry.get().pages.is_empty());
                let shared = Shared {
                    piece,
                    pages: BTreeSet::from([page]),
                };
                let old = std::mem::replace(entry.get_mut(), shared);
                self.leaving.push_back((value, old.piece));
            }
            Entry::Vacant(entry) => {
                entry.insert(Shared {
                    piece,
                    pages: BTreeSet::from([page]),
                });
                if let Some(import) = self.imports.get_mut(&piece.memory) {
                    import.held += 1;
                }
            }
        }
    }

    /// `plan` was bound by the bind with `value` on the arena's clock. Every page lets go of what
    /// it held before any takes its new piece, so a shared piece retires only once no page of
    /// the batch holds it.
    pub fn done(&mut self, plan: Plan, value: u64) {
        self.retire(plan.retire);
        let mut left = Vec::new();
        for f in &plan.fresh {
            let next = Held {
                piece: f.piece,
                pool: f.pool,
                stale: None,
            };
            if let Some(old) = self.held.insert(f.page, next) {
                self.release(f.page, old, value, &mut left);
            }
        }
        for &page in &plan.cleared {
            if let Some(old) = self.held.remove(&page) {
                self.release(page, old, value, &mut left);
            }
        }
        for f in &plan.fresh {
            if let Some(pool) = f.pool {
                self.attach(pool, f.page, f.piece, value);
            }
        }
        for &(page, pool) in &plan.promoted {
            if let Some(held) = self.held.get_mut(&page) {
                held.pool = Some(pool);
                let piece = held.piece;
                self.attach(pool, page, piece, value);
            }
        }
        for page in plan.reclaimed {
            if let Some(held) = self.held.get_mut(&page) {
                held.stale = None;
            }
        }
        for d in plan.demoted {
            if let Some(held) = self.held.get_mut(&d.page) {
                held.pool = None;
            }
            if let Some(shared) = self.shared.get_mut(&d.old_pool) {
                shared.pages.remove(&d.page);
                if shared.pages.is_empty() {
                    self.shared.remove(&d.old_pool);
                }
            }
        }
        for pool in left {
            if let Entry::Occupied(entry) = self.shared.entry(pool)
                && entry.get().pages.is_empty()
            {
                let piece = entry.remove().piece;
                if let Some(import) = self.imports.get_mut(&piece.memory) {
                    import.held -= 1;
                    if import.held > 0 {
                        continue;
                    }
                    import.left = value;
                }
                self.leaving.push_back((value, piece));
            }
        }
        while let Some(&(since, page)) = self.unmapped.front() {
            if self
                .held
                .get(&page)
                .is_some_and(|held| held.stale.is_some_and(|(when, _)| when == since))
            {
                break;
            }
            self.unmapped.pop_front();
        }
        debug_assert_eq!(self.pieces(), self.in_use());
    }

    pub fn undo(&mut self, plan: Plan) {
        self.free.extend(
            plan.fresh
                .into_iter()
                .rev()
                .filter(|f| f.allocated)
                .map(|f| f.piece),
        );
    }

    pub fn undo_at(&mut self, plan: Plan, value: u64) {
        for f in plan.fresh {
            if f.allocated {
                self.leaving.push_back((value, f.piece));
            }
        }
    }

    #[cfg(test)]
    pub fn bound(&self, at: u64) -> Option<Piece> {
        self.held.get(&(at / self.page)).map(|held| held.piece)
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        (self.held.len(), self.free.len(), self.leaving.len())
    }

    pub fn pieces(&self) -> usize {
        let private = self.held.values().filter(|h| h.pool.is_none()).count();
        private + self.shared.len()
    }

    fn in_use(&self) -> usize {
        if !self.imports.is_empty() {
            return self.imports.values().map(|import| import.held).sum();
        }
        self.chunks.values().sum::<usize>() - self.free.len() - self.leaving.len()
    }
}

pub trait Card {
    fn memory(&mut self, bytes: u64) -> Result<VkDeviceMemory, VkResult>;

    fn free_memory(&mut self, _memory: VkDeviceMemory) {}

    fn wait_for(&mut self, _value: u64) -> Result<u64, VkResult> {
        Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
    }

    fn copy(
        &mut self,
        copies: &[Copy],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<(), VkResult>;

    fn bind(
        &mut self,
        binds: &[Bind],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<(), VkResult>;

    fn reached(&self) -> Result<u64, VkResult>;

    fn now(&self) -> Instant;

    /// Releases what was freed and the card is done with, without waiting.
    fn retire_done(&mut self) {}

    fn past(&mut self, _now: Instant) -> Option<Option<Instant>> {
        None
    }

    /// Whether pool pages are bound to imports of the title's own RAM, as [`crate::um::shared`].
    fn shared(&self) -> bool {
        false
    }

    /// Imports `len` bytes of `fd` from `start` as memory the arena binds; `free_memory` releases it. RAM others need
    /// is left free unless this is the `last` way.
    fn import_ram(&mut self, _fd: RawFd, _start: u64, _len: u64, _last: bool) -> Result<VkDeviceMemory, VkResult> {
        Err(VK_ERROR_FEATURE_NOT_PRESENT)
    }

    /// A shared bind the card can never make: every later one would wait behind it.
    fn refused(&mut self, _why: &str) {}

    /// Makes a card home without the arena's lock, as that is slow; none where the card has no such memory.
    fn home_maker(&self) -> Option<MakeHome> {
        None
    }

    /// The home is the card's from here on; `free_memory` releases it.
    fn take_home(&mut self, _home: &CardHome) {}
}

/// Zeroed card memory of a type, so many bytes long, that the CPU maps twice.
pub type MakeHome = Box<dyn Fn(u32, u64) -> Option<CardHome>>;

#[derive(Clone, Copy)]
pub struct CardHome {
    pub memory: VkDeviceMemory,
    /// The same memory imported again, for `spots`.
    pub second: VkDeviceMemory,
    /// Stays whole.
    pub window: usize,
    /// Gives its pages away to other addresses.
    pub spots: usize,
}

pub type Stopped<'a> = &'a dyn Fn(&mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult>;

struct Inner<C> {
    table: Table,
    card: C,
    value: u64,
}

#[derive(Default)]
pub struct FeedState {
    changes: Vec<Change>,
    generation: u64,
    fed_through: u64,
}

impl FeedState {
    /// None means a successful scan already covered this submission.
    pub fn begin(&self, given: Option<u64>) -> Option<u64> {
        if given.is_some_and(|n| n != 0 && n <= self.fed_through) {
            return None;
        }
        Some(self.generation)
    }

    pub fn ready(&mut self, generation: u64, covered: u64) {
        // Other lanes can finish out of order or race a mapping change during the scan.
        if generation == self.generation {
            self.fed_through = self.fed_through.max(covered);
        }
    }

    pub fn invalidate(&mut self) {
        self.generation += 1;
        self.fed_through = 0;
    }
}

pub struct Arena<C: Card = VkCard> {
    base: u64,
    origin: u64,
    span: u64,
    page: u64,
    clock: VkSemaphore,
    last: AtomicU64,
    inner: Mutex<Inner<C>>,
    /// Pending binds and the last queued issue covered by a scan. A generation change
    /// invalidates completed and in-flight scans. Taken after inner, never with it by the feed.
    pub feed: Mutex<FeedState>,
    pub(super) copies: Option<super::feed::Point>,
    /// The card memory type of card homes, where the card can have them.
    pub(crate) home_type: Option<u32>,
}

impl<C: Card> Arena<C> {
    fn with(
        card: C,
        clock: VkSemaphore,
        base: u64,
        origin: u64,
        span: u64,
        page: u64,
        idle: Duration,
    ) -> Self {
        Self {
            base,
            origin,
            span,
            page,
            clock,
            last: AtomicU64::new(0),
            inner: Mutex::new(Inner {
                table: Table::new(page, idle),
                card,
                value: 0,
            }),
            feed: Mutex::new(FeedState::default()),
            copies: None,
            home_type: None,
        }
    }

    fn inner(&self) -> pengvin_probe::MutexGuard<'_, Inner<C>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Releases the freed heaps read from RAM the card is done with, without waiting, so the
    /// last one freed does not stay until the next is shown or freed. Left to the next call
    /// while the arena is busy: a bind holds it while it waits for the lanes this runs on.
    pub fn retire_done(&self) {
        let mut inner = match self.inner.try_lock() {
            Ok(inner) => inner,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        let Inner { table, card, .. } = &mut *inner;
        card.retire_done();
        if card.shared()
            && !table.leaving.is_empty()
            && let Ok(reached) = card.reached()
        {
            table.settle(reached, &[]).into_iter().for_each(|gone| card.free_memory(gone));
        }
    }

    pub(super) fn shared(&self) -> bool {
        self.inner().card.shared()
    }

    pub(super) fn refused(&self, why: &str) {
        self.inner().card.refused(why);
    }

    pub(super) fn make_home(&self, pool: u64, bytes: u64) -> Option<CardHome> {
        let kind = self.home_type?;
        let make = self.inner().card.home_maker()?;
        let home = make(kind, bytes)?;
        let mut inner = self.inner();
        inner.card.take_home(&home);
        inner.table.imports.insert(home.memory, Import { home: (pool, WHOLE), bytes, held: 0, left: 0 });
        inner.table.homes.insert((pool, WHOLE), home.memory);
        Some(home)
    }

    /// `pool` is gone: its card home and what is imported of it are freed now if the card never had them, else once it
    /// is past the unbind.
    pub(super) fn free_pool(&self, pool: u64) {
        let mut inner = self.inner();
        let Inner { table, card, .. } = &mut *inner;
        for (_, memory) in table.homes.extract_if(|home, _| home.0 == pool) {
            let Some(&Import { held, left, .. }) = table.imports.get(&memory) else { continue };
            if held > 0 || table.leaving.iter().any(|(_, piece)| piece.memory == memory) {
                continue;
            }
            if left == 0 {
                table.imports.remove(&memory);
                card.free_memory(memory);
            } else {
                table.leaving.push_back((left, Piece { memory, offset: 0 }));
            }
        }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn origin(&self) -> u64 {
        self.origin
    }

    pub fn identity(&self) -> bool {
        self.base == 0
    }

    pub fn span(&self) -> u64 {
        self.span
    }

    pub fn holds(&self, at: u64, len: u64) -> bool {
        at.checked_add(len).is_some_and(|end| end <= self.span)
    }

    fn feed_state(&self) -> pengvin_probe::MutexGuard<'_, FeedState> {
        self.feed.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn invalidate_feed(&self) {
        self.feed_state().invalidate();
    }

    pub fn changes(&self) -> Vec<Change> {
        std::mem::take(&mut self.feed_state().changes)
    }

    /// `table` keeps `plan`, and `shown` publishes the bind's views with the bytes of pieces it
    /// leaves bound. The bind's value `last` is stored before the feed is told of the bind, so a
    /// flush that takes its changes waits for it.
    #[allow(clippy::too_many_arguments)]
    fn committed(
        &self,
        table: &mut Table,
        plan: Plan,
        value: u64,
        last: Option<u64>,
        batch: &Batch,
        shown: impl FnOnce(u64),
    ) {
        let told: Vec<Change> = batch.changes
            .iter()
            .copied()
            .chain(plan.changes(self.page))
            .chain(batch.give.iter().map(|&(at, len)| Change::Given(at, len)))
            .collect();
        table.done(plan, value);
        shown(table.in_use() as u64 * table.page());
        let mut feed = self.feed_state();
        feed.invalidate();
        if let Some(last) = last {
            self.last.store(last, Ordering::Release);
        }
        feed.changes.extend(told);
    }

    pub fn wait(&self) -> Option<(VkSemaphore, u64)> {
        match self.last.load(Ordering::Acquire) {
            0 => None,
            value => Some((self.clock, value)),
        }
    }

    pub(super) fn hide(&self, batch: &Batch) {
        let mut inner = self.inner();
        let changes = inner.table.retirements(batch, inner.card.now());
        inner.table.retire(changes);
    }

    pub(super) fn invalidate(&self, change: Change) {
        let mut feed = self.feed_state();
        feed.invalidate();
        feed.changes.push(change);
    }

    pub fn page(&self) -> u64 {
        self.page
    }

    pub(super) fn flush_with_commit(
        &self,
        batch: &Batch,
        stopped: Stopped<'_>,
        mut on_commit: impl FnMut(&[Bind], u64),
    ) -> Result<u64, VkResult> {
        let mut inner = self.inner();
        let Inner { table, card, value } = &mut *inner;
        for gone in table.settle(card.reached()?, &[]) {
            card.free_memory(gone);
        }
        for chunk in table.reclaim_chunks(1) {
            card.free_memory(chunk);
        }
        let now = card.now();
        table.past = card.past(now);
        let plan = table.plan_with_card(batch, now, card)?;
        if !plan.needs_bind() {
            self.committed(table, plan, *value, None, batch, |pieces| {
                on_commit(&[], pieces)
            });
            return Ok(*value);
        }
        let page = self.page;
        let copies = plan.copies(page);
        let binds = plan.binds(page);
        let behind_lanes = plan.behind_lanes;
        let copy_val = (!copies.is_empty()).then_some(*value + 1);
        let bind_val = copy_val.unwrap_or(*value) + 1;
        let mut waits = Vec::new();
        if *value != 0 {
            waits.push((self.clock, *value));
        }
        let mut copied_at = None;
        let mut sent = None;
        let mut plan = Some(plan);
        let mut send = |lanes: &[(VkSemaphore, u64)]| {
            waits.extend_from_slice(lanes);
            waits.extend(self.copies.as_ref().and_then(super::feed::Point::wait));
            let bound = if let Some(copy_val) = copy_val {
                match card.copy(&copies, &waits, copy_val) {
                    Ok(()) => {
                        copied_at = Some(copy_val);
                        card.bind(&binds, &[(self.clock, copy_val)], bind_val)
                    }
                    Err(result) => Err(result),
                }
            } else {
                card.bind(&binds, &waits, bind_val)
            };
            if bound.is_ok() {
                let plan = plan.take().expect("a bind is sent once");
                self.committed(
                    table,
                    plan,
                    bind_val,
                    Some(bind_val),
                    batch,
                    |pieces| on_commit(&binds, pieces),
                );
            }
            sent = Some(bound);
        };
        let stop = if behind_lanes {
            stopped(&mut send)
        } else {
            send(&[]);
            Ok(())
        };
        let unsent = stop.err().unwrap_or(VK_ERROR_INITIALIZATION_FAILED);
        match sent.unwrap_or(Err(unsent)) {
            Ok(()) => {
                *value = bind_val;
                Ok(bind_val)
            }
            Err(result) => {
                let plan = plan.expect("a refused bind keeps its plan");
                if let Some(copy_val) = copied_at {
                    table.undo_at(plan, copy_val);
                    *value = copy_val;
                } else {
                    table.undo(plan);
                }
                Err(result)
            }
        }
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        self.inner().table.counts()
    }

    pub fn footprint(&self) -> Footprint {
        let asked = Instant::now();
        let (counted, wait, copy) = {
            let inner = self.inner();
            let locked = Instant::now();
            (inner.table.footprint(), locked - asked, locked.elapsed())
        };
        Footprint { wait, copy, ..counted.split() }
    }

    #[cfg(test)]
    pub fn pieces(&self) -> usize {
        self.inner().table.pieces()
    }

}

pub(crate) const fn usage(acceleration_structure: bool) -> VkFlags {
    if acceleration_structure {
        USAGE | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
    } else {
        USAGE
    }
}

const USAGE: VkFlags = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
    | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
    | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
    | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
    | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

pub(super) const PAGE: u64 = 64 << 10;

const HOST_ALLOCATION: VkFlags = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

pub struct VkCard {
    origin: u64,
    device: VkDevice,
    queue: VkQueueHandle,
    copy_queue: VkQueueHandle,
    buffer: VkBuffer,
    pieces: Pieces,
    shown: Vec<Shown>,
    retiring: Vec<Retiring<Shown>>,
    /// Buffers of no memory over the parts of the holes nothing else holds.
    gaps: Vec<(u64, u64, VkBuffer)>,
    host: Host,
    clock: VkSemaphore,
    memory_type: u32,
    chunks: HashMap<VkDeviceMemory, VkBuffer>,
    shared: bool,
    imports: HashMap<VkDeviceMemory, Shown>,
    homes: Homes,
    /// The second import of each card home.
    seconds: HashMap<VkDeviceMemory, VkDeviceMemory>,
    sent: VecDeque<(Instant, Vec<(VkSemaphore, u64)>)>,
    past: Option<Instant>,
    copy_pool: VkCommandPool,
    copy_running: VecDeque<(u64, VkCommandBuffer)>,
    copy_spare: Vec<VkCommandBuffer>,
    create_buffer: PFN_vkCreateBuffer,
    get_buffer_memory_requirements: PFN_vkGetBufferMemoryRequirements,
    bind_buffer_memory: PFN_vkBindBufferMemory,
    allocate_memory: PFN_vkAllocateMemory,
    free_memory: PFN_vkFreeMemory,
    queue_bind_sparse: PFN_vkQueueBindSparse,
    get_semaphore_counter_value: PFN_vkGetSemaphoreCounterValue,
    wait_semaphores: PFN_vkWaitSemaphores,
    destroy_buffer: PFN_vkDestroyBuffer,
    destroy_semaphore: PFN_vkDestroySemaphore,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    reset_command_buffer: PFN_vkResetCommandBuffer,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    queue_submit2: PFN_vkQueueSubmit2,
}

/// What showing memory from RAM in a hole takes.
struct Host {
    /// The opaque capture address of the arena's offset 0, and its card address.
    capture: u64,
    address: u64,
    usage: VkFlags,
    families: Vec<u32>,
    /// Memory types the CPU sees coherently, and those of them it caches.
    coherent: u32,
    cached: u32,
    pointer_properties: Option<PFN_vkGetMemoryHostPointerPropertiesEXT>,
    memory_opaque: Option<PFN_vkGetDeviceMemoryOpaqueCaptureAddress>,
    get_buffer_device_address: PFN_vkGetBufferDeviceAddress,
}

/// How long a new heap waits for the card to finish with freed ones before it is held elsewhere.
const RETIRE_WAIT: Duration = Duration::from_secs(1);

/// What the driver is taken to place memory in: the gaps' buffers keep this far from it.
const GAP_GRAIN: u64 = 2 << 20;

/// The parts of `holes` that none of `heaps` or `placed` reaches: a heap's own range taken to
/// whole pages, the memory the driver placed widened to whole `grain`s.
fn free_parts(holes: impl Iterator<Item = (u64, u64)>, heaps: &[(u64, u64)], placed: &[(u64, u64)], grain: u64) -> Vec<(u64, u64)> {
    let widen = |&(first, end): &(u64, u64), grain: u64| (first / grain * grain, end.div_ceil(grain).saturating_mul(grain));
    let mut taken: Vec<(u64, u64)> = heaps
        .iter()
        .map(|range| widen(range, PAGE))
        .chain(placed.iter().map(|range| widen(range, grain)))
        .collect();
    taken.sort_unstable();
    let mut free = Vec::new();
    for (first, end) in holes {
        let mut from = first;
        for &(lo, hi) in taken.iter().filter(|&&(lo, hi)| lo < end && first < hi) {
            if from < lo {
                free.push((from, lo));
            }
            from = from.max(hi);
        }
        if from < end {
            free.push((from, end));
        }
    }
    free
}

/// What the title has freed, held until the semaphores reach `after`, or until the device goes
/// when the card's progress was unknown.
struct Retiring<T> {
    held: T,
    after: Option<Vec<(VkSemaphore, u64)>>,
}

/// Whether the holes' buffers may go, from whether the card reached the points given so far:
/// not while it may still read them, or when its progress cannot be read.
fn gaps_clear_after(reached: Result<bool, VkResult>) -> Result<(), VkResult> {
    match reached? {
        true => Ok(()),
        false => {
            tracing::warn!("arena: the holes' buffers stay, as the card may still read them");
            Err(VK_TIMEOUT)
        }
    }
}

/// Gives `release` each of `retiring` whose semaphores `reached` says are done and keeps the
/// rest; one whose progress cannot be read is kept, and the first such error returned.
fn retire_reached<T>(
    retiring: &mut Vec<Retiring<T>>,
    mut reached: impl FnMut(&[(VkSemaphore, u64)]) -> Result<bool, VkResult>,
    mut release: impl FnMut(T),
) -> Result<(), VkResult> {
    let mut result = Ok(());
    let mut kept = Vec::new();
    for one in std::mem::take(retiring) {
        let Some(after) = &one.after else {
            kept.push(one);
            continue;
        };
        match reached(after) {
            Ok(true) => release(one.held),
            Ok(false) => kept.push(one),
            Err(why) => {
                result = result.and(Err(why));
                kept.push(one);
            }
        }
    }
    *retiring = kept;
    result
}

/// A hole's buffer over imported RAM, and the mapping the RAM is imported from.
struct Shown {
    lo: u64,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    /// The memory's own range in the hole, where the driver placed it.
    reserved: Option<(u64, u64)>,
    at: usize,
    len: usize,
    /// The file and offset the mapping is of, whose pages are dropped once the memory is freed.
    punch: Option<(std::sync::Arc<std::os::fd::OwnedFd>, u64)>,
}

impl Shown {
    fn map(lo: u64, fd: RawFd, start: u64, bytes: usize) -> Result<Self, VkResult> {
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                start as libc::off_t,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        Ok(Self {
            lo,
            buffer: VK_NULL_HANDLE,
            memory: VK_NULL_HANDLE,
            reserved: None,
            at: mapped as usize,
            len: bytes,
            punch: None,
        })
    }

    /// The bytes of the file here that are not in RAM: what an import takes.
    fn missing(&self) -> usize {
        let page = pengvin_linux::mem::PAGE;
        let mut there = vec![0u8; self.len.div_ceil(page)];
        let told = unsafe { libc::mincore(self.at as *mut std::ffi::c_void, self.len, there.as_mut_ptr()) };
        if told == 0 { there.iter().filter(|&&page| page & 1 == 0).count() * page } else { self.len }
    }
}

/// The RAM to leave for everything else while there is another way: no more than the launcher does.
fn kept_free() -> usize {
    let ram = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) * libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    (crate::settings::settings().keep_free as usize).min(ram / 8)
}

/// Reserves free addresses for the pages of a card home to leave and come back to. The kernel gives out no address
/// down there by itself, so nothing else lands where a page is away.
fn spots(bytes: usize) -> Result<usize, VkResult> {
    static NEXT: AtomicUsize = AtomicUsize::new(1 << 44);
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
    let at = NEXT.fetch_add(bytes.next_multiple_of(CHUNK as usize), Ordering::Relaxed);
    let got = unsafe { libc::mmap(at as *mut std::ffi::c_void, bytes, libc::PROT_NONE, flags, -1, 0) };
    if got as usize == at { Ok(at) } else { Err(VK_ERROR_MEMORY_MAP_FAILED) }
}

/// What makes card homes.
#[derive(Clone, Copy)]
struct Homes {
    device: VkDevice,
    allocate_memory: PFN_vkAllocateMemory,
    free_memory: PFN_vkFreeMemory,
    map_memory: PFN_vkMapMemory,
    map_memory2: Option<PFN_vkMapMemory2>,
    get_memory_fd: Option<PFN_vkGetMemoryFdKHR>,
}

impl Homes {
    /// Zeroed exportable card memory, mapped by the CPU as itself and again as an import of itself.
    fn make(&self, kind: u32, bytes: u64) -> Result<CardHome, VkResult> {
        let flags = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: std::ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let export = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const flags).cast(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        let (memory, window) = self.mapped_home(kind, bytes, (&raw const export).cast(), None, None)?;
        unsafe { std::ptr::write_bytes(window as *mut u8, 0, bytes as usize) };
        let second = self.memory_fd(memory).and_then(|fd| {
            let import = VkImportMemoryFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                pNext: (&raw const flags).cast(),
                handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                fd: fd.as_raw_fd(),
            };
            self.mapped_home(kind, bytes, (&raw const import).cast(), Some(fd), Some(spots(bytes as usize)?))
        });
        match second {
            Ok((second, spots)) => Ok(CardHome { memory, second, window, spots }),
            Err(result) => {
                unsafe { (self.free_memory)(self.device, memory, std::ptr::null()) };
                Err(result)
            }
        }
    }

    fn mapped_home(&self, kind: u32, bytes: u64, next: *const std::ffi::c_void, imported: Option<OwnedFd>, place: Option<usize>) -> Result<(VkDeviceMemory, usize), VkResult> {
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: next,
            allocationSize: bytes,
            memoryTypeIndex: kind,
        };
        let mut memory = VK_NULL_HANDLE;
        crate::footprint::site(crate::footprint::Site::UmPool);
        let made = unsafe { (self.allocate_memory)(self.device, &info, std::ptr::null(), &mut memory) };
        if made != VK_SUCCESS {
            return Err(made);
        }
        // The driver owns the descriptor of an import it took.
        let _ = imported.map(IntoRawFd::into_raw_fd);
        let mut at = std::ptr::null_mut();
        let mapped = match (place, self.map_memory2) {
            (None, _) => unsafe { (self.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut at) },
            (Some(_), None) => VK_ERROR_FEATURE_NOT_PRESENT,
            (Some(place), Some(map)) => {
                let place = VkMemoryMapPlacedInfoEXT {
                    sType: VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
                    pNext: std::ptr::null(),
                    pPlacedAddress: place as *mut std::ffi::c_void,
                };
                let info = VkMemoryMapInfo {
                    sType: VK_STRUCTURE_TYPE_MEMORY_MAP_INFO,
                    pNext: (&raw const place).cast(),
                    flags: VK_MEMORY_MAP_PLACED_BIT_EXT,
                    memory,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                };
                unsafe { map(self.device, &info, &mut at) }
            }
        };
        // Pages of it are moved, so it has to start on one.
        if mapped != VK_SUCCESS || !(at as usize).is_multiple_of(4096) {
            unsafe { (self.free_memory)(self.device, memory, std::ptr::null()) };
            return Err(if mapped != VK_SUCCESS { mapped } else { VK_ERROR_MEMORY_MAP_FAILED });
        }
        Ok((memory, at as usize))
    }

    fn memory_fd(&self, memory: VkDeviceMemory) -> Result<OwnedFd, VkResult> {
        let get = self.get_memory_fd.ok_or(VK_ERROR_FEATURE_NOT_PRESENT)?;
        let asked = VkMemoryGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            pNext: std::ptr::null(),
            memory,
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        let mut fd = -1;
        match unsafe { get(self.device, &asked, &mut fd) } {
            VK_SUCCESS if fd >= 0 => Ok(unsafe { OwnedFd::from_raw_fd(fd) }),
            VK_SUCCESS => Err(VK_ERROR_FEATURE_NOT_PRESENT),
            result => Err(result),
        }
    }
}

impl VkCard {
    fn offset(&self, at: u64) -> Result<u64, VkResult> {
        at.checked_sub(self.origin)
            .ok_or(VK_ERROR_INITIALIZATION_FAILED)
    }

    fn pieces(&self) -> Pieces {
        self.pieces
    }

    /// Whether a heap shown from RAM, or freed and not yet released, is in `lo..end`.
    fn shown_over(&self, lo: u64, end: u64) -> bool {
        let mut held = self.shown.iter().chain(self.retiring.iter().map(|one| &one.held));
        held.any(|shown| shown.lo < end && lo < shown.lo + shown.len as u64)
    }

    /// Takes back the heap shown from RAM at `at`, which the title has freed. The card may still
    /// read it in work given before, so it is released once the semaphores reach `after`, or
    /// when the device goes if `after` is unknown; `punch`'s pages are dropped only then. False
    /// if no heap is shown there.
    fn hide_from_host(&mut self, at: u64, after: Option<Vec<(VkSemaphore, u64)>>, punch: Option<(std::sync::Arc<std::os::fd::OwnedFd>, u64)>) -> bool {
        let Ok(lo) = self.offset(at) else {
            return false;
        };
        let Some(index) = self.shown.iter().position(|shown| shown.lo == lo) else {
            return false;
        };
        let mut shown = self.shown.swap_remove(index);
        shown.punch = punch;
        self.retiring.push(Retiring { held: shown, after });
        if let Err(result) = self.retire(Duration::ZERO) {
            tracing::warn!(result, "a freed heap read from RAM is kept: the card's progress could not be read");
        }
        self.back_gaps();
        true
    }

    /// Releases the freed heaps the card is done with, waiting up to `wait` for the rest. The
    /// driver still holds the hole under those that are left.
    fn retire(&mut self, wait: Duration) -> Result<(), VkResult> {
        let ns = u64::try_from(wait.as_nanos()).unwrap_or(u64::MAX);
        let mut done = Vec::new();
        let mut retiring = std::mem::take(&mut self.retiring);
        let result = retire_reached(&mut retiring, |after| self.reached_all(after, ns), |shown| done.push(shown));
        self.retiring = retiring;
        for shown in done {
            self.release(shown);
        }
        result
    }

    /// Whether every semaphore has reached its value, waiting up to `ns` for them.
    fn reached_all(&self, after: &[(VkSemaphore, u64)], ns: u64) -> Result<bool, VkResult> {
        if after.is_empty() {
            return Ok(true);
        }
        let (semaphores, values): (Vec<VkSemaphore>, Vec<u64>) = after.iter().copied().unzip();
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            semaphoreCount: semaphores.len() as u32,
            pSemaphores: semaphores.as_ptr(),
            pValues: values.as_ptr(),
        };
        match unsafe { (self.wait_semaphores)(self.device, &info, ns) } {
            VK_SUCCESS => Ok(true),
            VK_TIMEOUT => Ok(false),
            result => Err(result),
        }
    }

    /// Shows `len` bytes of `fd` from `start` at `at`, all in a hole and in no other heap shown
    /// there; the card then reads and writes them in RAM, where the CPU sees them at once.
    fn show_from_host(&mut self, at: u64, len: u64, fd: std::os::fd::RawFd, start: u64) -> Result<(), VkResult> {
        let unsupported = VK_ERROR_FEATURE_NOT_PRESENT;
        let lo = self.offset(at)?;
        let end = lo.checked_add(len).ok_or(unsupported)?;
        let query = self.host.pointer_properties.ok_or(unsupported)?;
        let Ok(bytes) = usize::try_from(len) else {
            return Err(unsupported);
        };
        // A new import takes the lowest free range in the hole: freed heaps give theirs back
        // first, and the gaps' buffers make way until it is placed.
        let retired = self.retire(RETIRE_WAIT);
        let shown = retired.and_then(|()| {
            if self.shown_over(lo, end) || !self.pieces.in_hole(lo, end) {
                return Err(unsupported);
            }
            self.clear_gaps_when_idle()?;
            self.show_cleared(lo, len, bytes, fd, start, query)
        });
        self.back_gaps();
        shown
    }

    fn show_cleared(
        &mut self,
        lo: u64,
        len: u64,
        bytes: usize,
        fd: std::os::fd::RawFd,
        start: u64,
        query: PFN_vkGetMemoryHostPointerPropertiesEXT,
    ) -> Result<(), VkResult> {
        let mut shown = Shown::map(lo, fd, start, bytes)?;
        let made = self.import(&mut shown, query, lo, len);
        match made {
            Ok(()) => {
                self.shown.push(shown);
                Ok(())
            }
            Err(result) => {
                self.release(shown);
                Err(result)
            }
        }
    }

    /// Puts a sparse buffer of the arena's own in the hole of `len` bytes at `at`, so the card
    /// holds what the title shows there like the rest of its memory; nothing to do where the
    /// arena already reaches.
    fn fill_hole(&mut self, at: u64, len: u64) -> Result<(), VkResult> {
        let unsupported = VK_ERROR_FEATURE_NOT_PRESENT;
        let lo = self.offset(at)?;
        // The arena binds whole pages.
        let len = len.checked_next_multiple_of(PAGE).ok_or(unsupported)?;
        if self.pieces.spread(lo, len).is_ok() {
            return Ok(());
        }
        let end = lo.checked_add(len).ok_or(unsupported)?;
        let retired = self.retire(RETIRE_WAIT);
        let filled = retired.and_then(|()| {
            if self.shown_over(lo, end) || !self.pieces.in_hole(lo, end) {
                return Err(unsupported);
            }
            self.clear_gaps_when_idle()?;
            self.fill_cleared(lo, end)
        });
        self.back_gaps();
        filled
    }

    fn fill_cleared(&mut self, lo: u64, end: u64) -> Result<(), VkResult> {
        let unsupported = VK_ERROR_FEATURE_NOT_PRESENT;
        let buffer = self.sparse_at(lo, end - lo)?;
        let mut needs = VkMemoryRequirements::default();
        unsafe { (self.get_buffer_memory_requirements)(self.device, buffer, &mut needs) };
        if needs.memoryTypeBits & 1 << self.memory_type == 0
            || !lo.is_multiple_of(needs.alignment.max(PAGE))
            || !self.pieces.fill(lo, end, buffer)
        {
            unsafe { (self.destroy_buffer)(self.device, buffer, std::ptr::null()) };
            return Err(unsupported);
        }
        Ok(())
    }

    /// Covers the parts of the holes nothing else holds with buffers no memory is bound to, so a
    /// stray read there sees zeros, as anywhere else in the arena, where it would fault.
    /// The buffers already there stay, so the card never finds a part it read a moment ago gone.
    fn back_gaps(&mut self) {
        let held = self.shown.iter().chain(self.retiring.iter().map(|one| &one.held));
        let heaps: Vec<(u64, u64)> = held.clone().map(|shown| (shown.lo, shown.lo + shown.len as u64)).collect();
        let placed: Vec<(u64, u64)> = held.filter_map(|shown| shown.reserved).collect();
        let free = free_parts(self.pieces.holes(), &heaps, &placed, GAP_GRAIN);
        let (kept, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut self.gaps)
            .into_iter()
            .partition(|&(first, end, _)| free.iter().any(|&(lo, hi)| lo <= first && end <= hi));
        for (_, _, buffer) in gone {
            unsafe { (self.destroy_buffer)(self.device, buffer, std::ptr::null()) };
        }
        let have: Vec<(u64, u64)> = kept.iter().map(|&(first, end, _)| (first, end)).collect();
        self.gaps = kept;
        let mut refused = 0;
        for (first, end) in free_parts(free.into_iter(), &have, &[], PAGE) {
            match self.sparse_at(first, end - first) {
                Ok(buffer) => self.gaps.push((first, end, buffer)),
                Err(_) => refused += 1,
            }
        }
        if refused > 0 {
            tracing::warn!(refused, backed = self.gaps.len(), "arena: parts of the holes are left without a buffer");
        }
    }

    /// Takes the gaps' buffers away once the card has done the work given so far, submits under
    /// way included, which may read a stray address in them. Refused, with the buffers kept, if
    /// the card is not done within [`RETIRE_WAIT`] or its progress cannot be read.
    fn clear_gaps_when_idle(&mut self) -> Result<(), VkResult> {
        let after = crate::console_side::active_points()?;
        gaps_clear_after(self.reached_all(&after, u64::try_from(RETIRE_WAIT.as_nanos()).unwrap_or(u64::MAX)))?;
        self.clear_gaps();
        Ok(())
    }

    fn clear_gaps(&mut self) {
        for (_, _, buffer) in std::mem::take(&mut self.gaps) {
            unsafe { (self.destroy_buffer)(self.device, buffer, std::ptr::null()) };
        }
    }

    /// A sparse buffer of the arena's own at `lo..lo + len`; refused where the driver will not
    /// place it there.
    fn sparse_at(&self, lo: u64, len: u64) -> Result<VkBuffer, VkResult> {
        let unsupported = VK_ERROR_FEATURE_NOT_PRESENT;
        let replay = VkBufferOpaqueCaptureAddressCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
            pNext: std::ptr::null(),
            opaqueCaptureAddress: self.host.capture.checked_add(lo).ok_or(unsupported)?,
        };
        let families = &self.host.families;
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&raw const replay).cast(),
            flags: VK_BUFFER_CREATE_SPARSE_BINDING_BIT
                | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT
                | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT
                | VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
            size: len,
            usage: self.host.usage,
            sharingMode: if families.len() > 1 {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queueFamilyIndexCount: families.len() as u32,
            pQueueFamilyIndices: families.as_ptr(),
        };
        let mut buffer = VK_NULL_HANDLE;
        let made = unsafe { (self.create_buffer)(self.device, &info, std::ptr::null(), &mut buffer) };
        if made != VK_SUCCESS {
            return Err(made);
        }
        let address = VkBufferDeviceAddressInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            pNext: std::ptr::null(),
            buffer,
        };
        let address = unsafe { (self.host.get_buffer_device_address)(self.device, &address) };
        if address != self.host.address.wrapping_add(lo) {
            unsafe { (self.destroy_buffer)(self.device, buffer, std::ptr::null()) };
            return Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
        }
        Ok(buffer)
    }

    fn import(
        &self,
        shown: &mut Shown,
        query: PFN_vkGetMemoryHostPointerPropertiesEXT,
        lo: u64,
        len: u64,
    ) -> Result<(), VkResult> {
        let check = |result| if result == VK_SUCCESS { Ok(()) } else { Err(result) };
        let external = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: HOST_ALLOCATION,
        };
        let replay = VkBufferOpaqueCaptureAddressCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
            pNext: (&raw const external).cast(),
            opaqueCaptureAddress: self.host.capture.checked_add(lo).ok_or(VK_ERROR_FEATURE_NOT_PRESENT)?,
        };
        let families = &self.host.families;
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&raw const replay).cast(),
            flags: VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
            size: len,
            usage: self.host.usage,
            sharingMode: if families.len() > 1 {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queueFamilyIndexCount: families.len() as u32,
            pQueueFamilyIndices: families.as_ptr(),
        };
        // Handles are kept only once made: a failed call leaves its output undefined.
        let mut buffer = VK_NULL_HANDLE;
        check(unsafe { (self.create_buffer)(self.device, &info, std::ptr::null(), &mut buffer) })?;
        shown.buffer = buffer;
        let mut needs = VkMemoryRequirements::default();
        unsafe { (self.get_buffer_memory_requirements)(self.device, shown.buffer, &mut needs) };
        if needs.size > len {
            return Err(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        // The buffer is placed by capture replay, so its memory is allocated for it. An import
        // takes no address of its own: NVIDIA gives it the lowest free range, in the hole
        // below the heaps.
        let flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        let memory = self.host_memory(query, shown, len, needs.memoryTypeBits, flags)?;
        shown.memory = memory;
        if let Some(opaque_of) = self.host.memory_opaque {
            let info = VkDeviceMemoryOpaqueCaptureAddressInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
                pNext: std::ptr::null(),
                memory,
            };
            let opaque = unsafe { opaque_of(self.device, &info) };
            shown.reserved = opaque.checked_sub(self.host.capture).map(|first| (first, first.saturating_add(len)));
        }
        check(unsafe { (self.bind_buffer_memory)(self.device, shown.buffer, shown.memory, 0) })?;
        let address = VkBufferDeviceAddressInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            pNext: std::ptr::null(),
            buffer: shown.buffer,
        };
        let address = unsafe { (self.host.get_buffer_device_address)(self.device, &address) };
        if address != self.host.address + lo {
            return Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
        }
        Ok(())
    }

    /// Imports `shown`'s mapping as one of the `types` the CPU sees coherently, cached where one is.
    fn host_memory(
        &self,
        query: PFN_vkGetMemoryHostPointerPropertiesEXT,
        shown: &Shown,
        len: u64,
        types: u32,
        flags: VkFlags,
    ) -> Result<VkDeviceMemory, VkResult> {
        let check = |result| if result == VK_SUCCESS { Ok(()) } else { Err(result) };
        let pointer = shown.at as *mut std::ffi::c_void;
        let mut props = VkMemoryHostPointerPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
            pNext: std::ptr::null_mut(),
            memoryTypeBits: 0,
        };
        check(unsafe { query(self.device, HOST_ALLOCATION, pointer, &mut props) })?;
        let allowed = props.memoryTypeBits & types & self.host.coherent;
        let kind = [allowed & self.host.cached, allowed]
            .into_iter()
            .find(|&bits| bits != 0)
            .map(u32::trailing_zeros)
            .ok_or(VK_ERROR_FEATURE_NOT_PRESENT)?;
        let import = VkImportMemoryHostPointerInfoEXT {
            sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
            pNext: std::ptr::null(),
            handleType: HOST_ALLOCATION,
            pHostPointer: pointer,
        };
        let flags = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: (&raw const import).cast(),
            flags,
            deviceMask: 0,
        };
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const flags).cast(),
            allocationSize: len,
            memoryTypeIndex: kind,
        };
        let mut memory = VK_NULL_HANDLE;
        check(unsafe { (self.allocate_memory)(self.device, &alloc, std::ptr::null(), &mut memory) })?;
        Ok(memory)
    }

    /// The driver can read the mapping until the memory imported from it is freed.
    fn release(&self, shown: Shown) {
        if shown.buffer != VK_NULL_HANDLE {
            unsafe { (self.destroy_buffer)(self.device, shown.buffer, std::ptr::null()) };
        }
        if shown.memory != VK_NULL_HANDLE {
            unsafe { (self.free_memory)(self.device, shown.memory, std::ptr::null()) };
        }
        unsafe { libc::munmap(shown.at as *mut std::ffi::c_void, shown.len) };
        if let Some((fd, start)) = shown.punch {
            use std::os::fd::AsRawFd;
            // SAFETY: the range is the freed pool's own; nothing maps or imports it any more.
            let punched = unsafe {
                libc::fallocate(
                    fd.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    start as libc::off_t,
                    shown.len as libc::off_t,
                )
            };
            if punched != 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "a freed heap's RAM was not given back");
            }
        }
    }

    fn copy_command(&mut self) -> Result<VkCommandBuffer, VkResult> {
        let reached = self.reached()?;
        while self
            .copy_running
            .front()
            .is_some_and(|&(value, _)| value <= reached)
        {
            if let Some((_, cmd)) = self.copy_running.pop_front() {
                self.copy_spare.push(cmd);
            }
        }
        if let Some(cmd) = self.copy_spare.pop() {
            let reset = unsafe { (self.reset_command_buffer)(cmd, 0) };
            return if reset == VK_SUCCESS {
                Ok(cmd)
            } else {
                self.copy_spare.push(cmd);
                Err(reset)
            };
        }
        let info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: self.copy_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd: VkCommandBuffer = 0;
        let made = unsafe { (self.allocate_command_buffers)(self.device, &info, &mut cmd) };
        if made == VK_SUCCESS {
            Ok(cmd)
        } else {
            Err(made)
        }
    }

    fn record_copies(&self, cmd: VkCommandBuffer, copies: &[Copy]) -> Result<(), VkResult> {
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: crate::vk::commands::usage(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
            pInheritanceInfo: std::ptr::null(),
        };
        let begun = unsafe { (self.begin_command_buffer)(cmd, &begin) };
        if begun != VK_SUCCESS {
            return Err(begun);
        }
        crate::vk::probe::began(cmd, 0, begin.flags);
        for copy in copies {
            let Some(&dst) = self.chunks.get(&copy.to.memory) else {
                return Err(VK_ERROR_MEMORY_MAP_FAILED);
            };
            let pieces = self.pieces();
            for (src, offset, skip, size) in pieces.spread(self.offset(copy.at)?, copy.size)? {
                let region = VkBufferCopy {
                    srcOffset: offset,
                    dstOffset: copy.to.offset + skip,
                    size,
                };
                unsafe { (self.cmd_copy_buffer)(cmd, src, dst, 1, &region) };
            }
        }
        crate::vk::probe::ending(cmd);
        let ended = unsafe { (self.end_command_buffer)(cmd) };
        if ended == VK_SUCCESS {
            Ok(())
        } else {
            Err(ended)
        }
    }

}

pengvin_core::switch!(UNBIND_BESIDE_WORK = "dev.gpu.unbind_beside_work", Nvidia, Live,
    "Addresses the title let go of leave the card once what was sent before is done, without every queue stopping for it.");

const SENT_APART: Duration = Duration::from_millis(50);

impl Card for VkCard {
    fn past(&mut self, now: Instant) -> Option<Option<Instant>> {
        if !UNBIND_BESIDE_WORK.on() {
            self.sent.clear();
            return None;
        }
        while self.sent.front().is_some_and(|(_, points)| self.reached_all(points, 0) == Ok(true)) {
            self.past = self.sent.pop_front().map(|(at, _)| at);
        }
        if self.sent.back().is_none_or(|&(at, _)| now.saturating_duration_since(at) >= SENT_APART)
            && let Ok(points) = crate::console_side::active_points()
        {
            self.sent.push_back((now, points));
        }
        Some(self.past)
    }

    /// [`Self::retire`] without waiting; the parts of the holes it frees get the gaps' buffers.
    fn retire_done(&mut self) {
        if self.retiring.is_empty() {
            return;
        }
        let before = self.retiring.len();
        let retired = self.retire(Duration::ZERO);
        if self.retiring.len() < before {
            self.back_gaps();
        }
        if let Err(result) = retired {
            tracing::debug!(result, "a freed heap read from RAM is kept: the card's progress could not be read");
        }
    }

    fn memory(&mut self, bytes: u64) -> Result<VkDeviceMemory, VkResult> {
        if self.buffer == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let buf_info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            size: bytes,
            usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: std::ptr::null(),
        };
        let mut chunk_buf = VK_NULL_HANDLE;
        let made = unsafe {
            (self.create_buffer)(self.device, &buf_info, std::ptr::null(), &mut chunk_buf)
        };
        if made != VK_SUCCESS {
            return Err(made);
        }
        let mut needs = VkMemoryRequirements::default();
        unsafe { (self.get_buffer_memory_requirements)(self.device, chunk_buf, &mut needs) };
        if needs.memoryTypeBits & (1 << self.memory_type) == 0 || needs.size > bytes {
            unsafe { (self.destroy_buffer)(self.device, chunk_buf, std::ptr::null()) };
            return Err(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        let flags = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: std::ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const flags).cast(),
            allocationSize: bytes,
            memoryTypeIndex: self.memory_type,
        };
        let mut memory = VK_NULL_HANDLE;
        crate::footprint::site(crate::footprint::Site::ArenaChunk);
        let made =
            unsafe { (self.allocate_memory)(self.device, &info, std::ptr::null(), &mut memory) };
        if made != VK_SUCCESS {
            unsafe { (self.destroy_buffer)(self.device, chunk_buf, std::ptr::null()) };
            return Err(made);
        }
        let bound = unsafe { (self.bind_buffer_memory)(self.device, chunk_buf, memory, 0) };
        if bound != VK_SUCCESS {
            unsafe { (self.destroy_buffer)(self.device, chunk_buf, std::ptr::null()) };
            unsafe { (self.free_memory)(self.device, memory, std::ptr::null()) };
            return Err(bound);
        }
        self.chunks.insert(memory, chunk_buf);
        Ok(memory)
    }

    fn shared(&self) -> bool {
        self.shared
    }

    fn import_ram(&mut self, fd: RawFd, start: u64, len: u64, last: bool) -> Result<VkDeviceMemory, VkResult> {
        let query = self.host.pointer_properties.ok_or(VK_ERROR_FEATURE_NOT_PRESENT)?;
        let shown = Shown::map(0, fd, start, len as usize)?;
        let short = {
            let asked = shown.missing();
            pengvin_linux::mem::available() < asked
                || !last && pengvin_linux::mem::machine_available() < asked + kept_free()
        };
        if short {
            self.release(shown);
            return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
        }
        // Shared mode only: sparse buffers list no such type (VUID-VkSparseMemoryBind-memory-01096), NVIDIA binds them.
        match self.host_memory(query, &shown, len, u32::MAX, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) {
            Ok(memory) => {
                self.imports.insert(memory, Shown { memory, ..shown });
                Ok(memory)
            }
            Err(result) => {
                self.release(shown);
                Err(result)
            }
        }
    }

    fn home_maker(&self) -> Option<MakeHome> {
        let homes = self.homes;
        Some(Box::new(move |kind, bytes| {
            homes
                .make(kind, bytes)
                .inspect_err(|&result| tracing::warn!(result, mb = bytes >> 20, "no card memory for a pool; it stays in RAM"))
                .ok()
        }))
    }

    fn take_home(&mut self, home: &CardHome) {
        // No buffer: it is freed like a chunk.
        self.chunks.insert(home.memory, VK_NULL_HANDLE);
        self.seconds.insert(home.memory, home.second);
    }

    fn refused(&mut self, why: &str) {
        if self.shared {
            tracing::error!("the card cannot read the title's memory from RAM, stopping: {why}");
            pengvin_linux::sys::exit_now(1);
        }
    }

    fn free_memory(&mut self, memory: VkDeviceMemory) {
        if let Some(second) = self.seconds.remove(&memory) {
            unsafe { (self.free_memory)(self.device, second, std::ptr::null()) };
        }
        if let Some(import) = self.imports.remove(&memory) {
            self.release(import);
        }
        if let Some(chunk_buf) = self.chunks.remove(&memory) {
            unsafe { (self.destroy_buffer)(self.device, chunk_buf, std::ptr::null()) };
            unsafe { (self.free_memory)(self.device, memory, std::ptr::null()) };
        }
    }

    fn wait_for(&mut self, value: u64) -> Result<u64, VkResult> {
        if self.buffer == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            semaphoreCount: 1,
            pSemaphores: &self.clock,
            pValues: &value,
        };
        let waited = super::context::wait_gpu(u64::MAX, "VK_ERROR_DEVICE_LOST waiting for the arena", |ns| {
            unsafe { (self.wait_semaphores)(self.device, &info, ns) }
        });
        if waited != VK_SUCCESS {
            return Err(waited);
        }
        self.reached()
    }

    fn copy(
        &mut self,
        copies: &[Copy],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<(), VkResult> {
        if self.buffer == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let cmd = self.copy_command()?;
        let sent = self
            .record_copies(cmd, copies)
            .and_then(|()| self.copy_queue.submit_copy(self.queue_submit2, cmd, waits, (self.clock, signal)));
        match sent {
            Ok(()) => {
                self.copy_running.push_back((signal, cmd));
                Ok(())
            }
            Err(result) => {
                self.copy_spare.push(cmd);
                Err(result)
            }
        }
    }

    fn bind(
        &mut self,
        binds: &[Bind],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<(), VkResult> {
        if self.buffer == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let pieces = self.pieces();
        let mut pages: Vec<(VkBuffer, Vec<VkSparseMemoryBind>)> = pieces.buffers().map(|buffer| (buffer, Vec::new())).collect();
        for bind in binds {
            for (buffer, offset, skip, size) in pieces.spread(self.offset(bind.at)?, bind.size)? {
                let page = VkSparseMemoryBind {
                    resourceOffset: offset,
                    size,
                    memory: bind.piece.map_or(VK_NULL_HANDLE, |piece| piece.memory),
                    memoryOffset: bind.piece.map_or(0, |piece| piece.offset + skip),
                    flags: 0,
                };
                if let Some((_, on)) = pages.iter_mut().find(|(to, _)| *to == buffer) {
                    on.push(page);
                }
            }
        }
        let mut buffers: Vec<VkSparseBufferMemoryBindInfo> = pages
            .iter()
            .filter(|(_, on)| !on.is_empty())
            .map(|(buffer, on)| VkSparseBufferMemoryBindInfo {
                buffer: *buffer,
                bindCount: on.len() as u32,
                pBinds: on.as_ptr(),
            })
            .collect();
        if buffers.is_empty() {
            buffers.push(VkSparseBufferMemoryBindInfo {
                buffer: self.buffer,
                bindCount: 0,
                pBinds: std::ptr::null(),
            });
        }
        let wait_semaphores: Vec<VkSemaphore> = waits.iter().map(|&(sem, _)| sem).collect();
        let wait_values: Vec<u64> = waits.iter().map(|&(_, value)| value).collect();
        let values = VkTimelineSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            pNext: std::ptr::null(),
            waitSemaphoreValueCount: wait_values.len() as u32,
            pWaitSemaphoreValues: wait_values.as_ptr(),
            signalSemaphoreValueCount: 1,
            pSignalSemaphoreValues: &signal,
        };
        let info = VkBindSparseInfo {
            sType: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            pNext: (&raw const values).cast(),
            waitSemaphoreCount: wait_semaphores.len() as u32,
            pWaitSemaphores: wait_semaphores.as_ptr(),
            bufferBindCount: buffers.len() as u32,
            pBufferBinds: buffers.as_ptr(),
            imageOpaqueBindCount: 0,
            pImageOpaqueBinds: std::ptr::null(),
            imageBindCount: 0,
            pImageBinds: std::ptr::null(),
            signalSemaphoreCount: 1,
            pSignalSemaphores: &self.clock,
        };
        let queue = self.queue.lock();
        let sent = super::sent::submit_sparse(&self.queue, waits, (self.clock, signal), || unsafe {
            (self.queue_bind_sparse)(*queue, 1, &info, VK_NULL_HANDLE)
        });
        drop(queue);
        if sent == VK_SUCCESS {
            Ok(())
        } else {
            Err(sent)
        }
    }

    fn reached(&self) -> Result<u64, VkResult> {
        if self.buffer == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let mut value = 0;
        let read =
            unsafe { (self.get_semaphore_counter_value)(self.device, self.clock, &mut value) };
        if read == VK_SUCCESS {
            crate::vk::sent::observed(self.clock, value);
            Ok(value)
        } else {
            Err(read)
        }
    }

    fn now(&self) -> Instant {
        Instant::now()
    }
}

pub struct On<'a> {
    pub device: VkDevice,
    pub dev: &'a VkDeviceFns,
    pub get_device_proc_addr: PFN_vkGetDeviceProcAddr,
    pub queue: VkQueueHandle,
    pub copy: VkQueueHandle,
    pub families: &'a [u32],
    pub memory: &'a VkPhysicalDeviceMemoryProperties,
    pub acceleration_structure: bool,
    pub capture_replay: bool,
    /// Title address ranges left out of the arena's sparse buffers, to be shown
    /// from RAM later; capture replay places the buffers between them.
    pub holes: &'a [(u64, u64)],
    /// The card reads and writes the title's own RAM: see [`crate::um::shared`].
    pub shared: bool,
    pub home_type: Option<u32>,
}

/// The arena's buffers around `holes`, as title address ranges from `first` to `span`; none
/// without holes, or with holes out of order, overlapping, touching or reaching past the arena.
fn parts_around(first: u64, span: u64, holes: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    if holes.is_empty() || holes.len() > HOLES {
        return None;
    }
    let mut parts = Vec::new();
    let mut from = first;
    for &(lo, hi) in holes {
        if lo <= from || hi <= lo {
            return None;
        }
        parts.push((from, lo));
        from = hi;
    }
    (from < span).then(|| {
        parts.push((from, span));
        parts
    })
}

impl Arena<VkCard> {
    pub fn new(on: On<'_>, span: u64) -> Result<Self, ArenaMissing> {
        Self::make(on, span, IDLE)
    }

    fn make(on: On<'_>, span: u64, idle: Duration) -> Result<Self, ArenaMissing> {
        let On {
            device,
            dev,
            queue,
            copy,
            families,
            ..
        } = on;
        let failed = |call, result| ArenaMissing::Made { call, result };
        let Some(queue_bind_sparse): Option<PFN_vkQueueBindSparse> =
            (unsafe { load_device_fn(on.get_device_proc_addr, device, c"vkQueueBindSparse") })
        else {
            return Err(failed(
                "vkGetDeviceProcAddr (vkQueueBindSparse)",
                VK_ERROR_INITIALIZATION_FAILED,
            ));
        };
        let kind = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: std::ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: 0,
        };
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const kind).cast(),
            flags: 0,
        };
        let mut clock = VK_NULL_HANDLE;
        let made = unsafe { (dev.create_semaphore)(device, &info, std::ptr::null(), &mut clock) };
        if made != VK_SUCCESS {
            return Err(failed("vkCreateSemaphore", made));
        }
        let sparse = VK_BUFFER_CREATE_SPARSE_BINDING_BIT
            | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT
            | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        let create = |flags: VkFlags, size: u64, at: *const std::ffi::c_void| {
            let external = VkExternalMemoryBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                pNext: at,
                handleTypes: HOST_ALLOCATION,
            };
            let info = VkBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: if on.shared { (&raw const external).cast() } else { at },
                flags,
                size,
                usage: usage(on.acceleration_structure),
                sharingMode: if families.len() > 1 {
                    VK_SHARING_MODE_CONCURRENT
                } else {
                    VK_SHARING_MODE_EXCLUSIVE
                },
                queueFamilyIndexCount: families.len() as u32,
                pQueueFamilyIndices: families.as_ptr(),
            };
            let mut buffer = VK_NULL_HANDLE;
            let made = unsafe { (dev.create_buffer)(device, &info, std::ptr::null(), &mut buffer) };
            (made, buffer)
        };
        let address_of = |buffer| {
            let info = VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: std::ptr::null(),
                buffer,
            };
            unsafe { (dev.get_buffer_device_address)(device, &info) }
        };
        let origin_want = pengvin_linux::mem::SPACE.start as u64;
        let at = VkBufferOpaqueCaptureAddressCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
            pNext: std::ptr::null(),
            opaqueCaptureAddress: origin_want,
        };
        let mut origin = 0;
        let mut buffer = VK_NULL_HANDLE;
        let mut pieces = None;
        let mut capture = 0;
        // Where the arena ends for the card and for shaders, which clamp addresses to it.
        let mut span_used = span;
        let opaque_of: Option<PFN_vkGetBufferOpaqueCaptureAddress> = unsafe {
            load_device_fn(on.get_device_proc_addr, device, c"vkGetBufferOpaqueCaptureAddress")
        };
        let replay = sparse | VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        if let (true, Some(opaque_of)) = (on.capture_replay && !on.holes.is_empty(), opaque_of) {
            // The driver picks the range; the pieces are placed back inside it. They start at 0,
            // as the whole span does when the driver cannot place it at `origin_want`, so an
            // address a shader clamps to the base lands in the first piece. NVIDIA's range for
            // capture replay is a page short of 128 GiB: then the pieces leave out the span's
            // last page, above the heaps' window, where the title's memory is never placed.
            let (mut made, mut whole) = create(replay, span, std::ptr::null());
            let mut reach = span;
            if made != VK_SUCCESS {
                reach = span - PAGE;
                (made, whole) = create(replay, reach, std::ptr::null());
            }
            let parts = parts_around(0, reach, on.holes);
            if made != VK_SUCCESS || parts.is_none() {
                tracing::warn!(made, "arena: no range for the pieces around the holes");
                if made == VK_SUCCESS {
                    unsafe { (dev.destroy_buffer)(device, whole, std::ptr::null()) };
                }
            } else if let Some(parts) = &parts {
                let info = VkBufferDeviceAddressInfo {
                    sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                    pNext: std::ptr::null(),
                    buffer: whole,
                };
                let opaque = unsafe { opaque_of(device, &info) };
                unsafe { (dev.destroy_buffer)(device, whole, std::ptr::null()) };
                let mut made = Vec::new();
                for &(first, end) in parts {
                    let at = VkBufferOpaqueCaptureAddressCreateInfo {
                        sType: VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
                        pNext: std::ptr::null(),
                        opaqueCaptureAddress: opaque.wrapping_add(first),
                    };
                    let (result, b) = create(replay, end - first, (&raw const at).cast());
                    if result != VK_SUCCESS {
                        tracing::warn!(result, first, "arena: a piece around the holes was refused");
                        break;
                    }
                    made.push((first, end, b));
                }
                let lowest = made.first().map(|&(_, _, b)| address_of(b));
                let placed = made.len() == parts.len()
                    && made.iter().all(|&(first, _, b)| Some(address_of(b)) == lowest.map(|low| low.wrapping_add(first)));
                if placed {
                    buffer = made[0].2;
                    pieces = Some(Pieces::split(&made));
                    capture = opaque;
                    span_used = reach;
                } else {
                    tracing::warn!(made = made.len(), "arena: no holes for the heaps shown from RAM");
                    for &(_, _, b) in &made {
                        unsafe { (dev.destroy_buffer)(device, b, std::ptr::null()) };
                    }
                }
            }
        }
        if buffer == VK_NULL_HANDLE && on.capture_replay && span > origin_want {
            let (made, b) = create(
                sparse | VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
                span - origin_want,
                (&raw const at).cast(),
            );
            if made == VK_SUCCESS && address_of(b) == origin_want {
                origin = origin_want;
                buffer = b;
            } else if made == VK_SUCCESS {
                unsafe { (dev.destroy_buffer)(device, b, std::ptr::null()) };
            }
        }
        if buffer == VK_NULL_HANDLE {
            let (made, b) = create(sparse, span, std::ptr::null());
            if made != VK_SUCCESS {
                unsafe { (dev.destroy_semaphore)(device, clock, std::ptr::null()) };
                return Err(failed("vkCreateBuffer", made));
            }
            buffer = b;
        }
        let size = span_used - origin;
        let give_up = |missing| {
            unsafe { (dev.destroy_buffer)(device, buffer, std::ptr::null()) };
            for upper in pieces.iter().flat_map(|pieces| pieces.buffers().skip(1)) {
                unsafe { (dev.destroy_buffer)(device, upper, std::ptr::null()) };
            }
            unsafe { (dev.destroy_semaphore)(device, clock, std::ptr::null()) };
            Err(missing)
        };
        let mut needs = VkMemoryRequirements::default();
        unsafe { (dev.get_buffer_memory_requirements)(device, buffer, &mut needs) };
        let Some(card_memory) = ArenaFacts::card_memory(on.memory, needs.memoryTypeBits) else {
            return give_up(ArenaMissing::CardMemory);
        };
        let page = needs.alignment.max(PAGE);
        if !size.is_multiple_of(page) || !origin.is_multiple_of(page) {
            return give_up(failed(
                "vkGetBufferMemoryRequirements (alignment)",
                VK_ERROR_INITIALIZATION_FAILED,
            ));
        }
        let address = address_of(buffer);
        let base = address.wrapping_sub(origin);
        // Out-of-range ray nodes read a uvec4 at the base with Aligned 16.
        // Subtracting the page-aligned origin preserves that alignment.
        if address == 0 || !address.is_multiple_of(16) {
            return give_up(failed(
                "vkGetBufferDeviceAddress",
                VK_ERROR_INITIALIZATION_FAILED,
            ));
        }
        let pool_info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: copy.family(),
        };
        let mut copy_pool = VK_NULL_HANDLE;
        let made = unsafe {
            (dev.create_command_pool)(device, &pool_info, std::ptr::null(), &mut copy_pool)
        };
        if made != VK_SUCCESS {
            return give_up(failed("vkCreateCommandPool", made));
        }
        let flags = |kind: &VkMemoryType| kind.propertyFlags;
        let types = &on.memory.memoryTypes[..(on.memory.memoryTypeCount as usize).min(32)];
        let having = |want: VkFlags| {
            (0..types.len()).filter(|&i| flags(&types[i]) & want == want).fold(0, |bits, i| bits | 1 << i)
        };
        let coherent = having(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        let host = Host {
            capture,
            address,
            usage: usage(on.acceleration_structure),
            families: families.to_vec(),
            coherent,
            cached: coherent & having(VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
            pointer_properties: if pieces.is_some() || on.shared {
                unsafe { load_device_fn(on.get_device_proc_addr, device, c"vkGetMemoryHostPointerPropertiesEXT") }
            } else {
                None
            },
            memory_opaque: unsafe {
                load_device_fn(on.get_device_proc_addr, device, c"vkGetDeviceMemoryOpaqueCaptureAddress")
            },
            get_buffer_device_address: dev.get_buffer_device_address,
        };
        let mut card = VkCard {
            origin,
            device,
            queue,
            copy_queue: copy,
            buffer,
            pieces: pieces.unwrap_or(Pieces::whole(buffer)),
            shown: Vec::new(),
            retiring: Vec::new(),
            gaps: Vec::new(),
            host,
            clock,
            memory_type: card_memory,
            chunks: HashMap::new(),
            shared: on.shared,
            imports: HashMap::new(),
            homes: Homes {
                device,
                allocate_memory: dev.allocate_memory,
                free_memory: dev.free_memory,
                map_memory: dev.map_memory,
                map_memory2: dev.map_memory2,
                get_memory_fd: unsafe { load_device_fn(on.get_device_proc_addr, device, c"vkGetMemoryFdKHR") },
            },
            seconds: HashMap::new(),
            sent: VecDeque::new(),
            past: None,
            copy_pool,
            copy_running: VecDeque::new(),
            copy_spare: Vec::new(),
            create_buffer: dev.create_buffer,
            get_buffer_memory_requirements: dev.get_buffer_memory_requirements,
            bind_buffer_memory: dev.bind_buffer_memory,
            allocate_memory: dev.allocate_memory,
            free_memory: dev.free_memory,
            queue_bind_sparse,
            get_semaphore_counter_value: dev.get_semaphore_counter_value,
            wait_semaphores: dev.wait_semaphores,
            destroy_buffer: dev.destroy_buffer,
            destroy_semaphore: dev.destroy_semaphore,
            destroy_command_pool: dev.destroy_command_pool,
            allocate_command_buffers: dev.allocate_command_buffers,
            reset_command_buffer: dev.reset_command_buffer,
            begin_command_buffer: dev.begin_command_buffer,
            end_command_buffer: dev.end_command_buffer,
            cmd_copy_buffer: dev.cmd_copy_buffer,
            queue_submit2: dev.queue_submit2,
        };
        if card.pieces.cut() {
            card.back_gaps();
        }
        Ok(Self { home_type: on.home_type, ..Self::with(card, clock, base, origin, span_used, page, idle) })
    }

    pub fn buffer(&self) -> VkBuffer {
        self.inner().card.buffer
    }

    pub fn buffers(&self) -> Pieces {
        self.inner().card.pieces()
    }

    pub(crate) fn describe_page(&self, at: u64) -> String {
        let Ok(inner) = self.inner.try_lock() else { return "page table busy".to_owned() };
        let card = &inner.card;
        let offset = at - self.origin;
        let covers = |heap: &Shown| heap.lo <= offset && offset - heap.lo < heap.len as u64;
        if card.shown.iter().any(covers) {
            return "imported title heap".to_owned();
        }
        if card.retiring.iter().any(|heap| covers(&heap.held)) {
            return "retiring title heap".to_owned();
        }
        if card.gaps.iter().any(|&(lo, end, _)| (lo..end).contains(&offset)) {
            return "sparse gap between heaps".to_owned();
        }
        if card.pieces.place(offset, 1).is_err() {
            return "hole without a buffer".to_owned();
        }
        let Some(held) = inner.table.held.get(&(at / self.page)) else { return "unbound sparse page".to_owned() };
        let backing = if card.imports.contains_key(&held.piece.memory) { "imported RAM" } else { "card memory" };
        let alias = held.pool.map(|p| format!(", pool {}+{:#x}", p.pool, p.offset)).unwrap_or_default();
        let stale = if held.stale.is_some() { ", pending retirement" } else { "" };
        format!("{backing}{alias}{stale}, latest bind {}", inner.value)
    }

    /// [`VkCard::show_from_host`], for the title addresses `at..at + len`.
    pub fn show_from_host(&self, at: u64, len: u64, fd: std::os::fd::RawFd, start: u64) -> Result<(), VkResult> {
        self.inner().card.show_from_host(at, len, fd, start)
    }

    /// [`VkCard::hide_from_host`].
    pub fn hide_from_host(&self, at: u64, after: Option<Vec<(VkSemaphore, u64)>>, punch: Option<(std::sync::Arc<std::os::fd::OwnedFd>, u64)>) -> bool {
        self.inner().card.hide_from_host(at, after, punch)
    }

    /// [`VkCard::fill_hole`]; the arena's buffers after it.
    pub fn fill_hole(&self, at: u64, len: u64) -> Result<Pieces, VkResult> {
        let mut inner = self.inner();
        inner.card.fill_hole(at, len)?;
        Ok(inner.card.pieces())
    }

    pub fn clock(&self) -> VkSemaphore {
        self.clock
    }

    /// # Safety
    ///
    /// The device still exists, has finished all work that names the buffer or the clock, and
    /// is given no more of it.
    pub unsafe fn destroy(&self) {
        let mut inner = self.inner();
        self.last.store(0, Ordering::Release);
        inner.card.destroy_resources();
    }
}

impl VkCard {
    fn destroy_resources(&mut self) {
        if self.buffer == VK_NULL_HANDLE {
            return;
        }
        if self.copy_pool != VK_NULL_HANDLE {
            unsafe { (self.destroy_command_pool)(self.device, self.copy_pool, std::ptr::null()) };
            self.copy_pool = VK_NULL_HANDLE;
        }
        self.copy_running.clear();
        self.copy_spare.clear();
        unsafe { (self.destroy_buffer)(self.device, self.buffer, std::ptr::null()) };
        for upper in self.pieces.buffers().skip(1) {
            unsafe { (self.destroy_buffer)(self.device, upper, std::ptr::null()) };
        }
        self.pieces = Pieces::whole(VK_NULL_HANDLE);
        for shown in std::mem::take(&mut self.shown) {
            self.release(shown);
        }
        for retiring in std::mem::take(&mut self.retiring) {
            self.release(retiring.held);
        }
        for import in std::mem::take(&mut self.imports).into_values() {
            self.release(import);
        }
        self.clear_gaps();
        for (_, second) in self.seconds.drain() {
            unsafe { (self.free_memory)(self.device, second, std::ptr::null()) };
        }
        for (memory, chunk_buf) in self.chunks.drain() {
            unsafe { (self.destroy_buffer)(self.device, chunk_buf, std::ptr::null()) };
            unsafe { (self.free_memory)(self.device, memory, std::ptr::null()) };
        }
        unsafe { (self.destroy_semaphore)(self.device, self.clock, std::ptr::null()) };
        self.buffer = VK_NULL_HANDLE;
        self.clock = VK_NULL_HANDLE;
    }
}

impl Drop for VkCard {
    fn drop(&mut self) {
        self.destroy_resources();
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::vk::VkContext;

    pub const PAGE: u64 = 64 << 10;
    pub const SMALL: u64 = 256 << 20;

    impl Batch {
        fn private(page: u64, give: &[(u64, u64)]) -> Self {
            let grants = give
                .iter()
                .flat_map(|&(at, len)| {
                    let end = at + len;
                    (at / page..end.div_ceil(page)).map(move |p| Grant {
                        from: at.max(p * page),
                        end: end.min((p + 1) * page),
                        pool: None,
                    })
                })
                .collect();
            Self {
                give: give.to_vec(),
                grants,
                ..Self::default()
            }
        }
    }
    impl Table {
        fn unmap(&mut self, at: u64, len: u64, now: Instant) {
            self.dismiss(at, len, now, Renewal::Discard);
        }
        fn dismiss(&mut self, at: u64, len: u64, now: Instant, how: Renewal) {
            let batch = Batch {
                retire: vec![(at / self.page..(at + len).div_ceil(self.page), how)],
                ..Batch::default()
            };
            self.retire(self.retirements(&batch, now));
        }
    }
    impl<C: Card> Arena<C> {
        pub fn unmap(&self, at: u64, len: u64) {
            let mut inner = self.inner();
            let now = inner.card.now();
            inner.table.unmap(at, len, now);
            self.invalidate(Change::Taken(at, len));
        }
        pub fn replaced(&self, at: u64, len: u64) {
            let mut inner = self.inner();
            let now = inner.card.now();
            inner.table.dismiss(at, len, now, Renewal::Copy);
        }
        pub fn flush(&self, give: &[(u64, u64)], stopped: Stopped<'_>) -> Result<u64, VkResult> {
            self.flush_with_commit(&Batch::private(self.page, give), stopped, |_, _| {})
        }
    }

    fn table() -> Table {
        Table::new(PAGE, IDLE)
    }

    fn pooled(
        table: &mut Table,
        give: &[(u64, u64)],
        pools: &[(u64, PoolPage)],
        now: Instant,
    ) -> Plan {
        let mut card = Stub::new(now);
        card.sent().chunks = table.chunks.keys().copied().max().unwrap_or(0);
        let mut batch = Batch::private(PAGE, give);
        for grant in &mut batch.grants {
            grant.pool = pools.iter().find(|(page, _)| *page == grant.from / PAGE).map(|&(_, pool)| pool);
        }
        table.plan_with_card(&batch, now, &mut card)
            .expect("memory is given")
    }

    #[test]
    fn a_freed_heap_is_released_only_once_the_card_has_reached_the_work_given_before() {
        // Lane 1 has reached 5 of the work it was given; lane 2's progress cannot be read.
        let reached = |after: &[(VkSemaphore, u64)]| {
            after.iter().try_fold(true, |done, &(lane, value)| match lane {
                1 => Ok(done && value <= 5),
                _ => Err(VK_ERROR_DEVICE_LOST),
            })
        };
        let mut retiring = vec![
            Retiring { held: "reached", after: Some(vec![(1, 5)]) },
            Retiring { held: "running", after: Some(vec![(1, 6)]) },
            Retiring { held: "no work", after: Some(vec![]) },
            Retiring { held: "unknown", after: Some(vec![(1, 1), (2, 1)]) },
            Retiring { held: "until the device goes", after: None },
        ];
        let mut released = Vec::new();

        let result = retire_reached(&mut retiring, reached, |held| released.push(held));

        assert_eq!(released, ["reached", "no work"]);
        assert_eq!(retiring.iter().map(|one| one.held).collect::<Vec<_>>(), ["running", "unknown", "until the device goes"]);
        assert_eq!(result, Err(VK_ERROR_DEVICE_LOST), "a heap whose progress cannot be read is kept and said so");
    }

    fn plan(table: &mut Table, give: &[(u64, u64)], now: Instant) -> Plan {
        pooled(table, give, &[], now)
    }

    #[derive(Default)]
    pub struct Recorded {
        pub copies: Vec<(Vec<Copy>, Vec<(VkSemaphore, u64)>, u64)>,
        pub binds: Vec<(Vec<Bind>, Vec<(VkSemaphore, u64)>, u64)>,
        pub chunks: u64,
        asked: Vec<u64>,
        bytes: HashMap<(u64, u64), Vec<u8>>,
        pub uploads: Vec<(u64, u64)>,
        pub budget: usize,
        pub room: Option<usize>,
        pub freed: Vec<VkDeviceMemory>,
        pub waited_for: Vec<u64>,
        pub reached: u64,
        pub refuse_wait: Option<VkResult>,
        pub refuse_memory: Option<VkResult>,
        pub refuse_copy: Option<VkResult>,
        pub refuse: Option<VkResult>,
        pub lost: Option<VkResult>,
        pub later: Duration,
        pub shared: bool,
        /// Each import of title RAM asked for, as `(file offset, bytes)`; its memory is `chunks` after it.
        pub imports: Vec<(u64, u64)>,
        pub short_of_ram: u32,
        /// Less RAM is free than is kept for others.
        pub under_floor: bool,
        /// How many more imports there is RAM for.
        pub ram_for: Option<u32>,
        pub refuse_import: Option<VkResult>,
        pub stopped: u32,
        /// Runs while a card home is made.
        pub making: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
    }

    #[derive(Clone)]
    pub struct Stub(pub std::sync::Arc<Mutex<Recorded>>, Instant);

    impl Recorded {
        fn page_at(&self, at: u64) -> Option<Piece> {
            let at = at - at % PAGE;
            let bind = self.binds.iter().rev().flat_map(|(batch, _, _)| batch.iter().rev())
                .find(|bind| (bind.at..bind.at + bind.size).contains(&at))?;
            bind.piece.map(|p| Piece { memory: p.memory, offset: p.offset + (at - bind.at) })
        }

        fn data(&mut self, at: u64) -> &mut [u8] {
            let p = self.page_at(at).expect("card address was not bound");
            let bytes = self.bytes.entry((p.memory, p.offset)).or_insert_with(|| vec![0; PAGE as usize]);
            &mut bytes[(at % PAGE) as usize..]
        }
    }

    impl Stub {
        fn new(now: Instant) -> Self {
            Self(Default::default(), now)
        }

        pub fn write(&self, mut at: u64, mut bytes: &[u8]) {
            let mut card = self.sent();
            while !bytes.is_empty() {
                let dst = card.data(at);
                let n = bytes.len().min(dst.len());
                dst[..n].copy_from_slice(&bytes[..n]);
                bytes = &bytes[n..];
                at += n as u64;
            }
        }

        pub fn read(&self, at: u64, len: u64) -> Vec<u8> {
            self.sent().data(at)[..len as usize].to_vec()
        }

        pub fn at(&self, later: Duration) {
            self.sent().later = later;
        }

        pub fn sent(&self) -> pengvin_probe::MutexGuard<'_, Recorded> {
            self.0.lock().unwrap()
        }
    }

    impl Card for Stub {
        fn memory(&mut self, bytes: u64) -> Result<VkDeviceMemory, VkResult> {
            let mut card = self.sent();
            if let Some(result) = card.refuse_memory {
                return Err(result);
            }
            card.asked.push(bytes);
            card.chunks += 1;
            Ok(card.chunks)
        }

        fn free_memory(&mut self, memory: VkDeviceMemory) {
            self.sent().freed.push(memory);
        }

        fn shared(&self) -> bool {
            self.sent().shared
        }

        fn import_ram(&mut self, _: RawFd, start: u64, len: u64, last: bool) -> Result<VkDeviceMemory, VkResult> {
            let mut card = self.sent();
            if card.under_floor && !last {
                return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            if card.short_of_ram > 0 {
                card.short_of_ram -= 1;
                return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            if let Some(room) = &mut card.ram_for {
                *room = room.checked_sub(1).ok_or(VK_ERROR_OUT_OF_HOST_MEMORY)?;
            }
            if let Some(result) = card.refuse_import {
                return Err(result);
            }
            card.imports.push((start, len));
            card.chunks += 1;
            Ok(card.chunks)
        }

        fn refused(&mut self, _: &str) {
            self.sent().stopped += 1;
        }

        fn home_maker(&self) -> Option<MakeHome> {
            let card = self.clone();
            Some(Box::new(move |_, _| {
                let making = card.sent().making.clone();
                if let Some(making) = making {
                    making();
                }
                let mut card = card.sent();
                card.chunks += 1;
                Some(CardHome { memory: card.chunks, second: 0, window: 0, spots: 0 })
            }))
        }

        fn wait_for(&mut self, value: u64) -> Result<u64, VkResult> {
            let mut card = self.sent();
            if let Some(result) = card.lost {
                return Err(result);
            }
            if let Some(result) = card.refuse_wait {
                return Err(result);
            }
            card.waited_for.push(value);
            if card.reached < value {
                card.reached = value;
            }
            Ok(card.reached)
        }

        fn copy(
            &mut self,
            copies: &[Copy],
            waits: &[(VkSemaphore, u64)],
            signal: u64,
        ) -> Result<(), VkResult> {
            let mut card = self.sent();
            if let Some(result) = card.refuse_copy {
                return Err(result);
            }
            for copy in copies {
                assert_eq!(copy.size, PAGE);
                let src = card.data(copy.at).to_vec();
                card.bytes.insert((copy.to.memory, copy.to.offset), src);
            }
            card.copies.push((copies.to_vec(), waits.to_vec(), signal));
            Ok(())
        }

        fn bind(
            &mut self,
            binds: &[Bind],
            waits: &[(VkSemaphore, u64)],
            signal: u64,
        ) -> Result<(), VkResult> {
            let mut card = self.sent();
            if let Some(result) = card.refuse {
                return Err(result);
            }
            card.binds.push((binds.to_vec(), waits.to_vec(), signal));
            Ok(())
        }

        fn reached(&self) -> Result<u64, VkResult> {
            let card = self.sent();
            card.lost.map_or(Ok(card.reached), Err)
        }

        fn now(&self) -> Instant {
            self.1 + self.sent().later
        }
    }

    pub const CLOCK: VkSemaphore = 0xc10c;
    pub const LANES: [(VkSemaphore, u64); 2] = [(0x1a0e, 7), (0x1a0f, 3)];

    pub fn arena() -> (Arena<Stub>, Stub) {
        let card = Stub::new(Instant::now());
        (arena_on(card.clone()), card)
    }

    pub fn arena_on<C: Card>(card: C) -> Arena<C> {
        Arena::with(card, CLOCK, 0x7f00_0000_0000, 0, SMALL, PAGE, IDLE)
    }

    /// What runs with the lanes' waits.
    pub type Then<'a> = dyn FnMut(&[(VkSemaphore, u64)]) + 'a;

    pub fn lanes(stops: &std::cell::Cell<u32>) -> impl Fn(&mut Then<'_>) -> Result<(), VkResult> + '_ {
        move |then| {
            stops.set(stops.get() + 1);
            then(&LANES);
            Ok(())
        }
    }

    pub fn all_lanes(then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
        then(&LANES);
        Ok(())
    }

    #[test]
    fn a_first_bind_waits_for_nothing_and_later_submissions_wait_for_it() {
        let (arena, card) = arena();
        let stops = std::cell::Cell::new(0);
        assert_eq!(
            arena.wait(),
            None,
            "no bind yet: a submission waits for none"
        );
        assert_eq!(arena.flush(&[(0, 2 * PAGE)], &lanes(&stops)), Ok(1));
        assert_eq!(arena.flush(&[(0, 2 * PAGE)], &lanes(&stops)), Ok(1));
        let sent = card.sent();
        assert_eq!(sent.binds.len(), 1, "what is bound already sends nothing");
        let (binds, waits, signal) = &sent.binds[0];
        assert_eq!((binds.len(), binds[0].at, binds[0].size), (1, 0, 2 * PAGE));
        assert!(binds[0].piece.is_some());
        assert!(waits.is_empty(), "an add reads nothing the card is using");
        assert_eq!(*signal, 1);
        assert_eq!(stops.get(), 0, "the lanes are not stopped for an add");
        assert_eq!(arena.wait(), Some((CLOCK, 1)));
    }

    #[test]
    fn a_replace_waits_for_the_bind_before_it_and_for_every_lane() {
        let (arena, card) = arena();
        let stops = std::cell::Cell::new(0);
        arena.flush(&[(0, PAGE)], &lanes(&stops)).unwrap();
        arena.unmap(0, PAGE);
        assert_eq!(arena.flush(&[(0, PAGE)], &lanes(&stops)), Ok(2));
        let sent = card.sent();
        let old = sent.binds[0].0[0].piece;
        let (binds, waits, signal) = &sent.binds[1];
        assert_eq!(
            binds.len(),
            1,
            "one bind entry puts the new piece in place of the old"
        );
        assert!(binds[0].piece.is_some() && binds[0].piece != old);
        assert_eq!(waits, &[(CLOCK, 1), LANES[0], LANES[1]]);
        assert_eq!(*signal, 2);
        assert_eq!(
            stops.get(),
            1,
            "the lanes are stopped once, around the bind"
        );
        assert_eq!(arena.wait(), Some((CLOCK, 2)));
        assert_eq!(arena.counts().2, 1);
    }

    #[test]
    fn a_removal_past_the_window_waits_for_every_lane() {
        let (arena, card) = arena();
        arena.flush(&[(0, 2 * PAGE)], &all_lanes).unwrap();
        arena.unmap(0, 2 * PAGE);
        card.at(IDLE / 2);
        assert_eq!(arena.flush(&[], &all_lanes), Ok(1));
        assert_eq!(card.sent().binds.len(), 1);
        card.at(IDLE);
        assert_eq!(arena.flush(&[], &all_lanes), Ok(2));
        let sent = card.sent();
        let (binds, waits, _) = &sent.binds[1];
        assert_eq!(
            binds,
            &[Bind {
                at: 0,
                size: 2 * PAGE,
                piece: None
            }]
        );
        assert_eq!(waits, &[(CLOCK, 1), LANES[0], LANES[1]]);
    }

    #[test]
    fn a_piece_is_handed_on_only_after_the_clock_reaches_its_bind() {
        let (arena, card) = arena();
        arena.flush(&[(0, PAGE)], &all_lanes).unwrap();
        let old = card.sent().binds[0].0[0].piece;
        arena.unmap(0, PAGE);
        card.at(IDLE);
        arena.flush(&[], &all_lanes).unwrap();
        assert_eq!(arena.counts().2, 1);
        card.sent().reached = 1;
        arena.flush(&[(PAGE, PAGE)], &all_lanes).unwrap();
        assert_ne!(card.sent().binds[2].0[0].piece, old);
        card.sent().reached = 2;
        arena.flush(&[(2 * PAGE, PAGE)], &all_lanes).unwrap();
        assert_eq!(card.sent().binds[3].0[0].piece, old);
        assert_eq!(arena.counts().2, 0);
    }

    #[test]
    fn each_bind_tells_the_feed_what_it_gave_renewed_and_took_once_it_is_sent() {
        let (arena, card) = arena();
        arena.flush(&[(0, 2 * PAGE)], &all_lanes).unwrap();
        assert_eq!(
            arena.changes(),
            [
                Change::Fresh(0, PAGE),
                Change::Fresh(PAGE, PAGE),
                Change::Given(0, 2 * PAGE)
            ]
        );
        assert!(arena.changes().is_empty(), "each change is told once");
        let scan = arena.feed_state().begin(Some(1)).unwrap();
        arena.feed_state().ready(scan, 2);
        arena.flush(&[(PAGE + 4096, 4096)], &all_lanes).unwrap();
        assert_eq!(arena.changes(), [Change::Given(PAGE + 4096, 4096)]);
        arena.feed_state().ready(scan, 3);
        assert!(arena.feed_state().begin(Some(2)).is_some(), "a late scan restored stale coverage");
        arena.unmap(0, PAGE);
        arena.flush(&[(0, PAGE)], &all_lanes).unwrap();
        assert_eq!(
            arena.changes(),
            [
                Change::Taken(0, PAGE),
                Change::Fresh(0, PAGE),
                Change::Given(0, PAGE)
            ]
        );
        arena.unmap(0, PAGE);
        card.at(IDLE);
        arena.flush(&[], &all_lanes).unwrap();
        assert_eq!(
            arena.changes(),
            [Change::Taken(0, PAGE), Change::Taken(0, PAGE)]
        );
        card.sent().refuse = Some(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        assert!(arena.flush(&[(8 * PAGE, PAGE)], &all_lanes).is_err());
        assert!(arena.changes().is_empty());
    }

    #[test]
    fn a_destructive_bind_publishes_changes_before_releasing_stopped_lanes() {
        let (arena, card) = arena();
        arena
            .flush(&[(0, PAGE)], &|send| {
                send(&[]);
                Ok(())
            })
            .unwrap();
        arena.changes();
        arena.replaced(0, PAGE);
        arena
            .flush(&[(0, PAGE)], &|send| {
                send(&LANES);
                assert_eq!(arena.wait(), Some((CLOCK, 3)));
                assert_eq!(arena.changes(), [Change::Given(0, PAGE)]);
                Ok(())
            })
            .unwrap();
        let sent = card.sent();
        assert_eq!(sent.copies.len(), 1);
        assert_eq!(sent.copies[0].1, [(CLOCK, 1), LANES[0], LANES[1]]);
        assert_eq!(sent.copies[0].2, 2);
        assert_eq!(sent.binds[1].1, [(CLOCK, 2)]);
        assert_eq!(sent.binds[1].2, 3);
    }

    #[test]
    fn replacing_a_view_copies_old_piece_before_binding_new_piece_and_handles_failures() {
        let (arena, card) = arena();
        arena.flush(&[(0, PAGE)], &all_lanes).unwrap();
        let old = card.sent().binds[0].0[0].piece.unwrap();
        arena.replaced(0, 4096);
        card.sent().refuse_copy = Some(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        assert_eq!(
            arena.flush(&[(0, 4096)], &all_lanes),
            Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        );
        assert_eq!(arena.wait(), Some((CLOCK, 1)));
        assert_eq!(arena.counts().2, 0);
        card.sent().refuse_copy = None;
        card.sent().refuse = Some(VK_ERROR_DEVICE_LOST);
        assert_eq!(
            arena.flush(&[(0, 4096)], &all_lanes),
            Err(VK_ERROR_DEVICE_LOST)
        );
        assert_eq!(arena.wait(), Some((CLOCK, 1)));
        assert_eq!(arena.counts().2, 1);
        assert_eq!(card.sent().copies.len(), 1);
        assert_eq!(card.sent().copies[0].2, 2);
        card.sent().refuse = None;
        assert_eq!(arena.flush(&[(0, 4096)], &all_lanes), Ok(4));
        let sent = card.sent();
        assert_eq!(sent.copies.len(), 2);
        let new = sent.binds[1].0[0].piece.unwrap();
        assert_ne!(new, old);
        assert_eq!(
            sent.copies[1].0,
            [Copy {
                at: 0,
                size: PAGE,
                to: new
            }]
        );
        assert_eq!(sent.copies[1].1, [(CLOCK, 2), LANES[0], LANES[1]]);
        assert_eq!(sent.copies[1].2, 3);
        assert_eq!(sent.binds[1].1, [(CLOCK, 3)]);
        assert_eq!(sent.binds[1].2, 4);
        assert_eq!(arena.counts().2, 2);
    }

    pub fn on_the_card(span: u64, idle: Duration) -> (&'static VkContext, Arena, u64) {
        let ctx = VkContext::global().expect("VkContext::global");
        let facts = ctx
            .arena_facts()
            .expect("an arena: this driver maps the title's memory itself");
        if let Some(missing) = facts.missing(span) {
            panic!("no arena of {span:#x} on this host: {missing}");
        }
        let on = ctx
            .arena_host()
            .expect("a device with every fact has the arena's queue");
        let arena = Arena::make(on, span, idle).expect("a host with every fact makes the arena");
        let page = arena.inner().table.page();
        (ctx, arena, page)
    }

    pub fn no_lanes(then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
        then(&[]);
        Ok(())
    }

    const TIMEOUT_NS: u64 = 10_000_000_000;
    const SOURCE: VkFlags = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    pub const DESTINATION: VkFlags = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    pub fn host_buffer(
        ctx: &'static VkContext,
        len: u64,
        usage: VkFlags,
    ) -> crate::vk::context::VkBufferAlloc {
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ctx.create_buffer(len, usage, host, false)
            .expect("a buffer the CPU reaches")
    }

    fn pattern(len: u64, step: u64) -> Vec<u8> {
        (0..len).map(|k| (k * step + (k >> 8)) as u8).collect()
    }

    fn fill(buffer: &crate::vk::context::VkBufferAlloc, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.mapped, bytes.len()) };
    }

    pub fn read(buffer: &crate::vk::context::VkBufferAlloc, len: u64) -> &[u8] {
        unsafe { std::slice::from_raw_parts(buffer.mapped, len as usize) }
    }

    pub fn copy(
        ctx: &VkContext,
        cmd: VkCommandBuffer,
        (from, source): (VkBuffer, u64),
        (to, destination): (VkBuffer, u64),
        size: u64,
    ) {
        let region = VkBufferCopy {
            srcOffset: source,
            dstOffset: destination,
            size,
        };
        unsafe { (ctx.dev.cmd_copy_buffer)(cmd, from, to, 1, &region) };
    }

    fn written(ctx: &VkContext, cmd: VkCommandBuffer, stage: VkFlags64, access: VkFlags64) {
        unsafe {
            ctx.order(
                cmd,
                (
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                ),
                (stage, access),
            )
        }
    }

    pub fn for_a_copy(ctx: &VkContext, cmd: VkCommandBuffer) {
        let (stage, access) = (
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT,
        );
        written(ctx, cmd, stage, access);
    }

    pub fn for_the_cpu(ctx: &VkContext, cmd: VkCommandBuffer) {
        written(
            ctx,
            cmd,
            VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_READ_BIT,
        );
    }

    pub fn send<'a>(
        ctx: &'a VkContext,
        queue: &VkQueueHandle,
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        record: impl FnOnce(VkCommandBuffer),
    ) -> crate::vk::Submitted<'a, ()> {
        ctx.send_once(queue, waits, signals, |cmd| Ok(record(cmd))).unwrap()
    }

    pub fn finish(sent: crate::vk::Submitted<'_, ()>) {
        sent.wait_for(TIMEOUT_NS, || None).expect("what was sent has run");
    }

    #[test]
    fn a_small_arena_on_the_card_is_a_copy_destination_under_the_titles_addresses() {
        let (ctx, arena, page) = on_the_card(SMALL, IDLE);
        assert_eq!(arena.span(), SMALL);
        assert_ne!(arena.base(), 0);
        let (at, len) = (3 * page, 2 * page);
        assert_eq!(arena.flush(&[(at, len)], &no_lanes), Ok(1));
        let bind = arena.wait().expect("a submission waits for the bind");
        assert_eq!(bind, (arena.clock(), 1));

        let sent = host_buffer(ctx, len, SOURCE);
        let back = host_buffer(ctx, len, DESTINATION);
        let bytes = pattern(len, 31);
        fill(&sent, &bytes);
        let copies = send(ctx, ctx.graphics_queue(), &[bind], &[], |cmd| {
            copy(ctx, cmd, (sent.buffer, 0), (arena.buffer(), at), len);
            for_a_copy(ctx, cmd);
            copy(ctx, cmd, (arena.buffer(), at), (back.buffer, 0), len);
            for_the_cpu(ctx, cmd);
        });
        finish(copies);
        assert!(
            read(&back, len) == bytes.as_slice(),
            "the card's pieces hold what was copied under the title's addresses"
        );

        unsafe { arena.destroy() };
    }

    #[test]
    fn a_bind_waits_for_a_lanes_work_and_a_later_submission_waits_for_the_bind() {
        let (ctx, arena, page) = on_the_card(SMALL, IDLE);
        let (at, len) = (8 * page, page);
        let queue = ctx.graphics_queue();
        let lane = ctx.create_timeline_semaphore(0).expect("a lane's clock");
        let gate = ctx.create_timeline_semaphore(0).expect("the gate");
        let [first, second] = [31, 131].map(|step| {
            let buffer = host_buffer(ctx, len, SOURCE);
            let bytes = pattern(len, step);
            fill(&buffer, &bytes);
            (buffer, bytes)
        });
        let [old, new] = [(); 2].map(|()| host_buffer(ctx, len, DESTINATION));

        assert_eq!(arena.flush(&[(at, len)], &no_lanes), Ok(1));
        let write = send(ctx, queue, &[(arena.clock(), 1)], &[], |cmd| {
            copy(ctx, cmd, (first.0.buffer, 0), (arena.buffer(), at), len);
        });
        finish(write);

        let reader = send(ctx, queue, &[(gate, 1)], &[(lane, 1)], |cmd| {
            copy(ctx, cmd, (arena.buffer(), at), (old.buffer, 0), len);
            for_the_cpu(ctx, cmd);
        });
        arena.unmap(at, len);
        let behind_the_lane = |then: &mut dyn FnMut(&[(VkSemaphore, u64)])| {
            then(&[(lane, 1)]);
            Ok(())
        };
        assert_eq!(arena.flush(&[(at, len)], &behind_the_lane), Ok(2));
        let bind = arena.wait().expect("a submission waits for the bind");
        assert_eq!(bind, (arena.clock(), 2));
        let writer = send(ctx, queue, &[bind], &[], |cmd| {
            copy(ctx, cmd, (second.0.buffer, 0), (arena.buffer(), at), len);
            for_a_copy(ctx, cmd);
            copy(ctx, cmd, (arena.buffer(), at), (new.buffer, 0), len);
            for_the_cpu(ctx, cmd);
        });

        let bound = ctx.wait_timeline(arena.clock(), 2, 100_000_000);
        assert!(!bound.expect("the clock"), "the bind ran ahead of the lane");
        assert_eq!(ctx.get_timeline_value(lane).expect("the lane's clock"), 0);
        ctx.signal_timeline(gate, 1).expect("the gate opens");
        finish(reader);
        finish(writer);
        assert_eq!(ctx.get_timeline_value(arena.clock()).expect("the clock"), 2);
        assert!(
            read(&old, len) == first.1.as_slice(),
            "the lane's work read the piece that was there when it was submitted"
        );
        assert!(
            read(&new, len) == second.1.as_slice(),
            "the later submission wrote and read the piece the bind put there"
        );

        ctx.destroy_semaphore(lane);
        ctx.destroy_semaphore(gate);
        unsafe { arena.destroy() };
    }

    #[test]
    fn aliased_pool_pages_share_one_piece_until_the_last_holder_leaves() {
        let mut t = table();
        let now = Instant::now();
        let pool = PoolPage {
            pool: 7,
            offset: 2 * PAGE,
        };
        let (a, b) = (PAGE, 5 * PAGE);

        let p1 = pooled(&mut t, &[(a, PAGE)], &[(1, pool)], now);
        let piece = p1.binds(PAGE)[0].piece.unwrap();
        t.done(p1, 1);
        let free_after_first = t.counts().1;
        assert_eq!(t.pieces(), 1);

        let p2 = pooled(&mut t, &[(b, PAGE)], &[(5, pool)], now);
        assert_eq!(p2.binds(PAGE)[0].piece, Some(piece));
        assert_eq!(
            p2.changes(PAGE).collect::<Vec<_>>(),
            [
                Change::Fresh(b, PAGE),
                Change::Joined {
                    at: b,
                    from: a,
                    len: PAGE,
                }
            ]
        );
        t.done(p2, 2);
        assert_eq!(t.counts(), (2, free_after_first, 0));
        assert_eq!(t.pieces(), 1);
        assert_eq!(t.bound(a), Some(piece));
        assert_eq!(t.bound(b), Some(piece));

        t.unmap(a, PAGE, now);
        let later = now + IDLE + Duration::from_secs(1);
        let p3 = plan(&mut t, &[], later);
        assert_eq!(
            p3.binds(PAGE),
            [Bind {
                at: a,
                size: PAGE,
                piece: None,
            }]
        );
        t.done(p3, 3);
        assert_eq!(t.counts(), (1, free_after_first, 0));
        assert_eq!(t.pieces(), 1);

        t.unmap(b, PAGE, later);
        let p4 = plan(&mut t, &[], later + IDLE + Duration::from_secs(1));
        t.done(p4, 4);
        assert_eq!(t.counts(), (0, free_after_first, 1));
        assert_eq!(t.pieces(), 0);
        t.settle(4, &[]);
        assert_eq!(t.counts(), (0, free_after_first + 1, 0));
    }
}

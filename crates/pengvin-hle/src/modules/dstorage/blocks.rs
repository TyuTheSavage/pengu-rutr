use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant};

const MIB: usize = 1 << 20;
pub(super) const RESERVE: usize = 3072 * MIB;
pub(super) const REFRESH: Duration = Duration::from_secs(1);
const UNUSED_FLOOR: usize = 2048 * MIB;
const UNUSED_REFRESH: Duration = Duration::from_millis(250);

const DECODED_SHARDS: usize = 8;
const DECODED_BASE: usize = 512 * MIB;
const DECODED_MIN: usize = 4 << 10;
const DECODED_MAX: usize = DECODED_CHUNK;
const DECODED_CHUNK: usize = 8 * MIB;

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(super) struct DecodedKey {
    dev: u64,
    ino: u64,
    file_size: u64,
    mtime_ns: u64,
    offset: u64,
    source_size: u32,
    intermediate_size: u32,
    destination_size: u32,
    decoding: u32,
}

impl DecodedKey {
    pub(super) fn new(
        (dev, ino, file_size, mtime_ns): (u64, u64, u64, u64),
        offset: u64,
        source_size: u32,
        intermediate_size: u32,
        destination_size: u32,
        decoding: u32,
    ) -> Self {
        Self {
            dev,
            ino,
            file_size,
            mtime_ns,
            offset,
            source_size,
            intermediate_size,
            destination_size,
            decoding,
        }
    }

    fn shard(self) -> usize {
        let mut h = FastHasher::default();
        self.hash(&mut h);
        (h.finish() as usize) & (DECODED_SHARDS - 1)
    }
}

#[derive(Clone, Copy)]
struct Slot {
    chunk: u32,
    off: u32,
    len: u32,
}

struct Chunk {
    data: Vec<u8>,
    keys: Vec<DecodedKey>,
}

impl Chunk {
    fn try_new(bytes: usize) -> Option<Self> {
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).ok()?;
        Some(Self {
            data,
            keys: Vec::with_capacity(64),
        })
    }
}

struct DecodedShard {
    map: HashMap<DecodedKey, Slot, BuildHasherDefault<FastHasher>>,
    chunks: VecDeque<Chunk>,
    oldest: u32,
    max_chunks: usize,
    chunk_bytes: usize,
    limit: usize,
}

impl Default for DecodedShard {
    fn default() -> Self {
        Self::new(DECODED_CHUNK)
    }
}

impl DecodedShard {
    fn new(chunk_bytes: usize) -> Self {
        Self {
            map: HashMap::default(),
            chunks: VecDeque::new(),
            oldest: 0,
            max_chunks: 0,
            chunk_bytes,
            limit: 0,
        }
    }

    fn retire(&mut self) -> Option<Chunk> {
        let mut chunk = self.chunks.pop_front()?;
        for key in chunk.keys.drain(..) {
            if self.map.get(&key).is_some_and(|slot| slot.chunk == self.oldest) {
                self.map.remove(&key);
            }
        }
        chunk.data.clear();
        self.oldest = self.oldest.wrapping_add(1);
        Some(chunk)
    }

    fn append(&mut self, key: DecodedKey, bytes: &[u8]) {
        if self.max_chunks == 0 || bytes.len() > self.chunk_bytes {
            return;
        }
        if self.chunks.back().is_none_or(|chunk| chunk.data.len() + bytes.len() > self.chunk_bytes) {
            let grown = if self.chunks.len() < self.max_chunks { Chunk::try_new(self.chunk_bytes) } else { None };
            let Some(chunk) = grown.or_else(|| self.retire()) else {
                return;
            };
            self.chunks.push_back(chunk);
        }
        let newest = self.oldest.wrapping_add(self.chunks.len() as u32 - 1);
        let Some(chunk) = self.chunks.back_mut() else {
            return;
        };
        let slot = Slot { chunk: newest, off: chunk.data.len() as u32, len: bytes.len() as u32 };
        chunk.data.extend_from_slice(bytes);
        chunk.keys.push(key);
        self.map.insert(key, slot);
    }

    fn shrink_to(&mut self, limit: usize) -> Vec<Chunk> {
        self.limit = limit;
        self.max_chunks = limit / self.chunk_bytes;
        let mut dropped = Vec::new();
        while self.chunks.len() > self.max_chunks {
            dropped.extend(self.retire());
        }
        dropped
    }

    fn leaves_soon(&self, slot: Slot) -> bool {
        let after = slot.chunk.wrapping_sub(self.oldest) as usize;
        self.chunks.len() == self.max_chunks && after * 2 + 1 < self.chunks.len()
    }

    fn read_into(&self, key: DecodedKey, dst: &mut [u8]) -> Option<bool> {
        let slot = *self.map.get(&key)?;
        if dst.len() != slot.len as usize {
            return None;
        }
        let off = slot.off as usize;
        let chunk = &self.chunks[slot.chunk.wrapping_sub(self.oldest) as usize];
        dst.copy_from_slice(&chunk.data[off..off + dst.len()]);
        Some(self.leaves_soon(slot))
    }

    fn renew(&mut self, key: DecodedKey, bytes: &[u8]) {
        if self.map.get(&key).is_some_and(|&slot| self.leaves_soon(slot)) {
            self.append(key, bytes);
        }
    }

    fn insert(&mut self, key: DecodedKey, bytes: &[u8]) {
        if !self.map.contains_key(&key) {
            self.append(key, bytes);
        }
    }
}

static DECODED: OnceLock<[RwLock<DecodedShard>; DECODED_SHARDS]> = OnceLock::new();
static DECODED_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
static DECODED_CHECK: Mutex<Option<Instant>> = Mutex::new(None);

fn decoded_shards() -> &'static [RwLock<DecodedShard>; DECODED_SHARDS] {
    DECODED.get_or_init(|| std::array::from_fn(|_| RwLock::new(DecodedShard::default())))
}

fn decoded_limit(free: usize) -> usize {
    let base = (free.saturating_sub(RESERVE) / 2).min(DECODED_BASE);
    let short = pengvin_gpu::streamed::short_of_card() as usize;
    let extra = (free.saturating_sub(pengvin_linux::mem::kept_free()) / 2).min(short);
    (base + extra) / DECODED_SHARDS
}

fn current_decoded_limit() -> usize {
    let cached = DECODED_LIMIT.load(Ordering::Relaxed);
    if let Ok(mut last) = DECODED_CHECK.try_lock() {
        let stale = cached == usize::MAX || last.is_none_or(|t| t.elapsed() >= REFRESH);
        if stale {
            let (sampled, free) = available();
            let limit = decoded_limit(free);
            DECODED_LIMIT.store(limit, Ordering::Relaxed);
            *last = Some(sampled);
            return limit;
        }
    }
    if cached == usize::MAX { 0 } else { cached }
}

pub(super) fn decoded_eligible(len: usize) -> bool {
    (DECODED_MIN..=DECODED_MAX).contains(&len)
}

pub(super) fn decoded_active() -> bool {
    let limit = DECODED_LIMIT.load(Ordering::Relaxed);
    let limit = if limit == usize::MAX {
        current_decoded_limit()
    } else {
        limit
    };
    limit >= DECODED_CHUNK
}

pub(super) fn holds_decoded(key: DecodedKey) -> bool {
    let shard = decoded_shards()[key.shard()].read().unwrap_or_else(|e| e.into_inner());
    shard.map.contains_key(&key)
}

pub(super) fn get_decoded_into(key: DecodedKey, dst: &mut [u8]) -> bool {
    if !decoded_eligible(dst.len()) {
        return false;
    }
    let limit = DECODED_LIMIT.load(Ordering::Relaxed);
    if limit == 0 || limit == usize::MAX {
        return false;
    }
    let shard = &decoded_shards()[key.shard()];
    let leaves_soon = {
        let s = shard.read().unwrap_or_else(|e| e.into_inner());
        match s.read_into(key, dst) {
            Some(leaves_soon) => leaves_soon,
            None => return false,
        }
    };
    if leaves_soon && let Ok(mut s) = shard.try_write() {
        s.renew(key, dst);
    }
    true
}

pub(super) fn put_decoded(key: DecodedKey, bytes: &[u8]) {
    if !decoded_eligible(bytes.len()) {
        return;
    }
    let limit = current_decoded_limit();
    if limit == 0 {
        return;
    }
    let shard = &decoded_shards()[key.shard()];
    let dropped = {
        let mut s = shard.write().unwrap_or_else(|e| e.into_inner());
        let dropped = if s.limit != limit {
            s.shrink_to(limit)
        } else {
            Vec::new()
        };
        s.insert(key, bytes);
        dropped
    };
    drop(dropped);
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Key {
    format: u8,
    size: usize,
    packed: usize,
    prefix: [u8; 16],
    suffix: [u8; 16],
}

#[derive(Default)]
struct Blocks {
    data: HashMap<Key, (Arc<Vec<u8>>, bool)>,
    order: VecDeque<Key>,
    bytes: usize,
    limit: usize,
    checked: Option<Instant>,
    refreshing: bool,
}

static BLOCKS: OnceLock<Mutex<Blocks>> = OnceLock::new();
static LARGE: OnceLock<Mutex<Blocks>> = OnceLock::new();

fn blocks(cache: &'static OnceLock<Mutex<Blocks>>) -> MutexGuard<'static, Blocks> {
    cache
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(super) fn clear() {
    for cache in [&BLOCKS, &LARGE] {
        let released = std::mem::take(&mut *blocks(cache));
        drop(released);
    }
    if let Some(shards) = DECODED.get() {
        for shard in shards {
            let released = std::mem::take(&mut *shard.write().unwrap_or_else(|e| e.into_inner()));
            drop(released);
        }
    }
    DECODED_LIMIT.store(usize::MAX, Ordering::Relaxed);
}

pub(super) fn trim_decoded(free: usize) {
    let Some(shards) = DECODED.get() else {
        return;
    };
    let limit = decoded_limit(free);
    DECODED_LIMIT.store(limit, Ordering::Relaxed);
    for shard in shards {
        let dropped = shard
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .shrink_to(limit);
        drop(dropped);
    }
}

type Sample = Mutex<Option<(Instant, usize)>>;

fn sampled(sample: &Sample, every: Duration, measure: fn() -> usize) -> (Instant, usize) {
    let cached = *sample.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(reading) = cached
        && reading.0.elapsed() < every
    {
        return reading;
    }
    let bytes = measure();
    let reading = (Instant::now(), bytes);
    *sample.lock().unwrap_or_else(|e| e.into_inner()) = Some(reading);
    reading
}

pub(super) fn available() -> (Instant, usize) {
    static SAMPLE: Sample = Mutex::new(None);
    sampled(&SAMPLE, REFRESH, pengvin_linux::mem::available)
}

pub(super) fn room_for_file_cache() -> bool {
    static SAMPLE: Sample = Mutex::new(None);
    sampled(&SAMPLE, UNUSED_REFRESH, pengvin_linux::mem::unused).1 > UNUSED_FLOOR
}

impl Blocks {
    fn make_room(&mut self, bytes: usize) -> Vec<Arc<Vec<u8>>> {
        let mut dropped = Vec::new();
        while self.bytes + bytes > self.limit {
            let Some(key) = self.order.pop_front() else {
                break;
            };
            if let Some((_, used)) = self.data.get_mut(&key)
                && std::mem::take(used)
            {
                self.order.push_back(key);
            } else if let Some((buf, _)) = self.data.remove(&key) {
                self.bytes -= buf.capacity();
                dropped.push(buf);
            }
        }
        dropped
    }
}

fn ready(cache: &'static OnceLock<Mutex<Blocks>>, cap: usize) -> MutexGuard<'static, Blocks> {
    let mut c = blocks(cache);
    let now = Instant::now();
    if c.refreshing
        || c.checked
            .is_some_and(|last| now.duration_since(last) < REFRESH)
    {
        return c;
    }
    c.checked = Some(now);
    c.refreshing = true;
    drop(c);
    let (sampled, free) = available();
    let limit = (free.saturating_sub(RESERVE) / 16).min(cap);
    let mut c = blocks(cache);
    if c.checked == Some(now) {
        c.refreshing = false;
        if limit == 0 {
            let retired = std::mem::take(&mut *c);
            c.checked = Some(sampled);
            drop(c);
            drop(retired);
            return blocks(cache);
        }
        c.checked = Some(sampled);
        c.limit = limit;
        if c.bytes > limit {
            let dropped = c.make_room(0);
            drop(c);
            drop(dropped);
            return blocks(cache);
        }
    }
    c
}

pub(super) fn decode<E>(
    format: u8,
    file: bool,
    src: &[u8],
    dst: &mut [u8],
    decode: impl FnOnce(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    let bytes = src.len() + dst.len();
    if src.len() < 256 || !(4096..=8 * MIB).contains(&bytes) {
        return decode(dst);
    }
    let large = format == 7 && file && dst.len() >= MIB;
    let (cache, cap) = if large {
        (&LARGE, 14 * MIB)
    } else {
        (&BLOCKS, 128 * MIB)
    };
    let key = Key {
        format,
        size: dst.len(),
        packed: src.len(),
        prefix: *src.first_chunk().unwrap(),
        suffix: *src.last_chunk().unwrap(),
    };
    let existing = {
        let mut c = ready(cache, cap);
        let max = if large { c.limit } else { c.limit / 8 };
        if bytes > max {
            drop(c);
            return decode(dst);
        }
        if let Some((buf, used)) = c.data.get_mut(&key) {
            *used = true;
            Some(Arc::clone(buf))
        } else {
            None
        }
    };
    if let Some(buf) = existing {
        let (packed, decoded) = buf.split_at(src.len());
        if packed == src {
            dst.copy_from_slice(decoded);
            return Ok(());
        }
        return decode(dst);
    }
    decode(dst)?;
    let mut buf = Vec::new();
    if buf.try_reserve_exact(bytes).is_ok() {
        buf.extend_from_slice(src);
        buf.extend_from_slice(dst);
        let mut c = blocks(cache);
        if buf.capacity() <= c.limit && !c.data.contains_key(&key) {
            let dropped = c.make_room(buf.capacity());
            c.bytes += buf.capacity();
            c.order.push_back(key);
            c.data.insert(key, (Arc::new(buf), false));
            drop(c);
            drop(dropped);
        }
    }
    Ok(())
}

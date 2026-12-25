//! The decoded-result store (`dev.decoded_store_gib`, #1985): the bytes a compressed request
//! from a game file decoded to (after zlib and BCPack, as they land), kept on disk across runs, so
//! that the same request again is a read of the store into its destination, with no inflate and
//! no BCPack decode. The console does both in hardware; here they are a worker's cpu.
//!
//! Ported from larp's store (larp-xmem `crates/larp-hle/src/modules/dstorage/store.rs`,
//! GPL-3.0-or-later), for Linux and PengVIn's settings, and also keeping zlib-only requests.
//!
//! An entry is keyed by what decides its bytes: the game file as the title opened it (its path,
//! size and modification time), the source offset and size, the size between the zlib and BCPack
//! stages (with zlib), the decoding options and the destination size. A request from a memory
//! source is never served, and a decode that failed is never stored.
//!
//! Two files in the store's folder: `data.bin`, records appended one after another (magic, path
//! length, key, path, decoded bytes), and `index.bin`, one fixed record per entry (key, where its
//! data record starts, its lengths, the decoded bytes' CRC-32, the record's own CRC-32), written
//! after the data record. Both start with the store's identity: a magic and the BLAKE3 of the
//! store's format and the BCPack decoder's sources and tables; another identity empties both.
//! At the start the index is read whole: a record whose CRC fails or that points past the data is
//! ignored, and a torn record at the end and data no record names (a run killed while writing)
//! are cut off. A hit reads the record's head and checks its magic, key and path, reads the
//! decoded bytes straight into the destination and checks their CRC; one that fails is dropped
//! from the index and decoded again.
//!
//! Entries are written by one thread at the lowest priority from a queue of at most 256 MiB of
//! decoded bytes (16 MiB under memory pressure). Results that do not fit are skipped, as are
//! duplicates of writes still in flight. The writer takes up to 32 entries or 16 MiB at a time,
//! gathers their small records into writes of up to 256 KiB and publishes their index records in
//! one write. The store stops taking entries at its size limit, and skips entries that would
//! leave less than 4 GiB of free space on its disk. Only one process at a time uses a store (an exclusive lock on
//! `data.bin`). The index in memory is 16 shards, each behind its own lock, so that publication
//! blocks only the readers of the keys it touches.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::{Acquire, Release}};
use std::sync::{Condvar, Mutex, OnceLock, RwLock, TryLockError};
use std::time::Instant;

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB, blocks, trim_after};

const MAGIC: &[u8; 16] = b"pengvin decoded\0";
/// The layout of the two files.
const FORMAT: u32 = 1;
/// Magic and identity.
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"PDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Decoded bytes waiting for the writer.
const QUEUE_BYTES: usize = 256 << 20;
const PRESSURE_BYTES: usize = 16 << 20;
/// Payloads up to this size are merged with their record head into one write.
const WRITE_MERGE_MAX: usize = 16 << 10;
/// Merged records are gathered into data writes of at most this size.
const WRITE_GROUP_BYTES: usize = 256 << 10;
/// The most entries and decoded bytes the writer takes from the queue at a time.
const WRITE_BATCH_MAX: usize = 32;
const WRITE_BATCH_BYTES: usize = 16 << 20;
/// Write scratch above this is given back after a batch.
const SCRATCH_RETAIN_CAP: usize = 8 << 20;
/// The index's shards: a key's shard is picked by bits of its path hash and offset.
const SHARD_BITS: u32 = 4;
const INDEX_SHARDS: usize = 1 << SHARD_BITS;
/// Kept free on top of the floor, for the index records and the file system's own.
const DISK_MARGIN: u64 = 4 << 20;
const INDEX_CHUNK_RECORDS: usize = 910;
/// Results smaller than this are decoded each time: a hit would cost about what it saves.
const SMALLEST: usize = 4 << 10;

const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(OFF);

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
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

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// What decides a request's decoded bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Hash for Key {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.0.chunks_exact(8) {
            state.write_u64(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }
}

type IndexMap = HashMap<Key, Loc, BuildHasherDefault<KeyHasher>>;

impl Key {
    #[inline]
    fn shard(&self) -> usize {
        let path = u64::from_le_bytes(self.0[..8].try_into().unwrap_or_default());
        let offset = u64::from_le_bytes(self.0[24..32].try_into().unwrap_or_default());
        ((path ^ offset).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARD_BITS)) as usize
    }
}

/// One cache line per shard lock, so readers of one shard do not bounce another's line.
#[repr(align(64))]
struct Shard(RwLock<IndexMap>);

/// The index, split by [`Key::shard`]: a reader waits only for writes to its own shard.
struct Shards([Shard; INDEX_SHARDS]);

impl Default for Shards {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Shard(RwLock::new(IndexMap::default()))))
    }
}

impl Shards {
    fn of(&self, key: &Key) -> &RwLock<IndexMap> {
        &self.0[key.shard()].0
    }

    fn get(&self, key: &Key) -> Option<Loc> {
        self.of(key).read().unwrap_or_else(|e| e.into_inner()).get(key).copied()
    }

    fn contains_key(&self, key: &Key) -> bool {
        self.get(key).is_some()
    }

    /// Whether `key` is in the index, or `None` while its shard is being written.
    fn try_contains_key(&self, key: &Key) -> Option<bool> {
        match self.of(key).try_read() {
            Ok(index) => Some(index.contains_key(key)),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner().contains_key(key)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Puts `map` in place of the whole index.
    fn replace(&self, map: IndexMap) {
        let per_shard = map.len() / INDEX_SHARDS;
        let mut maps: [IndexMap; INDEX_SHARDS] =
            std::array::from_fn(|_| IndexMap::with_capacity_and_hasher(per_shard, Default::default()));
        for (key, loc) in map {
            maps[key.shard()].insert(key, loc);
        }
        for (shard, map) in self.0.iter().zip(maps) {
            *shard.0.write().unwrap_or_else(|e| e.into_inner()) = map;
        }
    }

    /// Drops `key` if it still names `bad` (a newer entry for it stays).
    fn evict(&self, key: &Key, bad: Loc) {
        let mut index = self.of(key).write().unwrap_or_else(|e| e.into_inner());
        if index.get(key) == Some(&bad) {
            index.remove(key);
        }
    }

    /// Adds the entries, taking each shard's write lock once.
    fn publish(&self, entries: &mut [(Key, Loc)]) {
        entries.sort_unstable_by_key(|(key, _)| key.shard());
        for group in entries.chunk_by(|a, b| a.0.shard() == b.0.shard()) {
            let mut index = self.of(&group[0].0).write().unwrap_or_else(|e| e.into_inner());
            index.extend(group.iter().copied());
        }
    }
}

/// The bytes the store may still add to its disk: what is free above `floor` and a margin.
/// Free space that cannot be read (`u64::MAX`) leaves nothing.
fn disk_budget(free: u64, floor: u64) -> u64 {
    if free == u64::MAX {
        return 0;
    }
    free.saturating_sub(floor).saturating_sub(DISK_MARGIN)
}

/// The free space to leave on the store's disk.
const FREE_FLOOR: u64 = 4 << 30;

/// The bytes free to an unprivileged writer on the file system holding `dir`, or `u64::MAX`.
fn disk_free(dir: &Path) -> u64 {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return u64::MAX;
    };
    // SAFETY: a zeroed out-struct and a NUL-terminated path.
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut vfs) } != 0 {
        return u64::MAX;
    }
    (vfs.f_bavail as u64).saturating_mul(vfs.f_frsize as u64)
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Queue {
    entries: VecDeque<Entry>,
    reserved: HashSet<Key, BuildHasherDefault<KeyHasher>>,
    bytes: usize,
}

impl Queue {
    fn reserve(&mut self, key: Key, len: usize, available: usize) -> bool {
        let limit = if available <= blocks::RESERVE { PRESSURE_BYTES } else { QUEUE_BYTES };
        if self.bytes + len > limit || !self.reserved.insert(key) {
            return false;
        }
        self.bytes += len;
        true
    }

    fn release(&mut self, entry: &Entry) {
        if self.reserved.remove(&entry.key) {
            self.bytes -= entry.bytes.len();
        }
    }
}

struct Store {
    data: PathBuf,
    read_lock: OnceLock<std::fs::File>,
    closed: AtomicBool,
    cap: u64,
    /// Free space to leave on the disk; `None` writes without asking.
    free_floor: Option<u64>,
    /// How free space is asked (statvfs; tests give their own).
    disk_free: fn(&Path) -> u64,
    low_space_logged: AtomicBool,
    index: Shards,
    queue: Mutex<Queue>,
    wake: Condvar,
}

impl Store {
    fn new(dir: &Path, cap: u64) -> Self {
        Self {
            data: dir.join("data.bin"),
            read_lock: OnceLock::new(),
            closed: AtomicBool::new(false),
            cap,
            // Tests do not depend on the free space of the disk they run on.
            free_floor: (!cfg!(test)).then_some(FREE_FLOOR),
            disk_free,
            low_space_logged: AtomicBool::new(false),
            index: Shards::default(),
            queue: Mutex::default(),
            wake: Condvar::new(),
        }
    }

    fn queue(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn stop(&self) {
        self.closed.store(true, Release);
        let retired = std::mem::take(&mut *self.queue());
        drop(retired);
    }

    fn enqueue(&self, key: Key, path: &str, bytes: &[u8]) {
        if self.closed.load(Acquire) {
            return;
        }
        let (_, available) = blocks::available();
        {
            let mut queue = self.queue();
            if self.closed.load(Acquire) {
                return;
            }
            // The writer releases keys after publication. Check the index under the same
            // queue lock so a decode racing publication cannot queue a second copy. A shard
            // being published to is skipped rather than waited for.
            let Some(known) = self.index.try_contains_key(&key) else { return };
            if known || !queue.reserve(key, bytes.len(), available) {
                return;
            }
        }
        let entry = Entry { key, path: path.into(), bytes: bytes.to_vec() };
        let mut queue = self.queue();
        if self.closed.load(Acquire) {
            queue.release(&entry);
            return;
        }
        queue.entries.push_back(entry);
        drop(queue);
        self.wake.notify_one();
    }
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Keeps decoded results in `dir` across runs, up to `cap` bytes of data. The store is read on
/// a thread of its own; until it is, nothing is served.
pub fn open(dir: PathBuf, cap: u64) {
    if STORE.set(Store::new(&dir, cap)).is_err() {
        return;
    }
    STATE.store(LOADING, Release);
    let started = std::thread::Builder::new().name("decoded store".into()).spawn(move || {
        let _ = pengvin_linux::thread::fall_behind();
        let Some(store) = STORE.get() else { return };
        match load(store, &dir) {
            Ok(files) => {
                STATE.store(READY, Release);
                write(store, files);
            }
            Err(error) => {
                store.stop();
                STATE.store(FAILED, Release);
                tracing::warn!(dir = %dir.display(), %error, "decoded store: cannot be opened; nothing is stored or served");
            }
        }
    });
    if started.is_err() {
        STORE.get().unwrap().stop();
        STATE.store(FAILED, Release);
    }
}

/// The store's identity: its format and the BCPack decoder (its sources and tables), which fix
/// an entry's bytes. A change to what a key means or to the stages before the decoder raises
/// [`FORMAT`].
fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for part in pengvin_formats::bcpack::identity() {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    *hash.finalize().as_bytes()
}

struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.read_at(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn crc(bytes: &[u8]) -> u32 {
    zlib_rs::crc32::crc32(0, bytes)
}

/// Opens the two files (emptied if another identity made them) and reads the index.
fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    std::fs::create_dir_all(dir)?;
    let open = |name: &str| OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join(name));
    let (data, index) = (open("data.bin")?, open("index.bin")?);
    // SAFETY: a file descriptor we hold; flock has no memory effects.
    if unsafe { libc::flock(data.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::other("another process uses this store"));
    }
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    if !(ours(&data) && ours(&index)) {
        let had = data.metadata()?.len();
        data.set_len(0)?;
        index.set_len(0)?;
        data.write_all_at(&header, 0)?;
        index.write_all_at(&header, 0)?;
        tracing::info!(dir = %dir.display(), emptied_mib = had >> 20, "decoded store: new (another decoder, format or none before)");
        return Ok(Files { data, index, data_end: HEADER, index_end: HEADER });
    }
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let capacity = whole.min(store.cap.min(data_len) as usize / SMALLEST);
    let mut map = IndexMap::with_capacity_and_hasher(capacity, Default::default());
    let (mut data_end, mut bad) = (HEADER, 0u64);
    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD];
    let (mut remaining, mut index_end) = (whole, HEADER);
    'records: while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD;
        read_all_at(&index, &mut chunk[..bytes], index_end)?;
        for record in chunk[..bytes].chunks_exact(INDEX_RECORD) {
            let word = |off: usize| u32::from_le_bytes(record[off..off + 4].try_into().unwrap_or_default());
            let loc = Loc {
                offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
                path_len: word(KEY + 8),
                len: word(KEY + 12),
                crc: word(KEY + 16),
            };
            if crc(&record[..INDEX_RECORD - 4]) != word(INDEX_RECORD - 4)
                || loc.offset < HEADER
                || loc.offset.saturating_add(loc.record_len()) > data_len
            {
                bad += 1;
            } else {
                let end = loc.offset + loc.record_len();
                if end > store.cap {
                    break 'records;
                }
                map.insert(Key(record[..KEY].try_into().unwrap_or([0; KEY])), loc);
                data_end = data_end.max(end);
            }
            index_end += INDEX_RECORD as u64;
        }
        remaining -= take;
    }
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mib = data_end >> 20,
        cap_gib = store.cap >> 30,
        bad_records = bad,
        trimmed_index_bytes = index_len - index_end,
        trimmed_data_bytes = data_len - data_end,
        "decoded store: read"
    );
    store.index.replace(map);
    Ok(Files { data, index, data_end, index_end })
}

#[derive(Default)]
struct Batch {
    /// Record heads and merged payloads not yet written, ending at `Files::data_end`.
    data: Vec<u8>,
    records: Vec<u8>,
    pending: Vec<(Key, Loc)>,
    /// Bytes the disk may still take in this batch; asked at its first entry.
    available: Option<u64>,
}

impl Batch {
    fn flush_data(&mut self, files: &Files) -> std::io::Result<()> {
        if !self.data.is_empty() {
            files.data.write_all_at(&self.data, files.data_end - self.data.len() as u64)?;
            self.data.clear();
        }
        Ok(())
    }

    fn append(&mut self, store: &Store, files: &mut Files, entry: &Entry) -> std::io::Result<()> {
        // While the index was loading, a producer could not yet see this record; and one batch
        // may carry a key twice only if the queue let it, which it does not, but stay safe.
        if store.index.contains_key(&entry.key) || self.pending.iter().any(|(key, _)| *key == entry.key) {
            return Ok(());
        }
        let bytes = &entry.bytes;
        let (Ok(path_len), Ok(len)) = (u32::try_from(entry.path.len()), u32::try_from(bytes.len())) else {
            return Ok(());
        };
        let mut loc = Loc { offset: files.data_end, path_len, len, crc: 0 };
        if files.data_end.saturating_add(loc.record_len()) > store.cap {
            if !store.closed.swap(true, Release) {
                tracing::info!(cap_gib = store.cap >> 30, "decoded store: full; nothing more is stored");
            }
            return Ok(());
        }
        if let Some(floor) = store.free_floor {
            let available = self.available.get_or_insert_with(|| {
                disk_budget((store.disk_free)(store.data.parent().unwrap_or(Path::new("."))), floor)
            });
            let growth = loc.record_len() + INDEX_RECORD as u64;
            if growth > *available {
                if !store.low_space_logged.swap(true, Release) {
                    tracing::warn!(
                        floor_mib = floor >> 20,
                        "decoded store: too little or unknown free space on its disk; results are not stored while it lasts"
                    );
                }
                return Ok(());
            }
            *available -= growth;
        }
        loc.crc = crc(bytes);
        let head_len = RECORD_HEAD + entry.path.len();
        let merge = bytes.len() <= WRITE_MERGE_MAX;
        let buffered = if merge { head_len + bytes.len() } else { head_len };
        if self.data.len() + buffered > WRITE_GROUP_BYTES {
            self.flush_data(files)?;
        }
        let buf = &mut self.data;
        buf.reserve(buffered);
        buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        buf.extend_from_slice(&loc.path_len.to_le_bytes());
        buf.extend_from_slice(&entry.key.0);
        buf.extend_from_slice(entry.path.as_bytes());
        files.data_end += head_len as u64;
        if merge {
            buf.extend_from_slice(bytes);
            files.data_end += bytes.len() as u64;
        } else {
            self.flush_data(files)?;
            files.data.write_all_at(bytes, files.data_end)?;
            files.data_end += bytes.len() as u64;
        }
        let mut record = [0u8; INDEX_RECORD];
        record[..KEY].copy_from_slice(&entry.key.0);
        record[KEY..KEY + 8].copy_from_slice(&loc.offset.to_le_bytes());
        record[KEY + 8..KEY + 12].copy_from_slice(&loc.path_len.to_le_bytes());
        record[KEY + 12..KEY + 16].copy_from_slice(&loc.len.to_le_bytes());
        record[KEY + 16..KEY + 20].copy_from_slice(&loc.crc.to_le_bytes());
        let own = crc(&record[..INDEX_RECORD - 4]);
        record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
        self.records.extend_from_slice(&record);
        self.pending.push((entry.key, loc));
        Ok(())
    }

    /// Writes what is gathered of the data, then the index records, then shows the entries.
    fn publish(&mut self, store: &Store, files: &mut Files) -> std::io::Result<()> {
        self.available = None;
        if let Err(error) = self.flush_data(files) {
            self.data.clear();
            self.records.clear();
            self.pending.clear();
            return Err(error);
        }
        if self.records.is_empty() {
            return Ok(());
        }
        let written = files.index.write_all_at(&self.records, files.index_end);
        let records = self.records.len() as u64;
        self.records.clear();
        if let Err(error) = written {
            self.pending.clear();
            return Err(error);
        }
        files.index_end += records;
        for (_, loc) in &self.pending {
            pengvin_probe::tally!("streaming: decoded results stored", u64::from(loc.len));
        }
        store.index.publish(&mut self.pending);
        self.pending.clear();
        Ok(())
    }
}

fn write(store: &Store, mut files: Files) {
    let mut entries = Vec::with_capacity(WRITE_BATCH_MAX);
    let mut batch = Batch::default();
    let mut last_write: Option<Instant> = None;
    loop {
        let mut queue = store.queue();
        if queue.entries.is_empty() {
            if store.closed.load(Acquire) {
                break;
            }
            let Some(last) = last_write else {
                drop(store.wake.wait(queue).unwrap_or_else(|e| e.into_inner()));
                continue;
            };
            if last.elapsed() >= blocks::REFRESH {
                drop(queue);
                let (_, available) = blocks::available();
                queue = store.queue();
                if !queue.entries.is_empty() {
                    continue;
                }
                if queue.reserved.is_empty() && last.elapsed() >= trim_after(available) {
                    let retired = std::mem::take(&mut *queue);
                    drop(queue);
                    drop(retired);
                    batch = Batch::default();
                    last_write = None;
                    continue;
                }
            }
            drop(store.wake.wait_timeout(queue, blocks::REFRESH).unwrap_or_else(|e| e.into_inner()));
            continue;
        }
        let mut bytes = 0;
        while entries.len() < WRITE_BATCH_MAX && let Some(entry) = queue.entries.front() {
            let next = bytes + entry.bytes.len();
            if bytes != 0 && next > WRITE_BATCH_BYTES {
                break;
            }
            bytes = next;
            entries.push(queue.entries.pop_front().unwrap());
        }
        drop(queue);
        let result = entries.iter()
            .try_for_each(|entry| batch.append(store, &mut files, entry))
            .and_then(|()| batch.publish(store, &mut files));
        if let Err(error) = result {
            tracing::warn!(%error, "decoded store: a write failed; nothing more is stored in this run");
            break;
        }
        let mut queue = store.queue();
        for entry in &entries {
            queue.release(entry);
        }
        drop(queue);
        entries.clear();
        last_write = Some(Instant::now());
        if batch.data.capacity() > SCRATCH_RETAIN_CAP {
            batch.data = Vec::new();
        }
    }
    store.stop();
    // Readers still rely on the exclusive flock after the writer stops.
    let _ = store.read_lock.set(files.data);
}

/// A game file the title opened, as the store tells it apart: its path as the title gave it
/// (lower case), its size and its modification time.
pub(super) struct FileId {
    path: Box<str>,
    path_hash: u64,
    dev: u64,
    ino: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(super) fn of(path: &str, file: &std::fs::File, shown: bool) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let lower = path.to_lowercase();
        // Overlaid mod files share the title's path with stock files (and across mod versions), so
        // mix the host identity (dev/ino/ctime) into the stored path and key hash while leaving
        // stock entries unchanged.
        let path: Box<str> = if shown {
            format!(
                "{lower}\0overlay:{:x}:{:x}:{:x}:{:x}",
                meta.dev(),
                meta.ino(),
                meta.ctime(),
                meta.ctime_nsec()
            )
            .into()
        } else {
            lower.into()
        };
        Some(FileId {
            path_hash: path.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)),
            path,
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.size(),
            time: (meta.mtime() as u64).wrapping_mul(1_000_000_000).wrapping_add(meta.mtime_nsec() as u64),
        })
    }

    pub(super) fn identity(&self) -> (u64, u64, u64, u64) {
        (self.dev, self.ino, self.size, self.time)
    }
}

impl Key {
    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate = if decoding & ZLIB != 0 { request.intermediate_size } else { 0 };
        for (i, w) in [file.path_hash, file.size, file.time, request.offset].iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in [request.source_size, intermediate, request.destination_size, decoding as u32].iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }
}

/// A request the store could serve or keep.
pub(super) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

/// The store's interest in a request: a compressed one (zlib, BCPack or both) from a game file,
/// while the store is open.
pub(super) fn wanted<'a>(request: &Request, file: impl FnOnce() -> Option<&'a FileId>) -> Option<Wanted<'a>> {
    if request.options & (ZLIB | BCPACK) == 0
        || request.options & MEMORY_SOURCE != 0
        || (request.destination_size as usize) < SMALLEST
        || !matches!(STATE.load(Acquire), LOADING | READY)
    {
        return None;
    }
    let file = file()?;
    Some(Wanted { key: Key::of(file, request), file })
}

thread_local! {
    /// This thread's handle on the data file and its buffer for a record's head.
    static READER: RefCell<Option<std::fs::File>> = const { RefCell::new(None) };
}

impl Wanted<'_> {
    /// Fills `out` with the stored result when there is one of exactly its length, checked.
    pub(super) fn get_into(&self, out: &mut [u8]) -> bool {
        if STATE.load(Acquire) != READY {
            return false;
        }
        let Some(store) = STORE.get() else { return false };
        let Some(loc) = store.index.get(&self.key) else {
            return false;
        };
        if loc.len as usize != out.len() {
            return false;
        }
        let head_len = RECORD_HEAD + loc.path_len as usize;
        let read = READER.with(|cell| {
            let mut reader = cell.borrow_mut();
            if reader.is_none() {
                *reader = std::fs::File::open(&store.data).ok();
            }
            let file = reader.as_ref()?;
            let mut head = vec![0u8; head_len];
            let ok = read_all_at(file, &mut head, loc.offset).is_ok()
                && read_all_at(file, out, loc.offset + head_len as u64).is_ok();
            Some(ok && head[..4] == RECORD_MAGIC.to_le_bytes()
                && head[4..8] == loc.path_len.to_le_bytes()
                && head[8..RECORD_HEAD] == self.key.0
                && head[RECORD_HEAD..] == *self.file.path.as_bytes())
        });
        match read {
            Some(true) if crc(out) == loc.crc => {
                pengvin_probe::tally!("streaming: decoded results served", out.len() as u64);
                true
            }
            Some(_) => {
                pengvin_probe::tally!("streaming: decoded results refused", 1);
                store.index.evict(&self.key, loc);
                false
            }
            None => false,
        }
    }

    /// Hands a request's decoded bytes to the writer, if its queue has room for them.
    pub(super) fn keep(&self, bytes: &[u8]) {
        let Some(store) = STORE.get() else { return };
        store.enqueue(self.key, &self.file.path, bytes);
    }
}

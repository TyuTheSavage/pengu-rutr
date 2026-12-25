use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, params};

use super::super::first_use::{Request, Visit};
use super::super::objects::StageInput;
use super::super::pipeline::{Built, Refusal, Why};
use super::layout::Peer;
use super::receipts::{self, Receipts, Stages};
use super::{ObjectStore, ObjectStoreIdentity, hex_32};

pub(super) type Key = [u8; 32];
const DATABASE: &str = "catalog-v1.sqlite3";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS stores(
    root TEXT PRIMARY KEY, vendor INTEGER, device INTEGER, uuid BLOB, version INTEGER,
    translator BLOB, layout BLOB, used INTEGER
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS binaries(
    root TEXT, key BLOB, digest BLOB, cost INTEGER DEFAULT 0, uses INTEGER DEFAULT 0,
    used INTEGER, PRIMARY KEY(root,key)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS identical ON binaries(digest);
CREATE TABLE IF NOT EXISTS rejected(
    target TEXT, digest BLOB, PRIMARY KEY(target,digest)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS translations(
    recipe BLOB, paths INTEGER, signature BLOB, digest BLOB, cost INTEGER, uses INTEGER DEFAULT 0,
    used INTEGER, PRIMARY KEY(recipe,signature)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS modules ON translations(digest);
CREATE TABLE IF NOT EXISTS plans(
    kind TEXT, seed BLOB, root TEXT, indexed INTEGER, shards BLOB, journal BLOB, PRIMARY KEY(kind,seed)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS members(
    kind TEXT, seed BLOB, shard INTEGER, keys BLOB, PRIMARY KEY(kind,seed,shard)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS jobs(
    root TEXT, key BLOB, objects BLOB, cost INTEGER, used INTEGER, status INTEGER, PRIMARY KEY(root,key)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS first_requests_v1(
    vendor INTEGER, device INTEGER, session INTEGER, position INTEGER, generation INTEGER, request BLOB,
    PRIMARY KEY(vendor,device,session DESC,position)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS first_frames_v1(
    vendor INTEGER, device INTEGER, session INTEGER, position INTEGER, frame INTEGER, phase INTEGER, variant BLOB,
    PRIMARY KEY(vendor,device,session DESC,position)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS first_compilers_v1(
    vendor INTEGER, device INTEGER, session INTEGER, stamp BLOB,
    PRIMARY KEY(vendor,device,session DESC)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS predicted_variants_v1(
    vendor INTEGER, device INTEGER, request BLOB, stamp BLOB, variant BLOB,
    PRIMARY KEY(vendor,device,request)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS sequence(
    root TEXT, key BLOB, phase INTEGER, position INTEGER, waits INTEGER, runs INTEGER, used INTEGER,
    PRIMARY KEY(root,key)
) WITHOUT ROWID;
";

/// Atomically pre-creates a new SQLite file (`O_CREAT | O_EXCL`) and sets `FS_NOCOW_FL` on Btrfs
/// so random-write database and WAL pages avoid CoW write-amplification without disabling
/// compression/checksumming on the surrounding immutable shader-object directories. Existing files
/// are never opened or closed (avoiding releasing another connection's process-wide POSIX locks).
fn disable_cow_if_new(path: &Path) {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use std::fs::OpenOptions;
        use std::os::fd::AsRawFd;
        const FS_IOC_GETFLAGS: libc::Ioctl = 0x8008_6601u32 as libc::Ioctl;
        const FS_IOC_SETFLAGS: libc::Ioctl = 0x4008_6602u32 as libc::Ioctl;
        const FS_NOCOW_FL: libc::c_long = 0x0080_0000;
        let Ok(file) = OpenOptions::new().create_new(true).write(true).open(path) else {
            return;
        };
        let fd = file.as_raw_fd();
        let mut flags: libc::c_long = 0;
        // SAFETY: `fd` is a live newly created empty file descriptor and `flags` is writable.
        if unsafe { libc::ioctl(fd, FS_IOC_GETFLAGS, &mut flags) } != 0 {
            return;
        }
        if flags & FS_NOCOW_FL != 0 {
            return;
        }
        flags |= FS_NOCOW_FL;
        // SAFETY: as above; non-CoW filesystems return EOPNOTSUPP/EINVAL and are ignored.
        let _ = unsafe { libc::ioctl(fd, FS_IOC_SETFLAGS, &flags) };
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let _ = path;
}

const BATCH_BUSY_TIMEOUT: Duration = Duration::from_secs(2);
const LIVE_BUSY_TIMEOUT: Duration = Duration::from_millis(25);
const DISCARD_BATCH: usize = 256;
const DELETE_STAGES_SQL: &str =
    "DELETE FROM stages INDEXED BY stage_content WHERE root=? AND content=?";
const DELETE_TRANSLATIONS_SQL: &str =
    "DELETE FROM translations INDEXED BY modules WHERE digest=?";

fn connect(base: &Path) -> rusqlite::Result<Connection> {
    disable_cow_if_new(&base.join(DATABASE));
    disable_cow_if_new(&base.join(format!("{DATABASE}-wal")));
    disable_cow_if_new(&base.join(format!("{DATABASE}-shm")));
    let db = Connection::open(base.join(DATABASE))?;
    db.busy_timeout(BATCH_BUSY_TIMEOUT)?;
    db.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA synchronous=NORMAL;
         PRAGMA wal_autocheckpoint=8192;
         PRAGMA cache_size=-16384;
         PRAGMA temp_store=MEMORY;
         PRAGMA trusted_schema=OFF;",
    )?;
    db.execute_batch(SCHEMA)?;
    db.execute_batch(receipts::SCHEMA)?;
    Ok(db)
}

fn reader(base: &Path) -> rusqlite::Result<Connection> {
    let db = Connection::open_with_flags(base.join(DATABASE), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    db.busy_timeout(LIVE_BUSY_TIMEOUT)?;
    db.execute_batch("PRAGMA cache_size=-4096; PRAGMA trusted_schema=OFF;")?;
    Ok(db)
}

fn title_asks() -> bool {
    super::super::objects::warm::listing() && !super::super::objects::warm::background()
}

fn corrupt(why: &rusqlite::Error) -> bool {
    matches!(
        why.sqlite_error_code(),
        Some(rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase)
    )
}

fn invalid_header(base: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = File::open(base.join(DATABASE)) else {
        return false;
    };
    let Ok(meta) = file.metadata() else { return false };
    if meta.len() == 0 {
        return false;
    }
    let mut header = [0; 16];
    !meta.len().is_multiple_of(512) || (file.read_exact(&mut header).is_ok() && &header != b"SQLite format 3\0")
}

fn recover_database(base: &Path, guard: &File) -> Result<Connection, Box<dyn std::error::Error>> {
    let suspect = base.join("catalog.suspect");
    let checked = || -> rusqlite::Result<Option<Connection>> {
        if invalid_header(base) {
            return Ok(None);
        }
        let db = connect(base)?;
        if suspect.exists() {
            let integrity = db.query_row("PRAGMA quick_check(1)", [], |r| r.get::<_, String>(0))?;
            if integrity != "ok" {
                return Ok(None);
            }
            let _ = std::fs::remove_file(&suspect);
        }
        Ok(Some(db))
    };
    let open = || match checked() {
        Err(why) if corrupt(&why) => Ok(None),
        result => result,
    };
    if let Some(db) = open()? {
        return Ok(db);
    }
    guard.try_lock()?;
    if let Some(db) = open()? {
        return Ok(db);
    }
    for suffix in ["-wal", "-shm", "-journal", ""] {
        let name = format!("{DATABASE}{suffix}");
        match std::fs::rename(base.join(&name), base.join(format!("{name}.damaged"))) {
            Ok(()) => {}
            Err(why) if why.kind() == std::io::ErrorKind::NotFound && !suffix.is_empty() => {}
            Err(why) => return Err(why.into()),
        }
    }
    let _ = std::fs::remove_file(suspect);
    tracing::warn!("rebuilding the shader catalog from retained objects");
    Ok(connect(base)?)
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
pub(in crate::d3d12x) enum Outcome {
    Ready = 0,
    Translation = 1,
    Driver = 2,
    Retry = 3,
    Quarantined = 4,
    Pending = 5,
}

impl Outcome {
    pub(in crate::d3d12x) fn of(result: Built, refusal: Option<&Refusal>) -> Self {
        match refusal.map(|r| &r.why) {
            Some(Why::Translation(_)) => Self::Translation,
            Some(Why::Driver(_)) => Self::Driver,
            _ if result == Built::Failed => Self::Retry,
            _ => Self::Ready,
        }
    }
}

pub(in crate::d3d12x) struct Catalog {
    db: Mutex<Connection>,
    title: Option<Mutex<Connection>>,
    _guard: File,
    pub(super) root: String,
    pub(super) receipts: Receipts,
    base: PathBuf,
    identity: ObjectStoreIdentity,
    session: OnceLock<i64>,
    prior: OnceLock<HashMap<Key, smallvec::SmallVec<[Key; 1]>>>,
    pub restored: AtomicU64,
    pub translated: AtomicU64,
    pub recovered: AtomicU64,
    pub(super) layout_hits: AtomicU64,
    pub saved_us: AtomicU64,
}

impl Catalog {
    pub(super) fn open(base: &Path, id: ObjectStoreIdentity) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_with_mode(base, id, super::super::objects::warm::listing())
    }

    fn open_with_mode(
        base: &Path,
        id: ObjectStoreIdentity,
        live: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let guard = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(base.join("catalog.lock"))?;
        guard.lock_shared()?;
        let db = recover_database(base, &guard)?;
        guard.lock_shared()?;
        let root = id.dir_name();
        db.execute(
            "INSERT OR REPLACE INTO stores VALUES (?,?,?,?,?,?,?,unixepoch())",
            params![
                root,
                id.device.0,
                id.device.1,
                id.shader_binary_uuid,
                id.shader_binary_version,
                id.bindings,
                id.layout
            ],
        )?;
        let receipts = Receipts::open(&db, &root)?;
        if live {
            db.busy_timeout(LIVE_BUSY_TIMEOUT)?;
        }
        Ok(Self {
            receipts,
            db: Mutex::new(db),
            title: live.then(|| reader(base).ok()).flatten().map(Mutex::new),
            _guard: guard,
            base: base.to_owned(),
            root,
            identity: id,
            session: OnceLock::new(),
            prior: OnceLock::new(),
            restored: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            recovered: AtomicU64::new(0),
            layout_hits: AtomicU64::new(0),
            saved_us: AtomicU64::new(0),
        })
    }

    pub(super) fn deferred(&self) -> Option<&'static Self> {
        title_asks()
            .then(super::super::backend::initialized)
            .flatten()
            .and_then(|vk| vk.object_store.catalog.as_ref())
            .filter(|catalog| std::ptr::eq(*catalog, self))
    }

    pub(super) fn access<T>(&self, f: impl FnOnce(&mut Connection) -> rusqlite::Result<T>) -> Option<T> {
        self.run(&self.db, f)
    }

    pub(super) fn look<T>(&self, f: impl FnOnce(&mut Connection) -> rusqlite::Result<T>) -> Option<T> {
        self.run(self.title.as_ref().filter(|_| title_asks()).unwrap_or(&self.db), f)
    }

    fn run<T>(&self, db: &Mutex<Connection>, f: impl FnOnce(&mut Connection) -> rusqlite::Result<T>) -> Option<T> {
        f(&mut db.lock().unwrap_or_else(|e| e.into_inner()))
            .inspect_err(|why| {
                if corrupt(why) {
                    let _ = File::create(self.base.join("catalog.suspect"));
                }
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| tracing::warn!(%why, "shader catalog unavailable; using individual entries"));
            })
            .ok()
    }

    pub(super) fn module_path(&self, digest: &Key) -> PathBuf {
        let hex = hex_32(digest);
        self.base
            .join("translations-v1")
            .join(&hex[..2])
            .join(format!("{hex}.zst"))
    }

    pub(in crate::d3d12x) fn claim(&self, kind: &str, key: &Key) -> Option<File> {
        let dir = self.base.join("locks").join(kind);
        std::fs::create_dir_all(&dir).ok()?;
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(&hex_32(key)[..3]))
            .ok()?;
        let claimed = if title_asks() && !pengvin_linux::thread::is_behind() {
            file.try_lock().is_ok()
        } else {
            file.lock().is_ok()
        };
        claimed.then_some(file)
    }

    pub(super) fn prior_contents(&self, input: &Key) -> &[Key] {
        let prior = self.prior.get_or_init(|| {
            let id = self.identity;
            self.access(|db| {
                let mut query = db.prepare(
                    "SELECT s.input,s.content FROM stores t CROSS JOIN stages s ON s.root=t.root
                     WHERE t.vendor=?1 AND t.device=?2 AND t.uuid=?3 AND t.version<=?4
                     LIMIT 65536",
                )?;
                let mut rows = query.query(params![id.device.0, id.device.1, id.shader_binary_uuid, id.shader_binary_version])?;
                let mut sources = HashMap::<Key, smallvec::SmallVec<[Key; 1]>>::new();
                while let Some(row) = rows.next()? {
                    let (Ok(input), Ok(content)) = (row.get::<_, Key>(0), row.get::<_, Key>(1)) else { continue };
                    let candidates = sources.entry(input).or_default();
                    if candidates.len() < 16 && !candidates.contains(&content) {
                        candidates.push(content);
                    }
                }
                Ok(sources)
            })
            .unwrap_or_default()
        });
        prior.get(input).map_or(&[], |keys| keys.as_slice())
    }

    pub(in crate::d3d12x) fn previous_stores(&self) -> Vec<(PathBuf, bool)> {
        let id = self.identity;
        let siblings = id.indexed.map(|layout| layout.compatible()).unwrap_or_default();
        self.access(|db| {
            let mut query = db.prepare(
                "SELECT root,translator,layout FROM stores
                 WHERE vendor=? AND device=? AND uuid=? AND version=? AND root<>?
                 ORDER BY used DESC",
            )?;
            let mut rows = query.query(params![
                id.device.0,
                id.device.1,
                id.shader_binary_uuid,
                id.shader_binary_version,
                self.root,
            ])?;
            let mut roots = Vec::new();
            while let Some(row) = rows.next()? {
                let (Ok(root), Ok(bindings)) = (row.get::<_, String>(0), row.get(1)) else {
                    continue;
                };
                let layout = row.get(2)?;
                let changed = layout != id.layout;
                if changed && (bindings != id.bindings || !siblings.contains(&layout)) {
                    continue;
                }
                let previous = ObjectStoreIdentity { bindings, layout, ..id };
                if root == previous.dir_name() {
                    roots.push((self.base.join(root), changed));
                }
            }
            Ok(roots)
        })
        .unwrap_or_default()
    }

    pub(super) fn peers(&self) -> Vec<Peer> {
        let id = self.identity;
        let siblings = id.indexed.map(|layout| layout.compatible()).unwrap_or_default();
        self.access(|db| {
            let mut query = db.prepare(
                "SELECT uuid,version,layout FROM stores
                WHERE vendor=?1 AND device=?2 AND ((layout=?3 AND (uuid=?4 OR ?1=4318))
                    OR (uuid=?4 AND version=?5))
                GROUP BY uuid,version,layout
                ORDER BY (uuid=?4 AND version<=?5) DESC, (uuid=?4) DESC, version DESC, max(used) DESC",
            )?;
            let mut rows = query.query(params![
                id.device.0,
                id.device.1,
                id.layout,
                id.shader_binary_uuid,
                id.shader_binary_version
            ])?;
            let mut peers = Vec::new();
            while let Some(row) = rows.next()? {
                let peer = ObjectStoreIdentity {
                    shader_binary_uuid: row.get(0)?,
                    shader_binary_version: row.get(1)?,
                    layout: row.get(2)?,
                    ..id
                };
                let same_uuid = id.shader_binary_uuid == peer.shader_binary_uuid;
                let same_driver = same_uuid && id.shader_binary_version == peer.shader_binary_version;
                let nvk_compatible = same_uuid && id.shader_binary_version >= peer.shader_binary_version;
                let same_layout = peer.layout == id.layout;
                if (same_driver && same_layout) || (!same_layout && !siblings.contains(&peer.layout)) {
                    continue;
                }
                let path = self.base.join(peer.spirv_dir_name());
                if path.is_dir() {
                    peers.push(Peer { path, same_driver, nvk_compatible, same_layout });
                }
            }
            Ok(peers)
        })
        .unwrap_or_default()
    }

    pub(super) fn rejected(&self, digest: &Key) -> bool {
        self.look(|db| {
            db.prepare_cached("SELECT EXISTS(SELECT 1 FROM rejected WHERE target=? AND digest=?)")?
                .query_row(params![self.root, digest], |row| row.get(0))
        })
        .unwrap_or(false)
    }

    pub(super) fn reject(&self, digest: &Key) {
        self.access(|db| {
            db.execute(
                "INSERT OR IGNORE INTO rejected VALUES (?,?)",
                params![self.root, digest],
            )
        });
    }

    pub(super) fn identical(&self, digest: &Key) -> Option<PathBuf> {
        let (root, key): (String, Key) = self.access(|db| {
            db.prepare_cached("SELECT root,key FROM binaries WHERE digest=? LIMIT 1")?
                .query_row([digest], |row| Ok((row.get(0)?, row.get(1)?)))
                .optional()
        })??;
        valid_root(&root).then(|| ObjectStore::entry_path_in(&self.base.join(root), &key))
    }

    pub(in crate::d3d12x) fn binary(&self, key: &Key, digest: &Key, cost: u64) {
        let key = self.receipts.stages.resolve(key);
        self.access(|db| {
            db.prepare_cached(
                "INSERT INTO binaries(root,key,digest,cost,used) VALUES (?,?,?,?,unixepoch())
            ON CONFLICT(root,key) DO UPDATE SET digest=excluded.digest,cost=max(cost,excluded.cost),used=unixepoch()",
            )?
            .execute(params![self.root, key, digest, cost as i64])
        });
    }

    pub(in crate::d3d12x) fn job(&self, key: &Key, objects: &[Key], cost: u64, status: Outcome) {
        let files = if status == Outcome::Ready {
            job_files(&self.base.join(&self.root), &self.receipts.stages, objects).unwrap_or_default()
        } else {
            pengvin_shader::SOURCE_HASH.as_bytes().to_vec()
        };
        self.access(|db| {
            db.prepare_cached(
                "INSERT INTO jobs VALUES (?,?,?,?,unixepoch(),?) ON CONFLICT(root,key) DO UPDATE SET
            objects=excluded.objects, cost=max(cost,excluded.cost), used=unixepoch(), status=excluded.status",
            )?
            .execute(params![self.root, key, files, cost as i64, status as u8])
        });
    }

    pub(in crate::d3d12x) fn costs(&self) -> HashMap<Key, u64> {
        self.access(|db| {
            db.prepare("SELECT key,cost FROM jobs WHERE root=? AND cost>0")?
                .query_map([&self.root], |row| Ok((row.get(0)?, row.get::<_, i64>(1)? as u64)))?
                .collect()
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn reason(&self, kind: &str, seed: &Key) -> &'static str {
        let id = self.identity;
        self.access(|db| {
            let exists = |sql: &str, args: &[&dyn rusqlite::ToSql]| {
                db.query_row(sql, args, |_| Ok(())).optional().map(|v| v.is_some())
            };
            if exists("SELECT 1 FROM plans WHERE kind=? AND seed=?", &[&kind, seed])? {
                return Ok("first uses or stored objects changed");
            }
            if exists("SELECT 1 FROM plans WHERE kind=? AND root=?", &[&kind, &self.root])? {
                return Ok("preparation inputs changed");
            }
            if exists("SELECT 1 FROM plans WHERE root=?", &[&self.root])? {
                return Ok("new preparation mode");
            }
            let same_device = "SELECT 1 FROM plans JOIN stores USING(root)
                WHERE vendor=? AND device=? AND uuid=? AND version=? AND layout=?";
            if exists(
                same_device,
                &[
                    &id.device.0,
                    &id.device.1,
                    &id.shader_binary_uuid,
                    &id.shader_binary_version,
                    &id.layout,
                ],
            )? {
                return Ok("sampler assignments changed");
            }
            if exists("SELECT 1 FROM plans", &[])? {
                return Ok("new device, driver or layout");
            }
            Ok("no completed plan in the catalog")
        })
        .unwrap_or("catalog unavailable")
    }

    pub(in crate::d3d12x) fn report(&self) -> String {
        let [restored, translated, recovered, saved_us] =
            [&self.restored, &self.translated, &self.recovered, &self.saved_us].map(|n| n.load(Ordering::Relaxed));
        let mut line = format!(
            "shader reuse: {recovered} binaries from other environments, {restored} SPIR-V hits, {translated} translations, {:.2}s of recorded work reused",
            saved_us as f64 / 1e6
        );
        let layouts = self.layout_hits.load(Ordering::Relaxed);
        if layouts > 0 {
            line.push_str(&format!(", {layouts} reused across descriptor layouts"));
        }
        if let Some(bytes) = super::budget::last_size(&self.base) {
            line.push_str(&format!(", {} MiB on disk at last check", bytes >> 20));
        }
        line
    }
}

fn valid_root(root: &str) -> bool {
    root.strip_prefix("v2-")
        .is_some_and(|hash| hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

thread_local! {
    static RECOVERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static OUTPUTS: std::cell::RefCell<Option<Vec<Key>>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::d3d12x) fn recovered() {
    RECOVERED.set(true);
}

pub(in crate::d3d12x) fn observe(key: Key) {
    OUTPUTS.with_borrow_mut(|list| {
        if let Some(list) = list {
            list.push(key);
        }
    });
}

pub(in crate::d3d12x) fn recording<T>(run: impl FnOnce() -> T) -> (T, Vec<Key>, bool) {
    RECOVERED.set(false);
    OUTPUTS.set(Some(Vec::new()));
    let result = run();
    (result, OUTPUTS.take().unwrap_or_default(), RECOVERED.get())
}

fn fingerprint(path: &Path) -> Option<[u8; 24]> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.is_symlink() {
        return None;
    }
    let mut out = [0; 24];
    out[..8].copy_from_slice(&meta.ino().to_le_bytes());
    out[8..16].copy_from_slice(&meta.mtime().to_le_bytes());
    out[16..].copy_from_slice(&meta.mtime_nsec().to_le_bytes());
    Some(out)
}

fn job_files(dir: &Path, stages: &Stages, objects: &[Key]) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(objects.len() * 88);
    for input in objects {
        let content = stages.resolve(input);
        bytes.extend_from_slice(input);
        bytes.extend_from_slice(&content);
        bytes.extend_from_slice(&fingerprint(&ObjectStore::entry_path_in(dir, &content))?);
    }
    Some(bytes)
}

fn intact(stages: &Stages, files: &[u8], mut check: impl FnMut(Key, Key) -> Option<[u8; 24]>) -> bool {
    let (records, tail) = files.as_chunks::<88>();
    !records.is_empty()
        && tail.is_empty()
        && records.iter().all(|row| {
            let input = row[..32].try_into().unwrap();
            let content = stages.resolve(&input);
            content == row[32..64] && check(input, content).is_some_and(|id| id == row[64..])
        })
}

impl Catalog {
    pub(in crate::d3d12x) fn covered(&self, key: &Key) -> bool {
        let Some(cost) = self
            .access(|db| completed(db, &self.root, &self.base, &self.receipts.stages, key))
            .flatten()
        else {
            return false;
        };
        self.saved_us.fetch_add(cost, Ordering::Relaxed);
        true
    }
}

impl Catalog {
    pub(in crate::d3d12x) fn built_objects(&self, jobs: &[Key]) -> Vec<Key> {
        self.access(|db| {
            let mut query = db.prepare_cached("SELECT objects FROM jobs WHERE root=? AND key=? AND status=0")?;
            let mut contents = Vec::new();
            for job in jobs {
                let files: Option<Vec<u8>> = query.query_row(params![self.root, job], |row| row.get(0)).optional()?;
                let rows = files.iter().flat_map(|files| files.as_chunks::<88>().0);
                contents.extend(rows.map(|row| -> Key { row[32..64].try_into().unwrap() }));
            }
            Ok(contents)
        })
        .unwrap_or_default()
    }
}

fn completed(
    db: &Connection,
    root: &str,
    base: &Path,
    stages: &Stages,
    key: &Key,
) -> rusqlite::Result<Option<u64>> {
    let job: Option<(Vec<u8>, i64)> = db
        .prepare_cached("SELECT objects,cost FROM jobs WHERE root=? AND key=? AND status=0")?
        .query_row(params![root, key], |row| Ok((row.get(0)?, row.get(1)?)))
        .optional()?;
    Ok(job.and_then(|(files, cost)| {
        let dir = base.join(root);
        intact(stages, &files, |_, key| fingerprint(&ObjectStore::entry_path_in(&dir, &key)))
            .then_some(cost.max(0) as u64)
    }))
}

fn shards(dir: &Path) -> Option<Vec<u8>> {
    if !dir.is_dir() {
        return None;
    }
    let mut proof = Vec::new();
    for n in 0..256 {
        let shard = dir.join(format!("{n:02x}"));
        if !shard.try_exists().ok()? {
            continue;
        }
        proof.push(n as u8);
        proof.extend_from_slice(&fingerprint(&shard)?);
    }
    Some(proof)
}

fn members(dir: &Path, index: u8) -> std::io::Result<Vec<u8>> {
    let mut files = Vec::new();
    for file in dir.join(format!("{index:02x}")).read_dir()? {
        let file = file?;
        let name = file.file_name();
        let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".sobj")) else {
            continue;
        };
        let Ok(key) = blake3::Hash::from_hex(stem) else {
            continue;
        };
        files.extend_from_slice(key.as_bytes());
    }
    Ok(files)
}

pub(in crate::d3d12x) fn keep(
    cache: &Path,
    kind: &str,
    seed: &Key,
    indexed: bool,
    journal: &[u8],
) -> std::io::Result<()> {
    let base = super::objects_in(cache);
    std::fs::create_dir_all(&base)?;
    let root = super::super::backend::initialized()
        .map(|vk| vk.object_store_root())
        .filter(|r| r.parent() == Some(base.as_path()))
        .and_then(|r| r.file_name()?.to_str())
        .unwrap_or("");
    let dir = base.join(root);
    let proof = shards(&dir).ok_or_else(|| std::io::Error::other("object store unavailable"))?;
    let mut lists = Vec::new();
    for shard in proof.chunks_exact(25) {
        lists.push((shard[0], members(&dir, shard[0])?));
    }
    let save = || -> rusqlite::Result<()> {
        let mut db = connect(&base)?;
        let tx = db.transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO plans VALUES (?,?,?,?,?,?)",
            params![kind, seed, root, indexed, proof, journal],
        )?;
        tx.execute("DELETE FROM members WHERE kind=? AND seed=?", params![kind, seed])?;
        for (index, keys) in lists {
            tx.prepare_cached("INSERT INTO members VALUES (?,?,?,?)")?
                .execute(params![kind, seed, index, keys])?;
        }
        tx.commit()
    };
    save().map_err(std::io::Error::other)
}

pub(in crate::d3d12x) fn matches(
    cache: &Path,
    kind: &str,
    seed: &Key,
    additions: impl FnOnce(&[u8]) -> Option<Vec<Key>>,
) -> bool {
    let base = super::objects_in(cache);
    let check = || -> Option<bool> {
        if invalid_header(&base) || base.join("catalog.suspect").exists() {
            return None;
        }
        let db = Connection::open_with_flags(base.join(DATABASE), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
        db.busy_timeout(Duration::from_millis(25)).ok()?;
        db.execute_batch("PRAGMA trusted_schema=OFF;").ok()?;
        let (root, indexed, mut proof, journal): (String, bool, Vec<u8>, Vec<u8>) = db
            .query_row(
                "SELECT root,indexed,shards,journal FROM plans WHERE kind=? AND seed=?",
                params![kind, seed],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .ok()?;
        if (!root.is_empty() && !valid_root(&root)) || !proof.len().is_multiple_of(25) {
            return None;
        }
        if indexed && !super::super::descriptors::indexed::literals_intact(&super::shaders_in(cache)) {
            return None;
        }
        let dir = base.join(&root);
        if !dir.is_dir() {
            return None;
        }
        let mut changed = false;
        for shard in proof.chunks_exact_mut(25) {
            let current = fingerprint(&dir.join(format!("{:02x}", shard[0])))?;
            if current == shard[1..] {
                continue;
            }
            let keys: Vec<u8> = db
                .prepare_cached("SELECT keys FROM members WHERE kind=? AND seed=? AND shard=?")
                .ok()?
                .query_row(params![kind, seed, shard[0]], |r| r.get(0))
                .ok()?;
            let (keys, tail) = keys.as_chunks::<32>();
            if !tail.is_empty() || !keys.iter().all(|k| ObjectStore::entry_path_in(&dir, k).is_file()) {
                return None;
            }
            shard[1..].copy_from_slice(&current);
            changed = true;
        }
        if changed
            && let Ok(write) =
                Connection::open_with_flags(base.join(DATABASE), rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE)
        {
            let _ = write.busy_timeout(Duration::ZERO);
            let _ = write.execute(
                "UPDATE plans SET shards=? WHERE kind=? AND seed=? AND root=? AND journal=?",
                params![proof, kind, seed, root, journal],
            );
        }
        let extra = additions(&journal)?;
        if !extra.is_empty() {
            let valid = receipts::compatible(&db).ok()?;
            let stages = Stages::load(&db, &root, &valid).ok()?;
            for key in extra {
                completed(&db, &root, &base, &stages, &key).ok()??;
            }
        }
        Some(true)
    };
    check().unwrap_or(false)
}

pub(super) fn priorities(base: &Path) -> HashMap<Key, (u64, u64, u64)> {
    let read = || -> rusqlite::Result<HashMap<Key, (u64, u64, u64)>> {
        let db = connect(base)?;
        let mut stmt = db.prepare(
            "SELECT key,max(used),max(cost),sum(uses) FROM (
            SELECT key,used,cost,uses FROM binaries UNION ALL SELECT digest,used,cost,uses FROM translations
            UNION ALL SELECT key,used,waits,runs FROM sequence) GROUP BY key",
        )?;
        stmt.query_map([], |r| {
            Ok((
                r.get(0)?,
                (
                    r.get::<_, i64>(1)? as u64,
                    r.get::<_, i64>(2)? as u64,
                    r.get::<_, i64>(3)? as u64,
                ),
            ))
        })?
        .collect()
    };
    read().unwrap_or_default()
}

pub(super) fn discard_missing(base: &Path, removed: &std::collections::HashSet<Key>) {
    if removed.is_empty() {
        return;
    }
    let discard = || -> rusqlite::Result<()> {
        let mut db = connect(base)?;
        discard_missing_in(&mut db, base, removed, DISCARD_BATCH)?;
        Ok(())
    };
    let _ = discard();
}

fn discard_missing_in(
    db: &mut Connection,
    base: &Path,
    removed: &std::collections::HashSet<Key>,
    batch_size: usize,
) -> rusqlite::Result<usize> {
    if removed.is_empty() {
        return Ok(0);
    }
    // `binaries` is keyed by (root,key): a key alone would walk the whole table once per removed key, so each
    // key is looked up under every root instead. Checks and filesystem stats run outside any write transaction,
    // and confirmed deletes commit in small indexed batches so live title threads never stall on SQLite locks.
    let roots: Vec<String> = db
        .prepare(
            "SELECT DISTINCT root FROM stores
             UNION SELECT DISTINCT root FROM binaries
             UNION SELECT DISTINCT root FROM stages",
        )?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<String>>>()?
        .into_iter()
        .filter(|root| valid_root(root))
        .collect();
    let root_dirs: Vec<(PathBuf, PathBuf)> = roots
        .iter()
        .map(|root| (base.join(root), base.join(format!("{root}-merged"))))
        .collect();
    let translations_dir = base.join("translations-v1");
    let batch_limit = batch_size.max(1);
    let mut drop_binaries: Vec<(usize, Key)> = Vec::new();
    let mut drop_stages: Vec<(usize, Key)> = Vec::new();
    let mut drop_translations: Vec<Key> = Vec::new();
    let mut commits = 0usize;

    let flush = |db: &mut Connection,
                 drop_binaries: &mut Vec<(usize, Key)>,
                 drop_stages: &mut Vec<(usize, Key)>,
                 drop_translations: &mut Vec<Key>,
                 commits: &mut usize|
     -> rusqlite::Result<()> {
        if drop_binaries.is_empty() && drop_stages.is_empty() && drop_translations.is_empty() {
            return Ok(());
        }
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        {
            if !drop_binaries.is_empty() {
                let mut del = tx.prepare_cached("DELETE FROM binaries WHERE root=? AND key=?")?;
                for &(root_idx, ref key) in drop_binaries.iter() {
                    del.execute(params![&roots[root_idx], key])?;
                }
            }
            if !drop_stages.is_empty() {
                let mut del = tx.prepare_cached(DELETE_STAGES_SQL)?;
                for &(root_idx, ref key) in drop_stages.iter() {
                    del.execute(params![&roots[root_idx], key])?;
                }
            }
            if !drop_translations.is_empty() {
                let mut del = tx.prepare_cached(DELETE_TRANSLATIONS_SQL)?;
                for key in drop_translations.iter() {
                    del.execute([key])?;
                }
            }
        }
        tx.commit()?;
        drop_binaries.clear();
        drop_stages.clear();
        drop_translations.clear();
        *commits += 1;
        Ok(())
    };

    for key in removed {
        for (root_idx, root) in roots.iter().enumerate() {
            let (has_binary, has_stage): (bool, bool) = db
                .prepare_cached(
                    "SELECT EXISTS(SELECT 1 FROM binaries WHERE root=?1 AND key=?2),
                            EXISTS(SELECT 1 FROM stages WHERE root=?1 AND content=?2)",
                )?
                .query_row(params![root, key], |row| Ok((row.get(0)?, row.get(1)?)))?;
            if !(has_binary || has_stage) || ObjectStore::entry_path_in(&root_dirs[root_idx].0, key).exists() {
                continue;
            }
            if has_binary {
                drop_binaries.push((root_idx, *key));
            }
            if has_stage && !ObjectStore::entry_path_in(&root_dirs[root_idx].1, key).exists() {
                drop_stages.push((root_idx, *key));
            }
        }
        let has_translation: bool = db
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM translations WHERE digest=?1)")?
            .query_row([key], |row| row.get(0))?;
        if has_translation {
            let hex = hex_32(key);
            if !translations_dir
                .join(&hex[..2])
                .join(format!("{hex}.zst"))
                .exists()
            {
                drop_translations.push(*key);
            }
        }
        if drop_binaries.len() + drop_stages.len() + drop_translations.len() >= batch_limit {
            flush(
                db,
                &mut drop_binaries,
                &mut drop_stages,
                &mut drop_translations,
                &mut commits,
            )?;
        }
    }
    flush(
        db,
        &mut drop_binaries,
        &mut drop_stages,
        &mut drop_translations,
        &mut commits,
    )?;
    Ok(commits)
}

#[derive(Clone, Copy, Default)]
pub(in crate::d3d12x) struct History {
    pub phase: u8,
    pub position: usize,
    pub waits: u64,
    pub runs: u64,
    pub used: i64,
}

impl History {
    pub(in crate::d3d12x) fn merge(&mut self, other: Self) {
        if other.used > self.used || (other.used == self.used && other.position < self.position) {
            self.position = other.position;
            self.phase = other.phase;
            self.used = other.used;
        }
        self.waits = self.waits.max(other.waits);
        self.runs = self.runs.max(other.runs);
    }

    pub(in crate::d3d12x) fn priority(self, cost: u64) -> u64 {
        (cost.max(self.waits).min(120_000_000) + 1000).saturating_mul(self.runs.min(100) + 1)
    }
}

pub(in crate::d3d12x) struct WarmPaths<'a> {
    catalog: &'a Catalog,
    known: HashMap<Request, Key>,
    listed: HashSet<Key>,
    checked: HashMap<Key, Option<[u8; 24]>>,
    ready: HashMap<Key, (Vec<Key>, u64)>,
}

impl WarmPaths<'_> {
    pub(in crate::d3d12x) fn load(&mut self, requests: impl Iterator<Item = Request>) {
        if self.known.is_empty() || self.listed.is_empty() {
            return;
        }
        let mut seen = HashSet::new();
        let variants = requests
            .filter_map(|id| self.known.get(&id).copied())
            .filter(|key| !self.ready.contains_key(key) && seen.insert(*key))
            .collect::<Vec<_>>();
        let catalog = self.catalog;
        let dir = catalog.base.join(&catalog.root);
        for batch in variants.chunks(128) {
            let records = catalog.access(|db| {
                let tx = db.transaction()?;
                let mut query = tx.prepare_cached("SELECT objects,cost FROM jobs WHERE root=? AND key=? AND status=0")?;
                let mut records = Vec::with_capacity(batch.len());
                for &key in batch {
                    let mut rows = query.query(params![catalog.root, key])?;
                    let Some(row) = rows.next()? else { continue };
                    let Ok(objects) = row.get_ref(0)?.as_blob() else { continue };
                    if (88..=8 * 88).contains(&objects.len()) && objects.len().is_multiple_of(88) {
                        records.push((key, objects.to_vec(), row.get::<_, u64>(1).unwrap_or_default()));
                    }
                }
                Ok(records)
            });
            for (key, objects, cost) in records.unwrap_or_default() {
                let mut inputs = Vec::with_capacity(objects.len() / 88);
                let valid = intact(&catalog.receipts.stages, &objects, |input, content| {
                    if !self.listed.contains(&input) {
                        return None;
                    }
                    inputs.push(input);
                    *self.checked.entry(content).or_insert_with(|| fingerprint(&ObjectStore::entry_path_in(&dir, &content)))
                });
                if valid {
                    self.ready.insert(key, (inputs, cost));
                }
            }
        }
    }

    pub(in crate::d3d12x) fn get(&mut self, id: &Request) -> Option<&[Key]> {
        let (inputs, cost) = self.ready.get_mut(self.known.get(id)?)?;
        self.catalog.saved_us.fetch_add(std::mem::take(cost), Ordering::Relaxed);
        Some(inputs.as_slice())
    }
}

impl Catalog {
    pub(in crate::d3d12x) fn needs_playback(&self, generation: u32, minimum: usize) -> bool {
        let (vendor, device) = self.identity.device;
        self.access(|db| {
            let before = self.session.get().copied().unwrap_or(i64::MAX);
            db.query_row(
                "SELECT generation FROM first_requests_v1 WHERE vendor=?1 AND device=?2 AND session IN (
                     SELECT DISTINCT session FROM first_requests_v1 WHERE vendor=?1 AND device=?2 AND session<?3
                     ORDER BY session DESC LIMIT 2
                 ) GROUP BY session,generation HAVING count(*)>=?4 ORDER BY session DESC LIMIT 1",
                params![vendor, device, before, minimum as i64],
                |r| r.get::<_, u32>(0),
            )
            .optional()
        })
        .flatten() != Some(generation)
    }

    fn compiler_stamp(&self, generation: u32) -> Key {
        let mut hash = blake3::Hasher::new();
        hash.update(self.root.as_bytes());
        hash.update(&generation.to_le_bytes());
        hash.update(pengvin_shader::SOURCE_HASH.as_bytes());
        let mode = crate::settings::settings().fast_shaders;
        hash.update(&[mode.map_or(2, u8::from)]);
        // Auto can use every native shader on NVK, so a change to any of them counts there.
        let selected = mode.is_none() && generation == 0;
        if mode != Some(false) && let Some(native) = super::super::precompile::native_shader_hash(selected) {
            hash.update(native.as_bytes());
        }
        *hash.finalize().as_bytes()
    }

    pub(in crate::d3d12x) fn predicted_variants(&self, generation: u32) -> HashMap<Request, Key> {
        let (vendor, device) = self.identity.device;
        let stamp = self.compiler_stamp(generation);
        self.access(|db| {
            db.prepare("SELECT request,variant FROM predicted_variants_v1 WHERE vendor=? AND device=? AND stamp=?")?
                .query_map(params![vendor, device, stamp], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect()
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn remember_predictions(&self, generation: u32, variants: &[(Request, Key)]) -> usize {
        if variants.is_empty() {
            return 0;
        }
        let (vendor, device) = self.identity.device;
        let stamp = self.compiler_stamp(generation);
        self.access(|db| {
            let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let mut ready = 0;
            {
                let mut write = tx.prepare_cached("INSERT OR REPLACE INTO predicted_variants_v1 VALUES (?,?,?,?,?)")?;
                for (request, key) in variants {
                    if completed(&tx, &self.root, &self.base, &self.receipts.stages, key)?.is_some() {
                        ready += write.execute(params![vendor, device, request, stamp, key])?;
                    }
                }
            }
            tx.commit()?;
            Ok(ready)
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn record_requests(&self, generation: u32, requests: &[(i64, Visit)]) {
        let (vendor, device) = self.identity.device;
        self.access(|db| {
            let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let session = if let Some(&current) = self.session.get() {
                current
            } else {
                let next: i64 = tx.query_row(
                    "SELECT coalesce(max(session),0)+1 FROM first_requests_v1 WHERE vendor=? AND device=?",
                    params![vendor, device],
                    |row| row.get(0),
                )?;
                tx.execute(
                    "DELETE FROM first_requests_v1 WHERE vendor=?1 AND device=?2 AND session<?3 AND session<>(
                         SELECT session FROM first_requests_v1 WHERE vendor=?1 AND device=?2
                         GROUP BY session ORDER BY count(*) DESC,session DESC LIMIT 1
                     )",
                    params![vendor, device, next.saturating_sub(2)],
                )?;
                tx.execute(
                    "DELETE FROM first_frames_v1 WHERE vendor=?1 AND device=?2 AND session NOT IN (
                         SELECT DISTINCT session FROM first_requests_v1 WHERE vendor=?1 AND device=?2
                     )",
                    params![vendor, device],
                )?;
                tx.execute(
                    "DELETE FROM first_compilers_v1 WHERE vendor=?1 AND device=?2 AND session NOT IN (
                        SELECT DISTINCT session FROM first_requests_v1 WHERE vendor=?1 AND device=?2
                    )",
                    params![vendor, device],
                )?;
                tx.execute(
                    "INSERT OR REPLACE INTO first_compilers_v1 VALUES (?,?,?,?)",
                    params![vendor, device, next, self.compiler_stamp(generation)],
                )?;
                next
            };
            {
                let mut write = tx.prepare_cached("INSERT INTO first_requests_v1 VALUES (?,?,?,?,?,?)")?;
                let mut time = tx.prepare_cached("INSERT INTO first_frames_v1 VALUES (?,?,?,?,?,?,?)")?;
                for (position, visit) in requests {
                    write.execute(params![vendor, device, session, position, generation, visit.id])?;
                    if let Some((frame, phase)) = visit.moment {
                        time.execute(params![vendor, device, session, position, frame, phase, visit.key])?;
                    }
                }
            }
            tx.commit()?;
            let _ = self.session.set(session);
            Ok(())
        });
    }

    pub(in crate::d3d12x) fn visits(&self, generation: Option<u32>) -> ([Vec<Visit>; 3], [bool; 3]) {
        let (vendor, device) = self.identity.device;
        let compiler = generation.map(|version| self.compiler_stamp(version));
        self.access(|db| {
            let before = self.session.get().copied().unwrap_or(i64::MAX);
            let mut query = db.prepare(
                "WITH previous AS (
                     SELECT session,count(*) AS n FROM first_requests_v1 WHERE vendor=?1 AND device=?2 AND session<?3
                     GROUP BY session
                 ) SELECT session,request,variant,frame,phase,stamp,generation FROM first_requests_v1
                     LEFT JOIN first_frames_v1 USING(vendor,device,session,position)
                     LEFT JOIN first_compilers_v1 USING(vendor,device,session)
                     WHERE vendor=?1 AND device=?2 AND length(request)=?4 AND (session IN (SELECT session FROM previous ORDER BY session DESC LIMIT 2)
                         OR session=(SELECT session FROM previous ORDER BY n DESC,session DESC LIMIT 1))
                 ORDER BY session DESC,position",
            )?;
            let mut rows = query.query(params![vendor, device, before, std::mem::size_of::<Request>() as i64])?;
            let mut runs = [Vec::new(), Vec::new(), Vec::new()];
            let mut current = [false; 3];
            let mut previous = None;
            let mut run = 0;
            while let Some(row) = rows.next()? {
                let session: i64 = row.get(0)?;
                if previous != Some(session) {
                    run += usize::from(previous.replace(session).is_some());
                    current[run] = compiler.is_some() && row.get::<_, Key>(5).ok() == compiler;
                }
                current[run] &= row.get::<_, u32>(6).ok() == generation;
                let visit = Visit {
                    id: row.get(1)?,
                    key: row.get(2).unwrap_or_default(),
                    moment: row.get(3).ok().zip(row.get(4).ok()),
                };
                runs[run].push(visit);
            }
            Ok((runs, current))
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn previous_requests(&self) -> [Vec<Request>; 3] {
        self.visits(None).0.map(|run| run.into_iter().map(|visit| visit.id).collect())
    }

    pub(in crate::d3d12x) fn warm_paths(&self, known: HashMap<Request, Key>, listed: &[StageInput]) -> WarmPaths<'_> {
        WarmPaths {
            catalog: self,
            known,
            listed: listed.iter().map(StageInput::key).collect(),
            checked: HashMap::new(),
            ready: HashMap::new(),
        }
    }

    pub(in crate::d3d12x) fn requested_stages(
        &self,
        variants: impl Iterator<Item = Key>,
    ) -> (HashSet<Key>, HashMap<Key, u64>, HashMap<Key, Vec<Key>>) {
        let (vendor, device) = self.identity.device;
        self.access(|db| {
            let mut query = db.prepare(
                "SELECT jobs.objects,jobs.root,jobs.cost FROM stores CROSS JOIN jobs USING(root)
                 WHERE vendor=?1 AND device=?2 AND key=?3 AND status=0 AND length(objects)>0
                 ORDER BY jobs.used DESC LIMIT 1",
            )?;
            let mut cost = db.prepare(
                "SELECT coalesce(nullif((SELECT cost FROM binaries WHERE root=?1 AND key=?2),0),(
                    SELECT max(cost) FROM stores CROSS JOIN binaries USING(root)
                    WHERE vendor=?3 AND device=?4 AND key=?2
                ),0), (SELECT digest FROM binaries WHERE root=?1 AND key=?2)",
            )?;
            let mut stages = HashSet::new();
            let mut costs = HashMap::new();
            let mut owners = HashMap::<Key, Key>::new();
            let mut seen = HashSet::new();
            let mut images = HashMap::<Key, Key>::new();
            let mut aliases = HashMap::new();
            for key in variants {
                if !seen.insert(key) {
                    continue;
                }
                let mut rows = query.query(params![vendor, device, key])?;
                let Some(row) = rows.next()? else { continue };
                let files = row.get_ref(0)?.as_blob()?;
                let root = row.get_ref(1)?.as_str()?;
                let mut micros = 0u64;
                let before = owners.len();
                let mut previous = Vec::new();
                for record in files.chunks_exact(88) {
                    let input: Key = record[..32].try_into().unwrap();
                    let content: Key = record[32..64].try_into().unwrap();
                    stages.insert(input);
                    let (image, time) = if let Some(&image) = images.get(&content) {
                        (image, 0)
                    } else {
                        let (time, digest) = cost.query_row(params![root, content, vendor, device], |r| {
                            Ok((r.get::<_, u64>(0)?, r.get::<_, Option<Key>>(1)?))
                        })?;
                        let image = digest.unwrap_or(content);
                        images.insert(content, image);
                        (image, time)
                    };
                    if let Some(&owner) = owners.get(&image) {
                        if !previous.contains(&owner) {
                            previous.push(owner);
                        }
                    } else {
                        owners.insert(image, key);
                        micros = micros.saturating_add(time);
                    }
                }
                if owners.len() == before {
                    if !previous.is_empty() && files.len().is_multiple_of(88) {
                        aliases.insert(key, previous);
                    }
                } else if micros == 0 {
                    micros = row.get::<_, u64>(2).unwrap_or_default();
                }
                if micros != 0 {
                    costs.insert(key, micros);
                }
            }
            Ok((stages, costs, aliases))
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn history(&self) -> HashMap<Key, History> {
        self.access(|db| {
            let id = self.identity;
            db.prepare(
                "SELECT key,phase,position,waits,runs,observed FROM (
                    SELECT key,phase,position,waits,runs,sequence.used AS observed,
                        row_number() OVER (PARTITION BY key ORDER BY sequence.used DESC,
                            (sequence.root=?1) DESC,(layout=?4) DESC,stores.used DESC,sequence.root) AS rank
                    FROM sequence JOIN stores USING(root) WHERE vendor=?2 AND device=?3
                 ) WHERE rank=1",
            )?
            .query_map(params![self.root, id.device.0, id.device.1, id.layout], |r| {
                Ok((
                    r.get(0)?,
                    History {
                        phase: r.get(1)?,
                        position: r.get::<_, i64>(2)? as usize,
                        waits: r.get::<_, i64>(3)? as u64,
                        runs: r.get::<_, i64>(4)? as u64,
                        used: r.get(5)?,
                    },
                ))
            })?
            .collect()
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn carry_history(&self, changes: &HashMap<Key, History>) {
        if changes.is_empty() {
            return;
        }
        self.access(|db| {
            let tx = db.transaction()?;
            for (key, old) in changes {
                tx.prepare_cached("INSERT OR IGNORE INTO sequence VALUES (?,?,?,?,?,?,?)")?
                    .execute(params![self.root, key, old.phase, old.position as i64, old.waits as i64, old.runs as i64, old.used])?;
            }
            tx.commit()
        });
    }

    pub(in crate::d3d12x) fn learn(&self, phase: u8, position: usize, samples: &[(Key, u64)]) {
        self.access(|db| {
            let tx = db.transaction()?;
            {
                let mut history = tx.prepare_cached(
                    "INSERT INTO sequence VALUES (?,?,?,?,?,1,unixepoch())
                     ON CONFLICT(root,key) DO UPDATE SET phase=excluded.phase,
                     position=(position+excluded.position*3)/4, waits=max(waits*7/8,excluded.waits),
                     runs=runs+1,used=unixepoch()",
                )?;
                let mut touch =
                    tx.prepare_cached("UPDATE binaries SET uses=uses+1,used=unixepoch() WHERE root=? AND key=?")?;
                for (key, wait) in samples {
                    history.execute(params![self.root, key, phase, position as i64, *wait as i64])?;
                    touch.execute(params![self.root, self.receipts.stages.resolve(key)])?;
                }
            }
            tx.commit()
        });
    }

    pub(in crate::d3d12x) fn blocked(&self) -> HashMap<Key, Outcome> {
        self.access(|db| {
            db.prepare("SELECT key,status FROM jobs WHERE root=? AND objects=? AND status IN (?,?,?)")?
                .query_map(
                    params![
                        self.root,
                        pengvin_shader::SOURCE_HASH.as_bytes(),
                        Outcome::Translation as u8,
                        Outcome::Quarantined as u8,
                        Outcome::Pending as u8
                    ],
                    |row| {
                        let status = row.get::<_, u8>(1)?;
                        let outcome = if status == Outcome::Translation as u8 {
                            Outcome::Translation
                        } else if status == Outcome::Pending as u8 {
                            Outcome::Pending
                        } else {
                            Outcome::Quarantined
                        };
                        Ok((row.get(0)?, outcome))
                    },
                )?
                .collect()
        })
        .unwrap_or_default()
    }

    pub(in crate::d3d12x) fn pending(&self, key: &Key) -> bool {
        self.access(|db| {
            db.prepare_cached(
                "INSERT INTO jobs VALUES (?,?,?,0,unixepoch(),?)
            ON CONFLICT(root,key) DO UPDATE SET status=excluded.status,objects=excluded.objects,used=unixepoch()
            WHERE objects<>excluded.objects OR status NOT IN (?,?,?)",
            )?
            .execute(params![
                self.root,
                key,
                pengvin_shader::SOURCE_HASH.as_bytes(),
                Outcome::Pending as u8,
                Outcome::Pending as u8,
                Outcome::Quarantined as u8,
                Outcome::Translation as u8
            ])
        })
        .is_some_and(|n| n > 0)
    }
}

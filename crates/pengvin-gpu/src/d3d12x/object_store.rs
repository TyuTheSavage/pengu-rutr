use std::fs::File;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod budget;
pub(super) mod catalog;
pub(super) mod family;
mod kept;
mod layout;
mod receipts;
pub(super) mod translation;

const FILE_MAGIC: &[u8; 8] = b"PVSHOBJ\0";
const FORMAT_VERSION: u32 = 1;
const CHECKSUM_LEN: usize = 16;
/// magic + format version + payload length + first bytes of blake3(payload)
const HEADER_LEN: usize = 8 + 4 + 8 + CHECKSUM_LEN;
const ENTRY_EXT: &str = "sobj";
const LOAD_SLOW_US: u64 = 2_000;

struct ObjectIoStats {
    disk_reads: AtomicU64,
    disk_us: AtomicU64,
    disk_max_us: AtomicU64,
    disk_slow_2ms: AtomicU64,
    title_reads: AtomicU64,
    title_us: AtomicU64,
    title_max_us: AtomicU64,
    title_slow_2ms: AtomicU64,
}

static OBJECT_IO: ObjectIoStats = ObjectIoStats::new();

impl ObjectIoStats {
    const fn new() -> Self {
        Self {
            disk_reads: AtomicU64::new(0),
            disk_us: AtomicU64::new(0),
            disk_max_us: AtomicU64::new(0),
            disk_slow_2ms: AtomicU64::new(0),
            title_reads: AtomicU64::new(0),
            title_us: AtomicU64::new(0),
            title_max_us: AtomicU64::new(0),
            title_slow_2ms: AtomicU64::new(0),
        }
    }

    fn note_disk(&self, title: bool, took_us: u64) {
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
        self.disk_us.fetch_add(took_us, Ordering::Relaxed);
        self.disk_max_us.fetch_max(took_us, Ordering::Relaxed);
        if took_us >= LOAD_SLOW_US {
            self.disk_slow_2ms.fetch_add(1, Ordering::Relaxed);
        }
        if title {
            self.title_reads.fetch_add(1, Ordering::Relaxed);
            self.title_us.fetch_add(took_us, Ordering::Relaxed);
            self.title_max_us.fetch_max(took_us, Ordering::Relaxed);
            if took_us >= LOAD_SLOW_US {
                self.title_slow_2ms.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn any(&self) -> bool {
        self.disk_reads.load(Ordering::Relaxed) > 0
    }

    fn line(&self) -> String {
        format!(
            "obj_disk_reads={} obj_disk_us={} obj_disk_max_us={} obj_disk_slow_2ms={} \
             obj_title_reads={} obj_title_us={} obj_title_max_us={} obj_title_slow_2ms={}",
            self.disk_reads.load(Ordering::Relaxed),
            self.disk_us.load(Ordering::Relaxed),
            self.disk_max_us.load(Ordering::Relaxed),
            self.disk_slow_2ms.load(Ordering::Relaxed),
            self.title_reads.load(Ordering::Relaxed),
            self.title_us.load(Ordering::Relaxed),
            self.title_max_us.load(Ordering::Relaxed),
            self.title_slow_2ms.load(Ordering::Relaxed),
        )
    }
}

pub(crate) fn io_stats() -> Option<String> {
    OBJECT_IO.any().then(|| OBJECT_IO.line())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

static SET_ASIDE: AtomicBool = AtomicBool::new(false);
static FILLED_BESIDE: AtomicBool = AtomicBool::new(false);

pub fn filled_beside() {
    FILLED_BESIDE.store(true, Ordering::Relaxed);
}

fn is_filled_beside() -> bool {
    FILLED_BESIDE.load(Ordering::Relaxed)
}
static KEEPING_STOPPED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ObjectStoreIdentity {
    // A single RADV build can report the same shader binary UUID on incompatible GPUs.
    pub device: (u32, u32),
    pub shader_binary_uuid: [u8; 16],
    pub shader_binary_version: u32,
    pub bindings: [u8; 32],
    pub layout: [u8; 32],
    pub(super) indexed: Option<layout::Indexed>,
}

impl ObjectStoreIdentity {
    pub(crate) fn of(
        device: (u32, u32),
        shader_binary_uuid: [u8; 16],
        shader_binary_version: u32,
        layout: &[u8],
    ) -> Self {
        Self {
            device,
            shader_binary_uuid,
            shader_binary_version,
            bindings: *blake3::hash(b"pengvin-stage-content-v1").as_bytes(),
            layout: *blake3::hash(layout).as_bytes(),
            indexed: layout::Indexed::of(device.0, layout),
        }
    }

    pub(super) fn hash_device(&self, h: &mut blake3::Hasher) {
        let (vendor, device) = self.device;
        h.update(&vendor.to_le_bytes());
        h.update(&device.to_le_bytes());
        h.update(&self.shader_binary_uuid);
        h.update(&self.shader_binary_version.to_le_bytes());
    }

    pub(crate) fn dir_name(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"pengvin-shader-objects-v2");
        self.hash_device(&mut h);
        h.update(&self.bindings);
        h.update(&self.layout);
        let digest = h.finalize();
        let hex: String = digest.as_bytes()[..8]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("v2-{hex}")
    }

    pub(crate) fn spirv_dir_name(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"pengvin-shader-objects-spirv-v1");
        self.hash_device(&mut h);
        h.update(&self.layout);
        let digest = h.finalize();
        let hex: String = digest.as_bytes()[..8]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("spirv-v1-{hex}")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ObjectStoreStats {
    pub loads: u64,
    pub hits: u64,
    pub delta_hits: u64,
    pub misses: u64,
    pub corrupt: u64,
    pub bytes_loaded: u64,
    pub saves: u64,
    pub bytes_saved: u64,
}

impl ObjectStoreStats {
    pub(crate) fn summary(&self) -> String {
        if self.delta_hits == 0 {
            format!(
                "shader objects: {} loads ({} hits, {} misses, {} corrupt, {} bytes), {} saves ({} bytes)",
                self.loads,
                self.hits,
                self.misses,
                self.corrupt,
                self.bytes_loaded,
                self.saves,
                self.bytes_saved
            )
        } else {
            format!(
                "shader objects: {} loads ({} hits, {} misses, of which {} delta, {} corrupt, {} bytes), {} saves ({} bytes)",
                self.loads,
                self.hits,
                self.misses,
                self.delta_hits,
                self.corrupt,
                self.bytes_loaded,
                self.saves,
                self.bytes_saved
            )
        }
    }
}

use pengvin_core::bench_stats::ShaderObjectCache;

static CACHE_OPENED: std::sync::OnceLock<fn(ShaderObjectCache)> = std::sync::OnceLock::new();

pub(super) fn on_cache_opened(report: fn(ShaderObjectCache)) {
    let _ = CACHE_OPENED.set(report);
}

fn report_cache_opened(root: &Path, listed: impl FnOnce() -> usize) {
    if let Some(report) = CACHE_OPENED.get()
        && let Some(cache) = cache_observation(root, listed())
    {
        report(cache);
    }
}

fn cache_observation(root: &Path, listed: usize) -> Option<ShaderObjectCache> {
    Some(ShaderObjectCache {
        key: root.file_name()?.to_str()?.to_owned(),
        listed,
    })
}

pub(crate) struct ObjectStore {
    root: PathBuf,
    spirv_root: PathBuf,
    merged_root: PathBuf,
    leases: [Option<File>; 3],
    kept: kept::Kept,
    pub(super) catalog: Option<catalog::Catalog>,
    peers: Vec<layout::Peer>,
    pub(super) identity: ObjectStoreIdentity,
    hits: AtomicU64,
    delta_hits: AtomicU64,
    misses: AtomicU64,
    corrupt: AtomicU64,
    bytes_loaded: AtomicU64,
    saves: AtomicU64,
    bytes_saved: AtomicU64,
}

impl ObjectStore {
    pub(crate) fn open(base_dir: PathBuf, identity: ObjectStoreIdentity) -> Self {
        let root = base_dir.join(identity.dir_name());
        let spirv_root = base_dir.join(identity.spirv_dir_name());
        let merged_root = base_dir.join(format!("{}-merged", identity.dir_name()));
        let leases = [&root, &spirv_root, &merged_root].map(|dir| match hold_directory(dir) {
            Ok(file) => Some(file),
            Err(err) => {
                tracing::warn!(%err, path = %dir.display(), "could not protect shader cache from pruning");
                None
            }
        });
        let catalog = catalog::Catalog::open(&base_dir, identity)
            .inspect_err(|why| {
                tracing::warn!(%why, "shader catalog not opened; using individual entries");
            })
            .ok();
        if read_ahead::on() {
            read_ahead::start(&root, catalog.as_ref().map(|c| c.receipts.stages.clone()).unwrap_or_default(), identity.device.0);
        } else {
            report_cache_opened(&root, || read_ahead::listed_count(&root));
        }
        let mut peers = catalog.as_ref().map(catalog::Catalog::peers).unwrap_or_default();
        if identity.indexed.is_some() && let Some(catalog) = &catalog {
            for (path, changed) in catalog.previous_stores() {
                if path.is_dir() {
                    peers.push(layout::Peer { path, same_driver: true, nvk_compatible: true, same_layout: !changed });
                }
            }
        }
        Self {
            catalog,
            peers,
            identity,
            root,
            spirv_root,
            merged_root,
            leases,
            kept: kept::Kept::default(),
            hits: AtomicU64::new(0),
            delta_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            corrupt: AtomicU64::new(0),
            bytes_loaded: AtomicU64::new(0),
            saves: AtomicU64::new(0),
            bytes_saved: AtomicU64::new(0),
        }
    }

    /// Removes, on a thread of its own, the directories other identities left beside this store's.
    pub(crate) fn prune_other_identities(&self) {
        if self.leases.iter().any(Option::is_none) {
            return;
        }
        let Some(base) = self.root.parent().map(Path::to_path_buf) else {
            return;
        };
        let open = self.dir_names();
        let budget = crate::settings::settings().shader_cache_bytes;
        let active = budget::Active::of(self);
        let pruned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "shader-objects-prune", 0, move || {
            let _ = pengvin_linux::thread::fall_behind();
            budget::maintain(&base, &open, budget, active)
        });
        if let Err(err) = pruned {
            tracing::warn!(%err, "shader objects of other identities left on disk");
        }
    }

    /// The names of this store's own directories under the store base.
    fn dir_names(&self) -> Vec<String> {
        [&self.root, &self.spirv_root, &self.merged_root]
            .iter()
            .filter_map(|dir| dir.file_name()?.to_str().map(str::to_owned))
            .collect()
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) fn cache_observation(&self) -> Option<ShaderObjectCache> {
        cache_observation(&self.root, read_ahead::listed_count(&self.root))
    }

    fn entry_path_in(dir: &Path, key: &[u8; 32]) -> PathBuf {
        let hex = hex_32(key);
        dir.join(&hex[..2]).join(format!("{hex}.{ENTRY_EXT}"))
    }

    pub(super) fn verified_spirv(&self, key: &[u8; 32]) -> Option<[u8; 32]> {
        self.catalog.as_ref()?.receipts.stages.verified(key)
    }

    fn content(&self, key: &[u8; 32]) -> [u8; 32] {
        self.verified_spirv(key)
            .or_else(|| self.catalog.as_ref()?.late(key))
            .unwrap_or_else(|| receipts::exact(key))
    }

    fn kept(&self, content: &[u8; 32]) -> Option<Vec<u8>> {
        (!SET_ASIDE.load(Ordering::Relaxed)).then(|| self.kept.get(content)).flatten()
    }

    fn entry_path(&self, key: &[u8; 32]) -> PathBuf {
        Self::entry_path_in(&self.root, &self.content(key))
    }

    pub(crate) fn load_spirv(&self, spirv_key: &[u8; 32]) -> Option<Vec<u8>> {
        let _timer = pengvin_core::measurement::instruments::sum_ns("shader.lookup_ns");
        if SET_ASIDE.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(mut raw) = self.kept(spirv_key).filter(|raw| check_entry(raw).is_ok()) {
            raw.drain(..HEADER_LEN);
            self.bytes_loaded.fetch_add(raw.len() as u64, Ordering::Relaxed);
            return Some(raw);
        }
        self.read_content(&self.spirv_root, spirv_key)
            .or_else(|| self.read_content(&self.root, spirv_key))
    }

    fn read_content(&self, dir: &Path, spirv_key: &[u8; 32]) -> Option<Vec<u8>> {
        let path = Self::entry_path_in(dir, spirv_key);
        let start = pengvin_probe::ON.then(std::time::Instant::now);
        let mut raw = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
            Err(err) => {
                self.corrupt.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(path = %path.display(), %err, "failed to read spirv-keyed shader object entry");
                return None;
            }
        };
        let checked = check_entry(&raw);
        if let Some(start) = start {
            OBJECT_IO.note_disk(!super::compiler::on_worker(), start.elapsed().as_micros() as u64);
        }
        if let Err(why) = checked {
            self.corrupt.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(path = %path.display(), %why, "ignoring corrupt spirv-keyed shader object entry");
            return None;
        }
        raw.drain(..HEADER_LEN);
        self.bytes_loaded
            .fetch_add(raw.len() as u64, Ordering::Relaxed);
        Some(raw)
    }

    pub(super) fn peer_has_spirv(&self, spirv: &[u8; 32]) -> bool {
        self.peers.iter().any(|peer| {
            peer.nvk_compatible && Self::entry_path_in(&peer.path, spirv).is_file()
        })
    }

    pub(super) fn restore_primary(&self, key: &[u8; 32], spirv: &[u8; 32]) {
        if !Self::keeps() || self.verified_spirv(key).as_ref() != Some(spirv) || self.contains(key) {
            return;
        }
        let path = Self::entry_path_in(&self.spirv_root, spirv);
        let Ok(raw) = std::fs::read(&path) else { return };
        let Ok(digest) = check_entry(&raw) else { return };
        let header = raw[..HEADER_LEN].try_into().unwrap();
        let link = |a: &Path, b: &Path| std::fs::hard_link(a, b);
        if self.adopt_spirv_entry(key, &path, header, &raw[HEADER_LEN..], &link).is_ok()
            && let Some(catalog) = &self.catalog
        {
            catalog.binary(key, digest.as_bytes(), 0);
        }
    }

    pub(super) fn layout_changed(&self) -> bool {
        self.peers.iter().any(|peer| !peer.same_layout)
    }

    pub(super) fn recover(
        &self,
        vk: &super::backend::VkBackend,
        input: &super::objects::StageInput,
        spirv: &[u8; 32],
        words: &[u32],
    ) -> Option<crate::vk::ffi::VkShaderEXT> {
        use super::backend::{ShaderCode, ShaderError};
        if !Self::keeps() || self.peers.is_empty() {
            return None;
        }
        let catalog = self.catalog.as_ref()?;
        let object = input.key();
        let nvk = vk.ctx.host().shader_target().is_some_and(|target| target.nvk_ir);
        let mut common = None;
        for peer in &self.peers {
            if nvk && !peer.nvk_compatible {
                continue;
            }
            if !peer.same_layout && (!nvk || !*common.get_or_insert_with(|| layout::set_zero_only(words))) {
                continue;
            }
            let path = Self::entry_path_in(&peer.path, spirv);
            let Ok(raw) = std::fs::read(&path) else {
                continue;
            };
            let Ok(digest) = check_entry(&raw) else { continue };
            if catalog.rejected(digest.as_bytes()) {
                continue;
            }
            match vk.create_shader_object(&input.desc(ShaderCode::Binary(&raw[HEADER_LEN..]))) {
                Ok(shader) => {
                    if peer.same_driver && Self::keeps() {
                        let binary = &raw[HEADER_LEN..];
                        let header = raw[..HEADER_LEN].try_into().unwrap();
                        let link = |a: &Path, b: &Path| std::fs::hard_link(a, b);
                        if self.adopt_spirv_entry(&object, &path, header, binary, &link).is_ok() {
                            let alias = Self::entry_path_in(&self.spirv_root, spirv);
                            let _ = self.link_identical(&path, &alias, digest.as_bytes());
                            catalog.binary(&object, digest.as_bytes(), 0);
                        }
                    } else if let Ok(binary) = vk.shader_object_binary(shader) {
                        let _ = self.save_with_spirv(&object, Some(spirv), true, &binary);
                    }
                    catalog::recovered();
                    catalog.recovered.fetch_add(1, Ordering::Relaxed);
                    if !peer.same_layout {
                        catalog.layout_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    return Some(shader);
                }
                Err(ShaderError::Driver(crate::vk::ffi::VK_INCOMPATIBLE_SHADER_BINARY_EXT)) => {
                    catalog.reject(digest.as_bytes())
                }
                Err(_) => break,
            }
        }
        None
    }

    pub(crate) fn record_delta_hit(&self) {
        catalog::recovered();
        self.delta_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn contains_spirv(&self, spirv_key: &[u8; 32]) -> bool {
        !SET_ASIDE.load(Ordering::Relaxed)
            && (self.kept.has(spirv_key)
                || Self::entry_path_in(&self.spirv_root, spirv_key).is_file()
                || Self::entry_path_in(&self.root, spirv_key).is_file())
    }

    pub(crate) fn save_spirv(&self, spirv_key: &[u8; 32], binary: &[u8]) -> std::io::Result<usize> {
        self.save_in(&self.spirv_root, spirv_key, binary)
    }

    fn merged_input(key: &[u8; 32]) -> [u8; 32] {
        *blake3::keyed_hash(key, b"merged").as_bytes()
    }

    /// Records that the object `key` is the merged object of translation `merged` run as
    /// program `variant` ([`pengvin_shader::merge`]).
    pub(crate) fn save_merged(
        &self,
        key: &[u8; 32],
        merged: &[u8; 32],
        variant: u32,
        proof: Option<&[u8; 32]>,
    ) -> std::io::Result<usize> {
        let mut record = merged.to_vec();
        record.extend_from_slice(&variant.to_le_bytes());
        self.keep_record(&Self::merged_input(key), &record, proof)
    }

    fn keep_record(&self, input: &[u8; 32], record: &[u8], proof: Option<&[u8; 32]>) -> std::io::Result<usize> {
        let content = if let (Some(catalog), Some(proof)) = (&self.catalog, proof) {
            let content = *blake3::hash(record).as_bytes();
            catalog.associate(input, std::slice::from_ref(proof), &content);
            content
        } else {
            receipts::exact(input)
        };
        if self.content(input) != content {
            return Err(std::io::Error::other("the store could not name a record of its own"));
        }
        self.save_in(&self.merged_root, &content, record)
    }

    fn kept_record(&self, input: &[u8; 32]) -> Option<Vec<u8>> {
        if SET_ASIDE.load(Ordering::Relaxed) {
            return None;
        }
        let mut raw = std::fs::read(Self::entry_path_in(&self.merged_root, &self.content(input))).ok()?;
        check_entry(&raw).ok()?;
        raw.drain(..HEADER_LEN);
        Some(raw)
    }

    pub(crate) fn load_merged(&self, key: &[u8; 32]) -> Option<([u8; 32], u32)> {
        let record = self.kept_record(&Self::merged_input(key)).filter(|record| record.len() == 36)?;
        let merged: [u8; 32] = record[..32].try_into().ok()?;
        let variant = u32::from_le_bytes(record[32..].try_into().ok()?);
        (variant < pengvin_shader::merge::MAX_PROGRAMS as u32).then_some((merged, variant))
    }

    pub(crate) fn load(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        self.load_binary(key, pengvin_probe::ON && !super::compiler::on_worker())
    }

    pub(super) fn load_binary(&self, key: &[u8; 32], title_read: bool) -> Option<Vec<u8>> {
        let _timer = pengvin_core::measurement::instruments::sum_ns("shader.lookup_ns");
        if SET_ASIDE.load(Ordering::Relaxed) {
            return None;
        }
        let content = self.content(key);
        let path = Self::entry_path_in(&self.root, &content);
        let kept = self.kept.get(&content);
        let start = (pengvin_probe::ON && kept.is_none()).then(std::time::Instant::now);
        let mut raw = match kept.map_or_else(|| std::fs::read(&path), Ok) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(err) => {
                self.corrupt.fetch_add(1, Ordering::Relaxed);
                self.misses.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(path = %path.display(), %err, "failed to read shader object entry");
                return None;
            }
        };
        let checked = check_entry(&raw);
        if let Some(start) = start {
            OBJECT_IO.note_disk(title_read, start.elapsed().as_micros() as u64);
        }
        if let Err(why) = checked {
            self.corrupt.fetch_add(1, Ordering::Relaxed);
            self.misses.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(path = %path.display(), %why, "ignoring corrupt shader object entry");
            return None;
        }
        raw.drain(..HEADER_LEN);
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_loaded
            .fetch_add(raw.len() as u64, Ordering::Relaxed);
        Some(raw)
    }

    pub(super) fn keep_ahead(&self, content: &[u8; 32]) -> Option<usize> {
        let raw = std::fs::read(Self::entry_path_in(&self.root, content)).ok()?;
        check_entry(&raw).ok()?;
        self.kept.keep(content, &raw)
    }

    pub(super) fn keeps_no_more(&self) -> bool {
        self.kept.full()
    }

    pub(crate) fn contains(&self, key: &[u8; 32]) -> bool {
        if SET_ASIDE.load(Ordering::Relaxed) {
            return false;
        }
        let content = self.content(key);
        self.kept.has(&content) || Self::entry_path_in(&self.root, &content).is_file()
    }

    pub(crate) fn keeps() -> bool {
        !SET_ASIDE.load(Ordering::Relaxed) && !KEEPING_STOPPED.load(Ordering::Relaxed)
    }

    pub(crate) fn save(&self, key: &[u8; 32], binary: &[u8]) -> std::io::Result<usize> {
        let content = self.content(key);
        let saved = self.save_in(&self.root, &content, binary);
        self.kept.forget(&content);
        saved
    }

    fn save_in(&self, dir: &Path, key: &[u8; 32], binary: &[u8]) -> std::io::Result<usize> {
        Self::check_storable(binary)?;
        self.store_plain(dir, key, &entry_header(binary), binary)
    }

    /// The refusals that apply to every save: the store is not kept, or there is nothing to keep.
    fn check_storable(binary: &[u8]) -> std::io::Result<()> {
        if SET_ASIDE.load(Ordering::Relaxed) || KEEPING_STOPPED.load(Ordering::Relaxed) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "the shader object store is not kept in this run",
            ));
        }
        if binary.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "empty shader object binary",
            ));
        }
        Ok(())
    }

    /// A new temporary name in the shard directory of `final_path`, which is created.
    fn tmp_beside(final_path: &Path) -> std::io::Result<PathBuf> {
        let parent = final_path
            .parent()
            .expect("entry path always has shard parent");
        std::fs::create_dir_all(parent)?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        Ok(final_path.with_extension(format!("{}.{seq}.tmp", std::process::id())))
    }

    /// Makes the temporary name `tmp_path` with `make`, which fails with `AlreadyExists` when the
    /// name is taken. A process that was killed leaves its temporary names behind, and one of them
    /// can be a second name of a stored entry: it is unlinked, never opened, because a write
    /// through it would change that entry in place. The name is then made once more.
    fn make_tmp<T>(tmp_path: &Path, make: impl Fn() -> std::io::Result<T>) -> std::io::Result<T> {
        match make() {
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = std::fs::remove_file(tmp_path);
                make()
            }
            made => made,
        }
    }

    /// Writes the entry (`header`, then `binary`) to the new file `tmp_path`; on an error it is gone.
    fn write_tmp(tmp_path: &Path, header: &[u8], binary: &[u8]) -> std::io::Result<()> {
        let _timer = pengvin_core::measurement::instruments::sum_ns("shader.write_ns");
        let write_res = (|| -> std::io::Result<()> {
            let mut f = Self::make_tmp(tmp_path, || {
                std::fs::OpenOptions::new().write(true).create_new(true).open(tmp_path)
            })?;
            f.write_all(header)?;
            f.write_all(binary)?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(tmp_path);
        }
        write_res
    }

    /// Renames `tmp_path` onto `final_path`; the temporary name is gone again on an error.
    fn rename_tmp(tmp_path: &Path, final_path: &Path) -> std::io::Result<()> {
        let renamed = std::fs::rename(tmp_path, final_path);
        if renamed.is_err() {
            let _ = std::fs::remove_file(tmp_path);
        }
        renamed
    }

    pub(super) fn put(path: &Path, header: &[u8], binary: &[u8]) -> std::io::Result<()> {
        let tmp = Self::tmp_beside(path)?;
        Self::write_tmp(&tmp, header, binary)?;
        Self::rename_tmp(&tmp, path)
    }

    /// Counts `names` stored names and the `bytes` really written to disk for them.
    fn count_saved(&self, names: u64, bytes: u64) {
        self.saves.fetch_add(names, Ordering::Relaxed);
        self.bytes_saved.fetch_add(bytes, Ordering::Relaxed);
    }

    /// One entry written whole under its own name: a new file, renamed onto the name. No writer
    /// may change an entry's file in place, because another name can be a link to that file.
    fn store_plain(
        &self,
        dir: &Path,
        key: &[u8; 32],
        header: &[u8; HEADER_LEN],
        binary: &[u8],
    ) -> std::io::Result<usize> {
        let final_path = Self::entry_path_in(dir, key);
        Self::put(&final_path, header, binary)?;
        let written = HEADER_LEN + binary.len();
        self.count_saved(1, written as u64);
        Ok(written)
    }

    /// Stores `binary` under the object `key`, and under the SPIR-V key too when that entry is
    /// missing or `replace_spirv` asks for it.
    pub(crate) fn save_with_spirv(
        &self,
        key: &[u8; 32],
        spirv_key: Option<&[u8; 32]>,
        replace_spirv: bool,
        binary: &[u8],
    ) -> std::io::Result<()> {
        self.save_with_spirv_by(key, spirv_key, replace_spirv, binary, &|from, to| {
            std::fs::hard_link(from, to)
        })?;
        self.kept.forget(&self.content(key));
        if let Some(spirv) = spirv_key {
            self.kept.forget(spirv);
        }
        if let Some(catalog) = &self.catalog {
            let digest = *blake3::hash(binary).as_bytes();
            if let Some(existing) = catalog.identical(&digest)
                && existing != self.entry_path(key)
                && Self::holds_entry(&existing, &entry_header(binary), binary)
            {
                let _ = self.link_identical(&existing, &self.entry_path(key), &digest);
                if let Some(spirv) = spirv_key {
                    let path = Self::entry_path_in(&self.spirv_root, spirv);
                    if Self::holds_entry(&path, &entry_header(binary), binary) {
                        let _ = self.link_identical(&existing, &path, &digest);
                    }
                }
            }
            catalog.binary(key, &digest, 0);
        }
        Ok(())
    }

    fn link_identical(&self, source: &Path, dest: &Path, digest: &[u8; 32]) -> std::io::Result<()> {
        let tmp = Self::tmp_beside(dest)?;
        std::fs::hard_link(source, &tmp)?;
        if std::fs::read(&tmp).is_ok_and(|raw| check_entry(&raw).is_ok_and(|hash| hash.as_bytes() == digest)) {
            Self::rename_tmp(&tmp, dest)?;
        }
        let _ = std::fs::remove_file(tmp);
        Ok(())
    }

    /// [`Self::save_with_spirv`] with the link operation as a parameter.
    ///
    /// A name that holds the same bytes as another is a hard link to it: the bytes are written
    /// once. Entries are never written in place, so a link cannot change under its other name;
    /// every replacement is a rename of a new name. A link that is refused for any reason is
    /// replaced by a plain write of the name.
    fn save_with_spirv_by(
        &self,
        key: &[u8; 32],
        spirv_key: Option<&[u8; 32]>,
        replace_spirv: bool,
        binary: &[u8],
        link: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let Some(spirv_key) = spirv_key else {
            return self.save(key, binary).map(drop);
        };
        Self::check_storable(binary)?;
        let header = entry_header(binary);
        let spirv_path = Self::entry_path_in(&self.spirv_root, spirv_key);
        if Self::holds_entry(&spirv_path, &header, binary) {
            return self.adopt_spirv_entry(key, &spirv_path, &header, binary, link);
        }
        if replace_spirv || !spirv_path.is_file() {
            return self.store_pair(key, spirv_key, &header, binary, link);
        }
        self.store_plain(&self.root, &self.content(key), &header, binary).map(drop)
    }

    /// Whether the file at `path` is exactly the entry of `binary`, every byte.
    fn holds_entry(path: &Path, header: &[u8; HEADER_LEN], binary: &[u8]) -> bool {
        std::fs::read(path).is_ok_and(|raw| {
            raw.len() == HEADER_LEN + binary.len()
                && raw[..HEADER_LEN] == header[..]
                && raw[HEADER_LEN..] == *binary
        })
    }

    /// Stores the object name as a link to the equal SPIR-V entry, which stays as it is.
    ///
    /// If the SPIR-V entry is replaced between the compare and the link, the object name links
    /// to another whole entry of the same SPIR-V key, which is valid content.
    fn adopt_spirv_entry(
        &self,
        key: &[u8; 32],
        spirv_path: &Path,
        header: &[u8; HEADER_LEN],
        binary: &[u8],
        link: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let object_path = self.entry_path(key);
        let tmp_path = Self::tmp_beside(&object_path)?;
        if Self::make_tmp(&tmp_path, || link(spirv_path, &tmp_path)).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return self.store_plain(&self.root, &self.content(key), header, binary).map(drop);
        }
        Self::rename_tmp(&tmp_path, &object_path)?;
        // Renaming a name onto another name of the same file does nothing and keeps both.
        let _ = std::fs::remove_file(&tmp_path);
        self.count_saved(1, 0);
        Ok(())
    }

    /// Writes the entry once under the object name and links the SPIR-V name to the same file.
    fn store_pair(
        &self,
        key: &[u8; 32],
        spirv_key: &[u8; 32],
        header: &[u8; HEADER_LEN],
        binary: &[u8],
        link: &dyn Fn(&Path, &Path) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let object_path = self.entry_path(key);
        let spirv_path = Self::entry_path_in(&self.spirv_root, spirv_key);
        let object_tmp = Self::tmp_beside(&object_path)?;
        Self::write_tmp(&object_tmp, header, binary)?;
        let spirv_tmp = match Self::tmp_beside(&spirv_path) {
            // The SPIR-V shard cannot be made: no link.
            Err(_) => None,
            Ok(tmp) => match Self::make_tmp(&tmp, || link(&object_tmp, &tmp)) {
                // The link is refused: the half-made name is removed, no link.
                Err(_) => {
                    let _ = std::fs::remove_file(&tmp);
                    None
                }
                Ok(()) => Some(tmp),
            },
        };
        if let Err(err) = Self::rename_tmp(&object_tmp, &object_path) {
            if let Some(tmp) = &spirv_tmp {
                let _ = std::fs::remove_file(tmp);
            }
            return Err(err);
        }
        self.count_saved(1, (HEADER_LEN + binary.len()) as u64);
        match spirv_tmp {
            Some(tmp) => {
                if Self::rename_tmp(&tmp, &spirv_path).is_ok() {
                    self.count_saved(1, 0);
                }
            }
            None => {
                let _ = self.save_spirv(spirv_key, binary);
            }
        }
        Ok(())
    }

    pub(crate) fn entry_count(&self) -> usize {
        let Ok(shards) = std::fs::read_dir(&self.root) else {
            return 0;
        };
        shards
            .flatten()
            .filter_map(|shard| std::fs::read_dir(shard.path()).ok())
            .flat_map(|entries| entries.flatten())
            .filter(|entry| {
                Path::new(&entry.file_name())
                    .extension()
                    .is_some_and(|ext| ext == ENTRY_EXT)
            })
            .count()
    }

    pub(crate) fn stats(&self) -> ObjectStoreStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        ObjectStoreStats {
            loads: hits + misses,
            hits,
            delta_hits: self.delta_hits.load(Ordering::Relaxed),
            misses,
            corrupt: self.corrupt.load(Ordering::Relaxed),
            bytes_loaded: self.bytes_loaded.load(Ordering::Relaxed),
            saves: self.saves.load(Ordering::Relaxed),
            bytes_saved: self.bytes_saved.load(Ordering::Relaxed),
        }
    }
}

fn entry_header(payload: &[u8]) -> [u8; HEADER_LEN] {
    let mut header = [0u8; HEADER_LEN];
    header[..8].copy_from_slice(FILE_MAGIC);
    header[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    header[12..20].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    header[20..].copy_from_slice(&blake3::hash(payload).as_bytes()[..CHECKSUM_LEN]);
    header
}

fn check_entry(raw: &[u8]) -> Result<blake3::Hash, &'static str> {
    if raw.len() < HEADER_LEN {
        return Err("truncated header");
    }
    if &raw[..8] != FILE_MAGIC {
        return Err("bad magic");
    }
    if raw[8..12] != FORMAT_VERSION.to_le_bytes() {
        return Err("unknown format version");
    }
    let payload = &raw[HEADER_LEN..];
    let stated = u64::from_le_bytes(raw[12..20].try_into().unwrap());
    if stated == 0 {
        return Err("empty payload");
    }
    if stated != payload.len() as u64 {
        return Err("payload length mismatch");
    }
    let digest = blake3::hash(payload);
    if digest.as_bytes()[..CHECKSUM_LEN] != raw[20..HEADER_LEN] {
        return Err("checksum mismatch");
    }
    Ok(digest)
}

fn hold_directory(path: &Path) -> std::io::Result<File> {
    loop {
        std::fs::create_dir_all(path)?;
        let file = match File::open(path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            result => result?,
        };
        file.lock_shared()?;
        if file.metadata()?.nlink() != 0 {
            return Ok(file);
        }
    }
}

fn idle_directory(dir: &Path) -> Option<File> {
    let file = File::open(dir).ok()?;
    file.try_lock().ok()?;
    (file.metadata().ok()?.nlink() != 0).then_some(file)
}

pub(crate) fn resolve_object_store_dir() -> PathBuf {
    objects_in(&crate::settings::settings().cache)
}

pub(super) fn objects_in(cache: &Path) -> PathBuf {
    cache.join("shader-objects")
}

pub(crate) fn shaders_dir() -> PathBuf {
    shaders_in(&crate::settings::settings().cache)
}

pub(crate) fn shaders_in(cache: &Path) -> PathBuf {
    cache.join("shaders")
}

pub(crate) fn new_sampler_generation() -> bool {
    let root = resolve_object_store_dir();
    if !root.exists() {
        return true;
    }
    let begin = || -> std::io::Result<()> {
        use std::io::Read;
        let mut generation = [0u8; 32];
        File::open("/dev/urandom")?.read_exact(&mut generation)?;
        let mut tmp = tempfile::NamedTempFile::new_in(&root)?;
        tmp.write_all(&generation)?;
        tmp.as_file().sync_data()?;
        tmp.persist(root.join("literal-generation"))?;
        Ok(())
    };
    if let Err(why) = begin() {
        tracing::warn!(%why,"cannot isolate missing sampler positions");
        forget_here();
        return false;
    }
    true
}

impl ObjectStoreIdentity {
    pub(super) fn with_samplers(mut self, root: &Path) -> Self {
        match std::fs::read(root.join("literal-generation")) {
            Ok(bytes) if bytes.len() == 32 => {
                self.bindings = *blake3::keyed_hash(&self.bindings, &bytes).as_bytes()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            _ => forget_here(),
        }
        self
    }
}

pub(crate) fn forget_here() {
    SET_ASIDE.store(true, Ordering::Relaxed);
}

/// Writes no binary to the store from now on: a program may read a literal sampler slot that is
/// not kept past this run.
pub(crate) fn stop_keeping() {
    tracing::warn!("shader objects no longer kept");
    KEEPING_STOPPED.store(true, Ordering::Relaxed);
}

fn hex_32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reads the listed objects once at the start, so that a load finds its file in the kernel's page cache rather than on
/// the disk. Nothing is kept here: that memory is the kernel's to take back.
mod read_ahead {
    use std::collections::HashSet;
    use std::io::Read as _;
    use std::path::Path;
    use std::sync::OnceLock;
    use super::super::objects::warm;

    const CAP_BYTES: u64 = 1024 << 20;

    static STARTED: OnceLock<()> = OnceLock::new();

    /// Only in the title's process, whatever its executable is called: the precompile step, tests and tools open
    /// stores too.
    pub(super) fn on() -> bool {
        warm::listing()
    }

    pub(super) fn start(root: &Path, stages: std::sync::Arc<super::receipts::Stages>, vendor: u32) {
        if STARTED.set(()).is_err() {
            return;
        }
        let of = root.to_path_buf();
        let run = move || {
            let listed = listed_keys(&of);
            super::report_cache_opened(&of, || listed.len());
            if vendor == pengvin_core::gpu::NVIDIA && warm::reads_on_demand() {
                return;
            }
            let started = std::time::Instant::now();
            let keys: Vec<_> = listed.iter().map(|k| stages.resolve(k)).collect();
            let (read, bytes) = read(&of, &keys, CAP_BYTES);
            tracing::info!(listed = listed.len(), read, mb = bytes >> 20, ms = started.elapsed().as_millis() as u64, "shader objects: read ahead");
        };
        if let Err(why) = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin-objects-ahead", 0, run) {
            tracing::warn!(%why, "shader objects: no thread to read ahead with");
            super::report_cache_opened(root, || listed_count(root));
        }
    }

    fn listed_keys(root: &Path) -> Vec<[u8; 32]> {
        if let Some(keys) = warm::listed_keys(root) {
            return keys;
        }
        // Older stores have only keys, until the first run records full inputs in this namespace.
        let bytes = std::fs::read(root.join("used.keys")).unwrap_or_default();
        let mut seen = HashSet::new();
        let mut keys: Vec<_> = bytes.as_chunks::<32>().0.iter().rev().copied()
            .filter(|key| seen.insert(*key)).take(warm::MAX_INPUTS).collect();
        keys.reverse();
        keys
    }

    pub(super) fn listed_count(root: &Path) -> usize {
        listed_keys(root).len()
    }

    /// Reads the objects of `keys`, the last used first, until `cap` bytes; returns how many there were, and their bytes.
    pub(super) fn read(root: &Path, keys: &[[u8; 32]], cap: u64) -> (u64, u64) {
        let (mut read, mut bytes) = (0u64, 0u64);
        let mut buf = Vec::new();
        let mut seen = HashSet::new();
        for key in keys.iter().rev() {
            if bytes >= cap {
                break;
            }
            if !seen.insert(key) {
                continue;
            }
            buf.clear();
            let path = super::ObjectStore::entry_path_in(root, key);
            if let Ok(len) = std::fs::File::open(path).and_then(|mut file| file.read_to_end(&mut buf)) {
                read += 1;
                bytes += len as u64;
            }
        }
        (read, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_identity() -> ObjectStoreIdentity {
        ObjectStoreIdentity {
            device: (0x1002, 0x7550),
            shader_binary_uuid: [0x11; 16],
            shader_binary_version: 3,
            bindings: [0x22; 32],
            layout: [0x33; 32],
            indexed: None,
        }
    }

    fn key(first: u8, rest: u8) -> [u8; 32] {
        let mut k = [rest; 32];
        k[0] = first;
        k
    }

    fn fresh() -> (tempfile::TempDir, ObjectStore) {
        let dir = tempfile::tempdir().expect("scratch dir");
        let store = ObjectStore::open(dir.path().to_path_buf(), test_identity());
        (dir, store)
    }

    #[test]
    fn another_identity_sees_no_object_and_only_another_sampler_generation_shares_spirv() {
        let (dir, store) = fresh();
        let (k, sk) = (key(0x01, 0x02), key(0x99, 0x01));
        store.save(&k, b"driver-a").expect("save");
        store.save_spirv(&sk, b"driver-a").expect("save");
        let id = test_identity();
        let cases = [
            ("another device", ObjectStoreIdentity { device: (0x1002, 0x73df), ..id }, false),
            ("another driver build", ObjectStoreIdentity { shader_binary_uuid: [0x44; 16], ..id }, false),
            ("another binary version", ObjectStoreIdentity { shader_binary_version: 4, ..id }, false),
            ("another layout", ObjectStoreIdentity { layout: [0x44; 32], ..id }, false),
            ("another sampler generation", ObjectStoreIdentity { bindings: [0x44; 32], ..id }, true),
        ];
        for (what, other, shares_spirv) in cases {
            let other = ObjectStore::open(dir.path().to_path_buf(), other);
            assert!(!other.contains(&k), "{what}");
            assert_eq!(other.load(&k), None, "{what}");
            assert_eq!(other.entry_count(), 0, "{what}");
            assert_eq!(other.stats().corrupt, 0, "{what}");
            assert_eq!(other.load_spirv(&sk).is_some(), shares_spirv, "{what}");
        }
        assert_eq!(store.load(&k).as_deref(), Some(b"driver-a".as_slice()));
    }

    #[test]
    fn a_damaged_entry_file_is_one_corrupt_miss() {
        type Damage = fn(&mut Vec<u8>);
        let cases: [(&str, Damage); 7] = [
            ("truncated", |raw| raw.truncate(raw.len() - 5)),
            ("truncated-header", |raw| raw.truncate(HEADER_LEN - 1)),
            ("flipped", |raw| raw[HEADER_LEN + 4] ^= 0x01),
            ("magic", |raw| raw[0] = b'X'),
            ("version", |raw| raw[8] = 2),
            ("empty", |raw| raw.clear()),
            ("trailing", |raw| raw.push(0)),
        ];
        for (name, damage) in cases {
            let (dir, writer) = fresh();
            let k = key(0x5a, 0x01);
            writer.save(&k, b"radv-shader-binary-bytes").expect("save");
            let path = writer.entry_path(&k);
            let mut raw = std::fs::read(&path).expect("entry file");
            damage(&mut raw);
            std::fs::write(&path, &raw).expect("rewrite");
            let reader = ObjectStore::open(dir.path().to_path_buf(), test_identity());
            assert_eq!(reader.load(&k), None, "case {name}");
            assert_eq!(reader.stats(), ObjectStoreStats { loads: 1, misses: 1, corrupt: 1, ..Default::default() }, "case {name}");
        }
    }
}

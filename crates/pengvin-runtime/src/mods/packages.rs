//! Declarative native mod package discovery, manifest validation, enabled-state persistence,
//! and dependency-ordered load planning with per-mod fault isolation.

use std::collections::{BTreeMap, HashSet};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

const STATE_DIR: &str = ".pengvin";
const STATE_FILE: &str = "state.toml";

static ATOMIC_TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Structured record of a cross-mod address collision on a staged patch, hook, or runtime detour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookCollision {
    pub address: usize,
    pub owner: String,
    pub requester: String,
    pub kind: &'static str,
}

/// Lifecycle state of a discovered mod in the host catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModStatus {
    Active,
    Disabled,
    Failed(String),
}

/// Metadata and resolution state for one discovered package directory or loose `.so`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredMod {
    pub id: String,
    pub(super) manifest_name: Option<String>,
    pub version: String,
    pub author: String,
    pub description: String,
    pub library: Option<PathBuf>,
    pub dir: PathBuf,
    pub requires: Vec<String>,
    /// Its programs may have the network: its `mod.toml` says `network = true`.
    pub network: bool,
    pub enabled: bool,
    pub status: ModStatus,
}

/// Complete discovery catalog (`all`) and valid topological load order (`load_order` indices into `all`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PackagePlan {
    pub all: Vec<DiscoveredMod>,
    pub load_order: Vec<usize>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    pub library: String,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    network: bool,
    #[serde(default)]
    enabled: bool,
    /// The mod interface the mod needs, as `"1.4"`: see [`abi_refusal`].
    #[serde(default)]
    abi: Option<String>,
}

impl Manifest {
    fn parse(raw: &str) -> Result<Self, (Option<String>, String)> {
        toml::from_str(raw).map_err(|why| {
            let table = toml::from_str::<toml::Table>(raw).ok();
            let name = table.as_ref().and_then(manifest_table_name);
            let reason = table.as_ref()
                .and_then(|table| table.get("abi")?.as_str())
                .and_then(abi_refusal)
                .unwrap_or_else(|| format!("invalid mod.toml: {why}"));
            (name, reason)
        })
    }

    pub fn for_install(raw: &str) -> Result<Self, String> {
        let manifest = Self::parse(raw).map_err(|(_, reason)| reason)?;
        manifest.check_version()?;
        Ok(manifest)
    }

    fn check_version(&self) -> Result<(), String> {
        self.abi.as_deref().and_then(abi_refusal).map_or(Ok(()), Err)
    }
}

/// Why this host cannot run a mod whose `mod.toml` says `abi = "<major>.<minor>"`, or `None` if it
/// can: the major must match and the minor be at most the host's.
fn abi_refusal(abi: &str) -> Option<String> {
    let (host_major, host_minor) = (pengvin_mod::ABI_VERSION, pengvin_mod::ABI_MINOR);
    let number = |s: &str| {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u32>().ok())
            .flatten()
    };
    let Some((major, minor)) = abi
        .split_once('.')
        .and_then(|(major, minor)| Some((number(major)?, number(minor)?)))
    else {
        return Some(format!(
            "invalid mod.toml: abi must be a mod interface version such as \"{host_major}.{host_minor}\""
        ));
    };
    if (major, minor) > (host_major, host_minor) {
        Some(format!(
            "needs a newer PengVIn (mod interface {major}.{minor}; this one has {host_major}.{host_minor})"
        ))
    } else if major < host_major {
        Some(format!(
            "uses mod interface {major}.{minor}, which this PengVIn no longer runs"
        ))
    } else {
        None
    }
}

#[derive(Default, Serialize, Deserialize)]
struct StateFile {
    #[serde(default)]
    enabled: BTreeMap<String, bool>,
}

/// Returns whether `mod_id` is safe to use as a single path segment under `.pengvin/`.
pub(crate) fn is_valid_mod_id(mod_id: &str) -> bool {
    if mod_id.is_empty() || mod_id.starts_with('.') || mod_id == ".." {
        return false;
    }
    !mod_id.contains('/') && !mod_id.contains('\\') && !mod_id.contains('\0')
}

/// Writes `contents` to `path` atomically via a unique temporary file in the same directory and
/// `fs::rename`, creating parent directories as needed.
pub(crate) fn write_file_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("creating parent directory {}", parent.display()))?;

    let file_name = path
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("pengvin");
    let pid = std::process::id();

    let (mut file, tmp_path) = loop {
        let nonce = ATOMIC_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{file_name}.tmp.{pid}.{nonce}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (f, candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("creating temp file {}", candidate.display()));
            }
        }
    };

    let write_res = file
        .write_all(contents)
        .and_then(|()| file.flush())
        .with_context(|| format!("writing temp file {}", tmp_path.display()));
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "renaming temp file {} to {}",
                tmp_path.display(),
                path.display()
            )
        });
    }

    Ok(())
}

/// Scans `<root>` (one level deep, skipping `.`-prefixed entries), applies `.pengvin/state.toml`
/// overrides, validates manifests/symlinks/duplicates, and resolves dependencies topologically
/// while isolating faults to affected mods.
pub fn discover(root: &Path) -> PackagePlan {
    let entries = match fs::read_dir(root) {
        Ok(rd) => rd,
        Err(why) => {
            if why.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(root = %root.display(), %why, "mods: failed reading mods root");
            }
            return PackagePlan::default();
        }
    };
    let entries: Vec<_> = entries.filter_map(|entry| {
        entry.inspect_err(|why| {
            tracing::warn!(root = %root.display(), %why, "mods: failed reading directory entry");
        }).ok()
    }).collect();
    scan(root, &entries, &load_state(root))
}

fn scan(root: &Path, entries: &[fs::DirEntry], state: &StateFile) -> PackagePlan {
    let mut all = Vec::new();
    for entry in entries {
        let name = entry.file_name();
        if name.as_encoded_bytes().starts_with(b".") {
            continue;
        }
        let path = entry.path();
        let kind = match entry.file_type() {
            Ok(kind) => kind,
            Err(why) => {
                tracing::warn!(path = %path.display(), %why, "mods: could not inspect entry type");
                continue;
            }
        };
        let Some(id) = name.to_str() else {
            tracing::warn!(path = %path.display(), "mods: skipping non-UTF-8 entry");
            continue;
        };
        if let Some(package) = discover_entry(root, &path, kind, id, state) {
            all.push(package);
        }
    }

    all.sort_by(|a, b| {
        a.id.cmp(&b.id)
            .then_with(|| a.dir.cmp(&b.dir))
            .then_with(|| a.library.cmp(&b.library))
    });

    for group in all.chunk_by_mut(|a, b| a.id == b.id) {
        if group.len() > 1 {
            for item in group {
                item.status = ModStatus::Failed(format!("duplicate mod id '{}'", item.id));
                item.library = None;
            }
        }
    }
    let load_order = resolve_dependencies(&mut all);
    PackagePlan { all, load_order }
}

/// Persists an enabled/disabled override for `mod_id` into `<root>/.pengvin/state.toml` atomically.
pub fn save_enabled_override(root: &Path, mod_id: &str, enabled: bool) -> Result<()> {
    ensure!(is_valid_mod_id(mod_id), "invalid mod id '{mod_id}'");
    let _lock = StateFile::lock(root)?;
    let mut state = load_state(root);
    state.enabled.insert(mod_id.to_owned(), enabled);
    state.save(root)
}

/// Whether `<root>/.pengvin/state.toml` switches `mod_id` on, whether or not the mod is in `<root>`.
pub fn switched_on(root: &Path, mod_id: &str) -> bool {
    switch(root, mod_id).unwrap_or(false)
}

/// What `<root>/.pengvin/state.toml` says of `mod_id`, whether or not the mod is in `<root>`.
pub fn switch(root: &Path, mod_id: &str) -> Option<bool> {
    load_state(root).enabled.get(mod_id).copied()
}

impl StateFile {
    fn lock(root: &Path) -> Result<fs::File> {
        let dir = root.join(STATE_DIR);
        fs::create_dir_all(&dir)?;
        let lock = fs::File::open(dir)?;
        lock.lock()?;
        Ok(lock)
    }

    fn save(&self, root: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self).context("serializing .pengvin/state.toml")?;
        write_file_atomic(&state_file_path(root), text.as_bytes())
    }
}

pub fn migrate_legacy_state(root: &Path, seed: &[(&str, bool)], has_legacy_data: bool) -> Result<bool> {
    if state_file_path(root).symlink_metadata().is_ok() {
        return Ok(false);
    }
    let mut state = StateFile::default();
    if let Ok(entries) = fs::read_dir(root) {
        for id in entries.flatten().filter_map(legacy_enabled_id) {
            state.enabled.insert(id, true);
        }
    }
    if state.enabled.is_empty() && !has_legacy_data {
        return Ok(false);
    }
    for &(id, enabled) in seed {
        if is_valid_mod_id(id) {
            state.enabled.entry(id.to_owned()).or_insert(enabled);
        }
    }
    let _lock = StateFile::lock(root)?;
    if state_file_path(root).symlink_metadata().is_ok() {
        return Ok(false);
    }
    state.save(root)?;
    Ok(true)
}

fn legacy_enabled_id(entry: fs::DirEntry) -> Option<String> {
    let kind = entry.file_type().ok()?;
    let name = entry.file_name();
    let id = name.to_str()?;
    if kind.is_file() {
        return id.strip_suffix(".so").filter(|s| is_valid_mod_id(s)).map(str::to_owned);
    }
    if !kind.is_dir() || !is_valid_mod_id(id) { return None; }
    let dir = entry.path();
    let file = dir.join("mod.toml");
    let enabled = match file.symlink_metadata() {
        Ok(meta) if meta.is_file() => {
            let raw = read_manifest(&file).ok()?;
            let table = toml::from_str::<toml::Table>(&raw).ok()?;
            let legacy_default = !table.contains_key("enabled");
            let manifest: Manifest = table.try_into().ok()?;
            (legacy_default || manifest.enabled) && validate_package_library(&dir, &manifest.library).is_ok()
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            legacy_library(&dir)?;
            file.symlink_metadata().is_err_and(|why| why.kind() == std::io::ErrorKind::NotFound)
        }
        _ => false,
    };
    enabled.then(|| id.to_owned())
}

/// One mod library discovered under a mods folder, for the launcher's Mods page.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ModFile {
    pub path: PathBuf,
    pub mod_id: Option<String>,
    pub enabled: bool,
    pub packaged: bool,
    pub manifest_name: String,
    pub manifest_author: String,
    pub manifest_version: String,
    pub manifest_description: String,
    pub problem: String,
    /// Its programs may use the network: its `mod.toml` asks, and it has a library to start them.
    pub network: bool,
    pub windows: bool,
}

/// The non-blank `name` of a parsed `mod.toml`, whether or not the rest of it is valid.
fn manifest_table_name(table: &toml::Table) -> Option<String> {
    Some(table.get("name")?.as_str()?.to_owned()).filter(|name| !name.trim().is_empty())
}

/// Scans `root` for the launcher's Mods page: packaged native mods (`<id>/mod.toml`), loose `.so`
/// libraries (controlled via `.pengvin/state.toml`), disabled loose `.so.disabled` files, and mods
/// made for Windows (`.asi`/`.dll`, loose or in a folder), which never load. Never loads any library.
pub fn inventory(root: &Path) -> Result<Vec<ModFile>> {
    let entries = fs::read_dir(root).and_then(|rd| rd.collect::<std::io::Result<Vec<_>>>())
        .with_context(|| format!("reading {}", root.display()))?;
    let state = load_state(root);
    let plan = scan(root, &entries, &state);
    let known: HashSet<_> = plan.all.iter().map(|item| {
        if item.dir == root { item.library.as_deref().unwrap_or(root) } else { &item.dir }
    }).collect();
    let extras = entries.into_iter().filter_map(|entry| {
        let name = entry.file_name();
        let bytes = name.as_encoded_bytes();
        if bytes.starts_with(b".") { return None; }
        let path = entry.path();
        if known.contains(path.as_path()) { return None; }
        let kind = entry.file_type().ok()?;
        if kind.is_dir() && holds_windows_library(&path, 1) || kind.is_file() && windows_library(&path) {
            return Some(ModFile { path, windows: true, ..ModFile::default() });
        }
        if !kind.is_file() && !kind.is_symlink() { return None; }
        let disabled = bytes.ends_with(b".so.disabled");
        if !disabled && !bytes.ends_with(b".so") { return None; }
        let mod_id = name.to_str().and_then(|s| s.strip_suffix(".so.disabled").or_else(|| s.strip_suffix(".so")))
            .filter(|id| is_valid_mod_id(id)).map(str::to_owned);
        let enabled = !disabled && mod_id.as_ref().is_some_and(|id| state.enabled.get(id) == Some(&true));
        Some(ModFile { path, mod_id, enabled, ..ModFile::default() })
    }).collect::<Vec<_>>();
    let files = plan.all.into_iter().map(|item| ModFile {
        packaged: item.dir != root,
        network: item.network && item.library.is_some(),
        path: item.library.unwrap_or(item.dir),
        mod_id: Some(item.id),
        enabled: item.enabled,
        manifest_name: item.manifest_name.unwrap_or_default(),
        manifest_author: item.author,
        manifest_version: item.version,
        manifest_description: item.description,
        problem: match item.status {
            ModStatus::Failed(reason) => reason,
            _ => String::new(),
        },
        windows: false,
    });
    Ok(files.chain(extras).collect())
}

fn windows_library(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("asi") || ext.eq_ignore_ascii_case("dll"))
}

fn holds_windows_library(dir: &Path, depth: usize) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|entry| {
        if entry.file_name().as_encoded_bytes().starts_with(b".") {
            return false;
        }
        match entry.file_type() {
            Ok(kind) if kind.is_file() => windows_library(&entry.path()),
            Ok(kind) if kind.is_dir() && depth > 0 => holds_windows_library(&entry.path(), depth - 1),
            _ => false,
        }
    })
}

/// Returns the non-creating data directory path `<root>/.pengvin/data/<mod-id>` for `library`
/// inside `root` (handling both `<id>/<lib.so>` packages and loose `<name>.so[.disabled]` files).
pub fn data_dir(root: &Path, library: &Path) -> Option<PathBuf> {
    let rel = library.strip_prefix(root).ok()?;
    let mut comps = rel.components();
    let first = match comps.next()? {
        Component::Normal(s) => s.to_str()?,
        _ => return None,
    };
    let mod_id = if comps.next().is_some() {
        first
    } else {
        first
            .strip_suffix(".so.disabled")
            .or_else(|| first.strip_suffix(".so"))
            .unwrap_or(first)
    };
    is_valid_mod_id(mod_id).then(|| root.join(STATE_DIR).join("data").join(mod_id))
}

/// Returns `<root>/.pengvin/data/<mod-id>/`, creating the directory if needed.
pub(crate) fn mod_data_dir(root: &Path, mod_id: &str) -> Result<PathBuf> {
    ensure!(is_valid_mod_id(mod_id), "invalid mod id '{mod_id}'");
    let dir = root.join(STATE_DIR).join("data").join(mod_id);
    fs::create_dir_all(&dir)
        .with_context(|| format!("creating mod data directory {}", dir.display()))?;
    Ok(dir)
}

/// Returns `<root>/.pengvin/logs/<mod-id>.log`, creating the logs parent directory if needed.
pub(crate) fn mod_log_path(root: &Path, mod_id: &str) -> Result<PathBuf> {
    ensure!(is_valid_mod_id(mod_id), "invalid mod id '{mod_id}'");
    let logs_dir = root.join(STATE_DIR).join("logs");
    fs::create_dir_all(&logs_dir)
        .with_context(|| format!("creating mod logs directory {}", logs_dir.display()))?;
    Ok(logs_dir.join(format!("{mod_id}.log")))
}

fn state_file_path(root: &Path) -> PathBuf {
    root.join(STATE_DIR).join(STATE_FILE)
}

fn load_state(root: &Path) -> StateFile {
    let path = state_file_path(root);
    let raw = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return StateFile::default(),
        Err(why) => {
            tracing::warn!(path = %path.display(), %why, "mods: could not read state.toml; using defaults");
            return StateFile::default();
        }
    };
    match toml::from_str::<StateFile>(&raw) {
        Ok(state) => state,
        Err(why) => {
            tracing::warn!(path = %path.display(), %why, "mods: malformed state.toml; using defaults");
            StateFile::default()
        }
    }
}

impl DiscoveredMod {
    pub fn name(&self) -> &str {
        self.manifest_name.as_deref().unwrap_or(&self.id)
    }

    fn new(
        id: &str,
        dir: &Path,
        state: &StateFile,
        manifest: Manifest,
        library: Result<PathBuf, String>,
    ) -> Self {
        let enabled = state.enabled.get(id).copied().unwrap_or(manifest.enabled);
        let (library, status) = match library {
            Ok(path) => (Some(path), if enabled { ModStatus::Active } else { ModStatus::Disabled }),
            Err(reason) => {
                tracing::warn!(path = %dir.display(), id, %reason, "mods: package cannot load");
                (None, ModStatus::Failed(reason))
            }
        };
        Self {
            id: id.to_owned(),
            dir: dir.to_owned(),
            manifest_name: manifest.name.filter(|name| !name.trim().is_empty()),
            version: manifest.version,
            author: manifest.author,
            description: manifest.description,
            requires: manifest.requires,
            network: manifest.network,
            library,
            status,
            enabled,
        }
    }
}

fn legacy_library(dir: &Path) -> Option<PathBuf> {
    fs::read_dir(dir).ok()?.flatten().filter(|entry| {
        entry.file_name().to_str().is_some_and(|s| !s.starts_with('.') && s.ends_with(".so"))
            && entry.file_type().is_ok_and(|kind| kind.is_file())
    }).map(|entry| entry.path()).min()
}

fn read_manifest(path: &Path) -> std::io::Result<String> {
    let mut file = OpenOptions::new().read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("mod.toml must be a regular file"));
    }
    let mut raw = String::new();
    file.read_to_string(&mut raw)?;
    Ok(raw)
}

fn discover_entry(root: &Path, path: &Path, kind: fs::FileType, id: &str, state: &StateFile) -> Option<DiscoveredMod> {
    let loose = || path.file_stem()?.to_str();
    let so = path.extension() == Some(OsStr::new("so"));
    if kind.is_symlink() {
        let folder = fs::metadata(path).is_ok_and(|m| m.is_dir());
        let id = if so { loose()? } else if folder { id } else { return None };
        let reason = if folder { "symlinked package directory is not allowed" } else { "symlinked library is not allowed" };
        return Some(DiscoveredMod::new(id, path, state, Manifest::default(), Err(reason.into())));
    }
    if kind.is_file() && so {
        let id = loose().filter(|id| is_valid_mod_id(id))?;
        return Some(DiscoveredMod::new(id, root, state, Manifest::default(), Ok(path.to_owned())));
    }
    if !kind.is_dir() { return None; }
    let package = |manifest, library| Some(DiscoveredMod::new(id, path, state, manifest, library));
    let file = path.join("mod.toml");
    match file.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !is_valid_mod_id(id) { return None; }
            return package(Manifest::default(), Ok(legacy_library(path)?));
        }
        Err(why) => return package(Manifest::default(), Err(format!("could not inspect mod.toml: {why}"))),
        Ok(meta) if !meta.is_file() => return package(Manifest::default(), Err("mod.toml must be a regular file".into())),
        Ok(_) => {}
    }
    let read = read_manifest(&file);
    if !is_valid_mod_id(id) {
        let name = read.ok().and_then(|raw| toml::from_str::<toml::Table>(&raw).ok())
            .as_ref().and_then(manifest_table_name);
        return package(Manifest { name, ..Manifest::default() }, Err(format!("invalid mod id '{id}'")));
    }
    let raw = match read {
        Ok(raw) => raw,
        Err(why) => return package(Manifest::default(), Err(format!("could not read mod.toml: {why}"))),
    };
    match Manifest::parse(&raw) {
        Err((name, why)) => package(Manifest { name, ..Manifest::default() }, Err(why)),
        Ok(manifest) => {
            let library = manifest.check_version().and_then(|()| validate_package_library(path, &manifest.library));
            package(manifest, library)
        }
    }
}

fn validate_package_library(dir: &Path, library: &str) -> std::result::Result<PathBuf, String> {
    if library.is_empty() {
        return Err("library field in mod.toml must not be empty".to_owned());
    }
    let rel = Path::new(library);
    let mut components = rel.components();
    let is_single_plain_name = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(name)), None) if name == OsStr::new(library)
    );
    if !is_single_plain_name || library.contains('\\') {
        return Err(format!(
            "library '{library}' must be a plain filename inside the package directory"
        ));
    }
    if rel.extension() != Some(OsStr::new("so")) {
        return Err(format!("library '{library}' must end with .so"));
    }

    let full = dir.join(rel);
    match full.symlink_metadata() {
        Ok(meta) if meta.is_file() => Ok(full),
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(format!("library '{library}' must not be a symlink"))
        }
        Ok(_) => Err(format!("library '{library}' is not a regular file")),
        Err(why) => Err(format!("library '{library}' not found: {why}")),
    }
}

fn resolve_dependencies(all: &mut [DiscoveredMod]) -> Vec<usize> {
    loop {
        let mut failed = Vec::new();
        for (index, item) in all.iter().enumerate().filter(|(_, item)| item.status == ModStatus::Active) {
            let reason = item.requires.iter().find_map(|req| {
                let status = all.binary_search_by(|d| d.id.cmp(req)).ok().map(|i| &all[i].status);
                match status {
                    _ if req == &item.id => Some(format!("mod '{}' depends on itself", item.id)),
                    Some(ModStatus::Active) => None,
                    Some(ModStatus::Disabled) => Some(format!("required dependency '{req}' is disabled")),
                    Some(ModStatus::Failed(_)) => Some(format!("required dependency '{req}' failed")),
                    None => Some(format!("missing required dependency '{req}'")),
                }
            });
            if let Some(reason) = reason { failed.push((index, reason)); }
        }
        if failed.is_empty() { break; }
        for (i, reason) in failed {
            all[i].status = ModStatus::Failed(reason);
        }
    }

    let mut remaining: Vec<_> = (0..all.len()).filter(|&i| all[i].status == ModStatus::Active).collect();
    let mut scheduled = HashSet::new();
    let mut order = Vec::with_capacity(remaining.len());
    while let Some(at) = remaining.iter().position(|&i| all[i].requires.iter().all(|id| scheduled.contains(id))) {
        let i = remaining.remove(at);
        scheduled.insert(&all[i].id);
        order.push(i);
    }
    if !remaining.is_empty() {
        let cycle = remaining.iter().map(|&i| all[i].id.as_str()).collect::<Vec<_>>().join(", ");
        for i in remaining {
            all[i].status = ModStatus::Failed(format!("dependency cycle involving {cycle}"));
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_package(root: &Path, id: &str, manifest: &str, lib_name: Option<&str>) -> PathBuf {
        let dir = root.join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mod.toml"), manifest).unwrap();
        if let Some(lib) = lib_name {
            fs::write(dir.join(lib), b"").unwrap();
        }
        dir
    }

    fn find_mod<'a>(plan: &'a PackagePlan, id: &str) -> &'a DiscoveredMod {
        plan.all
            .iter()
            .find(|m| m.id == id)
            .unwrap_or_else(|| panic!("expected mod '{id}' in plan"))
    }

    fn load_ids(plan: &PackagePlan) -> Vec<&str> {
        plan.load_order
            .iter()
            .map(|&idx| plan.all[idx].id.as_str())
            .collect()
    }

    #[test]
    fn a_mod_needing_a_newer_mod_interface_is_refused_with_its_name_kept() {
        let (major, minor) = (pengvin_mod::ABI_VERSION, pengvin_mod::ABI_MINOR);
        let cases = [
            ("unstated", String::new(), true),
            ("first_minor", format!("abi = '{major}.0'\n"), true),
            ("this_host", format!("abi = '{major}.{minor}'\n"), true),
            (
                "next_minor",
                format!("abi = '{major}.{}'\n", minor + 1),
                false,
            ),
            ("next_major", format!("abi = '{}.0'\n", major + 1), false),
            (
                "older_major",
                format!("abi = '{}.{minor}'\n", major - 1),
                false,
            ),
            ("no_minor", format!("abi = '{major}'\n"), false),
            ("three_parts", format!("abi = '{major}.{minor}.0'\n"), false),
            ("signed", format!("abi = '+{major}.{minor}'\n"), false),
            (
                "newer_with_its_own_fields",
                format!("abi = '{major}.{}'\nfuture_field = 1\n", minor + 1),
                false,
            ),
        ];
        let mut statuses = Vec::new();
        for (id, line, runs) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let manifest = format!("name = 'Abi Mod'\nlibrary = 'lib.so'\nenabled = true\n{line}");
            write_package(tmp.path(), id, &manifest, Some("lib.so"));
            let plan = discover(tmp.path());
            let entry = find_mod(&plan, id);
            assert_eq!(entry.name(), "Abi Mod", "{id}");
            if runs {
                assert_eq!(entry.status, ModStatus::Active, "{id}");
                assert_eq!(load_ids(&plan), vec![id], "{id}");
            } else {
                assert!(
                    matches!(entry.status, ModStatus::Failed(_)),
                    "{id}: {:?}",
                    entry.status
                );
                assert!(plan.load_order.is_empty(), "{id}");
                assert!(entry.library.is_none(), "{id}");
            }
            statuses.push((id, entry.status.clone()));
        }
        let status = |id: &str| statuses.iter().find(|(case, _)| *case == id).map(|(_, s)| s);
        assert_eq!(
            status("newer_with_its_own_fields"),
            status("next_minor"),
            "fields only a newer PengVIn knows must not hide that the mod needs one"
        );
    }
}

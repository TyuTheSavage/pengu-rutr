//! Community Mod Browser backend: fetches `catalog.json` from the `mods` branch (Radicle for
//! public installs, GitHub for developers), resolves dependency graphs, installs SHA-256-verified
//! third-party prebuilt releases (`.tar.gz`, `.zip`, or raw `.so` from public community hosts) or
//! builds native Linux `.so` mods from source, stages them into the active mods folder, and tracks
//! per-mod installed state.
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use object::read::{ReadCache, elf::ElfFile64};
use object::{Architecture, Object, ObjectKind, ObjectSymbol, SymbolKind};
use pengvin_core::paths;
use serde::{Deserialize, Serialize};

pub mod sources;

use sources::SourceLink;

pub const GTAHUB_REPOSITORY: &str = "pengvin-community/pengvin-community-mods";
const GTAHUB_BRANCH: &str = "main";
pub const RADICLE_RID: &str = "z2K8fticzSEZb5PF9YDFk2GHY3V3b";
const RADICLE_DELEGATE: &str = "z6MkkqggdCL9gzKmDcrEYVjT4NW5TbB8E6jmkrnW34sj9oih";
const RADICLE_SEED: &str = "https://seed.radicle.garden";
pub const MODS_BRANCH: &str = "mods";
const CATALOG_FILE: &str = "catalog.json";
const RECORD_FILE: &str = ".pengvin-browser.json";
/// Ownership marker written by `crate::mod_builds` for PengVIn's built-in mods.
const BUILTIN_MARK: &str = ".pengvin-build";
const BUILD_PROFILE: &str = "quick";
const MAX_ARCHIVE_BYTES: u64 = 256 << 20;
const MAX_ASSET_BYTES: u64 = 2 << 30;
/// Folder in the browser cache keeping each mod's downloaded asset archives, `<id>/<sha256>.<ext>`.
const ASSET_CACHE: &str = "assets";

/// Where the browser fetches the catalog and source-built mods from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind {
    Radicle,
    GitHub,
    GtaHub,
}

impl SourceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Radicle => "Radicle",
            Self::GitHub => "GitHub (dev)",
            Self::GtaHub => "GTAHub",
        }
    }
}

/// How an installation should acquire each mod in the resolved plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMode {
    /// Use a SHA-256-verified third-party prebuilt release when available, falling back to
    /// building from source for mods without a prebuilt package.
    PrebuiltPreferred,
    /// Compile locally from the `mods` branch source when available (falls back to prebuilt for
    /// third-party prebuilt-only dependencies).
    SourceOnly,
}

/// Recorded installation method in `.pengvin-browser.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InstallMethod {
    #[default]
    Source,
    Prebuilt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrebuiltFormat {
    TarGz,
    Zip,
    RawSo,
}

/// Optional third-party prebuilt Linux x86-64 release metadata in `catalog.json`.
///
/// Always downloaded over public unauthenticated HTTPS (never sends PengVIn dev credentials to
/// third-party hosts) and verified against `sha256` before extraction or installation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrebuiltRelease {
    /// Direct public HTTPS URL to a `.tar.gz`, `.tgz`, `.zip`, or raw `.so` release hosted by the
    /// mod author (e.g. third-party GitHub Releases, Codeberg, GitLab, or a community mirror).
    #[serde(default)]
    pub url: String,
    /// Optional public third-party GitHub repository (`owner/repo`), release `tag`, and `asset`
    /// filename. Resolves to `https://github.com/<repo>/releases/download/<tag>/<asset>`.
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub asset: String,
    /// Required 64-character SHA-256 hex digest verifying the downloaded file.
    pub sha256: String,
    /// Optional download size in bytes for UI display.
    #[serde(default)]
    pub size: u64,
}

impl PrebuiltRelease {
    /// Resolves the public HTTPS download URL for this third-party prebuilt release.
    pub fn download_url(&self) -> Result<String> {
        if !self.url.is_empty() {
            return Ok(self.url.clone());
        }
        ensure!(
            !self.repo.is_empty() && !self.tag.is_empty() && !self.asset.is_empty(),
            "prebuilt release has neither url nor repo/tag/asset"
        );
        Ok(format!(
            "https://github.com/{}/releases/download/{}/{}",
            self.repo, self.tag, self.asset
        ))
    }

    /// Short human-readable host/publisher label shown in the UI (e.g. `github.com/Author/Mod`).
    pub fn source_label(&self) -> String {
        if !self.repo.is_empty() {
            return format!("github.com/{}", self.repo);
        }
        let rest = self.url.strip_prefix("https://").unwrap_or(&self.url);
        let mut parts = rest.split('/');
        let host = parts.next().unwrap_or_default();
        if host.eq_ignore_ascii_case("github.com")
            && let (Some(owner), Some(repo)) = (parts.next(), parts.next())
            && !owner.is_empty()
            && !repo.is_empty()
        {
            return format!("github.com/{owner}/{repo}");
        }
        host.to_owned()
    }

    pub fn format_size(&self) -> String {
        if self.size == 0 {
            return String::new();
        }
        const KIB: f64 = 1024.0;
        const MIB: f64 = 1024.0 * 1024.0;
        let bytes = self.size as f64;
        if bytes >= MIB {
            format!("{:.1} MB", bytes / MIB)
        } else if bytes >= KIB {
            format!("{:.0} KB", bytes / KIB)
        } else {
            format!("{} B", self.size)
        }
    }

    fn format(&self) -> Result<PrebuiltFormat> {
        let name = if !self.asset.is_empty() {
            self.asset.as_str()
        } else {
            self.url.split('?').next().unwrap_or(&self.url)
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
            Ok(PrebuiltFormat::TarGz)
        } else if lower.ends_with(".zip") {
            Ok(PrebuiltFormat::Zip)
        } else if lower.ends_with(".so") {
            Ok(PrebuiltFormat::RawSo)
        } else {
            bail!("unsupported prebuilt package format {name:?} (expected .tar.gz, .tgz, .zip, or .so)");
        }
    }
}

/// Runtime files (sounds, animations, voice banks) a mod's author publishes in a release, which the
/// `mods` branch leaves out. The browser downloads them and places them in the installed package.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetPack {
    /// The `.zip` or `.tar.gz` holding the files, located and verified like a prebuilt release.
    #[serde(flatten)]
    pub archive: PrebuiltRelease,
    pub extract: Vec<AssetExtract>,
}

/// One file or folder taken out of an [`AssetPack`] archive.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetExtract {
    /// Path inside the archive.
    pub from: String,
    /// Path inside the installed package; folders merge with the ones the `mods` branch ships.
    pub to: String,
    /// With a non-zero `length`, only that many bytes of the `from` file, starting at `offset`.
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub length: u64,
}

/// Top-level `catalog.json` manifest published on the `mods` branch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Catalog {
    #[serde(default, alias = "schema")]
    pub schema_version: u32,
    #[serde(default)]
    pub branch: String,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub mods: Vec<CatalogMod>,
    /// Mods listed by a pinned `source` link to their own repository ([`CatalogMod::source`]).
    /// They are kept out of `mods` because a launcher from before source links refuses the whole
    /// catalog over an entry with neither `path` nor `prebuilt`, and ignores this list. [`Self::parse`]
    /// moves them into `mods`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub linked: Vec<CatalogMod>,
}

impl Catalog {
    pub fn parse(json: &str) -> Result<Self> {
        let mut catalog: Self = serde_json::from_str(json).context("invalid catalog.json")?;
        ensure!(
            catalog.schema_version >= 1,
            "unsupported catalog schema version {}",
            catalog.schema_version
        );
        for item in &catalog.mods {
            ensure!(
                item.source.is_empty(),
                "{} has a source link, so it belongs under \"linked\", where launchers from before source links leave it out",
                item.id
            );
        }
        for item in &catalog.linked {
            ensure!(!item.source.is_empty(), "{} is under \"linked\" without a source link", item.id);
        }
        let linked = std::mem::take(&mut catalog.linked);
        catalog.mods.extend(linked);
        let mut seen = HashSet::new();
        for item in &mut catalog.mods {
            ensure!(is_safe_segment(&item.id), "invalid mod id {:?}", item.id);
            ensure!(is_safe_segment(&item.library), "invalid library name {:?} for {}", item.library, item.id);
            ensure!(seen.insert(item.id.clone()), "duplicate mod id {:?}", item.id);
            item.source_link = None;
            if !item.source.is_empty() {
                let mut link = pinned_source(item)?;
                // The pinned commit stands for the source tree: a new pin is an update.
                link.git_ref.make_ascii_lowercase();
                item.source_tree = link.git_ref.clone();
                item.source_link = Some(link);
            }
            ensure!(
                item.has_source() || item.prebuilt.is_some(),
                "mod {} must provide a source path, a source link or a prebuilt release",
                item.id
            );
            if !item.path.is_empty() {
                ensure!(is_safe_relative(&item.path), "invalid mod path {:?} for {}", item.path, item.id);
            }
            for dep in &item.requires {
                ensure!(is_safe_segment(dep), "invalid dependency id {:?} in {}", dep, item.id);
            }
            if let Some(prebuilt) = &item.prebuilt {
                validate_prebuilt(&item.id, prebuilt)?;
            }
            validate_assets(item)?;
        }
        Ok(catalog)
    }

    /// The first entry with the mod id `id`: the built-in catalog's when it lists one.
    pub fn get(&self, id: &str) -> Option<&CatalogMod> {
        self.mods.iter().find(|item| item.id == id)
    }

    /// The entry whose [`CatalogMod::key`] is `key`.
    pub fn entry(&self, key: &str) -> Option<&CatalogMod> {
        self.mods.iter().find(|item| item.key() == key)
    }

    /// The entry `item` gets its dependency `id` from: the one its own source lists, else the first.
    pub fn dependency(&self, item: &CatalogMod, id: &str) -> Option<&CatalogMod> {
        self.mods
            .iter()
            .find(|dep| dep.id == id && dep.origin_key == item.origin_key)
            .or_else(|| self.get(id))
    }

    /// Populates each source-backed mod's `source_tree` from a map of `<path> -> <git tree OID>`.
    pub fn apply_source_trees(&mut self, trees: &HashMap<String, String>) {
        for item in &mut self.mods {
            if !item.path.is_empty()
                && let Some(oid) = trees.get(&item.path)
            {
                item.source_tree = oid.clone();
            }
        }
    }

    /// Sorted list of distinct categories prefixed with `"All"`.
    pub fn categories(&self) -> Vec<String> {
        let mut cats: Vec<String> = self
            .mods
            .iter()
            .map(|m| m.category.trim())
            .filter(|c| !c.is_empty())
            .map(str::to_owned)
            .collect();
        cats.sort();
        cats.dedup();
        let mut result = Vec::with_capacity(cats.len() + 1);
        result.push("All".to_owned());
        result.extend(cats);
        result
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogMod {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub version: String,
    /// When this version came out, as `2026-12-24` or a full RFC 3339 time. A mod whose code the catalog
    /// doesn't carry needs it to be dated: the others are dated by their folder ([`changed_folders`]).
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub description: String,
    pub library: String,
    /// Relative folder inside the `mods` branch for source builds. May be omitted for third-party
    /// community mods that only distribute a verified prebuilt release.
    #[serde(default)]
    pub path: String,
    /// For a mod the catalog lists without carrying its code, under [`Catalog::linked`]: a link to its folder in its own
    /// repository, pinned to a full commit, in any form the Sources panel takes, such as
    /// `https://github.com/<owner>/<repo>/tree/<commit>/<folder>`. Installs fetch that commit and
    /// build the folder like a `path` mod, so an update is a new pin. Takes no `path` or `workspace`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// `source` as [`Catalog::parse`] read it.
    #[serde(skip)]
    pub source_link: Option<SourceLink>,
    /// Per-mod git tree OID for `path` on the `mods` branch (populated when fetching the catalog);
    /// for a `source` link, its pinned commit.
    #[serde(default)]
    pub source_tree: String,
    #[serde(default)]
    pub workspace: bool,
    #[serde(default)]
    pub cxx: bool,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_hotkeys")]
    pub hotkeys: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub upstream: String,
    #[serde(default)]
    pub prebuilt: Option<PrebuiltRelease>,
    #[serde(default)]
    pub assets: Vec<AssetPack>,
    /// Index into `CatalogSnapshot::origins` of the source that lists this mod (0 = built-in).
    #[serde(skip)]
    pub origin: usize,
    /// [`SourceLink::key`] of the added source that lists it; empty for the built-in catalog.
    /// Matches [`InstalledRecord::origin`] when this mod was installed from the same source.
    #[serde(skip)]
    pub origin_key: String,
    /// The text of the mod's `icon.svg`, shown as its tile before it is installed. Optional: a
    /// tile without one shows the mod's initial.
    #[serde(default)]
    pub icon: String,
}

impl CatalogMod {
    /// Whether it can be built from source: a folder in its catalog's repository (`path`) or a
    /// pinned link to its own (`source`).
    pub fn has_source(&self) -> bool {
        !self.path.is_empty() || self.source_link.is_some()
    }

    /// Tells this entry apart from another source's entry for the same mod: see [`entry_key`].
    pub fn key(&self) -> String {
        entry_key(&self.origin_key, &self.id)
    }

    /// Whether installing `other` gives the same package, with the same dependencies, as installing
    /// this: the same mod, version, dependencies, source tree and build settings, prebuilt release,
    /// and asset archives with their extract rules. A source mod whose tree is unknown never is.
    fn same_build(&self, other: &Self) -> bool {
        let source = if self.has_source() || other.has_source() {
            !self.source_tree.is_empty()
                && self.source_tree == other.source_tree
                && self.path == other.path
                && self.source_link.as_ref().map(SourceLink::key) == other.source_link.as_ref().map(SourceLink::key)
                && self.workspace == other.workspace
                && self.cxx == other.cxx
        } else {
            true
        };
        let prebuilt = |item: &Self| item.prebuilt.as_ref().map(|p| p.sha256.to_ascii_lowercase());
        let assets = |item: &Self| -> Vec<(String, Vec<AssetExtract>)> {
            item.assets
                .iter()
                .map(|pack| (pack.archive.sha256.to_ascii_lowercase(), pack.extract.clone()))
                .collect()
        };
        self.id == other.id
            && self.version == other.version
            && self.library == other.library
            && self.requires == other.requires
            && source
            && prebuilt(self) == prebuilt(other)
            && assets(self) == assets(other)
    }

    fn asset_shas(&self) -> Vec<String> {
        self.assets.iter().map(|pack| pack.archive.sha256.to_ascii_lowercase()).collect()
    }
}

fn deserialize_hotkeys<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Hotkeys {
        Text(String),
        List(Vec<String>),
    }
    match Option::<Hotkeys>::deserialize(deserializer)? {
        None => Ok(String::new()),
        Some(Hotkeys::Text(s)) => Ok(s),
        Some(Hotkeys::List(list)) => Ok(list.join("  ·  ")),
    }
}

/// One source listed in a snapshot: the built-in catalog (index 0) or a source the user added.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    /// `None` for the built-in catalog.
    pub link: Option<SourceLink>,
    pub label: String,
    pub commit: String,
    /// The added source's checkout folder holding its `catalog.json` or `mod.toml`.
    pub root: Option<PathBuf>,
    pub single_mod: bool,
    /// How many of its mods are listed.
    pub listed: usize,
    /// Why it could not be read.
    pub problem: String,
}

/// A fetched catalog along with its source and commit SHA, merged with the user's added sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogSnapshot {
    pub source: SourceKind,
    pub commit: String,
    pub catalog: Catalog,
    /// Index 0 is the built-in catalog; the rest are added sources in the order they were added.
    pub origins: Vec<Origin>,
}

impl CatalogSnapshot {
    /// A snapshot holding only the built-in catalog.
    pub fn builtin(source: SourceKind, commit: String, catalog: Catalog) -> Self {
        let listed = catalog.mods.len();
        Self {
            source,
            commit: commit.clone(),
            catalog,
            origins: vec![Origin {
                link: None,
                label: builtin_label(source),
                commit,
                root: None,
                single_mod: false,
                listed,
                problem: String::new(),
            }],
        }
    }

    pub fn origin_of(&self, item: &CatalogMod) -> Option<&Origin> {
        self.origins.get(item.origin)
    }

    /// Appends an added source's mods. A mod an earlier source also lists gets its own entry, so
    /// another version of it can be installed from this source, unless it installs the same thing
    /// as an entry already listed: a catalog branch lists every mod, most of them unchanged.
    pub fn merge(&mut self, mut origin: Origin, catalog: Catalog) {
        let index = self.origins.len();
        let key = origin.link.as_ref().map(SourceLink::key).unwrap_or_default();
        for mut item in catalog.mods {
            if self.catalog.mods.iter().any(|listed| listed.same_build(&item)) {
                continue;
            }
            item.origin = index;
            item.origin_key.clone_from(&key);
            self.catalog.mods.push(item);
            origin.listed += 1;
        }
        self.origins.push(origin);
    }

    /// Records an added source that could not be read.
    pub fn add_failed(&mut self, link: SourceLink, problem: String) {
        self.origins.push(Origin {
            label: link.label(),
            link: Some(link),
            commit: String::new(),
            root: None,
            single_mod: false,
            listed: 0,
            problem,
        });
    }
}

fn builtin_label(source: SourceKind) -> String {
    match source {
        SourceKind::GitHub => "GitHub".to_owned(),
        SourceKind::Radicle => format!("PengVIn catalog · rad:{RADICLE_RID}"),
        SourceKind::GtaHub => format!("PengVIn catalog · {}/{GTAHUB_REPOSITORY}", sources::GTAHUB_HOST),
    }
}

/// Written into `<mods_root>/<id>/.pengvin-browser.json` so the browser can detect updates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledRecord {
    pub id: String,
    pub version: String,
    pub commit: String,
    /// Per-mod git tree OID at install time (for source-built mods).
    #[serde(default)]
    pub source_tree: String,
    pub source: SourceKind,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    pub method: InstallMethod,
    #[serde(default)]
    pub prebuilt_sha256: String,
    /// SHA-256 of each asset archive placed in the package, in catalog order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets_sha256: Vec<String>,
    /// The added source it came from ([`SourceLink::key`]); empty for the built-in catalog.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub origin: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModStatus {
    NotInstalled,
    Installed { version: String, managed: bool },
    /// Installed by the browser from another source than the one listing it now: it may only be
    /// removed, so no update or reinstall replaces it with this source's.
    OtherSource { version: String },
    UpdateAvailable { installed_version: String, latest_version: String },
}

impl ModStatus {
    pub fn is_installed(&self) -> bool {
        !matches!(self, Self::NotInstalled)
    }

    /// Installed by the browser, which may then update, reinstall or remove it.
    pub fn managed(&self) -> bool {
        match self {
            Self::NotInstalled | Self::OtherSource { .. } => false,
            Self::Installed { managed, .. } => *managed,
            Self::UpdateAvailable { .. } => true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentInfo {
    /// Its [`CatalogMod::key`].
    pub key: String,
    pub id: String,
    pub name: String,
    pub installed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallPlan {
    /// Mods that must be installed in order (missing/outdated dependencies first, target last).
    pub build_order: Vec<CatalogMod>,
    /// Dependencies that are not yet installed and will be added automatically.
    pub missing_deps: Vec<CatalogMod>,
    /// Every mod id (dependencies + target) that should be enabled once staging completes.
    pub enable_ids: Vec<String>,
    /// The catalog entry ([`CatalogMod::key`]) each of `enable_ids` resolved to, in the same order.
    pub enable_keys: Vec<String>,
}

fn is_safe_segment(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with('.')
        && !value.contains('/')
        && !value.contains('\\')
        && !value.contains("..")
        && !value.chars().any(char::is_control)
}

fn is_safe_relative(value: &str) -> bool {
    !value.is_empty() && value.split('/').all(is_safe_segment)
}

fn is_safe_repo(value: &str) -> bool {
    let mut parts = value.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some(owner), Some(repo), None) if is_safe_segment(owner) && is_safe_segment(repo)
    )
}

fn is_valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_commit_sha(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Reads the `source` link of a catalog entry. It must name a full commit, so the catalog decides
/// what each install builds, and it replaces the entry's `path` and `workspace`.
fn pinned_source(item: &CatalogMod) -> Result<SourceLink> {
    let link = SourceLink::parse(&item.source).with_context(|| format!("invalid source link for {}", item.id))?;
    ensure!(
        is_commit_sha(&link.git_ref),
        "the source link for {} must name a full commit (40 hex digits), not {:?}",
        item.id,
        link.git_ref
    );
    ensure!(
        item.path.is_empty() && !item.workspace,
        "{} has a source link, so it takes no path or workspace",
        item.id
    );
    Ok(link)
}

fn validate_prebuilt(id: &str, prebuilt: &PrebuiltRelease) -> Result<()> {
    ensure!(
        is_valid_sha256(&prebuilt.sha256),
        "invalid prebuilt sha256 {:?} for {id}",
        prebuilt.sha256
    );
    let has_url = !prebuilt.url.is_empty();
    let has_repo = !prebuilt.repo.is_empty() || !prebuilt.tag.is_empty() || !prebuilt.asset.is_empty();
    ensure!(has_url || has_repo, "prebuilt entry for {id} must specify url or repo/tag/asset");
    if has_url {
        ensure!(
            prebuilt.url.starts_with("https://")
                && !prebuilt.url.chars().any(|c| c.is_control() || c.is_whitespace()),
            "prebuilt url for {id} must be a valid https:// URL"
        );
    }
    if has_repo {
        ensure!(
            is_safe_repo(&prebuilt.repo)
                && is_safe_segment(&prebuilt.tag)
                && is_safe_segment(&prebuilt.asset),
            "invalid third-party release repo/tag/asset for {id}"
        );
    }
    let _ = prebuilt.format()?;
    Ok(())
}

fn validate_assets(item: &CatalogMod) -> Result<()> {
    for pack in &item.assets {
        validate_prebuilt(&item.id, &pack.archive)?;
        ensure!(
            pack.archive.format()? != PrebuiltFormat::RawSo,
            "asset archive for {} must be a .zip or .tar.gz",
            item.id
        );
        ensure!(!pack.extract.is_empty(), "asset archive for {} names no files", item.id);
        let mut moved = HashSet::new();
        let mut placed = HashSet::new();
        for rule in &pack.extract {
            ensure!(
                is_safe_relative(&rule.from) && is_safe_relative(&rule.to),
                "invalid asset path {:?} -> {:?} for {}",
                rule.from,
                rule.to,
                item.id
            );
            let top = rule.to.split('/').next().unwrap_or_default();
            ensure!(
                top != item.library && top != "mod.toml",
                "asset {:?} for {} would replace its library or manifest",
                rule.to,
                item.id
            );
            ensure!(rule.length > 0 || rule.offset == 0, "asset {:?} for {} has an offset but no length", rule.to, item.id);
            // A whole file or folder is moved out of the archive, so only one rule can take it.
            ensure!(
                rule.length > 0 || moved.insert(rule.from.as_str()),
                "asset {:?} for {} is taken by two rules",
                rule.from,
                item.id
            );
            ensure!(placed.insert(rule.to.as_str()), "two assets for {} go to {:?}", item.id, rule.to);
        }
    }
    Ok(())
}

pub fn read_record(mods_root: &Path, id: &str) -> Option<InstalledRecord> {
    if !is_safe_segment(id) {
        return None;
    }
    let text = fs::read_to_string(mods_root.join(id).join(RECORD_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}

/// Evaluates installed/update status of `item` in `mods_root`.
///
/// Source-built mods compare `version` and per-mod `source_tree` (so unrelated commits to other
/// mods on the `mods` branch never trigger false update alerts). Prebuilt mods compare `version`
/// and `prebuilt.sha256`. A mod installed from a different source than the one listing `item`
/// is reported as [`ModStatus::OtherSource`], so no update replaces it with the other source's.
pub fn status_of(item: &CatalogMod, mods_root: &Path) -> ModStatus {
    let folder = mods_root.join(&item.id);
    let lib_present = folder.join(&item.library).is_file() && folder.join("mod.toml").is_file();
    if !lib_present {
        return ModStatus::NotInstalled;
    }
    if let Some(record) = read_record(mods_root, &item.id) {
        if record.origin != item.origin_key {
            return ModStatus::OtherSource { version: record.version };
        }
        let version_changed = !item.version.is_empty() && record.version != item.version;
        let prebuilt_changed = record.method == InstallMethod::Prebuilt
            && item.prebuilt.as_ref().is_some_and(|p| {
                !record.prebuilt_sha256.is_empty()
                    && !record.prebuilt_sha256.eq_ignore_ascii_case(&p.sha256)
            });
        let source_tree_changed = record.method == InstallMethod::Source
            && !item.source_tree.is_empty()
            && !record.source_tree.is_empty()
            && record.source_tree != item.source_tree;
        let assets_changed = record.assets_sha256 != item.asset_shas();
        if version_changed || source_tree_changed || prebuilt_changed || assets_changed {
            return ModStatus::UpdateAvailable {
                installed_version: record.version,
                latest_version: item.version.clone(),
            };
        }
        return ModStatus::Installed { version: record.version, managed: true };
    }
    ModStatus::Installed { version: item.version.clone(), managed: false }
}

/// Scans `mods_root` once to build a cached status map for every entry in `catalog`, by
/// [`CatalogMod::key`].
pub fn scan_statuses(catalog: &Catalog, mods_root: &Path) -> HashMap<String, ModStatus> {
    catalog
        .mods
        .iter()
        .map(|item| (item.key(), status_of(item, mods_root)))
        .collect()
}

/// Separates an added source's key from the mod id in [`entry_key`]. A control character, so no
/// mod id ([`is_safe_segment`]) can hold it, whatever an added source's catalog names its mods.
const KEY_SEPARATOR: char = '\u{1f}';

/// The key of the catalog entry for mod `id` from the source `origin_key` ([`SourceLink::key`],
/// empty for the built-in catalog): the id itself for the built-in catalog, else both joined.
pub fn entry_key(origin_key: &str, id: &str) -> String {
    if origin_key.is_empty() { id.to_owned() } else { format!("{origin_key}{KEY_SEPARATOR}{id}") }
}

/// The mod id of the catalog entry `key` ([`entry_key`]).
pub fn key_id(key: &str) -> &str {
    key.rsplit_once(KEY_SEPARATOR).map_or(key, |(_, id)| id)
}

/// Resolves the topological install plan for the entry `target` ([`CatalogMod::key`]) using a
/// pre-scanned status map (zero disk I/O — safe to call on UI filtering/rendering). Each mod takes
/// its dependencies from its own source when that source lists them, else from the first that does.
pub fn resolve_install_plan_cached(
    catalog: &Catalog,
    target: &str,
    statuses: &HashMap<String, ModStatus>,
) -> Result<InstallPlan> {
    let target_item = catalog.entry(target).with_context(|| format!("Mod {target:?} is not in the catalog."))?;

    let mut visiting = Vec::new();
    let mut visited = HashSet::new();
    let mut ordered = Vec::new();

    fn visit<'a>(
        item: &'a CatalogMod,
        catalog: &'a Catalog,
        visiting: &mut Vec<&'a str>,
        visited: &mut HashSet<&'a str>,
        ordered: &mut Vec<&'a CatalogMod>,
    ) -> Result<()> {
        let id = item.id.as_str();
        if visited.contains(id) {
            return Ok(());
        }
        if visiting.contains(&id) {
            let mut chain: Vec<&str> = visiting.to_vec();
            chain.push(id);
            bail!("Circular mod dependency detected: {}", chain.join(" -> "));
        }
        visiting.push(id);
        for dep in &item.requires {
            let dep = catalog
                .dependency(item, dep)
                .with_context(|| format!("Missing required dependency {dep:?} in catalog."))?;
            visit(dep, catalog, visiting, visited, ordered)?;
        }
        visiting.pop();
        visited.insert(id);
        ordered.push(item);
        Ok(())
    }

    visit(target_item, catalog, &mut visiting, &mut visited, &mut ordered)?;

    let mut build_order = Vec::new();
    let mut missing_deps = Vec::new();
    let mut enable_ids = Vec::with_capacity(ordered.len());
    let mut enable_keys = Vec::with_capacity(ordered.len());

    for item in ordered {
        let key = item.key();
        enable_ids.push(item.id.clone());
        let is_target = key == target;
        let status = statuses.get(&key).unwrap_or(&ModStatus::NotInstalled);
        enable_keys.push(key);
        if is_target {
            build_order.push(item.clone());
        } else {
            match status {
                ModStatus::NotInstalled => {
                    missing_deps.push(item.clone());
                    build_order.push(item.clone());
                }
                ModStatus::UpdateAvailable { .. } => {
                    build_order.push(item.clone());
                }
                ModStatus::Installed { .. } | ModStatus::OtherSource { .. } => {}
            }
        }
    }

    Ok(InstallPlan { build_order, missing_deps, enable_ids, enable_keys })
}

/// Resolves the topological install plan for the entry `target` against `mods_root` (dependencies
/// first).
pub fn resolve_install_plan(
    catalog: &Catalog,
    target: &str,
    mods_root: &Path,
) -> Result<InstallPlan> {
    let statuses = scan_statuses(catalog, mods_root);
    resolve_install_plan_cached(catalog, target, &statuses)
}

/// Lists every mod that requires the mod of the entry `target`, once per mod id whichever sources
/// list it, using a pre-scanned status map. A mod is installed in one folder whatever source it
/// came from, so each dependent counts as installed when any entry of it is, and removing `target`
/// would break it. Its `key` is the entry from `target`'s source when that source lists it.
pub fn dependents_of_cached(
    catalog: &Catalog,
    target: &str,
    statuses: &HashMap<String, ModStatus>,
) -> Vec<DependentInfo> {
    let id = key_id(target);
    let source = catalog.entry(target).map(|item| item.origin_key.as_str()).unwrap_or_default();
    let mut found: Vec<DependentInfo> = Vec::new();
    for item in catalog.mods.iter().filter(|item| item.requires.iter().any(|dep| dep == id)) {
        let installed = statuses.get(&item.key()).is_some_and(ModStatus::is_installed);
        match found.iter_mut().find(|info| info.id == item.id) {
            Some(info) => {
                info.installed |= installed;
                if item.origin_key == source {
                    info.key = item.key();
                    info.name.clone_from(&item.name);
                }
            }
            None => found.push(DependentInfo {
                key: item.key(),
                id: item.id.clone(),
                name: item.name.clone(),
                installed,
            }),
        }
    }
    found
}

pub fn fetch_catalog(source: SourceKind) -> Result<CatalogSnapshot> {
    match source {
        SourceKind::GitHub => bail!("GitHub has no built-in catalog."),
        SourceKind::Radicle => fetch_catalog_radicle(),
        SourceKind::GtaHub => fetch_catalog_gtahub(),
    }
}

/// Fetches the added sources in `links` into their checkouts under `cache`, one result per link.
///
/// They are fetched under the build lock, so an install never builds from a checkout being fetched;
/// checkouts of sources not in `links` are deleted under it when `prune` is set, which callers do
/// only when every line of the sources file was read. With nothing to fetch or delete, the lock
/// (and a running build) is not waited on. Setting `cancel` stops the fetches, so a newer load does
/// not wait on the lock behind a seed that never answers.
fn fetch_added(
    cache: &Path,
    links: &[SourceLink],
    prune: bool,
    cancel: &AtomicBool,
) -> Vec<Result<sources::FetchedSource>> {
    if links.is_empty() && !(prune && sources::has_stale_checkouts(cache, links)) {
        return Vec::new();
    }
    let failed = |why: String| links.iter().map(|_| Err(anyhow::anyhow!("{why}"))).collect();
    let _lock = match BuildLock::acquire(cache) {
        Ok(lock) => lock,
        Err(why) => return failed(format!("{why:#}")),
    };
    if cancel.load(Ordering::Relaxed) {
        return failed("stopped".to_owned());
    }
    if prune {
        sources::prune_checkouts(cache, links);
    }
    let token = links
        .iter()
        .any(SourceLink::is_github)
        .then(github_token)
        .flatten()
        .is_some();
    std::thread::scope(|inner| {
        let jobs: Vec<_> = links
            .iter()
            .map(|link| inner.spawn(move || sources::fetch(cache, link, token, cancel)))
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap_or_else(|_| Err(anyhow::anyhow!("fetch panicked"))))
            .collect()
    })
}

/// Fetches the built-in catalog from `source` and every added source in `links`, merged into one
/// snapshot. A source that cannot be read is recorded with its problem instead of failing the rest.
/// See [`fetch_added`] for `prune` and `cancel`.
pub fn fetch_all(source: SourceKind, links: &[SourceLink], prune: bool, cancel: &AtomicBool) -> CatalogSnapshot {
    let cache = browser_cache_dir();
    std::thread::scope(|scope| {
        let builtin = scope.spawn(|| fetch_catalog(source));
        let added = scope.spawn(|| fetch_added(&cache, links, prune, cancel));

        let mut snapshot = match builtin.join() {
            Ok(Ok(snapshot)) => snapshot,
            Ok(Err(why)) => {
                let mut empty = CatalogSnapshot::builtin(
                    source,
                    String::new(),
                    Catalog { schema_version: 1, ..Catalog::default() },
                );
                empty.origins[0].problem = explain(&why);
                empty
            }
            Err(_) => {
                let mut empty = CatalogSnapshot::builtin(source, String::new(), Catalog::default());
                empty.origins[0].problem = "catalog fetch panicked".into();
                empty
            }
        };
        let fetched = added.join().unwrap_or_default();
        for (link, result) in links.iter().zip(fetched) {
            match result {
                Ok(found) => snapshot.merge(
                    Origin {
                        label: link.label(),
                        link: Some(link.clone()),
                        commit: found.commit,
                        root: Some(found.root),
                        single_mod: found.contents == sources::Contents::SingleMod,
                        listed: 0,
                        problem: String::new(),
                    },
                    found.catalog,
                ),
                Err(why) => snapshot.add_failed(link.clone(), format!("{why:#}")),
            }
        }
        snapshot
    })
}

fn github_token() -> Option<String> {
    let output = Command::new("gh")
        .args(["auth", "token"])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let token = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (output.status.success() && !token.is_empty()).then_some(token)
}

/// A catalog request that never got an answer: no network, or a server that is down.
#[derive(Debug)]
pub struct Unreachable;

impl std::fmt::Display for Unreachable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Can't reach the mod catalog: check your internet connection.")
    }
}

impl std::error::Error for Unreachable {}

/// Progress update emitted while syncing, downloading, building, or installing a mod.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InstallProgress {
    pub stage: String,
    pub detail: String,
    pub fraction: Option<f32>,
}

impl InstallProgress {
    pub fn stage(stage: impl Into<String>) -> Self {
        Self { stage: stage.into(), detail: String::new(), fraction: None }
    }

    pub fn with_detail(stage: impl Into<String>, detail: impl Into<String>, fraction: Option<f32>) -> Self {
        Self { stage: stage.into(), detail: detail.into(), fraction }
    }
}

/// Marker error returned when the user cancels a mod browser install or update.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Cancelled.")
    }
}

impl std::error::Error for Cancelled {}

/// Whether `why` (or any source in its anyhow chain) is a [`Cancelled`] error.
pub fn is_cancelled(why: &anyhow::Error) -> bool {
    why.chain().any(|cause| cause.is::<Cancelled>())
}

/// Whether curl's exit `code` means it got no answer: a name it could not resolve, a connection it
/// could not make or that dropped, or its time running out.
fn unanswered(code: Option<i32>) -> bool {
    matches!(code, Some(5 | 6 | 7 | 28 | 35 | 52 | 56))
}

/// What a failed catalog fetch says on the page: that the catalog is out of reach, without the
/// request that found it out, else the whole error.
pub fn explain(why: &anyhow::Error) -> String {
    why.chain().find_map(|cause| cause.downcast_ref::<Unreachable>()).map_or_else(|| format!("{why:#}"), ToString::to_string)
}

fn curl_get(url: &str, accept: &str, bearer: Option<&str>) -> Result<(u16, String)> {
    let mut curl = Command::new("curl");
    curl.args([
        "-q",
        "--silent",
        "--show-error",
        "--location",
        "--proto",
        "=https",
        // Offline, a connection fails at once or not at all: give up on it long before the request's own limit.
        "--connect-timeout",
        "8",
        "--max-time",
        "20",
        "--write-out",
        "\n%{http_code}",
        "--header",
        accept,
        "--user-agent",
        "PengVIn",
        "--header",
        "@-",
        url,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = curl.spawn().context("curl is required to fetch the mod catalog")?;
    if let Some(mut stdin) = child.stdin.take() {
        if let Some(token) = bearer {
            let _ = writeln!(stdin, "Authorization: Bearer {token}");
        }
        if url.starts_with("https://api.github.com/") {
            let _ = writeln!(stdin, "X-GitHub-Api-Version: 2022-11-28");
        }
    }
    let output = child.wait_with_output().context("curl failed")?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if unanswered(output.status.code()) {
            return Err(anyhow::Error::new(Unreachable).context(err));
        }
        bail!("{}", if err.is_empty() { format!("curl {}", output.status) } else { err });
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let (body, code) = text.rsplit_once('\n').unwrap_or(("", &text));
    let status: u16 = code.trim().parse().unwrap_or(0);
    Ok((status, body.to_owned()))
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= MIB {
        format!("{:.1} MB", value / MIB)
    } else if value >= KIB {
        format!("{:.0} KB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_download_progress(downloaded: u64, total: u64, bytes_per_sec: f64) -> (String, Option<f32>) {
    let size_part = if total > 0 {
        format!("{} / {}", format_bytes(downloaded), format_bytes(total))
    } else {
        format_bytes(downloaded)
    };
    let detail = if bytes_per_sec >= 1.0 {
        format!("{size_part} · {}/s", format_bytes(bytes_per_sec as u64))
    } else {
        size_part
    };
    let fraction = (total > 0).then(|| (downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32);
    (detail, fraction)
}

/// Public unauthenticated HTTPS download for third-party releases. Never sends dev tokens. Gives up
/// on a transfer that stays under 10 KB/s for a minute rather than on a total time, so large asset
/// archives finish on slow connections.
fn curl_download_public(
    url: &str,
    dest: &Path,
    max_bytes: u64,
    expected_size: u64,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(String, Option<f32>),
) -> Result<()> {
    ensure!(url.starts_with("https://"), "download URL must use HTTPS");
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    let stderr = tempfile::tempfile().context("creating a temporary file")?;
    let mut cmd = Command::new("curl");
    cmd.args([
        "-q",
        "-fsSL",
        "--proto",
        "=https",
        "--connect-timeout",
        "15",
        "--speed-limit",
        "10240",
        "--speed-time",
        "60",
        "--max-filesize",
        &max_bytes.to_string(),
        "--user-agent",
        "PengVIn",
        "-o",
    ])
    .arg(dest)
    .arg(url)
    .process_group(0)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(stderr.try_clone().context("curl")?);
    let parent_pid = std::process::id();
    // SAFETY: `pre_exec` runs between `fork` and `exec` and calls only async-signal-safe libc
    // syscalls (`prctl`, `getppid`, `raise`).
    unsafe {
        cmd.pre_exec(move || {
            let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            if libc::getppid() as u32 != parent_pid {
                libc::raise(libc::SIGTERM);
            }
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .context("curl is required to download prebuilt mods")?;
    let mut watchdog = i32::try_from(child.id()).ok().map(sources::GroupWatchdog::start);

    let mut last_sample = Instant::now();
    let mut last_bytes = fs::metadata(dest).map_or(0, |m| m.len());
    let mut last_emit = Instant::now();
    let mut speed = 0.0_f64;

    let status = loop {
        if let Some(status) = child.try_wait().context("curl")? {
            break status;
        }
        if cancel.load(Ordering::Relaxed) {
            sources::stop_group(&mut child);
            if let Some(w) = watchdog.as_mut() {
                w.finish();
            }
            let _ = fs::remove_file(dest);
            return Err(anyhow::Error::new(Cancelled));
        }
        if last_emit.elapsed() >= Duration::from_millis(250) {
            let now = Instant::now();
            let dt = now.saturating_duration_since(last_sample).as_secs_f64();
            let downloaded = fs::metadata(dest).map_or(0, |m| m.len());
            if dt >= 0.25 {
                let delta = downloaded.saturating_sub(last_bytes) as f64;
                let instant_speed = delta / dt;
                speed = if speed <= 0.0 {
                    instant_speed
                } else {
                    speed * 0.6 + instant_speed * 0.4
                };
                last_sample = now;
                last_bytes = downloaded;
            }
            if downloaded > 0 {
                let (detail, fraction) = format_download_progress(downloaded, expected_size, speed);
                on_progress(detail, fraction);
            }
            last_emit = now;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if let Some(w) = watchdog.as_mut() {
        w.finish();
    }
    if !status.success() {
        let _ = fs::remove_file(dest);
        let mut text = String::new();
        let mut stderr = stderr;
        let _ = io::Seek::rewind(&mut stderr);
        let _ = stderr.take(64 << 10).read_to_string(&mut text);
        let err = text.trim();
        bail!(
            "download failed: {}",
            if err.is_empty() { format!("curl {status}") } else { err.to_owned() }
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct GitHubTree {
    #[serde(default)]
    tree: Vec<GitHubTreeEntry>,
}

#[derive(Deserialize)]
struct GitHubTreeEntry {
    path: String,
    sha: String,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct GtaHubBranch {
    commit: GtaHubCommit,
}

#[derive(Deserialize)]
struct GtaHubCommit {
    id: String,
}

#[derive(Deserialize)]
struct GtaHubEntry {
    path: String,
    last_commit_when: Option<String>,
}

fn gtahub_api() -> String {
    format!("https://{}/api/v1/repos/{GTAHUB_REPOSITORY}", sources::GTAHUB_HOST)
}

/// When each folder of the built-in catalog's repository last changed as of `commit`, by its path, in
/// seconds since 1970. The forge walks its history to answer, which takes longer than the catalog
/// itself, so the catalog is shown without waiting for this.
pub fn changed_folders(commit: &str) -> Result<HashMap<String, u64>> {
    let (status, body) = curl_get(&format!("{}/contents?ref={commit}", gtahub_api()), "Accept: application/json", None)
        .context("GTAHub folder dates")?;
    ensure!(status == 200, "GTAHub returned HTTP {status} for the folder dates.");
    let entries: Vec<GtaHubEntry> = serde_json::from_str(&body).context("unexpected GTAHub contents response")?;
    Ok(entries.into_iter().filter_map(|entry| Some((entry.path, moment(&entry.last_commit_when?)?))).collect())
}

/// The seconds since 1970 of a date (its midnight, UTC) or an RFC 3339 time; `None` for anything else.
pub fn moment(text: &str) -> Option<u64> {
    let parsed: toml::value::Datetime = text.trim().parse().ok()?;
    let date = parsed.date?;
    // Years counted from March, so a leap day is a year's last.
    let (year, month) = (i64::from(date.year), i64::from(date.month));
    let (year, month) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
    let days = year * 365 + year / 4 - year / 100 + year / 400 + (month * 153 + 2) / 5 + i64::from(date.day) - 719_469;
    let clock = parsed.time.map_or(0, |time| {
        i64::from(time.hour) * 3600 + i64::from(time.minute) * 60 + i64::from(time.second.unwrap_or(0))
    });
    let ahead = match parsed.offset {
        Some(toml::value::Offset::Custom { minutes }) => i64::from(minutes) * 60,
        _ => 0,
    };
    u64::try_from(days * 86_400 + clock - ahead).ok()
}

fn fetch_catalog_gtahub() -> Result<CatalogSnapshot> {
    let api = gtahub_api();
    let (status, body) = curl_get(&format!("{api}/branches/{GTAHUB_BRANCH}"), "Accept: application/json", None)
        .context("GTAHub mod catalog")?;
    match status {
        200 => {}
        404 => bail!("Branch `{GTAHUB_BRANCH}` was not found on GTAHub ({GTAHUB_REPOSITORY})."),
        code => bail!("GTAHub returned HTTP {code} for branch `{GTAHUB_BRANCH}`."),
    }
    let commit = serde_json::from_str::<GtaHubBranch>(&body)
        .context("unexpected GTAHub branch response")?
        .commit
        .id;

    let (status, body) = curl_get(&format!("{api}/raw/{CATALOG_FILE}?ref={commit}"), "Accept: application/json", None)
        .context("GTAHub catalog.json")?;
    match status {
        200 => {}
        404 => bail!("{CATALOG_FILE} was not found on GTAHub branch `{GTAHUB_BRANCH}`."),
        code => bail!("GTAHub returned HTTP {code} for {CATALOG_FILE}."),
    }
    let mut catalog = Catalog::parse(&body)?;
    // Forgejo answers the tree request in GitHub's format.
    if let Ok((200, body)) = curl_get(&format!("{api}/git/trees/{commit}"), "Accept: application/json", None)
        && let Ok(tree) = serde_json::from_str::<GitHubTree>(&body)
    {
        let trees: HashMap<_, _> = tree.tree.into_iter().filter(|e| e.kind == "tree").map(|e| (e.path, e.sha)).collect();
        catalog.apply_source_trees(&trees);
    }
    Ok(CatalogSnapshot::builtin(SourceKind::GtaHub, commit, catalog))
}

#[derive(Deserialize)]
struct RadicleRemote {
    #[serde(default)]
    heads: HashMap<String, String>,
    #[serde(default)]
    refs: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RadicleTree {
    #[serde(default)]
    entries: Vec<RadicleTreeEntry>,
}

#[derive(Deserialize)]
struct RadicleTreeEntry {
    path: String,
    oid: String,
    kind: String,
}

fn radicle_home() -> PathBuf {
    std::env::var_os("RAD_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::home().join(".radicle"))
}

fn radicle_cli() -> PathBuf {
    let mut folders = vec![radicle_home().join("bin")];
    folders.extend(std::env::split_paths(&crate::mod_builds::search_path()));
    let holds = |folder: &PathBuf, program: &str| folder.is_absolute() && folder.join(program).is_file();
    folders
        .iter()
        .find(|folder| holds(folder, "rad") && holds(folder, "git-remote-rad"))
        .or_else(|| folders.iter().find(|folder| holds(folder, "rad")))
        .map_or_else(|| PathBuf::from("rad"), |folder| folder.join("rad"))
}

fn local_radicle_store() -> Option<PathBuf> {
    let store = radicle_home().join("storage").join(RADICLE_RID);
    store.is_dir().then_some(store)
}

fn parse_git_ls_tree(output: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in output.lines() {
        let Some((meta, path)) = line.split_once('\t') else { continue };
        let mut parts = meta.split_whitespace();
        let (_mode, kind, oid) = (parts.next(), parts.next(), parts.next());
        if kind == Some("tree")
            && let Some(oid) = oid
        {
            map.insert(path.to_owned(), oid.to_owned());
        }
    }
    map
}

fn fetch_radicle_seed_trees(commit: &str) -> HashMap<String, String> {
    let url = format!("{RADICLE_SEED}/api/v1/repos/rad:{RADICLE_RID}/tree/{commit}/");
    let Ok((200, body)) = curl_get(&url, "Accept: application/json", None) else {
        return HashMap::new();
    };
    let Ok(parsed) = serde_json::from_str::<RadicleTree>(&body) else {
        return HashMap::new();
    };
    parsed
        .entries
        .into_iter()
        .filter(|e| e.kind == "tree")
        .map(|e| (e.path, e.oid))
        .collect()
}

fn fetch_catalog_radicle_local(store: &Path) -> Option<CatalogSnapshot> {
    // Best-effort sync when `rad` is installed; ignore errors if offline or daemon is stopped.
    let _ = Command::new("timeout")
        .args(["-k", "2", "15"])
        .arg(radicle_cli())
        .args(["sync", "--fetch", &format!("rad:{RADICLE_RID}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let delegate_ref = format!("refs/namespaces/{RADICLE_DELEGATE}/refs/heads/{MODS_BRANCH}");
    let commit = git_output(store, &["rev-parse", "--verify", &delegate_ref])
        .or_else(|_| git_output(store, &["rev-parse", "--verify", &format!("refs/heads/{MODS_BRANCH}")]))
        .ok()?;
    let commit = commit.trim().to_owned();
    if commit.len() != 40 {
        return None;
    }
    let body = git_output(store, &["show", &format!("{commit}:{CATALOG_FILE}")]).ok()?;
    let mut catalog = Catalog::parse(&body).ok()?;
    if let Ok(ls) = git_output(store, &["ls-tree", &commit]) {
        catalog.apply_source_trees(&parse_git_ls_tree(&ls));
    }
    Some(CatalogSnapshot::builtin(SourceKind::Radicle, commit, catalog))
}

fn fetch_catalog_radicle() -> Result<CatalogSnapshot> {
    if let Some(store) = local_radicle_store()
        && let Some(snapshot) = fetch_catalog_radicle_local(&store)
    {
        return Ok(snapshot);
    }

    let remote_url = format!("{RADICLE_SEED}/api/v1/repos/rad:{RADICLE_RID}/remotes/{RADICLE_DELEGATE}");
    let (status, body) = curl_get(&remote_url, "Accept: application/json", None)
        .context("Radicle seed unreachable")?;
    if status != 200 {
        bail!("Radicle seed returned HTTP {status} for rad:{RADICLE_RID}.");
    }
    let remote: RadicleRemote = serde_json::from_str(&body)
        .context("unexpected response from Radicle seed")?;
    let commit = remote
        .heads
        .get(MODS_BRANCH)
        .or_else(|| remote.refs.get(&format!("refs/heads/{MODS_BRANCH}")))
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Branch `{MODS_BRANCH}` is not yet published on Radicle (rad:{RADICLE_RID})."
            )
        })?;

    let raw_url = format!("{RADICLE_SEED}/raw/rad:{RADICLE_RID}/{commit}/{CATALOG_FILE}");
    let (status, body) = curl_get(&raw_url, "Accept: application/json", None)
        .context("Radicle catalog.json")?;
    match status {
        200 => {}
        404 => bail!("{CATALOG_FILE} was not found on Radicle branch `{MODS_BRANCH}`."),
        code => bail!("Radicle seed returned HTTP {code} for {CATALOG_FILE}."),
    }
    let mut catalog = Catalog::parse(&body)?;
    let trees = fetch_radicle_seed_trees(&commit);
    catalog.apply_source_trees(&trees);
    Ok(CatalogSnapshot::builtin(SourceKind::Radicle, commit, catalog))
}

fn browser_cache_dir() -> PathBuf {
    paths::cache_home().join("mod-browser")
}

/// Configures `origin` in `checkout` to point at `url` (required for promisor partial clones).
fn ensure_origin_remote(checkout: &Path, url: &str) -> Result<()> {
    match git_output(checkout, &["remote", "get-url", "origin"]) {
        Ok(current) if current.trim() == url => Ok(()),
        Ok(_) => git_run(checkout, &["remote", "set-url", "origin", url], false),
        Err(_) => git_run(checkout, &["remote", "add", "origin", url], false),
    }
}

/// Normalizes and validates `dirs` for cone sparse-checkout, deduplicating entries already
/// covered by a parent directory in the set (e.g. `sdk/pengvin-mod` when `sdk` is included).
fn normalize_sparse_dirs(dirs: &[String]) -> Result<Vec<String>> {
    let mut selected: Vec<String> = Vec::new();
    for raw in dirs {
        let dir = raw.trim_start_matches("./").trim_matches('/');
        if dir.is_empty() || dir == "." {
            continue;
        }
        ensure!(
            is_safe_relative(dir) && !dir.chars().any(|c| matches!(c, '*' | '?' | '[' | ']' | '\n' | '\r')),
            "invalid sparse-checkout directory {dir:?}"
        );
        if !selected.iter().any(|existing| existing == dir) {
            selected.push(dir.to_owned());
        }
    }
    selected.sort();
    // Drop paths already covered by an ancestor in `selected` (e.g. `sdk/pengvin-mod` under `sdk`).
    let mut minimal: Vec<String> = Vec::with_capacity(selected.len());
    for dir in selected {
        if !minimal.iter().any(|parent| dir.starts_with(&format!("{parent}/"))) {
            minimal.push(dir);
        }
    }
    Ok(minimal)
}

/// Whether every normalized directory in `needed` is covered by `covered` (exact match or ancestor).
fn dirs_covered_by(covered: &[String], needed: &[String]) -> bool {
    needed.iter().all(|need| {
        covered
            .iter()
            .any(|have| have == need || need.starts_with(&format!("{have}/")))
    })
}

/// Validates and normalizes `dirs` into cone-mode `.git/info/sparse-checkout` rules and enables
/// sparse checkout in `checkout` without touching the working tree yet (avoiding double-fetching
/// blobs from an older `HEAD` before `checkout FETCH_HEAD`). Returns the minimal normalized set.
fn write_sparse_cone(checkout: &Path, dirs: &[String]) -> Result<Vec<String>> {
    let selected = normalize_sparse_dirs(dirs)?;

    let selected_set: HashSet<&str> = selected.iter().map(String::as_str).collect();
    let mut ancestors: Vec<String> = Vec::new();
    for dir in &selected {
        let parts: Vec<&str> = dir.split('/').collect();
        for depth in 1..parts.len() {
            let prefix = parts[..depth].join("/");
            if !selected_set.contains(prefix.as_str()) && !ancestors.contains(&prefix) {
                ancestors.push(prefix);
            }
        }
    }
    ancestors.sort();

    let mut rules = String::from("/*\n!/*/\n");
    for prefix in &ancestors {
        rules.push('/');
        rules.push_str(prefix);
        rules.push_str("/\n!/");
        rules.push_str(prefix);
        rules.push_str("/*/\n");
    }
    for dir in &selected {
        rules.push('/');
        rules.push_str(dir);
        rules.push_str("/\n");
    }

    git_run(checkout, &["config", "core.sparseCheckout", "true"], false)?;
    git_run(checkout, &["config", "core.sparseCheckoutCone", "true"], false)?;
    let info = checkout.join(".git").join("info");
    fs::create_dir_all(&info).with_context(|| info.display().to_string())?;
    let sparse_file = info.join("sparse-checkout");
    fs::write(&sparse_file, rules).with_context(|| sparse_file.display().to_string())?;
    Ok(selected)
}

/// Clears sparse-checkout, partial-clone configuration, and (when sparse checkout was enabled)
/// skip-worktree index entries so a subsequent full checkout populates the whole working tree
/// locally without contacting a prior promisor remote or needlessly resetting mtimes on a normal
/// full sync.
fn disable_sparse_checkout(checkout: &Path) {
    let sparse_file = checkout.join(".git").join("info").join("sparse-checkout");
    let was_sparse = sparse_file.exists()
        || git_output(checkout, &["config", "--bool", "--get", "core.sparseCheckout"])
            .is_ok_and(|out| out.trim() == "true");
    for key in [
        "core.sparseCheckout",
        "core.sparseCheckoutCone",
        "remote.origin.promisor",
        "remote.origin.partialclonefilter",
    ] {
        let _ = git_run(checkout, &["config", "--unset-all", key], false);
    }
    let _ = fs::remove_file(&sparse_file);
    if was_sparse {
        let _ = git_run(checkout, &["read-tree", "--empty"], false);
    }
}

/// Reads `[workspace].members` from `checkout/Cargo.toml` so workspace builds also check out any
/// workspace member directories beyond `sdk`, `vise-bridge`, and the target mod.
fn workspace_member_dirs(checkout: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(checkout.join("Cargo.toml")) else {
        return Vec::new();
    };
    let Ok(doc) = toml::from_str::<toml::Value>(&text) else {
        return Vec::new();
    };
    let Some(members) = doc
        .get("workspace")
        .and_then(|ws| ws.get("members"))
        .and_then(toml::Value::as_array)
    else {
        return Vec::new();
    };
    members
        .iter()
        .filter_map(toml::Value::as_str)
        .map(|s| s.trim_start_matches("./").trim_matches('/'))
        .filter(|s| {
            !s.is_empty()
                && *s != "."
                && is_safe_relative(s)
                && !s.chars().any(|c| matches!(c, '*' | '?' | '[' | ']'))
        })
        .map(str::to_owned)
        .collect()
}

/// Directories to include in a cone sparse-checkout for building built-in source mods at `paths`.
/// Returns `None` when a full checkout is requested (`paths` empty or includes `.`).
fn sparse_dirs_for_plan(paths: &[String], workspace: bool) -> Option<Vec<String>> {
    if paths.is_empty() || paths.iter().any(|p| p.is_empty() || p == ".") {
        return None;
    }
    let mut dirs = vec!["sdk".to_owned(), "vise-bridge".to_owned()];
    if workspace {
        dirs.push("vise".to_owned());
    }
    for path in paths {
        let trimmed = path.trim_start_matches("./").trim_matches('/');
        if !trimmed.is_empty() && !dirs.iter().any(|d| d == trimmed) {
            dirs.push(trimmed.to_owned());
        }
    }
    Some(dirs)
}

/// Syncs `refspec` from `url` into `checkout` using a blobless shallow fetch (`--filter=blob:none`)
/// and cone sparse-checkout for `dirs`, so updating a single mod only downloads the blobs it needs.
#[allow(clippy::too_many_arguments)]
fn sync_sparse_from(
    checkout: &Path,
    url: &str,
    refspec: &str,
    expected_commit: &str,
    dirs: &[String],
    workspace: bool,
    allow_file: bool,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(String, Option<f32>),
) -> Result<String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    let guard_flag = if allow_file {
        "protocol.file.allow=always"
    } else {
        "http.followRedirects=false"
    };
    let bounded_checkout = |target: &str, on_progress: &mut dyn FnMut(String, Option<f32>)| {
        sources::fetch_streamed(
            checkout,
            &["-c", guard_flag, "checkout", "--progress", "--force", "--detach", target],
            false,
            cancel,
            on_progress,
        )
    };
    let complete = || {
        git_output(checkout, &sources::guarded(&["ls-files", "--deleted"])).is_ok_and(|missing| missing.is_empty())
    };
    let ensure_workspace_members =
        |current_dirs: &[String], on_progress: &mut dyn FnMut(String, Option<f32>)| -> Result<Vec<String>> {
            if !workspace {
                return Ok(current_dirs.to_vec());
            }
            let extra: Vec<String> = workspace_member_dirs(checkout)
                .into_iter()
                .filter(|m| !current_dirs.iter().any(|d| d == m || m.starts_with(&format!("{d}/"))))
                .collect();
            if extra.is_empty() {
                return Ok(current_dirs.to_vec());
            }
            let mut all = current_dirs.to_vec();
            all.extend(extra);
            let written = write_sparse_cone(checkout, &all)?;
            bounded_checkout("HEAD", on_progress)?;
            Ok(written)
        };

    let attempt = |on_progress: &mut dyn FnMut(String, Option<f32>)| -> Result<String> {
        let wanted = normalize_sparse_dirs(dirs)?;
        let had_index_lock = checkout.join(".git").join("index.lock").exists();
        if checkout.join(".git").exists() {
            sources::clear_interrupted_git(checkout);
            if !had_index_lock
                && !expected_commit.is_empty()
                && sources::is_valid_checkout(checkout)
                && let Some(marker) = sources::read_sync_marker(checkout)
                && marker.commit == expected_commit
                && let Ok(head) = git_output(checkout, &["rev-parse", "HEAD"])
                && head.trim() == expected_commit
            {
                let mut needed = wanted.clone();
                if workspace {
                    needed.extend(workspace_member_dirs(checkout));
                    needed = normalize_sparse_dirs(&needed)?;
                }
                match marker.dirs {
                    None if complete() => return Ok(expected_commit.to_owned()),
                    Some(ref covered) if dirs_covered_by(covered, &needed) && complete() => {
                        return Ok(expected_commit.to_owned());
                    }
                    _ => {
                        // Same commit: widen the cone to another mod directory, or restore missing files.
                        sources::clear_sync_marker(checkout);
                        ensure_origin_remote(checkout, url)?;
                        let written = write_sparse_cone(checkout, &needed)?;
                        bounded_checkout("HEAD", on_progress)?;
                        let final_dirs = ensure_workspace_members(&written, on_progress)?;
                        git_run(checkout, &sources::guarded(&["clean", "-q", "-ffdx"]), false)?;
                        sources::write_sync_marker(checkout, expected_commit, Some(final_dirs))?;
                        return Ok(expected_commit.to_owned());
                    }
                }
            }
        }

        sources::prepare_checkout(checkout)?;
        sources::clear_sync_marker(checkout);
        ensure_origin_remote(checkout, url)?;
        sources::fetch_streamed(
            checkout,
            &[
                "-c",
                guard_flag,
                "fetch",
                "--progress",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-tags",
                "origin",
                refspec,
            ],
            false,
            cancel,
            on_progress,
        )?;
        let written = write_sparse_cone(checkout, &wanted)?;
        bounded_checkout("FETCH_HEAD", on_progress)?;
        // Where the commit adds a file to a directory new to the cone, git leaves out unchanged
        // files after it and still succeeds. A second checkout restores them.
        if !complete() {
            bounded_checkout("HEAD", on_progress)?;
        }
        let final_dirs = ensure_workspace_members(&written, on_progress)?;
        git_run(checkout, &sources::guarded(&["clean", "-q", "-ffdx"]), false)?;
        let head = git_output(checkout, &["rev-parse", "HEAD"])?.trim().to_owned();
        sources::write_sync_marker(checkout, &head, Some(final_dirs))?;
        Ok(head)
    };

    match attempt(on_progress) {
        Ok(head) => Ok(head),
        Err(why) if !cancel.load(Ordering::Relaxed) && sources::looks_like_local_corruption(&why) => {
            let _ = fs::remove_dir_all(checkout);
            attempt(on_progress)
        }
        Err(why) => Err(why),
    }
}

/// Syncs `source` branch `mods` into `checkout` and checks out `FETCH_HEAD`. When `sparse_dirs` is
/// provided for GTAHub, uses a blobless partial fetch and cone sparse-checkout so only the needed
/// mod directories are downloaded.
fn sync_source(
    source: SourceKind,
    checkout: &Path,
    expected_commit: &str,
    sparse_dirs: Option<&[String]>,
    workspace: bool,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(String, Option<f32>),
) -> Result<String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    if source == SourceKind::GtaHub
        && let Some(dirs) = sparse_dirs
    {
        let url = format!("https://{}/{GTAHUB_REPOSITORY}.git", sources::GTAHUB_HOST);
        let refspec = format!("refs/heads/{GTAHUB_BRANCH}");
        return sync_sparse_from(
            checkout,
            &url,
            &refspec,
            expected_commit,
            dirs,
            workspace,
            false,
            cancel,
            on_progress,
        )
        .context("fetching mods from GTAHub");
    }

    let attempt = |on_progress: &mut dyn FnMut(String, Option<f32>)| -> Result<String> {
        let had_index_lock = checkout.join(".git").join("index.lock").exists();
        if checkout.join(".git").exists() {
            sources::clear_interrupted_git(checkout);
            if !had_index_lock
                && !expected_commit.is_empty()
                && sources::is_valid_checkout(checkout)
                && let Some(marker) = sources::read_sync_marker(checkout)
                && marker.commit == expected_commit
                && marker.dirs.is_none()
                && let Ok(head) = git_output(checkout, &["rev-parse", "HEAD"])
                && head.trim() == expected_commit
            {
                return Ok(expected_commit.to_owned());
            }
        }

        sources::prepare_checkout(checkout)?;
        sources::clear_sync_marker(checkout);

        match source {
            SourceKind::GtaHub => {
                let url = format!("https://{}/{GTAHUB_REPOSITORY}.git", sources::GTAHUB_HOST);
                sources::fetch_streamed(
                    checkout,
                    &[
                        "-c",
                        "http.followRedirects=false",
                        "fetch",
                        "--progress",
                        "--depth",
                        "1",
                        "--no-tags",
                        "--",
                        &url,
                        &format!("refs/heads/{GTAHUB_BRANCH}"),
                    ],
                    false,
                    cancel,
                    on_progress,
                )
                .context("fetching mods from GTAHub")?;
            }
            SourceKind::GitHub => bail!("GitHub has no built-in catalog."),
            SourceKind::Radicle => {
                let delegate_ref = format!("refs/namespaces/{RADICLE_DELEGATE}/refs/heads/{MODS_BRANCH}");
                let branch_ref = format!("refs/heads/{MODS_BRANCH}");
                let mut local_ok = false;
                if let Some(store) = local_radicle_store() {
                    let store_str = store.to_string_lossy().into_owned();
                    let fetch_local =
                        |refspec: &str, on_progress: &mut dyn FnMut(String, Option<f32>)| {
                            sources::fetch_streamed(
                                checkout,
                                &[
                                    "-c",
                                    "protocol.file.allow=always",
                                    "fetch",
                                    "--progress",
                                    "--depth",
                                    "1",
                                    "--no-tags",
                                    "--",
                                    &store_str,
                                    refspec,
                                ],
                                false,
                                cancel,
                                on_progress,
                            )
                        };
                    let res = fetch_local(&delegate_ref, on_progress).or_else(|err| {
                        if is_cancelled(&err) || cancel.load(Ordering::Relaxed) {
                            return Err(anyhow::Error::new(Cancelled));
                        }
                        fetch_local(&branch_ref, on_progress)
                    });
                    match res {
                        Ok(()) => local_ok = true,
                        Err(err) if is_cancelled(&err) => return Err(err),
                        Err(_) => {}
                    }
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err(anyhow::Error::new(Cancelled));
                }
                if !local_ok {
                    let seed_git = format!("{RADICLE_SEED}/{RADICLE_RID}.git");
                    let fetch_seed =
                        |refspec: &str, on_progress: &mut dyn FnMut(String, Option<f32>)| {
                            sources::fetch_streamed(
                                checkout,
                                &[
                                    "-c",
                                    "http.followRedirects=false",
                                    "fetch",
                                    "--progress",
                                    "--depth",
                                    "1",
                                    "--no-tags",
                                    "--",
                                    &seed_git,
                                    refspec,
                                ],
                                false,
                                cancel,
                                on_progress,
                            )
                        };
                    fetch_seed(&delegate_ref, on_progress)
                        .or_else(|err| {
                            if is_cancelled(&err) || cancel.load(Ordering::Relaxed) {
                                return Err(anyhow::Error::new(Cancelled));
                            }
                            fetch_seed(&branch_ref, on_progress)
                        })
                        .context("fetching mods branch from Radicle")?;
                }
            }
        }

        disable_sparse_checkout(checkout);
        git_run(checkout, &sources::guarded(&["checkout", "-q", "--force", "--detach", "FETCH_HEAD"]), false)?;
        git_run(checkout, &sources::guarded(&["clean", "-q", "-ffdx"]), false)?;
        let head = git_output(checkout, &["rev-parse", "HEAD"])?.trim().to_owned();
        sources::write_sync_marker(checkout, &head, None)?;
        Ok(head)
    };

    match attempt(on_progress) {
        Ok(head) => Ok(head),
        Err(why) if !cancel.load(Ordering::Relaxed) && sources::looks_like_local_corruption(&why) => {
            let _ = fs::remove_dir_all(checkout);
            attempt(on_progress)
        }
        Err(why) => Err(why),
    }
}

fn resolve_source_tree(repo: &Path, root: &Path, item: &CatalogMod) -> String {
    if !item.path.is_empty()
        && let Some(tree) = sources::tree_oid(repo, root, &item.path)
    {
        return tree;
    }
    item.source_tree.clone()
}

fn search_path() -> OsString {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    let cargo_bin = paths::home().join(".cargo/bin");
    if !dirs.contains(&cargo_bin) {
        dirs.push(cargo_bin);
    }
    std::env::join_paths(dirs).unwrap_or_default()
}

fn on_path(tool: &str, path: &OsString) -> bool {
    if tool.contains('/') {
        return Path::new(tool).is_file();
    }
    std::env::split_paths(path).any(|dir| dir.join(tool).is_file())
}

/// The Rust version PengVIn is built with, which its installer sets up without making it Rustup's default.
fn rust_channel() -> Result<String> {
    let toolchain: toml::Table = toml::from_str(include_str!("../../../rust-toolchain.toml"))?;
    toolchain["toolchain"]["channel"]
        .as_str()
        .map(str::to_owned)
        .context("missing Rust toolchain")
}

/// Whether the source or the user's environment picks the toolchain Rustup runs in `checkout`.
fn picks_toolchain(checkout: &Path) -> bool {
    std::env::var_os("RUSTUP_TOOLCHAIN").is_some()
        || ["rust-toolchain.toml", "rust-toolchain"]
            .iter()
            .any(|name| checkout.join(name).is_file())
}

#[derive(Deserialize)]
struct CargoMessage {
    #[serde(default)]
    reason: String,
    #[serde(default)]
    target: Option<CargoTarget>,
    #[serde(default)]
    filenames: Vec<String>,
}

#[derive(Deserialize)]
struct CargoTarget {
    #[serde(default)]
    name: String,
    #[serde(default)]
    crate_types: Vec<String>,
}

/// Extracts the `.so` output path from `cargo build --message-format=json-render-diagnostics`
/// stdout so builds still locate the `cdylib` even if its Cargo output name differs from `library`.
fn parse_cargo_cdylib_artifact(stdout: &str, expected_library: &str) -> Option<PathBuf> {
    let mut fallback: Option<PathBuf> = None;
    for line in stdout.lines() {
        let Ok(msg) = serde_json::from_str::<CargoMessage>(line) else { continue };
        if msg.reason != "compiler-artifact" {
            continue;
        }
        let is_cdylib = msg
            .target
            .as_ref()
            .is_some_and(|t| t.crate_types.iter().any(|k| k == "cdylib"));
        if !is_cdylib {
            continue;
        }
        for file in msg.filenames {
            let path = PathBuf::from(&file);
            if path.file_name().and_then(|n| n.to_str()) == Some(expected_library) {
                return Some(path);
            }
            if path.extension().and_then(|e| e.to_str()) == Some("so") {
                fallback = Some(path);
            }
        }
    }
    fallback
}

/// `quick` is defined by the `mods` branch workspace; other repositories only have the standard
/// profiles, so mods from added sources build with `release`.
fn build_mod_artifact(
    checkout: &Path,
    target_dir: &Path,
    item: &CatalogMod,
    profile: &str,
    log: &Path,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(String, Option<f32>),
) -> Result<PathBuf> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    ensure!(item.has_source(), "{} does not include source code in the mods branch", item.name);
    let path = search_path();
    ensure!(
        on_path("cargo", &path),
        "Building {} needs Rust: install Rustup (https://rustup.rs), then try again.",
        item.name
    );
    if item.cxx {
        let cxx = std::env::var("CXX").ok();
        let cxx = cxx.as_deref().and_then(|v| v.split_whitespace().next()).unwrap_or("c++");
        ensure!(
            on_path(cxx, &path),
            "{} needs a C++ compiler: install GCC's (g++), then try again.",
            item.name
        );
    }

    let manifest = if item.workspace {
        checkout.join("Cargo.toml")
    } else {
        checkout.join(&item.path).join("Cargo.toml")
    };
    ensure!(manifest.is_file(), "{} source manifest missing at {}", item.name, manifest.display());
    let has_lockfile = manifest
        .parent()
        .is_some_and(|dir| dir.join("Cargo.lock").is_file());

    let log_file = File::create(log).with_context(|| log.display().to_string())?;
    let mut cargo = Command::new("cargo");
    cargo
        .current_dir(checkout)
        .env("PATH", &path)
        .args(["build", "--profile", profile, "--message-format=json-render-diagnostics"]);
    if !picks_toolchain(checkout) {
        cargo.env("RUSTUP_TOOLCHAIN", rust_channel()?);
    }
    if has_lockfile {
        cargo.arg("--locked");
    }
    cargo
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(target_dir);
    if item.workspace {
        cargo.args(["-p", &item.id]);
    }
    let parent_pid = std::process::id();
    // SAFETY: `pre_exec` runs between `fork` and `exec` and calls only async-signal-safe libc
    // syscalls (`prctl`, `getppid`, `raise`).
    unsafe {
        cargo.pre_exec(move || {
            let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            if libc::getppid() as u32 != parent_pid {
                libc::raise(libc::SIGTERM);
            }
            Ok(())
        });
    }
    let mut child = cargo
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(log_file)
        .spawn()
        .context("cargo")?;
    let mut watchdog = i32::try_from(child.id()).ok().map(sources::GroupWatchdog::start);

    let stdout_pipe = child.stdout.take().context("cargo stdout")?;
    let (tx, rx) = mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout_pipe).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    let started = Instant::now();
    let mut last_event = started;
    let mut last_emit: Option<Instant> = None;
    let mut compiled = 0usize;
    let mut pending_detail: Option<String> = None;
    let mut stdout = String::new();
    let emit_interval = Duration::from_millis(150);

    let status = loop {
        while let Ok(line) = rx.try_recv() {
            if let Ok(msg) = serde_json::from_str::<CargoMessage>(&line)
                && msg.reason == "compiler-artifact"
            {
                compiled += 1;
                last_event = Instant::now();
                let crate_name = msg
                    .target
                    .as_ref()
                    .map(|t| t.name.as_str())
                    .filter(|n| !n.is_empty())
                    .unwrap_or("crate");
                let detail = format!("Compiled {crate_name} ({compiled})…");
                if last_emit.is_none_or(|t| t.elapsed() >= emit_interval) {
                    last_emit = Some(Instant::now());
                    pending_detail = None;
                    on_progress(detail, None);
                } else {
                    pending_detail = Some(detail);
                }
            }
            stdout.push_str(&line);
            stdout.push('\n');
        }
        if let Some(detail) = pending_detail.take() {
            if last_emit.is_none_or(|t| t.elapsed() >= emit_interval) {
                last_emit = Some(Instant::now());
                on_progress(detail, None);
            } else {
                pending_detail = Some(detail);
            }
        } else if last_event.elapsed() >= Duration::from_secs(5)
            && last_emit.is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            let secs = started.elapsed().as_secs();
            let detail = format!("Compiling… ({:02}:{:02})", secs / 60, secs % 60);
            last_emit = Some(Instant::now());
            on_progress(detail, None);
        }
        if let Some(status) = child.try_wait().context("cargo")? {
            break status;
        }
        if cancel.load(Ordering::Relaxed) {
            sources::stop_group(&mut child);
            if let Some(w) = watchdog.as_mut() {
                w.finish();
            }
            let _ = reader.join();
            return Err(anyhow::Error::new(Cancelled));
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if let Some(w) = watchdog.as_mut() {
        w.finish();
    }
    let _ = reader.join();
    while let Ok(line) = rx.try_recv() {
        stdout.push_str(&line);
        stdout.push('\n');
    }

    if !status.success() {
        let why = crate::mod_builds::build_error(log).unwrap_or_else(|| format!("cargo {status}"));
        bail!("{} did not build: {why}. Build log: {}", item.name, log.display());
    }

    let discovered = parse_cargo_cdylib_artifact(&stdout, &item.library);
    let expected = target_dir.join(profile).join(&item.library);
    let artifact = discovered
        .filter(|p| p.is_file())
        .or_else(|| expected.is_file().then_some(expected))
        .ok_or_else(|| anyhow::anyhow!("cargo did not produce a .so library for {}", item.name))?;
    Ok(artifact)
}

/// Ensures `mods_root/<id>` is not owned by `mod_builds` (`.pengvin-build`), was neither put there
/// by hand (no install record) nor installed from a different source than the one listing `item`,
/// and no loose `.so` file in `mods_root` would collide and load the same mod twice.
fn check_install_ownership(mods_root: &Path, item: &CatalogMod) -> Result<()> {
    let dest = mods_root.join(&item.id);
    if let Ok(meta) = fs::symlink_metadata(&dest) {
        ensure!(
            !meta.file_type().is_symlink(),
            "{} is a symlink and will not be overwritten by the Mod Browser.",
            dest.display()
        );
        if dest.join(BUILTIN_MARK).is_file() {
            bail!(
                "{} is managed by PengVIn's built-in mods and cannot be overwritten by the Mod Browser.",
                item.name
            );
        }
        ensure!(
            dest.join(RECORD_FILE).is_file(),
            "{} is already in the mods folder, not installed from Browse: remove its folder to install it here.",
            item.name
        );
        if let Some(record) = read_record(mods_root, &item.id)
            && record.origin != item.origin_key
        {
            let from = |key: &str| {
                if key.is_empty() { "PengVIn's catalog".to_owned() } else { key.to_owned() }
            };
            bail!(
                "{} is installed from {}, not {}. Remove it first to install this one.",
                item.name,
                from(&record.origin),
                from(&item.origin_key)
            );
        }
    }
    let disabled_lib = format!("{}.disabled", item.library);
    for loose in [item.library.as_str(), disabled_lib.as_str()] {
        let candidate = mods_root.join(loose);
        if fs::symlink_metadata(&candidate).is_ok() {
            bail!(
                "A loose mod file ({loose}) already exists in the mods folder. Remove it before installing {} from the browser.",
                item.name
            );
        }
    }
    Ok(())
}

/// Validates that `path` is a genuine Linux x86-64 ELF shared object exporting a PengVIn entry point.
fn verify_elf_mod(path: &Path) -> Result<()> {
    let file = File::open(path).with_context(|| path.display().to_string())?;
    let info = file.metadata()?;
    ensure!(info.is_file() && info.len() <= MAX_ARCHIVE_BYTES, "invalid mod library size");
    let bytes = ReadCache::new(file);
    let elf = ElfFile64::<object::LittleEndian, _>::parse(&bytes)
        .context("prebuilt library is not a valid Linux x86-64 ELF shared object")?;
    ensure!(
        elf.architecture() == Architecture::X86_64 && elf.kind() == ObjectKind::Dynamic,
        "prebuilt library must be a Linux x86-64 shared object"
    );
    let has_entry = elf
        .dynamic_symbols()
        .filter(|sym| sym.is_definition() && sym.is_global() && sym.kind() == SymbolKind::Text)
        .filter_map(|sym| sym.name().ok())
        .any(|name| {
            matches!(
                name,
                "pengvin_mod_entry" | "pengvin_mod_v2" | "pengvin_mod_v1" | "villain_wear_addon_v1"
            )
        });
    ensure!(has_entry, "prebuilt library does not export a PengVIn mod entry point");
    Ok(())
}

fn ensure_no_symlinks_or_specials(dir: &Path) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).with_context(|| path.display().to_string())?;
        if meta.file_type().is_symlink() {
            bail!("prebuilt archive contains disallowed symlink {}", path.display());
        } else if meta.is_dir() {
            ensure_no_symlinks_or_specials(&path)?;
        } else if !meta.is_file() {
            bail!("prebuilt archive contains disallowed file type {}", path.display());
        }
    }
    Ok(())
}

fn validate_entry_paths(listing: &str) -> Result<()> {
    let mut count = 0usize;
    for raw in listing.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        ensure!(!line.chars().any(char::is_control), "prebuilt archive contains invalid path");
        let path = Path::new(line);
        ensure!(!path.is_absolute(), "prebuilt archive contains absolute path {line:?}");
        for comp in path.components() {
            match comp {
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    bail!("prebuilt archive contains unsafe path {line:?}");
                }
                Component::CurDir | Component::Normal(_) => {}
            }
        }
        count += 1;
    }
    ensure!(count > 0, "prebuilt archive is empty");
    Ok(())
}

/// Validates `tar -tvzf` verbose listing BEFORE extraction: only regular files (`-`) and
/// directories (`d`) are allowed — symlinks (`l`), hardlinks (`h`), and special files are rejected.
fn validate_tar_verbose_listing(verbose: &str) -> Result<()> {
    let mut count = 0usize;
    for raw in verbose.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let kind = line.as_bytes()[0] as char;
        match kind {
            '-' | 'd' => {}
            'l' => bail!("prebuilt archive contains disallowed symlink entry"),
            'h' => bail!("prebuilt archive contains disallowed hardlink entry"),
            other => bail!("prebuilt archive contains disallowed entry type '{other}'"),
        }
        count += 1;
    }
    ensure!(count > 0, "prebuilt archive is empty");
    Ok(())
}

/// Validates `unzip -Z` listing BEFORE extraction: rejects Unix symlinks (`l...`) and special
/// file types before `unzip` writes anything to disk.
fn validate_zip_verbose_listing(verbose: &str) -> Result<()> {
    for raw in verbose.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with("Archive:")
            || line.starts_with("Zip file size:")
            || line.ends_with("uncompressed")
            || line.contains("files, ")
            || line.contains("file, ")
        {
            continue;
        }
        if let Some(mode) = line.split_whitespace().next()
            && mode.len() == 10
        {
            match mode.as_bytes()[0] as char {
                'l' => bail!("prebuilt .zip archive contains disallowed symlink entry"),
                'c' | 'b' | 'p' | 's' => {
                    bail!("prebuilt .zip archive contains disallowed special file entry")
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn extract_tar_gz(archive: &Path, extracted: &Path, name: &str) -> Result<()> {
    let list = Command::new("tar")
        .args(["-tzf"])
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("tar is required to inspect prebuilt mod archives")?;
    if !list.status.success() {
        let err = String::from_utf8_lossy(&list.stderr).trim().to_owned();
        bail!("invalid prebuilt archive for {name}: {err}");
    }
    validate_entry_paths(&String::from_utf8_lossy(&list.stdout))?;

    let verbose = Command::new("tar")
        .args(["-tvzf"])
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("tar is required to inspect prebuilt mod archive types")?;
    if !verbose.status.success() {
        let err = String::from_utf8_lossy(&verbose.stderr).trim().to_owned();
        bail!("invalid prebuilt archive for {name}: {err}");
    }
    validate_tar_verbose_listing(&String::from_utf8_lossy(&verbose.stdout))?;

    let out = Command::new("tar")
        .args(["-xzf"])
        .arg(archive)
        .args(["--no-same-owner", "--no-same-permissions", "-C"])
        .arg(extracted)
        .stdin(Stdio::null())
        .output()
        .context("tar extraction")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        bail!("failed to extract {name} prebuilt archive: {err}");
    }
    Ok(())
}

fn extract_zip(archive: &Path, extracted: &Path, name: &str) -> Result<()> {
    let list = Command::new("unzip")
        .args(["-Z1"])
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("unzip is required to extract .zip prebuilt mods")?;
    if !list.status.success() {
        let err = String::from_utf8_lossy(&list.stderr).trim().to_owned();
        bail!("invalid .zip archive for {name}: {err}");
    }
    validate_entry_paths(&String::from_utf8_lossy(&list.stdout))?;

    let verbose = Command::new("unzip")
        .args(["-Z"])
        .arg(archive)
        .stdin(Stdio::null())
        .output()
        .context("unzip is required to inspect .zip entry types")?;
    if !verbose.status.success() {
        let err = String::from_utf8_lossy(&verbose.stderr).trim().to_owned();
        bail!("invalid .zip archive for {name}: {err}");
    }
    validate_zip_verbose_listing(&String::from_utf8_lossy(&verbose.stdout))?;

    let out = Command::new("unzip")
        .args(["-q", "-o"])
        .arg(archive)
        .args(["-d"])
        .arg(extracted)
        .stdin(Stdio::null())
        .output()
        .context("unzip extraction")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        bail!("failed to extract {name} .zip archive: {err}");
    }
    Ok(())
}

/// Generates a minimal `mod.toml` when a third-party release ships a raw `.so` without a manifest.
fn synthesize_manifest(item: &CatalogMod) -> Result<String> {
    let mut table = toml::map::Map::new();
    table.insert("name".into(), toml::Value::String(item.name.clone()));
    if !item.version.is_empty() {
        table.insert("version".into(), toml::Value::String(item.version.clone()));
    }
    if !item.author.is_empty() {
        table.insert("author".into(), toml::Value::String(item.author.clone()));
    }
    if !item.summary.is_empty() {
        table.insert("description".into(), toml::Value::String(item.summary.clone()));
    }
    table.insert("library".into(), toml::Value::String(item.library.clone()));
    table.insert("enabled".into(), toml::Value::Boolean(true));
    if !item.requires.is_empty() {
        table.insert(
            "requires".into(),
            toml::Value::Array(item.requires.iter().cloned().map(toml::Value::String).collect()),
        );
    }
    toml::to_string_pretty(&toml::Value::Table(table)).context("serializing mod.toml")
}

/// Verifies SHA-256, extracts (`.tar.gz`/`.zip`) or wraps (raw `.so`), validates the ELF library,
/// and atomically stages a third-party prebuilt release into `mods_root/<id>`, merging in the
/// folder [`fetch_assets`] laid out.
pub(crate) fn install_prebuilt_file(
    downloaded: &Path,
    item: &CatalogMod,
    prebuilt: &PrebuiltRelease,
    mods_root: &Path,
    from: Provenance<'_>,
    assets: Option<&Path>,
) -> Result<()> {
    ensure!(is_safe_segment(&item.id), "invalid mod id {:?}", item.id);
    ensure!(is_safe_segment(&item.library), "invalid library {:?}", item.library);
    validate_prebuilt(&item.id, prebuilt)?;
    check_install_ownership(mods_root, item)?;
    let format = prebuilt.format()?;

    let actual_sha = crate::setup::tool::sha256_of(downloaded)
        .with_context(|| format!("hashing {}", downloaded.display()))?;
    ensure!(
        actual_sha.eq_ignore_ascii_case(&prebuilt.sha256),
        "SHA-256 mismatch for {} prebuilt release (expected {}, got {actual_sha})",
        item.name,
        prebuilt.sha256
    );

    fs::create_dir_all(mods_root).with_context(|| mods_root.display().to_string())?;
    let staging = mods_root.join(format!(".{}.staging", item.id));
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).with_context(|| staging.display().to_string())?;

    let stage_result = (|| -> Result<()> {
        match format {
            PrebuiltFormat::RawSo => {
                verify_elf_mod(downloaded)?;
                fs::copy(downloaded, staging.join(&item.library))
                    .with_context(|| downloaded.display().to_string())?;
                fs::write(staging.join("mod.toml"), synthesize_manifest(item)?)?;
            }
            PrebuiltFormat::TarGz | PrebuiltFormat::Zip => {
                let work = tempfile::tempdir_in(mods_root)
                    .with_context(|| mods_root.display().to_string())?;
                let extracted = work.path().join("extracted");
                fs::create_dir(&extracted).context("creating extraction directory")?;
                match format {
                    PrebuiltFormat::TarGz => extract_tar_gz(downloaded, &extracted, &item.name)?,
                    PrebuiltFormat::Zip => extract_zip(downloaded, &extracted, &item.name)?,
                    PrebuiltFormat::RawSo => unreachable!(),
                }
                ensure_no_symlinks_or_specials(&extracted)?;

                let pkg_root = find_extracted_root(&extracted, item)?;
                verify_elf_mod(&pkg_root.join(&item.library))?;

                for entry in fs::read_dir(&pkg_root).with_context(|| pkg_root.display().to_string())? {
                    let entry = entry?;
                    let name = entry.file_name();
                    let Some(name_str) = name.to_str() else { continue };
                    if name_str.starts_with('.') {
                        continue;
                    }
                    copy_tree(&entry.path(), &staging.join(&name))?;
                }
                if !staging.join("mod.toml").is_file() {
                    fs::write(staging.join("mod.toml"), synthesize_manifest(item)?)?;
                }
            }
        }
        if let Some(assets) = assets {
            merge_move(assets, &staging)?;
        }

        let record = InstalledRecord {
            id: item.id.clone(),
            version: item.version.clone(),
            commit: from.commit.to_owned(),
            source_tree: String::new(),
            source: from.source,
            requires: item.requires.clone(),
            method: InstallMethod::Prebuilt,
            prebuilt_sha256: prebuilt.sha256.to_ascii_lowercase(),
            assets_sha256: item.asset_shas(),
            origin: from.origin.to_owned(),
        };
        fs::write(staging.join(RECORD_FILE), serde_json::to_string_pretty(&record)?)?;
        Ok(())
    })();

    if let Err(error) = stage_result {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }

    swap_staged_dir(&staging, mods_root, &item.id)
}

fn find_extracted_root(extracted: &Path, item: &CatalogMod) -> Result<PathBuf> {
    if extracted.join(&item.library).is_file() {
        return Ok(extracted.to_path_buf());
    }
    let named = extracted.join(&item.id);
    if named.join(&item.library).is_file() {
        return Ok(named);
    }
    // Single top-level wrapper folder (common in GitHub Release zips/tarballs).
    let mut dirs = fs::read_dir(extracted)?
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()));
    if let (Some(only), None) = (dirs.next(), dirs.next())
        && only.path().join(&item.library).is_file()
    {
        return Ok(only.path());
    }
    bail!(
        "prebuilt archive for {} does not contain {}",
        item.name,
        item.library
    )
}

/// Returns true for source/build entries that should NOT be copied into the runtime mod package.
/// Preserves `README.md` so the Installed tab can render the mod's documentation.
pub(crate) fn skip_runtime_entry(name: &str) -> bool {
    if name.eq_ignore_ascii_case("readme.md") {
        return false;
    }
    name.starts_with('.')
        || name.ends_with(".md")
        || matches!(
            name,
            "src"
                | "port"
                | "upstream"
                | "third_party"
                | "target"
                | "compat"
                | "crates"
                | "tests"
                | "Cargo.toml"
                | "Cargo.lock"
                | "build.rs"
                | "mod.toml"
        )
}

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(src).with_context(|| src.display().to_string())?;
    if meta.is_dir() {
        fs::create_dir_all(dst).with_context(|| dst.display().to_string())?;
        for entry in fs::read_dir(src).with_context(|| src.display().to_string())? {
            let entry = entry?;
            copy_tree(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else if meta.is_file() {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).with_context(|| parent.display().to_string())?;
        }
        fs::copy(src, dst).with_context(|| format!("{} -> {}", src.display(), dst.display()))?;
    }
    Ok(())
}

/// Moves `src` to `dst`, merging into folders already there and replacing files; copies when the
/// two are on different filesystems.
fn merge_move(src: &Path, dst: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(src).with_context(|| src.display().to_string())?;
    if meta.is_dir() && fs::symlink_metadata(dst).is_ok_and(|d| d.is_dir()) {
        for entry in fs::read_dir(src).with_context(|| src.display().to_string())? {
            let entry = entry?;
            merge_move(&entry.path(), &dst.join(entry.file_name()))?;
        }
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).with_context(|| parent.display().to_string())?;
    }
    if fs::rename(src, dst).is_err() {
        copy_tree(src, dst)?;
    }
    Ok(())
}

/// Downloads each of `item`'s asset archives, or takes it from the cache when an earlier install
/// kept it, and lays out the files it names in a new folder as they go into the package. Archives
/// the catalog no longer lists for `item` are deleted from the cache.
fn fetch_assets(
    item: &CatalogMod,
    cache: &Path,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(InstallProgress),
    (step, total): (usize, usize),
) -> Result<Option<tempfile::TempDir>> {
    if item.assets.is_empty() {
        return Ok(None);
    }
    let store = cache.join(ASSET_CACHE).join(&item.id);
    fs::create_dir_all(&store).with_context(|| store.display().to_string())?;
    let laid_out = tempfile::tempdir_in(cache).with_context(|| cache.display().to_string())?;
    let mut kept = HashSet::new();
    for pack in &item.assets {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow::Error::new(Cancelled));
        }
        let archive = &pack.archive;
        let ext = match archive.format()? {
            PrebuiltFormat::TarGz => "tar.gz",
            PrebuiltFormat::Zip => "zip",
            PrebuiltFormat::RawSo => bail!("asset archive for {} must be a .zip or .tar.gz", item.id),
        };
        let sha = archive.sha256.to_ascii_lowercase();
        let name = format!("{sha}.{ext}");
        let path = store.join(&name);
        let cached = path.is_file() && crate::setup::tool::sha256_of(&path).is_ok_and(|got| got == sha);
        if !cached {
            let size = archive.format_size();
            let size = if size.is_empty() { size } else { format!(" ({size})") };
            let stage = format!(
                "Downloading {} files{size} from {} ({step}/{total})…",
                item.name,
                archive.source_label()
            );
            on_progress(InstallProgress::stage(&stage));
            let part = store.join(format!(".{name}.part"));
            curl_download_public(
                &archive.download_url()?,
                &part,
                MAX_ASSET_BYTES,
                archive.size,
                cancel,
                &mut |detail, fraction| {
                    on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                },
            )?;
            let got = crate::setup::tool::sha256_of(&part).with_context(|| part.display().to_string())?;
            if got != sha {
                let _ = fs::remove_file(&part);
                bail!("SHA-256 mismatch for {} files (expected {sha}, got {got})", item.name);
            }
            fs::rename(&part, &path).with_context(|| path.display().to_string())?;
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow::Error::new(Cancelled));
        }
        on_progress(InstallProgress::stage(format!("Unpacking {} files ({step}/{total})…", item.name)));
        lay_out_assets(&path, item, pack, laid_out.path())?;
        kept.insert(name);
    }
    for entry in fs::read_dir(&store).with_context(|| store.display().to_string())?.flatten() {
        if !entry.file_name().to_str().is_some_and(|name| kept.contains(name)) {
            let _ = fs::remove_file(entry.path());
        }
    }
    Ok(Some(laid_out))
}

/// Extracts the verified `archive` beside `dest` and moves the files `pack` names into `dest`.
fn lay_out_assets(archive: &Path, item: &CatalogMod, pack: &AssetPack, dest: &Path) -> Result<()> {
    let work = tempfile::tempdir_in(dest.parent().unwrap_or(dest)).context("creating extraction directory")?;
    let extracted = work.path();
    match pack.archive.format()? {
        PrebuiltFormat::TarGz => extract_tar_gz(archive, extracted, &item.name)?,
        PrebuiltFormat::Zip => extract_zip(archive, extracted, &item.name)?,
        PrebuiltFormat::RawSo => bail!("asset archive for {} must be a .zip or .tar.gz", item.id),
    }
    ensure_no_symlinks_or_specials(extracted)?;
    // Whole files and folders are moved out of the extracted tree, so a file inside a folder
    // another rule takes is placed first, and byte ranges are read before their file is moved.
    let mut rules: Vec<&AssetExtract> = pack.extract.iter().collect();
    rules.sort_by_key(|rule| (std::cmp::Reverse(rule.from.matches('/').count()), rule.length == 0));
    for rule in rules {
        let src = extracted.join(&rule.from);
        let meta = fs::symlink_metadata(&src)
            .with_context(|| format!("{:?} is missing from the {} files", rule.from, item.name))?;
        let dst = dest.join(&rule.to);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).with_context(|| parent.display().to_string())?;
        }
        if rule.length == 0 {
            merge_move(&src, &dst)?;
            continue;
        }
        ensure!(
            meta.is_file() && rule.offset.checked_add(rule.length).is_some_and(|end| end <= meta.len()),
            "{:?} in the {} files is shorter than the catalog says",
            rule.from,
            item.name
        );
        let mut input = File::open(&src).with_context(|| src.display().to_string())?;
        input.seek(io::SeekFrom::Start(rule.offset))?;
        let mut output = File::create(&dst).with_context(|| dst.display().to_string())?;
        io::copy(&mut input.take(rule.length), &mut output).with_context(|| dst.display().to_string())?;
    }
    Ok(())
}

fn swap_staged_dir(staging: &Path, mods_root: &Path, id: &str) -> Result<()> {
    let dest = mods_root.join(id);
    let backup = mods_root.join(format!(".{id}.old"));
    let _ = fs::remove_dir_all(&backup);
    if fs::symlink_metadata(&dest).is_ok() {
        fs::rename(&dest, &backup).with_context(|| dest.display().to_string())?;
    }
    if let Err(error) = fs::rename(staging, &dest) {
        if backup.exists() {
            let _ = fs::rename(&backup, &dest);
        }
        let _ = fs::remove_dir_all(staging);
        return Err(error).with_context(|| dest.display().to_string());
    }
    let _ = fs::remove_dir_all(&backup);
    Ok(())
}

/// Stages a compiled mod package (`mod.toml`, `.so`, runtime assets, the folder [`fetch_assets`]
/// laid out, `README.md`, and browser record) into `mods_root/<id>`.
pub(crate) fn stage_package(
    mod_source_dir: &Path,
    library_path: &Path,
    item: &CatalogMod,
    mods_root: &Path,
    source_tree: &str,
    from: Provenance<'_>,
    assets: Option<&Path>,
) -> Result<()> {
    ensure!(is_safe_segment(&item.id), "invalid mod id {:?}", item.id);
    ensure!(is_safe_segment(&item.library), "invalid library {:?}", item.library);
    check_install_ownership(mods_root, item)?;
    let manifest_src = mod_source_dir.join("mod.toml");
    ensure!(manifest_src.is_file(), "missing mod.toml in {}", mod_source_dir.display());
    ensure!(library_path.is_file(), "missing built library {}", library_path.display());

    fs::create_dir_all(mods_root).with_context(|| mods_root.display().to_string())?;
    let staging = mods_root.join(format!(".{}.staging", item.id));
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).with_context(|| staging.display().to_string())?;

    let stage_result = (|| -> Result<()> {
        // Runtime assets first; the library just built and the manifest go in last, so a file of
        // the same name committed beside the source never replaces them.
        let disabled_lib = format!("{}.disabled", item.library);
        for entry in fs::read_dir(mod_source_dir).with_context(|| mod_source_dir.display().to_string())? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else { continue };
            if skip_runtime_entry(name_str) || name_str == item.library || name_str == disabled_lib {
                continue;
            }
            copy_tree(&entry.path(), &staging.join(&name))?;
        }
        if let Some(assets) = assets {
            merge_move(assets, &staging)?;
        }
        fs::copy(&manifest_src, staging.join("mod.toml"))
            .with_context(|| manifest_src.display().to_string())?;
        let staged_lib = staging.join(&item.library);
        fs::copy(library_path, &staged_lib).with_context(|| library_path.display().to_string())?;
        verify_elf_mod(&staged_lib).with_context(|| format!("{} did not build a PengVIn mod", item.name))?;
        let record = InstalledRecord {
            id: item.id.clone(),
            version: item.version.clone(),
            commit: from.commit.to_owned(),
            source_tree: source_tree.to_owned(),
            source: from.source,
            requires: item.requires.clone(),
            method: InstallMethod::Source,
            prebuilt_sha256: String::new(),
            assets_sha256: item.asset_shas(),
            origin: from.origin.to_owned(),
        };
        let record_json = serde_json::to_string_pretty(&record)?;
        fs::write(staging.join(RECORD_FILE), record_json)?;
        Ok(())
    })();

    if let Err(error) = stage_result {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }

    swap_staged_dir(&staging, mods_root, &item.id)
}

/// Where an installed mod came from, as written to its `.pengvin-browser.json`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Provenance<'a> {
    pub commit: &'a str,
    pub source: SourceKind,
    /// Canonical link of the added source; empty for the built-in catalog.
    pub origin: &'a str,
}

impl Provenance<'static> {
    #[cfg(test)]
    fn builtin(commit: &'static str, source: SourceKind) -> Self {
        Self { commit, source, origin: "" }
    }
}

/// Acquires an exclusive advisory lock file for browser builds/installs.
struct BuildLock(File);

impl BuildLock {
    fn acquire(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
        let path = dir.join(".lock");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| path.display().to_string())?;
        // SAFETY: `file` is an open file descriptor owned by `BuildLock`; `flock` takes a valid fd
        // and advisory lock flags with no pointer dereferences.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        ensure!(rc == 0, "could not lock {}: {}", path.display(), io::Error::last_os_error());
        Ok(Self(file))
    }
}

impl Drop for BuildLock {
    fn drop(&mut self) {
        // SAFETY: `self.0` is still open until after `Drop::drop` returns; unlocking an advisory
        // flock on a valid owned fd is always safe.
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// The repository a mod builds from: its source's (by index into `CatalogSnapshot::origins`), or
/// its own pinned source link's (by [`SourceLink::key`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BuildSource {
    Origin(usize),
    Link(String),
}

impl BuildSource {
    fn of(item: &CatalogMod) -> Self {
        item.source_link.as_ref().map_or(Self::Origin(item.origin), |link| Self::Link(link.key()))
    }
}

/// Whether a full (non-sparse) checkout at `repo` completed cleanly at `expected_commit`.
fn full_checkout_ready(repo: &Path, expected_commit: &str) -> bool {
    !expected_commit.is_empty()
        && !repo.join(".git").join("index.lock").exists()
        && sources::is_valid_checkout(repo)
        && sources::read_sync_marker(repo)
            .is_some_and(|marker| marker.commit == expected_commit && marker.dirs.is_none())
        && git_output(repo, &["rev-parse", "HEAD"]).is_ok_and(|head| head.trim() == expected_commit)
}

/// Fetches the commit a catalog entry's source `link` pins into its checkout under `cache`, unless
/// it is checked out there already: (checkout, the mod's folder in it, commit). `github_token` says
/// whether `gh` can authenticate a GitHub fetch. Fails when the fetch gives any other commit.
fn sync_pinned(
    cache: &Path,
    link: &SourceLink,
    github_token: impl FnOnce() -> bool,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(String, Option<f32>),
) -> Result<(PathBuf, PathBuf, String)> {
    let repo = sources::pinned_dir(cache, link);
    let pinned = link.git_ref.to_ascii_lowercase();
    let commit = if full_checkout_ready(&repo, &pinned) {
        pinned.clone()
    } else {
        sources::sync_with_progress(&repo, link, github_token(), cancel, on_progress)?
    };
    ensure!(commit == pinned, "{} gave commit {commit}, not the {pinned} the catalog names.", link.label());
    let root = if link.subpath.is_empty() { repo.clone() } else { repo.join(&link.subpath) };
    Ok((repo, root, commit))
}

fn select_prebuilt(item: &CatalogMod, mode: InstallMode) -> Option<&PrebuiltRelease> {
    match mode {
        InstallMode::PrebuiltPreferred => item.prebuilt.as_ref(),
        InstallMode::SourceOnly if item.has_source() => None,
        // Prebuilt-only third-party dependency still installs from its verified release.
        InstallMode::SourceOnly => item.prebuilt.as_ref(),
    }
}

/// Installs `target_id` (plus missing/outdated dependencies) using third-party prebuilt releases
/// when available and preferred, or building locally from the `mods` branch source. Setting
/// `cancel` stops in-flight git syncs, downloads, and builds cleanly.
pub fn install_mod(
    snapshot: &CatalogSnapshot,
    target: &str,
    mods_root: &Path,
    mode: InstallMode,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(InstallProgress),
) -> Result<Vec<String>> {
    let plan = resolve_install_plan(&snapshot.catalog, target, mods_root)?;
    for item in &plan.build_order {
        check_install_ownership(mods_root, item)?;
    }

    let cache = browser_cache_dir();
    let _lock = BuildLock::acquire(&cache)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    let pins: Vec<&SourceLink> = snapshot.catalog.mods.iter().filter_map(|m| m.source_link.as_ref()).collect();
    sources::prune_pinned(&cache, &pins);
    let target_dir = cache.join("target");

    let builtin_paths: Vec<String> = plan
        .build_order
        .iter()
        .filter(|item| {
            select_prebuilt(item, mode).is_none()
                && item.source_link.is_none()
                && snapshot.origin_of(item).is_some_and(|o| o.link.is_none())
        })
        .map(|item| item.path.clone())
        .collect();
    let builtin_workspace = plan.build_order.iter().any(|item| {
        select_prebuilt(item, mode).is_none()
            && item.source_link.is_none()
            && snapshot.origin_of(item).is_some_and(|o| o.link.is_none())
            && item.workspace
    });
    let sparse_dirs = sparse_dirs_for_plan(&builtin_paths, builtin_workspace);
    // Keep sparse partial checkouts separate from the full `source` directory so switching between
    // sparse GTAHub and full Radicle (or rolling back to an older launcher) never shares a sparse
    // tree with code expecting a full checkout.
    let checkout = if snapshot.source == SourceKind::GtaHub && sparse_dirs.is_some() {
        cache.join("source-sparse")
    } else {
        cache.join("source")
    };

    // Each source a planned mod builds from is synced once, to its own checkout: (checkout, folder
    // its catalog paths are relative to, commit). A mod with a source link builds from its own.
    let mut synced: HashMap<BuildSource, (PathBuf, PathBuf, String)> = HashMap::new();
    let mut token: Option<bool> = None;
    for item in &plan.build_order {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow::Error::new(Cancelled));
        }
        let from = BuildSource::of(item);
        if select_prebuilt(item, mode).is_some() || synced.contains_key(&from) {
            continue;
        }
        if let Some(link) = &item.source_link {
            let stage = format!("Syncing {}…", link.label());
            on_progress(InstallProgress::stage(&stage));
            let res = sync_pinned(
                &cache,
                link,
                || *token.get_or_insert_with(|| github_token().is_some()),
                cancel,
                &mut |detail, fraction| {
                    on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                },
            )?;
            synced.insert(from, res);
            continue;
        }
        let origin = snapshot
            .origin_of(item)
            .with_context(|| format!("{} has no source", item.name))?;
        let synced_root = match &origin.link {
            None => {
                let stage = format!("Syncing mods from {}…", snapshot.source.label());
                on_progress(InstallProgress::stage(&stage));
                let commit = sync_source(
                    snapshot.source,
                    &checkout,
                    &snapshot.commit,
                    sparse_dirs.as_deref(),
                    builtin_workspace,
                    cancel,
                    &mut |detail, fraction| {
                        on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                    },
                )?;
                (checkout.clone(), checkout.clone(), commit)
            }
            Some(link) => {
                let stage = format!("Syncing {}…", link.label());
                on_progress(InstallProgress::stage(&stage));
                let repo = sources::checkout_dir(&cache, link);
                let commit = if full_checkout_ready(&repo, &origin.commit) {
                    origin.commit.clone()
                } else {
                    let token = *token.get_or_insert_with(|| github_token().is_some());
                    sources::sync_with_progress(&repo, link, token, cancel, &mut |detail, fraction| {
                        on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                    })?
                };
                let root = origin.root.clone().unwrap_or_else(|| repo.clone());
                (repo, root, commit)
            }
        };
        synced.insert(from, synced_root);
    }

    let total = plan.build_order.len();
    let mut installed_names = Vec::with_capacity(total);
    for (idx, item) in plan.build_order.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow::Error::new(Cancelled));
        }
        let origin = snapshot.origin_of(item);
        let origin_key = item.origin_key.clone();
        let origin_kind = item
            .source_link
            .as_ref()
            .or_else(|| origin.and_then(|o| o.link.as_ref()))
            .map_or(snapshot.source, SourceLink::kind);
        let origin_commit = origin.map_or(snapshot.commit.as_str(), |o| o.commit.as_str());
        if let Some(prebuilt) = select_prebuilt(item, mode) {
            let url = prebuilt.download_url()?;
            let stage = format!(
                "Downloading {} from {} ({}/{})…",
                item.name,
                prebuilt.source_label(),
                idx + 1,
                total
            );
            on_progress(InstallProgress::stage(&stage));
            let dl_dir = tempfile::tempdir_in(&cache).with_context(|| cache.display().to_string())?;
            let ext = match prebuilt.format()? {
                PrebuiltFormat::TarGz => "tar.gz",
                PrebuiltFormat::Zip => "zip",
                PrebuiltFormat::RawSo => "so",
            };
            let downloaded = dl_dir.path().join(format!("{}.{ext}", item.id));
            curl_download_public(
                &url,
                &downloaded,
                MAX_ARCHIVE_BYTES,
                prebuilt.size,
                cancel,
                &mut |detail, fraction| {
                    on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                },
            )?;
            let assets = fetch_assets(item, &cache, cancel, &mut on_progress, (idx + 1, total))?;
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow::Error::new(Cancelled));
            }
            on_progress(InstallProgress::stage(format!(
                "Verifying & installing {} ({}/{})…",
                item.name,
                idx + 1,
                total
            )));
            let from = Provenance { commit: origin_commit, source: origin_kind, origin: &origin_key };
            install_prebuilt_file(&downloaded, item, prebuilt, mods_root, from, assets.as_ref().map(|d| d.path()))?;
        } else {
            let (repo, root, commit) = synced
                .get(&BuildSource::of(item))
                .with_context(|| format!("{} was not synced", item.name))?;
            // Nothing the build reads or the package copies may lead out of the checkout.
            let mod_dir = root.join(&item.path);
            sources::contained(repo, &mod_dir)?;
            sources::contained(repo, &mod_dir.join("mod.toml"))?;
            let cargo_dir = if item.workspace { root.as_path() } else { mod_dir.as_path() };
            sources::contained(repo, &cargo_dir.join("Cargo.toml"))?;
            let stage = format!("Building {} ({}/{})…", item.name, idx + 1, total);
            on_progress(InstallProgress::stage(&stage));
            let log = cache.join(format!("build-{}.log", item.id));
            let in_mods_branch = origin_key.is_empty() && item.source_link.is_none();
            let profile = if in_mods_branch { BUILD_PROFILE } else { "release" };
            let artifact = build_mod_artifact(
                root,
                &target_dir,
                item,
                profile,
                &log,
                cancel,
                &mut |detail, fraction| {
                    on_progress(InstallProgress::with_detail(&stage, detail, fraction));
                },
            )?;
            let source_tree = resolve_source_tree(repo, root, item);
            let assets = fetch_assets(item, &cache, cancel, &mut on_progress, (idx + 1, total))?;
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow::Error::new(Cancelled));
            }
            on_progress(InstallProgress::stage(format!(
                "Installing {} ({}/{})…",
                item.name,
                idx + 1,
                total
            )));
            let from = Provenance { commit, source: origin_kind, origin: &origin_key };
            stage_package(&mod_dir, &artifact, item, mods_root, &source_tree, from, assets.as_ref().map(|d| d.path()))?;
        }
        installed_names.push(item.name.clone());
    }

    for id in &plan.enable_ids {
        pengvin_runtime::mods::save_enabled_override(mods_root, id, true)
            .with_context(|| format!("enabling {id}"))?;
    }

    Ok(installed_names)
}

/// Installs the catalog entry `target` over the one in `mods_root`, the way that one was installed
/// (from its release or its source), with whatever it needs. Its data stays. Switched off, it
/// stays off, and so does each mod it needs that was there switched off; switched on, it and what
/// it needs are on, as after an install. One that fails to install leaves the installed one as it was.
/// Like an install, it refuses a folder Browse did not install.
pub fn update_mod(
    snapshot: &CatalogSnapshot,
    target: &str,
    mods_root: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(InstallProgress),
) -> Result<Vec<String>> {
    let mode = match read_record(mods_root, key_id(target)).map(|record| record.method) {
        Some(InstallMethod::Source) => InstallMode::SourceOnly,
        _ => InstallMode::PrebuiltPreferred,
    };
    let kept_off = kept_off(&snapshot.catalog, target, mods_root)?;
    let names = install_mod(snapshot, target, mods_root, mode, cancel, on_progress)?;
    for id in kept_off {
        pengvin_runtime::mods::save_enabled_override(mods_root, &id, false).with_context(|| format!("switching {id} off"))?;
    }
    Ok(names)
}

/// The built-in catalog's key for Kerosene, whose port moved from PengVIn to the community mods.
pub const KEROSENE: &str = "kerosene";
/// The files PengVIn's own build of Kerosene had in a mods folder, switched on and switched off.
/// Nothing updates them now: [`migrate_old_kerosene`] replaces them with the catalog's Kerosene.
pub const OLD_KEROSENE: [&str; 2] = ["Kerosene.so", "Kerosene.so.disabled"];

/// Moves `mods_root` from PengVIn's old build of Kerosene to the catalog entry `target`: installs
/// it, switched on or off as the old build was, then removes the old build. Both keep Kerosene's
/// settings in `.pengvin/data/Kerosene/`, so they stay. One that fails to install leaves the old
/// build as it was.
pub fn migrate_old_kerosene(
    snapshot: &CatalogSnapshot,
    target: &str,
    mods_root: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(InstallProgress),
) -> Result<Vec<String>> {
    move_off_old_kerosene(mods_root, key_id(target), || {
        install_mod(snapshot, target, mods_root, InstallMode::PrebuiltPreferred, cancel, on_progress)
    })
}

/// [`migrate_old_kerosene`] with the install step as `install`, which puts the package `id` in
/// `mods_root`.
fn move_off_old_kerosene(
    mods_root: &Path,
    id: &str,
    install: impl FnOnce() -> Result<Vec<String>>,
) -> Result<Vec<String>> {
    let was_on = old_kerosene_on(mods_root);
    let names = install()?;
    retire_old_kerosene(mods_root, id, was_on)?;
    Ok(names)
}

/// Whether the title loads PengVIn's old build of Kerosene from `mods_root`, as discovery sees it:
/// `Kerosene.so` there and `Kerosene = true` in `.pengvin/state.toml`. The Mods page seeds that
/// file before it lists the old build, so one the title loads has its switch there.
fn old_kerosene_on(mods_root: &Path) -> bool {
    let old = mods_root.join(OLD_KEROSENE[0]);
    pengvin_runtime::mods::discover_packages(mods_root).all.iter().any(|found| {
        found.status == pengvin_runtime::mods::ModStatus::Active && found.library.as_ref() == Some(&old)
    })
}

/// After the package `id` is installed: switches it as the old build was (`on`), and removes the
/// old build.
fn retire_old_kerosene(mods_root: &Path, id: &str, on: bool) -> Result<()> {
    pengvin_runtime::mods::save_enabled_override(mods_root, id, on).with_context(|| format!("switching {id}"))?;
    for name in OLD_KEROSENE {
        let file = mods_root.join(name);
        match fs::remove_file(&file) {
            Err(why) if why.kind() != io::ErrorKind::NotFound => return Err(why).with_context(|| file.display().to_string()),
            _ => {}
        }
    }
    Ok(())
}

/// The mods [`update_mod`] leaves switched off after installing the entry `target` in `mods_root`:
/// with it switched off, it and each mod it needs that is there switched off.
fn kept_off(catalog: &Catalog, target: &str, mods_root: &Path) -> Result<Vec<String>> {
    let switched_on = |id: &str| pengvin_runtime::mods::switched_on(mods_root, id);
    if switched_on(key_id(target)) {
        return Ok(Vec::new());
    }
    let statuses = scan_statuses(catalog, mods_root);
    let plan = resolve_install_plan_cached(catalog, target, &statuses)?;
    Ok(plan
        .enable_ids
        .into_iter()
        .zip(plan.enable_keys)
        .filter(|(id, key)| statuses.get(key).is_some_and(ModStatus::is_installed) && !switched_on(id))
        .map(|(id, _)| id)
        .collect())
}

/// Whether [`remove_mod`] would remove the package `id`: Browse installed it, so Browse can bring it back.
pub fn removable(mods_root: &Path, id: &str) -> bool {
    let folder = mods_root.join(id);
    is_safe_segment(id)
        && fs::symlink_metadata(&folder).is_ok_and(|meta| meta.is_dir())
        && !folder.join(BUILTIN_MARK).is_file()
        && folder.join(RECORD_FILE).is_file()
}

/// Removes a mod package the browser installed from `mods_root` while keeping its
/// `.pengvin/data/<id>` saves. Refuses to follow symlinks, or to remove built-in mods owned by
/// `mod_builds` (`.pengvin-build`) or a folder without an install record, which was put there by hand.
pub fn remove_mod(mods_root: &Path, id: &str) -> Result<()> {
    ensure!(is_safe_segment(id), "invalid mod id {id:?}");
    let folder = mods_root.join(id);
    match fs::symlink_metadata(&folder) {
        Ok(meta) => {
            ensure!(
                !meta.file_type().is_symlink(),
                "Refusing to remove symlink {}.",
                folder.display()
            );
            ensure!(
                !folder.join(BUILTIN_MARK).is_file(),
                "{id} is managed by PengVIn's built-in mods and cannot be removed from the browser."
            );
            ensure!(
                !meta.is_dir() || folder.join(RECORD_FILE).is_file(),
                "{id} was not installed from Browse, so Browse leaves its folder alone."
            );
            if meta.is_dir() {
                fs::remove_dir_all(&folder).with_context(|| folder.display().to_string())?;
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err).with_context(|| folder.display().to_string()),
    }
    let _ = pengvin_runtime::mods::save_enabled_override(mods_root, id, false);
    Ok(())
}

fn git_output(cwd: &Path, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("git");
    cmd.current_dir(cwd).args(args).stdin(Stdio::null());
    sources::isolate_git_env(&mut cmd, cwd.parent());
    let output = cmd.output().context("git")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        bail!("git {} failed: {stderr}", args.join(" "));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn git_run(cwd: &Path, args: &[&str], use_gh_credential: bool) -> Result<()> {
    let mut cmd = Command::new("git");
    cmd.current_dir(cwd).env("GIT_TERMINAL_PROMPT", "0");
    sources::isolate_git_env(&mut cmd, cwd.parent());
    if use_gh_credential {
        cmd.args(["-c", "credential.helper=!gh auth git-credential"]);
    }
    let output = cmd
        .args(args)
        .stdin(Stdio::null())
        .output()
        .context("git")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        bail!("git {} failed: {stderr}", args.join(" "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_catalog() -> Catalog {
        let json = r#"{
            "schema_version": 1,
            "branch": "mods",
            "mods": [
                {
                    "id": "vise",
                    "name": "VISE",
                    "version": "1.0.0",
                    "author": "letilav0",
                    "category": "Runtime",
                    "summary": "Phone UI framework.",
                    "description": "Provides phone apps.",
                    "library": "libvise.so",
                    "path": "vise",
                    "source_tree": "1111111111111111111111111111111111111111",
                    "workspace": true,
                    "cxx": false,
                    "requires": [],
                    "hotkeys": "Phone",
                    "notes": "",
                    "upstream": "https://github.com/letilav0/VISE"
                },
                {
                    "id": "palmshift",
                    "name": "Palmshift",
                    "version": "0.1.1",
                    "author": "Piixell",
                    "category": "Phone App",
                    "summary": "Vehicle dealership phone app.",
                    "description": "Order cars on the phone.",
                    "library": "libpalmshift.so",
                    "path": "palmshift",
                    "source_tree": "2222222222222222222222222222222222222222",
                    "workspace": false,
                    "cxx": false,
                    "requires": ["vise"],
                    "hotkeys": "Phone -> Palmshift",
                    "notes": "",
                    "upstream": "https://github.com/Piixell/Palmshift",
                    "prebuilt": {
                        "repo": "Piixell/Palmshift",
                        "tag": "v0.1.1",
                        "asset": "palmshift-linux-x86_64.tar.gz",
                        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "size": 1572864
                    }
                },
                {
                    "id": "community-addon",
                    "name": "Community Addon",
                    "version": "0.2.0",
                    "author": "CommunityDev",
                    "category": "Phone App",
                    "summary": "Third-party prebuilt-only mod.",
                    "description": "Published directly by a community author.",
                    "library": "libcommunity_addon.so",
                    "requires": ["palmshift"],
                    "upstream": "https://github.com/CommunityDev/community-addon",
                    "prebuilt": {
                        "url": "https://github.com/CommunityDev/community-addon/releases/download/v0.2.0/libcommunity_addon.so",
                        "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "size": 524288
                    }
                }
            ]
        }"#;
        Catalog::parse(json).unwrap()
    }

    fn fake_install(root: &Path, item: &CatalogMod, source_tree: &str, version: &str) {
        let dir = root.join(&item.id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mod.toml"), format!("name = '{}'\nlibrary = '{}'\n", item.name, item.library)).unwrap();
        fs::write(dir.join(&item.library), b"elf").unwrap();
        let rec = InstalledRecord {
            id: item.id.clone(),
            version: version.to_owned(),
            commit: "old-branch-tip".into(),
            source_tree: source_tree.to_owned(),
            source: SourceKind::Radicle,
            requires: item.requires.clone(),
            method: InstallMethod::Source,
            prebuilt_sha256: String::new(),
            assets_sha256: Vec::new(),
            origin: String::new(),
        };
        fs::write(dir.join(RECORD_FILE), serde_json::to_string(&rec).unwrap()).unwrap();
    }

    #[test]
    fn installs_verified_prebuilt_tarball_and_raw_so_and_rejects_tampered_files() {
        let catalog = sample_catalog();
        let palmshift = catalog.get("palmshift").unwrap();
        let addon = catalog.get("community-addon").unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mods_root = tmp.path().join("mods");

        // 1. Third-party .tar.gz archive
        let pkg_src = tmp.path().join("pkg").join("palmshift");
        fs::create_dir_all(pkg_src.join("assets")).unwrap();
        fs::write(pkg_src.join("mod.toml"), "name = 'Palmshift'\nlibrary = 'libpalmshift.so'\n").unwrap();
        fs::write(
            pkg_src.join("libpalmshift.so"),
            crate::gui::kerosene_test_library("Palmshift", "Piixell"),
        )
        .unwrap();
        fs::write(pkg_src.join("assets/cars.png"), b"png-data").unwrap();

        let archive = tmp.path().join("palmshift-linux-x86_64.tar.gz");
        let status = Command::new("tar")
            .args(["-czf"])
            .arg(&archive)
            .args(["-C"])
            .arg(tmp.path().join("pkg"))
            .arg("palmshift")
            .status()
            .unwrap();
        assert!(status.success());

        let real_sha = crate::setup::tool::sha256_of(&archive).unwrap();
        let good_prebuilt = PrebuiltRelease {
            url: "https://github.com/Piixell/Palmshift/releases/download/v0.1.1/palmshift-linux-x86_64.tar.gz".into(),
            repo: String::new(),
            tag: String::new(),
            asset: String::new(),
            sha256: real_sha.clone(),
            size: fs::metadata(&archive).unwrap().len(),
        };

        // Wrong SHA-256 must fail before extracting anything.
        let mut wrong_prebuilt = good_prebuilt.clone();
        wrong_prebuilt.sha256 = "0".repeat(64);
        let err = install_prebuilt_file(&archive, palmshift, &wrong_prebuilt, &mods_root, Provenance::builtin("commit1", SourceKind::Radicle), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
        assert!(!mods_root.join("palmshift").exists());

        // Matching SHA-256 + valid ELF installs cleanly and records InstallMethod::Prebuilt.
        install_prebuilt_file(&archive, palmshift, &good_prebuilt, &mods_root, Provenance::builtin("commit1", SourceKind::Radicle), None).unwrap();
        assert!(mods_root.join("palmshift/mod.toml").is_file());
        assert!(mods_root.join("palmshift/libpalmshift.so").is_file());
        assert!(mods_root.join("palmshift/assets/cars.png").is_file());
        let record = read_record(&mods_root, "palmshift").unwrap();
        assert_eq!(record.method, InstallMethod::Prebuilt);
        assert_eq!(record.prebuilt_sha256, real_sha);

        // Changing prebuilt SHA-256 triggers UpdateAvailable; same SHA-256 stays Installed.
        let mut same_prebuilt_item = palmshift.clone();
        same_prebuilt_item.prebuilt = Some(good_prebuilt.clone());
        assert!(matches!(
            status_of(&same_prebuilt_item, &mods_root),
            ModStatus::Installed { .. }
        ));
        let mut updated_item = palmshift.clone();
        updated_item.prebuilt = Some(PrebuiltRelease {
            sha256: "f".repeat(64),
            ..good_prebuilt.clone()
        });
        assert!(matches!(
            status_of(&updated_item, &mods_root),
            ModStatus::UpdateAvailable { .. }
        ));

        // 2. Third-party raw .so release (auto-synthesizes loader-compatible mod.toml)
        let raw_so = tmp.path().join("libcommunity_addon.so");
        fs::write(&raw_so, crate::gui::kerosene_test_library("Community Addon", "CommunityDev")).unwrap();
        let raw_prebuilt = PrebuiltRelease {
            url: "https://github.com/CommunityDev/community-addon/releases/download/v0.2.0/libcommunity_addon.so".into(),
            repo: String::new(),
            tag: String::new(),
            asset: String::new(),
            sha256: crate::setup::tool::sha256_of(&raw_so).unwrap(),
            size: fs::metadata(&raw_so).unwrap().len(),
        };
        install_prebuilt_file(&raw_so, addon, &raw_prebuilt, &mods_root, Provenance::builtin("commit1", SourceKind::Radicle), None).unwrap();
        assert!(mods_root.join("community-addon/libcommunity_addon.so").is_file());
        let synthesized = fs::read_to_string(mods_root.join("community-addon/mod.toml")).unwrap();
        assert!(synthesized.contains("libcommunity_addon.so"));
        assert!(synthesized.contains("palmshift"));
        let discovered = pengvin_runtime::mods::discover_packages(&mods_root);
        let ids: Vec<&str> = discovered.all.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"community-addon"), "loader must parse synthesized mod.toml: {ids:?}");

        // 3. Non-ELF library in prebuilt archive is rejected.
        fs::write(pkg_src.join("libpalmshift.so"), b"not-an-elf").unwrap();
        let bad_archive = tmp.path().join("bad.tar.gz");
        let status = Command::new("tar")
            .args(["-czf"])
            .arg(&bad_archive)
            .args(["-C"])
            .arg(tmp.path().join("pkg"))
            .arg("palmshift")
            .status()
            .unwrap();
        assert!(status.success());
        let bad_prebuilt = PrebuiltRelease {
            sha256: crate::setup::tool::sha256_of(&bad_archive).unwrap(),
            ..good_prebuilt
        };
        let err = install_prebuilt_file(&bad_archive, palmshift, &bad_prebuilt, &mods_root, Provenance::builtin("commit1", SourceKind::Radicle), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ELF"), "expected ELF rejection, got: {err}");
    }

    #[test]
    fn browse_replaces_and_removes_only_folders_it_installed() {
        let catalog = sample_catalog();
        // How the folder got there, the source listing the mod now, then whether Browse may update it
        // in place, replace it and remove it. A record from PengVIn's catalog has an empty origin.
        let cases = [
            ("installed from Browse", true, "", true, true, true),
            ("put there by hand", false, "", false, false, false),
            ("installed from another source", true, "github.com/someone/mods", false, false, true),
        ];
        for (name, recorded, listed_by, managed, replaced, removed) in cases {
            let mut vise = catalog.get("vise").unwrap().clone();
            vise.origin_key = listed_by.to_owned();
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("mods");
            fake_install(&root, &vise, "tree", "1.0.0");
            if !recorded {
                fs::remove_file(root.join("vise").join(RECORD_FILE)).unwrap();
            }
            assert!(status_of(&vise, &root).is_installed(), "{name}");
            assert_eq!(status_of(&vise, &root).managed(), managed, "{name}");
            assert_eq!(check_install_ownership(&root, &vise).is_ok(), replaced, "{name}: replaced");
            assert_eq!(remove_mod(&root, "vise").is_ok(), removed, "{name}: removed");
            assert_eq!(root.join("vise/mod.toml").exists(), !removed, "{name}: its folder");
        }
    }

    #[test]
    fn invalid_dot_git_inside_parent_repo_never_touches_parent() {
        let tmp = tempfile::tempdir().unwrap();
        let parent = tmp.path().join("home");
        let src = tmp.path().join("src");
        let checkout = parent.join("cache/source-sparse");
        let run_git = |dir: &Path, args: &[&str]| {
            assert!(
                Command::new("git")
                    .current_dir(dir)
                    .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
                    .args(args)
                    .status()
                    .unwrap()
                    .success(),
                "git {args:?}"
            );
        };

        // Parent repository (simulating `$HOME/.git` dotfiles) with a dirty tracked file.
        fs::create_dir_all(&parent).unwrap();
        fs::write(parent.join("dotfiles.txt"), "original").unwrap();
        run_git(&parent, &["init", "-q"]);
        run_git(&parent, &["remote", "add", "origin", "https://example.invalid/dotfiles.git"]);
        run_git(&parent, &["add", "dotfiles.txt"]);
        run_git(&parent, &["commit", "-qm", "dotfiles"]);
        let parent_head = git_output(&parent, &["rev-parse", "HEAD"]).unwrap().trim().to_owned();
        fs::write(parent.join("dotfiles.txt"), "uncommitted-user-edit").unwrap();

        // Source repo to sync from.
        fs::create_dir_all(src.join("mod-a")).unwrap();
        fs::write(src.join("mod-a/lib.rs"), "a1").unwrap();
        run_git(&src, &["init", "-q"]);
        run_git(&src, &["config", "uploadpack.allowFilter", "true"]);
        run_git(&src, &["add", "."]);
        run_git(&src, &["commit", "-qm", "c1"]);
        let src_head = git_output(&src, &["rev-parse", "HEAD"]).unwrap().trim().to_owned();

        // Half-initialized empty `.git` inside `checkout` beneath the parent repo.
        fs::create_dir_all(checkout.join(".git")).unwrap();
        let dirs = sparse_dirs_for_plan(&["mod-a".to_owned()], false).unwrap();
        let url = format!("file://{}", src.display());
        let got = sync_sparse_from(
            &checkout,
            &url,
            "HEAD",
            "",
            &dirs,
            false,
            true,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(got, src_head);
        assert_eq!(fs::read_to_string(checkout.join("mod-a/lib.rs")).unwrap(), "a1");

        // Parent repository must be completely untouched.
        assert_eq!(git_output(&parent, &["rev-parse", "HEAD"]).unwrap().trim(), parent_head);
        assert_eq!(
            git_output(&parent, &["remote", "get-url", "origin"]).unwrap().trim(),
            "https://example.invalid/dotfiles.git"
        );
        assert_eq!(fs::read_to_string(parent.join("dotfiles.txt")).unwrap(), "uncommitted-user-edit");
    }
}

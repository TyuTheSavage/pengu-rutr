//! Extra Mod Browser sources the user adds by link: another catalog (a repo with a `catalog.json`)
//! or a single mod (a repo, or a folder in one, with a `mod.toml` and its Cargo source), hosted on
//! GitHub, GTAHub or Radicle. Their mods are listed beside the built-in catalog's and installed the same way.
//!
//! These repositories are not reviewed by PengVIn, so their checkouts are read defensively: git
//! writes symlinks as plain files, every path read is checked to stay inside the checkout, and
//! manifests are read with a size cap.
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, mpsc};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use pengvin_core::paths;
use pengvin_runtime::mods::packages::Manifest;
use serde::{Deserialize, Serialize};

use super::{
    CATALOG_FILE, Cancelled, Catalog, CatalogMod, GTAHUB_REPOSITORY, RADICLE_RID, SourceKind,
    git_output, git_run, is_safe_relative, is_safe_segment,
};

pub const DEFAULT_RADICLE_SEED: &str = "seed.radicle.garden";
/// The GTAHub community forge (Forgejo).
pub const GTAHUB_HOST: &str = "git.gtahub.st";
const SOURCES_FILE: &str = "mod-sources.toml";
const MANIFEST_FILE: &str = "mod.toml";
const SYNC_MARKER: &str = ".pengvin-synced.json";
const MAX_CATALOG_BYTES: u64 = 4 << 20;
const MAX_MANIFEST_BYTES: u64 = 256 << 10;
/// Longest a single fetch may take; a stalled transfer is cut off sooner by `http.lowSpeedTime`.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Settings for every git command run on a browser checkout: no symlinks in the work tree,
/// no background auto-maintenance/gc racing lock cleanup, https only, and give up on a transfer
/// that stays under 1 KB/s for 30 seconds.
const GIT_GUARDS: [&str; 14] = [
    "-c",
    "core.symlinks=false",
    "-c",
    "maintenance.auto=false",
    "-c",
    "gc.auto=0",
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.https.allow=always",
    "-c",
    "http.lowSpeedLimit=1000",
    "-c",
    "http.lowSpeedTime=30",
];

/// Process group IDs of currently running bounded git fetches so launcher exit can stop them
/// cleanly instead of leaving orphaned network helpers behind.
static ACTIVE_PGIDS: Mutex<Vec<i32>> = Mutex::new(Vec::new());

/// Where an added source's repository lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Host {
    GitHub { owner: String, repo: String },
    GtaHub { owner: String, repo: String },
    Radicle { rid: String, seed: String },
}

/// A parsed GitHub, GTAHub or Radicle link: the repository, an optional branch/tag/commit, and an optional
/// folder inside it that holds the `catalog.json` or `mod.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLink {
    pub host: Host,
    /// Branch, tag or commit; empty means the repository's default branch.
    pub git_ref: String,
    /// Folder inside the repository, `/`-separated; empty means its root.
    pub subpath: String,
}

fn is_radicle_rid(value: &str) -> bool {
    value.starts_with('z')
        && (20..=64).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() && !matches!(b, b'0' | b'O' | b'I' | b'l'))
}

fn is_safe_ref(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with('-')
        && !value.starts_with('/')
        && !value.ends_with('/')
        && !value.contains("..")
        && !value.contains("//")
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'/'))
}

/// A GitHub or GTAHub owner or repository name: letters, digits, `.`, `_` and `-`.
fn is_github_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 100
        && !value.starts_with(['.', '-'])
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// A seed host name (DNS labels of letters, digits and `-`) or a public IPv4 address, optionally
/// with `:port`. This computer (`localhost`) and addresses that are not on the internet (loopback,
/// private, link-local, shared, reserved) are refused. IPv6 literals never match the host syntax.
fn is_valid_seed(value: &str) -> bool {
    let (host, port) = match value.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (value, None),
    };
    let port_ok = port.is_none_or(|p| {
        p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok_and(|n| n > 0)
    });
    let host_ok = !host.is_empty()
        && host.len() <= 253
        && host.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        });
    port_ok && host_ok && is_public_host(host)
}

/// Whether `host` (already lowercase DNS labels) names a machine on the internet. A name whose last
/// label is a number is an IPv4 address in one of the forms curl accepts (`127.1`, `2130706433`,
/// `0x7f.0.0.1`), so it must be a plain dotted quad, and a public one.
fn is_public_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") {
        return false;
    }
    let last = host.rsplit('.').next().unwrap_or(host);
    let numeric = last.bytes().all(|b| b.is_ascii_digit())
        || last.strip_prefix("0x").is_some_and(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()));
    if !numeric {
        return true;
    }
    host.parse::<std::net::Ipv4Addr>().is_ok_and(is_public_ipv4)
}

/// `std`'s `Ipv4Addr::is_global` is not stable yet; this follows its list.
fn is_public_ipv4(ip: std::net::Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(a == 0 // "this network", 0.0.0.0 included
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || (a == 100 && (64..128).contains(&b)) // shared address space (CGNAT)
        || (a == 192 && b == 0 && c == 0) // IETF protocol assignments
        || ip.is_documentation()
        || (a == 198 && (18..20).contains(&b)) // benchmarking
        || ip.is_multicast()
        || a >= 240) // reserved, broadcast included
}

/// Drops a trailing `catalog.json` or `mod.toml` from a pasted file link, keeping its folder.
fn folder_of(rest: &[&str]) -> String {
    let mut parts = rest.to_vec();
    if parts
        .last()
        .is_some_and(|last| *last == CATALOG_FILE || *last == MANIFEST_FILE)
    {
        parts.pop();
    }
    parts.join("/")
}

impl SourceLink {
    /// Accepts GitHub links (`https://github.com/owner/repo`, optionally `/tree/<ref>/<folder>` or a
    /// `/blob/<ref>/.../catalog.json` file link, `git@github.com:owner/repo.git`,
    /// `raw.githubusercontent.com` file links), GTAHub links (`https://git.gtahub.st/owner/repo`,
    /// optionally `/src/branch/<ref>/<folder>` or a `/raw/...` file link, `git@git.gtahub.st:…`)
    /// and Radicle links (`rad:z…`, `rad://z…`,
    /// `https://app.radicle.xyz/nodes/<seed>/rad:z…/tree/<ref>/<folder>`, `https://<seed>/z….git`).
    pub fn parse(input: &str) -> Result<Self> {
        let raw = input.trim();
        ensure!(!raw.is_empty(), "Paste a GitHub, GTAHub or Radicle link.");
        ensure!(
            !raw.chars().any(|c| c.is_control() || c.is_whitespace()),
            "Links cannot contain spaces."
        );
        let raw = raw.split(['?', '#']).next().unwrap_or(raw).trim_end_matches('/');

        if let Some(rest) = raw.strip_prefix("rad:") {
            let rest = rest.strip_prefix("//").unwrap_or(rest);
            let mut parts = rest.split('/');
            let rid = parts.next().unwrap_or_default();
            ensure!(is_radicle_rid(rid), "{rid:?} is not a Radicle repository ID.");
            ensure!(parts.next().is_none(), "Use an app.radicle.xyz link to pick a branch or folder.");
            return Self::build(Host::Radicle { rid: rid.to_owned(), seed: DEFAULT_RADICLE_SEED.to_owned() }, "", "");
        }
        if let Some((scheme, _)) = raw.split_once("://") {
            ensure!(
                scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http"),
                "Only https:// links are supported."
            );
        }

        let lower = raw.to_ascii_lowercase();
        let without_scheme = if lower.starts_with("https://") {
            &raw["https://".len()..]
        } else if lower.starts_with("http://") {
            &raw["http://".len()..]
        } else {
            raw
        };
        let without_scheme = ["github.com", GTAHUB_HOST]
            .iter()
            .find_map(|host| {
                let rest = without_scheme.strip_prefix("git@")?.strip_prefix(host)?.strip_prefix(':')?;
                Some(format!("{host}/{rest}"))
            })
            .unwrap_or_else(|| without_scheme.to_owned());
        let segments: Vec<&str> = without_scheme.split('/').filter(|s| !s.is_empty()).collect();
        let Some((host, rest)) = segments.split_first() else {
            bail!("Paste a GitHub, GTAHub or Radicle link.");
        };
        let host = host.to_ascii_lowercase();

        match host.as_str() {
            "github.com" | "www.github.com" => {
                let (owner, repo, rest) = match rest {
                    [owner, repo, rest @ ..] => (*owner, repo.strip_suffix(".git").unwrap_or(repo), rest),
                    _ => bail!("A GitHub link needs an owner and a repository, like github.com/owner/repo."),
                };
                let (git_ref, subpath) = match rest {
                    [] => (String::new(), String::new()),
                    ["tree" | "blob", git_ref, folder @ ..] => ((*git_ref).to_owned(), folder_of(folder)),
                    _ => bail!("Link to the repository, or to a folder in it with /tree/<branch>/<folder>."),
                };
                Self::build(Host::GitHub { owner: owner.to_owned(), repo: repo.to_owned() }, &git_ref, &subpath)
            }
            GTAHUB_HOST => {
                let (owner, repo, rest) = match rest {
                    [owner, repo, rest @ ..] => (*owner, repo.strip_suffix(".git").unwrap_or(repo), rest),
                    _ => bail!("A GTAHub link needs an owner and a repository, like git.gtahub.st/owner/repo."),
                };
                let (git_ref, subpath) = match rest {
                    [] => (String::new(), String::new()),
                    ["src" | "raw" | "media", "branch" | "tag" | "commit", git_ref, folder @ ..]
                    | ["src", git_ref, folder @ ..] => ((*git_ref).to_owned(), folder_of(folder)),
                    _ => bail!("Link to the repository, or to a folder in it with /src/branch/<branch>/<folder>."),
                };
                Self::build(Host::GtaHub { owner: owner.to_owned(), repo: repo.to_owned() }, &git_ref, &subpath)
            }
            "raw.githubusercontent.com" => {
                let (owner, repo, rest) = match rest {
                    [owner, repo, rest @ ..] => (*owner, *repo, rest),
                    _ => bail!("That raw.githubusercontent.com link is incomplete."),
                };
                let (git_ref, file) = match rest {
                    ["refs", "heads" | "tags", git_ref, file @ ..] => (*git_ref, file),
                    [git_ref, file @ ..] => (*git_ref, file),
                    [] => bail!("That raw.githubusercontent.com link is incomplete."),
                };
                Self::build(
                    Host::GitHub { owner: owner.to_owned(), repo: repo.to_owned() },
                    git_ref,
                    &folder_of(file),
                )
            }
            "app.radicle.xyz" | "radicle.network" => {
                let (seed, rest) = match rest {
                    ["nodes", seed, rest @ ..] => (*seed, rest),
                    _ => bail!("Use a Radicle link of the form app.radicle.xyz/nodes/<seed>/rad:z…"),
                };
                let (rid, rest) = match rest {
                    [rid, rest @ ..] => (rid.strip_prefix("rad:").unwrap_or(rid), rest),
                    [] => bail!("That Radicle link has no repository ID."),
                };
                let (git_ref, subpath) = match rest {
                    [] => (String::new(), String::new()),
                    ["tree", git_ref, folder @ ..] => ((*git_ref).to_owned(), folder_of(folder)),
                    _ => bail!("Link to the repository, or to a folder in it with /tree/<branch>/<folder>."),
                };
                Self::build(Host::Radicle { rid: rid.to_owned(), seed: seed.to_owned() }, &git_ref, &subpath)
            }
            _ => match rest {
                [rid] if is_radicle_rid(rid.strip_suffix(".git").unwrap_or(rid)) => Self::build(
                    Host::Radicle { rid: rid.strip_suffix(".git").unwrap_or(rid).to_owned(), seed: host.clone() },
                    "",
                    "",
                ),
                _ => bail!("Only GitHub, GTAHub and Radicle links are supported."),
            },
        }
    }

    fn build(host: Host, git_ref: &str, subpath: &str) -> Result<Self> {
        let host = match host {
            Host::GitHub { owner, repo } => {
                ensure!(
                    is_github_name(&owner) && is_github_name(&repo),
                    "{owner}/{repo} is not a valid GitHub repository."
                );
                Host::GitHub { owner, repo }
            }
            Host::GtaHub { owner, repo } => {
                ensure!(
                    is_github_name(&owner) && is_github_name(&repo),
                    "{owner}/{repo} is not a valid GTAHub repository."
                );
                Host::GtaHub { owner, repo }
            }
            Host::Radicle { rid, seed } => {
                ensure!(is_radicle_rid(&rid), "{rid:?} is not a Radicle repository ID.");
                let seed = seed.to_ascii_lowercase();
                ensure!(is_valid_seed(&seed), "{seed:?} is not a valid Radicle seed.");
                Host::Radicle { rid, seed }
            }
        };
        ensure!(git_ref.is_empty() || is_safe_ref(git_ref), "{git_ref:?} is not a valid branch, tag or commit.");
        ensure!(subpath.is_empty() || is_safe_relative(subpath), "{subpath:?} is not a valid folder.");
        Ok(Self { host, git_ref: git_ref.to_owned(), subpath: subpath.to_owned() })
    }

    /// The form stored in `mod-sources.toml`.
    pub fn canonical(&self) -> String {
        let tail = |base: String, tree: &str| match (self.git_ref.is_empty(), self.subpath.is_empty()) {
            (true, true) => base,
            (false, true) => format!("{base}/{tree}/{}", self.git_ref),
            // A folder needs a ref in the URL; `HEAD` stands for the default branch.
            (_, false) => format!(
                "{base}/{tree}/{}/{}",
                if self.git_ref.is_empty() { "HEAD" } else { &self.git_ref },
                self.subpath
            ),
        };
        match &self.host {
            Host::GitHub { owner, repo } => tail(format!("https://github.com/{owner}/{repo}"), "tree"),
            // Forgejo finds whether `src/<ref>` names a branch, a tag or a commit.
            Host::GtaHub { owner, repo } => tail(format!("https://{GTAHUB_HOST}/{owner}/{repo}"), "src"),
            Host::Radicle { rid, seed }
                if seed == DEFAULT_RADICLE_SEED && self.git_ref.is_empty() && self.subpath.is_empty() =>
            {
                format!("rad:{rid}")
            }
            Host::Radicle { rid, seed } => tail(format!("https://app.radicle.xyz/nodes/{seed}/rad:{rid}"), "tree"),
        }
    }

    /// Tells sources apart: the canonical form, with GitHub's and GTAHub's case-insensitive owner and
    /// repository lowercased. Installed mods record it as the source they came from.
    pub fn key(&self) -> String {
        let mut normal = self.clone();
        if let Host::GitHub { owner, repo } | Host::GtaHub { owner, repo } = &mut normal.host {
            owner.make_ascii_lowercase();
            repo.make_ascii_lowercase();
        }
        normal.canonical()
    }

    /// Short name shown in the launcher, e.g. `github.com/owner/repo/folder`.
    pub fn label(&self) -> String {
        let base = match &self.host {
            Host::GitHub { owner, repo } => format!("github.com/{owner}/{repo}"),
            Host::GtaHub { owner, repo } => format!("{GTAHUB_HOST}/{owner}/{repo}"),
            Host::Radicle { rid, .. } => format!("rad:{}…{}", &rid[..6], &rid[rid.len() - 4..]),
        };
        let at = if self.git_ref.is_empty() { String::new() } else { format!("@{}", self.git_ref) };
        if self.subpath.is_empty() { format!("{base}{at}") } else { format!("{base}{at}/{}", self.subpath) }
    }

    /// Page to open for the source in a browser.
    pub fn web_url(&self) -> String {
        match &self.host {
            Host::GitHub { .. } | Host::GtaHub { .. } => self.canonical(),
            Host::Radicle { rid, seed } => {
                let base = format!("https://app.radicle.xyz/nodes/{seed}/rad:{rid}");
                if self.git_ref.is_empty() && self.subpath.is_empty() {
                    base
                } else {
                    format!(
                        "{base}/tree/{}/{}",
                        if self.git_ref.is_empty() { "HEAD" } else { &self.git_ref },
                        self.subpath
                    )
                    .trim_end_matches('/')
                    .to_owned()
                }
            }
        }
    }

    pub fn kind(&self) -> SourceKind {
        match self.host {
            Host::GitHub { .. } => SourceKind::GitHub,
            Host::GtaHub { .. } => SourceKind::GtaHub,
            Host::Radicle { .. } => SourceKind::Radicle,
        }
    }

    /// Whether it is fetched from GitHub, where `gh`'s token can authenticate the fetch.
    pub fn is_github(&self) -> bool {
        self.kind() == SourceKind::GitHub
    }

    fn fetch_url(&self) -> String {
        match &self.host {
            Host::GitHub { owner, repo } => format!("https://github.com/{owner}/{repo}.git"),
            Host::GtaHub { owner, repo } => format!("https://{GTAHUB_HOST}/{owner}/{repo}.git"),
            Host::Radicle { rid, seed } => format!("https://{seed}/{rid}.git"),
        }
    }

    /// Only the built-in catalog ref is already listed. Other refs use their own checkout.
    pub fn is_builtin(&self) -> bool {
        let default_ref = match &self.host {
            Host::GtaHub { owner, repo } if format!("{owner}/{repo}").eq_ignore_ascii_case(GTAHUB_REPOSITORY) => {
                super::GTAHUB_BRANCH
            }
            Host::Radicle { rid, .. } if rid == RADICLE_RID => super::MODS_BRANCH,
            _ => return false,
        };
        matches!(self.git_ref.as_str(), "" | "HEAD") || self.git_ref == default_ref
    }

    /// Folder name of its checkout: a readable prefix plus a hash of [`Self::key`], so two sources
    /// never share a folder.
    fn cache_key(&self) -> String {
        let key = self.key();
        let readable: String = key
            .trim_start_matches("https://")
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' })
            .take(48)
            .collect();
        let hash = crate::setup::tool::sha256(key.as_bytes());
        format!("{}-{}", readable.trim_start_matches('.'), &hash[..16])
    }
}

#[derive(Default, Serialize, Deserialize)]
struct SourcesFile {
    #[serde(default)]
    sources: Vec<String>,
}

pub fn sources_file() -> PathBuf {
    paths::config_home().join(SOURCES_FILE)
}

/// The links as written in `file`; a missing file is an empty list, an unreadable one an error.
fn read_raw(file: &Path) -> Result<Vec<String>> {
    let text = match fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| file.display().to_string()),
    };
    let parsed: SourcesFile =
        toml::from_str(&text).with_context(|| format!("{} could not be read", file.display()))?;
    Ok(parsed.sources)
}

/// The added sources read from `mod-sources.toml`.
#[derive(Debug, Default)]
pub struct Loaded {
    /// Each source once, PengVIn's own repo left out.
    pub links: Vec<SourceLink>,
    /// Lines that no longer parse (written by hand, or by a PengVIn that accepted them), each with
    /// why. Their checkouts cannot be told apart, so none are deleted while there are any.
    pub left_out: Vec<String>,
}

/// Reads the added sources, skipping duplicates and the built-in catalog, and setting aside lines
/// that no longer parse.
pub fn load_from(file: &Path) -> Result<Loaded> {
    let mut seen = HashSet::new();
    let mut loaded = Loaded::default();
    for raw in read_raw(file)? {
        match SourceLink::parse(&raw) {
            Ok(link) if link.is_builtin() || !seen.insert(link.key()) => {}
            Ok(link) => loaded.links.push(link),
            Err(why) => loaded.left_out.push(format!("{raw} is left out: {why:#}")),
        }
    }
    Ok(loaded)
}

fn save_to(file: &Path, sources: Vec<String>) -> Result<()> {
    let text = format!(
        "# Mod Browser sources added in the launcher: GitHub, GTAHub or Radicle links to a catalog or a mod.\n{}",
        toml::to_string_pretty(&SourcesFile { sources }).context("serializing mod sources")?
    );
    let parent = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent).with_context(|| parent.display().to_string())?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).with_context(|| parent.display().to_string())?;
    tmp.write_all(text.as_bytes()).context("writing mod sources")?;
    tmp.persist(file).map_err(|e| e.error).with_context(|| file.display().to_string())?;
    Ok(())
}

/// Parses `input` and appends it to the added sources in `file`. Lines that no longer parse are
/// kept as they are.
pub fn add_to(file: &Path, input: &str) -> Result<SourceLink> {
    let link = SourceLink::parse(input)?;
    ensure!(!link.is_builtin(), "That is PengVIn's own catalog, which is already listed.");
    let mut raw = read_raw(file)?;
    let key = link.key();
    ensure!(
        !raw.iter().any(|line| SourceLink::parse(line).is_ok_and(|l| l.key() == key)),
        "{} is already added.",
        link.label()
    );
    raw.push(link.canonical());
    save_to(file, raw)?;
    Ok(link)
}

/// Removes the source `canonical` (any form of its link) from `file`. Its checkout is deleted on
/// the next refresh.
pub fn remove_from(file: &Path, canonical: &str) -> Result<()> {
    let key = SourceLink::parse(canonical)?.key();
    let mut raw = read_raw(file)?;
    raw.retain(|line| !SourceLink::parse(line).is_ok_and(|l| l.key() == key));
    save_to(file, raw)
}

/// What an added source turned out to hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contents {
    Catalog,
    SingleMod,
}

/// An added source fetched into its own checkout.
#[derive(Debug, Clone)]
pub struct FetchedSource {
    pub commit: String,
    /// Folder of the checkout holding its `catalog.json` or `mod.toml`; catalog paths are relative
    /// to it.
    pub root: PathBuf,
    pub contents: Contents,
    pub catalog: Catalog,
}

fn checkouts_dir(cache: &Path) -> PathBuf {
    cache.join("sources")
}

pub(super) fn checkout_dir(cache: &Path, link: &SourceLink) -> PathBuf {
    checkouts_dir(cache).join(link.cache_key())
}

/// Checkout of a catalog entry's pinned source `link`. It sits apart from the added sources'
/// checkouts, which [`prune_checkouts`] deletes on every reload, so it is kept between installs.
pub(super) fn pinned_dir(cache: &Path, link: &SourceLink) -> PathBuf {
    pinned_checkouts_dir(cache).join(link.cache_key())
}

fn pinned_checkouts_dir(cache: &Path) -> PathBuf {
    cache.join("linked")
}

/// Deletes the pinned checkouts of links not in `links`, so an old pin's checkout goes once the
/// catalog moves to another. Callers hold the build lock.
pub(super) fn prune_pinned(cache: &Path, links: &[&SourceLink]) {
    let keep: HashSet<String> = links.iter().map(|link| link.cache_key()).collect();
    let Ok(entries) = fs::read_dir(pinned_checkouts_dir(cache)) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_str().is_none_or(|name| !keep.contains(name)) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Deletes the checkouts of sources no longer in `links`. Callers hold the build lock.
pub(super) fn prune_checkouts(cache: &Path, links: &[SourceLink]) {
    let keep: HashSet<String> = links.iter().map(SourceLink::cache_key).collect();
    let Ok(entries) = fs::read_dir(checkouts_dir(cache)) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_str().is_none_or(|name| !keep.contains(name)) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Whether `cache` holds checkouts that [`prune_checkouts`] would delete.
pub(super) fn has_stale_checkouts(cache: &Path, links: &[SourceLink]) -> bool {
    let keep: HashSet<String> = links.iter().map(SourceLink::cache_key).collect();
    fs::read_dir(checkouts_dir(cache)).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.file_name().to_str().is_none_or(|name| !keep.contains(name)))
    })
}

/// Shallow-fetches `link` into its checkout under `cache` and reads what it holds. Setting `cancel`
/// stops the fetch.
pub(super) fn fetch(
    cache: &Path,
    link: &SourceLink,
    github_token: bool,
    cancel: &AtomicBool,
) -> Result<FetchedSource> {
    let checkout = checkout_dir(cache, link);
    let commit = sync(&checkout, link, github_token, cancel)?;
    read_checkout(&checkout, link, commit)
}

/// Isolates a `git` subprocess from inherited repo environment variables and, when `ceiling` is
/// set, prevents git from walking up into a parent repository (such as `$HOME/.git`).
pub(super) fn isolate_git_env(cmd: &mut Command, ceiling: Option<&Path>) {
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ] {
        cmd.env_remove(var);
    }
    if let Some(dir) = ceiling {
        cmd.env("GIT_CEILING_DIRECTORIES", dir);
    }
}

/// Completion marker written inside `.git/` only after a sync (fetch, checkout, clean) finishes.
/// Deleted before any mutation so an interrupted or failed sync is never mistaken for up-to-date.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SyncMarker {
    pub commit: String,
    /// `Some(dirs)` for a completed sparse checkout, `None` for a completed full checkout.
    #[serde(default)]
    pub dirs: Option<Vec<String>>,
}

pub(super) fn clear_sync_marker(checkout: &Path) {
    let _ = fs::remove_file(checkout.join(".git").join(SYNC_MARKER));
}

pub(super) fn read_sync_marker(checkout: &Path) -> Option<SyncMarker> {
    let text = fs::read_to_string(checkout.join(".git").join(SYNC_MARKER)).ok()?;
    serde_json::from_str(&text).ok()
}

pub(super) fn write_sync_marker(checkout: &Path, commit: &str, dirs: Option<Vec<String>>) -> Result<()> {
    let git_dir = checkout.join(".git");
    let marker_path = git_dir.join(SYNC_MARKER);
    let tmp_path = git_dir.join(format!("{SYNC_MARKER}.tmp"));
    let body = serde_json::to_vec(&SyncMarker { commit: commit.to_owned(), dirs })
        .context("serializing sync marker")?;
    fs::write(&tmp_path, body).with_context(|| tmp_path.display().to_string())?;
    fs::rename(&tmp_path, &marker_path).with_context(|| marker_path.display().to_string())?;
    Ok(())
}

/// Runs `git` in `checkout` isolated from inherited repo env vars, distinguishing between "git
/// could not be spawned" (`Err`) and "git ran and succeeded/failed" (`Ok(status_ok, stdout)`).
fn probe_git(checkout: &Path, args: &[&str]) -> io::Result<(bool, String)> {
    let mut cmd = Command::new("git");
    cmd.current_dir(checkout).args(args).stdin(Stdio::null());
    isolate_git_env(&mut cmd, checkout.parent());
    let output = cmd.output()?;
    Ok((output.status.success(), String::from_utf8_lossy(&output.stdout).into_owned()))
}

/// Whether `checkout` holds a valid non-bare git repository whose `.git` directory is inside
/// `checkout` itself (not a parent repo) and whose index, if present, can be read.
/// Returns `None` if `git` itself could not be executed (so a missing `git` binary never wipes a
/// healthy checkout).
pub(super) fn check_checkout_valid(checkout: &Path) -> Option<bool> {
    let dot_git = checkout.join(".git");
    if !dot_git.is_dir() {
        return Some(false);
    }
    let Ok(expected_git) = dot_git.canonicalize() else {
        return Some(false);
    };
    let (ok, resolved_git) = probe_git(checkout, &["rev-parse", "--git-dir"]).ok()?;
    if !ok {
        return Some(false);
    }
    let resolved_path = Path::new(resolved_git.trim());
    let abs_git = if resolved_path.is_absolute() {
        resolved_path.to_path_buf()
    } else {
        checkout.join(resolved_path)
    };
    let Ok(actual_git) = abs_git.canonicalize() else {
        return Some(false);
    };
    if actual_git != expected_git {
        return Some(false);
    }
    let (ok, inside) = probe_git(checkout, &["rev-parse", "--is-inside-work-tree"]).ok()?;
    if !ok || inside.trim() != "true" {
        return Some(false);
    }
    if dot_git.join("index").exists() {
        let (ok, _) = probe_git(checkout, &["ls-files", "--", "."]).ok()?;
        if !ok {
            return Some(false);
        }
    }
    Some(true)
}

/// Whether `checkout` is confirmed valid (returns `false` on either invalid repo or missing `git`).
pub(super) fn is_valid_checkout(checkout: &Path) -> bool {
    check_checkout_valid(checkout) == Some(true)
}

/// Ensures `checkout` is a valid, initialized git repository with no leftover lock files. If an
/// existing `.git` is confirmed invalid or has a corrupt index, wipes `checkout` and
/// re-initializes cleanly.
pub(super) fn prepare_checkout(checkout: &Path) -> Result<()> {
    let dot_git = checkout.join(".git");
    if dot_git.exists() {
        clear_interrupted_git(checkout);
        if check_checkout_valid(checkout) == Some(false) {
            let _ = fs::remove_dir_all(checkout);
        }
    }
    fs::create_dir_all(checkout).with_context(|| checkout.display().to_string())?;
    if !checkout.join(".git").exists() {
        git_run(checkout, &["init", "-q"], false)?;
    }
    clear_interrupted_git(checkout);
    Ok(())
}

/// Whether `why` looks like local repository/index corruption rather than a cancellation, timeout,
/// or network/remote failure.
pub(super) fn looks_like_local_corruption(why: &anyhow::Error) -> bool {
    if super::is_cancelled(why) {
        return false;
    }
    let msg = format!("{why:#}").to_ascii_lowercase();
    if msg.contains("stopped") || msg.contains("timed out") {
        return false;
    }
    [
        "index file smaller than expected",
        "bad signature",
        "index file corrupt",
        "bad shallow",
        "corrupt",
        "not a git repository",
        "bad object",
        "loose object",
        "inflate returned",
        "failed to read object",
        "unable to read tree",
        "unable to read sha1",
        "unable to read index",
    ]
    .iter()
    .any(|needle| msg.contains(needle))
}

/// Fetches `link`'s ref into `checkout` and checks it out, returning the commit. `github_token`
/// says whether `gh` has a token to authenticate GitHub fetches with; setting `cancel` stops the
/// fetch.
pub(super) fn sync(
    checkout: &Path,
    link: &SourceLink,
    github_token: bool,
    cancel: &AtomicBool,
) -> Result<String> {
    sync_with_progress(checkout, link, github_token, cancel, &mut |_, _| {})
}

/// Like [`sync`], also reporting parsed `git fetch --progress` updates.
pub(super) fn sync_with_progress(
    checkout: &Path,
    link: &SourceLink,
    github_token: bool,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(String, Option<f32>),
) -> Result<String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    let attempt = |on_progress: &mut dyn FnMut(String, Option<f32>)| -> Result<String> {
        prepare_checkout(checkout)?;
        clear_sync_marker(checkout);
        let want = if link.git_ref.is_empty() { "HEAD" } else { link.git_ref.as_str() };
        let use_gh = matches!(link.host, Host::GitHub { .. }) && github_token;
        let url = link.fetch_url();
        fetch_streamed(checkout, &fetch_args(link, &url, want), use_gh, cancel, on_progress)
            .with_context(|| format!("could not fetch {}", link.label()))?;
        git_run(checkout, &guarded(&["checkout", "-q", "--force", "--detach", "FETCH_HEAD"]), false)?;
        git_run(checkout, &guarded(&["clean", "-q", "-ffdx"]), false)?;
        let head = git_output(checkout, &["rev-parse", "HEAD"])?.trim().to_owned();
        write_sync_marker(checkout, &head, None)?;
        Ok(head)
    };
    match attempt(on_progress) {
        Ok(head) => Ok(head),
        Err(why) if !cancel.load(Ordering::Relaxed) && looks_like_local_corruption(&why) => {
            let _ = fs::remove_dir_all(checkout);
            attempt(on_progress)
        }
        Err(why) => Err(why),
    }
}

/// `args` with [`GIT_GUARDS`] in front.
pub(super) fn guarded<'a>(args: &[&'a str]) -> Vec<&'a str> {
    GIT_GUARDS.iter().copied().chain(args.iter().copied()).collect()
}

/// The `git` arguments that shallow-fetch `want` from `url`. A Radicle seed's answer is never
/// followed elsewhere, so a seed or forge cannot send the fetch to this computer or its network.
/// GitHub keeps git's default, which follows the redirect of a renamed repository.
fn fetch_args<'a>(link: &SourceLink, url: &'a str, want: &'a str) -> Vec<&'a str> {
    let mut args = Vec::new();
    if !link.is_github() {
        args.extend(["-c", "http.followRedirects=false"]);
    }
    args.extend(["fetch", "--progress", "--depth", "1", "--no-tags", "--", url, want]);
    args
}

/// Removes regular files under `dir` matching `is_leftover`, walking real subdirectories when
/// `recursive` is set (never following symlinks).
fn remove_leftovers(dir: &Path, recursive: bool, is_leftover: fn(&str) -> bool) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_file() {
            if entry.file_name().to_str().is_some_and(is_leftover) {
                let _ = fs::remove_file(entry.path());
            }
        } else if recursive && kind.is_dir() {
            remove_leftovers(&entry.path(), true, is_leftover);
        }
    }
}

/// Removes what a git command that was killed leaves in `checkout`: lock files (`shallow.lock`,
/// `index.lock`, `FETCH_HEAD.lock`, ref locks, …), which make every later fetch fail, and
/// half-written packs. Callers hold the build lock, so no git command is running in it.
pub(super) fn clear_interrupted_git(checkout: &Path) {
    let git = checkout.join(".git");
    remove_leftovers(&git, false, |name| name.ends_with(".lock"));
    remove_leftovers(&git.join("refs"), true, |name| name.ends_with(".lock"));
    remove_leftovers(&git.join("objects").join("pack"), false, |name| name.starts_with("tmp_"));
}

/// Waits briefly until no process remains in `group` (`-pgid`) so lock cleanup doesn't race with
/// dying descendants (`git-remote-http`, lazy blob `git fetch`).
fn wait_group_gone(group: i32, limit: Duration) {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        // SAFETY: `kill(group, 0)` checks group existence without sending a signal.
        let rc = unsafe { libc::kill(group, 0) };
        if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Stops `child` and every process it started (git runs `git-remote-http`, which holds the
/// connection): first asking, so git removes its lock files, then by force.
pub(super) fn stop_group(child: &mut Child) {
    let Ok(group) = i32::try_from(child.id()).map(|pid| -pid) else {
        let _ = child.kill();
        let _ = child.wait();
        return;
    };
    // SAFETY: `kill` takes a process group id and a signal number, with no pointers. The group is
    // the one `child` leads (spawned with `process_group(0)`), and `child` is not reaped before the
    // final signal unless it exited, so the id names no unrelated group.
    unsafe { libc::kill(group, libc::SIGTERM) };
    let grace = Instant::now() + Duration::from_secs(2);
    while Instant::now() < grace && matches!(child.try_wait(), Ok(None)) {
        std::thread::sleep(Duration::from_millis(20));
    }
    // SAFETY: as above; a group that is already gone only makes `kill` fail with ESRCH.
    unsafe { libc::kill(group, libc::SIGKILL) };
    let _ = child.wait();
    wait_group_gone(group, Duration::from_millis(500));
}

/// Tracks an active fetch process group in [`ACTIVE_PGIDS`] and runs a tiny async-signal-safe
/// pipe watchdog child so that even if PengVIn is `SIGKILL`ed or crashes, the entire git process
/// group (including `git-remote-http` and lazy-blob child fetches) is terminated immediately.
pub(super) struct GroupWatchdog {
    pgid: i32,
    /// `(watchdog_pid, write_fd)` while armed; cleared once disarmed and reaped.
    watchdog: Option<(libc::pid_t, i32)>,
}

impl GroupWatchdog {
    pub(super) fn start(pgid: i32) -> Self {
        if let Ok(mut active) = ACTIVE_PGIDS.lock() {
            active.push(pgid);
        }
        let watchdog = Self::spawn_watchdog(pgid);
        Self { pgid, watchdog }
    }

    fn spawn_watchdog(pgid: i32) -> Option<(libc::pid_t, i32)> {
        let mut fds = [-1i32; 2];
        // SAFETY: `fds` is a valid 2-int buffer; `O_CLOEXEC` prevents any concurrent spawn on
        // another thread from inheriting the write end and keeping the pipe open after death.
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return None;
        }
        let [read_fd, write_fd] = fds;
        // SAFETY: The child executes only POSIX async-signal-safe syscalls (`close`, `read`,
        // `kill`, `nanosleep`, `_exit`) with no heap allocation, mutexes, or Rust panics.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            // SAFETY: closing valid pipe fds after failed fork.
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
            }
            return None;
        }
        if pid == 0 {
            // SAFETY: async-signal-safe syscalls only until `_exit(0)`.
            // 1. `setsid()` detaches from the launcher's process group/session so terminal SIGINT
            //    or SIGHUP does not kill the watchdog before it can clean up `-pgid`.
            // 2. `dup2(read_fd, 0)` + `close_range(1, MAX)` closes every inherited fd other than
            //    our own pipe read end — including `BuildLock`, display/GPU fds, and any sibling
            //    watchdog's pipe write end (preventing concurrent-fetch deadlocks).
            unsafe {
                libc::setsid();
                if read_fd != 0 {
                    libc::dup2(read_fd, 0);
                }
                if libc::syscall(libc::SYS_close_range, 1u32, u32::MAX, 0u32) != 0 {
                    let max_fd = libc::sysconf(libc::_SC_OPEN_MAX);
                    let limit = if max_fd > 1 && max_fd <= 65_536 { max_fd as i32 } else { 4096 };
                    for fd in 1..limit {
                        libc::close(fd);
                    }
                }
                let mut byte = 0u8;
                let n = loop {
                    let rc = libc::read(0, (&raw mut byte).cast::<libc::c_void>(), 1);
                    if rc < 0 {
                        let err = *libc::__errno_location();
                        if err == libc::EINTR {
                            continue;
                        }
                    }
                    break rc;
                };
                libc::close(0);
                // EOF (`n == 0`) means the parent died without disarming us: kill the whole group.
                if n == 0 && pgid > 0 {
                    let group = -pgid;
                    libc::kill(group, libc::SIGTERM);
                    let tick = libc::timespec { tv_sec: 0, tv_nsec: 20_000_000 };
                    for _ in 0..10 {
                        if libc::kill(group, 0) != 0 {
                            break;
                        }
                        libc::nanosleep(&raw const tick, std::ptr::null_mut());
                    }
                    libc::kill(group, libc::SIGKILL);
                }
                libc::_exit(0);
            }
        }
        // SAFETY: parent closes the read end; `write_fd` stays open until `finish`/`drop`.
        unsafe { libc::close(read_fd) };
        Some((pid, write_fd))
    }

    pub(super) fn finish(&mut self) {
        // Disarm and reap the watchdog BEFORE removing `pgid` from `ACTIVE_PGIDS` so
        // `shutdown_fetches()` never sees an empty list while a watchdog is still armed.
        if let Some((pid, write_fd)) = self.watchdog.take() {
            let disarm = b'K';
            // SAFETY: writing 1 byte disarms the watchdog so it exits without signalling `pgid`,
            // then closing `write_fd` and reaping `pid` prevents zombies.
            unsafe {
                let _ = libc::write(write_fd, (&raw const disarm).cast::<libc::c_void>(), 1);
                libc::close(write_fd);
                let mut status = 0i32;
                while libc::waitpid(pid, &raw mut status, 0) < 0 {
                    if io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                        break;
                    }
                }
            }
        }
        if let Ok(mut active) = ACTIVE_PGIDS.lock()
            && let Some(pos) = active.iter().position(|&p| p == self.pgid)
        {
            active.swap_remove(pos);
        }
    }
}

impl Drop for GroupWatchdog {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Terminates every currently active bounded git fetch process group (used on final launcher exit
/// so no `git-remote-http` descendants outlive the launcher).
pub(crate) fn shutdown_fetches() {
    let pgids: Vec<i32> = ACTIVE_PGIDS.lock().map(|g| g.clone()).unwrap_or_default();
    if pgids.is_empty() {
        return;
    }
    for &pgid in &pgids {
        if pgid > 0 {
            // SAFETY: `pgid` was registered by a live `GroupWatchdog` for a `process_group(0)` child.
            unsafe { libc::kill(-pgid, libc::SIGTERM) };
        }
    }
    let deadline = Instant::now() + Duration::from_millis(500);
    while Instant::now() < deadline {
        if ACTIVE_PGIDS.lock().is_ok_and(|g| g.is_empty()) {
            return;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let remaining: Vec<i32> = ACTIVE_PGIDS.lock().map(|g| g.clone()).unwrap_or_default();
    for pgid in remaining {
        if pgid > 0 {
            // SAFETY: as above; force-kill any group that ignored SIGTERM before exit.
            unsafe { libc::kill(-pgid, libc::SIGKILL) };
            wait_group_gone(-pgid, Duration::from_millis(200));
        }
    }
}

/// Picks the most informative error line from git's stderr (preferring the first `fatal:` or
/// `error:` line over trailing continuation lines like `"and the repository exists."`).
fn extract_git_error(stderr: &str) -> &str {
    stderr
        .lines()
        .map(str::trim)
        .find(|line| {
            let lower = line.to_ascii_lowercase();
            lower.starts_with("fatal:") || lower.starts_with("error:")
        })
        .or_else(|| stderr.lines().rev().map(str::trim).find(|line| !line.is_empty()))
        .unwrap_or("git fetch failed")
}

/// Strips ANSI CSI escape sequences (such as git's `\x1b[K` clear-to-EOL) from a line.
fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// Parses a single `\r`/`\n`-delimited line from `git fetch --progress` or `git checkout --progress`
/// stderr.
///
/// Setup phases (`Enumerating`, `Counting`, `Compressing`) report an indeterminate fraction
/// (`None`) so the progress bar does not jump from 0% to 100% repeatedly before transfer.
pub(super) fn parse_git_progress(line: &str) -> Option<(String, Option<f32>)> {
    let stripped = strip_ansi(line);
    let mut text = stripped.trim();
    if let Some(rest) = text.strip_prefix("remote:") {
        text = rest.trim();
    }
    if let Some(rest) = text.strip_suffix(", done.") {
        text = rest.trim();
    }
    const INDETERMINATE: [&str; 3] = [
        "Enumerating objects:",
        "Counting objects:",
        "Compressing objects:",
    ];
    if INDETERMINATE.iter().any(|prefix| text.starts_with(prefix)) {
        return Some((text.to_owned(), None));
    }
    const DETERMINATE: [&str; 3] = [
        "Receiving objects:",
        "Resolving deltas:",
        "Updating files:",
    ];
    for prefix in DETERMINATE {
        if let Some(rest) = text.strip_prefix(prefix) {
            let fraction = rest
                .trim_start()
                .split_once('%')
                .and_then(|(num, _)| num.trim().parse::<u32>().ok())
                .map(|pct| (pct.min(100) as f32) / 100.0);
            return Some((text.to_owned(), fraction));
        }
    }
    None
}

fn progress_stage_prefix(text: &str) -> &str {
    text.split_once(':').map_or(text, |(prefix, _)| prefix)
}

/// Runs a git command that may talk to the network with [`GIT_GUARDS`], streaming parsed
/// `--progress` updates from stderr, stopping it after [`FETCH_TIMEOUT`], once `cancel` is set, or
/// if the launcher process exits/dies.
pub(super) fn fetch_streamed(
    cwd: &Path,
    args: &[&str],
    use_gh_credential: bool,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(String, Option<f32>),
) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow::Error::new(Cancelled));
    }
    let mut cmd = Command::new("git");
    cmd.current_dir(cwd).env("GIT_TERMINAL_PROMPT", "0").args(GIT_GUARDS);
    isolate_git_env(&mut cmd, cwd.parent());
    // Tests fetch only from this computer, never through a proxy set for the user's own fetches.
    #[cfg(test)]
    for var in ["http_proxy", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"] {
        cmd.env_remove(var);
    }
    if use_gh_credential {
        cmd.args(["-c", "credential.helper=!gh auth git-credential"]);
    }
    let parent_pid = std::process::id();
    // SAFETY: `pre_exec` runs between `fork` and `exec` and calls only async-signal-safe libc
    // syscalls (`prctl`, `getppid`, `raise`). `PR_SET_PDEATHSIG` asks the kernel to signal the
    // direct `git` child on parent death, complementing `GroupWatchdog` (which signals the whole
    // process group including `git-remote-http` descendants).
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
        .args(args)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("git")?;
    let mut watchdog = i32::try_from(child.id()).ok().map(GroupWatchdog::start);

    let stderr = child.stderr.take().context("git stderr")?;
    let (tx, rx) = mpsc::channel::<(String, Option<f32>)>();
    let reader = std::thread::spawn(move || {
        const MAX_ERR_BYTES: usize = 64 << 10;
        let mut reader = stderr;
        let mut buf = [0u8; 4096];
        let mut line_buf = Vec::<u8>::new();
        let mut err_buf = String::new();
        let mut handle_line = |raw: &[u8]| {
            if raw.is_empty() {
                return;
            }
            let text = String::from_utf8_lossy(raw);
            if let Some(parsed) = parse_git_progress(&text) {
                let _ = tx.send(parsed);
            } else {
                let trimmed = text.trim();
                if !trimmed.is_empty() && err_buf.len() < MAX_ERR_BYTES {
                    if !err_buf.is_empty() {
                        err_buf.push('\n');
                    }
                    let room = MAX_ERR_BYTES - err_buf.len();
                    let take = trimmed.len().min(room);
                    let end = trimmed.floor_char_boundary(take);
                    err_buf.push_str(&trimmed[..end]);
                }
            }
        };
        while let Ok(n) = reader.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                if b == b'\r' || b == b'\n' {
                    handle_line(&line_buf);
                    line_buf.clear();
                } else {
                    line_buf.push(b);
                }
            }
        }
        handle_line(&line_buf);
        err_buf
    });

    let deadline = Instant::now() + FETCH_TIMEOUT;
    let mut last_emit: Option<Instant> = None;
    let mut last_stage = String::new();
    let mut pending: Option<(String, Option<f32>)> = None;
    let emit_interval = Duration::from_millis(150);

    let mut drain = |flush: bool| {
        while let Ok(update) = rx.try_recv() {
            let stage = progress_stage_prefix(&update.0);
            let immediate = stage != last_stage
                || update.1 == Some(1.0)
                || last_emit.is_none_or(|t| t.elapsed() >= emit_interval);
            if immediate {
                last_stage = stage.to_owned();
                last_emit = Some(Instant::now());
                pending = None;
                on_progress(update.0, update.1);
            } else {
                pending = Some(update);
            }
        }
        if let Some(update) = pending.take() {
            if flush || last_emit.is_none_or(|t| t.elapsed() >= emit_interval) {
                last_stage = progress_stage_prefix(&update.0).to_owned();
                last_emit = Some(Instant::now());
                on_progress(update.0, update.1);
            } else {
                pending = Some(update);
            }
        }
    };

    let status = loop {
        drain(false);
        if let Some(status) = child.try_wait().context("git")? {
            break status;
        }
        if cancel.load(Ordering::Relaxed) {
            stop_group(&mut child);
            if let Some(w) = watchdog.as_mut() {
                w.finish();
            }
            let _ = reader.join();
            clear_interrupted_git(cwd);
            return Err(anyhow::Error::new(Cancelled));
        }
        if Instant::now() >= deadline {
            stop_group(&mut child);
            if let Some(w) = watchdog.as_mut() {
                w.finish();
            }
            let _ = reader.join();
            clear_interrupted_git(cwd);
            bail!("timed out after {} minutes", FETCH_TIMEOUT.as_secs() / 60);
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if let Some(w) = watchdog.as_mut() {
        w.finish();
    }
    let err_buf = reader.join().unwrap_or_default();
    if !status.success() {
        clear_interrupted_git(cwd);
        bail!("{}", extract_git_error(&err_buf));
    }
    drain(true);
    Ok(())
}

/// `path` resolved, provided it exists and stays inside `base` once symlinks are followed.
pub(super) fn contained(base: &Path, path: &Path) -> Result<PathBuf> {
    let base = base.canonicalize().with_context(|| base.display().to_string())?;
    let real = path.canonicalize().with_context(|| path.display().to_string())?;
    ensure!(real.starts_with(&base), "{} points outside its repository.", path.display());
    Ok(real)
}

/// Whether anything (a file, folder or dangling symlink) is at `path`.
fn present(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

/// Reads the text file `path` inside `base`, refusing one larger than `limit` bytes.
fn read_contained(base: &Path, path: &Path, limit: u64) -> Result<String> {
    let real = contained(base, path)?;
    let file = File::open(&real).with_context(|| path.display().to_string())?;
    let meta = file.metadata().with_context(|| path.display().to_string())?;
    ensure!(meta.is_file(), "{} is not a file.", path.display());
    ensure!(meta.len() <= limit, "{} is larger than {} KiB.", path.display(), limit >> 10);
    let mut text = String::new();
    file.take(limit).read_to_string(&mut text).with_context(|| path.display().to_string())?;
    Ok(text)
}

pub(super) fn read_checkout(checkout: &Path, link: &SourceLink, commit: String) -> Result<FetchedSource> {
    let root = if link.subpath.is_empty() { checkout.to_path_buf() } else { checkout.join(&link.subpath) };
    ensure!(present(&root), "{} has no folder {}.", link.label(), link.subpath);
    let root_real = contained(checkout, &root)?;
    ensure!(root_real.is_dir(), "{} has no folder {}.", link.label(), link.subpath);

    let catalog_file = root.join(CATALOG_FILE);
    let (contents, mut catalog) = if present(&catalog_file) {
        let text = read_contained(checkout, &catalog_file, MAX_CATALOG_BYTES)?;
        (Contents::Catalog, Catalog::parse(&text).with_context(|| link.label())?)
    } else if present(&root.join(MANIFEST_FILE)) {
        (Contents::SingleMod, single_mod_catalog(checkout, &root, link)?)
    } else {
        bail!("{} has no {CATALOG_FILE} or {MANIFEST_FILE}.", link.label());
    };

    for item in &mut catalog.mods {
        // The tree is always read from the checkout, never taken from the catalog. A mod with a
        // source link builds from another repository, at the commit its link names.
        if item.source_link.is_none() {
            item.source_tree = if item.path.is_empty() { String::new() } else { tree_oid(checkout, &root, &item.path).unwrap_or_default() };
        }
    }
    Ok(FetchedSource { commit, root, contents, catalog })
}

/// The git tree OID of the folder `path` (relative to `root`, inside repository `repo`) at `HEAD`,
/// if it is a folder.
pub(super) fn tree_oid(repo: &Path, root: &Path, path: &str) -> Option<String> {
    let run = |args: &[&str]| -> Option<String> {
        let mut cmd = Command::new("git");
        cmd.current_dir(root).args(args).stdin(Stdio::null());
        isolate_git_env(&mut cmd, repo.parent());
        let output = cmd.output().ok()?;
        output.status.success().then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let spec = if path == "." { "HEAD:./".to_owned() } else { format!("HEAD:./{path}") };
    let oid = run(&["rev-parse", "--verify", "-q", &spec])?;
    let oid = oid.trim();
    let tree = run(&["rev-parse", "--verify", "-q", &format!("{oid}^{{tree}}")])?;
    (tree.trim() == oid).then(|| oid.to_owned())
}

#[derive(Deserialize, Default)]
struct CargoManifest {
    #[serde(default)]
    package: Option<CargoPackage>,
    #[serde(default, rename = "build-dependencies")]
    build_dependencies: toml::Table,
}

#[derive(Deserialize, Default)]
struct CargoPackage {
    #[serde(default)]
    name: String,
}

fn mod_id_from(name: &str) -> String {
    let id: String = name
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c.to_ascii_lowercase() } else { '-' })
        .collect();
    id.trim_matches('-').to_owned()
}

/// Lists the one mod at `root` (its `mod.toml` and Cargo source) as a catalog of one.
fn single_mod_catalog(checkout: &Path, root: &Path, link: &SourceLink) -> Result<Catalog> {
    let text = read_contained(checkout, &root.join(MANIFEST_FILE), MAX_MANIFEST_BYTES)?;
    let manifest = Manifest::for_install(&text).map_err(|why| anyhow::anyhow!("{}: {why}.", link.label()))?;
    let cargo_toml = root.join("Cargo.toml");
    ensure!(
        present(&cargo_toml),
        "{} has a {MANIFEST_FILE} but no Cargo.toml to build it from.",
        link.label()
    );
    let cargo: CargoManifest = toml::from_str(&read_contained(checkout, &cargo_toml, MAX_MANIFEST_BYTES)?)
        .unwrap_or_default();
    let name = manifest.name.as_deref().map(str::trim).filter(|n| !n.is_empty());

    let folder_name = link.subpath.rsplit('/').next().filter(|s| !s.is_empty());
    let repo_name = match &link.host {
        Host::GitHub { repo, .. } | Host::GtaHub { repo, .. } => Some(repo.as_str()),
        Host::Radicle { .. } => None,
    };
    let id = folder_name
        .or(repo_name)
        .map(mod_id_from)
        .filter(|id| !id.is_empty())
        .or_else(|| cargo.package.as_ref().map(|p| mod_id_from(&p.name)).filter(|id| !id.is_empty()))
        .or_else(|| name.map(mod_id_from).filter(|id| !id.is_empty()))
        .with_context(|| format!("could not name the mod in {}", link.label()))?;
    ensure!(is_safe_segment(&id), "invalid mod id {id:?}");
    ensure!(
        is_safe_segment(&manifest.library) && manifest.library.ends_with(".so"),
        "{MANIFEST_FILE} in {}: library must be a .so file name, not {:?}.",
        link.label(),
        manifest.library
    );
    for dep in &manifest.requires {
        ensure!(is_safe_segment(dep), "invalid dependency id {dep:?}");
    }

    let cxx = ["cc", "cxx", "cxx-build", "cmake"]
        .iter()
        .any(|dep| cargo.build_dependencies.contains_key(*dep));
    let item = CatalogMod {
        name: name.map_or_else(|| id.clone(), str::to_owned),
        id,
        version: manifest.version,
        author: manifest.author,
        category: "Added".to_owned(),
        summary: manifest.description,
        library: manifest.library,
        path: ".".to_owned(),
        cxx,
        requires: manifest.requires,
        upstream: link.web_url(),
        ..CatalogMod::default()
    };
    Ok(Catalog { schema_version: 1, mods: vec![item], ..Catalog::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_or_unsafe_links() {
        let rid = "z3gqcJUoA1n9HaHKufZs5FCSGazv5";
        for bad in [
            "",
            "https://gitlab.com/a/b",
            "https://github.com/a",
            "https://github.com/a/b/issues/3",
            "https://github.com/a/b/tree/--upload-pack=x",
            "https://github.com/a/b/tree/main/../../etc",
            "https://github.com/../b",
            "https://github.com/%65xample/project",
            "rad:notarid",
            "rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5/extra",
            "https://github.com/a/b c",
            &format!("file:///{rid}"),
            &format!("ssh://seed.example.org/{rid}"),
            &format!("ext::sh/{rid}"),
            &format!("https://a..b/{rid}"),
            &format!("https://host:notaport/{rid}"),
            &format!("https://host:0/{rid}"),
            &format!("https://-host/{rid}"),
        ] {
            assert!(SourceLink::parse(bad).is_err(), "{bad:?} should be rejected");
        }
        // Seeds on this computer or a private network, in every form curl reads as an address.
        for seed in [
            "localhost",
            "LOCALHOST:8080",
            "seed.localhost",
            "127.0.0.1",
            "127.1",
            "2130706433",
            "0x7f.0.0.1",
            "0x7f000001",
            "0177.0.0.1",
            "0.0.0.0",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.10:8776",
            "169.254.169.254",
            "100.64.0.1",
            "192.0.0.8",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "[::1]",
            "[fd00::1]",
            "[fe80::1]",
            "[::ffff:127.0.0.1]",
            "[::ffff:7f00:1]",
        ] {
            for link in [
                format!("https://{seed}/{rid}.git"),
                format!("https://app.radicle.xyz/nodes/{seed}/rad:{rid}"),
            ] {
                assert!(SourceLink::parse(&link).is_err(), "{link:?} should be rejected");
            }
        }
        assert!(SourceLink::parse("https://git.gtahub.st/pengvin-community/pengvin-community-mods").unwrap().is_builtin());
        assert!(SourceLink::parse(&format!("rad:{RADICLE_RID}")).unwrap().is_builtin());
    }

    #[test]
    fn a_broken_sources_file_is_reported_and_left_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("mod-sources.toml");
        let broken = "sources = [\"https://github.com/a/b\",\n";
        fs::write(&file, broken).unwrap();
        assert!(load_from(&file).is_err());
        assert!(add_to(&file, "https://github.com/c/d").is_err());
        assert!(remove_from(&file, "https://github.com/a/b").is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), broken);

        // A line that no longer parses is set aside with why, and survives adding and removing
        // others. Duplicates and PengVIn's own repo are not listed, and are not problems.
        fs::write(
            &file,
            "sources = ['gitlab.com/x/y', 'https://github.com/a/b', 'github.com/A/B', 'https://git.gtahub.st/pengvin-community/pengvin-community-mods']\n",
        )
        .unwrap();
        let loaded = load_from(&file).unwrap();
        let listed: Vec<String> = loaded.links.iter().map(SourceLink::canonical).collect();
        assert_eq!(listed, ["https://github.com/a/b"]);
        assert_eq!(loaded.left_out.len(), 1, "{:?}", loaded.left_out);
        assert!(loaded.left_out[0].contains("gitlab.com/x/y"), "{:?}", loaded.left_out);
        add_to(&file, "https://github.com/c/d").unwrap();
        remove_from(&file, "https://github.com/A/B").unwrap();
        assert_eq!(
            read_raw(&file).unwrap(),
            ["gitlab.com/x/y", "https://git.gtahub.st/pengvin-community/pengvin-community-mods", "https://github.com/c/d"]
        );
    }
}

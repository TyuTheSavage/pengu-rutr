use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{ObjectStore, catalog, idle_directory, receipts::Stages};

type Key = [u8; 32];
type Inode = (u64, u64);

#[derive(Default)]
struct Group {
    names: Vec<PathBuf>,
    bytes: u64,
    value: u64,
    protected: bool,
    active: Option<Key>,
}

pub(super) struct Active {
    stages: std::sync::Arc<Stages>,
    dirs: [File; 3],
}

impl Active {
    pub(super) fn of(store: &ObjectStore) -> Option<Self> {
        let stages = store.catalog.as_ref()?.receipts.stages.clone();
        if stages.retired().is_empty() {
            return None;
        }
        let lease = |i: usize| store.leases[i].as_ref()?.try_clone().ok();
        Some(Self { stages, dirs: [lease(0)?, lease(1)?, lease(2)?] })
    }

    fn exclusive(self) -> Option<Self> {
        self.dirs.iter().all(|dir| dir.try_lock().is_ok()).then_some(self)
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        for dir in &self.dirs {
            let _ = dir.lock_shared();
        }
    }
}

fn directories(base: &Path) -> Vec<(String, Vec<PathBuf>)> {
    let mut found: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for file in std::fs::read_dir(base).into_iter().flatten().flatten() {
        if !file.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let Ok(name) = file.file_name().into_string() else {
            continue;
        };
        let id = name.strip_suffix("-merged").unwrap_or(&name);
        if id != name && !id.starts_with("v2-") {
            continue;
        }
        if id == "translations-v1"
            || ["v1-", "v2-", "spirv-v1-"].iter().any(|p| {
                id.strip_prefix(p)
                    .is_some_and(|s| s.len() == 16 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            })
        {
            found.entry(id.to_string()).or_default().push(file.path());
        }
    }
    found.into_iter().collect()
}

fn priority(used: u64, cost: u64, count: u64, now: u64) -> u64 {
    let age = now.saturating_sub(used) / 3600;
    (1_000 + cost.min(120_000_000))
        .saturating_mul(count.min(100) + 1)
        .saturating_mul(1000)
        / (age + 1)
}

pub(super) fn last_size(base: &Path) -> Option<u64> {
    let bytes = std::fs::read(base.join("budget.bin")).ok()?;
    Some(u64::from_le_bytes(bytes.get(8..)?.try_into().ok()?))
}

pub(super) fn maintain(base: &Path, open: &[String], limit: u64, active: Option<Active>) {
    let last = base.join("budget.bin");
    if last
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|t| t.as_secs() < 600)
        && std::fs::read(&last).is_ok_and(|bytes| bytes.len() == 16 && bytes[..8] == limit.to_le_bytes())
    {
        return;
    }
    prune(base, open, limit, active);
}

pub(super) fn prune(base: &Path, open: &[String], limit: u64, current: Option<Active>) {
    let Some(_guard) = idle_directory(base) else { return };
    let now = SystemTime::now();
    for name in open {
        let _ = File::open(base.join(name)).and_then(|f| f.set_modified(now));
    }
    let now = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let stats = catalog::priorities(base);
    let mut groups: HashMap<Inode, Group> = HashMap::new();
    let mut idle = Vec::new();
    let mut leases = Vec::new();
    let mut total = 0;
    for (name, dirs) in directories(base) {
        let active = open.contains(&name);
        let lock = (!active)
            .then(|| dirs.iter().map(|d| idle_directory(d)).collect::<Option<Vec<_>>>())
            .flatten();
        let protected = lock.is_none();
        if let Some(lock) = lock {
            leases.extend(lock);
            if name.starts_with("v1-") {
                for path in dirs {
                    let _ = std::fs::remove_dir_all(path);
                }
                continue;
            }
        }
        let mut pending = dirs.clone();
        while let Some(path) = pending.pop() {
            let recent = path.metadata().map_or(0, |m| m.mtime().max(0) as u64);
            for entry in path.read_dir().into_iter().flatten().flatten() {
                let Ok(meta) = entry.metadata() else { continue };
                if meta.is_dir() {
                    pending.push(entry.path());
                    continue;
                }
                if !meta.is_file() {
                    continue;
                }
                let file = entry.path();
                let Some(ext) = file.extension() else { continue };
                if ext != "sobj" && ext != "zst" {
                    continue;
                }
                let group = groups.entry((meta.dev(), meta.ino())).or_insert_with(|| {
                    let bytes = meta.blocks() * 512;
                    total += bytes;
                    Group {
                        bytes,
                        ..Group::default()
                    }
                });
                let key = file
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| blake3::Hash::from_hex(s).ok());
                let (used, cost, hits) = key.and_then(|key| stats.get(key.as_bytes()).copied()).unwrap_or((
                    meta.mtime().max(0) as u64,
                    0,
                    0,
                ));
                if active && current.is_some() && ext == "sobj"
                    && path.parent().is_some_and(|dir| dirs.iter().any(|root| dir == root))
                    && let Some(key) = key
                {
                    group.protected |= group.active.replace(*key.as_bytes()).is_some_and(|old| old != *key.as_bytes());
                } else {
                    group.protected |= protected || (ext == "zst" && now.saturating_sub(used) < 60);
                }
                group.value = group.value.max(priority(used.max(recent), cost, hits, now));
                group.names.push(file);
            }
        }
        if !protected {
            idle.extend(dirs);
        }
    }
    tracing::info!(bytes = total, limit, "shader cache budget");
    let measure = |bytes: u64| {
        let _ = std::fs::write(
            base.join("budget.bin"),
            [limit.to_le_bytes(), bytes.to_le_bytes()].concat(),
        );
    };
    if total <= limit {
        measure(total);
        return;
    }
    let mut candidates: Vec<_> = groups.into_values().filter(|g| !g.protected).collect();
    candidates.sort_unstable_by_key(|g| g.value.saturating_mul(g.names.len() as u64));
    let current = current.and_then(Active::exclusive);
    let mut removed = HashSet::<Key>::new();
    for group in candidates {
        if total <= limit {
            break;
        }
        let _lease = if let Some(key) = group.active {
            let Some(active) = &current else { continue };
            let retired = active.stages.retired();
            if !retired.contains(&key) {
                continue;
            }
            Some(retired)
        } else {
            None
        };
        let mut freed = true;
        for file in group.names {
            if std::fs::remove_file(&file).is_err() {
                freed = false;
                continue;
            }
            if let Some(key) = file
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| blake3::Hash::from_hex(s).ok())
            {
                removed.insert(*key.as_bytes());
            }
        }
        if freed {
            total = total.saturating_sub(group.bytes);
        }
    }
    drop(current);
    for dir in idle {
        for sub in dir.read_dir().into_iter().flatten().flatten() {
            let _ = std::fs::remove_dir(sub.path());
        }
        let _ = std::fs::remove_dir(dir);
    }
    measure(total);
    catalog::discard_missing(base, &removed);
    tracing::info!(bytes = total, limit, evicted = removed.len(), "shader cache trimmed");
}

use std::collections::{HashMap, HashSet};
use std::sync::{OnceLock, RwLock};

use pengvin_shader::dependencies::{self, COMMON, UNITS};
use rusqlite::{Connection, OptionalExtension, params};

use super::super::objects::warm::keep_binary;
use super::catalog::{Catalog, Key};

pub(super) const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS translators(
    id BLOB PRIMARY KEY, layout BLOB NOT NULL, units BLOB NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS traces(
    proof BLOB NOT NULL, translator BLOB NOT NULL, paths BLOB NOT NULL,
    PRIMARY KEY(translator,proof)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stages(
    root TEXT, input BLOB, proof BLOB, content BLOB NOT NULL, seal BLOB NOT NULL,
    PRIMARY KEY(root,input,proof)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS stage_content ON stages(root,content);
";

fn generator(units: &[u8]) -> Key {
    *blake3::keyed_hash(COMMON, units).as_bytes()
}

fn proof(id: &Key, paths: &[u8]) -> Key {
    *blake3::keyed_hash(id, paths).as_bytes()
}

fn seal(root: &str, input: &Key, signatures: &[u8], content: &Key) -> Key {
    let mut h = blake3::Hasher::new_keyed(input);
    h.update(root.as_bytes()).update(content).update(signatures);
    *h.finalize().as_bytes()
}

pub(super) fn checksum(recipe: &Key, signature: &Key, digest: &Key) -> i64 {
    let bytes = seal("module", recipe, signature, digest);
    i64::from_le_bytes(bytes[..8].try_into().unwrap())
}

pub(super) fn compatible(db: &Connection) -> rusqlite::Result<HashSet<Key>> {
    let mut compatible = HashSet::new();
    let current: HashSet<_> = UNITS.as_chunks::<32>().0.iter().collect();
    let mut dictionaries = db.prepare("SELECT id,units FROM translators WHERE layout=?")?;
    let mut rows = dictionaries.query([COMMON])?;
    let mut traces = db.prepare("SELECT proof,paths FROM traces WHERE translator=?")?;
    while let Some(row) = rows.next()? {
        let id: Key = row.get(0)?;
        let bytes = row.get_ref(1)?.as_blob()?;
        let (units, tail) = bytes.as_chunks::<32>();
        if !tail.is_empty() || generator(bytes) != id {
            continue;
        }
        let mut changed = vec![0u8; units.len().div_ceil(64) * 8];
        for (i, unit) in units.iter().enumerate() {
            if !current.contains(unit) {
                changed[i / 8] |= 1 << (i % 8);
            }
        }
        let mut records = traces.query([id])?;
        while let Some(record) = records.next()? {
            let key: Key = record.get(0)?;
            let paths = record.get_ref(1)?.as_blob()?;
            if paths.len() == changed.len()
                && paths
                    .iter()
                    .zip(&changed)
                    .all(|(used, delta)| used & delta == 0)
                && proof(&id, paths) == key
            {
                compatible.insert(key);
            }
        }
    }
    Ok(compatible)
}

#[derive(Default)]
pub(super) struct Stages {
    current: RwLock<HashMap<Key, Key>>,
    retired: std::sync::Mutex<HashSet<Key>>,
}

impl Stages {
    pub(super) fn load(
        db: &Connection,
        root: &str,
        valid: &HashSet<Key>,
    ) -> rusqlite::Result<Self> {
        let mut query = db.prepare("SELECT input,proof,content,seal FROM stages WHERE root=?")?;
        let mut rows = query.query([root])?;
        let mut map = HashMap::new();
        let mut retired = HashSet::new();
        while let Some(row) = rows.next()? {
            let signature = row.get_ref(1)?.as_blob()?;
            let (proofs, tail) = signature.as_chunks::<32>();
            let input = row.get(0)?;
            let content = row.get(2)?;
            if proofs.is_empty()
                || !tail.is_empty()
                || seal(root, &input, signature, &content) != row.get::<_, Key>(3)?
            {
                continue;
            }
            if proofs.iter().all(|key| valid.contains(key)) {
                map.insert(input, content);
            } else {
                retired.insert(content);
            }
        }
        for content in map.values() {
            retired.remove(content);
        }
        Ok(Self {
            current: RwLock::new(map),
            retired: std::sync::Mutex::new(retired),
        })
    }

    pub(super) fn retired(&self) -> std::sync::MutexGuard<'_, HashSet<Key>> {
        self.retired.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn verified(&self, input: &Key) -> Option<Key> {
        self.current
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(input)
            .copied()
    }

    pub(super) fn resolve(&self, input: &Key) -> Key {
        self.verified(input).unwrap_or_else(|| exact(input))
    }
}

pub(super) fn exact(input: &Key) -> Key {
    *blake3::keyed_hash(input, pengvin_shader::SOURCE_HASH.as_bytes()).as_bytes()
}

pub(super) struct Receipts {
    id: Key,
    registered: OnceLock<()>,
    valid: RwLock<HashSet<Key>>,
    previous: OnceLock<HashMap<Key, Key>>,
    pub stages: std::sync::Arc<Stages>,
}

impl Receipts {
    pub(super) fn open(db: &Connection, root: &str) -> rusqlite::Result<Self> {
        let id = generator(UNITS);
        let valid = compatible(db)?;
        let stages = Stages::load(db, root, &valid)?.into();
        Ok(Self {
            id,
            registered: OnceLock::new(),
            valid: RwLock::new(valid),
            previous: OnceLock::new(),
            stages,
        })
    }

    pub(super) fn accepts(&self, signature: &Key) -> bool {
        self.valid
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(signature)
    }
}

impl Catalog {
    pub(in crate::d3d12x) fn previous_spirv(&self, input: &Key) -> Option<Key> {
        let previous = self.receipts.previous.get_or_init(|| {
            let stores = self.previous_stores();
            self.access(|db| {
                let valid = self.receipts.valid.read().unwrap_or_else(|e| e.into_inner());
                let mut previous = HashMap::new();
                for (path, changed) in stores.into_iter().rev() {
                    let Some(root) = path.file_name().and_then(|name| name.to_str()) else { continue };
                    if changed {
                        let stages = Stages::load(db, root, &valid)?;
                        previous.extend(stages.current.into_inner().unwrap_or_else(|e| e.into_inner()));
                    }
                }
                Ok(previous)
            })
            .unwrap_or_default()
        });
        previous.get(input).copied()
    }

    pub(in crate::d3d12x) fn accepts(&self, proof: &Key) -> bool {
        self.receipts.accepts(proof)
    }

    pub(in crate::d3d12x) fn retain(&self, trace: &dependencies::Trace) -> Option<Key> {
        let paths = trace.bytes();
        let receipts = &self.receipts;
        let key = proof(&receipts.id, &paths);
        if receipts.accepts(&key) {
            return Some(key);
        }
        let valid = || receipts.valid.write().unwrap_or_else(|e| e.into_inner());
        if let Some(catalog) = self.deferred() {
            if valid().insert(key) {
                keep_binary(move || {
                    if catalog.write_trace(&key, &paths).is_none() {
                        catalog.receipts.valid.write().unwrap_or_else(|e| e.into_inner()).remove(&key);
                    }
                });
            }
        } else {
            self.write_trace(&key, &paths)?;
            valid().insert(key);
        }
        Some(key)
    }

    pub(super) fn late(&self, input: &Key) -> Option<Key> {
        if !super::is_filled_beside() {
            return None;
        }
        let receipts = &self.receipts;
        let traced = |db: &Connection, key: &Key| -> rusqlite::Result<bool> {
            let paths: Option<Vec<u8>> = db
                .prepare_cached("SELECT paths FROM traces WHERE translator=? AND proof=?")?
                .query_row([receipts.id, *key], |row| row.get(0))
                .optional()?;
            Ok(paths.is_some_and(|paths| proof(&receipts.id, &paths) == *key))
        };
        let content = self.access(|db| {
            let mut found = db.prepare_cached("SELECT proof,content,seal FROM stages WHERE root=? AND input=?")?;
            let mut rows = found.query(params![self.root, input])?;
            'rows: while let Some(row) = rows.next()? {
                let signature = row.get_ref(0)?.as_blob()?;
                let (proofs, tail) = signature.as_chunks::<32>();
                let content: Key = row.get(1)?;
                if proofs.is_empty()
                    || !tail.is_empty()
                    || seal(&self.root, input, signature, &content) != row.get::<_, Key>(2)?
                {
                    continue;
                }
                for key in proofs {
                    if !receipts.accepts(key) && !traced(db, key)? {
                        continue 'rows;
                    }
                }
                return Ok(Some(content));
            }
            Ok(None)
        })??;
        receipts.stages.current.write().unwrap_or_else(|e| e.into_inner()).insert(*input, content);
        Some(content)
    }

    fn write_trace(&self, key: &Key, paths: &[u8]) -> Option<usize> {
        let receipts = &self.receipts;
        self.access(|db| {
            if receipts.registered.get().is_none() {
                db.execute(
                    "INSERT OR REPLACE INTO translators VALUES (?,?,?)",
                    params![receipts.id, COMMON, UNITS],
                )?;
                let _ = receipts.registered.set(());
            }
            db.prepare_cached("INSERT OR REPLACE INTO traces VALUES (?,?,?)")?
                .execute(params![key, receipts.id, paths])
        })
    }

    pub(in crate::d3d12x) fn associate(&self, input: &Key, proofs: &[Key], content: &Key) {
        if proofs.is_empty() || self.receipts.stages.verified(input).as_ref() == Some(content) {
            return;
        }
        self.receipts.stages.retired().remove(content);
        let current = || self.receipts.stages.current.write().unwrap_or_else(|e| e.into_inner());
        if let Some(catalog) = self.deferred() {
            current().insert(*input, *content);
            let (input, signature, content) = (*input, proofs.as_flattened().to_vec(), *content);
            keep_binary(move || {
                catalog.write_stage(&input, &signature, &content);
            });
        } else if self.write_stage(input, proofs.as_flattened(), content).is_some() {
            current().insert(*input, *content);
        }
    }

    fn write_stage(&self, input: &Key, signature: &[u8], content: &Key) -> Option<usize> {
        let digest = seal(&self.root, input, signature, content);
        self.access(|db| {
            db.prepare_cached("INSERT OR REPLACE INTO stages VALUES (?,?,?,?,?)")?
                .execute(params![self.root, input, signature, content, digest])
        })
    }
}

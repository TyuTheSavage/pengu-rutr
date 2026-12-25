use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_probe::Mutex;

use super::super::backend::{
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_MESH_BIT_EXT,
};
use super::super::objects::StageInput;
use super::super::{first_use, precompile};
use super::{HEADER_LEN, ObjectStore, ObjectStoreIdentity, SET_ASIDE, check_entry};

type Key = [u8; 32];
const TABLE: &[u8; 8] = b"PVCSFT01";
const ALIAS: &[u8; 8] = b"PVCSFA01";
const MANIFEST: &[u8; 8] = b"PVCSFM01";
const MAX_BYTES: usize = 16 << 20;
const MAX_PROGRAMS: usize = 128;
const PREFIX: usize = 8 + 4 + 32;
const MANIFEST_PREFIX: usize = 8 + 32 + 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Compute,
    Pixel,
    Mesh,
}

impl Kind {
    pub(crate) fn accepts(self, input: &StageInput) -> bool {
        match self {
            Self::Compute => {
                input.stage == VK_SHADER_STAGE_COMPUTE_BIT
                    && input.link.next_stage == 0
                    && input.link.flags & !crate::vk::generated::INDIRECT_BINDABLE == 0
            }
            Self::Pixel => input.stage == VK_SHADER_STAGE_FRAGMENT_BIT,
            Self::Mesh => {
                input.stage == VK_SHADER_STAGE_MESH_BIT_EXT
                    && input.link.next_stage == VK_SHADER_STAGE_FRAGMENT_BIT
                    && input.link.flags == crate::vk::ffi::VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT
            }
        }
    }

    pub(crate) fn limit(self) -> usize {
        match self {
            Self::Compute => 4096,
            Self::Pixel | Self::Mesh => 32768,
        }
    }

    fn programs(self) -> usize {
        match self {
            Self::Compute | Self::Pixel => MAX_PROGRAMS,
            Self::Mesh => 32,
        }
    }
}

pub(crate) struct Family {
    pub(crate) input: StageInput,
    record: Vec<u8>,
    binding: Key,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Alias {
    pub(crate) input: StageInput,
    pub(crate) variant: u32,
    pub(crate) binary: Key,
}

pub(crate) struct Store {
    pub(crate) kind: Kind,
    index: OnceLock<Option<Manifest>>,
    domain: Key,
    path: PathBuf,
    active: AtomicBool,
    saved: OnceLock<Mutex<HashMap<Key, Key>>>,
}

pub(crate) struct Manifest(Vec<u8>);

impl Manifest {
    fn pairs(&self) -> &[[Key; 2]] {
        self.0[HEADER_LEN + MANIFEST_PREFIX..]
            .as_chunks::<32>()
            .0
            .as_chunks::<2>()
            .0
    }

    pub(crate) fn keys(&self) -> impl ExactSizeIterator<Item = Key> + '_ {
        self.pairs().iter().map(|pair| pair[0])
    }

    fn group(&self, key: &Key) -> Option<Key> {
        let pairs = self.pairs();
        let i = pairs.binary_search_by(|pair| pair[0].cmp(key)).ok()?;
        Some(pairs[i][1])
    }
}

pub(crate) struct Table {
    raw: Vec<u8>,
    start: usize,
}

impl Table {
    pub(crate) fn bytes(&self) -> usize {
        self.raw.capacity()
    }

    pub(crate) fn keys(&self) -> &[Key] {
        self.raw[HEADER_LEN + PREFIX..self.start]
            .as_chunks::<32>()
            .0
    }

    pub(crate) fn material(&self, variant: usize) -> Option<&[u8]> {
        self.keys().get(variant)?;
        let data = &self.raw[self.start..];
        let header = data.get(variant.checked_mul(16)?..)?;
        let offset = (word(header)? as usize).checked_mul(16)?;
        let len = (word(&header[4..])? as usize).checked_mul(16)?;
        data.get(offset..offset.checked_add(len)?)
    }
}

fn read(path: &Path, limit: usize, title: bool) -> Option<(Vec<u8>, blake3::Hash)> {
    if SET_ASIDE.load(Ordering::Relaxed) {
        return None;
    }
    let start = pengvin_probe::ON.then(std::time::Instant::now);
    let mut file = File::open(path).ok()?;
    let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if !(HEADER_LEN..=HEADER_LEN + limit).contains(&size) {
        return None;
    }
    let mut raw = vec![0; size];
    file.read_exact(&mut raw).ok()?;
    let digest = check_entry(&raw).ok()?;
    if let Some(start) = start {
        super::OBJECT_IO.note_disk(title, start.elapsed().as_micros() as u64);
    }
    Some((raw, digest))
}

fn word(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
}

fn decode(record: &[u8], kind: Kind) -> Option<(&[Key], &[u8])> {
    let record = record.strip_prefix(TABLE)?;
    let count = word(record)? as usize;
    if !(2..=kind.programs()).contains(&count) {
        return None;
    }
    let (keys, table) = record.get(4 + 32..)?.split_at_checked(count * 32)?;
    if table.len() > MAX_BYTES || !table.len().is_multiple_of(16) {
        return None;
    }
    let mut end = count;
    for header in table.get(..count * 16)?.chunks_exact(16) {
        let start = word(header)? as usize;
        let len = word(&header[4..])? as usize;
        if start != end || len == 0 || header[8..] != [0; 8] {
            return None;
        }
        end = start.checked_add(len)?;
        if end > table.len() / 16 {
            return None;
        }
    }
    (end == table.len() / 16).then_some((keys.as_chunks::<32>().0, table))
}

impl Store {
    pub(crate) fn new(
        store: &ObjectStore,
        identity: ObjectStoreIdentity,
        driver: u32,
        kind: Kind,
    ) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(match kind {
            Kind::Compute => b"pengvin-compute-family-v1".as_slice(),
            Kind::Pixel => b"pengvin-pixel-family-v1",
            Kind::Mesh => b"pengvin-mesh-family-v1",
        });
        identity.hash_device(&mut h);
        h.update(&driver.to_le_bytes());
        h.update(&identity.bindings);
        h.update(&identity.layout);
        let domain = *h.finalize().as_bytes();
        let path = store
            .merged_root
            .join("families")
            .join(super::hex_32(&domain));
        Self {
            kind,
            index: OnceLock::new(),
            domain,
            active: AtomicBool::new(path.is_dir()),
            path,
            saved: OnceLock::new(),
        }
    }

    pub(crate) fn member_key(&self, input: &StageInput, layout: Option<&Key>) -> Option<Key> {
        if !self.kind.accepts(input) {
            return None;
        }
        match (self.kind, layout) {
            (Kind::Compute, None) => Some(input.key()),
            (Kind::Pixel | Kind::Mesh, Some(layout)) => {
                let mut h = blake3::Hasher::new_keyed(&self.domain);
                h.update(layout);
                h.update(&input.translation);
                for word in [
                    input.stage,
                    input.link.next_stage,
                    input.link.flags,
                    input.subgroups.flags,
                ] {
                    h.update(&word.to_le_bytes());
                }
                if let Some(size) = input.subgroups.required_size {
                    h.update(&size.to_le_bytes());
                }
                Some(*h.finalize().as_bytes())
            }
            _ => None,
        }
    }

    fn keys(&self, members: &[StageInput], layout: Option<&Key>) -> Option<Vec<Key>> {
        let first = members.first()?;
        if !(2..=self.kind.programs()).contains(&members.len()) {
            return None;
        }
        let mut keys = Vec::with_capacity(members.len());
        for member in members {
            let key = self.member_key(member, layout)?;
            if member.link != first.link
                || member.subgroups != first.subgroups
                || keys.contains(&key)
            {
                return None;
            }
            keys.push(key);
        }
        Some(keys)
    }

    fn saved(&self, family: Key, members: &[Key]) {
        let entries = self.saved.get_or_init(|| Mutex::new(HashMap::new()));
        let mut saved = entries.lock().unwrap_or_else(|e| e.into_inner());
        for &member in members {
            if saved.len() >= self.kind.limit() && !saved.contains_key(&member) {
                continue;
            }
            saved.insert(member, family);
        }
    }

    fn manifest_key(&self) -> Key {
        *blake3::keyed_hash(&self.domain, MANIFEST).as_bytes()
    }

    pub(crate) fn keep_manifest(&self, store: &ObjectStore, stamp: &Key) -> io::Result<()> {
        let Some(saved) = self.saved.get() else {
            return Ok(());
        };
        let mut entries: Vec<_> = {
            let saved = saved.lock().unwrap_or_else(|e| e.into_inner());
            if saved.is_empty() {
                return Ok(());
            }
            if saved.len() > self.kind.limit() {
                return Err(io::ErrorKind::InvalidData.into());
            }
            saved
                .iter()
                .map(|(&member, &family)| (member, family))
                .collect()
        };
        entries.sort_unstable();
        let mut record = Vec::with_capacity(MANIFEST_PREFIX + entries.len() * 64);
        record.extend_from_slice(MANIFEST);
        record.extend_from_slice(&self.domain);
        record.extend_from_slice(stamp);
        for (member, family) in entries {
            record.extend_from_slice(&member);
            record.extend_from_slice(&family);
        }
        let key = self.manifest_key();
        let path = ObjectStore::entry_path_in(&self.path, &key);
        if read(&path, record.len(), false).is_some_and(|(raw, _)| raw[HEADER_LEN..] == record[..])
        {
            return Ok(());
        }
        store.save_in(&self.path, &key, &record).map(drop)
    }

    pub(crate) fn index(&self) -> Option<&Manifest> {
        if !self.active() {
            return None;
        }
        self.index.get_or_init(|| self.manifest()).as_ref()
    }

    pub(crate) fn planned(&self, key: &Key) -> bool {
        self.index().is_some_and(|index| index.group(key).is_some())
    }

    pub(crate) fn prepared(&self, key: &Key) -> Option<Key> {
        if !self.active() {
            return None;
        }
        self.saved
            .get()?
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    pub(crate) fn group(&self, key: &Key) -> Option<Key> {
        self.prepared(key).or_else(|| self.index()?.group(key))
    }

    fn manifest(&self) -> Option<Manifest> {
        let path = ObjectStore::entry_path_in(&self.path, &self.manifest_key());
        let (raw, _) = read(&path, MANIFEST_PREFIX + self.kind.limit() * 64, false)?;
        let record = raw[HEADER_LEN..]
            .strip_prefix(MANIFEST)?
            .strip_prefix(&self.domain)?;
        let (stamp, pairs) = record.split_at_checked(32)?;
        let cache = &crate::settings::settings().cache;
        let legacy = || {
            std::fs::read(super::objects_in(cache).join("precompile-complete.stamp")).is_ok_and(|data| {
                match data.strip_prefix(stamp) {
                    Some([0]) => true,
                    Some([1]) => super::super::descriptors::indexed::literals_intact(&super::shaders_in(cache)),
                    _ => false,
                }
            })
        };
        if (!first_use::stamp_matches(cache, precompile::COMPLETE, stamp.try_into().ok()?) && !legacy())
            || pairs.is_empty()
            || !pairs.len().is_multiple_of(64)
        {
            return None;
        }
        let index = Manifest(raw);
        if index
            .pairs()
            .windows(2)
            .any(|pair| pair[0][0] >= pair[1][0])
        {
            return None;
        }
        Some(index)
    }

    fn translation(&self, digest: blake3::Hash) -> Key {
        *blake3::keyed_hash(&self.domain, digest.as_bytes()).as_bytes()
    }

    pub(crate) fn prepare(
        &self,
        members: &[StageInput],
        spirv: &[u32],
        table: &[u32],
        layout: Option<&Key>,
    ) -> io::Result<Family> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid shader family");
        let keys = self.keys(members, layout).ok_or_else(invalid)?;
        if spirv.len() < 5 || spirv[0] != 0x0723_0203 || size_of_val(table) > MAX_BYTES {
            return Err(invalid());
        }
        let mut record = Vec::with_capacity(PREFIX + keys.len() * 32 + size_of_val(table));
        record.extend_from_slice(TABLE);
        record.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        record.extend_from_slice(&members[0].spirv_key(spirv));
        record.extend_from_slice(keys.as_flattened());
        record.extend(table.iter().flat_map(|x| x.to_le_bytes()));
        decode(&record, self.kind).ok_or_else(invalid)?;
        let input = StageInput {
            translation: self.translation(blake3::hash(&record)),
            ..members[0]
        };
        let binding = *blake3::keyed_hash(&self.domain, &input.key()).as_bytes();
        Ok(Family {
            input,
            record,
            binding,
        })
    }

    pub(crate) fn publish(&self, store: &ObjectStore, family: &Family) -> io::Result<()> {
        let key = family.input.key();
        if !self.kind.accepts(&family.input)
            || blake3::keyed_hash(&self.domain, &key).as_bytes() != &family.binding
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let (_, digest) = read(&store.entry_path(&key), MAX_BYTES, false).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "missing or invalid shader family binary",
            )
        })?;
        let (members, _) = decode(&family.record, self.kind).ok_or(io::ErrorKind::InvalidData)?;
        store.save_in(&self.path, &key, &family.record)?;
        for (variant, member) in members.iter().enumerate() {
            let mut alias = [0; PREFIX + 32];
            alias[..8].copy_from_slice(ALIAS);
            alias[8..12].copy_from_slice(&(variant as u32).to_le_bytes());
            alias[12..PREFIX].copy_from_slice(&family.input.translation);
            alias[PREFIX..].copy_from_slice(digest.as_bytes());
            store.save_in(&self.path, member, &alias)?;
        }
        self.saved(key, members);
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    pub(crate) fn active(&self) -> bool {
        self.active.load(Ordering::Acquire) && !SET_ASIDE.load(Ordering::Relaxed)
    }

    pub(crate) fn alias(&self, key: &Key, member: &StageInput, title: bool) -> Option<Alias> {
        if !self.active() || !self.kind.accepts(member) {
            return None;
        }
        let (raw, _) = read(
            &ObjectStore::entry_path_in(&self.path, key),
            PREFIX + 32,
            title,
        )?;
        let record = raw[HEADER_LEN..].strip_prefix(ALIAS)?;
        let variant = word(record)?;
        if variant >= self.kind.programs() as u32 {
            return None;
        }
        let translation = record.get(4..36)?.try_into().ok()?;
        let binary = record.get(36..)?.try_into().ok()?;
        Some(Alias {
            input: StageInput {
                translation,
                ..*member
            },
            variant,
            binary,
        })
    }

    pub(crate) fn table(&self, alias: &Alias, budget: usize, title: bool) -> Option<Table> {
        if !self.kind.accepts(&alias.input) {
            return None;
        }
        let path = ObjectStore::entry_path_in(&self.path, &alias.input.key());
        let limit =
            (PREFIX + self.kind.programs() * 32 + MAX_BYTES).min(budget.checked_sub(HEADER_LEN)?);
        let (raw, digest) = read(&path, limit, title)?;
        let record = &raw[HEADER_LEN..];
        if self.translation(digest) != alias.input.translation {
            return None;
        }
        let (_, table) = decode(record, self.kind)?;
        Some(Table {
            start: raw.len() - table.len(),
            raw,
        })
    }

    pub(crate) fn restore(
        &self,
        store: &ObjectStore,
        members: &[StageInput],
        layout: Option<&Key>,
    ) -> Option<StageInput> {
        let keys = self.keys(members, layout)?;
        let first = self.alias(&keys[0], &members[0], false)?;
        if first.variant != 0 {
            return None;
        }
        for (i, member) in members.iter().enumerate().skip(1) {
            let expected = Alias {
                variant: i as u32,
                ..first
            };
            if self.alias(&keys[i], member, false)? != expected {
                return None;
            }
        }
        if self.table(&first, usize::MAX, false)?.keys() != keys.as_slice() {
            return None;
        }
        first.load_binary(store, usize::MAX, false)?;
        self.saved(first.input.key(), &keys);
        Some(first.input)
    }
}

impl Alias {
    pub(crate) fn load_binary(
        &self,
        store: &ObjectStore,
        budget: usize,
        title: bool,
    ) -> Option<Vec<u8>> {
        let budget = MAX_BYTES.min(budget);
        let content = store.content(&self.input.key());
        let kept = store.kept(&content).filter(|raw| raw.len() <= HEADER_LEN + budget);
        let (mut raw, digest) = kept
            .and_then(|raw| {
                let digest = check_entry(&raw).ok()?;
                (digest.as_bytes() == &self.binary).then_some((raw, digest))
            })
            .or_else(|| read(&ObjectStore::entry_path_in(&store.root, &content), budget, title))?;
        if digest.as_bytes() != &self.binary {
            return None;
        }
        raw.drain(..HEADER_LEN);
        store.hits.fetch_add(1, Ordering::Relaxed);
        store
            .bytes_loaded
            .fetch_add(raw.len() as u64, Ordering::Relaxed);
        Some(raw)
    }
}

use super::super::object_store::{self, ObjectStore};
use super::{
    CHUNK, HEADER, MAGIC, NEXT_ALIGN, ShaderSize, Shipped, Sources, block, decoded_size, find,
    inflate, u32_at,
};
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

type Key = [u8; 32];
type Piece = OnceLock<Result<Box<[u8]>, String>>;

const MAX_INDEX: usize = 64 << 20;
const MAX_TABLES: usize = 128 << 20;
const MAX_DATABASE: usize = 4 << 30;
const VERSION: &[u8; 8] = b"PVSHDB02";

fn identity(m: &Metadata) -> Key {
    let mut h = blake3::Hasher::new();
    h.update(VERSION);
    for n in [
        m.dev(),
        m.ino(),
        m.len(),
        m.ctime() as u64,
        m.ctime_nsec() as u64,
        m.mtime() as u64,
        m.mtime_nsec() as u64,
    ] {
        h.update(&n.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

struct Window<'a> {
    file: &'a File,
    size: usize,
    offset: usize,
    bytes: Vec<u8>,
}

impl Window<'_> {
    fn view(&mut self, at: usize) -> Result<&[u8], String> {
        let remaining = self
            .size
            .checked_sub(at)
            .ok_or("pipeline database extends beyond archive")?;
        if at < self.offset || at + remaining.min(2 * CHUNK) > self.offset + self.bytes.len() {
            self.offset = at;
            self.bytes.resize(remaining.min(2 << 20), 0);
            self.file
                .read_exact_at(&mut self.bytes, at as u64)
                .map_err(|e| e.to_string())?;
        }
        Ok(&self.bytes[at - self.offset..])
    }
}

fn scan(file: &File, size: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut window = Window {
        file,
        size,
        offset: 0,
        bytes: Vec::new(),
    };
    let mut from = 0;
    let start = loop {
        let bytes = window.view(from)?;
        if let Some(offset) = find(bytes) {
            break from + offset;
        }
        if from + bytes.len() == size {
            return Err("no pipeline database".into());
        }
        from += bytes.len() - CHUNK;
    };
    let total = decoded_size(window.view(start)?)?;
    if total > MAX_DATABASE {
        return Err("pipeline database too large for shader prediction".into());
    }
    let mut locations = Vec::new();
    let data = inflate(total, start, |offset, out| {
        let len = block(window.view(offset)?, offset, out)?;
        locations.extend_from_slice(&(offset as u64).to_le_bytes());
        locations.extend_from_slice(&(len as u32).to_le_bytes());
        Ok(len)
    })?;
    Ok((data, locations))
}

struct Page {
    offset: u64,
    len: usize,
    data: Piece,
}

pub(super) struct Pages {
    file: File,
    failed: AtomicBool,
    pages: Vec<Page>,
    total: usize,
    spans: HashMap<usize, Piece>,
    pub(super) graphics: Vec<Key>,
    pub(super) compute: Vec<Key>,
    sizes: Vec<ShaderSize>,
}

impl Pages {
    pub(super) fn invalidate(&self) {
        self.failed.store(true, Ordering::Relaxed);
    }

    fn page(&self, number: usize) -> Result<&[u8], String> {
        let page = &self.pages[number];
        page.data
            .get_or_init(|| {
                let mut input = vec![0; page.len];
                self.file
                    .read_exact_at(&mut input, page.offset)
                    .map_err(|e| e.to_string())?;
                let mut data = vec![0; CHUNK.min(self.total - number * CHUNK)];
                let used = block(&input, page.offset as usize, &mut data)?;
                if used != page.len {
                    return Err("pipeline database: stream boundaries changed".into());
                }
                Ok(data.into_boxed_slice())
            })
            .as_deref()
            .map_err(String::clone)
    }

    fn range(&self, mut from: usize, to: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::with_capacity(to - from);
        while from < to {
            let offset = from % CHUNK;
            let take = (to - from).min(CHUNK - offset);
            bytes.extend_from_slice(&self.page(from / CHUNK)?[offset..offset + take]);
            from += take;
        }
        Ok(bytes)
    }

    pub(super) fn piece(&self, descriptor: usize, from: usize, to: usize) -> Result<&[u8], String> {
        if from == to {
            return Ok(&[]);
        }
        if from / CHUNK == (to - 1) / CHUNK {
            let offset = from % CHUNK;
            return Ok(&self.page(from / CHUNK)?[offset..offset + (to - from)]);
        }
        self.spans
            .get(&descriptor)
            .ok_or("pipeline database: missing span")?
            .get_or_init(|| self.range(from, to).map(Vec::into_boxed_slice))
            .as_deref()
            .map_err(String::clone)
    }

    fn load(path: &Path, file: &File, stamp: Key, size: u64) -> Option<Shipped> {
        let index = File::open(path).ok()?;
        let len = index.metadata().ok()?.len() as usize;
        if !(80..=MAX_INDEX).contains(&len) {
            return None;
        }
        let mut bytes = vec![0; len];
        index.read_exact_at(&mut bytes, 0).ok()?;
        let (digest, data) = bytes.split_first_chunk::<32>()?;
        if data.get(..32)? != stamp || blake3::hash(data).as_bytes() != digest {
            return None;
        }
        Self::decode(file, stamp, size, &data[32..], None)
    }

    fn decode(
        file: &File,
        stamp: Key,
        size: u64,
        body: &[u8],
        scanned: Option<&[u8]>,
    ) -> Option<Shipped> {
        let (sizes, body) = body.split_first_chunk::<16>()?;
        let total = u64::from_le_bytes(sizes[..8].try_into().ok()?) as usize;
        let tables = u64::from_le_bytes(sizes[8..].try_into().ok()?) as usize;
        if !(HEADER..=MAX_TABLES).contains(&tables) || !(tables..=MAX_DATABASE).contains(&total) {
            return None;
        }
        let (locations, keys) = body.split_at_checked(total.div_ceil(CHUNK) * 12)?;
        let mut next = None;
        let mut pages = Vec::new();
        for location in locations.as_chunks::<12>().0 {
            let offset = u64::from_le_bytes(location[..8].try_into().ok()?);
            let len = u32_at(location, 8) as usize;
            if len == 0
                || len > 2 * CHUNK
                || offset.checked_add(len as u64)? > size
                || next.is_some_and(|expected| offset != expected)
            {
                return None;
            }
            next = (offset + len as u64).checked_next_multiple_of(NEXT_ALIGN as u64);
            pages.push(Page {
                offset,
                len,
                data: OnceLock::new(),
            });
        }
        let mut archive = Self {
            file: file.try_clone().ok()?,
            failed: AtomicBool::new(false),
            total,
            pages,
            spans: HashMap::new(),
            graphics: Vec::new(),
            compute: Vec::new(),
            sizes: Vec::new(),
        };
        let header = match scanned {
            Some(data) => data.get(..tables)?.to_vec(),
            None => archive.range(0, tables).ok()?,
        };
        let mut db = Shipped::tables(total, header).ok()?;
        if db.data_section != tables || keys.len() != (db.graphics + db.compute) * 40 {
            return None;
        }
        let (keys, sizes) = keys.split_at((db.graphics + db.compute) * 32);
        archive.sizes = sizes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| {
                let size = u64::from_le_bytes(bytes);
                ShaderSize {
                    words: (size >> 1) as usize,
                    barrier: size & 1 != 0,
                }
            })
            .collect();
        let (graphics, compute) = keys.as_chunks::<32>().0.split_at(db.graphics);
        archive.graphics.extend_from_slice(graphics);
        archive.compute.extend_from_slice(compute);
        for at in (db.data_table..db.data_section).step_by(8) {
            let (section, end) = if at < db.code_table {
                (db.data_section, db.code_section)
            } else {
                (db.code_section, db.total)
            };
            let start = section + u32_at(&db.data, at) as usize;
            let len = u32_at(&db.data, at + 4) as usize;
            if start + len > end {
                return None;
            }
            if len > CHUNK - start % CHUNK {
                archive.spans.insert(at, OnceLock::new());
            }
        }
        for page in &mut archive.pages[..tables / CHUNK] {
            drop(page.data.take());
        }
        db.index = Some(Box::new(archive));
        db.stamp = Some(stamp);
        Some(db)
    }
}

impl Shipped {
    pub(in crate::d3d12x) fn intact(&self, game: &Path) -> bool {
        self.index
            .as_ref()
            .is_none_or(|archive| !archive.failed.load(Ordering::Relaxed))
            && self.stamp.is_none_or(|stamp| {
                std::fs::metadata(game.join("shaders.rpf")).is_ok_and(|m| identity(&m) == stamp)
            })
    }

    pub(in crate::d3d12x) fn empty() -> Result<Self, String> {
        let mut data = vec![0; HEADER];
        data[..4].copy_from_slice(MAGIC);
        Self::parse(data)
    }

    pub(in crate::d3d12x) fn graphics_size(&self, k: usize) -> Option<ShaderSize> {
        self.index.as_ref()?.sizes[..self.graphics].get(k).copied()
    }

    pub(in crate::d3d12x) fn compute_size(&self, k: usize) -> Option<ShaderSize> {
        self.index.as_ref()?.sizes[self.graphics..].get(k).copied()
    }

    pub(in crate::d3d12x) fn prediction(
        game: &Path,
        identify: impl FnOnce(&Self) -> Result<(Sources, Sources, Vec<ShaderSize>), String>,
    ) -> Result<(Self, (Sources, Sources)), String> {
        let path = game.join("shaders.rpf");
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let index = object_store::shaders_dir().join("nvk-programs.idx");
        let meta = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let stamp = identity(&meta);
        if let Some(db) = Pages::load(&index, &file, stamp, meta.len()) {
            let pages = db.index.as_ref().unwrap();
            let keys = |ids: &[Key]| -> Sources {
                ids.iter()
                    .map(|&id| (id != [0; 32]).then_some(id).ok_or_else(String::new))
                    .collect()
            };
            let known = (keys(&pages.graphics), keys(&pages.compute));
            tracing::info!(
                pages = pages.pages.len(),
                "NVK reading only requested shader blocks"
            );
            return Ok((db, known));
        }
        let (data, locations) =
            scan(&file, meta.len() as usize).map_err(|why| format!("{}: {why}", path.display()))?;
        let mut db = Self::parse(data)?;
        db.stamp = Some(stamp);
        let (graphics, compute, sizes) = identify(&db)?;
        if !db.intact(game) {
            return Err("shader archive changed during indexing".into());
        }
        if db.data_section <= MAX_TABLES
            && locations.len() + (db.graphics + db.compute) * 40 + 80 <= MAX_INDEX
            && ObjectStore::keeps()
        {
            let mut data = stamp.to_vec();
            data.extend_from_slice(&(db.total as u64).to_le_bytes());
            data.extend_from_slice(&(db.data_section as u64).to_le_bytes());
            data.extend_from_slice(&locations);
            for id in graphics.iter().chain(&compute) {
                data.extend_from_slice(id.as_ref().unwrap_or(&[0; 32]));
            }
            for shader in sizes {
                let size = ((shader.words as u64) << 1) | u64::from(shader.barrier);
                data.extend_from_slice(&size.to_le_bytes());
            }
            if let Some(paged) =
                Pages::decode(&file, stamp, meta.len(), &data[32..], Some(&db.data))
            {
                db = paged;
            }
            let digest = blake3::hash(&data);
            if let Err(why) = ObjectStore::put(&index, digest.as_bytes(), &data) {
                tracing::debug!(%why, "NVK shader block index not retained");
            }
        }
        Ok((db, (graphics, compute)))
    }
}

use std::{fs, io, path::Path};

mod index;

pub(super) type Sources = Vec<Result<[u8; 32], String>>;

#[derive(Clone, Copy, Default)]
pub(super) struct ShaderSize {
    pub words: usize,
    pub barrier: bool,
}

pub(crate) fn collect_chunks<T>(parts: Vec<std::thread::ScopedJoinHandle<'_, Vec<T>>>) -> Result<Vec<T>, String> {
    let mut rows = Ok(Vec::new());
    for part in parts {
        match part.join() {
            Ok(chunk) => {
                if let Ok(all) = &mut rows {
                    all.extend(chunk);
                }
            }
            Err(_) => rows = Err("a shader discovery worker stopped before returning its results".into()),
        }
    }
    rows
}

pub(crate) const MAGIC: &[u8; 4] = b"PS\0\x09";
const HEADER: usize = 0x80;
const GRAPHICS_ENTRY: usize = 0x70;
const COMPUTE_ENTRY: usize = 0x18;
const STAGE_PAIRS: usize = 7;
const FIRST_ALIGN: usize = 4096;
const NEXT_ALIGN: usize = 16;
const CHUNK: usize = 64 << 10;
const ABSENT: u32 = u32::MAX;
const CONTAINER: [u8; 4] = [0xe7, 0xdc, 0x0d, 0x00];
const SOURCE_HASH: usize = 28;

pub struct Shipped {
    data: Vec<u8>,
    index: Option<Box<index::Pages>>,
    stamp: Option<[u8; 32]>,
    total: usize,
    graphics: usize,
    compute: usize,
    data_table: usize,
    code_table: usize,
    data_section: usize,
    code_section: usize,
    blobs: usize,
    codes: usize,
}

pub struct Graphics<'a> {
    pub header: &'a [u8],
    pub targets: &'a [u8],
    pub pixel: Option<(&'a [u8], &'a [u8])>,
    pub vertex: Option<(&'a [u8], &'a [u8])>,
    pub primitive: Option<(&'a [u8], &'a [u8])>,
    pub other_stages: bool,
}

pub struct Compute<'a> {
    pub packet: &'a [u8],
    pub hash: &'a [u8],
    pub code: &'a [u8],
    pub meta: &'a [u8],
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

impl Shipped {
    pub fn open(game: &Path) -> Result<Self, String> {
        let path = game.join("shaders.rpf");
        let archive = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let start = find(&archive).ok_or_else(|| format!("{}: no pipeline database", path.display()))?;
        let size = decoded_size(&archive[start..])?;
        let data = inflate(size, start, |at, out| block(archive.get(at..).unwrap_or(&[]), at, out))?;
        drop(archive);
        Self::parse(data)
    }

    fn parse(data: Vec<u8>) -> Result<Self, String> {
        let db = Self::tables(data.len(), data)?;
        for k in 0..db.blobs {
            db.blob(k as u32)?;
        }
        for k in 0..db.codes {
            db.code(k as u32)?;
        }
        Ok(db)
    }

    fn tables(total: usize, data: Vec<u8>) -> Result<Self, String> {
        if data.len() < HEADER || &data[..4] != MAGIC {
            return Err("pipeline database: unknown header".into());
        }
        let n = |at: usize| u32_at(&data, at) as usize;
        let (graphics, compute, blobs, codes, data_size, code_size) =
            (n(0x50), n(0x54), n(0x58), n(0x5c), n(0x60), n(0x64));
        let data_table = HEADER + graphics * GRAPHICS_ENTRY + compute * COMPUTE_ENTRY;
        let code_table = data_table + 8 * blobs;
        let data_section = code_table + 8 * codes;
        let code_section = data_section + data_size;
        if code_section + code_size != total || data_section > data.len() {
            return Err(format!(
                "pipeline database: its tables end at {:#x}, the data at {:#x}",
                code_section + code_size,
                total
            ));
        }
        Ok(Self {
            data,
            index: None,
            stamp: None,
            total,
            graphics,
            compute,
            data_table,
            code_table,
            data_section,
            code_section,
            blobs,
            codes,
        })
    }

    pub fn graphics_count(&self) -> usize {
        self.graphics
    }

    pub fn compute_count(&self) -> usize {
        self.compute
    }

    fn table(&self, table: usize, section: usize, end: usize, count: usize, k: u32) -> Result<&[u8], String> {
        let k = k as usize;
        if k >= count {
            return Err(format!("pipeline database: blob {k} of {count}"));
        }
        let at = table + 8 * k;
        let (offset, size) = (u32_at(&self.data, at) as usize, u32_at(&self.data, at + 4) as usize);
        let (from, to) = (section + offset, section + offset + size);
        if to > end {
            return Err(format!("pipeline database: blob {k} past its section"));
        }
        if let Some(pages) = &self.index {
            return pages.piece(at, from, to).inspect_err(|_| pages.invalidate());
        }
        Ok(&self.data[from..to])
    }

    fn blob(&self, k: u32) -> Result<&[u8], String> {
        self.table(self.data_table, self.data_section, self.code_section, self.blobs, k)
    }

    fn code(&self, k: u32) -> Result<&[u8], String> {
        self.table(self.code_table, self.code_section, self.total, self.codes, k)
    }

    pub fn graphics(&self, k: usize) -> Result<Graphics<'_>, String> {
        if k >= self.graphics {
            return Err(format!("pipeline database: graphics entry {k} of {}", self.graphics));
        }
        let e = &self.data[HEADER + GRAPHICS_ENTRY * k..HEADER + GRAPHICS_ENTRY * (k + 1)];
        let pair = |j: usize| -> Result<Option<(&[u8], &[u8])>, String> {
            let (code, blob) = (u32_at(e, 0x38 + 8 * j), u32_at(e, 0x3c + 8 * j));
            match (code, blob) {
                (ABSENT, ABSENT) => Ok(None),
                (ABSENT, _) | (_, ABSENT) => Err(format!("pipeline database: graphics entry {k} has half a stage")),
                _ => Ok(Some((self.code(code)?, self.blob(blob)?))),
            }
        };
        let mut other_stages = false;
        for j in 3..STAGE_PAIRS {
            other_stages |= pair(j)?.is_some();
        }
        let entry = Graphics {
            header: self.blob(u32_at(e, 8))?,
            targets: self.blob(u32_at(e, 12))?,
            pixel: pair(0)?,
            vertex: pair(1)?,
            primitive: pair(2)?,
            other_stages,
        };
        if let Some(pages) = &self.index && pages.graphics[k] != entry.source() {
            pages.invalidate();
            return Err(format!("pipeline database: graphics entry {k} changed"));
        }
        Ok(entry)
    }

    pub(crate) fn graphics_stage_metas(&self, k: usize) -> Result<Vec<&[u8]>, String> {
        if k >= self.graphics {
            return Err(format!("pipeline database: graphics entry {k} of {}", self.graphics));
        }
        let e = &self.data[HEADER + GRAPHICS_ENTRY * k..HEADER + GRAPHICS_ENTRY * (k + 1)];
        let mut metas = Vec::new();
        for j in 0..STAGE_PAIRS {
            match (u32_at(e, 0x38 + 8 * j), u32_at(e, 0x3c + 8 * j)) {
                (ABSENT, ABSENT) => {}
                (ABSENT, _) | (_, ABSENT) => return Err(format!("pipeline database: graphics entry {k} has half a stage")),
                (_, blob) => metas.push(self.blob(blob)?),
            }
        }
        Ok(metas)
    }

    pub(crate) fn graphics_render_state_header(&self, k: usize) -> Result<(&[u8], bool), String> {
        if k >= self.graphics {
            return Err(format!("pipeline database: graphics entry {k} of {}", self.graphics));
        }
        let e = &self.data[HEADER + GRAPHICS_ENTRY * k..HEADER + GRAPHICS_ENTRY * (k + 1)];
        let (code, blob) = (u32_at(e, 0x38 + 8 * 2), u32_at(e, 0x3c + 8 * 2));
        let primitive = match (code, blob) {
            (ABSENT, ABSENT) => false,
            (ABSENT, _) | (_, ABSENT) => {
                return Err(format!("pipeline database: graphics entry {k} has half a primitive stage"));
            }
            _ => true,
        };
        Ok((self.blob(u32_at(e, 8))?, primitive))
    }

    pub fn compute(&self, k: usize) -> Result<Compute<'_>, String> {
        if k >= self.compute {
            return Err(format!("pipeline database: compute entry {k} of {}", self.compute));
        }
        let at = HEADER + GRAPHICS_ENTRY * self.graphics + COMPUTE_ENTRY * k;
        let e = &self.data[at..at + COMPUTE_ENTRY];
        let entry = Compute {
            packet: self.blob(u32_at(e, 8))?,
            hash: self.blob(u32_at(e, 12))?,
            code: self.code(u32_at(e, 16))?,
            meta: self.blob(u32_at(e, 20))?,
        };
        if let Some(pages) = &self.index && pages.compute[k] != entry.source() {
            pages.invalidate();
            return Err(format!("pipeline database: compute entry {k} changed"));
        }
        Ok(entry)
    }
}

type Piece<'a> = Option<(&'a [u8], &'a [u8])>;

fn feed(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

pub(crate) fn graphics_source(header: &[u8], targets: &[u8], pixel: Piece, vertex: Piece, primitive: Piece) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"graphics");
    feed(&mut h, header);
    feed(&mut h, targets);
    for piece in [pixel, vertex, primitive] {
        match piece {
            Some((code, data)) => {
                h.update(&[1]);
                feed(&mut h, code);
                feed(&mut h, data);
            }
            None => {
                h.update(&[0]);
            }
        }
    }
    *h.finalize().as_bytes()
}

pub(crate) fn compute_source(packet: &[u8], hash: &[u8], code: &[u8], meta: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"compute");
    for piece in [packet, hash, code, meta] {
        feed(&mut h, piece);
    }
    *h.finalize().as_bytes()
}

pub fn source_hash(meta: &[u8]) -> Option<[u8; 16]> {
    let at = meta.len().checked_sub(SOURCE_HASH)?;
    meta[at..at + 16].try_into().ok()
}

fn container_name(archive: &[u8], tag: usize) -> Option<(usize, &str)> {
    let end = tag.checked_sub(1)?;
    if archive[end] != 0 {
        return None;
    }
    let named = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b':';
    let mut found = None;
    let mut start = end;
    while start > 1 && tag - start < 255 && named(archive[start - 1]) {
        start -= 1;
        if usize::from(archive[start - 1]) == tag - start {
            found = Some(start);
        }
    }
    let name = std::str::from_utf8(&archive[found?..end]).ok()?;
    Some((found? - 1, name.rsplit(':').next().unwrap_or(name)))
}

pub fn visit_named_containers(
    game: &Path,
    prefix: &str,
    mut visit: impl FnMut(&str, Result<pengvin_shader::Container<'_>, String>),
) -> Result<(), String> {
    visit_container_bytes(game, prefix, |name, bytes| visit(name, bytes.and_then(|b| pengvin_shader::Container::parse(b).map_err(|why| why.to_string()))))
}

/// Each named shader file of `shaders.rpf` as its inflated bytes.
pub(crate) fn visit_container_bytes(
    game: &Path,
    prefix: &str,
    mut visit: impl FnMut(&str, Result<&[u8], String>),
) -> Result<(), String> {
    let path = game.join("shaders.rpf");
    let archive = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    visit_files(&archive, prefix, |_, _, name, bytes| visit(name, bytes));
    Ok(())
}

fn visit_files(archive: &[u8], prefix: &str, mut visit: impl FnMut(usize, usize, &str, Result<&[u8], String>)) {
    let mut from = 5;
    while let Some(k) = archive.get(from..).and_then(|rest| rest.windows(4).position(|w| w == CONTAINER)) {
        let at = from + k;
        from = at + 4;
        if at + 12 > archive.len() {
            break;
        }
        let (stored, inflated) = (u32_at(archive, at - 4) as usize, u32_at(archive, at + 8) as usize);
        if stored == 0 || stored != u32_at(archive, at + 4) as usize || inflated > 16 << 20 {
            continue;
        }
        let (Some((start, name)), Some(input)) = (container_name(archive, at - 5), archive.get(at + 12..at + 12 + stored)) else {
            continue;
        };
        if !name.starts_with(prefix) {
            continue;
        }
        let mut out = vec![0u8; inflated];
        let mut z = zlib_rs::Inflate::new(false, 15);
        if z.decompress(input, &mut out, zlib_rs::InflateFlush::NoFlush).is_err() || z.total_out() as usize != inflated {
            visit(start, at + 12 + stored, name, Err("container did not decompress to its declared size".into()));
            continue;
        }
        visit(start, at + 12 + stored, name, Ok(&out));
    }
}

/// Writes the inflated DXBC container of each requested `--compute K` and each stage of each
/// `--graphics K` into `out`, matched by the container's `HASH` part. Returns `(label, written_path)`
/// for every requested stage, with `None` when no matching container was found in `shaders.rpf`.
pub(crate) fn export_containers(
    game: &Path,
    out: &Path,
    compute: &[usize],
    graphics: &[usize],
) -> Result<Vec<(String, Option<String>)>, String> {
    use std::collections::HashMap;

    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let db = Shipped::open(game)?;
    let mut wanted: Vec<(String, [u8; 16])> = Vec::new();
    for &k in compute {
        if k >= db.compute_count() {
            return Err(format!(
                "compute {k}: out of range (shaders.rpf has {} compute entries)",
                db.compute_count()
            ));
        }
        let c = db.compute(k)?;
        let hash = source_hash(c.meta).ok_or_else(|| format!("compute {k}: no source hash in metadata"))?;
        wanted.push((format!("compute-{k}"), hash));
    }
    for &k in graphics {
        if k >= db.graphics_count() {
            return Err(format!(
                "graphics {k}: out of range (shaders.rpf has {} graphics entries)",
                db.graphics_count()
            ));
        }
        let g = db.graphics(k)?;
        if g.other_stages {
            eprintln!("graphics {k}: note: hull/domain/geometry stages present and not exported");
        }
        for (stage, piece) in [
            ("pixel", g.pixel),
            ("vertex", g.vertex_stage()),
            ("primitive", g.primitive),
        ] {
            if let Some((_, meta)) = piece {
                let hash = source_hash(meta)
                    .ok_or_else(|| format!("graphics {k} {stage}: no source hash in metadata"))?;
                wanted.push((format!("graphics-{k}-{stage}"), hash));
            }
        }
    }
    let mut by_hash: HashMap<[u8; 16], Vec<usize>> = HashMap::new();
    for (idx, (_, hash)) in wanted.iter().enumerate() {
        by_hash.entry(*hash).or_default().push(idx);
    }
    let mut found: Vec<Option<String>> = vec![None; wanted.len()];
    let mut write_err: Option<String> = None;
    visit_container_bytes(game, "", |name, bytes| {
        if write_err.is_some() {
            return;
        }
        let Ok(bytes) = bytes else { return };
        let Ok(container) = pengvin_shader::Container::parse(bytes) else { return };
        let Some(hash) = container
            .part(pengvin_shader::FourCC(*b"HASH"))
            .and_then(|part| part.data.get(4..20))
            .and_then(|s| <[u8; 16]>::try_from(s).ok())
        else {
            return;
        };
        let Some(slots) = by_hash.get(&hash) else { return };
        for &slot in slots {
            if found[slot].is_some() {
                continue;
            }
            let file = format!("{}-{name}.dxbc", wanted[slot].0);
            let path = out.join(&file);
            match fs::write(&path, bytes) {
                Ok(()) => found[slot] = Some(file),
                Err(e) => {
                    write_err = Some(format!("{}: {e}", path.display()));
                    return;
                }
            }
        }
    })?;
    if let Some(err) = write_err {
        return Err(err);
    }
    Ok(wanted.into_iter().zip(found).map(|((label, _), file)| (label, file)).collect())
}

/// A shader file's source hash: its HASH part, as a stage meta ends with it ([`source_hash`]).
pub(crate) fn container_hash(bytes: &[u8]) -> Option<[u8; 16]> {
    let container = pengvin_shader::Container::parse(bytes).ok()?;
    container.part(pengvin_shader::FourCC(*b"HASH"))?.data.get(4..20)?.try_into().ok()
}

/// A graphics entry's stages that a pipeline is made of, by stream slot (0 VS, 1 PS, 5 MS): the
/// vertex piece of a mesh entry is not one.
fn entry_stage_metas<'a>(g: &Graphics<'a>) -> [(usize, Option<&'a [u8]>); 3] {
    let vertex = if g.primitive.is_some() { None } else { g.vertex };
    [(1, g.pixel), (0, vertex), (5, g.primitive)].map(|(slot, piece)| (slot, piece.map(|(_, meta)| meta)))
}

/// The source hash of each shader file entry `g`'s stages name ([`entry_containers`] reads them).
pub(crate) fn entry_files(g: &Graphics<'_>) -> impl Iterator<Item = [u8; 16]> {
    entry_stage_metas(g).into_iter().filter_map(|(_, meta)| source_hash(meta?))
}

/// A shader file's signature part (`OSG1`, `ISG1`) as (lower-case semantic, index, system value)
/// rows, in order; None where it has no such part or the part is cut short.
pub(crate) fn signature_rows(bytes: &[u8], part: [u8; 4]) -> Option<Vec<(Vec<u8>, u32, u32)>> {
    let c = pengvin_shader::Container::parse(bytes).ok()?;
    let sig = c.part(pengvin_shader::FourCC(part))?.data;
    let at = |b: &[u8], o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
    let (count, start) = (at(sig, 0)? as usize, at(sig, 4)? as usize);
    let mut rows = Vec::new();
    for k in 0..count.min(256) {
        let row = sig.get(start + 32 * k..start + 32 * (k + 1))?;
        let name = sig.get(at(row, 4)? as usize..)?.split(|&b| b == 0).next()?.to_ascii_lowercase();
        rows.push((name, at(row, 8)?, at(row, 12)?));
    }
    Some(rows)
}

/// Every generic input (system value 0) of a pixel file's `inputs` is among a vertex-like file's
/// `outputs` under the same semantic and index.
pub(crate) fn link_fits(outputs: &[(Vec<u8>, u32, u32)], inputs: &[(Vec<u8>, u32, u32)]) -> bool {
    inputs.iter().filter(|(_, _, sv)| *sv == 0).all(|(n, i, _)| outputs.iter().any(|(m, j, _)| m == n && i == j))
}

/// A shader file as [`pairs_within_groups`] takes it: its group (effect id, or the binary that
/// embeds it), its hash, its stream slot (0 vertex, 1 pixel, 5 mesh) and its signature rows
/// (outputs for a vertex-like file, inputs for a pixel file).
pub(crate) struct GroupedFile {
    pub group: String,
    pub hash: [u8; 16],
    pub slot: usize,
    pub rows: Vec<(Vec<u8>, u32, u32)>,
}

/// D31: the vertex × pixel pairs a stream description may name with no graphics entry pairing
/// them: each pixel file that is not `paired` elsewhere with each vertex-like file (VS or MS) of its
/// group that writes every generic input it reads ([`link_fits`]). Sorted, without repeats.
pub(crate) fn pairs_within_groups(files: &[GroupedFile], paired: &std::collections::HashSet<[u8; 16]>) -> Vec<([u8; 16], [u8; 16])> {
    let mut groups: std::collections::HashMap<&str, (Vec<&GroupedFile>, Vec<&GroupedFile>)> = std::collections::HashMap::new();
    for f in files {
        let g = groups.entry(f.group.as_str()).or_default();
        match f.slot {
            1 if !paired.contains(&f.hash) => g.1.push(f),
            0 | 5 => g.0.push(f),
            _ => {}
        }
    }
    let mut out: Vec<([u8; 16], [u8; 16])> = groups
        .values()
        .flat_map(|(vs, ps)| ps.iter().flat_map(move |p| vs.iter().filter(|v| link_fits(&v.rows, &p.rows)).map(move |v| (v.hash, p.hash))))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[path = "effect_passes.rs"]
mod effect_passes;

use effect_passes::Effects;

pub(crate) type Pass = ([u8; 16], Option<[u8; 16]>);

/// Vertex files by the hash of the technique that names them.
pub(crate) type Techniques = std::collections::BTreeMap<u32, std::collections::BTreeSet<[u8; 16]>>;

/// A shader file and its source hash.
pub(crate) type HashedFile = ([u8; 16], Vec<u8>);

/// What [`shader_files`] reads.
pub(crate) struct ShaderFiles {
    /// The files the graphics entries' stages and `passes` name, by source hash.
    pub files: std::collections::HashMap<[u8; 16], Vec<u8>>,
    pub passes: Vec<Pass>,
    /// The archive's vertex files by technique; empty where its passes were left out.
    pub techniques: Techniques,
    /// How many shader files the archive and the binaries hold.
    pub read: usize,
    /// Why the archive's passes were left out, where they were.
    pub passes_skipped: Option<String>,
    /// Files left out because an earlier one of other code has their source hash ([`keep_first`]).
    pub other_code: usize,
}

/// Keeps `bytes` under `hash` unless a file is already there: the title names a file by its hash,
/// so one per hash is built. True where the one already there is of other code, which is then a
/// file no job builds.
fn keep_first(files: &mut std::collections::HashMap<[u8; 16], Vec<u8>>, hash: [u8; 16], bytes: impl AsRef<[u8]> + Into<Vec<u8>>) -> bool {
    match files.entry(hash) {
        std::collections::hash_map::Entry::Occupied(kept) => kept.get().as_slice() != bytes.as_ref(),
        std::collections::hash_map::Entry::Vacant(free) => {
            free.insert(bytes.into());
            false
        }
    }
}

/// The shader files the precompile builds from, in one read of the archive and one of each binary:
/// those some graphics entry's stages name, the files `embedded` (the title's binaries, relative to
/// `game`) hold for stages the archive has no file for, and every pass to build with its files. The passes are the archive's graphics passes (a vertex-like file and an
/// optional pixel file, by the effects' pass tables) and the pairs of the files the binaries embed,
/// which have no such table ([`embedded_pairs`]). A pass an entry also draws is left in: the
/// precompile plans it only where that entry's file job is not built. (This file names nothing
/// else of the crate: an example includes it on its own.)
pub(crate) fn shader_files(game: &Path, db: &Shipped, embedded: &[&str], slot: fn(&[u8]) -> Option<usize>, threads: usize) -> Result<ShaderFiles, String> {
    let mut named = std::collections::HashSet::new();
    let mut held = std::collections::HashSet::new();
    for k in 0..db.graphics_count() {
        if let Ok(g) = db.graphics(k) {
            named.extend(entry_files(&g));
        }
        held.extend(db.graphics_stage_metas(k).unwrap_or_default().into_iter().filter_map(source_hash));
    }
    let path = game.join("shaders.rpf");
    let archive = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut files: std::collections::HashMap<[u8; 16], Vec<u8>> = std::collections::HashMap::new();
    let mut index = Vec::new();
    let mut invalid = false;
    let mut other_code = 0;
    visit_files(&archive, "", |start, end, _, bytes| {
        let Some((bytes, hash)) = bytes.ok().and_then(|bytes| Some((bytes, container_hash(bytes)?))) else {
            invalid = true;
            return;
        };
        index.push(effect_passes::File { start, end, hash });
        // Which of them a pass names is known only once every file is read.
        other_code += usize::from(keep_first(&mut files, hash, bytes));
    });
    let read_passes = if invalid {
        Err("an unreadable shader file in an effect bank".to_string())
    } else {
        effect_passes::graphics(&archive, &index).ok_or_else(|| "an effect bank or pass table that does not read".to_string())
    };
    drop(archive);
    let mut binaries = Vec::new();
    for f in embedded {
        binaries.push((*f, embedded_containers(&game.join(f))?));
    }
    held.extend(index.iter().map(|f| f.hash));
    let pairs = embedded_pairs(&binaries, &held, slot, threads)?;
    let (read_passes, techniques) = match read_passes {
        Ok(Effects { passes, techniques }) => (Ok(passes), techniques),
        Err(why) => (Err(why), Techniques::new()),
    };
    let (passes, passes_skipped) = passes_with(read_passes, pairs);
    let read = index.len() + binaries.iter().map(|(_, found)| found.len()).sum::<usize>();
    named.extend(passes.iter().flat_map(|(v, p)| std::iter::once(*v).chain(*p)));
    files.retain(|hash, _| named.contains(hash));
    for (hash, bytes) in binaries.into_iter().flat_map(|(_, found)| found) {
        if named.contains(&hash) {
            other_code += usize::from(keep_first(&mut files, hash, bytes));
        }
    }
    Ok(ShaderFiles { files, passes, techniques, read, passes_skipped, other_code })
}

/// The pairs of the shader files each of the title's `binaries` embeds: in one binary, each pixel
/// file not `held` (by a graphics entry or the archive) with each vertex-like file that writes what
/// it reads ([`pairs_within_groups`]). A vertex-like file pairs in every binary that embeds it,
/// whatever else holds it.
fn embedded_pairs(
    binaries: &[(&str, Vec<HashedFile>)],
    held: &std::collections::HashSet<[u8; 16]>,
    slot: fn(&[u8]) -> Option<usize>,
    threads: usize,
) -> Result<Vec<([u8; 16], [u8; 16])>, String> {
    let mut files: Vec<(&str, [u8; 16], &[u8])> = Vec::new();
    for (binary, found) in binaries {
        let mut seen = std::collections::HashSet::new();
        files.extend(found.iter().filter(|(hash, _)| seen.insert(*hash)).map(|(hash, bytes)| (*binary, *hash, bytes.as_slice())));
    }
    let per = files.len().div_ceil(threads.max(1)).max(1);
    let grouped: Vec<GroupedFile> = std::thread::scope(|s| {
        let parts: Vec<_> = files
            .chunks(per)
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .filter_map(|(binary, hash, bytes)| {
                            let slot = slot(bytes)?;
                            let rows = signature_rows(bytes, if slot == 1 { *b"ISG1" } else { *b"OSG1" })?;
                            Some(GroupedFile { group: format!("binary {binary}"), hash: *hash, slot, rows })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        collect_chunks(parts)
    })?;
    Ok(pairs_within_groups(&grouped, held))
}

/// The passes to build: the archive's, or none (with why) where they did not read, and the
/// embedded pairs either way.
fn passes_with(archive: Result<std::collections::BTreeSet<Pass>, String>, embedded: Vec<([u8; 16], [u8; 16])>) -> (Vec<Pass>, Option<String>) {
    let (mut passes, skipped) = match archive {
        Ok(passes) => (passes, None),
        Err(why) => (std::collections::BTreeSet::new(), Some(why)),
    };
    passes.extend(embedded.into_iter().map(|(v, p)| (v, Some(p))));
    (passes.into_iter().collect(), skipped)
}

/// A graphics entry's stages as the archive's shader files, by stream slot, the way a stream
/// description naming those files gives them; None where a stage has no file.
pub(crate) fn entry_containers<'f>(g: &Graphics<'_>, files: &'f std::collections::HashMap<[u8; 16], Vec<u8>>) -> Option<[Option<&'f [u8]>; 6]> {
    let mut out: [Option<&[u8]>; 6] = [None; 6];
    for (slot, meta) in entry_stage_metas(g) {
        if let Some(meta) = meta {
            out[slot] = Some(files.get(&source_hash(meta)?)?.as_slice());
        }
    }
    Some(out)
}

pub(crate) fn program_names(game: &Path) -> Result<Vec<(u64, String)>, String> {
    let mut names = Vec::new();
    visit_named_containers(game, "", |name, container| {
        let hash = container.ok().and_then(|c| c.part(pengvin_shader::FourCC(*b"HASH")).and_then(|part| part.data.get(4..12)).map(<[u8]>::to_vec));
        if let Some(hash) = hash.and_then(|hash| <[u8; 8]>::try_from(hash).ok()) {
            names.push((u64::from_le_bytes(hash), name.to_owned()));
        }
    })?;
    Ok(names)
}

/// Each shader container embedded in `file` (a DXBC header whose declared size fits the file and
/// that parses with a HASH part) as its HASH and its bytes, in file order.
pub(crate) fn embedded_containers(file: &Path) -> Result<Vec<HashedFile>, String> {
    match fs::read(file) {
        Ok(bytes) => Ok(containers_in(&bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound && file.extension().is_some_and(|ext| ext == "dll") => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", file.display())),
    }
}

pub(crate) fn containers_in(bytes: &[u8]) -> Vec<HashedFile> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(k) = bytes.get(from..).and_then(|rest| rest.windows(4).position(|w| w == b"DXBC")) {
        let at = from + k;
        from = at + 4;
        let Some(size) = bytes.get(at + 24..at + 28).map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize) else { continue };
        let Some(one) = bytes.get(at..at.saturating_add(size)) else { continue };
        if let Some(hash) = container_hash(one) {
            found.push((hash, one.to_vec()));
            from = at + size.max(4);
        }
    }
    found
}

pub(crate) fn embedded_hashes(file: &Path) -> Vec<[u8; 16]> {
    let Ok(bytes) = fs::read(file) else { return Vec::new() };
    let mut found = Vec::new();
    visit_embedded(&bytes, |c, _| {
        if let Some(hash) = c.part(pengvin_shader::FourCC(*b"HASH")).and_then(|p| p.data.get(4..20)) {
            found.extend(<[u8; 16]>::try_from(hash));
        }
    });
    found
}

pub(crate) fn visit_embedded(bytes: &[u8], mut visit: impl FnMut(&pengvin_shader::Container<'_>, &[u8])) {
    let mut from = 0;
    while let Some(k) = bytes.get(from..).and_then(|rest| rest.windows(4).position(|w| w == b"DXBC")) {
        let at = from + k;
        from = at + 4;
        let Ok(c) = pengvin_shader::Container::parse(&bytes[at..]) else { continue };
        let size = u32_at(bytes, at + 24) as usize;
        visit(&c, &bytes[at..at + size]);
    }
}

impl Graphics<'_> {
    fn vertex_stage(&self) -> Option<(&[u8], &[u8])> {
        if self.primitive.is_some() { None } else { self.vertex }
    }

    pub fn source(&self) -> [u8; 32] {
        graphics_source(self.header, self.targets, self.pixel, self.vertex_stage(), self.primitive)
    }
}

impl Compute<'_> {
    pub fn source(&self) -> [u8; 32] {
        compute_source(self.packet, self.hash, self.code, self.meta)
    }
}

fn zlib_header(b: &[u8]) -> bool {
    b.len() >= 2 && b[0] == 0x78 && b[1] & 0x20 == 0 && (u16::from(b[0]) << 8 | u16::from(b[1])) % 31 == 0
}

fn find(archive: &[u8]) -> Option<usize> {
    (0..archive.len().saturating_sub(2))
        .step_by(FIRST_ALIGN)
        .filter(|&at| zlib_header(&archive[at..]))
        .find(|&at| {
            let mut head = [0u8; 4];
            stream(&archive[at..], &mut head).is_some_and(|(_, out)| out == head.len()) && &head == MAGIC
        })
}

fn stream(input: &[u8], out: &mut [u8]) -> Option<(usize, usize)> {
    let mut z = zlib_rs::Inflate::new(true, 15);
    let status = z.decompress(input, out, zlib_rs::InflateFlush::NoFlush).ok()?;
    let done = status == zlib_rs::Status::StreamEnd;
    (done || z.total_out() as usize == out.len()).then(|| (z.total_in() as usize, z.total_out() as usize))
}

fn block(input: &[u8], at: usize, out: &mut [u8]) -> Result<usize, String> {
    let want = out.len();
    let mut z = zlib_rs::Inflate::new(true, 15);
    let mut status = z
        .decompress(input, out, zlib_rs::InflateFlush::NoFlush)
        .map_err(|e| format!("pipeline database: stream at {at:#x}: {e:?}"))?;
    if status != zlib_rs::Status::StreamEnd && z.total_out() as usize == want {
        let used = z.total_in() as usize;
        status = z
            .decompress(&input[used..], &mut [0u8; 1], zlib_rs::InflateFlush::NoFlush)
            .map_err(|e| format!("pipeline database: stream at {at:#x}: {e:?}"))?;
    }
    if status != zlib_rs::Status::StreamEnd || z.total_out() as usize != want {
        return Err(format!("pipeline database: stream at {at:#x} gives {} of {want} bytes", z.total_out()));
    }
    Ok(z.total_in() as usize)
}

fn decoded_size(input: &[u8]) -> Result<usize, String> {
    let mut head = [0u8; HEADER];
    stream(input, &mut head).ok_or("pipeline database: its first stream does not inflate")?;
    let n = |at: usize| u32_at(&head, at) as usize;
    let total = HEADER
        + n(0x50) * GRAPHICS_ENTRY
        + n(0x54) * COMPUTE_ENTRY
        + 8 * (n(0x58) + n(0x5c))
        + n(0x60)
        + n(0x64);
    Ok(total)
}

fn inflate(total: usize, mut at: usize, mut read: impl FnMut(usize, &mut [u8]) -> Result<usize, String>) -> Result<Vec<u8>, String> {
    let mut data = vec![0u8; total];
    for out in data.chunks_mut(CHUNK) {
        at = (at + read(at, out)?).next_multiple_of(NEXT_ALIGN);
    }
    Ok(data)
}

pub(crate) fn export(game: &Path, out: &Path) -> Result<(usize, usize, usize), String> {
    let db = Shipped::open(game)?;
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (mut graphics, mut compute, mut other) = (0, 0, 0);
    for k in 0..db.graphics_count() {
        let Ok(g) = db.graphics(k) else {
            other += 1;
            continue;
        };
        if g.other_stages {
            other += 1;
            continue;
        }
        let dir = out.join(format!("1c8_{k:016x}"));
        write_graphics(&dir, &g).map_err(|e| format!("{}: {e}", dir.display()))?;
        graphics += 1;
    }
    for k in 0..db.compute_count() {
        let Ok(c) = db.compute(k) else {
            other += 1;
            continue;
        };
        let dir = out.join(format!("218_{k:016x}"));
        write_pieces(&dir, &[(1, c.packet), (3, c.hash), (5, c.code), (7, c.meta)])
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        compute += 1;
    }
    Ok((graphics, compute, other))
}

fn write_graphics(dir: &Path, g: &Graphics<'_>) -> io::Result<()> {
    let mut files = vec![(1, g.header), (3, g.targets)];
    for (i, piece) in [(5, g.pixel), (9, g.vertex_stage()), (13, g.primitive)] {
        if let Some((code, meta)) = piece {
            files.push((i, code));
            files.push((i + 2, meta));
        }
    }
    write_pieces(dir, &files)
}

fn write_pieces(dir: &Path, files: &[(usize, &[u8])]) -> io::Result<()> {
    match fs::create_dir(dir) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && fs::symlink_metadata(dir)?.is_dir() => {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let name = entry.file_name();
                let piece = name.to_str().and_then(|name| name.strip_prefix('w')?.strip_suffix(".bin")?.split_once('_'));
                if piece.is_some_and(|(word, size)| word.parse::<usize>().is_ok() && usize::from_str_radix(size, 16).is_ok()) {
                    fs::remove_file(entry.path())?;
                }
            }
        }
        Err(e) => return Err(e),
    }
    for (i, data) in files {
        fs::write(dir.join(format!("w{i}_{:x}.bin", data.len())), data)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    #[ignore = "reads the title's shaders.rpf from config.toml's game"]
    fn the_shipped_ray_programs_lower_and_validate_in_both_wave_modes() {
        use pengvin_probe::Mutex;
        use pengvin_shader::spirv::{RayNodes, ShaderOptions, SpirvError, Target, Wave64, translate_gfx10_to_spirv};
        const REFUSAL: &str = "ray queries under Wave64::Paired with coop_barrier are not supported yet";
        const RECORDS: &str = "the title on NVIDIA, dev.rt_cores";
        const ARMS: [(&str, Wave64, bool, bool); 4] = [
            ("native", Wave64::Native, false, false),
            ("native+skip_aabbs", Wave64::Native, false, true),
            ("paired+nvidia", Wave64::Paired, true, true),
            (RECORDS, Wave64::Paired, true, true),
        ];
        #[derive(Clone, Copy, PartialEq)]
        enum Answer {
            Valid,
            Invalid,
            Refused,
            Other,
        }
        let game = pengvin_core::paths::configured("game").expect("game in config.toml");
        let db = Shipped::open(Path::new(&game)).unwrap();
        let walks = Target::default();
        let mut seen = std::collections::HashSet::new();
        let mut programs = Vec::new();
        for k in 0..db.compute_count() {
            let c = db.compute(k).unwrap();
            let p = pengvin_shader::fspx_compute_slices(c.packet, c.hash, c.code, c.meta, None).unwrap();
            let Some(census) = pengvin_shader::spirv::rt_census(&p.code, p.wave64, &walks).unwrap() else {
                continue;
            };
            if seen.insert((census.id, census.wave64)) {
                programs.push((census.id, p));
            }
        }
        assert!(!programs.is_empty(), "no shipped compute program has a BVH intersect");
        let answer = |p: &pengvin_shader::NativeProgram, name, mode, nvidia, skip_aabbs| {
            let mut opts = ShaderOptions::from_native(p);
            opts.target.ray_nodes = RayNodes::Structures;
            opts.target.wave64 = mode;
            opts.target.nvidia_shapes = nvidia;
            if name == RECORDS {
                opts.target = Target { ray_nodes: RayNodes::Structures, ..crate::vk::host::nvidia_target() };
                opts.rq_null_tlas_counter = super::super::rq_null_tlas::counter(&opts.target);
                opts.rq_part_off = super::super::rq_null_tlas::part_switch(&opts.target, pengvin_shader::spirv::program_id(&p.code));
                opts.rq_living_tops = super::super::rq_null_tlas::living_tops(&opts.target);
                assert!(opts.rq_living_tops.is_some(), "top trees are found through their records");
                if super::super::native::select(&p.code, &opts).is_some() {
                    return (Answer::Other, "a hand-written program that knows no records stands in".into());
                }
            }
            opts.target.ray_traversal_primitive_culling = skip_aabbs;
            match translate_gfx10_to_spirv(&p.code, &opts) {
                Err(SpirvError::Lowering(why)) if why.contains(REFUSAL) => {
                    return (Answer::Refused, "refused: ray query under a non-uniform barrier".to_string());
                }
                Err(e) => return (Answer::Other, e.to_string()),
                Ok(_) => (),
            }
            opts.strip_custom_ext_for_validation = true;
            match translate_gfx10_to_spirv(&p.code, &opts).map_err(|e| e.to_string()).and_then(|c| spirv_val(&c.words)) {
                Ok(()) => (Answer::Valid, "lowered, valid".to_string()),
                Err(why) => (Answer::Invalid, format!("lowered, spirv-val: {}", why.lines().next().unwrap_or_default())),
            }
        };
        let next = Mutex::new(0usize);
        let answers = Mutex::new(vec![[const { (Answer::Other, String::new()) }; ARMS.len()]; programs.len()]);
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
                scope.spawn(|| {
                    loop {
                        let k = {
                            let mut next = next.lock().unwrap();
                            *next += 1;
                            *next - 1
                        };
                        let Some((_, p)) = programs.get(k) else { break };
                        let both = ARMS.map(|(name, mode, nvidia, skip_aabbs)| answer(p, name, mode, nvidia, skip_aabbs));
                        answers.lock().unwrap()[k] = both;
                    }
                });
            }
        });
        let answers = answers.into_inner().unwrap();
        let mut rows = String::from("program\twave\tthreads\tarm\tanswer\n");
        for ((id, p), both) in programs.iter().zip(&answers) {
            let threads = ShaderOptions::from_native(p).workgroup_size;
            for ((name, ..), (_, text)) in ARMS.iter().zip(both) {
                rows += &format!("{id:08x}\t{}\t{threads:?}\t{name}\t{text}\n", if p.wave64 { 64 } else { 32 });
            }
        }
        let out = std::env::temp_dir().join("pengvin-rt-census");
        fs::create_dir_all(&out).unwrap();
        let file = out.join("paired.tsv");
        fs::write(&file, rows).unwrap();
        let wave64 = programs.iter().filter(|(_, p)| p.wave64).count();
        println!("shipped programs with a ray walk: {} ({wave64} in 64-lane waves)", programs.len());
        let mut wrong = 0;
        for (arm, (name, ..)) in ARMS.iter().enumerate() {
            let count = |what| answers.iter().filter(|both| both[arm].0 == what).count();
            let (valid, invalid, refused, other) =
                (count(Answer::Valid), count(Answer::Invalid), count(Answer::Refused), count(Answer::Other));
            println!(
                "{name}: {valid} lowered and valid, {invalid} lowered and rejected by spirv-val, \
                 {refused} refused for a ray query under a non-uniform barrier, {other} other"
            );
            wrong += invalid + refused + other;
        }
        println!("rows: {}", file.display());
        assert_eq!(wrong, 0, "shipped ray programs that do not lower to valid SPIR-V; the rows say which and why");
    }

    #[test]
    #[ignore = "reads the title's shaders.rpf from config.toml's game"]
    fn every_shipped_sun_trace_takes_the_alpha_test_and_validates() {
        use pengvin_shader::spirv::{Addresses, Descriptors, RayNodes, ShaderOptions, Target, Wave64, program_id, sun_trace, translate_gfx10_to_spirv};
        let amd = Target { ray_nodes: RayNodes::Structures, ..Target::default() };
        let indexed = Target { descriptors: Descriptors::Indexed, ..amd };
        let nvidia = Target { addresses: Addresses::Rebased, wave64: Wave64::Paired, nvidia_shapes: true, ..indexed };
        let game = pengvin_core::paths::configured("game").expect("game in config.toml");
        let db = Shipped::open(Path::new(&game)).unwrap();
        let mut programs = std::collections::HashMap::new();
        for k in 0..db.compute_count() {
            let c = db.compute(k).unwrap();
            let id = program_id(c.code);
            if sun_trace(id) {
                programs.entry(id).or_insert_with(|| pengvin_shader::fspx_compute_slices(c.packet, c.hash, c.code, c.meta, None).unwrap());
            }
        }
        assert_eq!(programs.len(), 10);
        std::thread::scope(|scope| {
            for (id, p) in &programs {
                for (name, target) in [("raw", amd), ("indexed", indexed), ("nvidia", nvidia)] {
                    scope.spawn(move || {
                        let words = |sun_alpha| {
                            let opts = ShaderOptions { sun_alpha, strip_custom_ext_for_validation: true, target, ..ShaderOptions::from_native(p) };
                            translate_gfx10_to_spirv(&p.code, &opts).unwrap_or_else(|e| panic!("{id:08x} {name}: {e}")).words
                        };
                        let tested = words(true);
                        assert_ne!(tested, words(false), "{id:08x} {name}: the test was left out");
                        spirv_val(&tested).unwrap_or_else(|e| panic!("{id:08x} {name}: {e}"));
                    });
                }
            }
        });
    }

    /// `spirv-val` on `words`, for Vulkan 1.4 as the ray-query tests ask. A validator that cannot
    /// be run is an error, not a pass.
    fn spirv_val(words: &[u32]) -> Result<(), String> {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut child = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.4"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spirv-val did not start: {e}"))?;
        // The validator may answer before it has read everything; its verdict is what counts.
        let fed = child.stdin.take().unwrap().write_all(&bytes);
        let out = child.wait_with_output().map_err(|e| format!("spirv-val: {e}"))?;
        if out.status.success() {
            fed.map_err(|e| format!("spirv-val did not read the program: {e}"))
        } else {
            Err(String::from_utf8_lossy(&out.stderr).into_owned())
        }
    }
}

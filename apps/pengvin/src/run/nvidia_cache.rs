use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const FILE_MAGIC: &[u8; 4] = b"CDVN";
const NARROW: u32 = 3 << 16;
const WIDE: u32 = 4 << 16;
const HEADER: usize = 32;
const NARROW_ENTRY: usize = 24;
const RECORD_MAGIC: u32 = 0x9846_a19d;

type Key = [u8; 16];

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Widened {
    pub files: usize,
    pub shaders: usize,
    pub recovered: usize,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn format(path: &Path) -> io::Result<Option<u32>> {
    let mut header = [0; 8];
    match File::open(path)?.read_exact(&mut header) {
        Err(why) if why.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        result => result?,
    }
    Ok((header[..4] == *FILE_MAGIC).then(|| word(&header, 4)))
}

fn entries(dir: &Path) -> io::Result<Vec<PathBuf>> {
    match std::fs::read_dir(dir) {
        Err(why) if matches!(why.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => Ok(Vec::new()),
        entries => entries?.map(|entry| Ok(entry?.path())).collect(),
    }
}

fn files(cache: &Path) -> io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for device in entries(&cache.join("GLCache"))? {
        for driver in entries(&device)? {
            found.extend(entries(&driver)?.into_iter().filter(|path| {
                path.extension().is_some_and(|ext| ext == "toc" || ext == "bin")
            }));
        }
    }
    Ok(found)
}

fn formats(cache: &Path) -> io::Result<Vec<(PathBuf, u32)>> {
    files(cache)?.into_iter().filter_map(|path| match format(&path) {
        Ok(format) => format.map(|format| Ok((path, format))),
        Err(why) => Some(Err(why)),
    }).collect()
}

pub fn takes_wide_index(cache: &Path) -> bool {
    formats(cache).is_ok_and(|found| found.iter().all(|&(_, format)| format == WIDE))
}

fn records(bin: &File) -> io::Result<Vec<(Key, u64, u32)>> {
    let len = bin.metadata()?.len();
    let mut found = Vec::new();
    let mut at = HEADER as u64;
    let mut record = [0; HEADER];
    while at + HEADER as u64 <= len {
        bin.read_exact_at(&mut record, at)?;
        let size = word(&record, 28);
        let end = at + HEADER as u64 + u64::from(size);
        if word(&record, 0) != RECORD_MAGIC || end > len {
            break;
        }
        found.push((record[4..20].try_into().unwrap(), at, size));
        at = end;
    }
    Ok(found)
}

struct Ready {
    bin: File,
    header: [u8; HEADER],
    toc: PathBuf,
    index: tempfile::NamedTempFile,
    shaders: usize,
    recovered: usize,
}

fn invalid(why: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, why)
}

fn prepare(toc: &Path) -> io::Result<Ready> {
    let old = std::fs::read(toc)?;
    let bin = File::options().read(true).write(true).open(toc.with_extension("bin"))?;
    let mut header = [0; HEADER];
    bin.read_exact_at(&mut header, 0)?;
    if old.len() < HEADER
        || old[..4] != header[..4]
        || old[8..HEADER] != header[8..]
        || word(&old, 4) != NARROW
        || !matches!(word(&header, 4), NARROW | WIDE)
    {
        return Err(invalid("the index and its data are of different formats"));
    }
    header[4..8].copy_from_slice(&WIDE.to_le_bytes());
    let mut records = records(&bin)?;
    let stored: HashSet<(Key, u32)> = records.iter().map(|&(key, at, _)| (key, at as u32)).collect();
    let indexed: HashSet<(Key, u32)> = old[HEADER..].as_chunks::<NARROW_ENTRY>().0.iter()
        .map(|entry| (entry[..16].try_into().unwrap(), word(entry, 16)))
        .collect();
    if !indexed.is_subset(&stored) {
        return Err(invalid("the index names shaders its data does not hold"));
    }
    let known: HashSet<Key> = indexed.iter().map(|&(key, _)| key).collect();
    let mut kept = HashSet::new();
    records.retain(|&(key, ..)| kept.insert(key));
    let mut index = tempfile::NamedTempFile::new_in(toc.parent().unwrap_or(Path::new(".")))?;
    let mut out = BufWriter::new(index.as_file_mut());
    out.write_all(&header)?;
    for (key, at, size) in &records {
        out.write_all(key)?;
        out.write_all(&at.to_le_bytes())?;
        out.write_all(&u64::from(*size).to_le_bytes())?;
    }
    out.flush()?;
    drop(out);
    index.as_file().set_permissions(std::fs::metadata(toc)?.permissions())?;
    index.as_file().sync_all()?;
    Ok(Ready {
        bin,
        header,
        toc: toc.to_owned(),
        index,
        shaders: records.len(),
        recovered: kept.difference(&known).count(),
    })
}

pub fn widen(cache: &Path) -> io::Result<Option<Widened>> {
    let found = formats(cache)?;
    if found.iter().any(|&(_, format)| !matches!(format, NARROW | WIDE)) {
        return Err(invalid("unknown shader cache format"));
    }
    let begun = found.iter().any(|&(_, format)| format == WIDE);
    let full = || found.iter().any(|(path, _)| std::fs::metadata(path).is_ok_and(|file| file.len() > u64::from(u32::MAX)));
    if found.iter().all(|&(_, format)| format == WIDE) || !begun && !full() {
        return Ok(None);
    }
    let narrow: HashSet<PathBuf> = found.iter()
        .filter(|&&(_, format)| format == NARROW)
        .map(|(path, _)| path.with_extension("toc"))
        .collect();
    let ready = narrow.iter()
        .map(|toc| prepare(toc).map_err(|why| io::Error::new(why.kind(), format!("{}: {why}", toc.display()))))
        .collect::<io::Result<Vec<_>>>()?;
    let mut widened = Widened { files: ready.len(), ..Widened::default() };
    for Ready { bin, header, toc, index, shaders, recovered } in ready {
        bin.write_all_at(&header, 0)?;
        bin.sync_all()?;
        index.persist(toc)?;
        widened.shaders += shaders;
        widened.recovered += recovered;
    }
    Ok(Some(widened))
}

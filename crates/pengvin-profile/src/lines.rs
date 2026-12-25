use std::{borrow::Cow, collections::HashMap, io::Read};

use gimli::{AttributeValue, EndianSlice, LittleEndian, SectionId};
use object::{CompressionFormat, Object, ObjectSection};

type Slice<'a> = EndianSlice<'a, LittleEndian>;

struct Units<'a> {
    input: Box<dyn Read + 'a>,
    bytes: Vec<u8>,
    remaining: u64,
    offset: usize,
}

impl<'a> Units<'a> {
    fn new(file: &object::File<'a>, id: SectionId) -> Option<Self> {
        let data = file.section_by_name(id.name())?.compressed_data().ok()?;
        let input: Box<dyn Read> = match data.format {
            CompressionFormat::None => Box::new(data.data),
            CompressionFormat::Zlib => Box::new(flate2::bufread::ZlibDecoder::new(data.data)),
            _ => return None,
        };
        Some(Self {
            input,
            bytes: Vec::new(),
            remaining: data.uncompressed_size,
            offset: 0,
        })
    }

    fn next(&mut self) -> Option<(usize, &[u8])> {
        let mut header = [0; 12];
        self.input.read_exact(&mut header[..4]).ok()?;
        if header[..4] == [0xff; 4] {
            self.input.read_exact(&mut header[4..]).ok()?;
        }
        let (len, format) =
            gimli::Reader::read_initial_length(&mut Slice::new(&header, LittleEndian)).ok()?;
        let start = self.offset;
        let head = usize::from(format.initial_length_size());
        let size = head.checked_add(len)?;
        self.remaining = self.remaining.checked_sub(size as u64)?;
        self.offset = start.checked_add(size)?;
        if size > 64 << 20 {
            return None;
        }
        self.bytes.clear();
        self.bytes.try_reserve(size).ok()?;
        self.bytes.resize(size, 0);
        self.bytes[..head].copy_from_slice(&header[..head]);
        self.input.read_exact(&mut self.bytes[head..]).ok()?;
        Some((start, &self.bytes))
    }
}

fn short(path: &str) -> &str {
    path.split_once("crates/")
        .or_else(|| path.split_once("apps/"))
        .map_or(path, |(_, rest)| rest)
}

pub fn lines(data: &[u8], wanted: &[u64]) -> HashMap<u64, String> {
    let mut found = HashMap::new();
    if wanted.is_empty() {
        return found;
    }
    let mut wanted: Vec<u64> = wanted.to_vec();
    wanted.sort_unstable();
    wanted.dedup();
    let Ok(file) = object::File::parse(data) else {
        return found;
    };
    let mut remaining = 256usize << 20;
    let mut load = |id: SectionId| -> Option<Cow<'_, [u8]>> {
        let section = file.section_by_name(id.name())?.compressed_data().ok()?;
        match section.format {
            CompressionFormat::None => Some(Cow::Borrowed(section.data)),
            CompressionFormat::Zlib => {
                let size = usize::try_from(section.uncompressed_size).ok()?;
                remaining = remaining.checked_sub(size)?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(size).ok()?;
                bytes.resize(size, 0);
                let n = libdeflater::Decompressor::new()
                    .zlib_decompress(section.data, &mut bytes)
                    .ok()?;
                (n == size).then_some(Cow::Owned(bytes))
            }
            _ => None,
        }
    };
    let Some(mut units) = Units::new(&file, SectionId::DebugLine) else {
        return found;
    };

    let address_size = if file.is_64() { 8 } else { 4 };

    let mut directories = HashMap::<usize, Vec<u64>>::new();
    let line_str = load(SectionId::DebugLineStr).unwrap_or_default();
    let line_str = gimli::DebugLineStr::new(&line_str, LittleEndian);
    let mut strings = None;
    while let Some((offset, data)) = units.next() {
        let lines = gimli::DebugLine::new(data, LittleEndian);
        let Ok(program) = lines.program(gimli::DebugLineOffset(0), address_size, None, None) else {
            continue;
        };
        let mut rows = program.rows();
        let mut before: Option<(u64, u64, u64)> = None;
        let mut hits: Vec<(u64, u64, u64)> = Vec::new();
        while let Ok(Some((_, row))) = rows.next_row() {
            let at = row.address();
            if let Some((from, file, line)) = before
                && from < at
            {
                let first = wanted.partition_point(|&address| address < from);
                for &address in wanted[first..].iter().take_while(|&&address| address < at) {
                    hits.push((address, file, line));
                }
            }
            before = if row.end_sequence() {
                None
            } else {
                Some((
                    at,
                    row.file_index(),
                    row.line().map_or(0, std::num::NonZeroU64::get),
                ))
            };
        }
        if hits.is_empty() {
            continue;
        }
        let header = rows.header();
        let mut text = |value: AttributeValue<Slice<'_>>| -> Option<String> {
            match value {
                AttributeValue::String(s) => Some(s.to_string_lossy().into_owned()),
                AttributeValue::DebugLineStrRef(at) => {
                    Some(line_str.get_str(at).ok()?.to_string_lossy().into_owned())
                }
                AttributeValue::DebugStrRef(at) => {
                    let data = strings
                        .get_or_insert_with(|| load(SectionId::DebugStr).unwrap_or_default());
                    Some(
                        gimli::DebugStr::new(data, LittleEndian)
                            .get_str(at)
                            .ok()?
                            .to_string_lossy()
                            .into_owned(),
                    )
                }
                _ => None,
            }
        };
        for (address, file, line) in hits {
            let Some(entry) = header.file(file) else {
                continue;
            };
            let name = text(entry.path_name()).unwrap_or_default();
            let folder = entry
                .directory(header)
                .and_then(&mut text)
                .unwrap_or_default();
            if header.version() < 5 && entry.directory_index() == 0 && !name.starts_with('/') {
                directories.entry(offset).or_default().push(address);
            }
            let path = if name.starts_with('/') || folder.is_empty() {
                name
            } else {
                format!("{folder}/{name}")
            };
            found.insert(address, format!("{}:{line}", short(&path)));
        }
    }
    if directories.is_empty() {
        return found;
    }
    drop(units);
    let Some(mut info) = Units::new(&file, SectionId::DebugInfo) else {
        return found;
    };
    let abbrev = load(SectionId::DebugAbbrev).unwrap_or_default();
    let abbrev = gimli::DebugAbbrev::new(&abbrev, LittleEndian);
    let strings = strings
        .or_else(|| load(SectionId::DebugStr))
        .unwrap_or_default();
    let strings = gimli::DebugStr::new(&strings, LittleEndian);
    while let Some((_, data)) = info.next() {
        let Ok(Some(header)) = gimli::DebugInfo::new(data, LittleEndian).units().next() else {
            continue;
        };
        let Ok(abbreviations) = header.abbreviations(&abbrev) else {
            continue;
        };
        let mut entries = header.entries(&abbreviations);
        let Ok(Some(root)) = entries.next_dfs() else {
            continue;
        };
        let Some(AttributeValue::DebugLineRef(at)) = root.attr_value(gimli::DW_AT_stmt_list) else {
            continue;
        };
        let Some(dir) = root
            .attr_value(gimli::DW_AT_comp_dir)
            .and_then(|v| v.string_value(&strings))
        else {
            continue;
        };
        if let Some(addresses) = directories.remove(&at.0) {
            for address in addresses {
                if let Some(path) = found.get_mut(&address) {
                    *path = short(&format!("{}/{path}", dir.to_string_lossy())).to_owned();
                }
            }
            if directories.is_empty() {
                break;
            }
        }
    }
    found
}

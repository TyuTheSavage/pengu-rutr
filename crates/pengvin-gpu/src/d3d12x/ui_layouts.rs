//! D31: the input layouts of the title's UI vertex shaders. Most are in no pipeline of the archive,
//! and a pipeline's code does not show the channels its shader leaves out. The title's executable holds them as data. Two arrays lie one after the other: the
//! technique each UI program draws with (by name hash) and the number of its vertex description.
//! A third array, elsewhere, points to the descriptions by that number, counted from one.
//!
//! The arrays are found by what they hold, not by address: the first is a long run of
//! words that are all names of the archive's techniques, and everything it leads to has to read.
//! The title's binaries have to hold exactly one such table between them, or no layout is taken.
//!
//! A technique is not always drawn with its own description. The title keeps the declaration with
//! the mesh's format, made from the description of the first technique to draw that format, and every
//! later technique draws the format with it. So any of the table's layouts that feeds a file may be
//! the one it is drawn with ([`shared`]).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use pengvin_shader::linkage::InputElement;

use super::shipped::{Techniques, signature_rows};

/// Shorter runs of technique hashes are taken for chance.
const FEWEST: usize = 16;
/// A vertex description: the element count at 32, then room for four elements.
const RECORD: usize = 0xb0;
const COUNT: usize = 0x20;
const ELEMENTS: usize = 0x28;
const ELEMENT: usize = 0x20;
/// The title's numbering of vertex semantics.
pub(super) const SEMANTICS: [&[u8]; 8] =
    [b"POSITION", b"NORMAL", b"TANGENT", b"BINORMAL", b"BLENDWEIGHT", b"BLENDINDICES", b"COLOR", b"TEXCOORD"];

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at.checked_add(8)?)?.try_into().ok()?))
}

/// A PE file's sections, to follow the addresses it holds.
pub(super) struct Image<'a> {
    bytes: &'a [u8],
    base: u64,
    /// (address from the base, file offset, size in the file, characteristics)
    sections: Vec<(u64, usize, usize, u32)>,
}

impl<'a> Image<'a> {
    pub(super) fn parse(bytes: &'a [u8]) -> Option<Self> {
        let pe = u32_at(bytes, 0x3c)? as usize;
        if bytes.get(pe..pe + 4)? != b"PE\0\0" {
            return None;
        }
        let short = |at: usize| Some(usize::from(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?)));
        let table = pe + 24 + short(pe + 20)?;
        let sections = (0..short(pe + 6)?)
            .map(|k| {
                let word = |o| u32_at(bytes, table + 40 * k + o);
                Some((u64::from(word(12)?), word(20)? as usize, word(16)? as usize, word(36)?))
            })
            .collect::<Option<_>>()?;
        Some(Self { bytes, base: u64_at(bytes, pe + 24 + 24)?, sections })
    }

    /// The `len` bytes of the file loaded at `address`.
    pub(super) fn at(&self, address: u64, len: usize) -> Option<&'a [u8]> {
        Some(self.found(address, len)?.0)
    }

    /// [`Image::at`], where the program cannot write.
    pub(super) fn constant(&self, address: u64, len: usize) -> Option<&'a [u8]> {
        const WRITE: u32 = 0x8000_0000;
        self.found(address, len).filter(|(_, flags)| flags & WRITE == 0).map(|(bytes, _)| bytes)
    }

    /// (address, size) of each function, from the table of their unwind data; None without one.
    pub(super) fn functions(&self) -> Option<Vec<(u64, usize)>> {
        // The fourth data directory of the 64-bit optional header.
        let entry = u32_at(self.bytes, 0x3c)? as usize + 24 + 112 + 8 * 3;
        let table = self.at(self.base + u64::from(u32_at(self.bytes, entry)?), u32_at(self.bytes, entry + 4)? as usize)?;
        let word = |row: &[u8; 12], o| u32_at(row, o).unwrap_or_default();
        let rows = table.as_chunks::<12>().0.iter().map(|row| (word(row, 0), word(row, 4)));
        Some(rows.filter_map(|(from, to)| Some((self.base + u64::from(from), to.checked_sub(from)? as usize))).collect())
    }

    fn found(&self, address: u64, len: usize) -> Option<(&'a [u8], u32)> {
        let at = address.checked_sub(self.base)?;
        let (start, file, size, flags) = *self.sections.iter().find(|(start, _, size, _)| at.checked_sub(*start).is_some_and(|o| o < *size as u64))?;
        let within = (at - start) as usize;
        if within.checked_add(len)? > size {
            return None;
        }
        let from = file.checked_add(within)?;
        Some((self.bytes.get(from..from.checked_add(len)?)?, flags))
    }

    fn data(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
        self.sections.iter().filter_map(|&(_, file, size, _)| self.bytes.get(file..file.checked_add(size)?))
    }
}

/// One vertex description: per-vertex elements in slot 0.
fn description(record: &[u8]) -> Option<Vec<InputElement>> {
    let count = u64_at(record, COUNT)? as usize;
    if count == 0 {
        return None;
    }
    (0..count)
        .map(|k| {
            let word = |o| u32_at(record, ELEMENTS + ELEMENT * k + o);
            Some(InputElement {
                name: SEMANTICS.get(word(0xc)? as usize)?.to_vec(),
                index: word(0x10)?,
                format: word(0x14).filter(|f| pengvin_shader::linkage::is_vertex_format(*f))?,
                slot: 0,
                offset: word(0x18)?,
                per_instance: false,
                step: 0,
            })
        })
        .collect()
}

/// Every run of techniques in `binary` that reads as a whole table.
fn tables(binary: &[u8], known: &HashSet<u32>) -> Vec<HashMap<u32, Vec<InputElement>>> {
    let Some(image) = Image::parse(binary) else { return Vec::new() };
    let mut tables = Vec::new();
    for data in image.data() {
        let words = data.as_chunks::<4>().0;
        let mut at = 0;
        while at < words.len() {
            let run = words[at..].iter().take_while(|w| known.contains(&u32::from_le_bytes(**w))).count();
            // A technique's name just before the run, past a word that is none: the run is the
            // end of a longer array, cut by a name the archive does not have. The words after it
            // are then the numbers of the array's start, not the run's.
            let cut = words[at.saturating_sub(FEWEST)..at].iter().any(|w| known.contains(&u32::from_le_bytes(*w)));
            if run >= FEWEST && !cut && let Some(numbers) = words.get(at + run..at + 2 * run) {
                tables.extend(table(&image, &words[at..at + run], numbers));
            }
            at += run + 1;
        }
    }
    tables
}

/// `techniques` with the description that each one's entry in `numbers` names.
fn table(image: &Image, techniques: &[[u8; 4]], numbers: &[[u8; 4]]) -> Option<HashMap<u32, Vec<InputElement>>> {
    let number = |w: &[u8; 4]| u32::from_le_bytes(*w) as usize;
    if numbers.iter().any(|w| number(w) == 0) {
        return None;
    }
    let last = numbers.iter().map(number).max()?;
    let first = descriptions(image, last)?;
    let records = image.at(first, last.checked_mul(RECORD)?)?.as_chunks::<RECORD>().0;
    let mut out = HashMap::new();
    for (technique, n) in techniques.iter().zip(numbers) {
        let layout = description(&records[number(n) - 1])?;
        if out.insert(u32::from_le_bytes(*technique), layout.clone()).is_some_and(|other| other != layout) {
            return None;
        }
    }
    Some(out)
}

/// The address of the array of `count` descriptions: the one run of `count` pointers that step by
/// a record.
fn descriptions(image: &Image, count: usize) -> Option<u64> {
    let mut found = Vec::new();
    for data in image.data() {
        let pointers = data.as_chunks::<8>().0;
        let value = |k: usize| u64::from_le_bytes(pointers[k]);
        let mut start = 0;
        for k in 1..=pointers.len() {
            if k < pointers.len() && value(k).checked_sub(value(k - 1)) == Some(RECORD as u64) {
                continue;
            }
            if k - start == count {
                found.push(value(start));
            }
            start = k;
        }
    }
    (found.len() == 1).then(|| found[0])
}

/// The title's file `name`; None where it is a library the title does not have.
pub(super) fn binary(game: &Path, name: &str) -> Result<Option<Vec<u8>>, String> {
    let path = game.join(name);
    match std::fs::read(&path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && name.ends_with(".dll") => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The UI's layouts by technique, from the one table the title's `binaries` hold between them.
/// Empty where they hold none, or more than one: nothing says which the title draws with.
pub(crate) fn read(game: &Path, binaries: &[&str], techniques: &Techniques) -> Result<HashMap<u32, Vec<InputElement>>, String> {
    let known: HashSet<u32> = techniques.keys().copied().collect();
    let mut found = Vec::new();
    for name in binaries {
        if let Some(bytes) = binary(game, name)? {
            found.extend(tables(&bytes, &known));
        }
    }
    Ok(if found.len() == 1 { found.remove(0) } else { HashMap::new() })
}

/// Every file a technique with a layout in `declared` names: the UI's files.
pub(crate) fn files_named(declared: &HashMap<u32, Vec<InputElement>>, techniques: &Techniques) -> HashSet<[u8; 16]> {
    techniques.iter().filter(|(technique, _)| declared.contains_key(technique)).flat_map(|(_, files)| files.iter().copied()).collect()
}

/// The different layouts of `declared`, in an order that does not change between runs.
pub(crate) fn shared(declared: &HashMap<u32, Vec<InputElement>>) -> Vec<Vec<InputElement>> {
    let key = |layout: &Vec<InputElement>| layout.iter().map(|e| (e.name.clone(), e.index, e.format, e.offset)).collect::<Vec<_>>();
    let by_key: std::collections::BTreeMap<_, _> = declared.values().map(|layout| (key(layout), layout)).collect();
    by_key.into_values().cloned().collect()
}

/// `declared` by vertex file. A file is left out where two of its techniques differ, or where the
/// layout lacks an input the file declares.
pub(crate) fn by_file(
    declared: &HashMap<u32, Vec<InputElement>>,
    techniques: &Techniques,
    files: &HashMap<[u8; 16], Vec<u8>>,
) -> HashMap<[u8; 16], Vec<InputElement>> {
    let mut out: HashMap<[u8; 16], Option<&Vec<InputElement>>> = HashMap::new();
    for (technique, named) in techniques {
        let Some(layout) = declared.get(technique) else { continue };
        for file in named {
            let kept = out.entry(*file).or_insert(Some(layout));
            if *kept != Some(layout) {
                *kept = None;
            }
        }
    }
    let feeds = |file: &[u8; 16], layout: &[InputElement]| {
        files.get(file).and_then(|f| signature_rows(f, *b"ISG1")).is_some_and(|rows| supplies(layout, &rows))
    };
    out.into_iter().filter_map(|(file, layout)| layout.filter(|l| feeds(&file, l)).map(|l| (file, l.clone()))).collect()
}

/// Puts the `table`'s layouts over those `recovered` from the archive's pipelines, each where it
/// `fits` (file, recovered, table) the one it replaces or there is none. Returns how many were
/// taken and how many were left for the recovered one.
pub(crate) fn put_over(
    recovered: &mut HashMap<[u8; 16], Vec<InputElement>>,
    table: HashMap<[u8; 16], Vec<InputElement>>,
    fits: impl Fn(&[u8; 16], &[InputElement], &[InputElement]) -> bool,
) -> (usize, usize) {
    let (mut taken, mut left) = (0, 0);
    for (file, layout) in table {
        if recovered.get(&file).is_some_and(|r| *r != layout && !fits(&file, r, &layout)) {
            left += 1;
            continue;
        }
        recovered.insert(file, layout);
        taken += 1;
    }
    (taken, left)
}

/// `layout` has an element for every input of `rows` ([`signature_rows`]) that is not a system value.
pub(super) fn supplies(layout: &[InputElement], rows: &[(Vec<u8>, u32, u32)]) -> bool {
    rows.iter()
        .filter(|(_, _, system)| *system == 0)
        .all(|(name, index, _)| layout.iter().any(|e| e.name.eq_ignore_ascii_case(name) && e.index == *index))
}

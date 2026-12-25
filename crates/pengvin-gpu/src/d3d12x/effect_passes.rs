//! The archive stores banks of shader files followed by effects. A pass selects
//! one-based indices into the effect's six local lists. Each list in turn
//! contains zero-based indices into that bank's files for the corresponding stage.
use super::Pass;
use std::collections::{BTreeMap, BTreeSet};

/// What the archive's effects hold.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Effects {
    pub passes: BTreeSet<Pass>,
    /// The vertex files a technique's passes name, by the hash the title looks techniques up with.
    pub techniques: BTreeMap<u32, BTreeSet<[u8; 16]>>,
}

/// The title's hash of a technique name: one-at-a-time over the lower-case name.
fn technique_hash(name: &[u8]) -> u32 {
    let mut h = name.iter().fold(0u32, |h, b| {
        let h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        let h = h.wrapping_add(h << 10);
        h ^ (h >> 6)
    });
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

pub(super) struct File {
    pub start: usize,
    pub end: usize,
    pub hash: [u8; 16],
}

fn word(bytes: &[u8]) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize)
}

fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, rest) = data.split_at_checked(n)?;
    *data = rest;
    Some(head)
}

fn records<'a>(data: &mut &'a [u8], stride: usize) -> Option<&'a [u8]> {
    let count = word(take(data, 4)?)?;
    take(data, count.checked_mul(stride)?)
}

fn name(data: &[u8]) -> Option<usize> {
    let len = usize::from(*data.first()?);
    let bytes = data.get(1..=len)?;
    (len > 1
        && bytes.last() == Some(&0)
        && bytes[..len - 1]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:/-".contains(b)))
    .then_some(len + 1)
}

// The variable-sized binding data after the passes is opaque here. Locate its
// trailing counted string pool by checking technique name offsets and the
// next effect header (or bank terminator). Never scan outside this bank.
fn after_pool<'a>(tail: &'a [u8], techniques: &[u8], last: bool) -> Option<(&'a [u8], &'a [u8])> {
    for (i, size) in tail.windows(4).enumerate() {
        let n = word(size)?;
        if !(1..=32768).contains(&n) || tail.get(i + 4) != Some(&0) {
            continue;
        }
        let Some((pool, rest)) = tail[i + 4..].split_at_checked(n) else {
            continue;
        };
        if pool.last() != Some(&0)
            || !pool.is_ascii()
            || !(if last {
                word(rest) == Some(1)
            } else {
                name(rest).is_some()
            })
        {
            continue;
        }
        if techniques.as_chunks::<4>().0.iter().all(|row| {
            let off = word(row).unwrap_or_default() & 0x7fff;
            off > 0 && off < n && pool[off - 1] == 0 && pool[off] != 0
        }) {
            return Some((pool, rest));
        }
    }
    None
}

fn effect<'a>(
    mut data: &'a [u8],
    stages: &[&[File]; 6],
    last: bool,
    out: &mut Effects,
) -> Option<&'a [u8]> {
    let header = name(data)? + 4;
    take(&mut data, header)?;
    let mut local = [&[][..]; 6];
    for (list, files) in local.iter_mut().zip(stages) {
        *list = records(&mut data, 4)?;
        for index in list.as_chunks::<4>().0 {
            files.get(word(index)?)?;
        }
    }
    take(&mut data, 80)?;
    for stride in [16, 24, 68, 36] {
        records(&mut data, stride)?;
    }
    let techniques = records(&mut data, 4)?;
    let passes = records(&mut data, 24)?;
    let mut covered = vec![false; passes.len() / 24];
    for row in techniques.as_chunks::<4>().0.iter() {
        let packed = word(row)?;
        let start = (packed >> 15) & 511;
        covered.get_mut(start..start + (packed >> 24))?.fill(true);
    }
    if covered.contains(&false) {
        return None;
    }
    let mut vertex = Vec::new();
    for pass in passes.as_chunks::<24>().0 {
        let mut hashes = [None; 6];
        for (slot, &selector) in pass[..6].iter().enumerate() {
            if selector != 0 {
                let index = word(local[slot].get(4 * (usize::from(selector) - 1)..)?)?;
                hashes[slot] = Some(stages[slot].get(index)?.hash);
            }
        }
        // Do not silently turn a geometry pass into a two-stage pipeline.
        match hashes {
            [Some(v), p, None, None, None, None] => {
                out.passes.insert((v, p));
            }
            [Some(_), Some(_), Some(_), None, None, None]
            | [None, None, None, None, None, Some(_)]
            | [None, None, None, None, None, None] => {}
            _ => return None,
        }
        vertex.push(hashes[0]);
    }
    let (pool, rest) = after_pool(data, techniques, last)?;
    for row in techniques.as_chunks::<4>().0 {
        let packed = word(row)?;
        let start = (packed >> 15) & 511;
        let name = pool[packed & 0x7fff..].split(|&b| b == 0).next()?;
        let files = out.techniques.entry(technique_hash(name)).or_default();
        files.extend(vertex[start..start + (packed >> 24)].iter().flatten());
    }
    Some(rest)
}

pub(super) fn graphics(archive: &[u8], mut files: &[File]) -> Option<Effects> {
    let mut out = Effects::default();
    if files.is_empty() {
        return None;
    }
    while !files.is_empty() {
        let mut stages = [&[][..]; 6];
        // VS/MS and PS are followed by optional GS, two empty lists and CS.
        // Empty lists contribute a zero count preceding the next file count.
        for slot in [0, 1, 2, 5] {
            let start = files.first()?.start;
            let count = word(archive.get(start.checked_sub(4)?..)?)?;
            if slot == 2 && archive.get(start.checked_sub(16)?..start - 4)? == [0; 12] {
                continue;
            }
            if slot == 5 && archive.get(start.checked_sub(12)?..start - 4)? != [0; 8] {
                return None;
            }
            if count == 0 {
                return None;
            }
            (stages[slot], files) = files.split_at_checked(count)?;
        }
        let end = files.first().map_or(archive.len(), |f| f.start);
        let tail = archive.get(stages[5].last()?.end..end)?;
        // The last file's reflection data has variable length. Require a
        // counted effect list and validate every record before accepting it.
        let mut bank = None;
        for i in 4..tail.len().min(4096) {
            if name(&tail[i..]).is_none() {
                continue;
            }
            let count = word(&tail[i - 4..])?;
            if count == 0 || count > tail.len() / 128 {
                continue;
            }
            let mut found = Effects::default();
            if (0..count)
                .try_fold(&tail[i..], |data, j| {
                    effect(data, &stages, j + 1 == count, &mut found)
                })
                .is_some()
            {
                if bank.is_some() {
                    return None;
                }
                bank = Some(found);
            }
        }
        let bank = bank?;
        out.passes.extend(bank.passes);
        for (name, files) in bank.techniques {
            out.techniques.entry(name).or_default().extend(files);
        }
    }
    Some(out)
}

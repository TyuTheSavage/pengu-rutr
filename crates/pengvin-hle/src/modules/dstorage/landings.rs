use std::collections::VecDeque;
use std::fmt::Write;
use std::ops::Range;

use pengvin_core::diagnostics::FileFault;
use pengvin_probe::{Mutex, MutexGuard};

use super::disk::Again;
use super::{
    BCPACK, Destination, E_NOTIMPL, File, HRESULT, Instance, PAGE_DESTINATION, Read, Request, ZLIB,
    add_ref_instance, inflate, release,
};

const KEPT: usize = 4096;
const MAP_HEADER: usize = 16;
const MAP_CHUNK: usize = 24;
const PAGE: usize = 4 << 10;
const WORD: usize = size_of::<u64>();

struct Held(*mut Instance<File>);

impl Held {
    fn of(file: *mut Instance<File>) -> Option<Self> {
        let state = unsafe { &(*file).state };
        if state.shown || state.edited() {
            return None;
        }
        add_ref_instance(file);
        Some(Self(file))
    }

    fn state(&self) -> &File {
        unsafe { &(*self.0).state }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        release(self.0);
    }
}

struct Landing {
    request: Request,
    file: Option<Held>,
    result: Result<(), HRESULT>,
}

unsafe impl Send for Landing {}

impl Landing {
    fn covers(&self, word: usize) -> bool {
        let at = self.request.destination as usize;
        (at..at + self.request.destination_size as usize).contains(&word)
    }
}

static LANDINGS: Mutex<VecDeque<Landing>> = Mutex::new(VecDeque::new());

fn landings() -> MutexGuard<'static, VecDeque<Landing>> {
    LANDINGS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn keep(read: &Read, result: Result<(), HRESULT>) {
    if matches!(read.into, Destination::Buffer(_)) || read.request.options & PAGE_DESTINATION != 0 {
        return;
    }
    let file = read.file.as_ref().and_then(|file| Held::of(file.file));
    let mut kept = landings();
    let oldest = if kept.len() == KEPT { kept.pop_front() } else { None };
    kept.push_back(Landing { request: read.request, file, result });
    drop(kept);
    drop(oldest);
}

pub(super) fn clear() {
    let dropped = std::mem::take(&mut *landings());
    drop(dropped);
}

struct Chunk {
    source: u64,
    at: usize,
    size: usize,
}

impl Chunk {
    fn of(bytes: &[u8]) -> Self {
        Self { source: word(bytes, 0), at: word(bytes, WORD) as usize, size: word(bytes, 2 * WORD) as usize }
    }

    fn moved(&self, pointer: u64) -> Option<u64> {
        let into = pointer.checked_sub(self.source)?;
        (into < self.size as u64).then(|| self.at as u64 + into)
    }

    fn find(&self, pointer: u64) -> Option<usize> {
        let end = self.at.checked_add(self.size)?;
        (self.at..end).step_by(PAGE).find_map(|page| {
            let bytes = peek(page, PAGE.min(end - page))?;
            let index = bytes.chunks_exact(WORD).position(|bytes| word(bytes, 0) == pointer)?;
            Some(page + index * WORD)
        })
    }
}

fn word(bytes: &[u8], at: usize) -> u64 {
    bytes[at..at + WORD].try_into().map_or(0, u64::from_le_bytes)
}

fn peek(at: usize, len: usize) -> Option<Vec<u8>> {
    let mut bytes = vec![0; len];
    pengvin_linux::fault::read(at, &mut bytes).then_some(bytes)
}

fn unpacked(request: &Request, source: Vec<u8>) -> Result<Vec<u8>, HRESULT> {
    match request.options & (ZLIB | BCPACK) {
        0 => Ok(source),
        ZLIB => {
            let mut out = vec![0; request.destination_size as usize];
            let len = inflate(&source, &mut out)?;
            out.truncate(len);
            Ok(out)
        }
        _ => Err(E_NOTIMPL),
    }
}

fn wrong_around(at: usize, held: &[u8], disk: &[u8], chunks: &[Chunk]) -> Range<usize> {
    let wrong = |index: usize| {
        let (Some(held), Some(disk)) = (held.get(index..index + WORD), disk.get(index..index + WORD)) else {
            return false;
        };
        let (held, disk) = (word(held, 0), word(disk, 0));
        held != disk && chunks.iter().find_map(|chunk| chunk.moved(disk)) != Some(held)
    };
    let mut around = at..at + WORD;
    while around.start >= WORD && wrong(around.start - WORD) {
        around.start -= WORD;
    }
    while wrong(around.end) {
        around.end += WORD;
    }
    around
}

fn compared(landing: &Landing, file: &File, slot: usize, pointer: u64, chunks: &[Chunk]) -> String {
    let request = &landing.request;
    let block = format!("{:#x}+{:#x}", request.offset, request.source_size);
    let mut again = match Again::read(&file.files, request.offset, request.source_size as usize) {
        Ok(again) => again,
        Err(error) => {
            file.tell(FileFault::Unreadable);
            return format!("{block} cannot be read again: {error}");
        }
    };
    let cached = again.cached();
    let disk = match unpacked(request, std::mem::take(&mut again.bytes)) {
        Ok(disk) => disk,
        Err(E_NOTIMPL) => return format!("{block} is a texture"),
        Err(_) => {
            file.tell(FileFault::Damaged);
            return format!("{block} is damaged on the disk{cached}");
        }
    };
    let from = request.destination as usize;
    let at = slot - from;
    let Some(right) = disk.get(at..at + WORD).map(|bytes| word(bytes, 0)) else {
        return format!("{block} ends before it");
    };
    if right == pointer {
        file.tell(FileFault::Damaged);
        return format!("{block} holds it on the disk{cached}");
    }
    let around = peek(from, disk.len()).map_or(at..at + WORD, |held| wrong_around(at, &held, &disk, chunks));
    format!(
        "{block} holds {right:#x} on the disk, {} bits apart; {} bytes in a row are wrong in memory{cached}",
        (right ^ pointer).count_ones(),
        around.len(),
    )
}

pub fn explain_refused(map: usize, pointer: u64) -> Option<String> {
    let header = peek(map, MAP_HEADER)?;
    let count = usize::from(header[0]) + usize::from(header[1]);
    let chunks: Vec<Chunk> = peek(map + MAP_HEADER, count * MAP_CHUNK)?
        .chunks_exact(MAP_CHUNK)
        .map(Chunk::of)
        .collect();
    let mut told = format!("title data: pointer {pointer:#x} refused");
    let Some((chunk, slot)) = chunks.iter().find_map(|chunk| Some((chunk, chunk.find(pointer)?))) else {
        told.push_str(", in none of its resource's chunks");
        return Some(super::noted(told));
    };
    let _ = write!(told, " at +{:#x} of a chunk of {:#x} bytes: ", slot - chunk.at, chunk.size);
    let kept = landings();
    let Some(landing) = kept.iter().rev().find(|landing| landing.covers(slot)) else {
        let _ = write!(told, "none of the last {} reads wrote there", kept.len());
        return Some(super::noted(told));
    };
    match (landing.result, &landing.file) {
        (Err(hr), _) => {
            let _ = write!(told, "the read there failed with {:#010x}", hr as u32);
        }
        (Ok(()), None) => told.push_str("read from a mod or from memory"),
        (Ok(()), Some(file)) => {
            let file = file.state();
            told = format!("{told}{}", file.described(&compared(landing, file, slot, pointer, &chunks)));
        }
    }
    drop(kept);
    Some(super::noted(told))
}

use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Result};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};

use pengvin_core::diagnostics::FileFault;

use super::Files;

const SECTOR: usize = 4 << 10;
const LARGEST_CACHED: u64 = 2 << 20;

pub(super) struct Again {
    pub(super) bytes: Vec<u8>,
    cached: Option<Difference>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Difference {
    bytes: usize,
    bits: u32,
    first: u64,
    last: u64,
}

impl Difference {
    fn between(held: &[u8], disk: &[u8], offset: u64) -> Option<Self> {
        let mut differing = held.iter().zip(disk).enumerate().filter(|(_, (a, b))| a != b).peekable();
        let first = offset + differing.peek()?.0 as u64;
        let mut found = Self { bytes: 0, bits: 0, first, last: first };
        for (at, (a, b)) in differing {
            found.bytes += 1;
            found.bits += (a ^ b).count_ones();
            found.last = offset + at as u64;
        }
        Some(found)
    }
}

impl Again {
    pub(super) fn read(files: &Files, offset: u64, len: usize) -> Result<Self> {
        let cached = buffered(&files.first, offset, len);
        let start = offset - offset % LARGEST_CACHED;
        let end = (offset + len as u64).next_multiple_of(LARGEST_CACHED);
        files.drop_cached(start, (end - start) as usize);
        let bytes = direct(&files.first, offset, len).or_else(|_| buffered(&files.first, offset, len))?;
        let cached = cached.ok().and_then(|cached| Difference::between(&cached, &bytes, offset));
        Ok(Self { bytes, cached })
    }

    pub(super) fn note(&self, offset: u64, first: FileFault, second: Option<FileFault>) -> String {
        let found = match (first, second) {
            (_, Some(_)) => "is damaged on the disk",
            (FileFault::Unreadable, None) => "was unreadable once, whole when read again",
            (_, None) => "was damaged in memory, whole on the disk",
        };
        format!("{offset:#x}+{:#x} {found}{}", self.bytes.len(), self.cached())
    }

    pub(super) fn cached(&self) -> String {
        self.cached.map_or_else(String::new, |Difference { bytes, bits, first, last }| {
            format!("; the file cache held {bits} wrong bits in {bytes} bytes from {first:#x} to {last:#x}")
        })
    }
}

fn buffered(file: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; len];
    file.read_exact_at(&mut bytes, offset)?;
    Ok(bytes)
}

fn direct(file: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
    let lead = (offset % SECTOR as u64) as usize;
    let wanted = lead + len;
    let room = wanted.next_multiple_of(SECTOR);
    let mut held = vec![0; room + SECTOR];
    let skip = held.as_ptr().align_offset(SECTOR);
    let sectors = held.get_mut(skip..skip + room).ok_or(ErrorKind::InvalidInput)?;
    let mut done = 0;
    while done < wanted {
        match file.read_at(&mut sectors[done..], offset - lead as u64 + done as u64) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(read) => done += read,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(sectors[lead..wanted].to_vec())
}

pub(super) fn filesystem(files: &Files) -> String {
    let mut found: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(files.first.as_raw_fd(), &mut found) } != 0 {
        return Error::last_os_error().to_string();
    }
    let kind = found.f_type as u32;
    let name = match kind {
        0x9123_683e => "btrfs",
        0xef53 => "ext4",
        0x5846_5342 => "xfs",
        0xf2f5_2010 => "f2fs",
        0x2fc1_2fc1 => "zfs",
        0xca45_1a4e => "bcachefs",
        0x7366_746e => "ntfs3",
        0x6573_5546 => "fuse",
        0x2011_bab0 => "exfat",
        0x794c_7630 => "overlayfs",
        0x6969 => "nfs",
        0xfe53_4d42 | 0xff53_4d42 => "smb",
        _ => return format!("file system {kind:#x}"),
    };
    name.to_owned()
}

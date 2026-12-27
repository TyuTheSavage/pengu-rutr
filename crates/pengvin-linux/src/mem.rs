
use std::fmt;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::OnceLock;

pub mod dirty;
pub mod far;
mod host;
mod large;
mod mapping;
mod own;
mod read;
mod table;

pub use host::{
    HostRun, host_gap, host_run, host_segment, kernel_access, next_host_segment, protect_host,
    touch_own_code,
};
pub use large::{Large, make_large};
pub use mapping::Mapping;
pub use own::{copy_from, copy_to};
pub(crate) use read::title;
pub use read::{Unmapped, read, read_rows32, read_slots32, read_words, readable, shown, shown_any, shown_runs};
pub use table::{
    Access, Anonymous, Around, Claim, Info, Kind, Owner, PAGE, Pages, Pin, Place, Refused, Released, Reservation, Row,
    SPACE, Source, State, Store, Table, around, claim, close, commit, decommit, hold,
    holds, map, map_unpublished, next_reservation, page_back, page_gone, pin, protect,
    publish, query, ram, release, reservation, reserve, rows, showing, shown_bytes, store,
    transact, unmap, window, with_table_held,
};

pub use crate::sys::page_size;

fn counter(text: &str, name: &str) -> Option<usize> {
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(' ')?;
        if key != name {
            return None;
        }
        value.split_whitespace().next()?.parse().ok()
    })
}

pub fn most_maps() -> Option<u64> {
    std::fs::read_to_string("/proc/sys/vm/max_map_count").ok()?.trim().parse().ok()
}

pub fn maps_full() -> Option<u64> {
    const SPLIT: u64 = 64;
    let most = most_maps()?;
    let held = std::fs::read_to_string("/proc/self/maps").ok()?.lines().count() as u64;
    (held + SPLIT >= most).then_some(most)
}

fn machine(name: &str) -> usize {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    counter(&info, name).unwrap_or_default().saturating_mul(1024)
}

/// The whole machine's `MemAvailable`, whatever the cgroups allow.
pub fn machine_available() -> usize {
    machine("MemAvailable:")
}

/// Moves `[from, from + len)` over `to`, a `step` at a time where the kernel refuses to move it whole: how many bytes
/// it moved before a step it refuses, as with too many mappings. Of an address the caller holds, and safe in a signal
/// handler.
pub(crate) fn move_mapping(from: usize, to: usize, len: usize, step: usize) -> usize {
    let remap = |skip: usize, len: usize| {
        let (from, to) = ((from + skip) as *mut libc::c_void, (to + skip) as *mut libc::c_void);
        // SAFETY: both ranges are the caller's.
        let got = unsafe { libc::mremap(from, len, len, libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED, to) };
        got != libc::MAP_FAILED
    };
    if remap(0, len) {
        return len;
    }
    // The refused move may have taken the first steps along: nothing is mapped where those were.
    let there = |skip: usize| {
        let mut page = 0u8;
        // SAFETY: one page asked about, one byte told.
        unsafe { libc::mincore((from + skip) as *mut libc::c_void, PAGE, &mut page) == 0 }
    };
    (0..len).step_by(step).find(|&skip| !remap(skip, step) && there(skip)).unwrap_or(len)
}

const GROUPS: &str = "/sys/fs/cgroup";

fn own_group() -> Option<PathBuf> {
    static HIDDEN: OnceLock<Option<PathBuf>> = OnceLock::new();
    let group = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = group.lines().find_map(|line| line.strip_prefix("0::/"))?;
    if path.is_empty() {
        let own = std::process::id().to_string();
        return HIDDEN.get_or_init(|| group_of(Path::new(GROUPS), &own)).clone();
    }
    Some(Path::new(GROUPS).join(path))
}

fn group_of(group: &Path, pid: &str) -> Option<PathBuf> {
    let procs = std::fs::read_to_string(group.join("cgroup.procs")).unwrap_or_default();
    if procs.lines().any(|line| line == pid) {
        return Some(group.to_path_buf());
    }
    let inside = std::fs::read_dir(group).ok()?.flatten();
    inside.filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir())).find_map(|entry| group_of(&entry.path(), pid))
}

pub fn before_limit() -> Option<u64> {
    let here = own_group()?;
    let root = Path::new(GROUPS);
    let left = |dir: &Path| {
        let number = |name: &str| std::fs::read_to_string(dir.join(name)).ok()?.trim().parse::<u64>().ok();
        let limit = number("memory.max")?;
        let stat = std::fs::read_to_string(dir.join("memory.stat")).ok()?;
        let of = |key| counter(&stat, key).unwrap_or_default() as u64;
        let files = (of("inactive_file") + of("active_file")).saturating_sub(of("file_dirty") + of("file_writeback"));
        Some(limit.saturating_sub(number("memory.current")?.saturating_sub(files)))
    };
    here.ancestors().take_while(|dir| *dir != root).filter_map(left).min()
}

/// Takes `bytes` off the most memory this process's own group may use.
pub fn lower_limit(bytes: u64) -> io::Result<()> {
    let limit = own_group().ok_or(io::ErrorKind::NotFound)?.join("memory.max");
    let now = std::fs::read_to_string(&limit)?;
    let now: u64 = now.trim().parse().map_err(|_| io::ErrorKind::InvalidData)?;
    std::fs::write(limit, now.saturating_sub(bytes).to_string())
}

struct Group {
    dir: PathBuf,
    limit: usize,
    used: Option<usize>,
}

fn limited_groups() -> Vec<Group> {
    let Some(here) = own_group() else {
        return Vec::new();
    };
    let root = Path::new(GROUPS);
    here.ancestors()
        .take_while(|dir| *dir != root)
        .filter_map(|dir| {
            let bytes = |name| std::fs::read_to_string(dir.join(name)).ok()?.trim().parse::<usize>().ok();
            let limit = ["memory.max", "memory.high"].into_iter().filter_map(bytes).min()?;
            Some(Group { dir: dir.to_owned(), limit, used: bytes("memory.current") })
        })
        .collect()
}

pub fn unused() -> usize {
    limited_groups()
        .iter()
        .map(|group| group.limit.saturating_sub(group.used.unwrap_or(group.limit)))
        .fold(machine("MemFree:"), usize::min)
}

pub fn available() -> usize {
    let mut free = machine_available();
    for group in limited_groups() {
        let Some(used) = group.used else {
            return 0;
        };
        let stat = std::fs::read_to_string(group.dir.join("memory.stat")).unwrap_or_default();
        let cold = counter(&stat, "inactive_file")
            .unwrap_or_default()
            .saturating_sub(counter(&stat, "file_dirty").unwrap_or_default())
            .saturating_sub(counter(&stat, "file_writeback").unwrap_or_default());
        free = free.min(group.limit.saturating_sub(used.saturating_sub(cold / 2)));
    }
    free
}

pub fn total() -> usize {
    static TOTAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(|| {
        let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        counter(&info, "MemTotal:").unwrap_or_default().saturating_mul(1024)
    })
}

pub fn kept_free() -> usize {
    (total() / 8 * 3).clamp(4 << 30, 8 << 30)
}

/// One mapping as the kernel lists it in `/proc/self/maps`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelMapping {
    pub range: Range<usize>,
    /// `PROT_*` bits.
    pub prot: i32,
    /// Mapped shared, not copy-on-write.
    pub shared: bool,
    /// The inode of the file behind it; 0 for anonymous memory.
    pub inode: u64,
}

impl KernelMapping {
    /// Its access; write or execute alone reads as with read, as on x86 they let reads through.
    pub fn access(&self) -> Access {
        host::access_of(self.prot)
    }
}

/// `struct procmap_query` of `linux/fs.h`.
#[repr(C)]
#[derive(Default)]
struct ProcmapQuery {
    size: u64,
    query_flags: u64,
    query_addr: u64,
    vma_start: u64,
    vma_end: u64,
    vma_flags: u64,
    vma_page_size: u64,
    vma_offset: u64,
    inode: u64,
    dev_major: u32,
    dev_minor: u32,
    vma_name_size: u32,
    build_id_size: u32,
    vma_name_addr: u64,
    build_id_addr: u64,
}
const _: () = assert!(size_of::<ProcmapQuery>() == 104);

/// `PROCMAP_QUERY`: `_IOWR('f', 17, struct procmap_query)`.
const PROCMAP_QUERY: libc::c_ulong = 0xC068_6611;
/// Answers the mapping after the address when none holds it.
const PROCMAP_QUERY_COVERING_OR_NEXT_VMA: u64 = 0x10;
const PROCMAP_VMA_SHARED: u64 = 1 << 3;

/// The mapping holding `at`, else the first one after it, from a kernel that answers for one
/// (6.11 on). `Unsupported` from an older kernel.
fn queried_from(at: usize) -> io::Result<Option<KernelMapping>> {
    use std::os::fd::AsRawFd;
    static MAPS: std::sync::OnceLock<Option<std::fs::File>> = std::sync::OnceLock::new();
    // `File::open` opens it close-on-exec.
    let maps = MAPS
        .get_or_init(|| std::fs::File::open("/proc/self/maps").ok())
        .as_ref()
        .ok_or(io::ErrorKind::Unsupported)?;
    let mut query = ProcmapQuery {
        size: size_of::<ProcmapQuery>() as u64,
        query_flags: PROCMAP_QUERY_COVERING_OR_NEXT_VMA,
        query_addr: at as u64,
        ..Default::default()
    };
    // SAFETY: the call reads and writes `query`, whose size it is told; it asks for no name and
    // no build id, so it writes nowhere else.
    if unsafe { libc::ioctl(maps.as_raw_fd(), PROCMAP_QUERY, &raw mut query) } != 0 {
        let error = io::Error::last_os_error();
        return match error.raw_os_error() {
            Some(libc::ENOENT) => Ok(None),
            Some(libc::ENOTTY | libc::EINVAL) => Err(io::ErrorKind::Unsupported.into()),
            _ => Err(error),
        };
    }
    let prot = [libc::PROT_READ, libc::PROT_WRITE, libc::PROT_EXEC]
        .iter()
        .enumerate()
        .filter(|&(bit, _)| query.vma_flags & (1 << bit) != 0)
        .fold(libc::PROT_NONE, |prot, (_, &bit)| prot | bit);
    Ok(Some(KernelMapping {
        range: query.vma_start as usize..query.vma_end as usize,
        prot,
        shared: query.vma_flags & PROCMAP_VMA_SHARED != 0,
        inode: query.inode,
    }))
}

/// One line of `/proc/self/maps`.
fn listed(line: &str) -> Option<KernelMapping> {
    let mut fields = line.split_whitespace();
    let (lo, hi) = fields.next()?.split_once('-')?;
    let perms = fields.next()?.as_bytes();
    let inode = fields.nth(2)?.parse().ok()?;
    let prot = [
        (b'r', libc::PROT_READ),
        (b'w', libc::PROT_WRITE),
        (b'x', libc::PROT_EXEC),
    ]
    .iter()
    .enumerate()
    .filter(|&(i, &(c, _))| perms.get(i) == Some(&c))
    .fold(libc::PROT_NONE, |p, (_, &(_, bit))| p | bit);
    Some(KernelMapping {
        range: usize::from_str_radix(lo, 16).ok()?..usize::from_str_radix(hi, 16).ok()?,
        prot,
        shared: perms.get(3) == Some(&b's'),
        inode,
    })
}

/// As [`queried_from`], read from the whole list.
fn listed_from(at: usize) -> io::Result<Option<KernelMapping>> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    Ok(maps
        .lines()
        .filter_map(listed)
        .find(|mapping| mapping.range.end > at))
}

/// The mapping holding `at`, else the first one after it. The list of all mappings is tens of
/// thousands of lines long in a running title, so it is read only where the kernel answers no
/// single one.
fn mapping_from(at: usize) -> Option<KernelMapping> {
    match queried_from(at) {
        Ok(found) => found,
        Err(_) => listed_from(at).ok().flatten(),
    }
}

/// The kernel's mapping holding `at`, whoever made it.
pub fn mapping_at(at: usize) -> Option<KernelMapping> {
    mapping_from(at).filter(|mapping| mapping.range.start <= at)
}

/// The first kernel mapping that starts after `at`.
pub fn next_mapping(at: usize) -> Option<KernelMapping> {
    let mut from = at;
    loop {
        let mapping = mapping_from(from)?;
        if mapping.range.start > at {
            return Some(mapping);
        }
        // It holds `at`, or (another thread mapping or merging meanwhile) starts before it: look
        // past its end. Each answer ends past `from`, so this moves on.
        from = mapping.range.end;
    }
}

fn protections(pages: &Range<usize>) -> io::Result<Vec<(Range<usize>, i32)>> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    let mut out = Vec::new();
    let mut at = pages.start;
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let (Some(span), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Some((lo, hi)) = span.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        else {
            continue;
        };
        if hi <= at || lo >= pages.end {
            continue;
        }
        if lo > at {
            break;
        }
        let bytes = perms.as_bytes();
        let prot = [
            (b'r', libc::PROT_READ),
            (b'w', libc::PROT_WRITE),
            (b'x', libc::PROT_EXEC),
        ]
        .iter()
        .enumerate()
        .filter(|&(i, &(c, _))| bytes.get(i) == Some(&c))
        .fold(libc::PROT_NONE, |p, (_, &(_, bit))| p | bit);
        let end = hi.min(pages.end);
        out.push((at..end, prot));
        at = end;
        if at == pages.end {
            return Ok(out);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("{at:#x} is not mapped"),
    ))
}

/// The kernel's protection (`PROT_*` bits) of every part of `pages`, whole pages, in order; an
/// error when a page there is not mapped.
pub fn kernel_protections(pages: &Range<usize>) -> io::Result<Vec<(Range<usize>, i32)>> {
    protections(pages)
}

fn set_protection(range: &Range<usize>, prot: i32) -> io::Result<()> {
    // SAFETY: `range` is page-aligned and mapped (from `/proc/self/maps`); changing protection
    // makes no reference invalid.
    if unsafe { libc::mprotect(range.start as *mut libc::c_void, range.len(), prot) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub type Left = Vec<(Range<usize>, i32)>;

pub fn reprotect(parts: &[(Range<usize>, i32)]) -> Result<(), (io::Error, Left)> {
    let mut first = None;
    let mut refused = Vec::new();
    for (range, prot) in parts {
        if let Err(error) = set_protection(range, *prot) {
            first.get_or_insert(error);
            refused.push((range.clone(), *prot));
        }
    }
    first.map_or(Ok(()), |error| Err((error, refused)))
}

#[derive(Debug)]
pub struct PatchError {
    pub source: io::Error,
    pub written: bool,
    pub left: Left,
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.source)?;
        if self.written {
            f.write_str(", after the bytes went in")?;
        }
        for (range, _) in &self.left {
            write!(f, "; {:#x}..{:#x} left writable", range.start, range.end)?;
        }
        Ok(())
    }
}

impl std::error::Error for PatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// # Safety
/// No other reference to those bytes may be in use while `f` runs, other than the code that
/// executes from them; what `f` writes is what the program will find there.
pub unsafe fn patch<R>(at: usize, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> io::Result<R> {
    // SAFETY: as this function's contract.
    unsafe { patch_reporting(at, len, f) }.map_err(|error| error.source)
}

/// # Safety
/// As [`patch`].
pub unsafe fn patch_reporting<R>(
    at: usize,
    len: usize,
    f: impl FnOnce(&mut [u8]) -> R,
) -> Result<R, PatchError> {
    let refused = |source| PatchError {
        source,
        written: false,
        left: Vec::new(),
    };
    if len == 0 {
        // SAFETY: an empty slice at any non-null address.
        return Ok(f(unsafe {
            std::slice::from_raw_parts_mut(std::ptr::NonNull::dangling().as_ptr(), 0)
        }));
    }
    let page = page_size();
    let end = at
        .checked_add(len)
        .ok_or_else(|| refused(io::Error::from(io::ErrorKind::InvalidInput)))?;
    let pages = (at & !(page - 1))..end.div_ceil(page) * page;
    let before = protections(&pages).map_err(refused)?;
    let writable = before
        .iter()
        .map(|(_, p)| p | libc::PROT_READ | libc::PROT_WRITE)
        .fold(0, |a, p| a | p);
    if let Err(source) = set_protection(&pages, writable) {
        let left = reprotect(&before)
            .err()
            .map(|(_, left)| left)
            .unwrap_or_default();
        return Err(PatchError {
            source,
            written: false,
            left,
        });
    }
    // SAFETY: the range is mapped and now readable and writable; the caller owns its bytes.
    let out = f(unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) });
    reprotect(&before).map_err(|(source, left)| PatchError {
        source,
        written: true,
        left,
    })?;
    Ok(out)
}

pub fn code(bytes: &[u8]) -> io::Result<NonNull<u8>> {
    code_with_data(bytes, 0).map(|(code, _)| code)
}

pub fn code_with_data(bytes: &[u8], data: usize) -> io::Result<(NonNull<u8>, NonNull<u8>)> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    if bytes.is_empty() {
        return Err(invalid());
    }
    let page = page_size();
    let code_len = bytes.len().next_multiple_of(page);
    let total = code_len
        .checked_add(data.next_multiple_of(page))
        .ok_or_else(invalid)?;
    let mut mapping = Mapping::anonymous(total, Access::ReadWrite)?;
    mapping.as_mut_slice().ok_or_else(invalid)?[..bytes.len()].copy_from_slice(bytes);
    mapping.protect(0..code_len, Access::ReadExecute)?;
    // The code lives for the process: never unmapped.
    let code = std::mem::ManuallyDrop::new(mapping).addr();
    Ok((
        NonNull::new(code as *mut u8).ok_or_else(invalid)?,
        NonNull::new((code + code_len) as *mut u8).ok_or_else(invalid)?,
    ))
}

const REACH: usize = 1 << 31;

const NEAR_ALIGN: usize = 64 << 10;

pub fn near(range: Range<usize>, len: usize) -> io::Result<NonNull<u8>> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    let len = len
        .checked_next_multiple_of(PAGE)
        .filter(|&len| len > 0 && range.start <= range.end)
        .ok_or_else(invalid)?;
    let lowest = range.end.saturating_sub(REACH).max(NEAR_ALIGN);
    let highest = range.start.checked_add(REACH).ok_or_else(invalid)?;
    let refused = |refused: Refused| io::Error::from_raw_os_error(refused.errno());
    let base = reserve(
        Place::Within { lowest, highest },
        len,
        NEAR_ALIGN,
        Owner::Ours,
    )
    .map_err(refused)?;
    if let Err(error) = commit(base, len, Access::ReadWrite) {
        let _ = release(base);
        return Err(refused(error));
    }
    NonNull::new(base as *mut u8).ok_or_else(invalid)
}

/// Closes `len` bytes of a [`near`] mapping from `at` (whole pages) as code: read and execute from
/// here on, and written again only through [`patch`].
pub fn seal(at: NonNull<u8>, len: usize) -> io::Result<()> {
    protect(at.as_ptr() as usize, len, Access::ReadExecute)
        .map(|_| ())
        .map_err(|refused| io::Error::from_raw_os_error(refused.errno()))
}

/// Gives a [`near`] mapping back, for one whose code was never built or that nothing jumps to any
/// more. Nothing may refer to it.
pub fn unmap_near(at: NonNull<u8>) {
    let _ = release(at.as_ptr() as usize);
}

#[cfg(test)]
#[path = "../../../tests/write_probe.rs"]
mod write_probe;

//! PengVIn ABI v1.1 fault-safe reads, writes, and address-space queries for Villain Wear.

use std::sync::OnceLock;
use std::time::Instant;

pub fn bytes(address: usize, out: &mut [u8]) -> bool {
    if address < 0x1_0000 {
        return false;
    }
    if let Some(h) = crate::host() {
        return h.memory().read(address, out);
    }
    if out.is_empty() {
        return true;
    }
    let Some((_, hi, r, _)) = snapshot_of(address) else {
        return false;
    };
    if !r || address.saturating_add(out.len()) > hi {
        return false;
    }
    crate::guard::guarded(|| unsafe {
        std::ptr::copy_nonoverlapping(address as *const u8, out.as_mut_ptr(), out.len());
    })
    .is_ok()
}

pub fn u8(address: usize) -> Option<u8> {
    let mut b = [0; 1];
    bytes(address, &mut b).then(|| b[0])
}

pub fn u16(address: usize) -> Option<u16> {
    let mut b = [0; 2];
    bytes(address, &mut b).then(|| u16::from_le_bytes(b))
}

pub fn u32(address: usize) -> Option<u32> {
    let mut b = [0; 4];
    bytes(address, &mut b).then(|| u32::from_le_bytes(b))
}

pub fn u64(address: usize) -> Option<u64> {
    let mut b = [0; 8];
    bytes(address, &mut b).then(|| u64::from_le_bytes(b))
}

/// Returns `(start, end, readable, writable)` of the `/proc/self/maps` VMA containing `address`.
/// The process's mappings at one moment, sorted: (start, end, readable, writable).
pub struct Vmas(Vec<(usize, usize, bool, bool)>);

impl Vmas {
    /// One read of `/proc/self/maps`. The title's process has many mappings, so a caller looking up
    /// many addresses reads this once and asks `of` for each.
    pub fn read() -> Option<Self> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        let mut out = Vec::new();
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let (Some(range), Some(perms)) = (parts.next(), parts.next()) else { continue };
            let Some((lo_s, hi_s)) = range.split_once('-') else { continue };
            let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo_s, 16), usize::from_str_radix(hi_s, 16)) else { continue };
            let p = perms.as_bytes();
            out.push((lo, hi, p.first() == Some(&b'r'), p.get(1) == Some(&b'w')));
        }
        out.sort_unstable_by_key(|v| v.0);
        Some(Self(out))
    }

    pub fn of(&self, address: usize) -> Option<(usize, usize, bool, bool)> {
        if address < 0x1_0000 {
            return None;
        }
        let i = self.0.partition_point(|v| v.0 <= address).checked_sub(1)?;
        let v = self.0[i];
        (address < v.1).then_some(v)
    }
}

/// How long a shared [`Vmas`] snapshot answers before it is read again (ms).
const SNAPSHOT_MAX_AGE_MS: u64 = 1000;
/// A miss re-reads the snapshot unless it is younger than this (ms): bounds the cost of asking about unmapped memory.
const SNAPSHOT_MISS_MIN_AGE_MS: u64 = 5;

/// Whether the shared snapshot must be read again: too old, or it missed the address and is not brand new.
fn snapshot_stale(age_ms: u64, hit: bool) -> bool {
    age_ms >= SNAPSHOT_MAX_AGE_MS || (!hit && age_ms >= SNAPSHOT_MISS_MIN_AGE_MS)
}

/// What `snapshot_of` does with the shared snapshot it found.
#[derive(Debug, PartialEq, Eq)]
enum SnapshotAction {
    /// Answer from it as is.
    Answer,
    /// Answer from it now and read `/proc/self/maps` again off-thread.
    AnswerAndRefresh,
    /// Read `/proc/self/maps` here, then answer (a miss on an old snapshot).
    ReadNow,
}

fn snapshot_action(age_ms: u64, hit: bool) -> SnapshotAction {
    match (snapshot_stale(age_ms, hit), hit) {
        (false, _) => SnapshotAction::Answer,
        (true, true) => SnapshotAction::AnswerAndRefresh,
        (true, false) => SnapshotAction::ReadNow,
    }
}

static SNAPSHOT: std::sync::Mutex<Option<(Instant, std::sync::Arc<Vmas>)>> = std::sync::Mutex::new(None);
static REFRESHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn trigger_async_refresh() {
    use std::sync::atomic::Ordering::*;
    if REFRESHING.compare_exchange(false, true, AcqRel, Acquire).is_err() {
        return;
    }
    if std::thread::Builder::new()
        .name("vw-vmas-refresh".into())
        .spawn(|| {
            let started = Instant::now();
            if let Some(fresh) = Vmas::read() {
                if let Ok(mut g) = SNAPSHOT.lock() {
                    // a read the script thread made while this one ran is newer: keep it
                    if g.as_ref().is_none_or(|(at, _)| *at < started) {
                        *g = Some((Instant::now(), std::sync::Arc::new(fresh)));
                    }
                }
            }
            REFRESHING.store(false, Release);
        })
        .is_err()
    {
        REFRESHING.store(false, Release);
    }
}

fn snapshot_of(address: usize) -> Option<(usize, usize, bool, bool)> {
    let now = Instant::now();
    let cur = SNAPSHOT.lock().ok().and_then(|g| g.clone());
    if let Some((at, v)) = &cur {
        let found = v.of(address);
        let age = now.duration_since(*at).as_millis() as u64;
        let action = snapshot_action(age, found.is_some());
        if action == SnapshotAction::Answer {
            return found;
        }
        // an old snapshot that still holds the address answers now and is read again off-thread: the synchronous
        // read cost 45-50 ms on the script thread about once a second (12-17 log). Writes run behind the fault
        // guard, so a mapping that changed since is refused safely. Only a miss reads again here.
        if action == SnapshotAction::AnswerAndRefresh {
            trigger_async_refresh();
            return found;
        }
    }
    let fresh = std::sync::Arc::new(Vmas::read()?);
    let found = fresh.of(address);
    if let Ok(mut g) = SNAPSHOT.lock() {
        *g = Some((Instant::now(), fresh));
    }
    found
}

/// Returns a shared snapshot of `/proc/self/maps`, refreshing off-thread when older than
/// `SNAPSHOT_MAX_AGE_MS` (1 s) so `mesh_patch` never stalls the script thread for 50-80 ms
/// parsing ~75,000 mappings.
/// The shared snapshot, read again off-thread when it is older than `max_ms` (the mesh patch right after a dress: the
/// streamed blocks of a new piece are in no older snapshot, and a 1 s old one held fursuits back; owner 12-17).
pub fn vmas_snapshot_within(max_ms: u64) -> Option<std::sync::Arc<Vmas>> {
    if let Some((at, _)) = SNAPSHOT.lock().ok().and_then(|g| g.clone()) {
        if Instant::now().duration_since(at).as_millis() >= u128::from(max_ms) {
            trigger_async_refresh();
        }
    }
    vmas_snapshot()
}

pub fn vmas_snapshot() -> Option<std::sync::Arc<Vmas>> {
    let now = Instant::now();
    if let Some((at, v)) = SNAPSHOT.lock().ok().and_then(|g| g.clone()) {
        if now.duration_since(at).as_millis() >= SNAPSHOT_MAX_AGE_MS as u128 {
            trigger_async_refresh();
        }
        return Some(v);
    }
    let fresh = std::sync::Arc::new(Vmas::read()?);
    if let Ok(mut g) = SNAPSHOT.lock() {
        *g = Some((Instant::now(), fresh.clone()));
    }
    Some(fresh)
}

pub fn vma_of(address: usize) -> Option<(usize, usize, bool, bool)> {
    snapshot_of(address)
}

pub fn is_readable(address: usize, len: usize) -> bool {
    if address < 0x1_0000 || len == 0 {
        return false;
    }
    if let Some(h) = crate::host() {
        return h.memory().is_readable(address, len);
    }
    let Some((_, hi, r, _)) = snapshot_of(address) else {
        return false;
    };
    r && address.saturating_add(len) <= hi
}

pub fn is_writable(address: usize, len: usize) -> bool {
    if address < 0x1_0000 || len == 0 {
        return false;
    }
    let Some((_, hi, _, w)) = vma_of(address) else {
        return false;
    };
    w && address.saturating_add(len) <= hi
}

/// Writes `data` to `address` using a pre-read [`Vmas`] table (avoids re-reading `/proc/self/maps` per write).
/// Through the ABI host, `host.memory().write` notifies the host's VRAM pager automatically.
pub fn write_bytes_in(vmas: &Vmas, address: usize, data: &[u8]) -> bool {
    if data.is_empty() {
        return true;
    }
    let Some((_, hi, _, w)) = vmas.of(address) else {
        return false;
    };
    if !w || address.saturating_add(data.len()) > hi {
        return false;
    }
    if let Some(h) = crate::host() {
        return unsafe { h.memory().write(address, data) };
    }
    crate::guard::guarded(|| unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), address as *mut u8, data.len());
    })
    .is_ok()
}

/// Writes `data` to `address` only if the range is already writable; runs behind the host's fault guard
/// and automatically notifies VRAM write tracking via `host.memory().write`.
pub fn write_bytes(address: usize, data: &[u8]) -> bool {
    if data.is_empty() {
        return true;
    }
    let Some((_, hi, _, w)) = snapshot_of(address) else {
        return false;
    };
    if !w || address.saturating_add(data.len()) > hi {
        return false;
    }
    if let Some(h) = crate::host() {
        return unsafe { h.memory().write(address, data) };
    }
    crate::guard::guarded(|| unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), address as *mut u8, data.len());
    })
    .is_ok()
}

pub fn vmas(writable_only: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return out;
    };
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        let bytes = perms.as_bytes();
        if bytes.first() != Some(&b'r') {
            continue;
        }
        if writable_only && bytes.get(1) != Some(&b'w') {
            continue;
        }
        let Some((lo_s, hi_s)) = range.split_once('-') else { continue };
        let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo_s, 16), usize::from_str_radix(hi_s, 16)) else {
            continue;
        };
        if lo >= 0x1_0000 && hi > lo {
            out.push((lo, hi));
        }
    }
    out
}

/// Every mapped range, whatever its protection (reserved `---p` ranges included): for finding address space that is free.
pub fn mapped_ranges() -> Vec<(usize, usize)> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out: Vec<(usize, usize)> = maps
        .lines()
        .filter_map(|l| l.split_whitespace().next()?.split_once('-'))
        .filter_map(|(a, b)| Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?)))
        .filter(|&(lo, hi)| hi > lo)
        .collect();
    out.sort_unstable();
    out
}

pub fn current_tid() -> u32 {
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}

pub fn tick_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

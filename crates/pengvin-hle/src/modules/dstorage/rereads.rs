//! Requests read again (#1985): each request keyed by its file, offset, sizes and decode, counted
//! as a first read or a read of a key asked before, by who asked, with the time since the last ask
//! and the decode time it costs. A profiling diagnostic: it does nothing unless a recording is
//! attached, and its counts are tallies a recording shows a frame
//! (`cargo profiling profiling calls`, "what the runtime counts").

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use pengvin_probe::Mutex;

use super::{BCPACK, File, Instance, PAGE_DESTINATION, Request, ZLIB};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    file: u64,
    offset: u64,
    source: u32,
    destination: u32,
    decode: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Reading {
    asks: u32,
    kept_by: Option<u8>,
}

struct Last {
    at: Instant,
    failed: bool,
    /// The decoded bytes asked for by every request before this one, for how far back it was.
    behind: u64,
    /// The route's aim presses made when it was asked.
    presses: u64,
    /// How many times it was asked.
    asks: u32,
}

/// Keeps of decoded bytes, least recently asked first out, sized in MiB: a read again is counted
/// as one a keep of that size would answer when fewer decoded bytes than its size were asked for
/// since the key's last ask. That overcounts the distance (a key asked twice in between counts
/// twice), so the share it gives is a floor.
const KEEPS: [u64; 4] = [128, 512, 1024, 2048];

static BEHIND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static LAST: Mutex<Option<HashMap<Key, Last>>> = Mutex::new(None);

fn key(request: &Request) -> Option<Key> {
    if request.options & !(ZLIB | BCPACK | PAGE_DESTINATION) != 0 || request.source.is_null() {
        return None;
    }
    // SAFETY: with these options the source is our file object (as `FileRef::of` takes it), held
    // by the title while it enqueues and by the request's `FileRef` while a worker runs it.
    let path = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .raw_path;
    let mut hasher = std::hash::DefaultHasher::new();
    path.hash(&mut hasher);
    Some(Key {
        file: hasher.finish(),
        offset: request.offset,
        source: request.source_size,
        destination: request.destination_size,
        decode: request.options & (ZLIB | BCPACK | PAGE_DESTINATION),
    })
}

/// A request the title enqueued.
pub(super) fn asked(request: &Request) -> Option<Reading> {
    if !pengvin_probe::attached() {
        return None;
    }
    let Some(key) = key(request) else {
        pengvin_probe::tally!("streaming: requests not keyed (memory or other sources)", 1);
        return None;
    };
    let decoded = request.options & (ZLIB | BCPACK) != 0;
    let (before, reading) = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let behind = BEHIND.fetch_add(
            u64::from(request.destination_size),
            std::sync::atomic::Ordering::Relaxed,
        );
        let map = last.get_or_insert_with(HashMap::new);
        let presses = pengvin_runtime::route::aim_presses();
        let before = map.get(&key).map(|l| {
            (
                now.duration_since(l.at),
                l.failed,
                behind.saturating_sub(l.behind),
                presses.checked_sub(l.presses),
                l.asks,
            )
        });
        let asks = before.map_or(1, |(_, _, _, _, asks)| asks.saturating_add(1));
        let kept_by = before.and_then(|(_, _, distance, _, _)| {
            KEEPS.iter().position(|&mib| distance <= mib << 20).map(|i| i as u8)
        });
        map.insert(key, Last { at: now, failed: false, behind, presses, asks });
        (before, Reading { asks, kept_by })
    };
    let bytes = u64::from(request.source_size);
    let whole = u64::from(request.destination_size);
    let Some((gap, failed, distance, since_press, asks)) = before else {
        pengvin_probe::tally!("streaming: requests read first", 1);
        pengvin_probe::tally!("streaming: bytes read first", bytes);
        return Some(reading);
    };
    pengvin_probe::tally!("streaming: requests read again", 1);
    pengvin_probe::tally!("streaming: bytes read again", bytes);
    if decoded {
        pengvin_probe::tally!("streaming: decompressed bytes read again", whole);
    }
    if pengvin_game::mips::reading_levels() {
        pengvin_probe::tally!(
            "streaming: requests read again by the texture level pass",
            1
        );
        if decoded {
            pengvin_probe::tally!(
                "streaming: decompressed bytes read again by the texture level pass",
                whole
            );
        }
    }
    if failed {
        pengvin_probe::tally!("streaming: requests read again after a failed read", 1);
    }
    if asks >= 2 {
        pengvin_probe::tally!("streaming: requests read for the third time or more", 1);
    }
    match since_press {
        Some(0) => pengvin_probe::tally!(
            "streaming: read again, last asked since this aim press",
            whole
        ),
        Some(1) => pengvin_probe::tally!(
            "streaming: read again, last asked after the aim press before",
            whole
        ),
        Some(_) => pengvin_probe::tally!(
            "streaming: read again, last asked two aim presses back or more",
            whole
        ),
        None => {}
    }
    for mib in KEEPS {
        if decoded && distance <= mib << 20 {
            match mib {
                128 => pengvin_probe::tally!(
                    "streaming: decompressed bytes read again a 128 MiB keep holds",
                    whole
                ),
                512 => pengvin_probe::tally!(
                    "streaming: decompressed bytes read again a 512 MiB keep holds",
                    whole
                ),
                1024 => pengvin_probe::tally!(
                    "streaming: decompressed bytes read again a 1 GiB keep holds",
                    whole
                ),
                _ => pengvin_probe::tally!(
                    "streaming: decompressed bytes read again a 2 GiB keep holds",
                    whole
                ),
            }
        }
    }
    match gap.as_millis() {
        0..500 => pengvin_probe::tally!("streaming: read again within 0.5 s", 1),
        500..2000 => pengvin_probe::tally!("streaming: read again 0.5 to 2 s after", 1),
        2000..10000 => pengvin_probe::tally!("streaming: read again 2 to 10 s after", 1),
        _ => pengvin_probe::tally!("streaming: read again 10 s or more after", 1),
    }
    Some(reading)
}

pub(super) fn done(request: &Request, reading: Reading, took: std::time::Duration, ok: bool) {
    if !ok && let Some(key) = key(request) {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = last.as_mut().and_then(|map| map.get_mut(&key))
            && l.asks == reading.asks
        {
            l.failed = true;
        }
    }
    let us = took.as_micros() as u64;
    if reading.asks == 1 {
        pengvin_probe::tally!("streaming: us running requests read first", us);
        return;
    }
    pengvin_probe::tally!("streaming: us running requests read again", us);
    if reading.kept_by.is_some_and(|i| i <= 1) {
        pengvin_probe::tally!(
            "streaming: us running requests read again a 512 MiB keep holds",
            us
        );
    }
    if reading.kept_by.is_some_and(|i| i <= 3) {
        pengvin_probe::tally!(
            "streaming: us running requests read again a 2 GiB keep holds",
            us
        );
    }
}

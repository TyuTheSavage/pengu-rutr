//! How long the title holds what its pager hands out (#1985): each resource map's hand-out is
//! timed from `xmem_pager_alloc_resource_map` to `xmem_pager_free_resource_map`, and its bytes
//! are tallied at the free by that time, apart for the maps whose chunks go to RAM (an external
//! allocation's or a texture dictionary's). A profiling diagnostic: it does nothing unless a
//! recording is attached, and its counts are tallies a recording shows a frame.

use std::collections::HashMap;
use std::time::Instant;

use pengvin_probe::Mutex;

struct Born {
    at: Instant,
    in_ram: bool,
}

static LIVE: Mutex<Option<HashMap<usize, Born>>> = Mutex::new(None);

/// The first chunk's address names a live map: two live hand-outs never overlap.
fn key(map: &[u8]) -> Option<usize> {
    super::map_chunks(map)?
        .next()
        .map(|(at, _)| at)
        .filter(|&at| at != 0)
}

/// A map the title was just handed.
pub(super) fn handed(map: &[u8], in_ram: bool) {
    if !pengvin_probe::attached() {
        return;
    }
    let Some(at) = key(map) else {
        return;
    };
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    live.get_or_insert_with(HashMap::new).insert(
        at,
        Born {
            at: Instant::now(),
            in_ram,
        },
    );
}

/// A map the title gives back.
pub(super) fn freed(map: &[u8]) {
    if !pengvin_probe::attached() {
        return;
    }
    let Some(at) = key(map) else {
        return;
    };
    let Some(born) = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|l| l.remove(&at))
    else {
        pengvin_probe::tally!(
            "pager: maps freed that were handed out before the recording",
            1
        );
        return;
    };
    let bytes: usize = super::map_chunks(map)
        .into_iter()
        .flatten()
        .map(|(_, size)| size as usize)
        .sum();
    let ms = born.at.elapsed().as_millis();
    match (born.in_ram, ms) {
        (false, 0..500) => {
            pengvin_probe::tally!("pager: map bytes freed within 0.5 s of the hand-out", bytes)
        }
        (false, 500..2000) => pengvin_probe::tally!(
            "pager: map bytes freed 0.5 to 2 s after the hand-out",
            bytes
        ),
        (false, 2000..10000) => {
            pengvin_probe::tally!("pager: map bytes freed 2 to 10 s after the hand-out", bytes)
        }
        (false, _) => pengvin_probe::tally!(
            "pager: map bytes freed 10 s or more after the hand-out",
            bytes
        ),
        (true, 0..500) => pengvin_probe::tally!(
            "pager: RAM map bytes freed within 0.5 s of the hand-out",
            bytes
        ),
        (true, 500..2000) => pengvin_probe::tally!(
            "pager: RAM map bytes freed 0.5 to 2 s after the hand-out",
            bytes
        ),
        (true, 2000..10000) => pengvin_probe::tally!(
            "pager: RAM map bytes freed 2 to 10 s after the hand-out",
            bytes
        ),
        (true, _) => pengvin_probe::tally!(
            "pager: RAM map bytes freed 10 s or more after the hand-out",
            bytes
        ),
    }
}

//! The title's `atMemoryPool` (its global at `+0x8f237c8`, set at `+0xcc1385`): 48-byte entries on
//! a lock-free free list, with a byte per entry set while it is taken. When the list runs dry the
//! title writes through the null it gets (`+0x4f3fc13`, a store to 0x10). Its 20,000 entries ran
//! out here within minutes of a busy scene (27% to 99% in seven), so the pool is made [`GROWN`]
//! entries, and how full it is gets logged once a minute.

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

const MADE: Site = Site {
    at: 0xcc1385,
    what: "atMemoryPool's global, stored as the pool is made",
    bytes: &[0x48, 0x89, 0x35, 0x3c, 0x24, 0x26, 0x08],
};
const GLOBAL: usize = 0x8f2_37c8;
const READY: usize = 0x8fc_017c;
const PUBLISH: Site = Site {
    at: 0xcc_138c,
    what: "the title publishes its render pools",
    bytes: &[0xc6, 0x05, 0xe9, 0xed, 0x2f, 0x08, 0x01],
};
const LOADING_DRAW: crate::hooks::CallSite = crate::hooks::CallSite {
    rva: 0x4fd_1c39,
    bytes: &[0xe8, 0x52, 0x05, 0x15, 0xfb],
};

/// The free list's 17-bit index: no pool has more entries.
const MOST: u32 = 0x1_ffff;
const EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Four times the title's 20,000; the pool's maker takes at most 0x5fffff bytes.
const GROWN: u32 = 80_000;
const ENTRY: usize = 0x30;
const _: () = assert!(GROWN < MOST && GROWN as usize * ENTRY <= 0x5f_ffff);

/// Where the title sizes the pool, as 48 times a count from its config:
/// `mov eax,[rax+0x18]; shl eax,4; lea ebx,[rax+rax*2]`. The title then makes the storage
/// itself, in memory the card can read (storage of ours made the card fault).
const SIZED_AT: usize = 0xcc_83ec;
const SIZED_OLD: [u8; 9] = [0x8b, 0x40, 0x18, 0xc1, 0xe0, 0x04, 0x8d, 0x1c, 0x40];

fn sized_code(bytes: u32) -> [u8; 9] {
    let b = bytes.to_le_bytes();
    [0xbb, b[0], b[1], b[2], b[3], 0x90, 0x90, 0x90, 0x90] // mov ebx, bytes
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped, and the title has not sized the pool yet.
unsafe fn grow(base: usize, size: usize) -> Result<(), String> {
    if SIZED_AT + SIZED_OLD.len() > size {
        return Err("outside the image".into());
    }
    // SAFETY: the caller's; the bytes are checked before they are written and do not run yet.
    unsafe { pengvin_loader::detour::patch(base + SIZED_AT, &SIZED_OLD, &sized_code((GROWN as usize * ENTRY) as u32)) }
        .map_err(|e| format!("{e:?}"))
}

unsafe fn defer_loading_draw(base: usize, size: usize) {
    let draw = LOADING_DRAW;
    if READY >= size || draw.rva + draw.bytes.len() > size || unsafe { matches(base, size, &PUBLISH) } != Patched::Done {
        tracing::warn!("atMemoryPool: the title's render pool publication was not recognized");
        return;
    }
    let mut when_ready = vec![0x48, 0xb8];
    when_ready.extend((base + READY).to_le_bytes());
    when_ready.extend([0x80, 0x38, 0x01, 0x74, 0x01, 0xc3]);
    when_ready.extend(pengvin_loader::near::absolute_jump(base + draw.target()));
    if let Err(error) = unsafe { pengvin_loader::detour::call_stub(base + draw.rva, draw.bytes, &when_ready) } {
        tracing::warn!(?error, "atMemoryPool: could not defer the loading draw until the render pools are ready");
    }
}

/// The head of the title's pool object.
#[repr(C)]
struct Pool {
    taken: *const u8,
    _owner: u64,
    _storage: u64,
    _head: u64,
    _entry: u32,
    count: u32,
}

/// Entries taken and the pool's size, or `None` while the pool is not made.
///
/// # Safety
/// `pool` is null or the title's pool object, whose `taken` bytes stay mapped.
unsafe fn sample(pool: *const Pool) -> Option<(u32, u32)> {
    if pool.is_null() {
        return None;
    }
    // SAFETY: the caller's.
    let (taken, count) = unsafe { (std::ptr::read_volatile(&(*pool).taken), std::ptr::read_volatile(&(*pool).count)) };
    if taken.is_null() || count == 0 || count > MOST {
        return None;
    }
    // shortcut: read while the title takes and frees; a count can be off by those in flight, fine for a trend.
    // SAFETY: the caller's; the title made `count` bytes there.
    let used = (0..count as usize)
        .filter(|&i| unsafe { std::ptr::read_volatile(taken.add(i)) } & 1 != 0)
        .count() as u32;
    Some((used, count))
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped for the rest of the process.
pub unsafe fn watch(base: usize, size: usize) {
    // SAFETY: the caller's.
    if unsafe { matches(base, size, &MADE) } != Patched::Done {
        tracing::warn!("atMemoryPool: not watched, the title's bytes are not the ones expected (another build?)");
        return;
    }
    // SAFETY: the caller's.
    match unsafe { grow(base, size) } {
        Ok(()) => tracing::info!(entries = GROWN, "atMemoryPool: grown from the title's 20,000 entries"),
        Err(e) => tracing::warn!(%e, "atMemoryPool: kept at the title's size"),
    }
    unsafe { defer_loading_draw(base, size) };
    let global = base + GLOBAL;
    let spawned = std::thread::Builder::new()
        .name("pengvin atMemoryPool".into())
        .spawn(move || {
            let mut warned = 0;
            loop {
                std::thread::sleep(EVERY);
                // SAFETY: the global is in the mapped image; the pool it names is the title's.
                let pool = unsafe { std::ptr::read_volatile(global as *const *const Pool) };
                // SAFETY: as above.
                let Some((used, count)) = (unsafe { sample(pool) }) else {
                    continue;
                };
                let percent = u64::from(used) * 100 / u64::from(count);
                tracing::info!(used, count, percent, "atMemoryPool: entries taken");
                if percent >= 90 && percent / 5 > warned {
                    warned = percent / 5;
                    tracing::warn!(used, count, percent, "atMemoryPool: nearly full; the title crashes when it runs out");
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "atMemoryPool: not watched, no thread");
    }
}

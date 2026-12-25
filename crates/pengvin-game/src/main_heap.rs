use std::time::Duration;

use crate::resolution::{Site, install_sites};

const MIB: u64 = 1 << 20;
static SIZES: [(Site, u64); 2] = [
    (
        Site {
            at: 0x618_6258,
            what: "Series S main heap's size",
            bytes: &[0x00, 0x00, 0xa0, 0x48, 0, 0, 0, 0],
        },
        1162,
    ),
    (
        Site {
            at: 0x618_62a8,
            what: "Series X main heap's size",
            bytes: &[0x00, 0x00, 0x40, 0x49, 0, 0, 0, 0],
        },
        1172,
    ),
];
const ROOM_MB: u64 = 512;

const HEAP: usize = 0x71c_1560;
const USED: usize = HEAP + 0x1238;
const FREE: usize = HEAP + 0x1240;
const EVERY: Duration = Duration::from_secs(60);

/// # Safety
/// The image of `size` bytes at `base` stays mapped, and nothing of it has run yet.
pub unsafe fn grow(base: usize, size: usize) -> Result<(), pengvin_loader::replace::ReplaceError> {
    let sites: Vec<_> = SIZES
        .iter()
        .map(|(site, mb)| (site, ((mb + ROOM_MB) * MIB).to_le_bytes().to_vec()))
        .collect();
    if unsafe { install_sites(base, size, "main heap", &sites) }? {
        println!("main heap: {ROOM_MB} MiB more than the console's");
    }
    Ok(())
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped for the rest of the process.
pub unsafe fn watch(base: usize, size: usize) {
    if FREE + 8 > size {
        return;
    }
    let read = move |at: usize| unsafe { std::ptr::read_volatile((base + at) as *const u64) };
    let spawned = std::thread::Builder::new()
        .name("pengvin main heap".into())
        .spawn(move || {
            loop {
                std::thread::sleep(EVERY);
                let (used, free) = (read(USED), read(FREE));
                if used + free != 0 {
                    tracing::info!(
                        used_mb = used / MIB,
                        free_mb = free / MIB,
                        "main heap: the title ends when a request finds no free block"
                    );
                }
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "main heap: not watched, no thread");
    }
}

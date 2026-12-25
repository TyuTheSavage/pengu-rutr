
use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use Site::{Call, Jmp, Ptr};

#[derive(Clone, Copy)]
enum Site {
    Call(usize),
    Jmp(usize),
    Ptr(usize),
}

/// The readers (image offsets) and the sites that reach them; index = counter. The last is the
/// aiming look component (0x4232ca0), for reference (the normal one's entry, 0x98a67c, is the
/// mouse turn's hook).
const LOOKS: [(usize, &[Site]); 33] = [
    (0x4f2820, &[Call(0x4f1be8)]),
    (0x7c8450, &[Call(0x7c817f), Call(0x103a28a), Call(0x352e9c1)]),
    (0x954cf0, &[Call(0x954613)]),
    (0x954f70, &[Call(0x954d58), Call(0x352d0df), Call(0x352d9c1), Call(0x5d5bb18)]),
    (0xb60d00, &[Call(0xb60cde), Call(0x2251b6c), Call(0x30853c6)]),
    (0xb69ce0, &[Call(0xb69ab7)]),
    (0xc23f20, &[Call(0xc23190)]),
    (0xda7b70, &[Call(0xda5aa5)]),
    (0x129e990, &[Call(0x129d612)]),
    (
        0x1698080,
        &[Call(0x1536cd1), Call(0x169803d), Jmp(0x1778686), Call(0x1779029), Call(0x2037388)],
    ),
    (0x18a83f0, &[Call(0x18a5932)]),
    (0x2109040, &[Call(0x464a715)]),
    (0x2819610, &[Call(0x2815a80), Call(0x281b022)]),
    (0x2822a50, &[Call(0xb5fb96)]),
    (0x283e7b0, &[Call(0x38c4d46), Call(0x4701c6a), Call(0x4701edf)]),
    (0x2c6b2f0, &[Call(0x2c5b9c7)]),
    (0x2f8e290, &[Call(0x2f8dc2e)]),
    (0x2f8e380, &[Call(0x183081c), Call(0x2026c95), Call(0x2c4ff77), Call(0x2f8e10e)]),
    (0x3085970, &[Call(0x30858b0)]),
    (0x35185c0, &[Call(0x3515f24)]),
    (0x3522e00, &[Call(0xa8aa6a), Call(0x35227ba), Call(0x38caa88)]),
    (0x3529ad0, &[Jmp(0x3529a51), Jmp(0x352c38e)]),
    (0x38209f0, &[Ptr(0x6511fa0)]),
    (0x4228f80, &[Call(0x42295e4)]),
    (0x4229780, &[Call(0x422f2d4)]),
    (0x4263870, &[Call(0x4262529)]),
    (
        0x4318630,
        &[
            Call(0x2c3d872),
            Call(0x2c5fab8),
            Call(0x2c60263),
            Call(0x2c60935),
            Call(0x2c610b4),
            Call(0x2c611ee),
            Call(0x2c6122f),
            Call(0x2c6133a),
            Call(0x2c61791),
            Call(0x2c6f44d),
            Call(0x2c6f65b),
            Call(0x2c6fb22),
            Call(0x2c7015e),
            Call(0x2c704be),
            Call(0x2c704ff),
            Call(0x2c706ef),
            Call(0x4317e88),
        ],
    ),
    (0x460bc30, &[Ptr(0x664cf50)]),
    (0x465f5d0, &[Call(0x465f4f2)]),
    (0x4a20480, &[Call(0x4a20451), Call(0x4a20826), Call(0x4a208b9)]),
    (
        0x52d2b30,
        &[Call(0x4d87a4), Call(0x4d8bb6), Call(0x4d8c83), Call(0x4d9617), Call(0x4d9645)],
    ),
    (0x582b960, &[Call(0x4ac6e26), Call(0x582b5c2)]),
    (0x4232ca0, &[Call(0x20b9ad3)]),
];

static COUNTERS: AtomicUsize = AtomicUsize::new(0);
static PREVIOUS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// # Safety
/// Before the title runs; `base` is the mapped image.
pub(super) unsafe fn install(base: usize) {
    use crate::hooks::{STUB_DATA, patch, rel32, seal_stubs, stub_pages};
    let page = stub_pages(base) as usize;
    if page == 0 {
        tracing::warn!(target: "rico::listen", "listen: no page near the image; look readers not counted");
        return;
    }
    let counters = page + STUB_DATA;
    for (i, &(func, _)) in LOOKS.iter().enumerate() {
        let stub = page + 16 * i;
        let (Some(c), Some(j)) = (
            rel32(stub + 8, counters + 8 * i),
            rel32(stub + 13, base + func),
        ) else {
            continue;
        };
        let mut code = vec![0xf0, 0x48, 0xff, 0x05];
        code.extend_from_slice(&c);
        code.push(0xe9);
        code.extend_from_slice(&j);
        // SAFETY: our own page, still writable, 16 bytes per stub.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, code.len()) };
    }
    if !seal_stubs(page) {
        tracing::warn!(target: "rico::listen", "listen: the stubs' page could not be sealed; look readers not counted");
        return;
    }
    let (mut routes, mut skipped) = (0, 0);
    for (t, &(func, sites)) in LOOKS.iter().enumerate() {
        let (target, stub) = (base + func, page + 16 * t);
        for &site in sites {
            let ok = match site {
                Call(at) | Jmp(at) => {
                    let (at, op) = (base + at, if matches!(site, Call(_)) { 0xe8 } else { 0xe9 });
                    match (rel32(at + 5, target), rel32(at + 5, stub)) {
                        (Some(old), Some(new)) => {
                            let expect = [&[op][..], &old[..]].concat();
                            let code = [&[op][..], &new[..]].concat();
                            // SAFETY: a 5-byte branch of the title, checked before it is changed.
                            unsafe { patch(at, &expect, &code) }
                        }
                        _ => false,
                    }
                }
                // SAFETY: an 8-byte pointer in the title's data, checked before it is changed.
                Ptr(at) => unsafe { patch(base + at, &target.to_le_bytes(), &stub.to_le_bytes()) },
            };
            if ok {
                routes += 1;
            } else {
                skipped += 1;
            }
        }
    }
    COUNTERS.store(counters, Ordering::Relaxed);
    tracing::info!(
        target: "rico::listen",
        readers = LOOKS.len(),
        routes,
        skipped,
        "listen: look readers counted"
    );
}

pub(super) fn log_round(round: u32) {
    let counters = COUNTERS.load(Ordering::Relaxed);
    if counters == 0 {
        return;
    }
    // SAFETY: our own counters, read as the stubs bump them (a count may be one call behind).
    let now: Vec<u64> = (0..LOOKS.len())
        .map(|i| unsafe { std::ptr::read_volatile((counters + 8 * i) as *const u64) })
        .collect();
    let mut previous = PREVIOUS.lock().unwrap_or_else(|p| p.into_inner());
    previous.resize(now.len(), 0);
    let ran: Vec<String> = LOOKS
        .iter()
        .zip(now.iter().zip(previous.iter()))
        .filter(|(_, (n, p))| n > p)
        .map(|((f, _), (n, p))| format!("{:#x}:{}", 0x1_4000_0000 + f, n - p))
        .collect();
    tracing::info!(target: "rico::listen", round, ran = %ran.join(" "), "listen: look readers since the previous Pause");
    *previous = now;
}

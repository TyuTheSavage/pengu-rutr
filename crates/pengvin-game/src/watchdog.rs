//! Credit: pengvin-linux-nvidia's branch Kowalski (9220ec9, ee05f0e, 6898c7a); the 300 s check was found by Sqaarf.

use std::time::Duration;

use crate::resolution::Site;
use pengvin_linux::crash::external::Watchdog;
use pengvin_linux::{thread, title_wait};

const GPU_WAIT_STORE: usize = 0x23cf683;

pub(crate) struct Held {
    pub site: Site,
    pub code: &'static [u8],
}

/// The thread at +0x2215a60 counts down 30 s without a frame; at 0 each of its two loops jumps to a store to address 0 (+0x2215c35), and a heartbeat older than 300 s ends the title too.
/// The handler at +0x23cf620 (reached only from those end paths, via its pointer at +0x71b6348) is a second layer once the jumps are out.
pub(crate) const HELD: [Held; 4] = [
    Held {
        site: Site {
            at: 0x2215c6e,
            what: "the frame watchdog's end of its 30 s",
            bytes: &[0xff, 0xcd, 0x74, 0x04, 0x89, 0xeb], // dec ebp; je +4; mov ebx, ebp
        },
        code: &[0xff, 0xcd, 0x66, 0x90, 0x89, 0xeb],
    },
    Held {
        site: Site {
            at: 0x2215d82,
            what: "the frame watchdog's end of its 30 s, in its other loop",
            bytes: &[0xff, 0xcd, 0x74, 0x04, 0x89, 0xe8], // dec ebp; je +4; mov eax, ebp
        },
        code: &[0xff, 0xcd, 0x66, 0x90, 0x89, 0xe8],
    },
    Held {
        site: Site {
            at: 0x2215bd8,
            what: "the frame watchdog's 300 s heartbeat check",
            bytes: &[0xc5, 0x78, 0x2e, 0xc7, 0x73, 0x2e], // vucomiss xmm8, xmm7; jae +0x2e
        },
        code: &[0xc5, 0x78, 0x2e, 0xc7, 0x66, 0x90],
    },
    Held {
        site: Site {
            at: GPU_WAIT_STORE,
            what: "the hang handler's store to address 0",
            // mov dword ptr [0], 0x4d8bd421
            bytes: &[
                0xc7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xd4, 0x8b, 0x4d,
            ],
        },
        code: &[
            0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90,
        ],
    },
];

/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
pub unsafe fn apply_asked(base: usize, size: usize) {
    use crate::frame_rate::Patched;
    use crate::resolution::{matches, write};
    if !crate::settings::settings().hold_watchdog {
        return;
    }
    let differs = HELD
        .iter()
        // SAFETY: the caller's promise.
        .map(|h| (&h.site, unsafe { matches(base, size, &h.site) }))
        .find(|(_, found)| *found != Patched::Done);
    if let Some((site, found)) = differs {
        tracing::warn!(
            site = format_args!("{:#x}", site.at),
            what = site.what,
            ?found,
            "title watchdog: NOT held, the title's bytes there are not the ones expected (another build?)"
        );
        println!(
            "title watchdog: NOT held ({} at title+{:#x}: {found:?})",
            site.what, site.at
        );
        return;
    }
    for h in &HELD {
        // SAFETY: the caller's promise; the bytes were compared above.
        let done = unsafe { write(base, size, &h.site, h.code) };
        tracing::warn!(
            site = format_args!("{:#x}", h.site.at),
            what = h.site.what,
            ?done,
            "title watchdog: held (dev.hold_watchdog), the title does not end itself over a stall"
        );
        println!(
            "title watchdog: held, {} at title+{:#x}: {done:?}",
            h.site.what, h.site.at
        );
    }
}

const LONG_WAIT: Duration = Duration::from_secs(10);
const LONGEST_WAIT: Duration = Duration::from_secs(300);

pub fn beat_through_waits(heartbeat: extern "win64" fn()) {
    let beating = thread::spawn(thread::Class::Background, "pengvin-title-beat", 0, move || {
        let mut told = false;
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let waited = title_wait::standing().unwrap_or_default();
            told &= waited >= LONG_WAIT;
            if waited.is_zero() || waited > LONGEST_WAIT {
                continue;
            }
            heartbeat();
            if waited >= LONG_WAIT && !told {
                told = true;
                tracing::warn!(
                    seconds = waited.as_secs(),
                    "the title waits for a shader or for memory from the driver: its watchdog is held meanwhile"
                );
            }
        }
    });
    if let Err(error) = beating {
        tracing::warn!(%error, "the title's watchdog is not held through long waits");
    }
}

pub fn reason(
    module: &str,
    offset: usize,
    bytes: &[u8],
    rbx: u64,
    rbp: u64,
) -> Option<(Watchdog, String)> {
    const STORE_TO_ZERO: [u8; 7] = [0xc7, 0x04, 0x25, 0, 0, 0, 0];
    let value = match offset {
        GPU_WAIT_STORE => 0x4d8b_d421u32,
        0x258b000 => 0x2ef1_e94b,
        0x29e0880 => 0x4d79_5ee1,
        0x390e0c0 => 0xb90e_e778,
        0x402ac70 => 0x1828_3088,
        0x2215c35 | 0x2215da9 => 0,
        _ => return None,
    };
    let site_bytes = [&STORE_TO_ZERO[..], &value.to_le_bytes()[..]].concat();
    if !module.eq_ignore_ascii_case("game_scarlett_master.exe") || !bytes.starts_with(&site_bytes) {
        return None;
    }
    let why = if rbx == 0 && rbp == 0 {
        "no frame heartbeat for 30 s".to_owned()
    } else {
        format!("a watched entry 300 s old (countdown {rbp})")
    };
    let (kind, during) = if offset == GPU_WAIT_STORE {
        (Watchdog::GpuWait, ", a thread in the title's GPU wait (+0x23cf6a0)")
    } else {
        (Watchdog::Frames, "")
    };
    Some((kind, format!("the title's hang watchdog: {why}{during}; the cause is the thread that stopped, not this one")))
}

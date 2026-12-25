//! The console graphics preset the title loads at start.
//!
//! `CSystemSettings_SelectConsolePreset` (+0x5b56bc0) picks the Xbox Series X preset key
//! (0xBEEFBABE) or the Series S one (0xDEADBEEF) and applies that named preset from presets.zmt.
//! Its `mov eax, 0xbeefbabe` at +0x5b56bd4 and `mov edx, 0xdeadbeef` at +0x5b56bd9 take any key the
//! file holds; both get the asked key, so the console does not matter. The file's presets: Series S
//! 0xDEADBEEF, Series X 0xBEEFBABE, PS5 0xCAFED00D, PS5 Pro 0xCAFEBABE and SafeMode 0x7C3F7B63. The
//! PS5 Pro key was found by Hufflez's Linux build of the title (patches/graphics.preset-select.toml),
//! which binds the same bytes in game_scarlett_master.exe.

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches, write};

/// `cmp eax, 2; mov eax, 0xbeefbabe; mov edx, 0xdeadbeef; mov rcx, rdi; mov r8, rsi;
/// cmove edx, eax; mov [rsi+0x6f0], edx`.
const SELECT: Site = Site {
    at: 0x5b5_6bd1,
    what: "the console graphics preset the title selects",
    bytes: &[
        0x83, 0xf8, 0x02, 0xb8, 0xbe, 0xba, 0xef, 0xbe, 0xba, 0xef, 0xbe, 0xad, 0xde, 0x48, 0x89, 0xf9, 0x49,
        0x89, 0xf0, 0x0f, 0x44, 0xd0, 0x89, 0x96, 0xf0, 0x06, 0x00, 0x00,
    ],
};

/// The console presets' keys in presets.zmt.
pub const SERIES_S: u32 = 0xDEAD_BEEF;
pub const SERIES_X: u32 = 0xBEEF_BABE;
pub const PS5: u32 = 0xCAFE_D00D;
pub const PS5_PRO: u32 = 0xCAFE_BABE;

/// Makes the title select the preset `key` on either console.
///
/// # Safety
/// `base..base + size` is the title's mapped image.
pub unsafe fn apply(base: usize, size: usize, key: u32) {
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, &SELECT) };
    if found != Patched::Done {
        let text = format!("console preset: NOT changed, the title's bytes at +{:#x} differ ({found:?})", SELECT.at);
        tracing::warn!("{text}");
        println!("{text}");
        return;
    }
    // Pool 2 and the transient (RT pool) pages are sized for the preset by pool_sizes::apply.
    let mut code = SELECT.bytes.to_vec();
    code[4..8].copy_from_slice(&key.to_le_bytes());
    code[9..13].copy_from_slice(&key.to_le_bytes());
    // SAFETY: the caller's promise; the bytes were compared above.
    let done = unsafe { write(base, size, &SELECT, &code) };
    let text = format!("console preset: {} at +{:#x} set to {key:#x}: {done:?}", SELECT.what, SELECT.at);
    tracing::info!("{text}");
    println!("{text}");
}

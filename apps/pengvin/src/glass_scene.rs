//! The title draws glass a second time, after its water, when the camera is under water. The
//! set-up of that pass binds the quarter-size copy of the scene the title makes for it, then
//! tests the pass type and binds its black default over the copy. The glass then leaves what is
//! behind it times one minus its alpha: black where the alpha is 1 (#2158). Nothing else in the
//! title samples that copy.
//!
//! The pass type's test is replaced by one that also reads the set-up's flag asking for the
//! quarter-size copy, which only this pass sets: with it set the copy stays bound.

use pengvin_game::hooks::GlassScene;
use pengvin_loader::detour::{DetourError, patch};

/// `lea eax, [rsi-0xB]; and al, 0xDF; or al, dil`: zero, for the `je` after it, when the pass type
/// in esi is 0xB or 0x2B and the flag in dil is clear. Only al is tested: the set-up's five callers
/// pass 0xB, 0xC, 0xE and 0x2B.
const KEEP: [u8; 8] = [0x8D, 0x46, 0xF5, 0x24, 0xDF, 0x40, 0x08, 0xF8];

/// # Safety
/// The retail image at `base` has passed the hook table checks and no title thread is running.
pub unsafe fn place(base: usize, hook: GlassScene) -> Result<(), DetourError> {
    // SAFETY: the checked bytes are three whole instructions no branch lands inside, and `KEEP`
    // is as long, writes only eax as they do and leaves the flags for the `je` after them.
    unsafe { patch(base + hook.default_test, hook.default_test_code, &KEEP) }
}

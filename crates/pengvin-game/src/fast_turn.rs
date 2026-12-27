use crate::frame_rate::Patched;
use crate::resolution::{Site, matches, write};

const TURN_SPEED: Site = Site {
    at: 0x8752cf,
    what: "the comparison of the camera's turn with the most the last frame's camera may be from it",
    bytes: &[0xc4, 0x41, 0x78, 0x2e, 0xdc],
};
const HOLD_BACK: Site = Site {
    at: 0x8752d4,
    what: "the jump that brings the last frame's camera closer",
    bytes: &[0x0f, 0x87, 0x26, 0x03, 0x00, 0x00],
};

/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
pub unsafe fn apply(base: usize, size: usize) {
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, &TURN_SPEED) };
    let done = if found == Patched::Done {
        // SAFETY: the caller's promise; `write` compares the site's bytes first.
        unsafe { write(base, size, &HOLD_BACK, &[0x90; 6]) }
    } else {
        found
    };
    if done == Patched::Done {
        tracing::info!("fast turns: the last frame's camera stays where it was");
    } else {
        tracing::warn!(
            ?done,
            "fast turns: the last frame's camera is held back, the title's bytes there are not the ones expected"
        );
    }
}

//! A phone taken out on foot in the normal view puts the view in first person until it is put away,
//! so the player looks around with it as without.
//!
//! What the title does (retail build, image offsets): a phone taken out in the normal view brings up
//! a camera behind the shoulder that is held still about the body (the look's ranges are one value,
//! see `rico::turn`), and the body keeps its heading. In first person the phone's camera is the
//! eye's: the body turns with the look, and only down and up are limited. The view's state is the
//! context's `+0x98`, which the title sets by +0x5711080: the state before to `+0x9c`, then the new
//! one. The toggle's query comes in the context's update after that noted the state it began with
//! (`+0xa0`) and before it compares the two to change the camera (+0x20b97f6), so a state set there
//! is taken as the title's own.
//!
//! In the normal view the context knows nothing of the phone (its flags stay 0 all along, seen in
//! play), so [`phone_in_hand`] tells of it, about 0.4 s before the title brings up the phone's
//! camera. Neither this switch nor the cameras that come up with it fade ([`camera_fade::hush`]).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU8};

use super::{FIRST_PERSON, NORMAL, PHONE, REQUEST, STATE, Seen, camera_fade};

/// The state before the one there is.
const BEFORE: usize = 0x9c;

/// For how many updates the phone counts as in the hand after it was last told.
const TOLD_LASTS: u8 = 8;
static TOLD: AtomicU8 = AtomicU8::new(0);

/// Whether a phone was in the hand at the last update, and whether the first person there is came with it.
static OUT: AtomicBool = AtomicBool::new(false);
static OURS: AtomicBool = AtomicBool::new(false);
static WITH: AtomicBool = AtomicBool::new(false);

/// The player, not leaning or sitting, has the phone in the hand: told each frame.
pub fn phone_in_hand() {
    TOLD.store(TOLD_LASTS, Relaxed);
}

/// Whether the view is in first person with the phone out.
pub fn with_phone() -> bool {
    WITH.load(Relaxed)
}

/// The state the view goes to, if to another: `came`, the phone came out just now; `ours`, the first
/// person there is came with the phone; `foot`, the player is on foot.
fn next(seen: Seen, came: bool, ours: bool, foot: bool) -> Option<i32> {
    match seen.state {
        NORMAL if seen.phone && came && foot && !seen.refused && !seen.forced => Some(FIRST_PERSON),
        FIRST_PERSON if ours && !seen.phone => Some(NORMAL),
        _ => None,
    }
}

/// Once an update of the view `context`.
///
/// # Safety
/// `context` is the view context the title is updating on this thread; `seen` reads it.
pub(super) unsafe fn update(context: usize, seen: impl FnOnce() -> Seen) {
    // SAFETY: the caller's: the phone's flags are the context's own fields.
    let flags = [REQUEST, PHONE[0], PHONE[1]]
        .iter()
        .any(|&at| unsafe { std::ptr::read((context + at) as *const u8) } != 0);
    let told = TOLD.load(Relaxed);
    TOLD.store(told.saturating_sub(1), Relaxed);
    let phone = flags || told != 0;
    // Only a phone in the hand brings first person: the flags are those of any view that a script asks
    // for, but in first person they tell that the phone's camera is up.
    let came = told != 0 && !OUT.swap(true, Relaxed);
    OUT.store(told != 0, Relaxed);
    let ours = OURS.load(Relaxed);
    if !phone && !ours {
        WITH.store(false, Relaxed);
        return;
    }
    let seen = Seen { phone, ..seen() };
    let foot = !rico::keyboard_events::capture().vehicle;
    let to = next(seen, came, ours, foot);
    if came || to.is_some() {
        tracing::info!(
            ?seen,
            came,
            ours,
            foot,
            ?to,
            flags,
            "first person: the phone comes out or goes away"
        );
    }
    if let Some(to) = to {
        rico::turn::keep_look();
        // SAFETY: the caller's: the context's own fields, set as the title's setter does.
        unsafe {
            ((context + BEFORE) as *mut i32).write_unaligned(seen.state);
            ((context + STATE) as *mut i32).write_unaligned(to);
        }
    }
    let state = to.unwrap_or(seen.state);
    let stays = state == FIRST_PERSON && (ours || to.is_some());
    if stays != ours {
        camera_fade::hush(stays);
    }
    OURS.store(stays, Relaxed);
    WITH.store(state == FIRST_PERSON && phone, Relaxed);
}

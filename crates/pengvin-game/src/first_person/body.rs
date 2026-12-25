//! The body plays in first person what it plays in third where the title's clips refer to a
//! first-person variant by condition: dancing at a radio, the variant a standing idle.
//!
//! What the title does (retail build, image offsets): each update of a ped (+0x889250) builds a
//! word of conditions for it (+0x52eac0): whether it is the player (bits 0 and 1), two models
//! (2 and 3), a state of its own (4) and, for the player, first person (`0x20`, from the title's
//! query of its view, +0x527f5c0). The word goes into nine selectors of the ped's (+0x52f2760).
//! A selector walks a tree of clip nodes (+0x31c8120): among them groups that hold their children
//! under a condition (type 4, the mask at `+0x28`) and references to another tree by two hashes
//! that hold under one (type 2, the mask at `+0x20`). Either is taken if its mask is 0 or shares
//! a bit with the selector's word (+0x4e6e4d0).
//!
//! In first person the player's ambient tree (`f71c5d95`) holds a reference (`e11869ff`, two of
//! them: standing and crouched) taken under first person alone, ahead of the third-person set the
//! title takes otherwise. It is first person's still idle: head still, hands at the sides or arms
//! crossed. At the radio the walk goes the same way, so in first person the body blends into
//! that idle within a second while in third person it dances, and the shadow, and the body looking
//! down, stand still (seen in play: the head's and the hands' bones read while dancing in both
//! views, and every reference the walk tested and left out, standing, dancing, on the phone, with
//! binoculars and swimming). Left out everywhere, first person plays the third-person set on
//! foot, its fidgets with it, whose hands come up in front of the eye.
//!
//! So the walk's test of a reference (the call at +0x31c8390) goes to [`taken`]: the title's test,
//! with the word's first-person bit left out while a context gives the eye no offset ([`super::eye`]
//! tells, dancing at a radio for one), as the eye leaves out that context's offset. A reference
//! held by first person alone is then not taken, one held by anything else is taken or not as in
//! third person; groups, every other use of the word, and every other context are the title's.
//! Only the eye's push finds that context, so without the eye's patch this one is not made.
//!
//! Before anything is written: the walk's dispatch of a node by its type, the type's entry in
//! its table, the reference's case to its end, and the test.

use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use super::{DetourError, Patched, failed, fnv};

/// The walk's call of the test for a reference (image offset) and its bytes.
pub(super) const SITE: usize = 0x31c_8390;
const CALL: [u8; 5] = [0xe8, 0x3b, 0x61, 0xca, 0x01];
/// The test: (the selector's word, the node's mask) taken.
const TEST: usize = 0x4e6_e4d0;
type Test = unsafe extern "win64" fn(u32, u32) -> u8;

/// The first-person bit of the word.
const FIRST_PERSON: u32 = 0x20;

/// The image's base, set before the call is patched.
static BASE: OnceLock<usize> = OnceLock::new();
/// How many references left out are logged.
const LOGGED: u64 = 4;
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// The word a reference is tested against: the selector's, without the first-person bit in a
/// context that gives the eye no offset.
fn tested(word: u32, no_offset: bool) -> u32 {
    if no_offset {
        word & !FIRST_PERSON
    } else {
        word
    }
}

/// The walk's test of a reference.
unsafe extern "win64" fn taken(word: u32, mask: u32) -> u8 {
    let Some(&base) = BASE.get() else {
        return 0;
    };
    // SAFETY: the title's test, a function of its two arguments.
    let test = unsafe { std::mem::transmute::<usize, Test>(base + TEST) };
    let no_offset = word & mask & FIRST_PERSON != 0 && super::eye::no_offset_context();
    let kept = unsafe { test(tested(word, no_offset), mask) };
    // SAFETY: as above.
    if kept == 0 && unsafe { test(word, mask) } != 0 && LEFT_OUT.fetch_add(1, Relaxed) < LOGGED {
        tracing::info!(mask = %format_args!("{mask:#x}"), "first person: a first-person variant of a clip left out");
    }
    kept
}

/// # Safety
/// As [`super::apply_asked`].
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (0x31c_81a1, 0x46, 0x3e12_33c5_a783_0165), // the walk's dispatch by a node's type
        (0x675_6318, 0x4, 0x62c1_0b1b_2d5f_aa36),  // type 2's entry: the reference
        (0x31c_8368, 0x80, 0xe424_d1da_8da9_4ec1), // the reference's case, the call to its end
        (TEST, 0xf, 0x55ea_3f0f_8e2a_ead1),        // the test
    ];
    for (at, len, hash) in regions {
        if at + len > size {
            return Ok(Patched::Failed("outside the image"));
        }
        // SAFETY: inside the mapped image (checked above).
        if fnv(unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }) != hash {
            return Ok(Patched::Differs);
        }
    }
    BASE.get_or_init(|| base);
    // SAFETY: the direct call, inside the case's checked bytes (no branch enters it); `taken` has
    // the test's arguments and result; nothing runs yet.
    match unsafe { pengvin_loader::detour::call_site(base + SITE, &CALL, taken as *const () as usize) } {
        Ok(()) => Ok(Patched::Done),
        Err(error) => failed(error),
    }
}

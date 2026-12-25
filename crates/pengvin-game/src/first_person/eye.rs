//! The eye stays in front of the head in first person where a context of the title's gives it no
//! offset: dancing at a radio, for one.
//!
//! What the title does (retail build, image offsets): its first-person camera (vtable +0x65b5f10,
//! made by +0x41fa9c0; updated only in first person) puts the eye at an offset from the point near
//! the head that it follows. An object of the camera's at `+0xae0` (vtable +0x65b8c60, made by
//! +0x58596f0) gives that offset in the camera's frame (+0x4a8c10: x, y ahead, z up), each axis a
//! value node's (base + add) x weight. The bases of y and z (the nodes `+0x3e0` and `+0x28`) are
//! bound (the binding at the node's `+0x18 + 0x48`: the camera's `+0xf20` and `+0xb68`, vtable
//! +0x66e1a50) to the top of a stack of layers, 0 with none. The rules of the camera's contexts
//! push them: a rule's entry (+0x1545de0) calls +0x1545e20, the binding's push, with the binding,
//! a descriptor of the rule's (vtable +0x6641410, its value `+0x18`) and the entry.
//!
//! The rules of the camera's contexts are of one class (vtable +0x65bb790): each has its
//! descriptors of x, y and z at `+0xb0`, `+0x90` and `+0xd0`, pushed by +0x427f1f0, and its
//! definition at `+0x48`, from which its update (+0x427e020) sets their values. On foot one rule
//! gives y 0.05 and z 0.149, which follow the camera's pitch: about 0 and 0.05 looking ahead, 0.05
//! and 0.19 looking straight down, where the eye then sits some 0.18 m ahead of the point it
//! follows and the body below is in view. A rule pushes its descriptors once, as the camera becomes
//! its target; the first time the camera is made, before the rule ever updated them, so both are 0
//! then. Dancing at the radio switches on a context whose rule's definition has the flag at `+0xb8`
//! set, with which the update gives all three 0 (+0x427e502): pushed on top, the eye sits at the
//! point it follows, inside the neck with the head hidden. Looking down shows the inside of the
//! shirt's collar (seen in play, the bindings' layers and values read from the title's memory while
//! dancing and not).
//!
//! Seated in a vehicle, its context's rule has the flag too, and there the 0 is the eye the title
//! means: the point it follows is already where a driver's eyes are. Each vehicle has a
//! definition of its own; a definition is named by the hash at its `+0x8` (the same the rule's
//! entry carries at `+0x38`): the dance's `0xc308c4bc`, a pickup's `0xb9e38cba`, the '85
//! Emperor's `0x0bfb26bf`, the on-foot one's `0x0558170a` (read from the definitions of the rules
//! that pushed in each, in play). Left out in a car, the on-foot offset stayed on top: the eye sat
//! 0.05 m higher looking ahead, and more looking down, with the roof across the top of the view
//! and the wheel out of it.
//!
//! So that call (+0x1545e04) goes to [`push`]: the push as the title makes it, unless the binding
//! is the base of the first-person camera's y or z, the descriptor's value is 0 and the descriptor
//! is a rule's whose definition is the dance's, with that flag. The layer below stays on top, and
//! the eye keeps its offset on foot, pitch and all. A rule without the flag is pushed even at 0, as
//! the on-foot one is at its first push: it gets its values at its next update, where one left out
//! would be gone until the view next came back to first person. The title's other entries, a
//! vehicle's among them, for these bindings and every other, are pushed as before; a layer is
//! dropped by its binding once its entries are gone (+0x4f58e40), so one never pushed leaves
//! nothing behind.
//!
//! The rule left out is kept for [`super::body`], whose body plays what it plays in third person
//! while that rule is the camera's: a push onto the two bases from any other rule ends it, and so
//! does the rule's state (`+0x30`), 0 while the rule updates (+0x427df60) and 1, then 2, once its
//! context ends (+0x427de80), the dance stopped. The rule kept is only an address: each time it is
//! asked, it must still be a rule of the dance's definition, with the flag, as well as in state 0,
//! for a rule of another context made at the same address once the dance's is gone is no dance.
//!
//! Before anything is written: the entry's function to its end, the push it calls, and where the
//! camera's constructor, its object's and their nodes' put the vtable, the object, the nodes and
//! the bindings, the offset's reads of the two bases, and where the on-foot rule's push finds its
//! descriptors, the rule's update from where it reads its definition to where it sets the
//! values, and where the rule's state is read and set.

use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};

use super::{DetourError, Patched, failed, fnv};

/// The entry's call of the binding's push (image offset) and its bytes.
pub(super) const SITE: usize = 0x154_5e04;
const CALL: [u8; 5] = [0xe8, 0x17, 0x00, 0x00, 0x00];
/// The binding's push: (binding, descriptor, entry), through the binding's vtable.
const PUSH: usize = 0x154_5e20;
type Push = unsafe extern "win64" fn(usize, usize, usize);

/// The first-person camera's vtable, and where its bindings of the eye's y and z bases are.
const CAMERA: usize = 0x65b_5f10;
const BASES: [usize; 2] = [0xf20, 0xb68];
/// The rules' descriptor of a value: its vtable, and the value's field (an `f32`).
const DESCRIPTOR: usize = 0x664_1410;
const VALUE: usize = 0x18;
/// The rules' class (vtable), where a rule keeps its descriptors of a value and its definition,
/// the definition's flag (a byte) with which the rule's update gives every value 0, and its name.
const RULE_CLASS: usize = 0x65b_b790;
const RULE_VALUES: [usize; 3] = [0x90, 0xb0, 0xd0];
const RULE_DEFINITION: usize = 0x48;
const NO_OFFSET: usize = 0xb8;
const NAME: usize = 0x8;
/// The name of the definition of dancing at a radio.
const DANCE: u32 = 0xc308_c4bc;
/// A rule's state (a `u32`): 0 while its context is the camera's, then leaving and left.
const RULE_STATE: usize = 0x30;

/// The image's base, set before the call is patched.
static BASE: OnceLock<usize> = OnceLock::new();
/// How many pushes left out are logged.
const LOGGED: u64 = 4;
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// The rule whose push was left out, while no other rule pushed onto the eye bases since (0: none).
static NO_OFFSET_RULE: AtomicUsize = AtomicUsize::new(0);

/// What a push is to the eye.
#[derive(Debug, PartialEq)]
enum EyePush {
    /// Onto another binding than the first-person camera's eye bases.
    Other,
    /// Onto them, from any rule but the dance's at 0: a vehicle's 0 among them.
    Offset,
    /// Onto them, left out: a 0 of the dance's rule at this address, which gives no offset.
    NoOffset(usize),
}

/// What a push of `descriptor` onto `binding` is to the eye.
/// `read` reads a qword of the title's memory (none: unreadable); `base` is the image's.
fn eye_push(
    binding: usize,
    descriptor: usize,
    base: usize,
    read: impl Fn(usize) -> Option<u64>,
) -> EyePush {
    let camera = (base + CAMERA) as u64;
    let eye = BASES
        .iter()
        .any(|&at| binding.checked_sub(at).and_then(&read) == Some(camera));
    if !eye {
        return EyePush::Other;
    }
    let rule = RULE_VALUES
        .iter()
        .find_map(|&at| descriptor.checked_sub(at).filter(|&rule| dance(rule, base, &read)));
    let zero = read(descriptor) == Some((base + DESCRIPTOR) as u64)
        && descriptor
            .checked_add(VALUE)
            .and_then(&read)
            .is_some_and(|value| f32::from_bits(value as u32) == 0.0);
    match rule {
        Some(rule) if zero => EyePush::NoOffset(rule),
        _ => EyePush::Offset,
    }
}

/// Whether `rule` is a rule of the dance's definition, with the flag that gives every value 0.
fn dance(rule: usize, base: usize, read: impl Fn(usize) -> Option<u64>) -> bool {
    read(rule) == Some((base + RULE_CLASS) as u64)
        && rule
            .checked_add(RULE_DEFINITION)
            .and_then(&read)
            .is_some_and(|definition| {
                let field = |at: usize| (definition as usize).checked_add(at).and_then(&read);
                field(NAME).is_some_and(|name| name as u32 == DANCE)
                    && field(NO_OFFSET).is_some_and(|flags| flags as u8 != 0)
            })
}

/// Whether `rule` is still the dance's rule and its context the camera's.
fn live(rule: usize, base: usize, read: impl Fn(usize) -> Option<u64>) -> bool {
    dance(rule, base, &read)
        && rule
            .checked_add(RULE_STATE)
            .and_then(read)
            .is_some_and(|state| state as u32 == 0)
}

/// Whether the first-person camera's context gives the eye no offset: the rule left out last is
/// still the camera's.
pub(super) fn no_offset_context() -> bool {
    let rule = NO_OFFSET_RULE.load(Relaxed);
    if rule == 0 {
        return false;
    }
    let Some(&base) = BASE.get() else {
        return false;
    };
    if live(rule, base, read) {
        return true;
    }
    if NO_OFFSET_RULE
        .compare_exchange(rule, 0, Relaxed, Relaxed)
        .is_ok()
    {
        tracing::info!("first person: the context without an eye offset ended");
    }
    false
}

fn read(at: usize) -> Option<u64> {
    let mut bytes = [0; 8];
    pengvin_loader::title_read::read(at as u64, &mut bytes).then(|| u64::from_le_bytes(bytes))
}

/// The entry's call of the binding's push.
unsafe extern "win64" fn push(binding: usize, descriptor: usize, entry: usize) {
    let Some(&base) = BASE.get() else {
        return;
    };
    super::look_lift::note(binding, descriptor, entry, base, read);
    match eye_push(binding, descriptor, base, read) {
        EyePush::NoOffset(rule) => {
            if LEFT_OUT.fetch_add(1, Relaxed) < LOGGED {
                tracing::info!(binding = %format_args!("{binding:#x}"), "first person: an eye offset of 0 left out");
            }
            if NO_OFFSET_RULE.swap(rule, Relaxed) == 0 {
                tracing::info!("first person: a context without an eye offset began");
            }
            return;
        }
        EyePush::Offset => {
            if NO_OFFSET_RULE.swap(0, Relaxed) != 0 {
                tracing::info!("first person: a context with an eye offset followed");
            }
        }
        EyePush::Other => {}
    }
    // SAFETY: the title's push, with the arguments of the title's call.
    unsafe { std::mem::transmute::<usize, Push>(base + PUSH)(binding, descriptor, entry) };
}

/// # Safety
/// As [`super::apply_asked`].
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (0x154_5de0, 0x35, 0xa912_a859_c593_96d3), // the entry: the call, then its flag
        (PUSH, 0xa, 0x8d7d_d062_28ac_b839),        // the binding's push, its vtable's
        (0x41f_a9ed, 0x1c, 0x04db_886d_04bc_f571), // the camera's vtable
        (0x41f_aaae, 0x1a, 0xf258_7791_c4e0_4cfc), // its object at +0xae0
        (0x585_9718, 0x76, 0x53ac_fa51_a6b9_da7c), // the object's nodes at +0x28 and +0x3e0
        (0x585_97c0, 0x62, 0x74a8_3a99_0e06_5233), // a node's base at +0x18
        (0x1b4_4790, 0x70, 0x1a0d_183a_d9bb_a89a), // the base's binding at +0x48
        (0x4a_8c10, 0x5c, 0x94a5_c54e_d8ab_5337),  // the offset from the bases
        (0x427_f1f0, 0x101, 0xc1ce_5b40_ba7a_e653), // a rule's push of its descriptors
        (0x427_e18b, 0x3a4, 0x2e57_f94d_9215_a91f), // its update: the definition's flag, the values
        (0x427_df60, 0xb8, 0xa628_910c_affd_13c0), // the update by the rule's state
        (0x427_de80, 0xc, 0x3a85_892c_49fd_8ac1),  // its context's end: the state left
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
    // SAFETY: the direct call, inside the entry's checked bytes (no branch enters it); `push` has
    // the push's arguments and makes the same call; nothing runs yet.
    match unsafe { pengvin_loader::detour::call_site(base + SITE, &CALL, push as *const () as usize) } {
        Ok(()) => Ok(Patched::Done),
        Err(error) => failed(error),
    }
}

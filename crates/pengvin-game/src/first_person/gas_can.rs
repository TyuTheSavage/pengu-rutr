//! The gas can pours in first person as in third: RB pours, RT throws.
//!
//! What the title does (retail build, image offsets): the player's on-foot task asks +0xbc0b90
//! which state comes next, and that goes to the gun state (5) when +0xbc1ed0 says the player aims
//! in first person (a weapon in hand, the title's query of its view +0x527f5c0, none of the ped's
//! flags that keep it out) or when an aim or fire input comes. The on-foot state then asks
//! +0x2026c30 for the same, held for half a second past the last input. The gun state's update
//! asks the view's query itself (the calls at +0x38c4b60 and +0x38c4f0b): in first person it keeps
//! the ped in the gun state for good, where the aim task (337 for the can) starts no pour; in
//! third person it lets the ped go back on foot, and RB's input brings it in again with the pour
//! (tasks 22 and 280). Two of the player's flags that the on-foot task takes as aim or fire held
//! (`+0x1334` and `+0x1332` of its info, set each frame from +0xa6b9d0 and +0xa6bbc0, the calls
//! at +0xa6b984 and +0xa6b992) are set in first person with a weapon in hand, so the switch to
//! first person brings the ped into the gun state at once, without RB, where it stays. So in first
//! person the title shows THROW alone and RB does nothing. And the aim task, once RB has started a
//! pour, ends only out of first person (+0x58d20e0 asks +0x110a0a0, the view's query again, at
//! +0x58d20ec): in first person it never ends, and the ped stays in the gun state past the first
//! pour, THROW alone again. The selected weapon is +0x213c790's answer (the ped's weapon at
//! `+0x90` of its component, its hash at `+0x28`).
//!
//! So both checks, both flags, the gun state's two queries of the view and the aim task's, answer
//! no while the selected weapon is the gas can, the title's answer otherwise: with the can the
//! player goes in and out of the gun state as in third person, where RB pours and RT throws, and
//! the camera stays in first person. Every other weapon, and the binoculars, keep the title's
//! first-person aim.
//!
//! Before anything is written: both checks, the selected weapon's lookup and the five calls.

use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::{Acquire, Relaxed};

use super::{DetourError, Patched, failed, fnv};

/// The next state's check (image offset) and its first instructions: `push r15; push r14;
/// push r12`.
pub(super) const SITE: usize = 0xbc_1ed0;
const HEAD: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
type Check = unsafe extern "win64" fn(usize, u32) -> u8;
/// The held check (image offset) and its first instructions: `push rsi; push rdi; push rbx;
/// sub rsp, 0x30`.
const HELD: usize = 0x202_6c30;
const HELD_HEAD: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30];
type Held = unsafe extern "win64" fn(usize) -> u8;
/// The ped's selected weapon, by hash.
const SELECTED: usize = 0x213_c790;
type Selected = unsafe extern "win64" fn(usize) -> u32;

/// The title's query of the player's view, true in first person (image offset).
const VIEW: usize = 0x527_f5c0;
type View = unsafe extern "win64" fn(usize, u8, u8, u8) -> u8;
/// The gun state's update's calls of that query (image offsets) as the title has them: on entry,
/// and before the held check.
const VIEW_CALLS: [(usize, [u8; 5]); 2] = [
    (0x38c_4b60, [0xe8, 0x5b, 0xaa, 0x9b, 0x01]),
    (0x38c_4f0b, [0xe8, 0xb0, 0xa6, 0x9b, 0x01]),
];

/// The player's flags taken as aim and fire held (image offsets of the functions that set them,
/// of their calls as the title has them); each gets the player's info, whose ped is at `+0x8`.
const FLAGS: [(usize, usize, [u8; 5]); 2] = [
    (0xa6_b9d0, 0xa6_b984, [0xe8, 0x47, 0x00, 0x00, 0x00]),
    (0xa6_bbc0, 0xa6_b992, [0xe8, 0x29, 0x02, 0x00, 0x00]),
];
type Flag = unsafe extern "win64" fn(usize) -> u8;

/// The player's first-person check (image offset), and the aim task's call of it before the task
/// ends (image offset, the call as the title has it); it gets the ped.
const FIRST_PERSON: usize = 0x110_a0a0;
const END_CALL: (usize, [u8; 5]) = (0x58d_20ec, [0xe8, 0xaf, 0x7f, 0x83, 0xfb]);
type FirstPerson = unsafe extern "win64" fn(usize) -> u8;

/// The gas can's weapon hash.
const GAS_CAN: u32 = 0xa2fb_1cae;

/// The image's base, set before the checks are hooked.
static BASE: OnceLock<usize> = OnceLock::new();
/// The checks as the title has them.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static HELD_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TOLD: AtomicUsize = AtomicUsize::new(0);

/// Whether the player aims in first person, given the selected weapon and the title's answer.
fn aims(selected: u32, title: impl FnOnce() -> bool) -> bool {
    selected != GAS_CAN && title()
}

/// The title's answer for `ped` unless it holds the gas can.
fn answer(ped: usize, title: impl FnOnce() -> bool) -> u8 {
    let Some(&base) = BASE.get() else {
        return 0;
    };
    // SAFETY: the title's lookup, a function of the ped it is given; the checks' own argument.
    let selected = unsafe { std::mem::transmute::<usize, Selected>(base + SELECTED)(ped) };
    if selected == GAS_CAN && TOLD.fetch_add(1, Relaxed) == 0 {
        tracing::info!("first person: the gas can held on foot, as in third person");
    }
    u8::from(aims(selected, title))
}

/// The next state's check, for `ped`.
unsafe extern "win64" fn aims_in_first_person(ped: usize, flag: u32) -> u8 {
    let original = ORIGINAL.load(Acquire);
    answer(ped, || {
        // SAFETY: the check as it was, with its arguments.
        let aims = unsafe { std::mem::transmute::<usize, Check>(original)(ped, flag) };
        aims & 1 != 0
    })
}

/// The held check, for `ped`.
unsafe extern "win64" fn keeps_aiming(ped: usize) -> u8 {
    let original = HELD_ORIGINAL.load(Acquire);
    // SAFETY: the check as it was, with its argument.
    answer(
        ped,
        || unsafe { std::mem::transmute::<usize, Held>(original)(ped) } != 0,
    )
}

/// The view's query in the gun state's update, for `ped`.
unsafe extern "win64" fn first_person_in_the_gun_state(ped: usize, a: u8, b: u8, c: u8) -> u8 {
    let Some(&base) = BASE.get() else {
        return 0;
    };
    answer(ped, || {
        // SAFETY: the query as it was, with its arguments.
        let first = unsafe { std::mem::transmute::<usize, View>(base + VIEW)(ped, a, b, c) };
        first != 0
    })
}

/// One of the player's flags, for the player's `info`.
unsafe fn flag_held(index: usize, info: usize) -> u8 {
    let Some(&base) = BASE.get() else {
        return 0;
    };
    // SAFETY: the info the title passes; its ped's address, tagged in its low bits.
    let ped = unsafe { std::ptr::read((info + 8) as *const usize) } & !0xf;
    answer(ped, || {
        // SAFETY: the function as it was, with its argument.
        let held = unsafe { std::mem::transmute::<usize, Flag>(base + FLAGS[index].0)(info) };
        held != 0
    })
}

/// The flag taken as aim held.
unsafe extern "win64" fn aim_held(info: usize) -> u8 {
    // SAFETY: the title's call.
    unsafe { flag_held(0, info) }
}

/// The flag taken as fire held.
unsafe extern "win64" fn fire_held(info: usize) -> u8 {
    // SAFETY: the title's call.
    unsafe { flag_held(1, info) }
}

/// The first-person check before the aim task ends, for `ped`.
unsafe extern "win64" fn first_person_keeps_the_aim(ped: usize) -> u8 {
    let Some(&base) = BASE.get() else {
        return 0;
    };
    answer(ped, || {
        // SAFETY: the check as it was, with its argument.
        let first = unsafe { std::mem::transmute::<usize, FirstPerson>(base + FIRST_PERSON)(ped) };
        first != 0
    })
}

/// # Safety
/// As [`super::apply_asked`].
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (SITE, 0x139, 0x0b9b_a587_717b_6778), // the next state's check
        (HELD, 0x85, 0x85dc_9b90_7e14_6154),  // the held check
        (SELECTED, 0x35, 0xc318_8db4_eb9b_b9ad), // the selected weapon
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
    let calls = VIEW_CALLS
        .iter()
        .copied()
        .chain(FLAGS.iter().map(|&(_, at, call)| (at, call)))
        .chain([END_CALL]);
    for (at, call) in calls.clone() {
        if at + call.len() > size {
            return Ok(Patched::Failed("outside the image"));
        }
        // SAFETY: inside the mapped image (checked above).
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, call.len()) } != call {
            return Ok(Patched::Differs);
        }
    }
    BASE.get_or_init(|| base);
    let hooks = [
        (
            SITE,
            &HEAD[..],
            aims_in_first_person as *const () as usize,
            &ORIGINAL,
        ),
        (
            HELD,
            &HELD_HEAD[..],
            keeps_aiming as *const () as usize,
            &HELD_ORIGINAL,
        ),
    ];
    for (at, head, hook, original) in hooks {
        // SAFETY: a checked head, whole instructions with no relative operand that no branch of
        // its check enters; the hook has the check's signature; nothing runs yet.
        if let Err(error) = unsafe { pengvin_loader::detour::detour(base + at, head, &[], hook, original) } {
            return failed(error);
        }
    }
    let hooks = [
        first_person_in_the_gun_state as *const () as usize,
        first_person_in_the_gun_state as *const () as usize,
        aim_held as *const () as usize,
        fire_held as *const () as usize,
        first_person_keeps_the_aim as *const () as usize,
    ];
    for ((at, call), hook) in calls.zip(hooks) {
        // SAFETY: a checked call; the hook has its callee's signature.
        if let Err(error) = unsafe { pengvin_loader::detour::call_site(base + at, &call, hook) } {
            return failed(error);
        }
    }
    Ok(Patched::Done)
}

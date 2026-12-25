//! The pause menu's own "Exit Game" row, ported from `larp-more-better`'s `native_pause` and
//! `scriptevents`.
//!
//! The title builds an Exit row in its pause menu but shows it only on platforms where its
//! comparison in the pause provider's open callback (`+0x235_6CC2`, `mov edx, r14d` before the
//! row's visibility setter) holds, which it never does here. Rewriting that argument to
//! `mov dl, 1; nop` shows the row; the call, its notification and every other row stay as they
//! are. Choosing it sends the script event `EXIT_GAME` (`0xF352_993A`, `joaat("EXIT_GAME")`)
//! through the title's script event dispatcher, whose entry (`+0x27D_D320`) sits in a pointer
//! slot (`+0x62F_1010`). That slot is pointed at [`entered`], which hands `EXIT_GAME` to PengVIn's
//! clean shutdown (the one the window's close button takes) and every other event to the title.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const EXIT_GAME: u32 = 0xF352_993A;

/// The pointer slot the title calls its script event dispatcher through, and that dispatcher.
const EVENT_SLOT: usize = 0x062F_1010;
const ENTER: usize = 0x027D_D320;
/// `push rsi; push rdi; sub rsp, 0x38; lea rdi, [rsp+0x20]`.
const ENTER_PROLOGUE: [u8; 11] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8D, 0x7C, 0x24, 0x20];
/// Where the event's hash is in the state the dispatcher gets.
const HASH_AT: usize = 0x20;

/// The open callback's visibility argument for the Exit row and its call to the row's setter.
const EXIT_ARGUMENT: usize = 0x0235_6CC2;
const EXIT_CALL: [u8; 8] = [0x44, 0x89, 0xF2, 0xE8, 0xB6, 0x66, 0x05, 0x00];
/// `mov dl, 1; nop`, the same call.
const ALWAYS_SHOW_EXIT: [u8; 8] = [0xB2, 0x01, 0x90, 0xE8, 0xB6, 0x66, 0x05, 0x00];
/// The setter it calls: `add rcx, 12; mov r8d, joaat("pause_menu"); jmp` the stock notifying
/// bool setter.
const EXIT_SETTER: usize = 0x023A_D380;
const EXIT_SETTER_BYTES: [u8; 15] = [
    0x48, 0x83, 0xC1, 0x0C, 0x41, 0xB8, 0xD2, 0x6A, 0xC4, 0x01, 0xE9, 0xB1, 0xFE, 0xFF, 0xFF,
];

type Enter = extern "win64" fn(*mut u8);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static ON_EXIT: OnceLock<fn()> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Placed,
    Differs(&'static str),
    Failed(&'static str),
}

/// Whether the event is the one PengVIn takes; `on_exit` runs for it.
fn received(hash: u32, on_exit: impl FnOnce()) -> bool {
    if hash != EXIT_GAME {
        return false;
    }
    tracing::info!("pause menu: Exit Game chosen; ending the title as its window's close button does");
    on_exit();
    true
}

extern "win64" fn entered(state: *mut u8) {
    // SAFETY: the dispatcher's argument is the title's live script event state.
    let hash = unsafe { state.add(HASH_AT).cast::<u32>().read_unaligned() };
    if received(hash, || {
        if let Some(on_exit) = ON_EXIT.get() {
            on_exit();
        }
    }) {
        return;
    }
    // SAFETY: the function the slot held, published before the slot was written.
    let original = unsafe { std::mem::transmute::<usize, Enter>(ORIGINAL.load(Ordering::Acquire)) };
    original(state);
}

/// # Safety
/// `base..base + size` is mapped.
unsafe fn holds(base: usize, size: usize, rva: usize, expected: &[u8]) -> bool {
    rva.checked_add(expected.len()).is_some_and(|end| end <= size)
        // SAFETY: inside the mapped image (checked first).
        && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) } == expected
}

/// Shows the title's Exit row and hands its `EXIT_GAME` to `on_exit`: everything compared
/// first (the slot's pointer, the dispatcher's prologue, the argument, its call and the setter),
/// nothing written unless all of it is the retail code. `show_row` false keeps the row hidden
/// (PengVIn's own pause menu adds one) and only takes the event.
///
/// # Safety
/// The retail image is mapped and relocated at `base` for `size` bytes, stays mapped, and no
/// title thread runs.
pub unsafe fn install(base: usize, size: usize, show_row: bool, on_exit: fn()) -> Outcome {
    if EVENT_SLOT.checked_add(8).is_none_or(|end| end > size) {
        return Outcome::Differs("the dispatch slot is outside the image");
    }
    // SAFETY: inside the image (checked above).
    let slot = unsafe { ((base + EVENT_SLOT) as *const usize).read_unaligned() };
    if slot != base + ENTER {
        return Outcome::Differs("the dispatch slot does not hold the script event dispatcher");
    }
    // SAFETY: the caller's promise.
    unsafe {
        if !holds(base, size, ENTER, &ENTER_PROLOGUE) {
            return Outcome::Differs("the script event dispatcher");
        }
        if show_row && !(holds(base, size, EXIT_ARGUMENT, &EXIT_CALL) && holds(base, size, EXIT_SETTER, &EXIT_SETTER_BYTES)) {
            return Outcome::Differs("the Exit row's visibility binding");
        }
    }
    if ON_EXIT.set(on_exit).is_err() {
        return Outcome::Failed("installed twice");
    }
    ORIGINAL.store(slot, Ordering::Release);
    let hook = entered as *const () as usize;
    // SAFETY: the slot compared above, in the image's read-only data; nothing calls through it yet.
    let written = unsafe {
        pengvin_linux::mem::patch(base + EVENT_SLOT, 8, |bytes| bytes.copy_from_slice(&hook.to_le_bytes()))
    };
    if written.is_err() {
        return Outcome::Failed("the dispatch slot could not be written");
    }
    if show_row {
        // SAFETY: the argument and its call compared above; nothing runs the title yet.
        let shown = unsafe { pengvin_loader::detour::patch(base + EXIT_ARGUMENT, &EXIT_CALL, &ALWAYS_SHOW_EXIT) };
        if shown.is_err() {
            return Outcome::Failed("the Exit row's visibility could not be written");
        }
    }
    Outcome::Placed
}

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{ActionTable, base, now_ms};

const MARK: usize = 0x41c_6a70;
const MARK_AND_PADDING: [u8; 16] = [
    0x80, 0x89, 0x58, 0x01, 0, 0, 0x04, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
];
const HOLD_MS: u64 = 250;

type Mark = unsafe extern "win64" fn(usize);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static ASKED_MS: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];

fn index_of(action: usize) -> Option<usize> {
    ActionTable::read(base()).index(action).filter(|&i| i < ASKED_MS.len())
}

fn held(now: u64, asked: u64) -> bool {
    asked != 0 && now.saturating_sub(asked) <= HOLD_MS
}

unsafe extern "win64" fn mark(action: usize) {
    if let Some(index) = index_of(action) {
        ASKED_MS[index].store(now_ms(), Ordering::Relaxed);
    }
    let original = ORIGINAL.load(Ordering::Relaxed);
    // SAFETY: the trampoline is the title's own function, with the caller's argument.
    unsafe { std::mem::transmute::<usize, Mark>(original)(action) }
}

pub(super) fn now(action: usize) -> bool {
    index_of(action).is_some_and(|index| held(now_ms(), ASKED_MS[index].load(Ordering::Relaxed)))
}

/// # Safety
/// Before any title thread runs; `base` is the mapped image.
pub(super) unsafe fn install(base: usize) {
    // SAFETY: per the caller.
    let placed = unsafe { crate::hooks::trampoline(base + MARK, &MARK_AND_PADDING, mark as Mark as usize) };
    match placed {
        Some(original) => ORIGINAL.store(original, Ordering::Relaxed),
        None => tracing::warn!(target: "keyboard_events", "the exclusive mark is not the expected code (another build?); an `exclusive` condition never holds"),
    }
}

//! ABI v1.6 `keyboard`: what the player's layout types for a key, a key's scan code, and the
//! title window's state.

use pengvin_mod::input::{MOD_ALT, MOD_CTRL, MOD_SHIFT};
use pengvin_mod::keyboard::{KeyboardApi, WINDOW_FOCUSED, WINDOW_VISIBLE};

pub(super) fn api(ctx: usize) -> KeyboardApi {
    KeyboardApi { ctx, key_text: key_text_ffi, scan_code: scan_code_ffi, window_state: window_state_ffi }
}

/// `MapVirtualKey(vk, MAPVK_VK_TO_VSC_EX)`: the title's own scan codes, plus the left key's for
/// the either-side Shift, Ctrl and Alt keys, as Windows answers for them.
pub(crate) fn scan_code(vk: u8) -> u32 {
    match vk {
        0x10 => 0x2A,
        0x11 => 0x1D,
        0x12 => 0x38,
        _ => pengvin_win32::keys::scan_code(vk),
    }
}

/// `WINDOW_*` from whether the window has focus and is shown. Neither display server tells
/// PengVIn when the window is covered, so occlusion is never known.
pub(crate) fn window_state(focused: bool, shown: bool) -> u32 {
    (if focused { WINDOW_FOCUSED } else { 0 }) | if shown { WINDOW_VISIBLE } else { 0 }
}

/// Copies `text` into `out` (at most `cap` bytes) and answers its full length.
///
/// # Safety
/// `out` is null or writable for `cap` bytes.
unsafe fn copy_text(text: &str, out: *mut u8, cap: usize) -> usize {
    if cap > 0 {
        if out.is_null() {
            return 0;
        }
        let n = text.len().min(cap);
        // SAFETY: the caller's contract; `n <= cap`.
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, n) };
    }
    text.len()
}

unsafe extern "C" fn key_text_ffi(_ctx: usize, vk: u8, modifiers: u8, out: *mut u8, cap: usize) -> usize {
    let text = pengvin_win32::window::key_text_with(
        vk,
        modifiers & MOD_SHIFT != 0,
        modifiers & MOD_CTRL != 0,
        modifiers & MOD_ALT != 0,
    );
    // SAFETY: the mod lends `cap` writable bytes at `out`.
    unsafe { copy_text(&text, out, cap) }
}

unsafe extern "C" fn scan_code_ffi(_ctx: usize, vk: u8) -> u32 {
    scan_code(vk)
}

unsafe extern "C" fn window_state_ffi(_ctx: usize) -> u32 {
    window_state(super::input::state().window_focused(), pengvin_win32::window::title_shown())
}

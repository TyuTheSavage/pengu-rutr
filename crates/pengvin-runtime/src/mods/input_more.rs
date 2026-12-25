//! ABI v1.6 `input_more`: mouse buttons, pad buttons the title never sees, the pointer over the
//! whole window, and rumble. `ctx` is the mod's pinned [`input::Client`].

use std::time::{Duration, Instant};

use pengvin_mod::input::{InputMoreApi, PointerView};

use super::input::{self, Client};

/// # Safety
/// `client` must stay pinned and outlive every copy of the returned table.
pub(super) unsafe fn api(client: &Client) -> InputMoreApi {
    InputMoreApi {
        ctx: std::ptr::from_ref(client) as usize,
        mouse_buttons: mouse_buttons_ffi,
        pad_extras: pad_extras_ffi,
        pointer_view: pointer_view_ffi,
        rumble: rumble_ffi,
    }
}

// SAFETY: `ctx` is a live pinned `Client` address when non-zero.
unsafe fn client<'a>(ctx: usize) -> Option<&'a Client> {
    (ctx != 0).then(|| unsafe { &*(ctx as *const Client) })
}

unsafe extern "C" fn mouse_buttons_ffi(_ctx: usize) -> u32 {
    u32::from(input::state().mouse_buttons())
}

unsafe extern "C" fn pad_extras_ffi(_ctx: usize, slot: u32) -> u32 {
    input::state().pad_extras(slot as usize)
}

unsafe extern "C" fn pointer_view_ffi(_ctx: usize, out: *mut PointerView) -> bool {
    if out.is_null() || !out.is_aligned() {
        return false;
    }
    // SAFETY: checked non-null and aligned; the caller lends at least its `size` field.
    let size = unsafe { (&raw const (*out).size).read() };
    if size < PointerView::SIZE_V1_6 {
        return false;
    }
    let Some(view) = input::state().pointer_view() else {
        return false;
    };
    // SAFETY: checked non-null and aligned; `size` covers the whole v1.6 struct.
    unsafe {
        out.write(PointerView { size, flags: view.flags, x: view.x, y: view.y, picture: view.picture });
    }
    true
}

unsafe extern "C" fn rumble_ffi(ctx: usize, slot: u32, low: u16, high: u16, duration_ms: u32) -> bool {
    // SAFETY: the host passes the mod's pinned `Client` as `ctx`.
    let Some(client) = (unsafe { client(ctx) }) else {
        return false;
    };
    if client.is_closed() {
        return false;
    }
    client.state().rumble(
        client.owner_id(),
        slot as usize,
        (low, high),
        Duration::from_millis(u64::from(duration_ms)),
        Instant::now(),
    )
}

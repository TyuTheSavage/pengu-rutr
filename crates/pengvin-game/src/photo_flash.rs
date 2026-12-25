//! The phone camera's photo is copied once its shutter flash has faded, at any frame rate.
//!
//! R2 lays a white flash over the camera's image (+0x28ed280, drawn from the render pass at
//! +0x17bd7f0 with the flash's colour at +0x10fe0 of that pass's state, its alpha at +0x10fec).
//! The flash's alpha starts at 0.5 and fades in time, over about 200 ms. The photo is copied from
//! that same image by +0x28c04d0, called right after the flash is drawn, once the photo's state
//! (+0x78d545c) reaches 2: a count of frames from the press, not of time (about 8). At 30 fps
//! the flash is gone by then; at 50 fps its alpha is still near 0.13 and every photo keeps a
//! white veil (its blacks near 33 of 255).
//!
//! The call to the copy now waits while the alpha this frame drew is above [`FADED`]. The state
//! stays at 2 meanwhile (only the copy moves it on, through +0x2627820), so the copy runs on the
//! first frame the flash is gone, as on the console. A frame with no photo asked calls the copy
//! only to step the encoder's own frame waits (+0x2627890), which a few frames later loses
//! nothing. Past [`MOST_FRAMES`] held in a row the copy runs anyway.

use std::sync::atomic::AtomicU32;

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches, write};

/// In +0x17bd7f0, the load of the flash colour (RGBA f32, alpha at `+0x10fec`) from `rdi`.
const FLASH_LOAD: Site = Site {
    at: 0x17c1aa2,
    what: "the shutter flash's colour load",
    bytes: &[0xc5, 0xf8, 0x28, 0x87, 0xe0, 0x0f, 0x01, 0x00], // vmovaps xmm0, [rdi + 0x10fe0]
};
/// In +0x17bd7f0 (its pass state in rdi from its start), the call of the photo's copy.
const COPY_CALL: Site = Site {
    at: 0x17c1b25,
    what: "the phone photo's copy, right after the shutter flash",
    bytes: &[0xe8, 0xa6, 0xe9, 0x0f, 0x01], // call +0x28c04d0
};
const COPY: usize = 0x28c04d0;
/// The flash's alpha in the pass state, as +0x17c1aa2 hands it to the flash's draw.
const FLASH_ALPHA: i32 = 0x10fec;
/// 0.004 (about one level of 255).
const FADED: f32 = 0.004;
const MOST_FRAMES: u32 = 45;

static HELD_FRAMES: AtomicU32 = AtomicU32::new(0);

fn stub(target: usize, at: usize, held: *mut u32) -> Option<Vec<u8>> {
    let held = held as usize as u64;
    let mut code = Vec::with_capacity(64);
    code.extend([0x8b, 0x87]); // mov eax, [rdi + FLASH_ALPHA]
    code.extend(FLASH_ALPHA.to_le_bytes());
    code.push(0x3d); // cmp eax, FADED (an alpha of 0 or more compares as its bits)
    code.extend(FADED.to_bits().to_le_bytes());
    code.extend([0x7e, 0x15]); // jle faded
    code.extend([0x48, 0xb8]); // mov rax, &HELD_FRAMES
    code.extend(held.to_le_bytes());
    code.extend([0xff, 0x00]); // inc dword [rax]
    code.extend([0x81, 0x38]); // cmp dword [rax], MOST_FRAMES
    code.extend(MOST_FRAMES.to_le_bytes());
    code.extend([0x73, 0x01]); // jae faded
    code.push(0xc3); // ret: the copy waits
    // faded:
    code.extend([0x48, 0xb8]); // mov rax, &HELD_FRAMES
    code.extend(held.to_le_bytes());
    code.extend([0xc7, 0x00, 0, 0, 0, 0]); // mov dword [rax], 0
    let jump = pengvin_loader::near::jump(at + code.len(), target)?;
    code.extend(jump);
    Some(code)
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
pub unsafe fn apply(base: usize, size: usize) {
    for site in [&FLASH_LOAD, &COPY_CALL] {
        // SAFETY: the caller's promise.
        let found = unsafe { matches(base, size, site) };
        if found != Patched::Done {
            tracing::warn!(
                site = format_args!("{:#x}", site.at),
                what = site.what,
                ?found,
                "photo flash: the copy does not wait for it, the title's bytes there are not the ones expected (another build?)"
            );
            return;
        }
    }
    let at = base + COPY_CALL.at;
    // Within reach of both the call and the copy the stub jumps on to.
    let reach = at..base + COPY + 5;
    let Some(mut call) =
        pengvin_loader::near::emit_near_stub_reaching("photo flash", at, reach, |stub_at| {
            stub(base + COPY, stub_at, HELD_FRAMES.as_ptr())
        })
    else {
        tracing::warn!(
            "photo flash: the copy does not wait for it, no memory for its stub within reach"
        );
        return;
    };
    call[0] = 0xe8;
    // SAFETY: the caller's promise; the bytes were compared above.
    let done = unsafe { write(base, size, &COPY_CALL, &call) };
    tracing::info!(
        site = format_args!("{:#x}", COPY_CALL.at),
        ?done,
        "photo flash: the phone photo is copied once the shutter flash has faded"
    );
}

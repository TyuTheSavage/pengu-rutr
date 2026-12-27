//! The saved HDR calibration at launch.
//!
//! The title loads the saved profile on a thread of its own while its main thread runs the renderer's init. The
//! renderer takes the HDR calibration only from its settings listener, as a change, so a profile that applies
//! before that listener is registered (logged once: 11 ms before stage 2 returned) leaves the calibration at the
//! renderer's defaults until the player changes it in the menu. The title assumes the other order; this makes it
//! hold: until stage 2 has returned, the manager's pending apply leaves its block pending (`hk_update` keeps the
//! flag up), and the first update after applies it as the title applies any change.
//!
//! Installed only for a run with HDR on: a held block holds every setting in it, and without HDR there is no
//! calibration to lose.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use pengvin_loader::detour::DetourError;

/// The manager's update(manager). It first runs the manager's queued tasks (the saved profile's load is one: it hands
/// the profile to the manager's set, which raises the pending flag), then, with the flag up, calls the pending apply
/// and clears the flag. Called by the frame's job graph behind the manager's `needs_update`, and while the world
/// loads straight from the loading loop, with no `needs_update` asked.
const FN_UPDATE_RVA: usize = 0xcab420;
/// The pending apply(manager), the update's only call to it: applies the pending block (copies it in, tells the
/// settings listeners), unless a restart is pending.
const FN_PENDING_APPLY_RVA: usize = 0x2246720;
/// The renderer's staged init(stage). Stage 2, as the world starts loading, registers the HDR calibration's settings
/// listener; the init reads the current gamma, but takes the calibration only from that listener, as a change.
const FN_RENDER_INIT_RVA: usize = 0x1e777e0;
const FN_CALIBRATION_RVA: usize = 0x25f3140;
const RENDER_INIT_LISTENERS_STAGE: u32 = 2;
/// The manager's pending flag, its pending block, and the HDR calibration in a block (logged when the profile is
/// held and applied).
const OFF_PENDING_FLAG: usize = 0x2488;
const OFF_PENDING_BLOCK: usize = 0xF40;
const OFF_HDR_CALIBRATION: usize = 0x484;
/// How long a pending block is held for stage 2 at most, from the first time it was held: should a run never reach
/// stage 2, settings still apply.
const HOLD_LIMIT: Duration = Duration::from_secs(20);

const SETTINGS_BYTES: usize = 0x6f8;
static DISPLAY_PEAK: OnceLock<u32> = OnceLock::new();
static ORIG_CALIBRATION: AtomicUsize = AtomicUsize::new(0);

pub fn set_peak(nits: u32) {
    let _ = DISPLAY_PEAK.set(nits);
}

unsafe extern "win64" fn hk_calibration(previous: usize, current: usize) {
    let apply: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(ORIG_CALIBRATION.load(Ordering::Acquire)) };
    let Some(&peak) = DISPLAY_PEAK.get() else {
        return apply(previous, current);
    };
    let saved = unsafe { ((current + OFF_HDR_CALIBRATION) as *const u32).read_unaligned() };
    if saved <= peak {
        return apply(previous, current);
    }
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!(saved, peak, "HDR calibration: limiting the renderer to the display peak"));
    let mut block = std::mem::MaybeUninit::<[u32; SETTINGS_BYTES / 4]>::uninit();
    unsafe {
        let copy = block.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(current as *const u8, copy, SETTINGS_BYTES);
        copy.add(OFF_HDR_CALIBRATION).cast::<u32>().write(peak);
        apply(previous, copy as usize);
    }
}

static ORIG_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PENDING_APPLY: AtomicUsize = AtomicUsize::new(0);
static ORIG_RENDER_INIT: AtomicUsize = AtomicUsize::new(0);
/// Renderer init stage 2 has returned: every listener it registers is in the manager's list.
static LISTENERS_READY: AtomicBool = AtomicBool::new(false);
/// When a pending block was first held back.
static HELD_SINCE: OnceLock<Instant> = OnceLock::new();
/// The pending apply held its block back in the update now running: the update re-raises the flag it cleared.
static HELD_NOW: AtomicBool = AtomicBool::new(false);
/// A held block has been applied (logged once).
static HELD_APPLIED: AtomicBool = AtomicBool::new(false);

/// A pending block is held back until the renderer's init registers its listeners. Its flag drops for a moment
/// inside each update, so whoever would set the manager's block on a lowered flag asks this too: a set then would
/// put the current block over the held profile.
pub fn holding() -> bool {
    HELD_SINCE.get().is_some() && !LISTENERS_READY.load(Ordering::Acquire)
}

fn pending_hdr(manager: usize) -> u32 {
    // SAFETY: `manager` is the title's SettingsManager, whose pending block holds the field.
    unsafe { ((manager + OFF_PENDING_BLOCK + OFF_HDR_CALIBRATION) as *const u32).read_unaligned() }
}

unsafe extern "win64" fn hk_pending_apply(manager: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_PENDING_APPLY.load(Ordering::Acquire)) };
    if manager <= 0x10000 {
        return orig(manager);
    }
    if LISTENERS_READY.load(Ordering::Acquire) {
        if HELD_SINCE.get().is_some() && !HELD_APPLIED.swap(true, Ordering::AcqRel) {
            tracing::info!(
                hdr_calibration = pending_hdr(manager),
                "HDR calibration: the held settings apply now, the listeners registered"
            );
        }
        return orig(manager);
    }
    let since = *HELD_SINCE.get_or_init(|| {
        tracing::info!(
            hdr_calibration = pending_hdr(manager),
            "HDR calibration: a settings change waits for the renderer's init to register its settings listeners"
        );
        Instant::now()
    });
    if since.elapsed() >= HOLD_LIMIT {
        LISTENERS_READY.store(true, Ordering::Release);
        tracing::warn!("HDR calibration: the renderer's init did not come; held settings apply now");
        return orig(manager);
    }
    HELD_NOW.store(true, Ordering::Release);
    0
}

/// The update, which clears the pending flag after its pending apply: raised again when that apply held its block.
unsafe extern "win64" fn hk_update(manager: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(ORIG_UPDATE.load(Ordering::Acquire)) };
    let result = orig(manager);
    if HELD_NOW.swap(false, Ordering::AcqRel) {
        // SAFETY: `manager` is the title's SettingsManager (the pending apply checked it), its pending flag a byte in it.
        unsafe { ((manager + OFF_PENDING_FLAG) as *mut u8).write_volatile(1) };
    }
    result
}

unsafe extern "win64" fn hk_render_init(stage: u32) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(u32) -> u64 = unsafe { std::mem::transmute(ORIG_RENDER_INIT.load(Ordering::Acquire)) };
    let result = orig(stage);
    if stage == RENDER_INIT_LISTENERS_STAGE && !LISTENERS_READY.swap(true, Ordering::AcqRel) {
        tracing::info!(
            held = HELD_SINCE.get().is_some(),
            "HDR calibration: the renderer's init has registered its settings listeners; held settings apply at the next update"
        );
    }
    result
}

/// An error: a hook whose write failed after its bytes went in or left the title's pages writable, after which nothing
/// more is hooked; not to start the title from. Any other hook that cannot go in leaves the title as it was, and it runs.
///
/// # Safety
/// The retail image at `base` is mapped for `size` bytes and has yet to run.
pub unsafe fn install(base: usize, size: usize) -> Result<(), DetourError> {
    // The update before the pending apply, so a block is never held with no one to keep its flag up; both before the
    // init, without which holding would only wait out HOLD_LIMIT. Each displaces whole instructions with no
    // PC-relative field.
    let hooks: [(&str, usize, &[u8], usize, &AtomicUsize); 4] = [
        ("SettingsManager::update", FN_UPDATE_RVA, &[0x56, 0x48, 0x83, 0xEC, 0x20], hk_update as *const () as usize, &ORIG_UPDATE),
        (
            "SettingsManager pending apply",
            FN_PENDING_APPLY_RVA,
            &[0x80, 0xB9, 0x8B, 0x24, 0x00, 0x00, 0x00],
            hk_pending_apply as *const () as usize,
            &ORIG_PENDING_APPLY,
        ),
        ("renderer init", FN_RENDER_INIT_RVA, &[0x41, 0x56, 0x56, 0x57, 0x53], hk_render_init as *const () as usize, &ORIG_RENDER_INIT),
        (
            "renderer HDR calibration",
            FN_CALIBRATION_RVA,
            &[0x56, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x82, 0x90, 0x04, 0x00, 0x00],
            hk_calibration as *const () as usize,
            &ORIG_CALIBRATION,
        ),
    ];
    for (name, rva, displaced, hook, original) in hooks {
        let placed = if rva + displaced.len() > size {
            Err(DetourError::OtherCode(base + rva))
        } else {
            // SAFETY: a function's first instructions inside the mapped image, which has yet to run.
            unsafe { pengvin_loader::detour::detour(base + rva, displaced, &[], hook, original) }
        };
        if let Err(error) = placed {
            if matches!(&error, DetourError::Write(_, e) if e.written || !e.left.is_empty()) {
                tracing::error!(name, %error, "HDR calibration: the write failed, the title's code left patched or writable");
                return Err(error);
            }
            if rva == FN_CALIBRATION_RVA {
                tracing::warn!(%error, "HDR calibration: the renderer will use the saved peak");
                return Ok(());
            }
            // Whatever is hooked by now passes everything through.
            LISTENERS_READY.store(true, Ordering::Release);
            tracing::warn!(name, %error, "HDR calibration: not hooked; a saved calibration may wait for a change in the menu");
            return Ok(());
        }
    }
    tracing::info!("HDR calibration: a saved profile waits for the renderer's settings listeners");
    Ok(())
}

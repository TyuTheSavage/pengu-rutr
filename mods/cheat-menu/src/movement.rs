//! Scale the local player's animation velocity where physics consumes it.
//!
//! Script velocity writes are replaced by locomotion before this point. Keep the
//! scaling local to integration so it cannot compound across physics steps.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use pengvin_mod::hooks::Memory;
use pengvin_mod::{Host, LogLevel};

use crate::state::NoclipShared;

const INTEGRATE: usize = 0x444_7040;
const VELOCITY: usize = 0xd0;

/// The entry bytes the detour replaces.
const ENTRY: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
/// The owner and velocity loads whose layouts the detour relies on, at `INTEGRATE + 0x9c`.
const OWNER_AND_VELOCITY: [u8; 12] = [
    0x48, 0x8b, 0x41, 0x08, 0xc5, 0xf8, 0x28, 0xb9, 0xd0, 0, 0, 0,
];

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SOURCE: AtomicUsize = AtomicUsize::new(0);
static SPEED: AtomicU32 = AtomicU32::new(0x3f80_0000);
static JUMP: AtomicU32 = AtomicU32::new(0x3f80_0000);
static NOCLIP: OnceLock<Arc<NoclipShared>> = OnceLock::new();

#[derive(Clone, Copy)]
struct Settings {
    source: usize,
    speed: f32,
    jump: f32,
}

/// Selects the player whose movement is scaled, or none when `active` is false or both
/// multipliers are 1.
pub(crate) fn update(mem: Option<&Memory>, base: usize, active: bool, speed: f32, jump: f32) {
    let source = match mem {
        Some(mem) if active && base != 0 && (speed != 1.0 || jump != 1.0) => {
            pengvin_mod::title::Scene {
                base,
                read: &|at, bytes| mem.read(at, bytes),
                write: &|_, _| false,
            }
            .source()
            .unwrap_or(0)
        }
        _ => 0,
    };
    // The source goes last and first back: with it cleared, a torn read scales nothing.
    SOURCE.store(0, Ordering::Release);
    SPEED.store(speed.to_bits(), Ordering::Relaxed);
    JUMP.store(jump.to_bits(), Ordering::Relaxed);
    SOURCE.store(source, Ordering::Release);
}

/// Hooks the player's velocity integration, refusing a title whose code does not match.
pub(crate) fn install(host: Host, noclip: Arc<NoclipShared>) {
    let base = host.title_base();
    let size = host.title_image_size() as usize;
    let mem = host.memory();
    let matches = |at: usize, bytes: &[u8]| {
        let mut found = vec![0; bytes.len()];
        at + bytes.len() <= size && mem.read(base + at, &mut found) && found == bytes
    };
    if base == 0
        || !matches(INTEGRATE, &ENTRY)
        || !matches(INTEGRATE + 0x9c, &OWNER_AND_VELOCITY)
        || pengvin_mod::title::PLAYER_SLOT + 8 > size
    {
        host.log(
            LogLevel::Warn,
            "player movement hook does not match this title",
        );
        return;
    }
    let _ = NOCLIP.set(noclip);
    // SAFETY: the entry is verified above: complete, non-relative push instructions of a Win64
    // function taking three pointer arguments, which `integrate` takes the same way.
    match unsafe {
        host.hooks().install_detour(
            base + INTEGRATE,
            Some(&ENTRY),
            integrate as *const () as usize,
        )
    } {
        Some(trampoline) => {
            ORIGINAL.store(trampoline, Ordering::Release);
            host.log(LogLevel::Info, "player movement integration hooked");
        }
        None => host.log(LogLevel::Warn, "player movement hook failed"),
    }
}

type Integrate = extern "win64" fn(usize, usize, usize) -> usize;

extern "win64" fn integrate(actor: usize, step: usize, parent: usize) -> usize {
    // The jump goes live just before the host hands back the trampoline, which `install` stores
    // right away: a physics step that lands in between waits for it.
    let mut original = ORIGINAL.load(Ordering::Acquire);
    while original == 0 {
        std::hint::spin_loop();
        original = ORIGINAL.load(Ordering::Acquire);
    }
    // SAFETY: `install` stores the trampoline the host built for this Win64 function.
    let original: Integrate = unsafe { std::mem::transmute(original) };
    let noclip = NOCLIP.get().is_some_and(|n| n.noclip_on());
    let settings = (!noclip).then(|| Settings {
        source: SOURCE.load(Ordering::Acquire),
        speed: f32::from_bits(SPEED.load(Ordering::Relaxed)),
        jump: f32::from_bits(JUMP.load(Ordering::Relaxed)),
    });
    // SAFETY: the original function reads this actor's owner and velocity at these verified
    // offsets; this hook executes on that same physics thread.
    unsafe { integrate_with(actor, step, parent, settings, original) }
}

/// # Safety
/// `actor` is a live physics actor (or, when `settings` selects no source, any value `original`
/// accepts).
unsafe fn integrate_with(
    actor: usize,
    step: usize,
    parent: usize,
    settings: Option<Settings>,
    original: Integrate,
) -> usize {
    let Some(settings) = settings.filter(|s| s.source != 0) else {
        return original(actor, step, parent);
    };
    // SAFETY: actor is live for the duration of the integration call.
    if unsafe { ((actor + 8) as *const usize).read_unaligned() } != settings.source {
        return original(actor, step, parent);
    }
    let velocity = (actor + VELOCITY) as *mut [f32; 3];
    // SAFETY: verified velocity offset; leave its fourth, packed metadata lane alone.
    let before = unsafe { velocity.read_unaligned() };
    if !before.iter().all(|v| v.is_finite()) {
        return original(actor, step, parent);
    }
    let scaled = [
        before[0] * settings.speed,
        before[1] * settings.speed,
        if before[2] > 0.0 {
            before[2] * settings.jump
        } else {
            before[2]
        },
    ];
    if !scaled.iter().all(|v| v.is_finite()) {
        return original(actor, step, parent);
    }
    // SAFETY: the owning physics thread consumes this temporary input immediately.
    unsafe { velocity.write_unaligned(scaled) };
    let result = original(actor, step, parent);
    // SAFETY: integration does not destroy the actor. Restore the input so a second integration
    // never multiplies a previously scaled velocity.
    unsafe { velocity.write_unaligned(before) };
    result
}

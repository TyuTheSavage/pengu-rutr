//! Active render-phase tracking and retail `frame_render_phase_invoke` detour.
//!
//! Ported from gamingwithhomie/larp.

use pengvin_core::gpu::phase::{Scope, lookup};
#[cfg(test)]
use {pengvin_core::gpu::phase::current, std::cell::Cell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pengvin_loader::detour::DetourError;

pub fn name(id: u32) -> Option<&'static str> {
    STATE.name(id)
}

#[derive(Debug, thiserror::Error)]
pub enum InstallError {
    #[error("render-phase detour is already installed")]
    AlreadyInstalled,
    #[error("render-phase detour is active, but page reprotection failed (title code page stays writable): {0}")]
    WrittenButUnprotected(DetourError),
    #[error(transparent)]
    Detour(DetourError),
}

struct HookState {
    installed: AtomicBool,
    invoke: AtomicUsize,
    id_offset: AtomicUsize,
    names: OnceLock<&'static [(u32, &'static str)]>,
}

impl HookState {
    const fn new() -> Self {
        Self {
            installed: AtomicBool::new(false),
            invoke: AtomicUsize::new(0),
            id_offset: AtomicUsize::new(0),
            names: OnceLock::new(),
        }
    }

    fn name(&self, id: u32) -> Option<&'static str> {
        self.names.get().and_then(|table| lookup(table, id))
    }

    fn finish_install(
        &self,
        res: Result<(), DetourError>,
        invoke_rva: usize,
        id_offset: usize,
        names: &'static [(u32, &'static str)],
    ) -> Result<(), InstallError> {
        match res {
            Ok(()) => {
                let _ = self.names.set(names);
                tracing::info!(
                    invoke = format_args!("{invoke_rva:#x}"),
                    id_offset = format_args!("{id_offset:#x}"),
                    labels = names.len(),
                    "render phases: hooked frame_render_phase_invoke"
                );
                Ok(())
            }
            Err(err) => {
                if matches!(&err, DetourError::Write(_, patch) if patch.written) {
                    let _ = self.names.set(names);
                    return Err(InstallError::WrittenButUnprotected(err));
                }
                self.id_offset.store(0, Ordering::Relaxed);
                self.installed.store(false, Ordering::Release);
                Err(InstallError::Detour(err))
            }
        }
    }
}

static STATE: HookState = HookState::new();

// `extern "win64"` aborts on a Rust panic and restores TLS on normal return; foreign SEH unwinds
// across this frame are not handled.
extern "win64" fn phase_invoke(phase: usize) -> u64 {
    // SAFETY: `detour` publishes the trampoline with Release before patching the entry point.
    let original: extern "win64" fn(usize) -> u64 =
        unsafe { std::mem::transmute(STATE.invoke.load(Ordering::Acquire)) };
    // SAFETY: `phase` is the title's non-null phase record pointer passed to
    // `frame_render_phase_invoke` (whose prologue dereferences `[rcx+0x18]` and `[rcx+0x8]`) and
    // is readable through `id_offset + 4`.
    let id = unsafe {
        ((phase + STATE.id_offset.load(Ordering::Relaxed)) as *const u32).read_unaligned()
    };
    let _scope = Scope::enter(id);
    original(phase)
}

/// Detours `frame_render_phase_invoke` so command recording on the calling thread sees the active
/// render phase.
///
/// # Safety
/// The image at `base` stays mapped for the process, `base + invoke_rva` has been verified to hold
/// `invoke_entry`, phase records passed to `frame_render_phase_invoke` are readable through
/// `id_offset + 4`, and no title thread runs yet.
pub unsafe fn install(
    base: usize,
    invoke_rva: usize,
    invoke_entry: &[u8],
    rip_relative: &[usize],
    id_offset: usize,
    names: &'static [(u32, &'static str)],
) -> Result<(), InstallError> {
    if STATE
        .installed
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(InstallError::AlreadyInstalled);
    }
    STATE.id_offset.store(id_offset, Ordering::Release);
    let target = base + invoke_rva;
    // SAFETY: forwarded from caller; prologue bytes verified before calling and hook ABI matches.
    let res = unsafe {
        pengvin_loader::detour::detour(
            target,
            invoke_entry,
            rip_relative,
            phase_invoke as *const () as usize,
            &STATE.invoke,
        )
    };
    STATE.finish_install(res, invoke_rva, id_offset, names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct FakePhase {
        _pad0: u64,
        callback: extern "win64" fn(usize, u32) -> u64,
        _pad1: u64,
        arg: u32,
        id: u32,
    }

    const _: () = assert!(std::mem::offset_of!(FakePhase, callback) == 0x08);
    const _: () = assert!(std::mem::offset_of!(FakePhase, arg) == 0x18);
    const _: () = assert!(std::mem::offset_of!(FakePhase, id) == 0x1C);

    thread_local! {
        static OBSERVED: Cell<(Option<u32>, u32)> = const { Cell::new((None, 0)) };
    }

    extern "win64" fn record_observed(_phase: usize, arg: u32) -> u64 {
        OBSERVED.set((current(), arg));
        0xDEAD_BEEF_CAFE_0001
    }

    #[test]
    fn detour_tracks_active_phase_while_invoking_original_and_restores_on_return() {
        // Exact retail prologue (`mov edx, [rcx+18h]; mov rax, [rcx+8]`) followed by `jmp rax`.
        const PROLOGUE: [u8; 7] = [0x8B, 0x51, 0x18, 0x48, 0x8B, 0x41, 0x08];
        const WRONG_PROLOGUE: [u8; 7] = [0x90; 7];
        const CODE: [u8; 9] = [0x8B, 0x51, 0x18, 0x48, 0x8B, 0x41, 0x08, 0xFF, 0xE0];
        const STALE_NAMES: &[(u32, &str)] = &[(67, "stale failed table")];
        const NAMES: &[(u32, &str)] = &[(67, "g-buffer, opaque")];

        let page = pengvin_linux::mem::code(&CODE).unwrap();
        let base = page.as_ptr() as usize;

        let failed = unsafe { install(base, 0, &WRONG_PROLOGUE, &[], 0x1C, STALE_NAMES) };
        assert!(matches!(
            failed,
            Err(InstallError::Detour(DetourError::OtherCode(_)))
        ));
        assert_eq!(name(67), None);

        // SAFETY: synthetic single-page executable code idle during installation.
        unsafe { install(base, 0, &PROLOGUE, &[], 0x1C, NAMES) }.unwrap();
        assert_eq!(name(67), Some("g-buffer, opaque"));

        let record = FakePhase {
            _pad0: 0,
            callback: record_observed,
            _pad1: 0,
            arg: 0x1234,
            id: 67,
        };
        assert_eq!(current(), None);
        // SAFETY: `base` starts our detoured win64 function expecting `*const FakePhase`.
        let invoke: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(base) };
        let ret = invoke(&raw const record as usize);
        assert_eq!(ret, 0xDEAD_BEEF_CAFE_0001);
        assert_eq!(OBSERVED.get(), (Some(67), 0x1234));
        assert_eq!(
            current(),
            None,
            "phase must be cleared after invoke returns"
        );

        let second = unsafe { install(base, 0, &PROLOGUE, &[], 0x1C, NAMES) };
        assert!(matches!(second, Err(InstallError::AlreadyInstalled)));
    }
}

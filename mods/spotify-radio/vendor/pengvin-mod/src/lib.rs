//! ABI of a trusted Linux x86-64 cdylib. Export `pengvin_mod_v1` with signature [Init].
//! Return false to discard pending changes. Never unwind through a callback. The host keeps
//! accepted libraries resident for the process. Only [Host] may be copied out of initialization.
//! Input, drawing, periodic work and title hooks can run on different threads.

use std::ffi::{c_char, c_void};
use std::sync::atomic::AtomicU64;

pub mod hooks;
pub mod hud;
pub mod session;
pub use hooks::{CallbackEx, HookEx, RegsEx, StageEx};
use hud::Panel;

/// The INI path is a borrowed, nul-terminated Linux path. Read it initially here, then
/// use [Callbacks::reload] for changes. The host supplies zeroed (absent) callbacks.
pub type Init = unsafe extern "C" fn(Host, *const c_char, &mut Install, &mut Callbacks) -> bool;

#[repr(C)]
#[derive(Default)]
pub struct Callbacks {
    /// Called once a second off title threads.
    pub reload: Option<extern "C" fn()>,
    /// Held Windows virtual keys, borrowed for this call only. Empty on focus loss.
    pub keys: Option<unsafe extern "C" fn(*const u8, usize)>,
    /// Also queried by native mouse mode for its layout shortcuts.
    pub captures: Option<extern "C" fn(u8) -> bool>,
    /// Merged GameInput buttons and left/right triggers. Return the buttons to consume,
    /// or u32::MAX to consume the entire pad, including axes.
    pub pad: Option<extern "C" fn(u32, f32, f32) -> u32>,
    /// Return true to consume these notches.
    pub wheel: Option<extern "C" fn(i32) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Host {
    pub base: usize,
    pub image_size: u32,
    pub timestamp: u32,
    context: usize,
    read: unsafe extern "C" fn(usize, *mut u8, usize) -> bool,
    log: unsafe extern "C" fn(usize, *const u8, usize),
    show: unsafe extern "C" fn(usize, *const Panel),
}

impl Host {
    /// # Safety
    /// The functions and context must stay valid for the process, be thread-safe and
    /// borrow their buffers only for the duration of a call.
    pub unsafe fn new(
        base: usize,
        image_size: u32,
        timestamp: u32,
        context: usize,
        read: unsafe extern "C" fn(usize, *mut u8, usize) -> bool,
        log: unsafe extern "C" fn(usize, *const u8, usize),
        show: unsafe extern "C" fn(usize, *const Panel),
    ) -> Self {
        Self {
            base,
            image_size,
            timestamp,
            context,
            read,
            log,
            show,
        }
    }

    pub fn read(&self, address: usize, out: &mut [u8]) -> bool {
        // SAFETY: the host checks readability and only writes into out.
        unsafe { (self.read)(address, out.as_mut_ptr(), out.len()) }
    }

    pub fn log(&self, line: &str) {
        // SAFETY: the host copies the line before returning.
        unsafe { (self.log)(self.context, line.as_ptr(), line.len()) }
    }

    /// Repaint on change. None releases the panel. The first visible mod in file order wins.
    pub fn show(&self, panel: Option<Panel>) {
        // SAFETY: the host copies the descriptor before returning.
        unsafe {
            (self.show)(
                self.context,
                panel.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            )
        }
    }
}

/// Saved Win64 registers, followed on the title stack by shadow space and stack arguments.
#[repr(C)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

pub type Before = unsafe extern "win64" fn(*mut Regs);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Hook {
    pub before: Before,
    /// Optional aligned, process-lifetime atomic word. Zero bypasses the callback.
    pub gate: *const u64,
    /// Zero for an entry hook. Otherwise the expected destination of a direct call.
    pub call_target: usize,
    /// At a call only: the callback sets rax to zero to proceed or a nonzero result to return.
    pub skippable: bool,
}

pub type Stage =
    unsafe extern "C" fn(*mut c_void, usize, *const u8, usize, *const u8, *const Hook) -> bool;

#[repr(C)]
pub struct Install {
    context: *mut c_void,
    stage: Stage,
    stage_ex: Option<StageEx>,
}

impl Install {
    /// # Safety
    /// The context is exclusively borrowed for initialization. The function must copy
    /// the requested patch or hook before returning.
    pub unsafe fn new(context: *mut c_void, stage: Stage) -> Self {
        Self {
            context,
            stage,
            stage_ex: None,
        }
    }

    /// # Safety
    /// As in [`Self::new`]; both staging functions must copy descriptors before returning.
    pub unsafe fn with_ex(context: *mut c_void, stage: Stage, stage_ex: StageEx) -> Self {
        Self {
            context,
            stage,
            stage_ex: Some(stage_ex),
        }
    }

    /// # Safety
    /// The replacement must be valid at this address in the idle title image.
    pub unsafe fn patch(&mut self, address: usize, expected: &[u8], new: &[u8]) -> bool {
        expected.len() == new.len()
            && unsafe {
                (self.stage)(
                    self.context,
                    address,
                    expected.as_ptr(),
                    expected.len(),
                    new.as_ptr(),
                    std::ptr::null(),
                )
            }
    }

    /// # Safety
    /// The Win64 entry must start with 5..=19 bytes of whole position-independent
    /// instructions. No branch may enter midway. The callback and gate must outlive the title.
    pub unsafe fn entry(
        &mut self,
        address: usize,
        expected: &[u8],
        before: Before,
        gate: Option<&AtomicU64>,
    ) -> bool {
        let hook = Hook {
            before,
            gate: gate.map_or(std::ptr::null(), |g| g.as_ptr()),
            call_target: 0,
            skippable: false,
        };
        // SAFETY: the host copies expected and hook before returning.
        unsafe {
            (self.stage)(
                self.context,
                address,
                expected.as_ptr(),
                expected.len(),
                std::ptr::null(),
                &hook,
            )
        }
    }

    /// # Safety
    /// The site must be a direct Win64 call to target. The callback and gate must outlive
    /// the title. For a skippable call, set rax to zero to proceed or a nonzero result to return.
    pub unsafe fn call(
        &mut self,
        site: usize,
        target: usize,
        before: Before,
        gate: Option<&AtomicU64>,
        skippable: bool,
    ) -> bool {
        let hook = Hook {
            before,
            gate: gate.map_or(std::ptr::null(), |g| g.as_ptr()),
            call_target: target,
            skippable,
        };
        // SAFETY: for a call the host derives the expected instruction from the target.
        target != 0
            && unsafe {
                (self.stage)(
                    self.context,
                    site,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    &hook,
                )
            }
    }

    /// # Safety
    /// The Win64 entry must start with 5..=19 bytes of whole sequential instructions
    /// (no internal branches; RIP-relative memory operands are relocated). No branch may
    /// enter midway. The callbacks and gate must outlive the title.
    pub unsafe fn entry_ex(
        &mut self,
        address: usize,
        expected: &[u8],
        before: Option<CallbackEx>,
        after: Option<CallbackEx>,
        gate: Option<&AtomicU64>,
    ) -> bool {
        let Some(stage_ex) = self.stage_ex else {
            return false;
        };
        let hook = HookEx {
            size: size_of::<HookEx>() as u32,
            before,
            after,
            gate: gate.map_or(std::ptr::null(), |g| g.as_ptr()),
            call_target: 0,
            skippable: false,
        };
        // SAFETY: the host copies expected and hook before returning.
        unsafe {
            stage_ex(
                self.context,
                address,
                expected.as_ptr(),
                expected.len(),
                &hook,
            )
        }
    }

    /// # Safety
    /// The site must be a direct Win64 call to target. The callbacks and gate must outlive
    /// the title. For a skippable call, `before` sets `rax` to zero to proceed or a nonzero
    /// result to return immediately without calling target or `after`.
    pub unsafe fn call_ex(
        &mut self,
        site: usize,
        target: usize,
        before: Option<CallbackEx>,
        after: Option<CallbackEx>,
        gate: Option<&AtomicU64>,
        skippable: bool,
    ) -> bool {
        let Some(stage_ex) = self.stage_ex else {
            return false;
        };
        let hook = HookEx {
            size: size_of::<HookEx>() as u32,
            before,
            after,
            gate: gate.map_or(std::ptr::null(), |g| g.as_ptr()),
            call_target: target,
            skippable,
        };
        // SAFETY: for a call the host derives the expected instruction from the target.
        target != 0 && unsafe { stage_ex(self.context, site, std::ptr::null(), 0, &hook) }
    }
}

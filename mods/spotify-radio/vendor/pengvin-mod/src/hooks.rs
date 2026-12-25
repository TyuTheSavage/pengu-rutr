//! Extended Win64 hook ABI with full GPR/XMM state and post-call (`after`) callbacks.

use std::ffi::c_void;

/// Full Win64 register frame saved on the title stack (`0x190` bytes, 8-byte aligned),
/// followed immediately at `ret + 8` by the caller's 32-byte shadow space and stack arguments.
///
/// Field offsets:
/// - `0x000..0x100`: `xmm[0..16]` (`0x10` bytes per XMM register)
/// - `0x100`: `rsp` (title `RSP` on hook entry; `[rsp]` is the return slot, `[rsp + 0x28]` is arg 5)
/// - `0x108..0x148`: `r15, r14, r13, r12, rbp, rdi, rsi, rbx`
/// - `0x148..0x190`: `r11, r10, r9, r8, rdx, rcx, rax, flags, ret` (matches [`crate::Regs`])
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RegsEx {
    pub xmm: [[u8; 16]; 16],
    pub rsp: u64,
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbx: u64,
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

pub type CallbackEx = unsafe extern "win64" fn(*mut RegsEx);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HookEx {
    pub size: u32,
    pub before: Option<CallbackEx>,
    pub after: Option<CallbackEx>,
    /// Optional aligned, process-lifetime atomic word. Zero bypasses `before` and `after`.
    pub gate: *const u64,
    /// Zero for an entry hook. Otherwise the expected destination of a direct call.
    pub call_target: usize,
    /// At a call with `before` only: `before` sets `rax` to zero to proceed, or nonzero to
    /// return immediately without invoking the target or `after`.
    pub skippable: bool,
}

pub type StageEx =
    unsafe extern "C" fn(*mut c_void, usize, *const u8, usize, *const HookEx) -> bool;

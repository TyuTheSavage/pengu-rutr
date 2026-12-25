//! The signal handler only reads and writes memory: no lock, no allocation; the extended state (upper ymm halves, x87) is saved beside the context.
//! A fault that is not the title's is left to `pengvin-linux`'s fault router.

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::time::{Duration, Instant};

use anyhow::Result;
use libc::{SIGBUS, SIGFPE, SIGILL, SIGSEGV, SIGTRAP, c_int, siginfo_t, ucontext_t};

use super::*;

const DISPATCH_ROOM: u64 = 32 * 1024;

const GAP: u64 = 128;

const TRAP_TRACE: c_int = 2;
const TRAP_HWBKPT: c_int = 4;
const BUS_ADRALN: c_int = 1;
const ILL_PRVOPC: c_int = 5;
const FPE_INTDIV: c_int = 1;
const FPE_INTOVF: c_int = 2;
const FPE_FLTDIV: c_int = 3;
const FPE_FLTOVF: c_int = 4;
const FPE_FLTUND: c_int = 5;
const FPE_FLTRES: c_int = 6;
const FPE_FLTINV: c_int = 7;

const TRAP_DIVIDE: u64 = 0;
const TRAP_GENERAL_PROTECTION: u64 = 13;
const TRAP_PAGE_FAULT: u64 = 14;
const TRAP_X87: u64 = 16;
const TRAP_SIMD: u64 = 19;

const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;

const PAGE_PRESENT_OR_FETCHED: u64 = 0x11;
const PAGE_ARRIVES_WITHIN: Duration = Duration::from_millis(100);
const PAGE_LOOKED_FOR_EVERY: Duration = Duration::from_micros(50);
const SAME_ACCESS_WITHIN: Duration = Duration::from_millis(5);

#[derive(Clone, Copy)]
struct Resumed {
    rip: u64,
    address: usize,
    since: Instant,
    at: Instant,
}

thread_local! {
    static RESUMED: Cell<Option<Resumed>> = const { Cell::new(None) };
}

#[repr(C, align(64))]
pub(crate) struct Fault {
    context: Context,
    record: ExceptionRecord,
    state: *const u8,
    xsave: bool,
    /// `int 29h` (`__fastfail`): no handler sees it.
    fail_fast: bool,
}

pub fn install_signal_handlers() -> Result<()> {
    frames::register();
    stacks::register();
    crate::console_insn::install()?;
    pengvin_linux::fault::register(pengvin_linux::fault::Order::Title, &[SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP], on_fault).map_err(anyhow::Error::msg)
}

pub(crate) fn signal_write(msg: &[u8]) {
    // SAFETY: a plain write of our own bytes.
    unsafe { libc::write(libc::STDERR_FILENO, msg.as_ptr().cast(), msg.len()) };
}

/// # Safety
/// The router's arguments, the kernel's signal frame.
unsafe fn on_fault(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    if unsafe { page_arrived(sig, info, uc) } {
        return true;
    }
    // SAFETY: the caller's contract.
    if unsafe { redirect(sig, (info as *const siginfo_t).cast_mut(), (uc as *mut ucontext_t).cast()) } {
        return true;
    }
    // SAFETY: runs in `Order::Title`, after `Dirty`, `Instructions`, and `Watches`.
    unsafe { crate::title_read::try_recover_guarded_signal(sig, uc) }
}

fn reserved(address: usize) -> bool {
    let page = pengvin_linux::mem::PAGE;
    let mut resident = 0u8;
    unsafe {
        libc::mincore(
            (address & !(page - 1)) as *mut c_void,
            page,
            &raw mut resident,
        ) == 0
    }
}

unsafe fn page_arrived(sig: c_int, info: &siginfo_t, uc: &ucontext_t) -> bool {
    let g = &uc.uc_mcontext.gregs;
    if sig != SIGSEGV
        || info.si_code <= 0
        || g[libc::REG_TRAPNO as usize] as u64 != TRAP_PAGE_FAULT
        || g[libc::REG_ERR as usize] as u64 & PAGE_PRESENT_OR_FETCHED != 0
    {
        return false;
    }
    let rip = g[libc::REG_RIP as usize] as u64;
    let address = unsafe { info.si_addr() } as usize;
    if !pengvin_linux::mem::SPACE.contains(&address)
        || crate::title_read::call_is_guarded()
        || !reserved(address)
    {
        return false;
    }
    let now = Instant::now();
    let since = RESUMED
        .get()
        .filter(|r| {
            (r.rip, r.address) == (rip, address) && now.duration_since(r.at) < SAME_ACCESS_WITHIN
        })
        .map_or(now, |r| r.since);
    while since.elapsed() < PAGE_ARRIVES_WITHIN {
        if pengvin_linux::mem::readable(address, 1) {
            RESUMED.set(Some(Resumed {
                rip,
                address,
                since,
                at: Instant::now(),
            }));
            return true;
        }
        std::thread::sleep(PAGE_LOOKED_FOR_EVERY);
    }
    false
}

/// # Safety
/// The kernel's arguments to a `SA_SIGINFO` handler.
unsafe fn redirect(sig: c_int, info: *mut siginfo_t, uc: *mut c_void) -> bool {
    if info.is_null() || uc.is_null() {
        return false;
    }
    // SAFETY: the caller's contract.
    let (info, uc) = unsafe { (&*info, &mut *(uc as *mut ucontext_t)) };
    if info.si_code <= 0 {
        return false;
    }
    let g = &uc.uc_mcontext.gregs;
    let rip = g[libc::REG_RIP as usize] as u64;
    let rsp = g[libc::REG_RSP as usize] as u64;
    let breakpoint = sig == SIGTRAP && info.si_code != TRAP_TRACE && info.si_code != TRAP_HWBKPT;
    let at = if breakpoint { rip.wrapping_sub(1) } else { rip };
    if !table::is_title_code(at) {
        return false;
    }
    let Some((low, high)) = crate::teb_peb::teb_stack() else {
        return false;
    };
    let fp = uc.uc_mcontext.fpregs as *const u8;
    let (state_len, xsave) = if fp.is_null() {
        (0, false)
    } else {
        // SAFETY: the kernel's floating-point state: 512 bytes of fxsave, whose bytes 464..512
        // (`_fpx_sw_bytes`) say whether an xsave image follows, and its size at 480.
        let (magic, size) = unsafe { ((fp.add(464) as *const u32).read(), (fp.add(480) as *const u32).read()) };
        if magic == FP_XSTATE_MAGIC1 && (576..=65536).contains(&size) { (u64::from(size), true) } else { (512, false) }
    };
    let state_at = (rsp.wrapping_sub(GAP + state_len)) & !63;
    let fault_at = (state_at.wrapping_sub(size_of::<Fault>() as u64)) & !63;
    if rsp > high as u64 || fault_at < low as u64 + DISPATCH_ROOM {
        return false;
    }
    let fault = fault_at as *mut Fault;
    // SAFETY: free stack of this thread, under its rsp; the state is the kernel's, `state_len`
    // bytes long.
    unsafe {
        std::ptr::write_bytes(fault as *mut u8, 0, size_of::<Fault>());
        if state_len != 0 {
            std::ptr::copy_nonoverlapping(fp, state_at as *mut u8, state_len as usize);
            (*fault).state = state_at as *const u8;
            (*fault).xsave = xsave;
        }
        let context = &mut (*fault).context;
        context_of(uc, context);
        if breakpoint {
            context.rip = at;
        }
        let (record, fail_fast) = record_of(sig, info, uc, context);
        (*fault).record = record;
        (*fault).fail_fast = fail_fast;
    }
    let g = &mut uc.uc_mcontext.gregs;
    g[libc::REG_RSP as usize] = fault_at as i64;
    g[libc::REG_RIP as usize] = frames::pengvin_seh_fault_entry as *const () as usize as i64;
    g[libc::REG_RDI as usize] = fault_at as i64;
    g[libc::REG_EFL as usize] &= !0x500;
    true
}

/// # Safety
/// `uc` is the kernel's signal frame.
unsafe fn context_of(uc: &ucontext_t, context: &mut Context) {
    let g = &uc.uc_mcontext.gregs;
    let reg = |r: c_int| g[r as usize] as u64;
    for (to, from) in [
        (RAX, libc::REG_RAX),
        (RCX, libc::REG_RCX),
        (RDX, libc::REG_RDX),
        (RBX, libc::REG_RBX),
        (RSP, libc::REG_RSP),
        (RBP, libc::REG_RBP),
        (RSI, libc::REG_RSI),
        (RDI, libc::REG_RDI),
        (R8, libc::REG_R8),
        (R9, libc::REG_R9),
        (10, libc::REG_R10),
        (11, libc::REG_R11),
        (R12, libc::REG_R12),
        (R13, libc::REG_R13),
        (R14, libc::REG_R14),
        (R15, libc::REG_R15),
    ] {
        context.gpr[to] = reg(from);
    }
    context.rip = reg(libc::REG_RIP);
    context.eflags = reg(libc::REG_EFL) as u32;
    context.flags = CONTEXT_FULL_SEGMENTS;
    context.segments = [reg(libc::REG_CSGSFS) as u16, 0x2b, 0x2b, 0, 0, 0x2b];
    let fp = uc.uc_mcontext.fpregs as *const FloatSave;
    if fp.is_null() {
        context.flags &= !0x8;
    } else {
        // SAFETY: the kernel's fxsave image, the layout of `XMM_SAVE_AREA32`.
        context.float = unsafe { fp.read_unaligned() };
        context.mxcsr = context.float.mxcsr;
    }
}

/// # Safety
/// The kernel's signal arguments; `context` filled from them.
unsafe fn record_of(sig: c_int, info: &siginfo_t, uc: &ucontext_t, context: &Context) -> (ExceptionRecord, bool) {
    let g = &uc.uc_mcontext.gregs;
    let trap = g[libc::REG_TRAPNO as usize] as u64;
    let error = g[libc::REG_ERR as usize] as u64;
    // SAFETY: a fault's siginfo carries its address.
    let address = unsafe { info.si_addr() } as usize;
    let mut record = ExceptionRecord::new(0, 0, context.rip as usize, &[]);
    let mut fail_fast = false;
    let mut set = |code: u32, information: &[usize]| {
        record.code = code;
        record.count = information.len() as u32;
        record.information[..information.len()].copy_from_slice(information);
    };
    let access = ((error >> 1) & 0x09) as usize;
    match sig {
        SIGSEGV if trap == TRAP_GENERAL_PROTECTION && error & 7 == 2 && error >> 3 == 0x29 => {
            set(STATUS_STACK_BUFFER_OVERRUN, &[context.gpr[RCX] as usize]);
            fail_fast = true;
        }
        SIGSEGV if trap == TRAP_GENERAL_PROTECTION && error & 7 == 2 && error >> 3 == 0x2c => set(STATUS_ASSERTION_FAILURE, &[]),
        // SAFETY: the instruction the CPU refused is mapped.
        SIGSEGV if trap == TRAP_GENERAL_PROTECTION && error == 0 && unsafe { privileged(context.rip) } => {
            set(EXCEPTION_PRIV_INSTRUCTION, &[])
        }
        SIGSEGV if trap == TRAP_GENERAL_PROTECTION => set(EXCEPTION_ACCESS_VIOLATION, &[0, usize::MAX]),
        SIGSEGV if trap == TRAP_PAGE_FAULT => set(EXCEPTION_ACCESS_VIOLATION, &[access, address]),
        SIGSEGV => set(EXCEPTION_ACCESS_VIOLATION, &[0, address]),
        SIGBUS if info.si_code == BUS_ADRALN => set(EXCEPTION_DATATYPE_MISALIGNMENT, &[]),
        SIGBUS => set(EXCEPTION_IN_PAGE_ERROR, &[access, address, EXCEPTION_IN_PAGE_ERROR as usize]),
        SIGILL if info.si_code == ILL_PRVOPC => set(EXCEPTION_PRIV_INSTRUCTION, &[]),
        SIGILL => set(EXCEPTION_ILLEGAL_INSTRUCTION, &[]),
        SIGFPE if trap == TRAP_DIVIDE || info.si_code == FPE_INTDIV => set(EXCEPTION_INT_DIVIDE_BY_ZERO, &[]),
        SIGFPE if info.si_code == FPE_INTOVF => set(EXCEPTION_INT_OVERFLOW, &[]),
        SIGFPE if trap == TRAP_SIMD => {
            let faults = matches!(info.si_code, FPE_FLTINV | FPE_FLTDIV);
            set(if faults { STATUS_FLOAT_MULTIPLE_FAULTS } else { STATUS_FLOAT_MULTIPLE_TRAPS }, &[])
        }
        SIGFPE => set(
            match info.si_code {
                FPE_FLTDIV => EXCEPTION_FLT_DIVIDE_BY_ZERO,
                FPE_FLTOVF => EXCEPTION_FLT_OVERFLOW,
                FPE_FLTUND => EXCEPTION_FLT_UNDERFLOW,
                FPE_FLTRES => EXCEPTION_FLT_INEXACT_RESULT,
                FPE_FLTINV if trap == TRAP_X87 && context.float.status_word & 0x40 != 0 => EXCEPTION_FLT_STACK_CHECK,
                FPE_FLTINV => EXCEPTION_FLT_INVALID_OPERATION,
                _ => EXCEPTION_FLT_DENORMAL_OPERAND,
            },
            &[],
        ),
        SIGTRAP if info.si_code == TRAP_TRACE || info.si_code == TRAP_HWBKPT => set(EXCEPTION_SINGLE_STEP, &[]),
        SIGTRAP => set(EXCEPTION_BREAKPOINT, &[0]),
        _ => set(EXCEPTION_ILLEGAL_INSTRUCTION, &[]),
    }
    if fail_fast {
        record.flags = EXCEPTION_NONCONTINUABLE;
    }
    (record, fail_fast)
}

/// Whether the instruction at `pc` is one only the kernel may run, which faults with a zero error code.
///
/// # Safety
/// `pc` is the address of an instruction the CPU fetched.
unsafe fn privileged(pc: u64) -> bool {
    // SAFETY: the caller's contract; an instruction is at most 15 bytes.
    let byte = |i: u64| unsafe { *((pc + i) as *const u8) };
    let mut i = 0;
    while i < 14 && matches!(byte(i), 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf2 | 0xf3 | 0x40..=0x4f) {
        i += 1;
    }
    match byte(i) {
        0xf4 | 0xfa | 0xfb | 0xe4..=0xe7 | 0xec..=0xef | 0x6c..=0x6f => true,
        0x0f => matches!(byte(i + 1), 0x06 | 0x08 | 0x09 | 0x20..=0x23 | 0x30 | 0x32 | 0x35),
        _ => false,
    }
}

/// # Safety
/// Called by [`frames`]'s fault entry with the fault [`redirect`] wrote.
pub(crate) unsafe extern "C" fn dispatch_fault(fault: *mut Fault) -> ! {
    // SAFETY: the caller's contract.
    let fault = unsafe { &mut *fault };
    if fault.fail_fast {
        let reason = report::watchdog_reason(&fault.record, &fault.context);
        // SAFETY: the fault's own record and context.
        eprint!("{}", unsafe { report::describe("fail fast", &fault.record, &fault.context, reason.as_ref().map(|r| r.1.as_str())) });
        report::abort("the title failed fast (int 29h)")
    }
    let state = (!fault.state.is_null()).then_some((fault.state, fault.xsave));
    // SAFETY: the fault's context, on this thread's stack.
    unsafe { dispatch::dispatch(&mut fault.record, &mut fault.context, state) }
}

const _: () = {
    assert!(offset_of!(Fault, context) == 0);
    assert!(size_of::<FloatSave>() == 512);
};

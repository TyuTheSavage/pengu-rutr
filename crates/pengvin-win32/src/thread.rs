#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Once, RwLock};
use std::time::{Duration, Instant};

use crate::fs::Text;
use crate::sync::{
    BOOL, CURRENT_PROCESS_HANDLE, CURRENT_THREAD_HANDLE, CloseHandle, CreateEventW, FALSE, HANDLE,
    HandleEntry, MAXIMUM_WAIT_OBJECTS, SetEvent, TRUE, WAIT_ABANDONED_0, WAIT_FAILED,
    WAIT_OBJECT_0, WAIT_TIMEOUT, WaitForSingleObject, WaitableObject,
    abandon_current_thread_mutexes, insert_handle, lookup_thread_handle, object_name,
};
use crate::time::FILETIME;
use crate::winerror::{
    ERROR_ACCESS_DENIED, ERROR_BAD_LENGTH, ERROR_CALL_NOT_IMPLEMENTED, ERROR_GEN_FAILURE,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NO_MORE_FILES,
    ERROR_NOACCESS, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED, ERROR_OBJECT_NAME_EXISTS,
    ERROR_PARTIAL_COPY, ERROR_SUCCESS, ERROR_THREAD_MODE_ALREADY_BACKGROUND,
    ERROR_THREAD_MODE_NOT_BACKGROUND,
};
use crate::{fail, guard, locked, put, reading, require, writing};
use pengvin_linux::clock::Deadline;
use pengvin_linux::futex;
use pengvin_linux::thread::Class;

mod midway;
mod pause;
pub use pause::{Patch, Refused, patch_paused};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;

pub const CREATE_SUSPENDED: u32 = 0x0000_0004;
pub const STACK_SIZE_PARAM_IS_A_RESERVATION: u32 = 0x0001_0000;
pub const STILL_ACTIVE: u32 = 259;

pub const THREAD_PRIORITY_IDLE: i32 = -15;
pub const THREAD_PRIORITY_LOWEST: i32 = -2;
pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
pub const THREAD_PRIORITY_NORMAL: i32 = 0;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
pub const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
pub const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;

pub const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
pub const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

const TITLE: Class = Class::Title {
    priority: THREAD_PRIORITY_NORMAL,
};

pub type LPTHREAD_START_ROUTINE = Option<unsafe extern "win64" fn(*mut c_void) -> u32>;
pub type PFLS_CALLBACK_FUNCTION = Option<unsafe extern "win64" fn(*mut c_void)>;

#[derive(Clone, Copy)]
pub struct LastErrorHooks {
    pub get: fn() -> u32,
    pub set: fn(u32),
}

#[derive(Clone, Copy)]
pub struct ThreadHooks {
    pub on_thread_start: fn(tid: u32, stack_low: usize, stack_high: usize),
    pub on_thread_exit: fn(tid: u32, exit_code: u32),
}

static LAST_ERROR_HOOKS: RwLock<Option<LastErrorHooks>> = RwLock::new(None);
static THREAD_HOOKS: RwLock<Option<ThreadHooks>> = RwLock::new(None);

thread_local! {
    static FALLBACK_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
    static CURRENT_TEB: Cell<usize> = const { Cell::new(0) };
    static CACHED_TID: Cell<u32> = const { Cell::new(0) };
    static EXIT_FRAME_CTX: Cell<*mut ExitFrame> = const { Cell::new(ptr::null_mut()) };
}

#[repr(C)]
#[derive(Default)]
struct ExitFrame {
    rbx: u64,
    rbp: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    rsp: u64,
    rip: u64,
    mxcsr: u32,
    fcw: u16,
    _pad: u16,
}

core::arch::global_asm!(
    ".text",
    ".globl pengvin_win32_thread_enter",
    ".hidden pengvin_win32_thread_enter",
    ".type pengvin_win32_thread_enter, @function",
    "pengvin_win32_thread_enter:",
    // CFI so a stack dump walks through this frame; only the `sub`/`add` of rsp changes it.
    ".cfi_startproc",
    // SysV ABI: rdi = start_fn (extern \"win64\"), rsi = param, rdx = *mut ExitFrame
    "mov [rdx + 0],  rbx",
    "mov [rdx + 8],  rbp",
    "mov [rdx + 16], r12",
    "mov [rdx + 24], r13",
    "mov [rdx + 32], r14",
    "mov [rdx + 40], r15",
    "mov [rdx + 48], rsp",
    "lea rax, [rip + .Lpengvin_win32_thread_enter_ret]",
    "mov [rdx + 56], rax",
    "stmxcsr dword ptr [rdx + 64]",
    "fnstcw word ptr [rdx + 68]",
    // Entry rsp % 16 == 8; subtract 40 -> 16-byte aligned + 32-byte Win64 shadow space.
    "sub rsp, 40",
    ".cfi_adjust_cfa_offset 40",
    "mov rcx, rsi",
    "call rdi",
    "add rsp, 40",
    ".cfi_adjust_cfa_offset -40",
    // `ExitThread` jumps here with rsp as it was at entry: the same CFA offset as after the `add`.
    ".Lpengvin_win32_thread_enter_ret:",
    "ret",
    ".cfi_endproc",
    ".size pengvin_win32_thread_enter, . - pengvin_win32_thread_enter",
    ".globl pengvin_win32_thread_exit",
    ".hidden pengvin_win32_thread_exit",
    ".type pengvin_win32_thread_exit, @function",
    "pengvin_win32_thread_exit:",
    // SysV ABI: rdi = *const ExitFrame, esi = exit_code (u32)
    "mov eax, esi",
    "ldmxcsr dword ptr [rdi + 64]",
    "fldcw word ptr [rdi + 68]",
    "mov rbx, [rdi + 0]",
    "mov rbp, [rdi + 8]",
    "mov r12, [rdi + 16]",
    "mov r13, [rdi + 24]",
    "mov r14, [rdi + 32]",
    "mov r15, [rdi + 40]",
    "mov rsp, [rdi + 48]",
    "jmp qword ptr [rdi + 56]",
    ".size pengvin_win32_thread_exit, . - pengvin_win32_thread_exit",
);

unsafe extern "C" {
    fn pengvin_win32_thread_enter(
        start_fn: unsafe extern "win64" fn(*mut c_void) -> u32,
        param: *mut c_void,
        frame: *mut ExitFrame,
    ) -> u32;
    fn pengvin_win32_thread_exit(frame: *const ExitFrame, exit_code: u32) -> !;
}

#[inline(never)]
unsafe fn run_start_catching_exit(
    start_fn: unsafe extern "win64" fn(*mut c_void) -> u32,
    param: *mut c_void,
) -> u32 {
    let mut frame = ExitFrame::default();
    // A landing pad inside another (title code that runs a closure through
    // [`run_catching_exit`]) gives the outer one back when it is done.
    let outer = EXIT_FRAME_CTX.with(|c| c.replace(&mut frame as *mut ExitFrame));
    // SAFETY: `frame` lives on this stack frame for the entire call; the
    // trampoline returns normally either when `start_fn` returns or when
    // `ExitThread` jumps through `pengvin_win32_thread_exit`.
    let code = unsafe { pengvin_win32_thread_enter(start_fn, param, &mut frame) };
    EXIT_FRAME_CTX.with(|c| c.set(outer));
    code
}

/// What `ExitThread` jumps over is not dropped: `f`'s captures and the frames between leak.
pub fn run_catching_exit<F, T>(f: F) -> Result<T, u32>
where
    F: FnOnce() -> T,
{
    struct Call<F, T> {
        f: Option<F>,
        returned: Option<std::thread::Result<T>>,
    }
    unsafe extern "win64" fn run<F: FnOnce() -> T, T>(param: *mut c_void) -> u32 {
        // SAFETY: `param` is the `Call<F, T>` below, alive for the whole
        // trampoline call.
        let call = unsafe { &mut *param.cast::<Call<F, T>>() };
        if let Some(f) = call.f.take() {
            call.returned = Some(catch_unwind(AssertUnwindSafe(f)));
        }
        0
    }
    let mut call = Call {
        f: Some(f),
        returned: None,
    };
    // SAFETY: `call` outlives the trampoline call, and `run::<F, T>` reads it
    // as the type it is.
    let code = unsafe { run_start_catching_exit(run::<F, T>, (&raw mut call).cast()) };
    match call.returned {
        Some(Ok(value)) => Ok(value),
        Some(Err(panic)) => std::panic::resume_unwind(panic),
        None => Err(code),
    }
}

pub fn register_last_error_hooks(hooks: Option<LastErrorHooks>) {
    *writing(&LAST_ERROR_HOOKS) = hooks;
}

pub fn register_thread_hooks(hooks: Option<ThreadHooks>) {
    *writing(&THREAD_HOOKS) = hooks;
}

pub fn last_error() -> u32 {
    let hook = *reading(&LAST_ERROR_HOOKS);
    match hook {
        Some(h) => (h.get)(),
        None => FALLBACK_LAST_ERROR.get(),
    }
}

pub fn set_last_error(code: u32) {
    let hook = *reading(&LAST_ERROR_HOOKS);
    match hook {
        Some(h) => (h.set)(code),
        None => FALLBACK_LAST_ERROR.set(code),
    }
}

pub fn current_teb() -> usize {
    CURRENT_TEB.with(Cell::get)
}

pub fn set_current_teb(addr: usize) {
    CURRENT_TEB.with(|c| c.set(addr));
}

pub fn spawn_title_thread<F, T>(
    name: &str,
    stack: usize,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<Result<T, u32>>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    spawn_with_teb(TITLE, name, stack, f)
}

pub fn spawn_with_teb<F, T>(
    class: Class,
    name: &str,
    stack: usize,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<Result<T, u32>>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    pengvin_linux::thread::spawn(class, name, stack, move || {
        let mut life = ThreadLife::enter();
        let ran = run_catching_exit(f);
        if let Err(code) = ran {
            life.exit_code = code;
        }
        ran
    })
}

struct ThreadLife {
    exit_code: u32,
}

impl ThreadLife {
    fn enter() -> Self {
        let (low, high) = current_stack_limits();
        invoke_on_thread_start(GetCurrentThreadId(), low, high);
        Self { exit_code: 0 }
    }
}

impl Drop for ThreadLife {
    fn drop(&mut self) {
        retire_current_thread(self.exit_code);
    }
}

fn invoke_on_thread_start(tid: u32, stack_low: usize, stack_high: usize) {
    let hook = *reading(&THREAD_HOOKS);
    match hook {
        Some(h) => (h.on_thread_start)(tid, stack_low, stack_high),
        None => clear_gs(),
    }
}

pub fn clear_gs() {
    unsafe {
        libc::syscall(
            libc::SYS_arch_prctl,
            0x1001 as libc::c_long,
            0 as libc::c_long,
        )
    };
}

fn invoke_on_thread_exit(tid: u32, exit_code: u32) {
    let hook = *reading(&THREAD_HOOKS);
    if let Some(h) = hook {
        (h.on_thread_exit)(tid, exit_code);
    }
}

const MAX_SUSPEND_SLOTS: usize = 4096;
const SLOT_PENDING_TID: u32 = u32::MAX;
const SLOT_EXITED_TID: u32 = u32::MAX - 1;
/// Tag placed in `siginfo_t.si_value` via `SYS_rt_tgsigqueueinfo` so our
/// `SIGUSR2` handler distinguishes our suspend signal from any foreign
/// `SIGUSR2` (preventing a fast `SuspendThread`+`ResumeThread` race from
/// chaining our signal to a previous handler).
const SUSPEND_SIG_TAG: usize = 0x5633_3253_5553_5044;

/// Linux x86-64 UAPI `siginfo_t` layout for `SI_QUEUE` (`_rt` union member).
#[repr(C)]
struct RtSigInfo {
    si_signo: libc::c_int,
    si_errno: libc::c_int,
    si_code: libc::c_int,
    _pad0: libc::c_int,
    si_pid: libc::pid_t,
    si_uid: libc::uid_t,
    si_value: usize,
    _pad: [u8; 128 - 32],
}

const _: () = assert!(size_of::<RtSigInfo>() == size_of::<libc::siginfo_t>());

struct SuspendSlot {
    tid: AtomicU32,
    count: AtomicU32,
    /// 1 while the thread waits in the handler for its count to fall to 0.
    parked: AtomicU32,
    /// Where the thread was stopped, while `parked`.
    rip: AtomicU64,
    /// 1 once the handler let the thread go on because it was [`midway`]: the signal is to be sent again.
    passed: AtomicU32,
    /// Bumped by each `SuspendThread` transition out of 0 so a timed-out [`await_stop`] never
    /// forces a later suspend to stop [`midway`].
    seq: AtomicU32,
    /// Equal to `seq` (and non-zero) when the thread is to stop wherever it is.
    anywhere: AtomicU32,
}

impl SuspendSlot {
    const fn new() -> Self {
        Self {
            tid: AtomicU32::new(0),
            count: AtomicU32::new(0),
            parked: AtomicU32::new(0),
            rip: AtomicU64::new(0),
            passed: AtomicU32::new(0),
            seq: AtomicU32::new(0),
            anywhere: AtomicU32::new(0),
        }
    }
}

/// The suspend slot of thread `tid`, if it has one.
fn suspend_slot_of(tid: u32) -> Option<usize> {
    let limit = SUSPEND_HIGH_WATER.load(Ordering::Acquire).min(MAX_SUSPEND_SLOTS);
    SUSPEND_SLOTS[..limit]
        .iter()
        .position(|slot| slot.tid.load(Ordering::Acquire) == tid)
}

/// Whether thread `tid` waits in the handler for a `ResumeThread`, parked in slot `idx`.
fn parked_in(idx: usize, tid: u32) -> bool {
    SUSPEND_SLOTS.get(idx).is_some_and(|slot| {
        slot.parked.load(Ordering::SeqCst) == 1 && slot.tid.load(Ordering::Acquire) == tid
    })
}

/// Where the thread of slot `idx` was stopped when it last parked.
fn parked_rip(idx: usize) -> u64 {
    SUSPEND_SLOTS.get(idx).map_or(0, |slot| slot.rip.load(Ordering::Relaxed))
}

/// Queues a `SIGUSR2` carrying `value` to thread `tid` of this process; the errno on failure.
fn queue_sigusr2(tid: u32, value: usize) -> Result<(), i32> {
    let pid = std::process::id() as libc::pid_t;
    let info = RtSigInfo {
        si_signo: libc::SIGUSR2,
        si_errno: 0,
        si_code: libc::SI_QUEUE,
        _pad0: 0,
        si_pid: pid,
        si_uid: pengvin_linux::sys::uid(),
        si_value: value,
        _pad: [0; 128 - 32],
    };
    // SAFETY: a queued signal to a thread of our own process.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_rt_tgsigqueueinfo,
            pid,
            tid as libc::c_int,
            libc::SIGUSR2,
            &info as *const RtSigInfo,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
    }
}

static SUSPEND_SLOTS: [SuspendSlot; MAX_SUSPEND_SLOTS] =
    [const { SuspendSlot::new() }; MAX_SUSPEND_SLOTS];
static SUSPEND_HIGH_WATER: AtomicUsize = AtomicUsize::new(0);
static SUSPEND_SIG_ONCE: Once = Once::new();
static PREV_SIGUSR2_HANDLER: AtomicUsize = AtomicUsize::new(0);
static PREV_SIGUSR2_FLAGS: AtomicI32 = AtomicI32::new(0);

fn alloc_suspend_slot(initial_count: u32) -> Option<usize> {
    for (idx, slot) in SUSPEND_SLOTS.iter().enumerate() {
        if slot
            .tid
            .compare_exchange(0, SLOT_PENDING_TID, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.count.store(initial_count, Ordering::Release);
            slot.passed.store(0, Ordering::Release);
            slot.seq.store(0, Ordering::Release);
            slot.anywhere.store(0, Ordering::Release);
            SUSPEND_HIGH_WATER.fetch_max(idx + 1, Ordering::Release);
            return Some(idx);
        }
    }
    None
}

fn free_suspend_slot(idx: usize) {
    let slot = &SUSPEND_SLOTS[idx];
    slot.count.store(0, Ordering::Release);
    futex::wake(&slot.count, u32::MAX);
    slot.tid.store(0, Ordering::Release);
}

/// Async-signal-safe `SIGUSR2` handler: saves/restores `errno`, parks the
/// signaled thread in raw `SYS_futex(FUTEX_WAIT_PRIVATE)` while its suspend
/// count is > 0 when tagged with [`SUSPEND_SIG_TAG`] or a [`pause`] tag, holds it
/// while a pause that stops it is in force, and chains only foreign `SIGUSR2`
/// signals to any previously installed handler. Either of our signals does both:
/// `SIGUSR2` is not queued twice, so one sent while the other is pending is lost.
/// A thread caught [`midway`] through the allocator is not parked there: [`await_stop`] sends the signal again.
extern "C" fn suspend_signal_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    ucontext: *mut c_void,
) {
    // SAFETY: `__errno_location` is async-signal-safe on Linux/glibc.
    let saved_errno = unsafe { *libc::__errno_location() };
    let is_ours = if !info.is_null() {
        // SAFETY: `info` is the kernel-provided `siginfo_t` for `SA_SIGINFO`.
        let rt = unsafe { &*(info as *const RtSigInfo) };
        rt.si_code == libc::SI_QUEUE
            && (rt.si_value == SUSPEND_SIG_TAG || pause::is_pause(rt.si_value))
    } else {
        false
    };

    if is_ours {
        let tid = pengvin_linux::sys::tid();
        let (rip, mut midway) = if ucontext.is_null() {
            (0, false)
        } else {
            // SAFETY: the kernel's `ucontext_t` for an `SA_SIGINFO` handler.
            let uc = unsafe { &*(ucontext as *const libc::ucontext_t) };
            (
                uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64,
                midway::caught(&uc.uc_mcontext),
            )
        };
        let limit = SUSPEND_HIGH_WATER
            .load(Ordering::Acquire)
            .min(MAX_SUSPEND_SLOTS);
        let own = SUSPEND_SLOTS[..limit]
            .iter()
            .find(|slot| slot.tid.load(Ordering::Acquire) == tid);
        let mut waited = false;
        let mut passed_midway = false;
        loop {
            if let Some(slot) = own {
                let mut c = slot.count.load(Ordering::Acquire);
                let anywhere = slot.anywhere.load(Ordering::SeqCst);
                let stop_here = anywhere != 0 && anywhere == slot.seq.load(Ordering::SeqCst);
                if c > 0 && midway && !stop_here {
                    passed_midway = true;
                    c = 0;
                }
                if c > 0 {
                    // Stopped here now, so here it stays if it is suspended again before it leaves.
                    midway = false;
                    passed_midway = false;
                    slot.rip.store(rip, Ordering::Relaxed);
                    slot.parked.store(1, Ordering::SeqCst);
                    pause::parked();
                    pengvin_linux::wait::pass_wakes_before_suspend(tid);
                    waited = true;
                }
                while c > 0 {
                    // SAFETY: `SYS_futex` is a raw syscall (async-signal-safe)
                    // on `'static` memory.
                    unsafe {
                        libc::syscall(
                            libc::SYS_futex,
                            &slot.count as *const AtomicU32,
                            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                            c,
                            ptr::null::<libc::timespec>(),
                            ptr::null::<u32>(),
                            0u32,
                        );
                    }
                    c = slot.count.load(Ordering::Acquire);
                }
                // Before the pause looks: a pause that counted this thread parked holds it.
                if slot.parked.swap(0, Ordering::SeqCst) == 1
                    && slot.count.load(Ordering::SeqCst) > 0
                {
                    // Suspended again meanwhile, by a thread that may have taken it for parked.
                    continue;
                }
            }
            if !pause::hold(tid, rip) {
                break;
            }
            waited = true;
        }
        if waited {
            // Code may have been rewritten while it waited: no instruction fetched before runs.
            pause::serialize();
        }
        // SAFETY: restore `errno` before returning.
        unsafe { *libc::__errno_location() = saved_errno };
        if passed_midway && let Some(slot) = own {
            slot.passed.store(1, Ordering::SeqCst);
        }
        return;
    }

    // SAFETY: restore `errno` before chaining to foreign handler.
    unsafe { *libc::__errno_location() = saved_errno };
    let prev = PREV_SIGUSR2_HANDLER.load(Ordering::Acquire);
    if prev != 0 && prev != libc::SIG_DFL && prev != libc::SIG_IGN {
        let flags = PREV_SIGUSR2_FLAGS.load(Ordering::Acquire);
        if (flags & libc::SA_SIGINFO) != 0 {
            // SAFETY: `prev` was recorded from an existing `SA_SIGINFO` handler.
            let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut c_void) =
                unsafe { std::mem::transmute(prev) };
            f(sig, info, ucontext);
        } else {
            // SAFETY: `prev` was recorded from an existing simple signal handler.
            let f: extern "C" fn(libc::c_int) = unsafe { std::mem::transmute(prev) };
            f(sig);
        }
    }
}

fn ensure_suspend_signal_handler() {
    SUSPEND_SIG_ONCE.call_once(|| {
        midway::find_allocator();
        // SAFETY: inspect any existing `SIGUSR2` disposition first and store it
        // for chaining before installing our `SA_SIGINFO | SA_RESTART` handler.
        unsafe {
            let mut old_sa: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(libc::SIGUSR2, ptr::null(), &mut old_sa) == 0 {
                PREV_SIGUSR2_FLAGS.store(old_sa.sa_flags, Ordering::Release);
                PREV_SIGUSR2_HANDLER.store(old_sa.sa_sigaction, Ordering::Release);
            }
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = suspend_signal_handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGUSR2, &sa, ptr::null_mut());
        }
    });
}

pub(crate) struct ThreadObj {
    pub(crate) tid: AtomicU32,
    /// The thread's registration in the thread registry, taken on the thread itself
    /// ([`pengvin_linux::thread::current_registration`]): `SetThreadPriority` reaches the registry
    /// only while it is the tid's, so a handle to an exited thread never reaches a later one the
    /// kernel gave its tid.
    registration: AtomicU64,
    suspend_slot: usize,
    running: AtomicBool,
    priority: AtomicI32,
    background: AtomicBool,
    ideal_processor: Mutex<PROCESSOR_NUMBER>,
    description: Mutex<String>,
    pub(crate) waitable: Arc<WaitableObject>,
    startup_ready: AtomicU32,
    start: std::sync::OnceLock<(usize, usize)>,
    pub(crate) apc: crate::apc::ApcQueue,
}

impl ThreadObj {
    fn new(suspend_slot: usize, ideal_processor: PROCESSOR_NUMBER) -> Self {
        Self {
            tid: AtomicU32::new(0),
            registration: AtomicU64::new(pengvin_linux::thread::NO_REGISTRATION),
            suspend_slot,
            running: AtomicBool::new(false),
            priority: AtomicI32::new(THREAD_PRIORITY_NORMAL),
            background: AtomicBool::new(false),
            ideal_processor: Mutex::new(ideal_processor),
            description: Mutex::new(String::new()),
            waitable: Arc::new(WaitableObject::thread()),
            startup_ready: AtomicU32::new(0),
            start: std::sync::OnceLock::new(),
            apc: crate::apc::ApcQueue::new(),
        }
    }

    fn adopt_current(&self) -> u32 {
        let tid = GetCurrentThreadId();
        self.registration.store(
            pengvin_linux::thread::current_registration(),
            Ordering::Release,
        );
        self.tid.store(tid, Ordering::Release);
        SUSPEND_SLOTS[self.suspend_slot]
            .tid
            .store(tid, Ordering::Release);
        tid
    }

    pub(crate) fn exited(&self) -> bool {
        self.waitable.thread_exit_code().is_some()
    }

    fn wait_resumed(&self) {
        futex_wait_while(&SUSPEND_SLOTS[self.suspend_slot].count, |c| c != 0);
    }

    fn signal_exit(&self, exit_code: u32) {
        self.running.store(false, Ordering::Release);
        let slot = &SUSPEND_SLOTS[self.suspend_slot];
        slot.tid.store(SLOT_EXITED_TID, Ordering::Release);
        slot.count.store(0, Ordering::Release);
        futex::wake(&slot.count, u32::MAX);
        self.waitable.signal_thread_exit(exit_code);
    }
}

impl Drop for ThreadObj {
    fn drop(&mut self) {
        free_suspend_slot(self.suspend_slot);
    }
}

fn futex_wait_while(word: &AtomicU32, mut keep: impl FnMut(u32) -> bool) -> u32 {
    loop {
        let value = word.load(Ordering::Acquire);
        if !keep(value) {
            return value;
        }
        let _ = futex::wait(word, value, Deadline::Never);
    }
}

static THREADS_BY_TID: LazyLock<RwLock<HashMap<u32, Arc<ThreadObj>>>> =
    LazyLock::new(Default::default);

fn thread_by_tid(tid: u32) -> Option<Arc<ThreadObj>> {
    reading(&THREADS_BY_TID).get(&tid).cloned()
}

pub(crate) fn current_thread_object() -> Arc<ThreadObj> {
    let tid = GetCurrentThreadId();
    if let Some(obj) = thread_by_tid(tid) {
        return obj;
    }
    let slot = alloc_suspend_slot(0).expect("suspend slot table full");
    let obj = Arc::new(ThreadObj::new(slot, PROCESSOR_NUMBER::default()));
    obj.adopt_current();
    obj.running.store(true, Ordering::Release);
    obj.startup_ready.store(1, Ordering::Release);
    Arc::clone(writing(&THREADS_BY_TID).entry(tid).or_insert(obj))
}

pub(crate) fn resolve_thread_obj(hThread: HANDLE) -> Option<Arc<ThreadObj>> {
    if hThread == CURRENT_THREAD_HANDLE {
        Some(current_thread_object())
    } else {
        lookup_thread_handle(hThread)
    }
}

fn live_thread_obj(hThread: HANDLE) -> Option<Arc<ThreadObj>> {
    resolve_thread_obj(hThread).filter(|obj| !obj.exited())
}

pub extern "win64" fn GetCurrentProcess() -> HANDLE {
    CURRENT_PROCESS_HANDLE
}

pub extern "win64" fn GetCurrentProcessId() -> u32 {
    std::process::id()
}

pub extern "win64" fn GetProcessId(Process: HANDLE) -> u32 {
    if Process == CURRENT_PROCESS_HANDLE {
        GetCurrentProcessId()
    } else {
        fail(ERROR_INVALID_HANDLE, 0)
    }
}

pub extern "win64" fn GetCurrentThread() -> HANDLE {
    CURRENT_THREAD_HANDLE
}

pub extern "win64" fn GetCurrentThreadId() -> u32 {
    CACHED_TID.with(|cell| {
        let cached = cell.get();
        if cached != 0 {
            return cached;
        }
        let tid = pengvin_linux::sys::tid();
        cell.set(tid);
        tid
    })
}

pub extern "win64" fn GetThreadId(Thread: HANDLE) -> u32 {
    if Thread == CURRENT_THREAD_HANDLE {
        return GetCurrentThreadId();
    }
    match lookup_thread_handle(Thread) {
        Some(t) => t.tid.load(Ordering::Acquire),
        None => fail(ERROR_INVALID_HANDLE, 0),
    }
}

pub extern "win64" fn OpenThread(
    _dwDesiredAccess: u32,
    _bInheritHandle: BOOL,
    dwThreadId: u32,
) -> HANDLE {
    guard(ptr::null_mut(), || {
        let obj = if dwThreadId == GetCurrentThreadId() {
            Some(current_thread_object())
        } else {
            thread_by_tid(dwThreadId)
        };
        let obj = obj.ok_or(ERROR_INVALID_PARAMETER)?;
        insert_handle(HandleEntry::Thread(obj)).ok_or(ERROR_NOT_ENOUGH_MEMORY)
    })
}

fn current_stack_limits() -> (usize, usize) {
    pengvin_linux::sys::stack().map_or((0, 0), |stack| (stack.start, stack.end))
}

/// # Safety
///
/// `LowLimit` and `HighLimit` must be writable (or null, in which case that
/// output is skipped).
pub unsafe extern "win64" fn GetCurrentThreadStackLimits(
    LowLimit: *mut usize,
    HighLimit: *mut usize,
) {
    let (low, high) = current_stack_limits();
    // SAFETY: caller guarantees `LowLimit` is writable.
    unsafe { put(LowLimit, low) };
    // SAFETY: caller guarantees `HighLimit` is writable.
    unsafe { put(HighLimit, high) };
}

thread_local! {
    static STACK_GUARANTEE: Cell<u32> = const { Cell::new(0) };
}

/// Remembers the size for the next call to answer and reserves nothing: an exception is given to
/// its handlers on the stack it was raised on, and one raised for want of stack ends the process
/// without reaching them.
///
/// # Safety
///
/// `StackSizeInBytes` must be null or valid to read and write.
pub unsafe extern "win64" fn SetThreadStackGuarantee(StackSizeInBytes: *mut u32) -> BOOL {
    guard(FALSE, || {
        require(!StackSizeInBytes.is_null(), ERROR_INVALID_PARAMETER)?;
        // SAFETY: checked non-null; the caller promises the rest.
        let wanted = unsafe { StackSizeInBytes.read_unaligned() };
        let before = STACK_GUARANTEE.get();
        let (low, high) = current_stack_limits();
        require((wanted as usize) < high - low, ERROR_INVALID_PARAMETER)?;
        STACK_GUARANTEE.set(before.max(wanted));
        // SAFETY: as above.
        unsafe { StackSizeInBytes.write_unaligned(before) };
        Ok(TRUE)
    })
}

const STACK_RESERVE_GRANULARITY: usize = 64 * 1024;
const STACK_COMMIT_RESERVE_ROUNDING: usize = 1024 * 1024;
const UNSET_DEFAULT_STACK_RESERVE: usize = 2 * 1024 * 1024;
/// No thread gets less than this, whatever it asks for: Wine's floor
/// (`virtual_alloc_thread_stack`, dlls/ntdll/unix/virtual.c). See
/// [`stack_reserve_for`].
const STACK_RESERVE_FLOOR: usize = 1024 * 1024;

static DEFAULT_STACK_RESERVE: AtomicUsize = AtomicUsize::new(0);

pub fn set_default_stack_reserve(bytes: usize) {
    let rounded = bytes
        .checked_next_multiple_of(STACK_RESERVE_GRANULARITY)
        .unwrap_or(usize::MAX & !(STACK_RESERVE_GRANULARITY - 1));
    DEFAULT_STACK_RESERVE.store(rounded, Ordering::Release);
}

pub fn default_stack_reserve() -> usize {
    match DEFAULT_STACK_RESERVE.load(Ordering::Acquire) {
        0 => UNSET_DEFAULT_STACK_RESERVE,
        n => n,
    }
}

/// Windows' stack reserve rule (a commit at or above the default becomes a 1 MiB-rounded reserve,
/// then 64 KiB rounding), plus Wine's 1 MiB floor ([`STACK_RESERVE_FLOOR`]): HLE and Vulkan driver code run on these threads.
fn stack_reserve_for(dw_stack_size: usize, flags: u32, default_reserve: usize) -> Option<usize> {
    let reserve = if flags & STACK_SIZE_PARAM_IS_A_RESERVATION != 0 && dw_stack_size != 0 {
        dw_stack_size
    } else if dw_stack_size >= default_reserve {
        dw_stack_size.checked_next_multiple_of(STACK_COMMIT_RESERVE_ROUNDING)?
    } else {
        default_reserve
    };
    reserve
        .checked_next_multiple_of(STACK_RESERVE_GRANULARITY)
        .map(|r| r.max(STACK_RESERVE_FLOOR))
}

/// # Safety
///
/// `lpStartAddress` must be a valid callable `win64` thread entrypoint,
/// `lpParameter` must remain valid as required by that entrypoint, and
/// `lpThreadId` (if non-null) must be writable.
pub unsafe extern "win64" fn CreateThread(
    _lpThreadAttributes: *const c_void,
    dwStackSize: usize,
    lpStartAddress: LPTHREAD_START_ROUTINE,
    lpParameter: *mut c_void,
    dwCreationFlags: u32,
    lpThreadId: *mut u32,
) -> HANDLE {
    let mut attempt = 0u32;
    loop {
        // SAFETY: forwarding the caller's arguments.
        let handle = unsafe {
            create_thread_with(
                dwStackSize,
                lpStartAddress,
                lpParameter,
                dwCreationFlags,
                lpThreadId,
                ThreadStartAttrs::default(),
            )
        };
        if !handle.is_null() {
            return handle;
        }
        let error = last_error();
        if error != ERROR_NOT_ENOUGH_MEMORY || attempt >= 2 {
            if attempt > 0 || error == ERROR_NOT_ENOUGH_MEMORY {
                tracing::error!(
                    error,
                    stack = dwStackSize,
                    attempt,
                    "CreateThread: the title's thread could not be started"
                );
            }
            return handle;
        }
        attempt += 1;
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[derive(Clone, Copy, Default)]
struct ThreadStartAttrs {
    affinity_mask: Option<usize>,
    ideal_processor: Option<PROCESSOR_NUMBER>,
}

const STARTUP_FAILED: u32 = 2;

/// # Safety
///
/// Same requirements as [`CreateThread`].
unsafe fn create_thread_with(
    dwStackSize: usize,
    lpStartAddress: LPTHREAD_START_ROUTINE,
    lpParameter: *mut c_void,
    dwCreationFlags: u32,
    lpThreadId: *mut u32,
    start_attrs: ThreadStartAttrs,
) -> HANDLE {
    guard(ptr::null_mut(), || {
        let start_fn = lpStartAddress.ok_or(ERROR_INVALID_PARAMETER)?;
        let stack = stack_reserve_for(dwStackSize, dwCreationFlags, default_stack_reserve())
            .ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        let suspended = (dwCreationFlags & CREATE_SUSPENDED) != 0;
        let slot = alloc_suspend_slot(u32::from(suspended)).ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        let obj = Arc::new(ThreadObj::new(
            slot,
            start_attrs.ideal_processor.unwrap_or_default(),
        ));
        let handle =
            insert_handle(HandleEntry::Thread(Arc::clone(&obj))).ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        let param_raw = lpParameter as usize;
        let _ = obj.start.set((start_fn as usize, param_raw));
        let affinity_mask = start_attrs.affinity_mask;
        let child_obj = Arc::clone(&obj);
        let spawned = pengvin_linux::thread::spawn(TITLE, "title thread", stack, move || {
            if let Some(mask) = affinity_mask
                && !set_affinity_mask_tid(0, mask)
            {
                child_obj
                    .startup_ready
                    .store(STARTUP_FAILED, Ordering::Release);
                futex::wake(&child_obj.startup_ready, 1);
                return;
            }
            let tid = child_obj.adopt_current();
            writing(&THREADS_BY_TID).insert(tid, Arc::clone(&child_obj));
            child_obj.startup_ready.store(1, Ordering::Release);
            futex::wake(&child_obj.startup_ready, 1);
            child_obj.wait_resumed();
            // Dekker-pair with `SuspendThread` (`SeqCst` on both sides): publish
            // `running = true` before re-checking `suspend_counter`. If a concurrent
            // `SuspendThread` incremented `count` (`SeqCst`) and observed `running == false`
            // (`SeqCst`), skipping `SIGUSR2`, this re-check observes `count > 0` and parks.
            child_obj.running.store(true, Ordering::SeqCst);
            let suspend_counter = &SUSPEND_SLOTS[child_obj.suspend_slot].count;
            loop {
                let c = suspend_counter.load(Ordering::SeqCst);
                if c == 0 {
                    break;
                }
                let _ = futex::wait(suspend_counter, c, Deadline::Never);
            }
            let mut life = ThreadLife::enter();
            // SAFETY: `run_start_catching_exit` installs a `_setjmp` landing pad
            // for `ExitThread` before invoking `start_fn`.
            life.exit_code = unsafe { run_start_catching_exit(start_fn, param_raw as *mut c_void) };
        });
        let started = match spawned {
            Err(_) => Err(ERROR_NOT_ENOUGH_MEMORY),
            Ok(_) if futex_wait_while(&obj.startup_ready, |ready| ready == 0) == STARTUP_FAILED => {
                Err(ERROR_INVALID_PARAMETER)
            }
            Ok(_) => Ok(()),
        };
        if let Err(code) = started {
            let _ = CloseHandle(handle);
            return Err(code);
        }
        // SAFETY: caller guarantees `lpThreadId` is writable.
        unsafe { put(lpThreadId, obj.tid.load(Ordering::Acquire)) };
        Ok(handle)
    })
}

/// # Safety
///
/// Same requirements as [`CreateThread`]; `lpAttributeList` must be null or a
/// list built by [`InitializeProcThreadAttributeList`] /
/// [`UpdateProcThreadAttribute`] whose values are still readable.
pub unsafe extern "win64" fn CreateRemoteThreadEx(
    hProcess: HANDLE,
    _lpThreadAttributes: *const c_void,
    dwStackSize: usize,
    lpStartAddress: LPTHREAD_START_ROUTINE,
    lpParameter: *mut c_void,
    dwCreationFlags: u32,
    lpAttributeList: *const c_void,
    lpThreadId: *mut u32,
) -> HANDLE {
    if hProcess != CURRENT_PROCESS_HANDLE && !hProcess.is_null() {
        return fail(ERROR_ACCESS_DENIED, ptr::null_mut());
    }
    // SAFETY: caller guarantees `lpAttributeList` is null or a built list.
    match unsafe { thread_start_attrs(lpAttributeList) } {
        // SAFETY: forwarding caller's arguments.
        Ok(attrs) => unsafe {
            create_thread_with(
                dwStackSize,
                lpStartAddress,
                lpParameter,
                dwCreationFlags,
                lpThreadId,
                attrs,
            )
        },
        Err(code) => fail(code, ptr::null_mut()),
    }
}

/// Jumping back to the trampoline skips intermediate Rust frames without dropping them: HLE code
/// must not hold lock guards or other `Drop` resources across a path that calls `ExitThread`.
pub extern "win64" fn ExitThread(dwExitCode: u32) -> ! {
    let frame = EXIT_FRAME_CTX.with(Cell::get);
    if !frame.is_null() {
        // SAFETY: `frame` was populated by `pengvin_win32_thread_enter` above
        // us on this thread's stack.
        unsafe { pengvin_win32_thread_exit(frame, dwExitCode) };
    }
    retire_current_thread(dwExitCode);
    // `pthread_exit` does not come back through the registration's guard: leave the registry here.
    pengvin_linux::thread::forget_current();
    // SAFETY: terminates only the calling external thread.
    unsafe { libc::pthread_exit(dwExitCode as usize as *mut c_void) };
}

pub extern "win64" fn ExitProcess(uExitCode: u32) -> ! {
    std::process::exit(uExitCode as i32)
}

/// # Safety
///
/// `lpExitCode` must be null or point to a writable `u32`.
pub unsafe extern "win64" fn GetExitCodeThread(hThread: HANDLE, lpExitCode: *mut u32) -> BOOL {
    guard(FALSE, || {
        require(!lpExitCode.is_null(), ERROR_INVALID_PARAMETER)?;
        let obj = resolve_thread_obj(hThread).ok_or(ERROR_INVALID_HANDLE)?;
        let code = obj.waitable.thread_exit_code().unwrap_or(STILL_ACTIVE);
        // SAFETY: caller guarantees `lpExitCode` is writable.
        unsafe { lpExitCode.write_unaligned(code) };
        Ok(TRUE)
    })
}

pub extern "win64" fn SuspendThread(hThread: HANDLE) -> u32 {
    let Some(obj) = live_thread_obj(hThread) else {
        return fail(ERROR_INVALID_HANDLE, u32::MAX);
    };
    let prev = SUSPEND_SLOTS[obj.suspend_slot]
        .count
        .fetch_add(1, Ordering::SeqCst);
    let target_tid = obj.tid.load(Ordering::Acquire);
    if target_tid == GetCurrentThreadId() {
        obj.wait_resumed();
        return prev;
    }
    if prev == 0 && obj.running.load(Ordering::SeqCst) {
        ensure_suspend_signal_handler();
        await_stop(&obj, target_tid);
    }
    prev
}

/// Sends the suspend signal to `obj`'s thread `tid`, and again each time it caught the thread
/// [`midway`], until the thread is stopped, resumed or gone. After [`STOP_WAIT`] it stops wherever
/// it is.
fn await_stop(obj: &ThreadObj, tid: u32) {
    /// Far longer than any stay in the allocator. A read that waits for its data is taken for one,
    /// and gets here.
    const STOP_WAIT: Duration = Duration::from_millis(100);
    /// Looks that only yield, before the first that sleeps.
    const YIELDS: u32 = 64;

    let slot = &SUSPEND_SLOTS[obj.suspend_slot];
    let seq = loop {
        let next = slot.seq.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        if next != 0 {
            break next;
        }
    };
    slot.passed.store(0, Ordering::SeqCst);
    let deadline = Instant::now() + STOP_WAIT;
    let mut sent = queue_sigusr2(tid, SUSPEND_SIG_TAG);
    for look in 0u32.. {
        let stopped =
            slot.parked.load(Ordering::SeqCst) == 1 || slot.count.load(Ordering::SeqCst) == 0;
        if stopped || sent == Err(libc::ESRCH) || obj.waitable.thread_exit_code().is_some() {
            return;
        }
        if Instant::now() >= deadline {
            if slot.seq.load(Ordering::SeqCst) == seq {
                slot.anywhere.store(seq, Ordering::SeqCst);
                let _ = queue_sigusr2(tid, SUSPEND_SIG_TAG);
            }
            return;
        }
        if slot.passed.swap(0, Ordering::SeqCst) == 1 || sent.is_err() {
            // Let the thread leave the signal handler and finish the libc call before signalling again.
            std::thread::sleep(Duration::from_micros(20));
            if slot.parked.load(Ordering::SeqCst) == 1
                || slot.count.load(Ordering::SeqCst) == 0
                || obj.waitable.thread_exit_code().is_some()
            {
                return;
            }
            sent = queue_sigusr2(tid, SUSPEND_SIG_TAG);
            continue;
        }
        if look < YIELDS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
}

pub extern "win64" fn ResumeThread(hThread: HANDLE) -> u32 {
    let Some(obj) = live_thread_obj(hThread) else {
        return fail(ERROR_INVALID_HANDLE, u32::MAX);
    };
    let slot = &SUSPEND_SLOTS[obj.suspend_slot];
    let mut cur = slot.count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        match slot
            .count
            .compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::Relaxed)
        {
            Ok(_) => {
                if cur == 1 {
                    slot.anywhere.store(0, Ordering::SeqCst);
                    futex::wake(&slot.count, u32::MAX);
                }
                return cur;
            }
            Err(next) => cur = next,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GROUP_AFFINITY {
    pub Mask: usize,
    pub Group: u16,
    pub Reserved: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PROCESSOR_NUMBER {
    pub Group: u16,
    pub Number: u8,
    pub Reserved: u8,
}

pub fn start_of(hThread: HANDLE) -> Option<(usize, usize)> {
    live_thread_obj(hThread)?.start.get().copied()
}

pub fn linux_tid(hThread: HANDLE) -> Option<libc::pid_t> {
    if hThread == CURRENT_THREAD_HANDLE {
        Some(0)
    } else {
        live_thread_obj(hThread).map(|obj| obj.tid.load(Ordering::Acquire) as libc::pid_t)
    }
}

fn get_affinity_mask_tid(tid: libc::pid_t) -> Option<usize> {
    pengvin_linux::sys::affinity(tid)
        .ok()
        .map(|mask| mask[0] as usize)
}

fn set_affinity_mask_tid(tid: libc::pid_t, mask: usize) -> bool {
    if mask == 0 {
        return false;
    }
    let mut set: pengvin_linux::sys::CpuMask = [0; _];
    set[0] = mask as u64;
    if pengvin_linux::sys::set_affinity(tid, &set).is_ok() {
        return true;
    }
    let allowed = pengvin_linux::cpu::host()
        .1
        .all()
        .iter()
        .filter(|&cpu| cpu < 64)
        .fold(0u64, |bits, cpu| bits | 1 << cpu);
    let chosen = match allowed & mask as u64 {
        0 => allowed,
        some => some,
    };
    if chosen == 0 {
        return false;
    }
    set[0] = chosen;
    pengvin_linux::sys::set_affinity(tid, &set).is_ok()
}

fn affinity_of(hThread: HANDLE) -> Result<(libc::pid_t, usize), u32> {
    let tid = linux_tid(hThread).ok_or(ERROR_INVALID_HANDLE)?;
    Ok((tid, get_affinity_mask_tid(tid).ok_or(ERROR_INVALID_HANDLE)?))
}

fn replace_affinity(hThread: HANDLE, mask: usize) -> Result<usize, u32> {
    let (tid, previous) = affinity_of(hThread)?;
    require(set_affinity_mask_tid(tid, mask), ERROR_INVALID_PARAMETER)?;
    Ok(previous)
}

pub extern "win64" fn SetThreadAffinityMask(hThread: HANDLE, dwThreadAffinityMask: usize) -> usize {
    guard(0, || replace_affinity(hThread, dwThreadAffinityMask))
}

/// # Safety
///
/// `GroupAffinity` must be null or point to a writable [`GROUP_AFFINITY`].
pub unsafe extern "win64" fn GetThreadGroupAffinity(
    hThread: HANDLE,
    GroupAffinity: *mut GROUP_AFFINITY,
) -> BOOL {
    guard(FALSE, || {
        require(!GroupAffinity.is_null(), ERROR_INVALID_PARAMETER)?;
        let (_, mask) = affinity_of(hThread)?;
        let affinity = GROUP_AFFINITY {
            Mask: mask,
            ..Default::default()
        };
        // SAFETY: caller guarantees `GroupAffinity` is writable.
        unsafe { GroupAffinity.write_unaligned(affinity) };
        Ok(TRUE)
    })
}

/// # Safety
///
/// `GroupAffinity` must be readable and `PreviousGroupAffinity` (if non-null)
/// must be writable.
pub unsafe extern "win64" fn SetThreadGroupAffinity(
    hThread: HANDLE,
    GroupAffinity: *const GROUP_AFFINITY,
    PreviousGroupAffinity: *mut GROUP_AFFINITY,
) -> BOOL {
    guard(FALSE, || {
        require(!GroupAffinity.is_null(), ERROR_INVALID_PARAMETER)?;
        // SAFETY: caller guarantees `GroupAffinity` is readable.
        let asked = unsafe { GroupAffinity.read_unaligned() };
        require(asked.Group == 0 && asked.Mask != 0, ERROR_INVALID_PARAMETER)?;
        let mask = replace_affinity(hThread, asked.Mask)?;
        let previous = GROUP_AFFINITY {
            Mask: mask,
            ..Default::default()
        };
        // SAFETY: caller guarantees `PreviousGroupAffinity` is writable.
        unsafe { put(PreviousGroupAffinity, previous) };
        Ok(TRUE)
    })
}

/// # Safety
///
/// `lpIdealProcessor` must be readable and `lpPreviousIdealProcessor` (if
/// non-null) must be writable.
pub unsafe extern "win64" fn SetThreadIdealProcessorEx(
    hThread: HANDLE,
    lpIdealProcessor: *const PROCESSOR_NUMBER,
    lpPreviousIdealProcessor: *mut PROCESSOR_NUMBER,
) -> BOOL {
    guard(FALSE, || {
        require(!lpIdealProcessor.is_null(), ERROR_INVALID_PARAMETER)?;
        let obj = resolve_thread_obj(hThread).ok_or(ERROR_INVALID_HANDLE)?;
        // SAFETY: caller guarantees `lpIdealProcessor` is readable.
        let ideal = unsafe { lpIdealProcessor.read_unaligned() };
        let previous = std::mem::replace(&mut *locked(&obj.ideal_processor), ideal);
        // SAFETY: caller guarantees `lpPreviousIdealProcessor` is writable.
        unsafe { put(lpPreviousIdealProcessor, previous) };
        Ok(TRUE)
    })
}

/// Not levels: the calling thread enters or leaves background processing and
/// keeps its level.
const THREAD_MODE_BACKGROUND_BEGIN: i32 = 0x0001_0000;
const THREAD_MODE_BACKGROUND_END: i32 = 0x0002_0000;

fn set_background_mode(hThread: HANDLE, enter: bool) -> Result<(), u32> {
    let obj = resolve_thread_obj(hThread).ok_or(ERROR_INVALID_HANDLE)?;
    require(
        obj.tid.load(Ordering::Acquire) == GetCurrentThreadId(),
        ERROR_INVALID_PARAMETER,
    )?;
    let refused = if enter {
        ERROR_THREAD_MODE_ALREADY_BACKGROUND
    } else {
        ERROR_THREAD_MODE_NOT_BACKGROUND
    };
    require(
        obj.background.swap(enter, Ordering::AcqRel) != enter,
        refused,
    )
}

pub extern "win64" fn SetThreadPriority(hThread: HANDLE, nPriority: i32) -> BOOL {
    guard(FALSE, || {
        if matches!(
            nPriority,
            THREAD_MODE_BACKGROUND_BEGIN | THREAD_MODE_BACKGROUND_END
        ) {
            set_background_mode(hThread, nPriority == THREAD_MODE_BACKGROUND_BEGIN)?;
            return Ok(TRUE);
        }
        require(matches!(nPriority, -15..=15), ERROR_INVALID_PARAMETER)?;
        let obj = resolve_thread_obj(hThread).ok_or(ERROR_INVALID_HANDLE)?;
        obj.priority.store(nPriority, Ordering::Release);
        pengvin_linux::thread::set_title_priority(
            obj.tid.load(Ordering::Acquire),
            obj.registration.load(Ordering::Acquire),
            nPriority,
        );
        Ok(TRUE)
    })
}

pub extern "win64" fn GetThreadPriority(hThread: HANDLE) -> i32 {
    match resolve_thread_obj(hThread) {
        Some(obj) => obj.priority.load(Ordering::Acquire),
        None => fail(ERROR_INVALID_HANDLE, THREAD_PRIORITY_ERROR_RETURN),
    }
}

/// # Safety
///
/// `lpThreadDescription` must be null or a NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn SetThreadDescription(
    hThread: HANDLE,
    lpThreadDescription: *const u16,
) -> HRESULT {
    let Some(obj) = resolve_thread_obj(hThread) else {
        return E_INVALIDARG;
    };
    // SAFETY: caller guarantees `lpThreadDescription` is null or NUL-terminated UTF-16.
    let desc = unsafe { object_name(lpThreadDescription) }.unwrap_or_default();
    *locked(&obj.description) = desc.clone();
    pengvin_probe::name(
        pengvin_probe::NAME_THREAD,
        u64::from(obj.tid.load(Ordering::Acquire)),
        &desc,
    );
    let bytes = desc.as_bytes();
    let clean: Vec<u8> = bytes[..bytes.len().min(15)]
        .iter()
        .copied()
        .filter(|&b| b != 0)
        .collect();
    if let Ok(cstr) = CString::new(clean) {
        let tid = obj.tid.load(Ordering::Acquire);
        if tid != 0 && !obj.exited() {
            if tid == GetCurrentThreadId() {
                // SAFETY: `PR_SET_NAME` copies up to 15 bytes from a NUL-terminated string.
                unsafe {
                    libc::prctl(
                        libc::PR_SET_NAME,
                        cstr.as_ptr() as libc::c_ulong,
                        0 as libc::c_ulong,
                        0 as libc::c_ulong,
                        0 as libc::c_ulong,
                    );
                }
            } else {
                // Open `/proc/self/task/{tid}/comm` under `THREADS_BY_TID` read lock so the
                // target cannot finish exiting (and have its TID recycled) before the fd binds
                // to the task, then drop the lock before writing.
                let comm = {
                    let live = reading(&THREADS_BY_TID);
                    if live.get(&tid).is_some_and(|cur| Arc::ptr_eq(cur, &obj)) {
                        std::fs::OpenOptions::new()
                            .write(true)
                            .open(format!("/proc/self/task/{tid}/comm"))
                            .ok()
                    } else {
                        None
                    }
                };
                if let Some(mut file) = comm {
                    let _ = std::io::Write::write_all(&mut file, cstr.as_bytes_with_nul());
                }
            }
        }
    }
    S_OK
}

pub fn description_for_tid(tid: u32) -> Option<String> {
    let description = locked(&thread_by_tid(tid)?.description).clone();
    (!description.is_empty()).then_some(description)
}

pub extern "win64" fn SetProcessPriorityBoost(
    hProcess: HANDLE,
    _bDisablePriorityBoost: BOOL,
) -> BOOL {
    if hProcess != CURRENT_PROCESS_HANDLE && !hProcess.is_null() {
        return fail(ERROR_INVALID_HANDLE, FALSE);
    }
    TRUE
}

const MAX_TLS_SLOTS: usize = 1088; // Windows: 64 direct + 1024 expansion slots.
const MAX_FLS_SLOTS: usize = 1024;

#[derive(Clone, Copy)]
struct LocalSlot {
    value: *mut c_void,
    generation: u32,
}

impl LocalSlot {
    const EMPTY: Self = Self {
        value: ptr::null_mut(),
        generation: 0,
    };
}

/// Odd generation = allocated; even generation = free.
static TLS_GENERATIONS: [AtomicU32; MAX_TLS_SLOTS] = [const { AtomicU32::new(0) }; MAX_TLS_SLOTS];
static TLS_ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static TLS_VALUES: RefCell<Vec<LocalSlot>> = const { RefCell::new(Vec::new()) };
}

type LocalValues = std::thread::LocalKey<RefCell<Vec<LocalSlot>>>;

fn claim_local(generations: &[AtomicU32]) -> Option<u32> {
    let (idx, slot) = generations
        .iter()
        .enumerate()
        .find(|(_, slot)| (slot.load(Ordering::Relaxed) & 1) == 0)?;
    slot.fetch_add(1, Ordering::Release);
    Some(idx as u32)
}

fn release_local(generations: &[AtomicU32], index: u32) -> Option<u32> {
    let slot = generations.get(index as usize)?;
    let generation = slot.load(Ordering::Relaxed);
    if (generation & 1) == 0 {
        return None;
    }
    // Advance to the next even generation so any thread holding a cached value
    // from this allocation will observe a mismatch if the slot is reused.
    slot.store(generation.wrapping_add(1), Ordering::Release);
    Some(generation)
}

fn local_value(generations: &[AtomicU32], values: &'static LocalValues, index: u32) -> *mut c_void {
    let Some(slot) = generations.get(index as usize) else {
        return fail(ERROR_INVALID_PARAMETER, ptr::null_mut());
    };
    let generation = slot.load(Ordering::Acquire);
    set_last_error(ERROR_SUCCESS);
    if (generation & 1) == 0 {
        return ptr::null_mut();
    }
    values.with(|vals| {
        let vals = vals.borrow();
        match vals.get(index as usize) {
            Some(entry) if entry.generation == generation => entry.value,
            _ => ptr::null_mut(),
        }
    })
}

fn set_local_value(
    generations: &[AtomicU32],
    values: &'static LocalValues,
    index: u32,
    value: *mut c_void,
) -> BOOL {
    let idx = index as usize;
    let generation = generations
        .get(idx)
        .map_or(0, |slot| slot.load(Ordering::Acquire));
    if (generation & 1) == 0 {
        return fail(ERROR_INVALID_PARAMETER, FALSE);
    }
    values.with(|vals| {
        let mut vals = vals.borrow_mut();
        if vals.len() <= idx {
            vals.resize(idx + 1, LocalSlot::EMPTY);
        }
        vals[idx] = LocalSlot { value, generation };
    });
    TRUE
}

pub extern "win64" fn TlsAlloc() -> u32 {
    let _g = locked(&TLS_ALLOC_LOCK);
    claim_local(&TLS_GENERATIONS)
        .unwrap_or_else(|| fail(ERROR_NOT_ENOUGH_MEMORY, TLS_OUT_OF_INDEXES))
}

pub extern "win64" fn TlsFree(dwTlsIndex: u32) -> BOOL {
    let _g = locked(&TLS_ALLOC_LOCK);
    match release_local(&TLS_GENERATIONS, dwTlsIndex) {
        Some(_) => TRUE,
        None => fail(ERROR_INVALID_PARAMETER, FALSE),
    }
}

pub extern "win64" fn TlsGetValue(dwTlsIndex: u32) -> *mut c_void {
    local_value(&TLS_GENERATIONS, &TLS_VALUES, dwTlsIndex)
}

pub extern "win64" fn TlsSetValue(dwTlsIndex: u32, lpTlsValue: *mut c_void) -> BOOL {
    set_local_value(&TLS_GENERATIONS, &TLS_VALUES, dwTlsIndex, lpTlsValue)
}

static FLS_CALLBACKS: Mutex<[PFLS_CALLBACK_FUNCTION; MAX_FLS_SLOTS]> =
    Mutex::new([None; MAX_FLS_SLOTS]);
static FLS_GENERATIONS: [AtomicU32; MAX_FLS_SLOTS] = [const { AtomicU32::new(0) }; MAX_FLS_SLOTS];

thread_local! {
    static FLS_VALUES: RefCell<Vec<LocalSlot>> = const { RefCell::new(Vec::new()) };
}

/// # Safety
///
/// `lpCallback`, if `Some`, must be a valid `win64` FLS destructor callback.
pub unsafe extern "win64" fn FlsAlloc(lpCallback: PFLS_CALLBACK_FUNCTION) -> u32 {
    let mut callbacks = locked(&FLS_CALLBACKS);
    let Some(idx) = claim_local(&FLS_GENERATIONS) else {
        return fail(ERROR_NOT_ENOUGH_MEMORY, FLS_OUT_OF_INDEXES);
    };
    callbacks[idx as usize] = lpCallback;
    idx
}

pub extern "win64" fn FlsFree(dwFlsIndex: u32) -> BOOL {
    let idx = dwFlsIndex as usize;
    let (old_gen, callback) = {
        let mut callbacks = locked(&FLS_CALLBACKS);
        let Some(old_gen) = release_local(&FLS_GENERATIONS, dwFlsIndex) else {
            return fail(ERROR_INVALID_PARAMETER, FALSE);
        };
        (old_gen, callbacks[idx].take())
    };
    let val = FLS_VALUES.with(|vals| {
        let mut vals = vals.borrow_mut();
        match vals.get_mut(idx) {
            Some(entry) if entry.generation == old_gen => {
                std::mem::replace(entry, LocalSlot::EMPTY).value
            }
            _ => ptr::null_mut(),
        }
    });
    if !val.is_null()
        && let Some(cb) = callback
    {
        // SAFETY: invoking caller-registered FLS destructor on non-null value.
        unsafe { cb(val) };
    }
    TRUE
}

pub extern "win64" fn FlsGetValue(dwFlsIndex: u32) -> *mut c_void {
    local_value(&FLS_GENERATIONS, &FLS_VALUES, dwFlsIndex)
}

pub extern "win64" fn FlsSetValue(dwFlsIndex: u32, lpFlsData: *mut c_void) -> BOOL {
    set_local_value(&FLS_GENERATIONS, &FLS_VALUES, dwFlsIndex, lpFlsData)
}

fn run_fls_callbacks_for_current_thread() {
    let snapshot: Vec<(usize, *mut c_void, u32)> = FLS_VALUES.with(|vals| {
        let mut vals = vals.borrow_mut();
        let mut out = Vec::new();
        for (idx, entry) in vals.iter_mut().enumerate() {
            if !entry.value.is_null() && (entry.generation & 1) == 1 {
                out.push((idx, entry.value, entry.generation));
                *entry = LocalSlot::EMPTY;
            }
        }
        out
    });
    if snapshot.is_empty() {
        return;
    }
    let callbacks: Vec<(PFLS_CALLBACK_FUNCTION, *mut c_void)> = {
        let registered = locked(&FLS_CALLBACKS);
        snapshot
            .into_iter()
            .filter_map(|(idx, val, generation)| {
                (FLS_GENERATIONS[idx].load(Ordering::Relaxed) == generation)
                    .then_some((registered[idx], val))
            })
            .collect()
    };
    for (cb, val) in callbacks {
        if let Some(cb) = cb {
            // SAFETY: invoking caller-registered FLS destructor on thread exit.
            unsafe { cb(val) };
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SYSTEM_INFO {
    pub wProcessorArchitecture: u16,
    pub wReserved: u16,
    pub dwPageSize: u32,
    pub lpMinimumApplicationAddress: *mut c_void,
    pub lpMaximumApplicationAddress: *mut c_void,
    pub dwActiveProcessorMask: usize,
    pub dwNumberOfProcessors: u32,
    pub dwProcessorType: u32,
    pub dwAllocationGranularity: u32,
    pub wProcessorLevel: u16,
    pub wProcessorRevision: u16,
}

const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
const PROCESSOR_AMD_X8664: u32 = 8664;

/// # Safety
///
/// `lpSystemInfo` must be null or point to a writable [`SYSTEM_INFO`].
pub unsafe extern "win64" fn GetNativeSystemInfo(lpSystemInfo: *mut SYSTEM_INFO) {
    if lpSystemInfo.is_null() {
        return;
    }
    let ncpus = online_cpu_count();
    let info = SYSTEM_INFO {
        wProcessorArchitecture: PROCESSOR_ARCHITECTURE_AMD64,
        wReserved: 0,
        dwPageSize: 4096,
        lpMinimumApplicationAddress: 0x0001_0000usize as *mut c_void,
        lpMaximumApplicationAddress: 0x0000_7FFF_FFFE_FFFFusize as *mut c_void,
        dwActiveProcessorMask: full_cpu_mask(ncpus),
        dwNumberOfProcessors: ncpus as u32,
        dwProcessorType: PROCESSOR_AMD_X8664,
        dwAllocationGranularity: 65536,
        wProcessorLevel: 6,
        wProcessorRevision: 0,
    };
    // SAFETY: caller guarantees `lpSystemInfo` is writable.
    unsafe { lpSystemInfo.write_unaligned(info) };
}

pub extern "win64" fn IsProcessorFeaturePresent(ProcessorFeature: u32) -> BOOL {
    let supported = match ProcessorFeature {
        2 => true,
        3 => std::arch::is_x86_feature_detected!("mmx"),
        6 => std::arch::is_x86_feature_detected!("sse"),
        8 => true,
        9 => true,
        10 => std::arch::is_x86_feature_detected!("sse2"),
        12 => true,
        13 => std::arch::is_x86_feature_detected!("sse3"),
        14 => std::arch::is_x86_feature_detected!("cmpxchg16b"),
        17 => std::arch::is_x86_feature_detected!("xsave"),
        23 => true,
        28 => std::arch::is_x86_feature_detected!("rdrand"),
        32 => true,
        36 => std::arch::is_x86_feature_detected!("ssse3"),
        37 => std::arch::is_x86_feature_detected!("sse4.1"),
        38 => std::arch::is_x86_feature_detected!("sse4.2"),
        39 => std::arch::is_x86_feature_detected!("avx"),
        40 => std::arch::is_x86_feature_detected!("avx2"),
        _ => false,
    };
    BOOL::from(supported)
}

pub extern "win64" fn FlushProcessWriteBuffers() {
    if !pengvin_linux::sys::process_barrier() {
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MEMORYSTATUSEX {
    pub dwLength: u32,
    pub dwMemoryLoad: u32,
    pub ullTotalPhys: u64,
    pub ullAvailPhys: u64,
    pub ullTotalPageFile: u64,
    pub ullAvailPageFile: u64,
    pub ullTotalVirtual: u64,
    pub ullAvailVirtual: u64,
    pub ullAvailExtendedVirtual: u64,
}

const _: () = assert!(size_of::<MEMORYSTATUSEX>() == 64);

fn parse_proc_meminfo_bytes() -> Option<(u64, u64, u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_total = None;
    let mut mem_avail = None;
    let mut swap_total = 0u64;
    let mut swap_free = 0u64;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let kib = rest
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let bytes = kib.saturating_mul(1024);
        match key {
            "MemTotal" => mem_total = Some(bytes),
            "MemAvailable" => mem_avail = Some(bytes),
            "SwapTotal" => swap_total = bytes,
            "SwapFree" => swap_free = bytes,
            _ => {}
        }
    }
    let total = mem_total?;
    let avail = mem_avail.unwrap_or(total);
    Some((
        total,
        avail,
        total.saturating_add(swap_total),
        avail.saturating_add(swap_free),
    ))
}

/// # Safety
///
/// `lpBuffer` must be null or point to a writable [`MEMORYSTATUSEX`] whose
/// `dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
pub unsafe extern "win64" fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> BOOL {
    pengvin_probe::tally!("memory: the title asks GlobalMemoryStatusEx", 1);
    // SAFETY: caller guarantees `lpBuffer` is readable/writable.
    let sized = !lpBuffer.is_null()
        && unsafe { (*lpBuffer).dwLength } as usize == size_of::<MEMORYSTATUSEX>();
    if !sized {
        return fail(ERROR_INVALID_PARAMETER, FALSE);
    }
    let (total_phys, avail_phys, total_page, avail_page) =
        parse_proc_meminfo_bytes().unwrap_or((16 << 30, 8 << 30, 16 << 30, 8 << 30));
    let load = (total_phys.saturating_sub(avail_phys))
        .saturating_mul(100)
        .checked_div(total_phys)
        .unwrap_or(0)
        .min(100) as u32;
    const USER_VA: u64 = 1u64 << 47;
    let out = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: load,
        ullTotalPhys: total_phys,
        ullAvailPhys: avail_phys,
        ullTotalPageFile: total_page,
        ullAvailPageFile: avail_page,
        ullTotalVirtual: USER_VA,
        ullAvailVirtual: USER_VA,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: caller guarantees `lpBuffer` is writable.
    unsafe { lpBuffer.write_unaligned(out) };
    TRUE
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct STARTUPINFOW {
    pub cb: u32,
    pub lpReserved: *mut u16,
    pub lpDesktop: *mut u16,
    pub lpTitle: *mut u16,
    pub dwX: u32,
    pub dwY: u32,
    pub dwXSize: u32,
    pub dwYSize: u32,
    pub dwXCountChars: u32,
    pub dwYCountChars: u32,
    pub dwFillAttribute: u32,
    pub dwFlags: u32,
    pub wShowWindow: u16,
    pub cbReserved2: u16,
    pub lpReserved2: *mut u8,
    pub hStdInput: HANDLE,
    pub hStdOutput: HANDLE,
    pub hStdError: HANDLE,
}

const _: () = assert!(size_of::<STARTUPINFOW>() == 104);

/// # Safety
///
/// `lpStartupInfo` must be null or point to a writable [`STARTUPINFOW`].
pub unsafe extern "win64" fn GetStartupInfoW(lpStartupInfo: *mut STARTUPINFOW) {
    if lpStartupInfo.is_null() {
        return;
    }
    // SAFETY: `STARTUPINFOW` is POD; all-zero with `cb` set is valid.
    let mut info: STARTUPINFOW = unsafe { std::mem::zeroed() };
    info.cb = size_of::<STARTUPINFOW>() as u32;
    // SAFETY: caller guarantees `lpStartupInfo` is writable.
    unsafe { lpStartupInfo.write_unaligned(info) };
}

pub const PROC_THREAD_ATTRIBUTE_NUMBER: usize = 0x0000_FFFF;
pub const PROC_THREAD_ATTRIBUTE_GROUP_AFFINITY: usize = 0x0003_0003;
pub const PROC_THREAD_ATTRIBUTE_IDEAL_PROCESSOR: usize = 0x0003_0005;

/// Header of a `PROC_THREAD_ATTRIBUTE_LIST`, laid out as Wine's
/// `struct _PROC_THREAD_ATTRIBUTE_LIST` (24 bytes, then `size` entries).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcThreadAttrList {
    mask: u32,
    size: u32,
    count: u32,
    pad: u32,
    unk: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ProcThreadAttrEntry {
    attr: usize,
    size: usize,
    value: *const c_void,
}

fn proc_thread_attr_size(attr: usize) -> Option<usize> {
    match attr {
        PROC_THREAD_ATTRIBUTE_GROUP_AFFINITY => Some(size_of::<GROUP_AFFINITY>()),
        PROC_THREAD_ATTRIBUTE_IDEAL_PROCESSOR => Some(size_of::<PROCESSOR_NUMBER>()),
        _ => None,
    }
}

/// # Safety
///
/// `list` must be null or a list built by [`InitializeProcThreadAttributeList`]
/// / [`UpdateProcThreadAttribute`] whose values are still readable.
unsafe fn thread_start_attrs(list: *const c_void) -> Result<ThreadStartAttrs, u32> {
    let mut out = ThreadStartAttrs::default();
    if list.is_null() {
        return Ok(out);
    }
    // SAFETY: caller guarantees an initialized list header.
    let hdr = unsafe { (list as *const ProcThreadAttrList).read_unaligned() };
    let entries =
        list.wrapping_byte_add(size_of::<ProcThreadAttrList>()) as *const ProcThreadAttrEntry;
    for i in 0..hdr.count.min(hdr.size) as usize {
        // SAFETY: `i < count <= size`, inside the caller's buffer.
        let e = unsafe { entries.add(i).read_unaligned() };
        if e.value.is_null() {
            return Err(ERROR_INVALID_PARAMETER);
        }
        match e.attr {
            PROC_THREAD_ATTRIBUTE_GROUP_AFFINITY => {
                // SAFETY: `UpdateProcThreadAttribute` checked `cbSize` is 16.
                let ga = unsafe { (e.value as *const GROUP_AFFINITY).read_unaligned() };
                if ga.Group != 0 || ga.Reserved != [0; 3] || ga.Mask == 0 {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                out.affinity_mask = Some(ga.Mask);
            }
            PROC_THREAD_ATTRIBUTE_IDEAL_PROCESSOR => {
                // SAFETY: `UpdateProcThreadAttribute` checked `cbSize` is 4.
                let ideal = unsafe { (e.value as *const PROCESSOR_NUMBER).read_unaligned() };
                out.ideal_processor = Some(ideal);
            }
            _ => return Err(ERROR_NOT_SUPPORTED),
        }
    }
    Ok(out)
}

unsafe fn exchange<T>(at: *mut T, value: T) -> T {
    unsafe {
        let before = at.read_unaligned();
        at.write_unaligned(value);
        before
    }
}

/// # Safety
///
/// `lpSize` must be writable; when `lpAttributeList` is non-null, it must point
/// to at least `*lpSize` writable bytes.
pub unsafe extern "win64" fn InitializeProcThreadAttributeList(
    lpAttributeList: *mut c_void,
    dwAttributeCount: u32,
    dwFlags: u32,
    lpSize: *mut usize,
) -> BOOL {
    guard(FALSE, || {
        require(dwFlags == 0 && !lpSize.is_null(), ERROR_INVALID_PARAMETER)?;
        let needed = size_of::<ProcThreadAttrList>()
            + (dwAttributeCount as usize) * size_of::<ProcThreadAttrEntry>();
        // SAFETY: caller guarantees `lpSize` is readable/writable.
        let avail = unsafe { exchange(lpSize, needed) };
        require(
            !lpAttributeList.is_null() && avail >= needed,
            ERROR_INSUFFICIENT_BUFFER,
        )?;
        let header = ProcThreadAttrList {
            size: dwAttributeCount,
            ..Default::default()
        };
        // SAFETY: `lpAttributeList` has at least `needed` writable bytes.
        unsafe {
            ptr::write_bytes(lpAttributeList as *mut u8, 0, needed);
            (lpAttributeList as *mut ProcThreadAttrList).write_unaligned(header);
        }
        Ok(TRUE)
    })
}

/// # Safety
///
/// `lpAttributeList` must have been initialized by
/// [`InitializeProcThreadAttributeList`].
pub unsafe extern "win64" fn UpdateProcThreadAttribute(
    lpAttributeList: *mut c_void,
    dwFlags: u32,
    Attribute: usize,
    lpValue: *const c_void,
    cbSize: usize,
    _lpPreviousValue: *mut c_void,
    _lpReturnSize: *mut usize,
) -> BOOL {
    guard(FALSE, || {
        require(
            !lpAttributeList.is_null() && dwFlags == 0,
            ERROR_INVALID_PARAMETER,
        )?;
        let hdr_ptr = lpAttributeList as *mut ProcThreadAttrList;
        // SAFETY: initialized header at start of `lpAttributeList`.
        let mut hdr = unsafe { hdr_ptr.read_unaligned() };
        require(hdr.count < hdr.size, ERROR_GEN_FAILURE)?;
        let size = proc_thread_attr_size(Attribute).ok_or(ERROR_NOT_SUPPORTED)?;
        require(size == cbSize, ERROR_BAD_LENGTH)?;
        let bit = 1u32 << (Attribute & PROC_THREAD_ATTRIBUTE_NUMBER);
        require(hdr.mask & bit == 0, ERROR_OBJECT_NAME_EXISTS)?;
        let entry = ProcThreadAttrEntry {
            attr: Attribute,
            size: cbSize,
            value: lpValue,
        };
        // SAFETY: `count < size`, so the entry lies inside the caller's buffer.
        unsafe {
            (lpAttributeList.byte_add(size_of::<ProcThreadAttrList>()) as *mut ProcThreadAttrEntry)
                .add(hdr.count as usize)
                .write_unaligned(entry);
        }
        hdr.mask |= bit;
        hdr.count += 1;
        // SAFETY: updating the header in place.
        unsafe { hdr_ptr.write_unaligned(hdr) };
        Ok(TRUE)
    })
}

/// # Safety
///
/// `lpAttributeList` must be null or initialized by
/// [`InitializeProcThreadAttributeList`].
pub unsafe extern "win64" fn DeleteProcThreadAttributeList(lpAttributeList: *mut c_void) {
    // SAFETY: zeroing header of initialized list.
    unsafe {
        put(
            lpAttributeList as *mut ProcThreadAttrList,
            ProcThreadAttrList::default(),
        )
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
    pub ProcessorMask: usize,
    pub Relationship: i32,
    pub _pad: u32,
    pub Payload: [u64; 2],
}

const _: () = assert!(size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>() == 32);

const RELATION_PROCESSOR_CORE: i32 = 0;
const RELATION_NUMA_NODE: i32 = 1;
const RELATION_CACHE: i32 = 2;
const RELATION_PROCESSOR_PACKAGE: i32 = 3;
const RELATION_GROUP: i32 = 4;
const RELATION_ALL: i32 = 0xFFFF;
const LTP_PC_SMT: u8 = 1;

const CACHE_UNIFIED: i32 = 0;
const CACHE_INSTRUCTION: i32 = 1;
const CACHE_DATA: i32 = 2;
const CACHE_TRACE: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheDesc {
    level: u8,
    associativity: u8,
    line_size: u16,
    size_bytes: u32,
    cache_type: i32,
    mask: usize,
}

struct HostTopology {
    ncpus: usize,
    all_mask: usize,
    cores: Vec<usize>,
    packages: Vec<usize>,
    caches: Vec<CacheDesc>,
}

fn online_cpu_count() -> usize {
    // SAFETY: `sysconf(_SC_NPROCESSORS_ONLN)` has no preconditions.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
    n.min(usize::BITS as usize)
}

fn full_cpu_mask(ncpus: usize) -> usize {
    if ncpus >= usize::BITS as usize {
        usize::MAX
    } else {
        (1usize << ncpus) - 1
    }
}

fn parse_cpu_list(text: &str) -> usize {
    let mut mask = 0usize;
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for cpu in start..=end.min(usize::BITS as usize - 1) {
                    mask |= 1usize << cpu;
                }
            }
        } else if let Ok(cpu) = part.parse::<usize>()
            && cpu < usize::BITS as usize
        {
            mask |= 1usize << cpu;
        }
    }
    mask
}

fn parse_cache_size(text: &str) -> u32 {
    let s = text.trim();
    if let Some(k) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        k.trim().parse::<u32>().unwrap_or(0).saturating_mul(1024)
    } else if let Some(m) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        m.trim()
            .parse::<u32>()
            .unwrap_or(0)
            .saturating_mul(1024 * 1024)
    } else {
        s.parse::<u32>().unwrap_or(0)
    }
}

fn parse_cache_type(text: &str) -> i32 {
    match text.trim() {
        "Instruction" => CACHE_INSTRUCTION,
        "Data" => CACHE_DATA,
        "Trace" => CACHE_TRACE,
        _ => CACHE_UNIFIED,
    }
}

fn probe_host_topology() -> HostTopology {
    let ncpus = online_cpu_count();
    let all_mask = full_cpu_mask(ncpus);
    let mut cores: Vec<usize> = Vec::new();
    let mut packages: Vec<usize> = Vec::new();
    let mut caches: Vec<CacheDesc> = Vec::new();
    let cpus = |list: Option<String>, unknown: usize| {
        list.map(|list| parse_cpu_list(&list) & all_mask)
            .filter(|&mask| mask != 0)
            .unwrap_or(unknown)
    };
    for cpu in 0..ncpus {
        let read = |file: String| {
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{file}")).ok()
        };
        let topology = |first: &str, second: &str| {
            read(format!("topology/{first}")).or_else(|| read(format!("topology/{second}")))
        };
        let core = cpus(
            topology("core_cpus_list", "thread_siblings_list"),
            1usize << cpu,
        );
        if !cores.contains(&core) {
            cores.push(core);
        }
        let package = cpus(
            topology("package_cpus_list", "core_siblings_list"),
            all_mask,
        );
        if !packages.contains(&package) {
            packages.push(package);
        }
        for idx in 0..16 {
            let field = |name: &str| read(format!("cache/index{idx}/{name}"));
            let Some(level) = field("level") else {
                break;
            };
            let level = level.trim().parse::<u8>().unwrap_or(0);
            if level == 0 {
                continue;
            }
            let cache = CacheDesc {
                level,
                associativity: field("ways_of_associativity")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .map_or(0xFF, |ways| ways.min(0xFF) as u8),
                line_size: field("coherency_line_size")
                    .and_then(|s| s.trim().parse::<u16>().ok())
                    .unwrap_or(64),
                size_bytes: field("size").map_or(0, |s| parse_cache_size(&s)),
                cache_type: field("type").map_or(CACHE_UNIFIED, |s| parse_cache_type(&s)),
                mask: cpus(field("shared_cpu_list"), 1usize << cpu),
            };
            let known = caches.iter().any(|c| {
                c.level == level && c.cache_type == cache.cache_type && c.mask == cache.mask
            });
            if !known {
                caches.push(cache);
            }
        }
    }
    if cores.is_empty() {
        cores.extend((0..ncpus).map(|cpu| 1usize << cpu));
    }
    if packages.is_empty() {
        packages.push(all_mask);
    }
    HostTopology {
        ncpus,
        all_mask,
        cores,
        packages,
        caches,
    }
}

static HOST_TOPOLOGY: LazyLock<HostTopology> = LazyLock::new(probe_host_topology);

fn smt_flag(mask: usize) -> u8 {
    if mask.count_ones() > 1 { LTP_PC_SMT } else { 0 }
}

/// # Safety
///
/// `ReturnedLength` must be readable/writable; when `Buffer` is non-null, it
/// must point to `*ReturnedLength` writable bytes.
pub unsafe extern "win64" fn GetLogicalProcessorInformation(
    Buffer: *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    ReturnedLength: *mut u32,
) -> BOOL {
    guard(FALSE, || {
        require(!ReturnedLength.is_null(), ERROR_INVALID_PARAMETER)?;
        let records = processor_records(&HOST_TOPOLOGY, BASIC);
        let needed = (records.len() * size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>()) as u32;
        // SAFETY: caller guarantees `ReturnedLength` is readable/writable.
        let avail = unsafe { exchange(ReturnedLength, needed) };
        require(
            !Buffer.is_null() && avail >= needed,
            ERROR_INSUFFICIENT_BUFFER,
        )?;
        for (i, record) in records.into_iter().enumerate() {
            // SAFETY: `avail >= needed`, caller guarantees writable buffer.
            unsafe { Buffer.add(i).write_unaligned(record) };
        }
        Ok(TRUE)
    })
}

const BASIC: &[i32] = &[RELATION_PROCESSOR_CORE, RELATION_CACHE, RELATION_NUMA_NODE, RELATION_PROCESSOR_PACKAGE];
const EXTENDED: &[i32] = &[RELATION_PROCESSOR_CORE, RELATION_CACHE, RELATION_PROCESSOR_PACKAGE, RELATION_NUMA_NODE, RELATION_GROUP];

fn processor_records(topo: &HostTopology, kinds: &[i32]) -> Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> {
    let mut records = Vec::new();
    for &relation in kinds {
        let mut push = |mask, payload| records.push(SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
            ProcessorMask: mask,
            Relationship: relation,
            _pad: 0,
            Payload: payload,
        });
        match relation {
            RELATION_PROCESSOR_CORE => {
                for &mask in &topo.cores {
                    push(mask, [u64::from(smt_flag(mask)), 0]);
                }
            }
            RELATION_CACHE => {
                for cache in &topo.caches {
                    let mut header = [0; 8];
                    header[0] = cache.level;
                    header[1] = cache.associativity;
                    header[2..4].copy_from_slice(&cache.line_size.to_le_bytes());
                    header[4..].copy_from_slice(&cache.size_bytes.to_le_bytes());
                    push(cache.mask, [u64::from_le_bytes(header), u64::from(cache.cache_type as u32)]);
                }
            }
            RELATION_PROCESSOR_PACKAGE => {
                for &mask in &topo.packages {
                    push(mask, [0, 0]);
                }
            }
            RELATION_NUMA_NODE | RELATION_GROUP => push(topo.all_mask, [0, 0]),
            _ => {}
        }
    }
    records
}

fn extended_records(topo: &HostTopology, kind: i32) -> Vec<u8> {
    let kinds = if kind == RELATION_ALL { EXTENDED } else { std::slice::from_ref(&kind) };
    let mut bytes = Vec::new();
    for entry in processor_records(topo, kinds) {
        let relation = entry.Relationship;
        let size = match relation {
            RELATION_GROUP => 80,
            RELATION_CACHE => 56,
            _ => 48,
        };
        let start = bytes.len();
        bytes.resize(start + size, 0);
        let record = &mut bytes[start..];
        record[..4].copy_from_slice(&relation.to_le_bytes());
        record[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        let mask = if relation == RELATION_GROUP {
            record[8..10].copy_from_slice(&1u16.to_le_bytes());
            record[10..12].copy_from_slice(&1u16.to_le_bytes());
            record[32..34].fill(topo.ncpus as u8);
            72
        } else {
            record[8..16].copy_from_slice(&entry.Payload[0].to_le_bytes());
            record[16..24].copy_from_slice(&entry.Payload[1].to_le_bytes());
            let at = size - 16;
            if relation != RELATION_NUMA_NODE {
                record[at - 2..at].copy_from_slice(&1u16.to_le_bytes());
            }
            at
        };
        record[mask..mask + 8].copy_from_slice(&entry.ProcessorMask.to_le_bytes());
    }
    bytes
}

/// # Safety
///
/// `ReturnedLength` must be readable/writable; when `Buffer` is non-null, it
/// must point to `*ReturnedLength` writable bytes.
pub unsafe extern "win64" fn GetLogicalProcessorInformationEx(
    RelationshipType: i32,
    Buffer: *mut c_void,
    ReturnedLength: *mut u32,
) -> BOOL {
    guard(FALSE, || {
        require(!ReturnedLength.is_null(), ERROR_INVALID_PARAMETER)?;
        let bytes = extended_records(&HOST_TOPOLOGY, RelationshipType);
        let needed = bytes.len() as u32;
        // SAFETY: caller guarantees `ReturnedLength` is readable/writable.
        let avail = unsafe { exchange(ReturnedLength, needed) };
        if needed > 0 {
            require(
                !Buffer.is_null() && avail >= needed,
                ERROR_INSUFFICIENT_BUFFER,
            )?;
            // SAFETY: `avail >= needed` and `Buffer` is non-null and writable.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), Buffer as *mut u8, bytes.len()) };
        }
        Ok(TRUE)
    })
}

pub type PTP_WORK_CALLBACK =
    Option<unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_WORK)>;
pub type PTP_TIMER_CALLBACK =
    Option<unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_TIMER)>;
pub type PTP_WAIT_CALLBACK =
    Option<unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_WAIT, u32)>;

enum PoolJob {
    User(Box<dyn Fn(&TP_CALLBACK_INSTANCE) + Send>),
    Work(Arc<TP_WORK>, u64),
    Timer(Arc<TP_TIMER>),
    Wait(Arc<TP_WAIT>, u32),
}

impl PoolJob {
    fn begin(&self) -> bool {
        if let Self::Work(work, generation) = self {
            let mut st = work.calls.lock();
            if st.cancel_generation != *generation {
                return false;
            }
            st.pending -= 1;
            st.running += 1;
        }
        true
    }

    fn run(&self, instance: &TP_CALLBACK_INSTANCE) {
        let ptr = instance.as_raw();
        unsafe {
            match self {
                Self::User(f) => f(instance),
                Self::Work(w, _) => (w.callback)(ptr, w.context as _, Arc::as_ptr(w).cast_mut()),
                Self::Timer(t) => (t.callback)(ptr, t.context as _, Arc::as_ptr(t).cast_mut()),
                Self::Wait(w, result) => {
                    (w.callback)(ptr, w.context as _, Arc::as_ptr(w).cast_mut(), *result)
                }
            }
        }
    }
}

const POOL_MAX_WORKERS: usize = 500;
const POOL_MIN_WORKERS: usize = 2;
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

struct PoolState {
    queue: VecDeque<PoolJob>,
    workers: usize,
    idle: usize,
}

struct WorkerPool {
    state: Mutex<PoolState>,
    cv: Condvar,
    min_workers: usize,
    max_workers: usize,
    idle_timeout: Duration,
}

impl WorkerPool {
    fn new(min_workers: usize, max_workers: usize, idle_timeout: Duration) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PoolState {
                queue: VecDeque::new(),
                workers: 0,
                idle: 0,
            }),
            cv: Condvar::new(),
            min_workers,
            max_workers: max_workers.max(1),
            idle_timeout,
        })
    }

    fn lock_state(&self) -> MutexGuard<'_, PoolState> {
        locked(&self.state)
    }

    fn submit(self: &Arc<Self>, job: PoolJob) {
        let start_worker = {
            let mut st = self.lock_state();
            st.queue.push_back(job);
            // Every idle worker will take one queued job; start another worker
            // only for jobs no idle worker is left for.
            let start = st.queue.len() > st.idle && st.workers < self.max_workers;
            if start {
                st.workers += 1;
            }
            start
        };
        self.cv.notify_one();
        if start_worker {
            self.start_worker();
        }
    }

    fn start_worker(self: &Arc<Self>) {
        let pool = Arc::clone(self);
        let spawned =
            pengvin_linux::thread::spawn(TITLE, "win32-tp-worker", 0, move || pool.worker_main());
        if spawned.is_err() {
            self.lock_state().workers -= 1;
        }
    }

    fn can_serve_another(&self) -> bool {
        let st = self.lock_state();
        st.idle > 0 || st.workers < self.max_workers
    }

    fn worker_main(self: Arc<Self>) {
        let mut life = ThreadLife::enter();
        loop {
            let job = {
                let mut st = self.lock_state();
                loop {
                    if let Some(job) = st.queue.pop_front() {
                        break Some(job);
                    }
                    st.idle += 1;
                    let (guard, res) = self
                        .cv
                        .wait_timeout(st, self.idle_timeout)
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                    st.idle -= 1;
                    if res.timed_out() && st.queue.is_empty() && st.workers > self.min_workers {
                        st.workers -= 1;
                        break None;
                    }
                }
            };
            let Some(job) = job else { break };
            if !job.begin() {
                continue;
            }
            let instance = TP_CALLBACK_INSTANCE {
                pool: &self,
                running: Cell::new(Some(&job)),
            };
            let result = catch_unwind(AssertUnwindSafe(|| {
                run_catching_exit(|| job.run(&instance))
            }));
            instance.release();
            if let Ok(Err(code)) = result {
                life.exit_code = code;
                let mut st = self.lock_state();
                if st.queue.len() > st.idle {
                    drop(st);
                    self.start_worker();
                } else {
                    st.workers -= 1;
                }
                break;
            }
        }
    }
}

pub fn retire_current_thread(exit_code: u32) {
    let tid = GetCurrentThreadId();
    run_fls_callbacks_for_current_thread();
    abandon_current_thread_mutexes(tid);
    invoke_on_thread_exit(tid, exit_code);
    let obj = writing(&THREADS_BY_TID).remove(&tid);
    if let Some(obj) = obj {
        obj.signal_exit(exit_code);
    }
}

static GLOBAL_POOL: LazyLock<Arc<WorkerPool>> =
    LazyLock::new(|| WorkerPool::new(POOL_MIN_WORKERS, POOL_MAX_WORKERS, POOL_IDLE_TIMEOUT));

struct TP_CALLBACK_INSTANCE<'a> {
    pool: &'a WorkerPool,
    running: Cell<Option<&'a PoolJob>>,
}

impl TP_CALLBACK_INSTANCE<'_> {
    fn release(&self) {
        match self.running.take() {
            Some(PoolJob::Work(work, _)) => work.calls.finish(),
            Some(PoolJob::Timer(timer)) => timer.calls.finish(),
            Some(PoolJob::Wait(wait, _)) => wait.calls.finish(),
            Some(PoolJob::User(_)) | None => {}
        }
    }

    fn as_raw(&self) -> *mut c_void {
        self as *const Self as *mut c_void
    }
}

trait CallbackState {
    fn busy(&self) -> bool;
    fn running(&mut self) -> &mut u32;
}

#[derive(Default)]
struct Callbacks<S> {
    state: Mutex<S>,
    idle: Condvar,
}

impl<S: CallbackState> Callbacks<S> {
    fn lock(&self) -> MutexGuard<'_, S> {
        locked(&self.state)
    }

    fn settle(&self, st: &S) {
        if !st.busy() {
            self.idle.notify_all();
        }
    }

    fn finish(&self) {
        let mut st = self.lock();
        *st.running() -= 1;
        self.settle(&st);
    }

    fn wait_idle(&self, st: MutexGuard<'_, S>) {
        drop(
            self.idle
                .wait_while(st, |st| st.busy())
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
}

fn tp_new<T>(object: Option<T>) -> *mut T {
    match object {
        Some(object) => Arc::into_raw(Arc::new(object)).cast_mut(),
        None => fail(ERROR_INVALID_PARAMETER, ptr::null_mut()),
    }
}

unsafe fn tp_share<T>(object: *mut T) -> Arc<T> {
    unsafe {
        Arc::increment_strong_count(object);
        Arc::from_raw(object)
    }
}

/// # Safety
///
/// `Function` must be a valid callable `win64` routine and `Context` must stay
/// valid until it finishes.
pub unsafe extern "win64" fn QueueUserWorkItem(
    Function: LPTHREAD_START_ROUTINE,
    Context: *mut c_void,
    _Flags: u32,
) -> BOOL {
    let Some(func) = Function else {
        return fail(ERROR_INVALID_PARAMETER, FALSE);
    };
    let ctx = Context as usize;
    GLOBAL_POOL.submit(PoolJob::User(Box::new(move |_instance| {
        // SAFETY: invoking caller-supplied work item routine.
        let _ = unsafe { func(ctx as *mut c_void) };
    })));
    TRUE
}

#[derive(Default)]
struct TpWorkState {
    pending: u32,
    running: u32,
    cancel_generation: u64,
}

impl CallbackState for TpWorkState {
    fn busy(&self) -> bool {
        self.pending > 0 || self.running > 0
    }

    fn running(&mut self) -> &mut u32 {
        &mut self.running
    }
}

pub struct TP_WORK {
    callback: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_WORK),
    context: usize,
    calls: Callbacks<TpWorkState>,
}

/// # Safety
///
/// `pfnwk` must be a valid `win64` work callback.
pub unsafe extern "win64" fn CreateThreadpoolWork(
    pfnwk: PTP_WORK_CALLBACK,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> *mut TP_WORK {
    tp_new(pfnwk.map(|callback| TP_WORK {
        callback,
        context: pv as usize,
        calls: Callbacks::default(),
    }))
}

/// # Safety
///
/// `pwk` must be a live pointer returned by [`CreateThreadpoolWork`].
pub unsafe extern "win64" fn SubmitThreadpoolWork(pwk: *mut TP_WORK) {
    if pwk.is_null() {
        return;
    }
    // SAFETY: `pwk` owns an `Arc` ref until `CloseThreadpoolWork`; increment ref
    // count for the queued job without consuming the caller's ref.
    let work = unsafe { tp_share(pwk) };
    let generation = {
        let mut st = work.calls.lock();
        st.pending += 1;
        st.cancel_generation
    };
    GLOBAL_POOL.submit(PoolJob::Work(work, generation));
}

/// # Safety
///
/// `pwk` must be a live pointer returned by [`CreateThreadpoolWork`].
pub unsafe extern "win64" fn WaitForThreadpoolWorkCallbacks(
    pwk: *mut TP_WORK,
    fCancelPendingCallbacks: BOOL,
) {
    // SAFETY: `pwk` is a live `Arc<TP_WORK>` owned by the caller.
    let Some(work) = (unsafe { pwk.as_ref() }) else {
        return;
    };
    let mut st = work.calls.lock();
    if fCancelPendingCallbacks != 0 && st.pending > 0 {
        st.pending = 0;
        st.cancel_generation = st.cancel_generation.wrapping_add(1);
    }
    work.calls.wait_idle(st);
}

/// # Safety
///
/// `pwk` must be a live pointer returned by [`CreateThreadpoolWork`], closed
/// at most once.
pub unsafe extern "win64" fn CloseThreadpoolWork(pwk: *mut TP_WORK) {
    if !pwk.is_null() {
        // SAFETY: consumes the `Arc` reference created by `CreateThreadpoolWork`.
        drop(unsafe { Arc::from_raw(pwk) });
    }
}

#[derive(Default)]
struct TpTimerState {
    armed_gen: u64,
    running: u32,
    due_at: Option<Instant>,
    period: Option<Duration>,
    closed: bool,
}

impl TpTimerState {
    fn stands(&self, due: Instant, generation: u64) -> bool {
        !self.closed && self.armed_gen == generation && self.due_at == Some(due)
    }

    fn disarm(&mut self) {
        self.armed_gen = self.armed_gen.wrapping_add(1);
        self.due_at = None;
        self.period = None;
    }
}

impl CallbackState for TpTimerState {
    fn busy(&self) -> bool {
        self.due_at.is_some() || self.running > 0
    }

    fn running(&mut self) -> &mut u32 {
        &mut self.running
    }
}

pub struct TP_TIMER {
    callback: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_TIMER),
    context: usize,
    calls: Callbacks<TpTimerState>,
}

/// What [`TimerService`] serves. An arm is named by its due time and the timer's generation then.
pub(crate) trait Armed: Send + Sync {
    /// Whether that arm still stands. Called with the service's queue locked.
    fn is_current(&self, due: Instant, generation: u64) -> bool;
    /// Its time has come. Called on the service's thread, with nothing locked.
    fn fire(self: Arc<Self>, due: Instant, generation: u64);
}

struct TimerEntry {
    due: Instant,
    generation: u64,
    timer: Arc<dyn Armed>,
}

impl TimerEntry {
    fn is_current(&self) -> bool {
        self.timer.is_current(self.due, self.generation)
    }
}

/// Must not be called with a lock held that [`Armed::is_current`] takes.
pub(crate) fn schedule_timer(due: Instant, generation: u64, timer: Arc<dyn Armed>) {
    TIMERS.schedule(TimerEntry {
        due,
        generation,
        timer,
    });
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.due == other.due
    }
}

impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.due.cmp(&self.due)
    }
}

struct TimerQueue {
    heap: std::collections::BinaryHeap<TimerEntry>,
    prune_at: usize,
    thread_started: bool,
}

/// The single OS thread that serves every timer from a deadline heap.
/// Lock order: `TIMERS.queue` before any timer's state.
struct TimerService {
    queue: Mutex<TimerQueue>,
    cv: Condvar,
}

const TIMER_PRUNE_MIN: usize = 64;

static TIMERS: LazyLock<Arc<TimerService>> = LazyLock::new(|| {
    Arc::new(TimerService {
        queue: Mutex::new(TimerQueue {
            heap: std::collections::BinaryHeap::new(),
            prune_at: TIMER_PRUNE_MIN,
            thread_started: false,
        }),
        cv: Condvar::new(),
    })
});

impl TimerService {
    /// Adds an arm. Must not be called with a timer's state locked.
    fn schedule(self: &Arc<Self>, entry: TimerEntry) {
        let mut q = locked(&self.queue);
        q.heap.push(entry);
        if q.heap.len() >= q.prune_at {
            q.heap.retain(TimerEntry::is_current);
            q.prune_at = (q.heap.len() * 2).max(TIMER_PRUNE_MIN);
        }
        if !q.thread_started {
            let service = Arc::clone(self);
            let spawned =
                pengvin_linux::thread::spawn(TITLE, "win32-tp-timer", 0, move || service.run());
            q.thread_started = spawned.is_ok();
        }
        drop(q);
        self.cv.notify_one();
    }

    fn run(&self) {
        let mut q = locked(&self.queue);
        loop {
            let now = Instant::now();
            let next_due = q.heap.peek().map(|e| e.due);
            match next_due {
                None => q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner()),
                Some(due) if due > now => {
                    q = self
                        .cv
                        .wait_timeout(q, due - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                Some(_) => {
                    let entry = q.heap.pop().expect("peeked entry");
                    drop(q);
                    entry.timer.fire(entry.due, entry.generation);
                    q = locked(&self.queue);
                }
            }
        }
    }
}

impl Armed for TP_TIMER {
    fn is_current(&self, due: Instant, generation: u64) -> bool {
        self.calls.lock().stands(due, generation)
    }

    fn fire(self: Arc<Self>, due: Instant, generation: u64) {
        let next = {
            let mut st = self.calls.lock();
            if !st.stands(due, generation) {
                return;
            }
            st.due_at = st.period.map(|period| Instant::now() + period);
            st.running += 1;
            st.due_at
        };
        if let Some(due) = next {
            schedule_timer(due, generation, Arc::clone(&self) as Arc<dyn Armed>);
        }
        GLOBAL_POOL.submit(PoolJob::Timer(self));
    }
}

pub(crate) fn filetime_to_due_instant(ft: FILETIME) -> Instant {
    let raw = ft.to_ticks() as i64;
    if raw == 0 {
        return Instant::now();
    }
    if raw < 0 {
        let ns = raw.unsigned_abs().saturating_mul(100);
        return Instant::now() + Duration::from_nanos(ns);
    }
    let mut now_ft = FILETIME::default();
    // SAFETY: `now_ft` is on our stack.
    unsafe { crate::time::GetSystemTimeAsFileTime(&mut now_ft) };
    let delta_ticks = (raw as u64).saturating_sub(now_ft.to_ticks());
    Instant::now() + Duration::from_nanos(delta_ticks.saturating_mul(100))
}

/// # Safety
///
/// `pfnti` must be a valid `win64` timer callback.
pub unsafe extern "win64" fn CreateThreadpoolTimer(
    pfnti: PTP_TIMER_CALLBACK,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> *mut TP_TIMER {
    tp_new(pfnti.map(|callback| TP_TIMER {
        callback,
        context: pv as usize,
        calls: Callbacks::default(),
    }))
}

/// # Safety
///
/// `pti` must be a live pointer from [`CreateThreadpoolTimer`]; `pftDueTime`
/// must be null or readable.
pub unsafe extern "win64" fn SetThreadpoolTimer(
    pti: *mut TP_TIMER,
    pftDueTime: *const FILETIME,
    msPeriod: u32,
    _msWindowLength: u32,
) {
    // SAFETY: `pti` is a live `Arc<TP_TIMER>`.
    let Some(timer) = (unsafe { pti.as_ref() }) else {
        return;
    };
    let arm = {
        let mut st = timer.calls.lock();
        st.disarm();
        if pftDueTime.is_null() {
            timer.calls.settle(&st);
            None
        } else {
            // SAFETY: caller guarantees `pftDueTime` is readable.
            let due = filetime_to_due_instant(unsafe { pftDueTime.read_unaligned() });
            st.due_at = Some(due);
            st.period = (msPeriod > 0).then(|| Duration::from_millis(u64::from(msPeriod)));
            Some((due, st.armed_gen))
        }
    };
    if let Some((due, generation)) = arm {
        // SAFETY: `pti` is a live `Arc<TP_TIMER>`; the heap entry takes its own ref.
        schedule_timer(due, generation, unsafe { tp_share::<TP_TIMER>(pti) });
    }
}

/// # Safety
///
/// `pti` must be a live pointer from [`CreateThreadpoolTimer`].
pub unsafe extern "win64" fn WaitForThreadpoolTimerCallbacks(
    pti: *mut TP_TIMER,
    fCancelPendingCallbacks: BOOL,
) {
    // SAFETY: `pti` is a live `Arc<TP_TIMER>`.
    let Some(timer) = (unsafe { pti.as_ref() }) else {
        return;
    };
    let mut st = timer.calls.lock();
    if fCancelPendingCallbacks != 0 {
        st.disarm();
    }
    timer.calls.wait_idle(st);
}

/// # Safety
///
/// `pti` must be a live pointer from [`CreateThreadpoolTimer`], closed at most once.
pub unsafe extern "win64" fn CloseThreadpoolTimer(pti: *mut TP_TIMER) {
    if pti.is_null() {
        return;
    }
    // SAFETY: consumes caller's `Arc` ref from `CreateThreadpoolTimer`.
    let timer = unsafe { Arc::from_raw(pti) };
    let mut st = timer.calls.lock();
    st.closed = true;
    st.disarm();
    timer.calls.settle(&st);
}

#[derive(Default)]
struct TpWaitState {
    generation: u64,
    pending: bool,
    running: u32,
}

impl TpWaitState {
    fn stands(&self, generation: u64) -> bool {
        self.pending && self.generation == generation
    }

    fn disarm(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.pending = false;
    }
}

impl CallbackState for TpWaitState {
    fn busy(&self) -> bool {
        self.pending || self.running > 0
    }

    fn running(&mut self) -> &mut u32 {
        &mut self.running
    }
}

pub struct TP_WAIT {
    callback: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut TP_WAIT, u32),
    context: usize,
    calls: Callbacks<TpWaitState>,
}

/// # Safety
///
/// `pfnwa` must be a valid `win64` wait callback.
pub unsafe extern "win64" fn CreateThreadpoolWait(
    pfnwa: PTP_WAIT_CALLBACK,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> *mut TP_WAIT {
    tp_new(pfnwa.map(|callback| TP_WAIT {
        callback,
        context: pv as usize,
        calls: Callbacks::default(),
    }))
}

/// # Safety
///
/// `pwa` must be a live pointer from [`CreateThreadpoolWait`]; `pftTimeout`
/// must be null or readable.
pub unsafe extern "win64" fn SetThreadpoolWait(
    pwa: *mut TP_WAIT,
    h: HANDLE,
    pftTimeout: *const FILETIME,
) {
    // SAFETY: `pwa` is a live `Arc<TP_WAIT>` owned by the caller.
    let Some(armed) = (unsafe { pwa.as_ref() }) else {
        return;
    };
    let generation = {
        let mut st = armed.calls.lock();
        st.disarm();
        st.pending = !h.is_null();
        armed.calls.settle(&st);
        st.generation
    };
    kick_wait_groups();
    if h.is_null() {
        return;
    }
    // SAFETY: `pwa` is a live `Arc<TP_WAIT>`; the armed entry takes its own ref.
    let wait = unsafe { tp_share(pwa) };
    // SAFETY: caller guarantees `pftTimeout` is readable.
    let deadline = (!pftTimeout.is_null())
        .then(|| filetime_to_due_instant(unsafe { pftTimeout.read_unaligned() }));
    // The wait thread waits on its own duplicate, as the kernel holds its own
    // reference to the object for a pending wait.
    let mut dup: HANDLE = ptr::null_mut();
    // SAFETY: `dup` is on our stack.
    let duplicated = unsafe {
        crate::sync::DuplicateHandle(
            CURRENT_PROCESS_HANDLE,
            h,
            CURRENT_PROCESS_HANDLE,
            &mut dup,
            0,
            FALSE,
            crate::sync::DUPLICATE_SAME_ACCESS,
        )
    };
    if duplicated == FALSE {
        fire_wait(wait, generation, WAIT_FAILED);
        return;
    }
    let entry = WaitEntry {
        wait,
        generation,
        handle: dup as usize,
        deadline,
    };
    if let Err(entry) = add_wait(entry) {
        entry.fire(WAIT_FAILED);
    }
}

const WAIT_GROUP_CAPACITY: usize = MAXIMUM_WAIT_OBJECTS as usize - 1;

struct WaitEntry {
    wait: Arc<TP_WAIT>,
    generation: u64,
    handle: usize,
    deadline: Option<Instant>,
}

impl WaitEntry {
    fn is_current(&self) -> bool {
        self.wait.calls.lock().stands(self.generation)
    }

    fn fire(self, result: u32) {
        let _ = crate::sync::CloseHandle(self.handle as HANDLE);
        fire_wait(self.wait, self.generation, result);
    }
}

/// A wait thread: one `WaitForMultipleObjects` wait-any over its control event
/// and up to [`WAIT_GROUP_CAPACITY`] armed handles. Setting the control event
/// makes it rebuild its handle list (new, re-armed or cancelled waits).
/// Lock order: `WAIT_GROUPS`, then `WaitGroup::entries`, then `TP_WAIT::state`.
struct WaitGroup {
    control: usize,
    entries: Mutex<Vec<WaitEntry>>,
}

static WAIT_GROUPS: Mutex<Vec<Arc<WaitGroup>>> = Mutex::new(Vec::new());

fn kick_wait_groups() {
    for group in locked(&WAIT_GROUPS).iter() {
        SetEvent(group.control as HANDLE);
    }
}

fn add_wait(entry: WaitEntry) -> Result<(), WaitEntry> {
    let mut groups = locked(&WAIT_GROUPS);
    let mut stale = Vec::new();
    let mut entry = Some(entry);
    for g in groups.iter() {
        let mut entries = locked(&g.entries);
        if entries.len() >= WAIT_GROUP_CAPACITY {
            entries.retain(|e| {
                let keep = e.is_current();
                if !keep {
                    stale.push(e.handle);
                }
                keep
            });
        }
        if entries.len() < WAIT_GROUP_CAPACITY {
            entries.extend(entry.take());
            drop(entries);
            SetEvent(g.control as HANDLE);
            break;
        }
    }
    let result = match entry {
        None => Ok(()),
        Some(entry) => start_wait_group(&mut groups, entry),
    };
    drop(groups);
    for h in stale {
        let _ = CloseHandle(h as HANDLE);
    }
    result
}

fn start_wait_group(groups: &mut Vec<Arc<WaitGroup>>, entry: WaitEntry) -> Result<(), WaitEntry> {
    // SAFETY: anonymous auto-reset event; null name/attributes are valid.
    let control = unsafe { CreateEventW(ptr::null(), FALSE, FALSE, ptr::null()) };
    if control.is_null() {
        return Err(entry);
    }
    let group = Arc::new(WaitGroup {
        control: control as usize,
        entries: Mutex::new(vec![entry]),
    });
    let runner = Arc::clone(&group);
    let spawned =
        pengvin_linux::thread::spawn(TITLE, "win32-tp-wait", 0, move || wait_group_main(&runner));
    if spawned.is_ok() {
        groups.push(group);
        return Ok(());
    }
    let _ = CloseHandle(control);
    Err(locked(&group.entries).pop().expect("entry just added"))
}

fn fire_wait(wait: Arc<TP_WAIT>, generation: u64, result: u32) {
    {
        let mut st = wait.calls.lock();
        if !st.stands(generation) {
            return;
        }
        st.pending = false;
        st.running += 1;
    }
    GLOBAL_POOL.submit(PoolJob::Wait(wait, result));
}

fn wait_group_main(group: &WaitGroup) {
    let mut handles: Vec<HANDLE> = Vec::with_capacity(MAXIMUM_WAIT_OBJECTS as usize);
    loop {
        let mut due = Vec::new();
        let mut stale = Vec::new();
        let mut next_deadline: Option<Instant> = None;
        handles.clear();
        handles.push(group.control as HANDLE);
        {
            let now = Instant::now();
            let mut entries = locked(&group.entries);
            let mut i = 0;
            while i < entries.len() {
                if !entries[i].is_current() {
                    stale.push(entries.swap_remove(i).handle);
                } else if entries[i].deadline.is_some_and(|d| d <= now) {
                    due.push(entries.swap_remove(i));
                } else {
                    handles.push(entries[i].handle as HANDLE);
                    if let Some(d) = entries[i].deadline {
                        next_deadline = Some(next_deadline.map_or(d, |n| n.min(d)));
                    }
                    i += 1;
                }
            }
        }
        for h in stale {
            let _ = crate::sync::CloseHandle(h as HANDLE);
        }
        if !due.is_empty() {
            for e in due {
                let result = WaitForSingleObject(e.handle as HANDLE, 0);
                e.fire(result);
            }
            continue;
        }

        let timeout_ms = next_deadline.map_or(crate::time::INFINITE, |d| {
            let rem = d.saturating_duration_since(Instant::now());
            // Round up so the wait never ends just short of the deadline.
            let ms = rem.as_nanos().div_ceil(1_000_000);
            ms.min(u128::from(crate::time::INFINITE - 1)) as u32
        });
        // SAFETY: `handles` holds `handles.len()` (1..=64) handles.
        let r = unsafe {
            crate::sync::WaitForMultipleObjects(
                handles.len() as u32,
                handles.as_ptr(),
                FALSE,
                timeout_ms,
            )
        };
        let n = handles.len() as u32;
        let signaled = match r {
            WAIT_OBJECT_0 | WAIT_TIMEOUT => None,
            r if r > WAIT_OBJECT_0 && r < WAIT_OBJECT_0 + n => {
                Some((handles[(r - WAIT_OBJECT_0) as usize], WAIT_OBJECT_0))
            }
            r if r > WAIT_ABANDONED_0 && r < WAIT_ABANDONED_0 + n => {
                Some((handles[(r - WAIT_ABANDONED_0) as usize], WAIT_ABANDONED_0))
            }
            _ => {
                // A handle that cannot be waited on: find it (and any that are
                // signaled) one by one; the callback gets the failure.
                let mut fired = Vec::new();
                {
                    let mut entries = locked(&group.entries);
                    let mut i = 0;
                    while i < entries.len() {
                        let r = WaitForSingleObject(entries[i].handle as HANDLE, 0);
                        if r == WAIT_TIMEOUT {
                            i += 1;
                        } else {
                            fired.push((entries.swap_remove(i), r));
                        }
                    }
                }
                for (e, r) in fired {
                    e.fire(r);
                }
                None
            }
        };
        if let Some((handle, result)) = signaled {
            let entry = {
                let mut entries = locked(&group.entries);
                entries
                    .iter()
                    .position(|e| e.handle == handle as usize)
                    .map(|i| entries.swap_remove(i))
            };
            if let Some(e) = entry {
                e.fire(result);
            }
        }
    }
}

/// # Safety
///
/// `pwa` must be a live pointer from [`CreateThreadpoolWait`].
pub unsafe extern "win64" fn WaitForThreadpoolWaitCallbacks(
    pwa: *mut TP_WAIT,
    fCancelPendingCallbacks: BOOL,
) {
    // SAFETY: `pwa` is a live `Arc<TP_WAIT>`.
    let Some(wait) = (unsafe { pwa.as_ref() }) else {
        return;
    };
    let mut st = wait.calls.lock();
    if fCancelPendingCallbacks != 0 && st.pending {
        st.disarm();
        drop(st);
        kick_wait_groups();
        st = wait.calls.lock();
    }
    wait.calls.wait_idle(st);
}

/// # Safety
///
/// `pwa` must be a live pointer from [`CreateThreadpoolWait`], closed at most once.
pub unsafe extern "win64" fn CloseThreadpoolWait(pwa: *mut TP_WAIT) {
    if pwa.is_null() {
        return;
    }
    // SAFETY: consumes caller's `Arc` ref from `CreateThreadpoolWait`.
    let wait = unsafe { Arc::from_raw(pwa) };
    {
        let mut st = wait.calls.lock();
        st.disarm();
        wait.calls.settle(&st);
    }
    drop(wait);
    kick_wait_groups();
}

pub extern "win64" fn CallbackMayRunLong(pci: *mut c_void) -> BOOL {
    // SAFETY: `pci` is the live instance passed to the running callback, and
    // its pool outlives the callback (the worker holds an `Arc`).
    match unsafe { pci.cast::<TP_CALLBACK_INSTANCE>().as_ref() } {
        Some(instance) => BOOL::from(instance.pool.can_serve_another()),
        None => FALSE,
    }
}

pub extern "win64" fn DisassociateCurrentThreadFromCallback(pci: *mut c_void) {
    // SAFETY: `pci` is the live instance passed to the running callback; only
    // that callback's thread uses it.
    if let Some(instance) = unsafe { pci.cast::<TP_CALLBACK_INSTANCE>().as_ref() } {
        instance.release();
    }
}

pub extern "win64" fn FreeLibraryWhenCallbackReturns(_pci: *mut c_void, _mod_handle: HANDLE) {}

// SAFETY: fibers only ever run (and are only switched) on their owning OS
// thread; the registry mutex guards the transfer between threads.
unsafe impl Send for Fiber {}

struct GuardedFiberStack {
    base: *mut u8,
    total: usize,
    guard: usize,
}

// SAFETY: `GuardedFiberStack` exclusively owns a private anonymous mapping.
unsafe impl Send for GuardedFiberStack {}

impl GuardedFiberStack {
    fn new(usable: usize) -> Option<Self> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let guard = if page > 0 { page as usize } else { 4096 };
        let usable = usable.max(1 << 16).next_multiple_of(guard);
        let total = guard.checked_add(usable)?;
        // SAFETY: fresh private anonymous mapping for a fiber stack + low guard page.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        // SAFETY: `raw` is page-aligned and `guard` covers the bottom page of the mapping.
        if unsafe { libc::mprotect(raw, guard, libc::PROT_NONE) } != 0 {
            let _ = unsafe { libc::munmap(raw, total) };
            return None;
        }
        Some(Self {
            base: raw.cast::<u8>(),
            total,
            guard,
        })
    }

    fn usable_ptr(&self) -> *mut u8 {
        // SAFETY: `self.guard < self.total` inside the owned mapping.
        unsafe { self.base.add(self.guard) }
    }

    fn usable_len(&self) -> usize {
        self.total - self.guard
    }
}

impl Drop for GuardedFiberStack {
    fn drop(&mut self) {
        // SAFETY: `base` and `total` came from `mmap` in `GuardedFiberStack::new`.
        let _ = unsafe { libc::munmap(self.base.cast(), self.total) };
    }
}

struct Fiber {
    ctx: libc::ucontext_t,
    stack: Option<GuardedFiberStack>,
    entry: usize,
    param: usize,
    return_to: usize,
    started: bool,
    stack_lo: usize,
    stack_hi: usize,
    // Registry ownership (1) plus one per in-flight switch.
    refs: AtomicU32,
}

fn teb_base() -> usize {
    let mut gs = 0usize;
    // SAFETY: arch_prctl writes the current GS base through the pointer.
    // Read fresh every call: a cached base would lie forever if this OS
    // thread's GS ever changed after the first fiber operation.
    unsafe {
        libc::syscall(
            libc::SYS_arch_prctl,
            0x1004 as libc::c_long, // ARCH_GET_GS
            &mut gs as *mut usize as libc::c_ulong,
        );
    }
    gs
}

/// The GS base only counts as this thread's TEB when the stack fields read
/// back through it look like a stack (ordered, bounded, inside one mapped
/// region). Stale GS values inherited from earlier work on this OS thread
/// (test harnesses reuse threads) must never be dereferenced or written.
fn teb_usable(teb: usize) -> bool {
    if teb == 0 {
        return false;
    }
    // Validated once per OS thread: production writers set GS once at
    // thread start and the TEB mapping outlives the thread, so a changed
    // GS base simply misses this cache and revalidates fully.
    if TEB_VALIDATED_BASE.with(|base| base.get()) == teb {
        return true;
    }
    // One 16-byte probe covers StackBase/StackLimit; a same-bytes writev
    // then proves the page writable before any direct write is trusted.
    let mut fields = [0usize; 2];
    let local = libc::iovec {
        iov_base: fields.as_mut_ptr().cast::<c_void>(),
        iov_len: 16,
    };
    let remote = libc::iovec {
        iov_base: (teb + 8) as *mut c_void,
        iov_len: 16,
    };
    // SAFETY: process_vm_readv/writev copy through the iovecs; `fields`
    // holds the same 16 bytes for the write-back probe.
    let copied = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    if copied != 16 {
        return false;
    }
    let (hi, lo) = (fields[0], fields[1]);
    if !teb_range_ok(teb, lo, hi) {
        return false;
    }
    let written = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
    if written != 16 {
        return false;
    }
    TEB_VALIDATED_BASE.with(|base| base.set(teb));
    true
}

thread_local! {
    /// (teb, lo, hi) triples this thread's maps check already passed. A
    /// thread's GS base and a fiber's stack bounds never move once set, so
    /// revalidating on every switch would reparse /proc/self/maps (tens of
    /// thousands of lines once the title streams in) per switch.
    static TEB_VALIDATED: RefCell<Vec<(usize, usize, usize)>> =
        const { RefCell::new(Vec::new()) };
    static TEB_VALIDATED_BASE: Cell<usize> = const { Cell::new(0) };
}

fn teb_range_ok(teb: usize, lo: usize, hi: usize) -> bool {
    if !(lo < hi && hi - lo < (1 << 31)) {
        return false;
    }
    if TEB_VALIDATED.with(|ranges| ranges.borrow().contains(&(teb, lo, hi))) {
        return true;
    }
    let ok = memory_regions()
        .iter()
        .any(|(start, end, _)| lo >= *start && hi <= *end);
    if ok {
        TEB_VALIDATED.with(|ranges| {
            let mut ranges = ranges.borrow_mut();
            // Evict one, never clear-all: a clear would make every known
            // fiber reparse /proc/self/maps on its next switch.
            if ranges.len() >= 1024 {
                ranges.remove(0);
            }
            ranges.push((teb, lo, hi));
        });
    }
    ok
}

/// Point the thread's TEB NtTib at a fiber, as Windows does on fiber switch
/// and thread conversion: StackBase/StackLimit (+0x08/+0x10) so __chkstk
/// probes the fiber's stack, and FiberData (+0x20) so the SDK-inline
/// GetCurrentFiber (`mov rax, gs:[0x20]`) — which has no import to resolve —
/// returns the running fiber. `lo == 0` publishes only FiberData (conversion
/// onto the thread's existing stack).
fn teb_set_stack(lo: usize, hi: usize, fiber: usize) {
    let teb = teb_base();
    if teb_usable(teb) {
        // SAFETY: TEB+0x08/+0x10/+0x20 are the stack and FiberData slots, and
        // teb_usable just proved the mapping readable and stack-shaped.
        unsafe {
            if lo != 0 {
                (teb as *mut usize).add(1).write(hi);
                (teb as *mut usize).add(2).write(lo);
            }
            (teb as *mut usize).add(4).write(fiber);
        }
    }
}

fn teb_stack() -> (usize, usize) {
    let teb = teb_base();
    if !teb_usable(teb) {
        return (0, 0);
    }
    // SAFETY: the TEB fields above.
    unsafe {
        (
            (teb as *const usize).add(2).read(),
            (teb as *const usize).add(1).read(),
        )
    }
}

/// Drop one reference; reclaim the allocation at zero (removing it from the
/// registry first when it is still there).
fn fiber_release_ref(handle: usize) {
    let fiber = unsafe { &*(handle as *const Fiber) };
    if fiber.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
        let taken = locked(&FIBERS).remove(&handle);
        match taken {
            Some(boxed) => drop(boxed),
            // Orphaned by DeleteFiber: reclaim the leaked allocation.
            None => drop(unsafe { Box::from_raw(handle as *mut Fiber) }),
        }
    }
}

static FIBERS: LazyLock<Mutex<HashMap<usize, Box<Fiber>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

thread_local! {
    static CURRENT_FIBER: Cell<usize> = const { Cell::new(0) };
}

extern "C" fn fiber_trampoline() {
    let handle = CURRENT_FIBER.get();
    let (entry, param) = locked(&FIBERS)
        .get(&handle)
        .map_or((0, 0), |fiber| (fiber.entry, fiber.param));
    if entry != 0 {
        let entry_fn: unsafe extern "win64" fn(*mut c_void) = unsafe { std::mem::transmute(entry) };
        unsafe { entry_fn(param as *mut c_void) };
    }
    // The entry returned: bounce back to whoever switched to us. A later
    // switch into this finished fiber resumes here; bounce again rather
    // than falling through (return_to is refreshed by each switch).
    loop {
        let back = locked(&FIBERS).get(&handle).map_or(0, |fiber| fiber.return_to);
        if back == 0 || !fiber_switch(back) {
            ExitProcess(0);
        }
    }
}

fn register_fiber(
    stack: Option<GuardedFiberStack>,
    entry: usize,
    param: usize,
    (stack_lo, stack_hi): (usize, usize),
) -> usize {
    let mut fiber = Box::new(Fiber {
        ctx: unsafe { std::mem::zeroed() },
        started: stack.is_none(),
        stack,
        entry,
        param,
        return_to: 0,
        stack_lo,
        stack_hi,
        refs: AtomicU32::new(1),
    });
    if fiber.started {
        unsafe { libc::getcontext(&mut fiber.ctx) };
    }
    let handle = &*fiber as *const Fiber as usize;
    locked(&FIBERS).insert(handle, fiber);
    handle
}

fn convert_current_thread(param: usize) -> usize {
    let handle = register_fiber(None, 0, param, teb_stack());
    CURRENT_FIBER.set(handle);
    teb_set_stack(0, 0, handle);
    handle
}

fn fiber_switch(target: usize) -> bool {
    let current = match CURRENT_FIBER.get() {
        0 => convert_current_thread(0),
        current => current,
    };
    if current == target {
        return true;
    }
    let (cur_ctx, tgt_ctx, tgt_bounds) = {
        let mut fibers = locked(&FIBERS);
        let ((tgt_ctx, tgt_ptr), tgt_bounds) = {
            let Some(tgt) = fibers.get_mut(&target) else {
                return false;
            };
            tgt.return_to = current;
            if !tgt.started {
                unsafe { libc::getcontext(&mut tgt.ctx) };
                if let Some(stack) = tgt.stack.as_ref() {
                    tgt.ctx.uc_stack.ss_sp = stack.usable_ptr() as *mut c_void;
                    tgt.ctx.uc_stack.ss_size = stack.usable_len();
                    tgt.ctx.uc_stack.ss_flags = 0;
                }
                tgt.ctx.uc_link = std::ptr::null_mut();
                unsafe { libc::makecontext(&mut tgt.ctx, fiber_trampoline, 0) };
                tgt.started = true;
            }
            tgt.refs.fetch_add(1, Ordering::Relaxed);
            let tgt_ptr: *const Fiber = &**tgt;
            let tgt_bounds = (tgt.stack_lo, tgt.stack_hi);
            ((&raw mut tgt.ctx, tgt_ptr as usize), tgt_bounds)
        };
        let Some(cur) = fibers.get_mut(&current) else {
            unsafe { &*(tgt_ptr as *const Fiber) }
                .refs
                .fetch_sub(1, Ordering::Relaxed);
            return false;
        };
        cur.refs.fetch_add(1, Ordering::Relaxed);
        (&raw mut cur.ctx, tgt_ctx, tgt_bounds)
    };
    CURRENT_FIBER.set(target);
    teb_set_stack(tgt_bounds.0, tgt_bounds.1, target);
    unsafe { libc::swapcontext(cur_ctx, tgt_ctx) };
    fiber_release_ref(target);
    fiber_release_ref(current);
    true
}

/// # Safety
/// `entry` is a valid fiber entry point when non-null.
pub unsafe extern "win64" fn CreateFiber(
    stack_size: usize,
    entry: usize,
    param: *mut c_void,
) -> HANDLE {
    guard(ptr::null_mut(), || {
        require(entry != 0, ERROR_INVALID_PARAMETER)?;
        require(stack_size <= (256 << 20), ERROR_NOT_ENOUGH_MEMORY)?;
        let stack = GuardedFiberStack::new(stack_size).ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        let low = stack.usable_ptr() as usize;
        let bounds = (low, low + stack.usable_len());
        Ok(register_fiber(Some(stack), entry, param as usize, bounds) as HANDLE)
    })
}

/// # Safety
/// `fiber` came from `CreateFiber`/`ConvertThreadToFiber` on this thread family.
pub unsafe extern "win64" fn DeleteFiber(fiber: HANDLE) {
    let handle = fiber as usize;
    if handle != 0 && CURRENT_FIBER.get() == handle {
        // Deleting the running fiber is undefined on Windows; refuse it.
        set_last_error(ERROR_INVALID_PARAMETER);
        return;
    }
    let taken = locked(&FIBERS).remove(&handle);
    if let Some(boxed) = taken {
        let ptr = Box::into_raw(boxed);
        if unsafe { &*ptr }.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
            drop(unsafe { Box::from_raw(ptr) });
        }
        // Otherwise orphaned: the last in-flight switch release reclaims it.
    }
}

/// # Safety
/// `fiber` came from `CreateFiber`/`ConvertThreadToFiber`.
pub unsafe extern "win64" fn SwitchToFiber(fiber: HANDLE) {
    if !fiber_switch(fiber as usize) {
        set_last_error(ERROR_INVALID_PARAMETER);
    }
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn ConvertThreadToFiber(param: *mut c_void) -> HANDLE {
    let handle = match CURRENT_FIBER.get() {
        0 => convert_current_thread(param as usize),
        current => current,
    };
    handle as HANDLE
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn GetCurrentFiber() -> HANDLE {
    CURRENT_FIBER.get() as HANDLE
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn IsThreadAFiber() -> BOOL {
    BOOL::from(CURRENT_FIBER.get() != 0)
}

struct ModuleSnap {
    base: usize,
    size: u32,
    name: String,
    path: String,
}

fn module_snap(image: crate::loader::ModuleImage) -> ModuleSnap {
    let path = module_full_path(image.base).unwrap_or_else(|| image.name.clone());
    ModuleSnap {
        base: image.base,
        size: image.size,
        name: image.name,
        path,
    }
}

enum SnapshotData {
    Threads(Vec<u32>, usize),
    Modules(Vec<ModuleSnap>, usize),
}

static SNAPSHOTS: LazyLock<Mutex<HashMap<usize, SnapshotData>>> = LazyLock::new(Default::default);

fn this_process(process: HANDLE) -> Result<(), u32> {
    require(process == CURRENT_PROCESS_HANDLE, ERROR_INVALID_HANDLE)
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> HANDLE {
    if pid != 0 && pid != std::process::id() {
        return fail(ERROR_INVALID_PARAMETER, usize::MAX as HANDLE);
    }
    let data = if flags & 0x8 != 0 {
        SnapshotData::Modules(module_images().into_iter().map(module_snap).collect(), 0)
    } else {
        let mut tids: Vec<u32> = std::fs::read_dir("/proc/self/task")
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| entry.file_name().to_string_lossy().parse().ok())
            .collect();
        tids.sort_unstable();
        SnapshotData::Threads(tids, 0)
    };
    let handle = Box::leak(Box::new(0u64)) as *mut u64 as usize;
    let mut snapshots = locked(&SNAPSHOTS);
    snapshots.insert(handle, data);
    // Bound the table: snapshot handles cannot be closed through CloseHandle
    // (they are not sync-table handles), so evict old snapshots instead of
    // leaking without limit. An evicted handle then reads as invalid.
    while snapshots.len() > 8 {
        let victim = *snapshots.keys().next().expect("non-empty above 8");
        if victim == handle {
            break;
        }
        snapshots.remove(&victim);
    }
    handle as HANDLE
}

unsafe fn thread_entry_next(snapshot: HANDLE, entry: *mut u8, rewind: bool) -> BOOL {
    guard(0, || {
        require(!entry.is_null(), ERROR_INVALID_PARAMETER)?;
        // SAFETY: the caller guarantees a THREADENTRY32 (dwSize first member).
        let size = unsafe { entry.cast::<u32>().read_unaligned() };
        require(size >= 28, ERROR_INVALID_PARAMETER)?;
        let mut snapshots = locked(&SNAPSHOTS);
        let Some(SnapshotData::Threads(threads, index)) = snapshots.get_mut(&(snapshot as usize))
        else {
            return Err(ERROR_INVALID_HANDLE);
        };
        if rewind {
            *index = 0;
        }
        let tid = *threads.get(*index).ok_or(ERROR_NO_MORE_FILES)?;
        *index += 1;
        let fields: [u32; 6] = [0, tid, std::process::id(), 8, 0, 0];
        // SAFETY: the caller guarantees at least `dwSize` writable bytes.
        unsafe { entry.add(4).cast::<[u32; 6]>().write_unaligned(fields) };
        Ok(1)
    })
}

/// # Safety
/// `entry` points to a `THREADENTRY32` whose `dwSize` is set by the caller.
pub unsafe extern "win64" fn Thread32First(snapshot: HANDLE, entry: *mut u8) -> BOOL {
    unsafe { thread_entry_next(snapshot, entry, true) }
}

/// # Safety
/// `entry` points to a `THREADENTRY32` whose `dwSize` is set by the caller.
pub unsafe extern "win64" fn Thread32Next(snapshot: HANDLE, entry: *mut u8) -> BOOL {
    unsafe { thread_entry_next(snapshot, entry, false) }
}

/// # Safety
/// `context` holds a 1232-byte x64 `CONTEXT` when `thread` is the caller.
pub unsafe extern "win64" fn GetThreadContext(thread: HANDLE, context: *mut c_void) -> BOOL {
    guard(0, || {
        require(!context.is_null(), ERROR_INVALID_PARAMETER)?;
        require(thread == CURRENT_THREAD_HANDLE, ERROR_ACCESS_DENIED)?;
        let mut uc: libc::ucontext_t = unsafe { std::mem::zeroed() };
        unsafe { libc::getcontext(&mut uc) };
        let gregs = &uc.uc_mcontext.gregs;
        let registers = [
            libc::REG_RAX,
            libc::REG_RCX,
            libc::REG_RDX,
            libc::REG_RBX,
            libc::REG_RSP,
            libc::REG_RBP,
            libc::REG_RSI,
            libc::REG_RDI,
        ];
        let registers = registers
            .into_iter()
            .chain((0..8).map(|slot| libc::REG_R8 + slot))
            .chain([libc::REG_RIP]);
        let context = context.cast::<u8>();
        // SAFETY: the caller guarantees 1232 writable bytes at `context`.
        unsafe {
            ptr::write_bytes(context, 0, 1232);
            context.add(48).cast::<u32>().write_unaligned(0x100003);
            for (slot, register) in registers.enumerate() {
                let value = gregs[register as usize] as u64;
                context
                    .add(120 + slot * 8)
                    .cast::<u64>()
                    .write_unaligned(value);
            }
        }
        Ok(1)
    })
}

/// `CONTEXT` application to a running thread is not attempted: the caller
/// (self) succeeds as a no-op, others are refused.
///
/// # Safety
/// `context` is null or a readable `CONTEXT` (1232 bytes).
pub unsafe extern "win64" fn SetThreadContext(thread: HANDLE, context: *const c_void) -> BOOL {
    guard(0, || {
        require(!context.is_null(), ERROR_INVALID_PARAMETER)?;
        require(thread == CURRENT_THREAD_HANDLE, ERROR_ACCESS_DENIED)?;
        Ok(1)
    })
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn OpenProcess(_access: u32, _inherit: BOOL, pid: u32) -> HANDLE {
    if pid == std::process::id() {
        CURRENT_PROCESS_HANDLE
    } else {
        fail(ERROR_ACCESS_DENIED, ptr::null_mut())
    }
}

/// # Safety
/// `buffer`/`size` follow the `QueryFullProcessImageNameW` contract.
pub unsafe extern "win64" fn QueryFullProcessImageNameW(
    process: HANDLE,
    _flags: u32,
    buffer: *mut u16,
    size: *mut u32,
) -> BOOL {
    guard(0, || {
        require(!size.is_null(), ERROR_INVALID_PARAMETER)?;
        this_process(process)?;
        let text = std::fs::read_link("/proc/self/exe")
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default();
        let units: Vec<u16> = text.encode_utf16().collect();
        let needed = units.len() + 1;
        if buffer.is_null() || (unsafe { *size } as usize) < needed {
            // SAFETY: the caller's promise.
            unsafe { *size = needed as u32 };
            return Err(ERROR_INSUFFICIENT_BUFFER);
        }
        // SAFETY: the caller's promise.
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
            *buffer.add(units.len()) = 0;
            *size = units.len() as u32;
        }
        Ok(1)
    })
}

fn memory_regions() -> Vec<(usize, usize, String)> {
    let mut regions = Vec::new();
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return regions;
    };
    for line in maps.lines() {
        let Some((range, rest)) = line.split_once(' ') else {
            continue;
        };
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        if rest.contains("---p") {
            continue;
        }
        let path = rest
            .rsplit_once("  ")
            .map(|(_, path)| path.trim().to_string())
            .unwrap_or_default();
        regions.push((start, end, path));
    }
    regions.sort_unstable_by_key(|&(start, _, _)| start);
    regions
}

/// Whether `len` bytes from `addr` lie inside one region. `regions` is sorted by start and does
/// not overlap, as `memory_regions` leaves it, so only the last region that starts at or before
/// `addr` can hold them. A module scan asks this for every region, so searching the whole list
/// each time made the scan quadratic.
fn region_holds(regions: &[(usize, usize, String)], addr: usize, len: usize) -> bool {
    let after = regions.partition_point(|&(start, _, _)| start <= addr);
    after > 0
        && addr
            .checked_add(len)
            .is_some_and(|last| last <= regions[after - 1].1)
}

fn pe_info_at(
    base: usize,
    regions: &[(usize, usize, String)],
) -> Option<(u32, u32, Option<String>)> {
    fn read<T: Copy>(regions: &[(usize, usize, String)], addr: usize) -> Option<T> {
        if !region_holds(regions, addr, std::mem::size_of::<T>()) {
            return None;
        }
        // process_vm_readv, not a direct deref: the maps snapshot can lag a
        // concurrent munmap (the loader maps/unmaps during startup), and a
        // direct read would fault the host instead of reporting no image.
        let mut value = std::mem::MaybeUninit::<T>::uninit();
        let local = libc::iovec {
            iov_base: value.as_mut_ptr().cast::<c_void>(),
            iov_len: std::mem::size_of::<T>(),
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: std::mem::size_of::<T>(),
        };
        let copied = unsafe {
            libc::process_vm_readv(
                libc::getpid(),
                &local,
                1,
                &remote,
                1,
                0,
            )
        };
        if copied == std::mem::size_of::<T>() as isize {
            // SAFETY: process_vm_readv filled the whole value.
            Some(unsafe { value.assume_init() })
        } else {
            None
        }
    }
    if read::<u16>(regions, base)? != 0x5A4D {
        return None;
    }
    let lfanew = read::<i32>(regions, base + 0x3C)? as usize;
    if lfanew > 4096 {
        return None;
    }
    if read::<u32>(regions, base + lfanew)? != 0x0000_4550 {
        return None;
    }
    if read::<u16>(regions, base + lfanew + 4)? != 0x8664 {
        return None;
    }
    let opt = base + lfanew + 24;
    let entry = read::<u32>(regions, opt + 16)?;
    let size_of_image = read::<u32>(regions, opt + 56)?;
    if size_of_image == 0 {
        return None;
    }
    // CodeView PDB path from the debug directory (entry 6 at opt+160).
    let mut pdb = None;
    if let (Some(debug_rva), Some(debug_size)) = (
        read::<u32>(regions, opt + 160),
        read::<u32>(regions, opt + 164),
    ) && debug_rva != 0
        && debug_size >= 28
    {
        let count = (debug_size / 28) as usize;
        for index in 0..count.min(64) {
            let entry_at = base + debug_rva as usize + index * 28;
            let Some(kind) = read::<u32>(regions, entry_at + 12) else {
                break;
            };
            if kind != 2 {
                continue;
            }
            let Some(data_rva) = read::<u32>(regions, entry_at + 20) else {
                break;
            };
            let at = base + data_rva as usize;
            if read::<u32>(regions, at) == Some(0x5344_5352) {
                let mut path = String::new();
                for offset in 24..24 + 1024 {
                    match read::<u8>(regions, at + offset) {
                        Some(0) | None => break,
                        Some(byte) => path.push(byte as char),
                    }
                }
                pdb = Some(path);
            }
            break;
        }
    }
    Some((size_of_image, entry, pdb))
}

/// Windows places every image on a 64 KiB boundary and the loader maps them that way, so a region
/// starting anywhere else is not worth a read: most regions are skipped without a system call.
const IMAGE_ALIGNMENT: usize = 64 << 10;

fn module_bases(regions: &[(usize, usize, String)]) -> Vec<usize> {
    let mut bases: Vec<usize> = regions
        .iter()
        .map(|&(start, _, _)| start)
        .filter(|&start| start % IMAGE_ALIGNMENT == 0 && pe_info_at(start, regions).is_some())
        .collect();
    bases.sort_unstable();
    bases.dedup();
    bases
}

fn module_images_with(
    registered: Option<Vec<crate::loader::ModuleImage>>,
    regions: &[(usize, usize, String)],
) -> Vec<crate::loader::ModuleImage> {
    let mut images: Vec<crate::loader::ModuleImage> = match registered {
        Some(images) => images,
        None => module_bases(regions)
            .into_iter()
            .filter_map(|base| {
                let (size, entry, _) = pe_info_at(base, regions)?;
                let (name, _) = module_display_name(base, regions);
                Some(crate::loader::ModuleImage {
                    base,
                    size,
                    entry,
                    name,
                })
            })
            .collect(),
    };
    images.sort_unstable_by_key(|image| image.base);
    images.dedup_by_key(|image| image.base);
    images
}

fn module_images() -> Vec<crate::loader::ModuleImage> {
    let Some(images) = crate::loader::images() else {
        return module_images_with(None, &memory_regions());
    };
    let mut images = module_images_with(Some(images), &[]);
    if let Some(main) = crate::loader::main()
        && let Some(at) = images.iter().position(|image| image.base == main)
    {
        images[..=at].rotate_right(1);
    }
    images
}

fn module_name(base: usize) -> Option<String> {
    if let Some(image) = crate::loader::image(base)
        && !image.name.is_empty()
    {
        return Some(image.name);
    }
    if let Some(path) = crate::loader::module_path(base)
        && let Some(name) = path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
    {
        return Some(name.to_string());
    }
    let regions = memory_regions();
    let (name, _) = module_display_name(base, &regions);
    (!name.is_empty()).then_some(name)
}

/// # Safety
/// Buffer pointers follow the `K32EnumProcessModules` contract.
pub unsafe extern "win64" fn K32EnumProcessModules(
    process: HANDLE,
    modules: *mut usize,
    cb: u32,
    needed: *mut u32,
) -> BOOL {
    if process != CURRENT_PROCESS_HANDLE {
        return fail(ERROR_INVALID_HANDLE, 0);
    }
    let bases: Vec<usize> = module_images()
        .into_iter()
        .map(|image| image.base)
        .collect();
    // SAFETY: the caller's promise.
    unsafe { put(needed, (bases.len() * size_of::<usize>()) as u32) };
    if !modules.is_null() {
        let count = (cb as usize / size_of::<usize>()).min(bases.len());
        // SAFETY: the caller guarantees `cb` bytes at `modules`.
        unsafe { ptr::copy_nonoverlapping(bases.as_ptr(), modules, count) };
    }
    1
}

/// # Safety
/// `info` holds a 24-byte `MODULEINFO` when `size` >= 24.
pub unsafe extern "win64" fn K32GetModuleInformation(
    process: HANDLE,
    module: *mut c_void,
    info: *mut u8,
    size: u32,
) -> BOOL {
    guard(0, || {
        this_process(process)?;
        require(!info.is_null() && size >= 24, ERROR_INVALID_PARAMETER)?;
        let base = module as usize;
        let image = crate::loader::image(base).or_else(|| {
            if crate::loader::images().is_some() {
                return None;
            }
            module_images_with(None, &memory_regions())
                .into_iter()
                .find(|image| image.base == base)
        });
        let image = image.ok_or(ERROR_INVALID_PARAMETER)?;
        let entry = match image.entry {
            0 => 0,
            rva => base + rva as usize,
        };
        // SAFETY: the caller's promise.
        unsafe {
            (info as *mut usize).write_unaligned(base);
            (info.add(8) as *mut u32).write_unaligned(image.size);
            (info.add(12) as *mut u32).write_unaligned(0);
            (info.add(16) as *mut usize).write_unaligned(entry);
        }
        Ok(1)
    })
}

/// (display name, exe path) for a module base: CodeView PDB stem with an
/// `.exe` suffix wins, then the mapped file's basename; the path is the
/// mapped pathname, falling back to the name for anonymous images.
fn module_display_name(base: usize, regions: &[(usize, usize, String)]) -> (String, String) {
    let pdb_name = pe_info_at(base, regions)
        .and_then(|(_, _, pdb)| pdb)
        .map(|pdb| {
            let file = pdb.rsplit(['\\', '/']).next().unwrap_or(&pdb);
            file.strip_suffix(".pdb")
                .map(|stem| format!("{stem}.exe"))
                .unwrap_or_else(|| file.to_string())
        });
    let mapped_path = regions
        .iter()
        .find(|(start, end, path)| !path.is_empty() && base >= *start && base < *end)
        .map(|(_, _, path)| path.clone())
        .unwrap_or_default();
    // The registered module path's real file name wins: it is the name the
    // guest loaded the image by, unlike the PDB stem (a title DLL would
    // otherwise present as `<stem>.exe`).
    let registered = crate::loader::module_path(base)
        .and_then(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .filter(|name| !name.is_empty());
    let name = registered
        .or_else(|| pdb_name.filter(|name| !name.is_empty()))
        .or_else(|| {
            mapped_path
                .rsplit('/')
                .next()
                .filter(|name| !name.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_default();
    let path = if mapped_path.is_empty() { name.clone() } else { mapped_path };
    (name, path)
}

unsafe fn module_entry_next<T: Text>(snapshot: HANDLE, entry: *mut u8, rewind: bool) -> BOOL {
    guard(0, || {
        require(!entry.is_null(), ERROR_INVALID_PARAMETER)?;
        let path_at = 48 + 256 * size_of::<T>();
        let size = unsafe { entry.cast::<u32>().read_unaligned() } as usize;
        require(
            size >= path_at + 260 * size_of::<T>(),
            ERROR_INVALID_PARAMETER,
        )?;
        let (base, image_size, name, path) = {
            let mut snapshots = locked(&SNAPSHOTS);
            let Some(SnapshotData::Modules(modules, index)) =
                snapshots.get_mut(&(snapshot as usize))
            else {
                return Err(ERROR_INVALID_HANDLE);
            };
            if rewind {
                *index = 0;
            }
            let module = modules.get(*index).ok_or(ERROR_NO_MORE_FILES)?;
            *index += 1;
            (
                module.base,
                module.size,
                T::encode(&module.name),
                T::encode(&module.path),
            )
        };
        let fields: [u32; 4] = [0, std::process::id(), 0, 0];
        // SAFETY: the caller guarantees `dwSize` writable bytes at `entry`.
        unsafe {
            entry.add(4).cast::<[u32; 4]>().write_unaligned(fields);
            (entry.add(24) as *mut usize).write_unaligned(base);
            (entry.add(32) as *mut u32).write_unaligned(image_size);
            (entry.add(40) as *mut usize).write_unaligned(base);
            crate::fs::copy_text(&name, entry.add(48).cast::<T>(), 256);
            crate::fs::copy_text(&path, entry.add(path_at).cast::<T>(), 260);
        }
        Ok(1)
    })
}

unsafe fn module_text<T: Text>(
    process: HANDLE,
    buffer: *mut T,
    size: u32,
    text: impl FnOnce() -> Option<String>,
) -> u32 {
    guard(0, || {
        this_process(process)?;
        require(!buffer.is_null() && size != 0, ERROR_INVALID_PARAMETER)?;
        let text = text().ok_or(ERROR_INVALID_HANDLE)?;
        Ok(unsafe { crate::fs::copy_text(&T::encode(&text), buffer, size as usize) } as u32)
    })
}

text_pairs! {
    pub type Ansi = u8;
    fn Module32FirstA, Module32FirstW(snapshot: HANDLE, entry: *mut u8) -> BOOL {
        unsafe { module_entry_next::<T>(snapshot, entry, true) }
    }

    fn Module32NextA, Module32NextW(snapshot: HANDLE, entry: *mut u8) -> BOOL {
        unsafe { module_entry_next::<T>(snapshot, entry, false) }
    }

    fn K32GetModuleBaseNameA, K32GetModuleBaseNameW(
        process: HANDLE,
        module: *mut c_void,
        buffer: *mut T,
        nchars: u32,
    ) -> u32 {
        let name = || Some(module_name(module as usize).unwrap_or_default());
        unsafe { module_text(process, buffer, nchars, name) }
    }

    fn K32GetModuleFileNameExA, K32GetModuleFileNameExW(
        process: HANDLE,
        module: *mut c_void,
        buffer: *mut T,
        size: u32,
    ) -> u32 {
        unsafe { module_text(process, buffer, size, || module_full_path(module as usize)) }
    }
}

fn module_full_path(base: usize) -> Option<String> {
    if let Some(path) = crate::loader::module_path(base) {
        return Some(crate::fs::host_to_win_path(&path));
    }
    if let Some(image) = crate::loader::image(base)
        && !image.name.is_empty()
    {
        return Some(image.name);
    }
    let (_, path) = module_display_name(base, &memory_regions());
    (!path.is_empty()).then_some(path)
}

/// # Safety
/// `buffer` holds `size` bytes and `base_address` is writable for `size`
/// bytes in this process (the only process accepted).
pub unsafe extern "win64" fn WriteProcessMemory(
    process: HANDLE,
    base_address: *mut c_void,
    buffer: *const c_void,
    size: usize,
    bytes_written: *mut usize,
) -> BOOL {
    guard(0, || {
        this_process(process)?;
        require(!base_address.is_null() && !buffer.is_null(), ERROR_NOACCESS)?;
        if size == 0 || size > isize::MAX as usize {
            // SAFETY: caller passed a writable out-pointer.
            unsafe { put(bytes_written, 0) };
            require(size == 0, ERROR_NOACCESS)?;
            return Ok(1);
        }
        let base = base_address as usize;
        let mut copied = 0;
        while copied < size {
            let at = base.wrapping_add(copied);
            let wrote = write_self_piece(at, buffer.wrapping_byte_add(copied), size - copied);
            if wrote == 0 {
                break;
            }
            copied += wrote;
        }
        // SAFETY: caller passed a writable out-pointer.
        unsafe { put(bytes_written, copied) };
        if copied < size {
            tracing::warn!(
                address = base,
                size,
                copied,
                "WriteProcessMemory refused: the destination is not writable"
            );
            return Err(if copied == 0 {
                ERROR_NOACCESS
            } else {
                ERROR_PARTIAL_COPY
            });
        }
        Ok(1)
    })
}

fn write_self(at: usize, from: *const c_void, len: usize) -> usize {
    // The kernel and the guard write there: write-watched card pages are opened for them.
    let _opened = pengvin_linux::mem::dirty::open(at, len);
    // SAFETY: the caller of `WriteProcessMemory` promised `len` bytes at `from`, and that the
    // memory at `at` is its own to write.
    unsafe {
        let bytes = std::slice::from_raw_parts(from.cast::<u8>(), len);
        pengvin_linux::mem::copy_to(at, bytes)
    }
}

fn write_self_piece(at: usize, from: *const c_void, len: usize) -> usize {
    use pengvin_linux::mem::{self, Access, PAGE, State};
    let run = mem::query(at).filter(|run| run.state == State::Committed && run.run.end > at);
    let Some(run) = run else {
        return write_self(at, from, len);
    };
    let len = len.min(run.run.end - at);
    if run.access != Access::ReadExecute {
        return write_self(at, from, len);
    }
    let page = at - at % PAGE;
    let span = (at + len).next_multiple_of(PAGE) - page;
    if mem::protect(page, span, Access::ReadWriteExecute).is_err() {
        return 0;
    }
    let wrote = write_self(at, from, len);
    if let Err(why) = mem::protect(page, span, Access::ReadExecute) {
        tracing::warn!(address = page, size = span, %why, "WriteProcessMemory left code writable");
    }
    wrote
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`.
pub unsafe extern "win64" fn CreateProcessW(
    _application_name: *const u16,
    _command_line: *mut u16,
    _process_attributes: *const c_void,
    _thread_attributes: *const c_void,
    _inherit_handles: BOOL,
    _creation_flags: u32,
    _environment: *mut c_void,
    _current_directory: *const u16,
    _startup_info: *const c_void,
    _process_information: *mut c_void,
) -> BOOL {
    // A mod spawning an arbitrary host process is not part of this runtime's
    // guest contract; refuse explicitly rather than reporting success.
    tracing::warn!("CreateProcessW refused: the host does not spawn guest processes");
    fail(ERROR_CALL_NOT_IMPLEMENTED, 0)
}

/// # Safety
/// `exit_code` is null or writable.
pub unsafe extern "win64" fn GetExitCodeProcess(process: HANDLE, exit_code: *mut u32) -> BOOL {
    guard(0, || {
        require(!exit_code.is_null(), ERROR_INVALID_PARAMETER)?;
        this_process(process)?;
        // SAFETY: checked non-null; caller passes writable storage.
        unsafe { exit_code.write_unaligned(STILL_ACTIVE) };
        Ok(1)
    })
}

/// # Safety
/// `buffer` holds `size` bytes and `base_address` is readable for `size`
/// bytes in this process (the only process accepted).
pub unsafe extern "win64" fn ReadProcessMemory(
    process: HANDLE,
    base_address: *const c_void,
    buffer: *mut c_void,
    size: usize,
    bytes_read: *mut usize,
) -> BOOL {
    guard(0, || {
        this_process(process)?;
        require(!base_address.is_null() && !buffer.is_null(), ERROR_NOACCESS)?;
        // Probing unmapped or `PROT_NONE` pages returns `FALSE` (`ERROR_PARTIAL_COPY`) instead of
        // raising `SIGSEGV`, matching Windows `ReadProcessMemory` semantics.
        let copied = if size == 0 || size > isize::MAX as usize {
            0
        } else {
            // SAFETY: the caller's `buffer` holds `size` bytes.
            let into = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<u8>(), size) };
            // As in `write_self`.
            let _opened = pengvin_linux::mem::dirty::open(buffer as usize, size);
            pengvin_linux::mem::copy_from(base_address as usize, into)
        };
        // SAFETY: caller passed a writable out-pointer.
        unsafe { put(bytes_read, copied) };
        require(copied >= size, ERROR_PARTIAL_COPY)?;
        Ok(1)
    })
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        ReadProcessMemory, WriteProcessMemory, CreateProcessW, GetExitCodeProcess,
        CreateFiber, DeleteFiber, SwitchToFiber, ConvertThreadToFiber, IsThreadAFiber,
        GetCurrentFiber,
        CreateToolhelp32Snapshot, Thread32First, Thread32Next, Module32FirstW, Module32NextW,
        Module32FirstA, Module32NextA,
        GetThreadContext, SetThreadContext, OpenProcess, QueryFullProcessImageNameW,
        K32EnumProcessModules, K32GetModuleInformation, K32GetModuleBaseNameW, K32GetModuleBaseNameA,
        K32GetModuleFileNameExW, K32GetModuleFileNameExA,
        GetCurrentProcess, GetCurrentProcessId, GetProcessId,
        GetCurrentThread, GetCurrentThreadId, GetThreadId, OpenThread,
        SetThreadStackGuarantee, GetCurrentThreadStackLimits,
        CreateThread, CreateRemoteThreadEx, ExitThread, ExitProcess, GetExitCodeThread,
        SuspendThread, ResumeThread,
        SetThreadAffinityMask, GetThreadGroupAffinity, SetThreadGroupAffinity,
        SetThreadIdealProcessorEx,
        SetThreadPriority, GetThreadPriority, SetThreadDescription, SetProcessPriorityBoost,
        TlsAlloc, TlsFree, TlsGetValue, TlsSetValue,
        FlsAlloc, FlsFree, FlsGetValue, FlsSetValue,
        // api-ms-win-core-sysinfo routes to this slice (N04); the winmem
        // arm serves kernel32's mixed-DLL route (N03). Both delegate here.
        GetNativeSystemInfo, GlobalMemoryStatusEx, IsProcessorFeaturePresent,
        FlushProcessWriteBuffers, GetStartupInfoW,
        InitializeProcThreadAttributeList, UpdateProcThreadAttribute, DeleteProcThreadAttributeList,
        GetLogicalProcessorInformation, GetLogicalProcessorInformationEx,
        QueueUserWorkItem, CreateThreadpoolWork, SubmitThreadpoolWork,
        WaitForThreadpoolWorkCallbacks, CloseThreadpoolWork,
        CreateThreadpoolTimer, SetThreadpoolTimer, WaitForThreadpoolTimerCallbacks,
        CloseThreadpoolTimer,
        CreateThreadpoolWait, SetThreadpoolWait, WaitForThreadpoolWaitCallbacks, CloseThreadpoolWait,
        CallbackMayRunLong, DisassociateCurrentThreadFromCallback, FreeLibraryWhenCallbackReturns;
        // The extra filter-flag argument sits past the four the K32 form
        // reads, so the Ex entry-point aliases safely.
        "K32EnumProcessModulesEx" => K32EnumProcessModules as *const () as usize,
        "QueueUserAPC" => crate::apc::QueueUserAPC as *const () as usize,
        _ => return None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::{
        CloseHandle, CreateEventW, SetEvent, WAIT_OBJECT_0, WaitForSingleObject, parked,
    };
    use crate::time::INFINITE;

    static HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(super) type Start = unsafe extern "win64" fn(*mut c_void) -> u32;

    pub(super) fn start<T>(routine: Start, param: *const T, flags: u32) -> (HANDLE, u32) {
        let mut tid = 0u32;
        let param = param.cast_mut().cast();
        let thread = unsafe { CreateThread(ptr::null(), 0, Some(routine), param, flags, &mut tid) };
        assert!(!thread.is_null());
        (thread, tid)
    }

    pub(super) fn joined(thread: HANDLE) -> u32 {
        assert_eq!(WaitForSingleObject(thread, INFINITE), WAIT_OBJECT_0);
        let mut code = 0u32;
        assert_eq!(unsafe { GetExitCodeThread(thread, &mut code) }, TRUE);
        assert_eq!(CloseHandle(thread), TRUE);
        code
    }

    #[test]
    fn create_thread_wait_exit_code_and_n02_hooks() {
        let _guard = locked(&HOOK_TEST_LOCK);

        static TARGET_TID: AtomicU32 = AtomicU32::new(0);
        static TARGET_STARTS: AtomicU32 = AtomicU32::new(0);
        static TARGET_EXITS: AtomicU32 = AtomicU32::new(0);
        static TARGET_EXIT_CODE: AtomicU32 = AtomicU32::new(0);
        static TARGET_STACK_VALID: AtomicBool = AtomicBool::new(false);

        fn on_start(tid: u32, low: usize, high: usize) {
            if tid == TARGET_TID.load(Ordering::Acquire) {
                TARGET_STARTS.fetch_add(1, Ordering::SeqCst);
                if low > 0 && high > low {
                    TARGET_STACK_VALID.store(true, Ordering::SeqCst);
                }
            }
        }
        fn on_exit(tid: u32, code: u32) {
            if tid == TARGET_TID.load(Ordering::Acquire) {
                TARGET_EXIT_CODE.store(code, Ordering::SeqCst);
                TARGET_EXITS.fetch_add(1, Ordering::SeqCst);
            }
        }
        register_thread_hooks(Some(ThreadHooks {
            on_thread_start: on_start,
            on_thread_exit: on_exit,
        }));

        unsafe extern "win64" fn worker(param: *mut c_void) -> u32 {
            assert_eq!(WaitForSingleObject(param, INFINITE), WAIT_OBJECT_0);
            42
        }

        let gate = unsafe { CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
        let (th, tid) = start(worker, gate, CREATE_SUSPENDED);
        assert_ne!(tid, 0);
        assert_ne!(tid, GetCurrentThreadId());
        assert_eq!(GetThreadId(th), tid);
        TARGET_TID.store(tid, Ordering::Release);
        assert_eq!(ResumeThread(th), 1);

        let opened = OpenThread(0, FALSE, tid);
        assert!(!opened.is_null());
        assert_eq!(GetThreadId(opened), tid);

        let mut code = 0u32;
        assert_eq!(unsafe { GetExitCodeThread(th, &mut code) }, TRUE);
        assert_eq!(code, STILL_ACTIVE);

        assert_eq!(SetEvent(gate), TRUE);
        assert_eq!(joined(th), 42);

        register_thread_hooks(None);
        assert_eq!(TARGET_STARTS.load(Ordering::SeqCst), 1);
        assert_eq!(TARGET_EXITS.load(Ordering::SeqCst), 1);
        assert_eq!(TARGET_EXIT_CODE.load(Ordering::SeqCst), 42);
        assert!(TARGET_STACK_VALID.load(Ordering::SeqCst));

        assert_eq!(CloseHandle(opened), TRUE);
        assert_eq!(CloseHandle(gate), TRUE);
    }

    #[test]
    fn create_suspended_affinity_and_resume() {
        static RAN: AtomicBool = AtomicBool::new(false);
        static OBSERVED_MASK: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "win64" fn check_affinity(_param: *mut c_void) -> u32 {
            let mut ga = GROUP_AFFINITY::default();
            assert_eq!(
                unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut ga) },
                TRUE
            );
            OBSERVED_MASK.store(ga.Mask, Ordering::SeqCst);
            RAN.store(true, Ordering::SeqCst);
            7
        }

        let mut cur_ga = GROUP_AFFINITY::default();
        assert_eq!(
            unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut cur_ga) },
            TRUE
        );
        let single_cpu = cur_ga.Mask & cur_ga.Mask.wrapping_neg();
        assert_ne!(single_cpu, 0);

        let (th, tid) = start(check_affinity, ptr::null::<c_void>(), CREATE_SUSPENDED);
        parked::on_futex(tid);
        assert!(
            !RAN.load(Ordering::SeqCst),
            "suspended thread ran before ResumeThread"
        );

        assert_eq!(SetThreadAffinityMask(th, 0), 0);
        assert_eq!(last_error(), ERROR_INVALID_PARAMETER);
        let absent = 1usize << 63;
        if !pengvin_linux::cpu::allowed().contains(63) {
            assert_eq!(SetThreadAffinityMask(th, absent), cur_ga.Mask);
            let mut fallback = GROUP_AFFINITY::default();
            assert_eq!(unsafe { GetThreadGroupAffinity(th, &mut fallback) }, TRUE);
            assert_ne!(fallback.Mask, 0);
            assert_eq!(fallback.Mask & absent, 0);
        }
        assert_ne!(SetThreadAffinityMask(th, single_cpu), 0);
        assert_eq!(ResumeThread(th), 1);
        assert_eq!(joined(th), 7);
        assert!(RAN.load(Ordering::SeqCst));
        assert_eq!(OBSERVED_MASK.load(Ordering::SeqCst), single_cpu);
    }

    static STACK_RESERVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn create_thread_stack_is_the_windows_reserve() {
        const K: usize = 1024;
        const M: usize = 1024 * 1024;
        let _guard = locked(&STACK_RESERVE_TEST_LOCK);

        unsafe extern "win64" fn report_stack(param: *mut c_void) -> u32 {
            let mut low = 0usize;
            let mut high = 0usize;
            unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
            let local = (&low as *const usize) as usize;
            let size = if low < local && local < high {
                high - low
            } else {
                0
            };
            // SAFETY: the test passes a live `AtomicUsize` and joins the thread.
            unsafe { &*(param as *const AtomicUsize) }.store(size, Ordering::SeqCst);
            0
        }
        let stack_of = |size: usize, flags: u32| -> usize {
            let got = AtomicUsize::new(usize::MAX);
            let th = unsafe {
                CreateThread(
                    ptr::null(),
                    size,
                    Some(report_stack),
                    &got as *const AtomicUsize as *mut c_void,
                    flags,
                    ptr::null_mut(),
                )
            };
            assert!(!th.is_null());
            assert_eq!(WaitForSingleObject(th, INFINITE), WAIT_OBJECT_0);
            assert_eq!(CloseHandle(th), TRUE);
            got.load(Ordering::SeqCst)
        };

        // glibc hands a new thread the smallest cached stack of an exited
        // thread that is at least the size asked for and at most 4 times it,
        // and the test harness and the other tests leave 2 MiB stacks there,
        // so a 1 MiB request can come back as 2 MiB. Every size asked for
        // below is over 2 MiB, and they run in ascending order so none of our
        // own earlier stacks fits a later one.
        const DEFAULT: usize = 2 * M + 256 * K;
        set_default_stack_reserve(DEFAULT);
        let results = [
            (0, 0, DEFAULT),
            (64 * K, 0, DEFAULT),
            (5 * M / 2, STACK_SIZE_PARAM_IS_A_RESERVATION, 5 * M / 2),
            (5 * M / 2, 0, 3 * M),
        ]
        .map(|(size, flags, want)| (size, flags, want, stack_of(size, flags)));
        // The floor, last: a 256 KiB reservation must get at least 1 MiB. The
        // glibc cache may hand it a larger stack, so only the lower bound is
        // exact here.
        let floored = stack_of(256 * K, STACK_SIZE_PARAM_IS_A_RESERVATION);
        set_default_stack_reserve(0);
        assert!(
            floored + 64 * K >= M,
            "a 256 KiB reservation got a {floored:#x} stack, below the 1 MiB floor"
        );

        // glibc reports exactly the size it was given; the slack only allows
        // a libc that leaves its guard page or static TLS out of the report.
        const SLACK: usize = 64 * K;
        for (size, flags, want, got) in results {
            assert!(
                got.abs_diff(want) <= SLACK,
                "dwStackSize {size:#x} flags {flags:#x}: stack {got:#x}, want {want:#x}"
            );
        }
    }

    #[test]
    fn tls_isolation_and_slot_reuse_safety() {
        let slot = TlsAlloc();
        assert_ne!(slot, TLS_OUT_OF_INDEXES);

        set_last_error(1234);
        assert!(TlsGetValue(slot).is_null());
        assert_eq!(
            last_error(),
            ERROR_SUCCESS,
            "TlsGetValue must clear LastError"
        );

        assert_eq!(TlsSetValue(slot, 0x1111usize as *mut c_void), TRUE);
        assert_eq!(TlsGetValue(slot), 0x1111usize as *mut c_void);

        let other = std::thread::spawn(move || {
            assert!(TlsGetValue(slot).is_null());
            assert_eq!(TlsSetValue(slot, 0x2222usize as *mut c_void), TRUE);
            assert_eq!(TlsGetValue(slot), 0x2222usize as *mut c_void);
        });
        other.join().unwrap();
        assert_eq!(TlsGetValue(slot), 0x1111usize as *mut c_void);

        assert_eq!(TlsFree(slot), TRUE);
        let reused = TlsAlloc();
        assert_ne!(reused, TLS_OUT_OF_INDEXES);
        assert!(TlsGetValue(reused).is_null());
        assert_eq!(TlsFree(reused), TRUE);
    }

    #[test]
    fn threadpool_work_items_waiting_on_each_other_all_run() {
        const ITEMS: u32 = 32;
        struct Rendezvous {
            started: Mutex<u32>,
            all_started: pengvin_probe::Condvar,
            met: AtomicU32,
        }
        unsafe extern "win64" fn cb(_inst: *mut c_void, ctx: *mut c_void, _w: *mut TP_WORK) {
            // SAFETY: `ctx` is the `Rendezvous` the test keeps alive.
            let r = unsafe { &*(ctx as *const Rendezvous) };
            let mut started = r.started.lock().unwrap();
            *started += 1;
            r.all_started.notify_all();
            let (started, waited) = r
                .all_started
                .wait_timeout_while(started, Duration::from_secs(10), |n| *n < ITEMS)
                .unwrap();
            drop(started);
            if !waited.timed_out() {
                r.met.fetch_add(1, Ordering::SeqCst);
            }
        }
        let r = Rendezvous {
            started: Mutex::new(0),
            all_started: pengvin_probe::Condvar::new(),
            met: AtomicU32::new(0),
        };
        let work = unsafe {
            CreateThreadpoolWork(
                Some(cb),
                &r as *const Rendezvous as *mut c_void,
                ptr::null(),
            )
        };
        assert!(!work.is_null());
        for _ in 0..ITEMS {
            unsafe { SubmitThreadpoolWork(work) };
        }
        unsafe {
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
        assert_eq!(r.met.load(Ordering::SeqCst), ITEMS);
    }

    #[test]
    fn fiber_switch_round_trip() {
        static VALUE: AtomicU32 = AtomicU32::new(0);
        static SELF_FIBER: AtomicUsize = AtomicUsize::new(0);
        static SEEN_SELF: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "win64" fn entry(param: *mut c_void) {
            let host = param as usize;
            VALUE.store(42, Ordering::Relaxed);
            SEEN_SELF.store(unsafe { GetCurrentFiber() } as usize, Ordering::Relaxed);
            unsafe { SwitchToFiber(host as HANDLE) };
            VALUE.store(43, Ordering::Relaxed);
            unsafe { SwitchToFiber(host as HANDLE) };
        }

        let host = unsafe { ConvertThreadToFiber(std::ptr::null_mut()) };
        assert!(!host.is_null());
        assert_eq!(unsafe { IsThreadAFiber() }, TRUE);
        let fiber = unsafe { CreateFiber(0, entry as *const () as usize, host.cast::<c_void>()) };
        assert!(!fiber.is_null());
        SELF_FIBER.store(fiber as usize, Ordering::Relaxed);
        unsafe { SwitchToFiber(fiber) };
        assert_eq!(VALUE.load(Ordering::Relaxed), 42);
        assert_eq!(SEEN_SELF.load(Ordering::Relaxed), SELF_FIBER.load(Ordering::Relaxed));
        unsafe { SwitchToFiber(fiber) };
        assert_eq!(VALUE.load(Ordering::Relaxed), 43);
        unsafe { DeleteFiber(fiber) };
    }

    #[test]
    fn fiber_data_published_in_teb() {
        // The SDK-inline GetCurrentFiber reads TEB+0x20 (FiberData) directly
        // — no import resolves it — so conversion and every switch must
        // publish the running fiber there, not only host-side. The stack
        // fields (+0x08/+0x10) follow the running fiber's stack likewise.
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        static SEEN_LO: AtomicUsize = AtomicUsize::new(0);
        static SEEN_HI: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "win64" fn entry(param: *mut c_void) {
            let host = param as usize;
            let teb = teb_base();
            // SAFETY: the test TEB page stays mapped for the whole test.
            unsafe {
                SEEN.store((teb as *const usize).add(4).read(), Ordering::Relaxed);
                SEEN_HI.store((teb as *const usize).add(1).read(), Ordering::Relaxed);
                SEEN_LO.store((teb as *const usize).add(2).read(), Ordering::Relaxed);
            }
            unsafe { SwitchToFiber(host as HANDLE) };
        }

        // Restores this thread's GS on drop (including panic paths), so a
        // failed assert cannot leave the harness thread with a dangling GS.
        struct GsRestore(usize);
        impl Drop for GsRestore {
            fn drop(&mut self) {
                // SAFETY: restoring the saved GS base of this test thread.
                unsafe {
                    libc::syscall(
                        libc::SYS_arch_prctl,
                        0x1001 as libc::c_long,
                        self.0 as libc::c_ulong,
                    );
                }
            }
        }

        let page = vec![0u8; 0x4_0000].into_boxed_slice();
        let base = page.as_ptr() as usize;
        let mut saved_gs = 0usize;
        // SAFETY: get/set GS on this per-test thread; the guard restores it.
        // The stand-in TEB's stack fields point inside the page mapping.
        unsafe {
            (base as *mut usize).add(1).write(base + 0x3_0000);
            (base as *mut usize).add(2).write(base + 0x1000);
            let rc = libc::syscall(
                libc::SYS_arch_prctl,
                0x1004 as libc::c_long,
                &mut saved_gs as *mut usize as libc::c_ulong,
            );
            assert_eq!(rc, 0, "ARCH_GET_GS");
            let rc =
                libc::syscall(libc::SYS_arch_prctl, 0x1001 as libc::c_long, base as libc::c_ulong);
            assert_eq!(rc, 0, "ARCH_SET_GS");
        }
        let _restore = GsRestore(saved_gs);
        let read_field = |slot: usize| -> usize {
            // SAFETY: the stand-in TEB page stays mapped.
            unsafe { (base as *const usize).add(slot).read() }
        };
        let host = unsafe { ConvertThreadToFiber(std::ptr::null_mut()) };
        assert!(!host.is_null());
        assert_eq!(read_field(4), host as usize, "conversion publishes FiberData");
        assert_eq!(read_field(1), base + 0x3_0000, "conversion keeps StackBase");
        assert_eq!(read_field(2), base + 0x1000, "conversion keeps StackLimit");
        let fiber =
            unsafe { CreateFiber(0, entry as *const () as usize, host.cast::<c_void>()) };
        assert!(!fiber.is_null());
        unsafe { SwitchToFiber(fiber) };
        assert_eq!(SEEN.load(Ordering::Relaxed), fiber as usize, "switch publishes FiberData");
        assert_eq!(read_field(4), host as usize, "switch back restores FiberData");
        let (lo, hi) = (SEEN_LO.load(Ordering::Relaxed), SEEN_HI.load(Ordering::Relaxed));
        assert!(hi >= lo + 64 * 1024, "fiber stack fields ordered: {lo:#x}..{hi:#x}");
        assert_ne!(lo, base + 0x1000, "switch publishes the fiber stack, not the host stack");
        assert_eq!(read_field(1), base + 0x3_0000, "switch back restores StackBase");
        assert_eq!(read_field(2), base + 0x1000, "switch back restores StackLimit");
        let mut byte = [0u8; 1];
        let mut read = 0usize;
        let mut read_byte = |at: usize| unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                at as *const c_void,
                byte.as_mut_ptr().cast(),
                1,
                &mut read,
            )
        };
        // Guard page is PROT_NONE so ReadProcessMemory must fail cleanly.
        assert_eq!(read_byte(lo - 1), 0, "guard page must not be readable");
        // Usable stack right above guard page is readable.
        assert_ne!(read_byte(lo), 0, "usable fiber stack must be readable");
        let one = 1u8;
        let mut written = 0usize;
        let guard_write = unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                (lo - 1) as *mut c_void,
                (&one as *const u8).cast(),
                1,
                &mut written,
            )
        };
        assert_eq!(guard_write, 0, "guard page must not be writable");
        assert_eq!((last_error(), written), (998, 0));
        unsafe { DeleteFiber(fiber) };
    }

    #[test]
    fn set_thread_description_sets_procfs_comm_and_survives_exiting_threads() {
        // Live thread: verify procfs comm reflects the 15-byte truncated name.
        static HOLD: AtomicU32 = AtomicU32::new(0);
        unsafe extern "win64" fn wait_hold(_: *mut c_void) -> u32 {
            while HOLD.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            0
        }
        HOLD.store(0, Ordering::Release);
        let mut tid = 0u32;
        let th = unsafe { CreateThread(ptr::null(), 0, Some(wait_hold), ptr::null_mut(), 0, &mut tid) };
        assert!(!th.is_null());
        let name: Vec<u16> = "worker-thread-alpha\0".encode_utf16().collect();
        assert_eq!(unsafe { SetThreadDescription(th, name.as_ptr()) }, S_OK);
        let comm = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).unwrap();
        assert_eq!(comm.trim_end(), "worker-thread-a");
        HOLD.store(1, Ordering::Release);
        assert_eq!(WaitForSingleObject(th, INFINITE), WAIT_OBJECT_0);
        // Calling SetThreadDescription after exit must never touch a freed pthread_t.
        assert_eq!(unsafe { SetThreadDescription(th, name.as_ptr()) }, S_OK);
        assert_eq!(CloseHandle(th), TRUE);

        // Self-thread `prctl(PR_SET_NAME)` path on a dedicated worker thread.
        unsafe extern "win64" fn set_self_name(_: *mut c_void) -> u32 {
            let self_name: Vec<u16> = "self-prctl-name-long\0".encode_utf16().collect();
            assert_eq!(
                unsafe { SetThreadDescription(GetCurrentThread(), self_name.as_ptr()) },
                S_OK
            );
            let self_tid = GetCurrentThreadId();
            let comm =
                std::fs::read_to_string(format!("/proc/self/task/{self_tid}/comm")).unwrap();
            assert_eq!(comm.trim_end(), "self-prctl-name");
            0
        }
        let self_th = unsafe {
            CreateThread(
                ptr::null(),
                0,
                Some(set_self_name),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        assert!(!self_th.is_null());
        assert_eq!(WaitForSingleObject(self_th, INFINITE), WAIT_OBJECT_0);
        assert_eq!(CloseHandle(self_th), TRUE);

        // Race SetThreadDescription against immediately exiting detached threads.
        unsafe extern "win64" fn exit_fast(_: *mut c_void) -> u32 {
            0
        }
        for _ in 0..32 {
            let h = unsafe {
                CreateThread(ptr::null(), 0, Some(exit_fast), ptr::null_mut(), 0, ptr::null_mut())
            };
            assert!(!h.is_null());
            assert_eq!(unsafe { SetThreadDescription(h, name.as_ptr()) }, S_OK);
            assert_eq!(WaitForSingleObject(h, INFINITE), WAIT_OBJECT_0);
            assert_eq!(CloseHandle(h), TRUE);
        }
    }
}


//! Runs on the thread's alternate stack with `SIGUSR2` and `collect_signal()` blocked during dispatch.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use pengvin_probe::Mutex;

use libc::{
    SA_ONSTACK, SA_SIGINFO, SIGBUS, SIGFPE, SIGILL, SIGSEGV, SIGTRAP, c_int, siginfo_t, ucontext_t,
};

pub const SIGNALS: [c_int; 5] = [SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP];

pub fn collect_signal() -> c_int {
    libc::SIGRTMIN() + 3
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Order {
    Far = 0,
    Guarded = 1,
    Dirty = 2,
    Instructions = 3,
    Watches = 4,
    ModGuard = 5,
    Title = 6,
    Crash = 7,
}

const PLACES: usize = 8;

/// Runs in a synchronous signal handler: must be async-signal-safe, lock-free, and allocation-free.
pub type Consumer = unsafe fn(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool;

static CONSUMERS: [AtomicUsize; PLACES] = [const { AtomicUsize::new(0) }; PLACES];

/// The signals each place asked for, one bit per signal number; written before its consumer.
static ASKED: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];

/// Registration is never in the handler: registrants take this lock, the handler reads the
/// tables without it.
static REGISTERING: Mutex<()> = Mutex::new(());

struct Previous([libc::sigaction; 5]);

static PREVIOUS: OnceLock<Previous> = OnceLock::new();

static INSTALLED: OnceLock<Result<(), String>> = OnceLock::new();

fn bits(signals: &[c_int]) -> u64 {
    signals
        .iter()
        .filter(|&&s| (1..64).contains(&s))
        .fold(0, |m, &s| m | 1 << s)
}

pub fn register(place: Order, signals: &[c_int], consumer: Consumer) -> Result<(), String> {
    install()?;
    let _held = REGISTERING.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &CONSUMERS[place as usize];
    let held = slot.load(Ordering::Acquire);
    if held != 0 {
        let same = held == consumer as usize
            && ASKED[place as usize].load(Ordering::Acquire) == bits(signals);
        return if same {
            Ok(())
        } else {
            Err(format!("the fault router's place {place:?} is taken"))
        };
    }
    ASKED[place as usize].store(bits(signals), Ordering::Release);
    slot.store(consumer as usize, Ordering::Release);
    Ok(())
}

pub fn install() -> Result<(), String> {
    INSTALLED.get_or_init(install_once).clone()
}

fn install_once() -> Result<(), String> {
    register_guarded_regions();
    // SAFETY: zeroed actions, filled by the kernel.
    let mut previous: [libc::sigaction; 5] = unsafe { std::mem::zeroed() };
    for (slot, &sig) in previous.iter_mut().zip(&SIGNALS) {
        // SAFETY: reading the current action.
        unsafe { libc::sigaction(sig, std::ptr::null(), slot) };
        if slot.sa_sigaction != libc::SIG_DFL && slot.sa_sigaction != libc::SIG_IGN {
            let msg = format!(
                "fault router: signal {sig} had a handler before ours ({:#x}); it is called last\n",
                slot.sa_sigaction
            );
            // Straight to the descriptor, not std's stderr: a thread holding its lock may be
            // waiting on this one-time install.
            // SAFETY: a plain write of our own bytes.
            unsafe { libc::write(libc::STDERR_FILENO, msg.as_ptr().cast(), msg.len()) };
        }
    }
    PREVIOUS.get_or_init(|| Previous(previous));
    for &sig in &SIGNALS {
        // SAFETY: our handler. `SA_NODEFER`: a fault inside a consumer comes back to the router
        // (see `on_signal`) instead of the kernel's forced default action; the asynchronous
        // signals named in the module doc stay blocked while it runs.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as *const () as usize;
            action.sa_flags = SA_SIGINFO | SA_ONSTACK | libc::SA_NODEFER;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaddset(&mut action.sa_mask, libc::SIGUSR2);
            libc::sigaddset(&mut action.sa_mask, collect_signal());
            if libc::sigaction(sig, &action, std::ptr::null_mut()) != 0 {
                return Err(format!(
                    "installing the fault router for signal {sig}: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
    }
    Ok(())
}

thread_local! {
    static RUNNING: Cell<usize> = const { Cell::new(0) };
}

const PLACE_NAMES: [&str; PLACES] = [
    "Far",
    "Guarded",
    "Dirty",
    "Instructions",
    "Watches",
    "ModGuard",
    "Title",
    "Crash",
];

extern "C" fn on_signal(sig: c_int, info: *mut siginfo_t, uc: *mut c_void) {
    if info.is_null() || uc.is_null() {
        // SAFETY: the kernel's arguments, passed on.
        unsafe { chain(sig, info, uc) };
        return;
    }
    // SAFETY: errno is this thread's; the kernel passes its own signal frame.
    unsafe {
        let errno = *libc::__errno_location();
        let (info, uc_ref) = (&*info, &mut *(uc as *mut ucontext_t));
        let running = RUNNING.with(Cell::get);
        if running != 0 {
            if running != Order::Far as usize + 1 && offer_at(Order::Far as usize, sig, info, uc_ref) {
                *libc::__errno_location() = errno;
                return;
            }
            // A fault inside a consumer: guarded regions take it; when `Instructions` writes
            // through `zero_lines` into a write-watched page, `Dirty` may open the page first
            // (`SIGSEGV` from `mprotect`, `SIGBUS` from the signalled userfaultfd).
            if running == Order::Instructions as usize + 1
                && matches!(sig, SIGSEGV | SIGBUS)
                && offer_at(Order::Dirty as usize, sig, info, uc_ref)
            {
                *libc::__errno_location() = errno;
                return;
            }
            if offer_at(Order::Guarded as usize, sig, info, uc_ref) {
                *libc::__errno_location() = errno;
                return;
            }
            let mut line =
                *b"fault router: a fault inside the                 consumer; default action\n";
            let name = PLACE_NAMES[running - 1].as_bytes();
            line[33..33 + name.len()].copy_from_slice(name);
            libc::write(libc::STDERR_FILENO, line.as_ptr().cast(), line.len());
            default_action(sig, true);
            return;
        }
        let taken = offer(sig, info, uc_ref);
        *libc::__errno_location() = errno;
        if !taken {
            chain(sig, (info as *const siginfo_t).cast_mut(), uc);
        }
    }
}

/// # Safety
/// The kernel's arguments to a `SA_SIGINFO` handler.
unsafe fn offer_at(place: usize, sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    let at = CONSUMERS[place].load(Ordering::Acquire);
    if at == 0 || ASKED[place].load(Ordering::Acquire) & bits(&[sig]) == 0 {
        return false;
    }
    // SAFETY: only `register` and the guarded regions store here, and only a `Consumer`.
    let consumer: Consumer = unsafe { std::mem::transmute::<usize, Consumer>(at) };
    let outer = RUNNING.with(|r| r.replace(place + 1));
    // SAFETY: the caller's contract, passed on.
    let took = unsafe { consumer(sig, info, uc) };
    RUNNING.with(|r| r.set(outer));
    took
}

/// # Safety
/// The kernel's arguments to a `SA_SIGINFO` handler.
unsafe fn offer(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    // SAFETY: the caller's contract, passed on.
    (0..PLACES).any(|place| unsafe { offer_at(place, sig, info, uc) })
}

fn default_action(sig: c_int, raise: bool) {
    // SAFETY: plain signal calls.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = libc::SIG_DFL;
        libc::sigaction(sig, &action, std::ptr::null_mut());
        if raise || sig == SIGTRAP {
            libc::raise(sig);
        }
    }
}

/// # Safety
/// The kernel's arguments to a `SA_SIGINFO` handler.
unsafe fn chain(sig: c_int, info: *mut siginfo_t, uc: *mut c_void) {
    let index = SIGNALS.iter().position(|&s| s == sig);
    let previous = PREVIOUS.get().zip(index).map(|(p, i)| p.0[i]);
    match previous {
        Some(action)
            if action.sa_sigaction != libc::SIG_DFL && action.sa_sigaction != libc::SIG_IGN =>
        {
            if action.sa_flags & SA_SIGINFO != 0 {
                // SAFETY: an `SA_SIGINFO` handler, called as the kernel would.
                let handler: extern "C" fn(c_int, *mut siginfo_t, *mut c_void) =
                    unsafe { std::mem::transmute(action.sa_sigaction) };
                handler(sig, info, uc);
            } else {
                // SAFETY: a plain handler.
                let handler: extern "C" fn(c_int) =
                    unsafe { std::mem::transmute(action.sa_sigaction) };
                handler(sig);
            }
        }
        // SAFETY: plain signal calls; `info` is the kernel's or null.
        _ => unsafe { default_action(sig, info.is_null() || (*info).si_code <= 0) },
    }
}

/// The alternate signal stack [`alternate_stack`] gives a thread: room for a fault, a consumer
/// and a fault inside it, each with the CPU's extended state saved.
pub const ALTERNATE_STACK: usize = 64 * 1024;

struct AltStack(usize);

impl Drop for AltStack {
    fn drop(&mut self) {
        let page = crate::mem::page_size();
        // SAFETY: this thread's alternate stack, ours: switched off, then unmapped with its guard.
        unsafe {
            let off = libc::stack_t {
                ss_sp: std::ptr::null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            };
            libc::sigaltstack(&off, std::ptr::null_mut());
            libc::munmap((self.0 - page) as *mut c_void, ALTERNATE_STACK + page);
        }
    }
}

thread_local! {
    static ALT_STACK: Cell<Option<usize>> = const { Cell::new(None) };
    static ALT_STACK_OWNER: std::cell::RefCell<Option<AltStack>> = const { std::cell::RefCell::new(None) };
}

pub fn alternate_stack() -> Result<(), String> {
    if ALT_STACK.with(Cell::get).is_some() {
        return Ok(());
    }
    let mut now = libc::stack_t {
        ss_sp: std::ptr::null_mut(),
        ss_flags: 0,
        ss_size: 0,
    };
    // SAFETY: a null new stack only queries; `now` is a writable `stack_t` for the answer.
    unsafe { libc::sigaltstack(std::ptr::null(), &mut now) };
    if now.ss_flags & libc::SS_DISABLE == 0 && now.ss_size >= ALTERNATE_STACK {
        return Ok(());
    }
    let page = crate::mem::page_size();
    // SAFETY: a fresh private mapping; its first page stays inaccessible as the guard.
    let at = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            ALTERNATE_STACK + page,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_STACK,
            -1,
            0,
        )
    };
    if at == libc::MAP_FAILED {
        return Err(format!(
            "mapping an alternate signal stack: {}",
            std::io::Error::last_os_error()
        ));
    }
    let base = at as usize + page;
    // SAFETY: the guard page of our own mapping, then the stack above it.
    unsafe {
        libc::mprotect(at, page, libc::PROT_NONE);
        let stack = libc::stack_t {
            ss_sp: base as *mut c_void,
            ss_flags: 0,
            ss_size: ALTERNATE_STACK,
        };
        if libc::sigaltstack(&stack, std::ptr::null_mut()) != 0 {
            libc::munmap(at, ALTERNATE_STACK + page);
            return Err(format!(
                "setting the alternate signal stack: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    ALT_STACK.with(|s| s.set(Some(base)));
    ALT_STACK_OWNER.with(|o| *o.borrow_mut() = Some(AltStack(base)));
    Ok(())
}

#[derive(Clone, Copy)]
struct Region {
    start: usize,
    end: usize,
    exit: usize,
    caught: usize,
}

const REGIONS: usize = 128;

static REGION_TABLE: [[AtomicUsize; 4]; REGIONS] =
    [const { [const { AtomicUsize::new(0) }; 4] }; REGIONS];

pub fn guard(start: usize, end: usize, exit: usize) -> Result<(), String> {
    guard_region(start, end, exit, 0)
}

pub fn guard_counted(start: usize, end: usize, exit: usize, caught: &'static AtomicU32) -> Result<(), String> {
    guard_region(start, end, exit, caught.as_ptr() as usize)
}

fn guard_region(start: usize, end: usize, exit: usize, caught: usize) -> Result<(), String> {
    install()?;
    let _held = REGISTERING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(region) = regions().find(|r| r.start == start) {
        return if region.end == end && region.exit == exit {
            Ok(())
        } else {
            Err(format!(
                "guarded region {start:#x} is held with another end or exit"
            ))
        };
    }
    let Some(slot) = REGION_TABLE
        .iter()
        .find(|slot| slot[0].load(Ordering::Acquire) == 0)
    else {
        return Err(format!(
            "the fault router holds at most {REGIONS} guarded regions"
        ));
    };
    slot[1].store(end, Ordering::Release);
    slot[2].store(exit, Ordering::Release);
    slot[3].store(caught, Ordering::Release);
    slot[0].store(start, Ordering::Release);
    Ok(())
}

fn regions() -> impl Iterator<Item = Region> {
    REGION_TABLE.iter().map_while(|slot| {
        let start = slot[0].load(Ordering::Acquire);
        (start != 0).then(|| Region {
            start,
            end: slot[1].load(Ordering::Acquire),
            exit: slot[2].load(Ordering::Acquire),
            caught: slot[3].load(Ordering::Acquire),
        })
    })
}

/// # Safety
/// The kernel's arguments to a `SA_SIGINFO` handler.
unsafe fn guarded(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    if sig != SIGSEGV && sig != SIGBUS {
        return false;
    }
    let err = uc.uc_mcontext.gregs[libc::REG_ERR as usize] as usize;
    let at = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize;
    match regions().find(|r| (r.start..r.end).contains(&at)) {
        Some(region) => {
            // A write fault on a watched page: `SEGV_ACCERR` (`SEGV`, mprotect) or `BUS_ADRERR`
            // (`SIGBUS`, the signalled userfaultfd), write bit set in `REG_ERR`.
            const SEGV_ACCERR: c_int = 2;
            const BUS_ADRERR: c_int = 2;
            let writes = [
                pengvin_linux_guarded_write as *const () as usize..pengvin_linux_guarded_write_exit as *const () as usize,
                pengvin_linux_guarded_swap as *const () as usize..pengvin_linux_guarded_swap_exit as *const () as usize,
            ];
            if matches!((sig, info.si_code), (SIGSEGV, SEGV_ACCERR) | (SIGBUS, BUS_ADRERR))
                && (err & 2) != 0
                && writes.iter().any(|write| write.contains(&at))
                // SAFETY: `sig`, `info` and `uc` are the kernel's handler arguments, as this
                // function's own caller promises and `offer_at` asks.
                && unsafe { offer_at(Order::Dirty as usize, sig, info, uc) }
            {
                return true;
            }
            if region.caught != 0 {
                unsafe { &*(region.caught as *const AtomicU32) }.fetch_add(1, Ordering::Relaxed);
            }
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] = region.exit as i64;
            true
        }
        None => false,
    }
}

core::arch::global_asm!(
    ".text",
    ".globl pengvin_linux_guarded_copy",
    ".hidden pengvin_linux_guarded_copy",
    ".type pengvin_linux_guarded_copy, @function",
    // rdi: to, rsi: from, rdx: 16-byte blocks. Returns 1, or 0 from the exit after a fault.
    "pengvin_linux_guarded_copy:",
    "mfence",
    "test rdx, rdx",
    "jz 3f",
    "2:",
    "movntdqa xmm0, xmmword ptr [rsi]",
    "movdqu xmmword ptr [rdi], xmm0",
    "add rsi, 16",
    "add rdi, 16",
    "dec rdx",
    "jnz 2b",
    "3:",
    "mov eax, 1",
    "ret",
    ".size pengvin_linux_guarded_copy, . - pengvin_linux_guarded_copy",
    ".globl pengvin_linux_guarded_slots32",
    ".hidden pengvin_linux_guarded_slots32",
    ".type pengvin_linux_guarded_slots32, @function",
    "pengvin_linux_guarded_slots32:",
    "mfence",
    "mov r8d, dword ptr [rdx]",
    "2:",
    "mov eax, dword ptr [rdx]",
    "sub eax, r8d",
    "movntdqa xmm0, xmmword ptr [rsi + rax]",
    "movntdqa xmm1, xmmword ptr [rsi + rax + 16]",
    "movdqu xmmword ptr [rdi + rax], xmm0",
    "movdqu xmmword ptr [rdi + rax + 16], xmm1",
    "add rdx, 4",
    "dec rcx",
    "jnz 2b",
    "mov eax, 1",
    "ret",
    ".size pengvin_linux_guarded_slots32, . - pengvin_linux_guarded_slots32",
    ".globl pengvin_linux_guarded_rows32",
    ".hidden pengvin_linux_guarded_rows32",
    ".type pengvin_linux_guarded_rows32, @function",
    "pengvin_linux_guarded_rows32:",
    "mfence",
    "2:",
    "mov rax, qword ptr [rsi]",
    "movntdqa xmm0, xmmword ptr [rax]",
    "movntdqa xmm1, xmmword ptr [rax + 16]",
    "movdqu xmmword ptr [rdi], xmm0",
    "movdqu xmmword ptr [rdi + 16], xmm1",
    "add rsi, 8",
    "add rdi, 32",
    "dec rdx",
    "jnz 2b",
    "mov eax, 1",
    "ret",
    ".size pengvin_linux_guarded_rows32, . - pengvin_linux_guarded_rows32",
    ".globl pengvin_linux_guarded_exit",
    ".hidden pengvin_linux_guarded_exit",
    ".type pengvin_linux_guarded_exit, @function",
    "pengvin_linux_guarded_exit:",
    "xor eax, eax",
    "ret",
    ".size pengvin_linux_guarded_exit, . - pengvin_linux_guarded_exit",
);

core::arch::global_asm!(
    ".text",
    ".globl pengvin_linux_guarded_zero_lines",
    ".hidden pengvin_linux_guarded_zero_lines",
    ".type pengvin_linux_guarded_zero_lines, @function",
    // rdi: 64-byte aligned start, rsi: count of 64-byte lines.
    // Returns in rax how many 64-byte lines were zeroed before a fault (or `rsi`).
    "pengvin_linux_guarded_zero_lines:",
    "xor eax, eax",
    "test rsi, rsi",
    "jz 3f",
    "xorps xmm0, xmm0",
    "2:",
    "movaps xmmword ptr [rdi], xmm0",
    "movaps xmmword ptr [rdi + 16], xmm0",
    "movaps xmmword ptr [rdi + 32], xmm0",
    "movaps xmmword ptr [rdi + 48], xmm0",
    "add rdi, 64",
    "inc rax",
    "cmp rax, rsi",
    "jb 2b",
    "3:",
    "ret",
    ".size pengvin_linux_guarded_zero_lines, . - pengvin_linux_guarded_zero_lines",
    ".globl pengvin_linux_guarded_zero_exit",
    ".hidden pengvin_linux_guarded_zero_exit",
    ".type pengvin_linux_guarded_zero_exit, @function",
    "pengvin_linux_guarded_zero_exit:",
    "ret",
    ".size pengvin_linux_guarded_zero_exit, . - pengvin_linux_guarded_zero_exit",
);

core::arch::global_asm!(
    ".text",
    ".globl pengvin_linux_guarded_write",
    ".hidden pengvin_linux_guarded_write",
    ".type pengvin_linux_guarded_write, @function",
    // rdi: to, rsi: from, rdx: byte count. Returns 1, or 0 from the exit after a fault.
    "pengvin_linux_guarded_write:",
    "cmp rdx, 4",
    "jne 4f",
    "test dil, 3",
    "jnz 4f",
    "mov eax, dword ptr [rsi]",
    "mov dword ptr [rdi], eax",
    "jmp 3f",
    "4:",
    "test rdx, rdx",
    "jz 3f",
    "2:",
    "mov al, byte ptr [rsi]",
    "mov byte ptr [rdi], al",
    "inc rsi",
    "inc rdi",
    "dec rdx",
    "jnz 2b",
    "3:",
    "mov eax, 1",
    "ret",
    ".size pengvin_linux_guarded_write, . - pengvin_linux_guarded_write",
    ".globl pengvin_linux_guarded_write_exit",
    ".hidden pengvin_linux_guarded_write_exit",
    ".type pengvin_linux_guarded_write_exit, @function",
    "pengvin_linux_guarded_write_exit:",
    "xor eax, eax",
    "ret",
    ".size pengvin_linux_guarded_write_exit, . - pengvin_linux_guarded_write_exit",
);

core::arch::global_asm!(
    ".text",
    ".globl pengvin_linux_guarded_swap",
    ".hidden pengvin_linux_guarded_swap",
    ".type pengvin_linux_guarded_swap, @function",
    "pengvin_linux_guarded_swap:",
    "push rbx",
    "mov r8, rdx",
    "mov rax, qword ptr [rsi]",
    "mov rdx, qword ptr [rsi + 8]",
    "mov rbx, qword ptr [r8]",
    "mov rcx, qword ptr [r8 + 8]",
    "movdqu xmm0, xmmword ptr [r8 + 16]",
    "lock cmpxchg16b xmmword ptr [rdi]",
    "jne 2f",
    "movdqa xmmword ptr [rdi + 16], xmm0",
    "mov eax, 1",
    "pop rbx",
    "ret",
    "2:",
    "mov eax, 2",
    "pop rbx",
    "ret",
    ".size pengvin_linux_guarded_swap, . - pengvin_linux_guarded_swap",
    ".globl pengvin_linux_guarded_swap_exit",
    ".hidden pengvin_linux_guarded_swap_exit",
    ".type pengvin_linux_guarded_swap_exit, @function",
    "pengvin_linux_guarded_swap_exit:",
    "xor eax, eax",
    "pop rbx",
    "ret",
    ".size pengvin_linux_guarded_swap_exit, . - pengvin_linux_guarded_swap_exit",
);

unsafe extern "C" {
    fn pengvin_linux_guarded_copy(to: *mut u8, from: *const u8, blocks: usize) -> u32;
    fn pengvin_linux_guarded_slots32(
        to: *mut u8,
        from: *const u8,
        offsets: *const u32,
        count: usize,
    ) -> u32;
    fn pengvin_linux_guarded_rows32(to: *mut u8, from: *const u64, count: usize) -> u32;
    fn pengvin_linux_guarded_exit();
    fn pengvin_linux_guarded_zero_lines(at: *mut u8, lines: usize) -> usize;
    fn pengvin_linux_guarded_zero_exit();
    fn pengvin_linux_guarded_write(to: *mut u8, from: *const u8, len: usize) -> u32;
    fn pengvin_linux_guarded_write_exit();
    fn pengvin_linux_guarded_swap(at: *mut u8, old: *const u8, new: *const u8) -> u32;
    fn pengvin_linux_guarded_swap_exit();
}

fn register_guarded_regions() {
    let slot = &REGION_TABLE[0];
    slot[1].store(
        pengvin_linux_guarded_exit as *const () as usize,
        Ordering::Release,
    );
    slot[2].store(
        pengvin_linux_guarded_exit as *const () as usize,
        Ordering::Release,
    );
    slot[0].store(
        pengvin_linux_guarded_copy as *const () as usize,
        Ordering::Release,
    );
    let zero_slot = &REGION_TABLE[1];
    zero_slot[1].store(
        pengvin_linux_guarded_zero_exit as *const () as usize,
        Ordering::Release,
    );
    zero_slot[2].store(
        pengvin_linux_guarded_zero_exit as *const () as usize,
        Ordering::Release,
    );
    zero_slot[0].store(
        pengvin_linux_guarded_zero_lines as *const () as usize,
        Ordering::Release,
    );
    let write_slot = &REGION_TABLE[2];
    write_slot[1].store(
        pengvin_linux_guarded_write_exit as *const () as usize,
        Ordering::Release,
    );
    write_slot[2].store(
        pengvin_linux_guarded_write_exit as *const () as usize,
        Ordering::Release,
    );
    write_slot[0].store(
        pengvin_linux_guarded_write as *const () as usize,
        Ordering::Release,
    );
    let swap_slot = &REGION_TABLE[3];
    swap_slot[1].store(
        pengvin_linux_guarded_swap_exit as *const () as usize,
        Ordering::Release,
    );
    swap_slot[2].store(
        pengvin_linux_guarded_swap_exit as *const () as usize,
        Ordering::Release,
    );
    swap_slot[0].store(
        pengvin_linux_guarded_swap as *const () as usize,
        Ordering::Release,
    );
    ASKED[Order::Guarded as usize].store(bits(&[SIGSEGV, SIGBUS]), Ordering::Release);
    CONSUMERS[Order::Guarded as usize].store(guarded as Consumer as usize, Ordering::Release);
}

/// The bounce buffer of an unaligned read, on the stack: small, since a consumer may read on the
/// alternate signal stack.
const CHUNK: usize = 256;

fn sparse_slots32(offsets: &[u32], len: usize) -> bool {
    let [first, .., last] = offsets else {
        return false;
    };
    offsets.len() < len / 32
        && last.checked_sub(*first).map(|n| n as usize + 32) == Some(len)
        && offsets.windows(2).all(|w| {
            let step = w[1].saturating_sub(w[0]);
            step > 0 && step as usize <= crate::mem::PAGE && step.is_multiple_of(32)
        })
}

pub fn read(at: usize, out: &mut [u8]) -> bool {
    read_slots32(at, &[], out)
}

#[inline]
pub(crate) fn read_slots32(at: usize, offsets: &[u32], out: &mut [u8]) -> bool {
    if install().is_err() {
        return false;
    }
    let Some(end) = at.checked_add(out.len()) else {
        return false;
    };
    if at & 15 == 0 && out.len() & 15 == 0 {
        // SAFETY: a guarded copy into `out`, whose length it is told.
        return unsafe {
            if sparse_slots32(offsets, out.len()) {
                pengvin_linux_guarded_slots32(
                    out.as_mut_ptr(),
                    at as *const u8,
                    offsets.as_ptr(),
                    offsets.len(),
                )
            } else {
                pengvin_linux_guarded_copy(out.as_mut_ptr(), at as *const u8, out.len() / 16)
            }
        } != 0;
    }
    let Some(last) = end.checked_next_multiple_of(16) else {
        return false;
    };
    let mut block = at & !15;
    let mut chunk = [0u8; CHUNK];
    while block < last {
        let n = (last - block).min(CHUNK);
        // SAFETY: a guarded copy of `n` bytes into a buffer of `CHUNK`.
        let copied =
            unsafe { pengvin_linux_guarded_copy(chunk.as_mut_ptr(), block as *const u8, n / 16) };
        if copied == 0 {
            return false;
        }
        let (a, b) = (block.max(at), (block + n).min(end));
        out[a - at..b - at].copy_from_slice(&chunk[a - block..b - block]);
        block += n;
    }
    true
}

pub(crate) fn read_rows32(at: &[u64], out: &mut [[u8; 32]]) -> bool {
    if at.is_empty() {
        return true;
    }
    if at.len() > out.len() || install().is_err() {
        return false;
    }
    unsafe { pengvin_linux_guarded_rows32(out.as_mut_ptr().cast(), at.as_ptr(), at.len()) != 0 }
}

/// # Safety
/// The lines may hold no Rust object, nor bytes any live reference covers: a guard stops a fault,
/// not a write into memory Rust owns. The title's own memory, zeroed for an instruction of its own,
/// is.
pub unsafe fn zero_lines(at: usize, lines: usize) -> usize {
    if lines == 0 || at & 63 != 0 || install().is_err() {
        return 0;
    }
    let Some(bytes) = lines.checked_mul(64) else {
        return 0;
    };
    if at.checked_add(bytes).is_none() {
        return 0;
    }
    // SAFETY: guarded 16-byte aligned stores over 64-byte lines the caller vouches hold no Rust
    // memory; any fault exits cleanly via `pengvin_linux_guarded_zero_exit` returning the lines
    // already zeroed.
    unsafe { pengvin_linux_guarded_zero_lines(at as *mut u8, lines) }
}

/// # Safety
/// As [`write`]'s, for the 32 bytes at `at`.
pub(crate) unsafe fn swap(at: usize, old: &[u8; 32], new: &[u8; 32]) -> Option<bool> {
    if at & 15 != 0 || install().is_err() {
        return None;
    }
    match unsafe { pengvin_linux_guarded_swap(at as *mut u8, old.as_ptr(), new.as_ptr()) } {
        0 => None,
        swapped => Some(swapped == 1),
    }
}

/// # Safety
/// `at..at + bytes.len()` may hold no Rust object, nor bytes any live reference covers: a guard
/// stops a fault, not a write into memory Rust owns.
pub(crate) unsafe fn write(at: usize, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if install().is_err() || at.checked_add(bytes.len()).is_none() {
        return false;
    }
    // SAFETY: guarded byte copy into `at`, memory the caller vouches is not Rust's; any unhandled
    // fault exits cleanly via `pengvin_linux_guarded_write_exit` returning 0.
    unsafe { pengvin_linux_guarded_write(at as *mut u8, bytes.as_ptr(), bytes.len()) != 0 }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    use super::*;
    use crate::mem::{Access, Mapping};

    fn map(pages: usize, access: Access) -> Mapping {
        Mapping::anonymous(pages * crate::mem::page_size(), access).unwrap()
    }

    #[test]
    fn eight_threads_read_pages_that_are_missing_protected_or_going_away() {
        let page = crate::mem::page_size();
        let mut readable_pages = map(2, Access::ReadWrite);
        readable_pages.as_mut_slice().unwrap().fill(0xa5);
        let readable = readable_pages.addr();
        let hidden_page = map(1, Access::None);
        let hidden = hidden_page.addr();
        let missing = page;
        let churned = map(4, Access::ReadWrite);
        let churn = churned.addr();
        let replace = move |prot: i32| {
            // SAFETY: the churn range is ours, replaced in place and never left as a hole.
            let back = unsafe {
                libc::mmap(
                    churn as *mut c_void,
                    4 * page,
                    prot,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            assert_eq!(back as usize, churn);
        };
        let straddling = churn + page - 9;
        let mut buf = [0xffu8; 3 * 16 + 5];
        replace(libc::PROT_NONE);
        assert!(!read(straddling, &mut buf), "read pages that are gone");
        replace(libc::PROT_READ | libc::PROT_WRITE);
        assert!(read(straddling, &mut buf));
        assert_eq!(buf, [0; 3 * 16 + 5]);

        const READS: usize = 1_000;
        let stop = Arc::new(AtomicBool::new(false));
        let start = Arc::new(std::sync::Barrier::new(9));
        let churner = {
            let (stop, start) = (stop.clone(), start.clone());
            thread::spawn(move || {
                start.wait();
                while !stop.load(Ordering::Acquire) {
                    replace(libc::PROT_NONE);
                    replace(libc::PROT_READ | libc::PROT_WRITE);
                }
            })
        };
        let readers: Vec<_> = (0..8)
            .map(|k| {
                let start = start.clone();
                thread::spawn(move || {
                    start.wait();
                    let mut buf = [0u8; 3 * 16 + 5];
                    for i in 0..READS {
                        let kind = (i + k) % 4;
                        let at = [readable + 3, missing + 1, hidden + 7, straddling][kind];
                        if read(at, &mut buf) {
                            assert!(kind == 0 || kind == 3, "read {at:#x} that is not readable");
                            let byte = if kind == 0 { 0xa5 } else { 0 };
                            assert!(buf.iter().all(|&b| b == byte));
                        } else {
                            assert_ne!(kind, 0, "the readable page was refused");
                        }
                    }
                })
            })
            .collect();
        for r in readers {
            r.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        churner.join().unwrap();
    }

    core::arch::global_asm!(
        ".text",
        ".globl pengvin_linux_test_ud2",
        ".hidden pengvin_linux_test_ud2",
        "pengvin_linux_test_ud2:",
        "ud2",
        "mov eax, 7",
        "ret",
    );

    unsafe extern "C" {
        fn pengvin_linux_test_ud2() -> u32;
    }

    fn skip_ud2(sig: c_int, _: &siginfo_t, uc: &mut ucontext_t) -> bool {
        let rip = &mut uc.uc_mcontext.gregs[libc::REG_RIP as usize];
        if sig == SIGILL && *rip as usize == pengvin_linux_test_ud2 as *const () as usize {
            *rip += 2;
            return true;
        }
        false
    }

    #[test]
    fn a_registered_consumer_takes_its_fault_and_a_place_holds_one_consumer() {
        register(Order::Instructions, &[SIGILL], skip_ud2).unwrap();
        // SAFETY: the consumer above steps over the `ud2`.
        assert_eq!(unsafe { pengvin_linux_test_ud2() }, 7);
        assert!(register(Order::Instructions, &[SIGILL], skip_ud2).is_ok());
        assert!(register(Order::Instructions, &[SIGILL, SIGSEGV], skip_ud2).is_err());
        assert!(register(Order::Instructions, &[SIGILL], guarded).is_err());
    }

    core::arch::global_asm!(
        ".text",
        ".globl pengvin_linux_test_ud2_late",
        ".hidden pengvin_linux_test_ud2_late",
        "pengvin_linux_test_ud2_late:",
        "ud2",
        "mov eax, 8",
        "ret",
    );

    unsafe extern "C" {
    }

    core::arch::global_asm!(
        ".text",
        ".globl pengvin_linux_test_ud2_nested",
        ".hidden pengvin_linux_test_ud2_nested",
        "pengvin_linux_test_ud2_nested:",
        "ud2",
        "mov eax, 9",
        "ret",
    );

    unsafe extern "C" {
    }
}

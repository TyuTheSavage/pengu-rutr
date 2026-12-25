
use std::fs;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use libc::{SIGTRAP, c_int, c_long, siginfo_t, ucontext_t};

use crate::fault::{self, Order};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Read = 1,
    Write = 2,
    ReadWrite = 3,
    Execute = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Width {
    One = 1,
    Two = 2,
    Four = 4,
    Eight = 8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Regs {
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
    pub xmm: [[u8; 16]; 16],
    pub has_xmm: bool,
}

impl Regs {
    pub fn gpr(&self, idx: u8) -> u64 {
        match idx & 15 {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            8 => self.r8,
            9 => self.r9,
            10 => self.r10,
            11 => self.r11,
            12 => self.r12,
            13 => self.r13,
            14 => self.r14,
            _ => self.r15,
        }
    }

    pub fn gpr_name(idx: u8, bytes: u8) -> &'static str {
        const N64: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        const N32: [&str; 16] = [
            "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
            "r12d", "r13d", "r14d", "r15d",
        ];
        const N16: [&str; 16] = [
            "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w",
            "r13w", "r14w", "r15w",
        ];
        const N8: [&str; 16] = [
            "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b",
            "r12b", "r13b", "r14b", "r15b",
        ];
        let i = (idx & 15) as usize;
        match bytes {
            1 => N8[i],
            2 => N16[i],
            4 => N32[i],
            _ => N64[i],
        }
    }

    pub fn xmm_name(idx: u8) -> &'static str {
        const XMM: [&str; 16] = [
            "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
            "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        ];
        XMM[(idx & 15) as usize]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub address: u64,
    pub kind: Kind,
    pub width: Width,
    pub tid: i32,
    /// Thread registers at the trap (`rip` is the instruction after a data store, or the
    /// instruction itself for an execute breakpoint).
    pub regs: Regs,
    /// Up to 16 instruction bytes immediately before `regs.rip`, read through [`fault::read`].
    pub prev_bytes: [u8; 16],
    /// Number of valid bytes at the end of `prev_bytes` (`prev_bytes[..prev_len]` ends at `rip`).
    pub prev_len: u8,
    /// 8-byte value at `address` after a data trap, read through [`fault::read`].
    pub watched_value: Option<u64>,
}

/// Must take no locks and allocate nothing.
pub type OnHit = fn(&Hit);

pub struct WatchGuard {
    slot: usize,
    generation: u32,
    fds: Vec<OwnedFd>,
    armed: usize,
    failed: usize,
}

impl WatchGuard {
    pub fn armed_threads(&self) -> usize {
        self.armed
    }

    pub fn failed_threads(&self) -> usize {
        self.failed
    }

    pub fn leak(self) {
        let _armed = std::mem::ManuallyDrop::new(self);
    }
}

impl Drop for WatchGuard {
    fn drop(&mut self) {
        // Close the perf fds first so the kernel removes the hardware breakpoint before clearing
        // the callback slot; any late in-flight TRAP_PERF still carries WATCHPOINT_MAGIC and is
        // swallowed safely in `on_trap`.
        self.fds.clear();
        let _guard = SLOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &SLOTS[self.slot];
        if slot.generation.load(Ordering::Acquire) == self.generation {
            slot.callback.store(0, Ordering::Release);
            slot.token.store(0, Ordering::Release);
        }
    }
}


const PERF_TYPE_BREAKPOINT: u32 = 5;
const PERF_ATTR_SIZE_VER7: u32 = 128;
const PERF_FLAG_FD_CLOEXEC: libc::c_ulong = 1 << 3;

// Bit positions inside `perf_event_attr` bitfield word (offset 40):
const ATTR_INHERIT: u64 = 1 << 1;
const ATTR_EXCLUDE_KERNEL: u64 = 1 << 5;
const ATTR_EXCLUDE_HV: u64 = 1 << 6;
const ATTR_REMOVE_ON_EXEC: u64 = 1 << 36;
const ATTR_SIGTRAP: u64 = 1 << 37;

/// `TRAP_PERF` (`<asm-generic/siginfo.h>`).
const TRAP_PERF: c_int = 6;
/// `EFLAGS.RF` (Resume Flag): lets a code breakpoint resume past the trapped instruction.
const EFLAGS_RF: i64 = 1 << 16;

/// High 32 bits of `sig_data` identifying our own `perf_event_open` watchpoints (`"WPNT"`).
const WATCHPOINT_MAGIC: u64 = 0x5750_4e54_0000_0000;
const WATCHPOINT_MAGIC_MASK: u64 = 0xffff_ffff_0000_0000;

/// Exact layout of `struct perf_event_attr` up to `PERF_ATTR_SIZE_VER7` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    bp_addr: u64,
    bp_len: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    aux_action: u32,
    sig_data: u64,
}

const _: () = assert!(std::mem::size_of::<PerfEventAttr>() == PERF_ATTR_SIZE_VER7 as usize);

impl Default for PerfEventAttr {
    fn default() -> Self {
        // SAFETY: `PerfEventAttr` is a plain C struct where all-zero is valid.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
struct SigInfoPerf {
    si_signo: c_int,
    si_errno: c_int,
    si_code: c_int,
    _pad: c_int,
    si_addr: *const libc::c_void,
    si_perf_data: libc::c_ulong,
    si_perf_type: u32,
    si_perf_flags: u32,
}

const MAX_SLOTS: usize = 8;

struct Slot {
    token: AtomicU64,
    address: AtomicU64,
    kind: AtomicU32,
    width: AtomicU32,
    generation: AtomicU32,
    callback: AtomicUsize,
}

impl Slot {
    const fn empty() -> Self {
        Self {
            token: AtomicU64::new(0),
            address: AtomicU64::new(0),
            kind: AtomicU32::new(0),
            width: AtomicU32::new(0),
            generation: AtomicU32::new(0),
            callback: AtomicUsize::new(0),
        }
    }
}

static SLOTS: [Slot; MAX_SLOTS] = [const { Slot::empty() }; MAX_SLOTS];
static NEXT_GEN: AtomicU32 = AtomicU32::new(1);
static SLOT_LOCK: Mutex<()> = Mutex::new(());

fn perf_event_open(attr: &PerfEventAttr, tid: i32) -> Result<OwnedFd, io::Error> {
    // SAFETY: `perf_event_open` reads `attr` for `attr.size` bytes and returns a new fd or -1.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            attr as *const PerfEventAttr,
            tid as libc::pid_t,
            -1 as c_int,
            -1 as c_int,
            PERF_FLAG_FD_CLOEXEC,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        // SAFETY: `perf_event_open` returned a valid owned file descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(rc as c_int) })
    }
}

fn current_tid() -> i32 {
    crate::sys::tid() as i32
}

fn process_tids() -> Vec<i32> {
    let mut tids = Vec::new();
    if let Ok(entries) = fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            if let Ok(name) = entry.file_name().into_string()
                && let Ok(tid) = name.parse::<i32>()
            {
                tids.push(tid);
            }
        }
    }
    if tids.is_empty() {
        tids.push(current_tid());
    }
    tids
}

fn build_attr(address: u64, kind: Kind, width: Width, token: u64) -> PerfEventAttr {
    PerfEventAttr {
        type_: PERF_TYPE_BREAKPOINT,
        size: PERF_ATTR_SIZE_VER7,
        sample_period: 1,
        flags: ATTR_INHERIT
            | ATTR_EXCLUDE_KERNEL
            | ATTR_EXCLUDE_HV
            | ATTR_REMOVE_ON_EXEC
            | ATTR_SIGTRAP,
        bp_type: kind as u32,
        bp_addr: address,
        // Linux x86-64 `hw_breakpoint_arch_parse` requires `sizeof(long)` for execute breakpoints.
        bp_len: match kind {
            Kind::Execute => std::mem::size_of::<c_long>() as u64,
            _ => width as u64,
        },
        sig_data: token,
        ..Default::default()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Invalid {
    Null,
    Misaligned { address: u64, width: u64 },
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Null => f.write_str("watchpoint address is null"),
            Self::Misaligned { address, width } => write!(
                f,
                "watchpoint address {address:#x} is not {width}-byte aligned"
            ),
        }
    }
}

fn validate(address: u64, kind: Kind, width: Width) -> Result<(), Invalid> {
    if address == 0 {
        return Err(Invalid::Null);
    }
    if !matches!(kind, Kind::Execute) && !address.is_multiple_of(width as u64) {
        return Err(Invalid::Misaligned {
            address,
            width: width as u64,
        });
    }
    Ok(())
}

fn claim_slot(
    address: u64,
    kind: Kind,
    width: Width,
    on_hit: OnHit,
) -> Result<(usize, u32, u64), String> {
    let _guard = SLOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (idx, slot) in SLOTS.iter().enumerate() {
        if slot.token.load(Ordering::Acquire) == 0 {
            let generation = NEXT_GEN.fetch_add(1, Ordering::Relaxed) & 0x00ff_ffff;
            let generation = if generation == 0 { 1 } else { generation };
            let token = WATCHPOINT_MAGIC | ((u64::from(generation) << 8) | idx as u64);
            slot.address.store(address, Ordering::Relaxed);
            slot.kind.store(kind as u32, Ordering::Relaxed);
            slot.width.store(width as u32, Ordering::Relaxed);
            slot.generation.store(generation, Ordering::Relaxed);
            slot.callback.store(on_hit as usize, Ordering::Relaxed);
            slot.token.store(token, Ordering::Release);
            return Ok((idx, generation, token));
        }
    }
    Err(format!("all {MAX_SLOTS} watchpoint slots are in use"))
}

fn release_slot(slot_idx: usize, generation: u32) {
    let _guard = SLOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &SLOTS[slot_idx];
    if slot.generation.load(Ordering::Acquire) == generation {
        slot.callback.store(0, Ordering::Release);
        slot.token.store(0, Ordering::Release);
    }
}

pub fn watch_process(
    address: u64,
    kind: Kind,
    width: Width,
    on_hit: OnHit,
) -> Result<WatchGuard, String> {
    validate(address, kind, width).map_err(|e| e.to_string())?;
    fault::register(Order::Watches, &[SIGTRAP], on_trap)?;
    let (slot, generation, token) = claim_slot(address, kind, width, on_hit)?;
    let attr = build_attr(address, kind, width, token);

    let mut fds = Vec::new();
    let mut armed = 0usize;
    let mut failed = 0usize;
    let mut first_err: Option<io::Error> = None;

    for tid in process_tids() {
        match perf_event_open(&attr, tid) {
            Ok(fd) => {
                fds.push(fd);
                armed += 1;
            }
            Err(e) if e.raw_os_error() == Some(libc::ESRCH) => {
            }
            Err(e) => {
                failed += 1;
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }

    if armed == 0 {
        release_slot(slot, generation);
        let detail = first_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "no threads armed".into());
        return Err(format!(
            "perf_event_open breakpoint at {address:#x} ({kind:?}, {} bytes): {detail}",
            width as u64
        ));
    }

    Ok(WatchGuard {
        slot,
        generation,
        fds,
        armed,
        failed,
    })
}

fn kind_from_u32(v: u32) -> Kind {
    match v {
        1 => Kind::Read,
        2 => Kind::Write,
        3 => Kind::ReadWrite,
        _ => Kind::Execute,
    }
}

fn width_from_u32(v: u32) -> Width {
    match v {
        1 => Width::One,
        2 => Width::Two,
        4 => Width::Four,
        _ => Width::Eight,
    }
}

#[cfg(target_arch = "x86_64")]
fn capture_regs(uc: &ucontext_t, regs: &mut Regs) {
    let g = &uc.uc_mcontext.gregs;
    regs.rax = g[libc::REG_RAX as usize] as u64;
    regs.rcx = g[libc::REG_RCX as usize] as u64;
    regs.rdx = g[libc::REG_RDX as usize] as u64;
    regs.rbx = g[libc::REG_RBX as usize] as u64;
    regs.rsp = g[libc::REG_RSP as usize] as u64;
    regs.rbp = g[libc::REG_RBP as usize] as u64;
    regs.rsi = g[libc::REG_RSI as usize] as u64;
    regs.rdi = g[libc::REG_RDI as usize] as u64;
    regs.r8 = g[libc::REG_R8 as usize] as u64;
    regs.r9 = g[libc::REG_R9 as usize] as u64;
    regs.r10 = g[libc::REG_R10 as usize] as u64;
    regs.r11 = g[libc::REG_R11 as usize] as u64;
    regs.r12 = g[libc::REG_R12 as usize] as u64;
    regs.r13 = g[libc::REG_R13 as usize] as u64;
    regs.r14 = g[libc::REG_R14 as usize] as u64;
    regs.r15 = g[libc::REG_R15 as usize] as u64;
    regs.rip = g[libc::REG_RIP as usize] as u64;
    regs.rflags = g[libc::REG_EFL as usize] as u64;
    let fpregs = uc.uc_mcontext.fpregs;
    if !fpregs.is_null() {
        // SAFETY: `uc.uc_mcontext.fpregs` points to the kernel's `_libc_fpstate` with `_xmm: [_libc_xmmreg; 16]`.
        let fp = unsafe { &*fpregs };
        for (dst, src) in regs.xmm.iter_mut().zip(fp._xmm.iter()) {
            for (k, word) in src.element.iter().enumerate() {
                dst[k * 4..(k + 1) * 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        regs.has_xmm = true;
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn capture_regs(_uc: &ucontext_t, _regs: &mut Regs) {}

/// Async-signal-safe: no locks, no heap allocations.
unsafe fn on_trap(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    if sig != SIGTRAP || info.si_code != TRAP_PERF {
        return false;
    }
    // SAFETY: `siginfo_t` has the `SigInfoPerf` prefix when `si_code == TRAP_PERF`.
    let perf = unsafe { &*(info as *const siginfo_t as *const SigInfoPerf) };
    let data = perf.si_perf_data;
    if perf.si_perf_type != PERF_TYPE_BREAKPOINT
        || (data & WATCHPOINT_MAGIC_MASK) != WATCHPOINT_MAGIC
    {
        return false;
    }

    let slot_idx = (data & 0xff) as usize;
    if slot_idx >= MAX_SLOTS {
        return true;
    }
    let slot = &SLOTS[slot_idx];
    if slot.token.load(Ordering::Acquire) != data {
        return true;
    }
    let cb = slot.callback.load(Ordering::Acquire);
    if cb == 0 {
        return true;
    }

    let address = slot.address.load(Ordering::Relaxed);
    let kind = kind_from_u32(slot.kind.load(Ordering::Relaxed));
    let width = width_from_u32(slot.width.load(Ordering::Relaxed));

    let mut hit = Hit {
        address,
        kind,
        width,
        tid: current_tid(),
        regs: Regs::default(),
        prev_bytes: [0u8; 16],
        prev_len: 0,
        watched_value: None,
    };
    capture_regs(uc, &mut hit.regs);

    #[cfg(target_arch = "x86_64")]
    if matches!(kind, Kind::Execute) {
        // Set EFLAGS.RF so the instruction at `rip` executes once without re-triggering.
        uc.uc_mcontext.gregs[libc::REG_EFL as usize] |= EFLAGS_RF;
    }

    // Read up to 16 bytes immediately preceding `rip`, clamped to the same 4 KiB page if a
    // preceding page is unmapped.
    for len in [16usize, 15, 12, 8, 4, 2, 1] {
        if let Some(start) = (hit.regs.rip as usize).checked_sub(len)
            && fault::read(start, &mut hit.prev_bytes[..len])
        {
            hit.prev_len = len as u8;
            break;
        }
    }
    if hit.prev_len == 0 && hit.regs.rip > 0 {
        let mut buf = [0u8; 16];
        let mut got = 0usize;
        for back in 1..=16usize {
            let Some(at) = (hit.regs.rip as usize).checked_sub(back) else {
                break;
            };
            let mut b = [0u8; 1];
            if !fault::read(at, &mut b) {
                break;
            }
            buf[16 - back] = b[0];
            got = back;
        }
        if got > 0 {
            hit.prev_bytes[..got].copy_from_slice(&buf[16 - got..]);
            hit.prev_len = got as u8;
        }
    }

    if !matches!(kind, Kind::Execute) {
        let mut raw = [0u8; 8];
        hit.watched_value =
            fault::read(address as usize, &mut raw).then(|| u64::from_le_bytes(raw));
    }

    // SAFETY: `cb` was stored from an `OnHit` function pointer in `claim_slot`.
    let f: OnHit = unsafe { std::mem::transmute(cb) };
    f(&hit);
    true
}

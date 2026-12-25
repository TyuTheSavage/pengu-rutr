use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

use pengvin_loader::detour::{DetourError, detour};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Register};

pub const MAX_ADDED: usize = 16;

static TLS_SLOT: AtomicUsize = AtomicUsize::new(0);
static FLAG_AT: AtomicUsize = AtomicUsize::new(0);
static INDEX_AT: AtomicUsize = AtomicUsize::new(0);
static ADDED: [AtomicU8; MAX_ADDED] = [const { AtomicU8::new(0) }; MAX_ADDED];
static ADDED_COUNT: AtomicUsize = AtomicUsize::new(0);
static REPLAYED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static INDEX_WAS: Cell<u8> = const { Cell::new(0) };
    static FAKED: Cell<bool> = const { Cell::new(false) };
}

static DIRTY_ROWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

#[repr(C)]
struct Entry {
    original: AtomicUsize,
    dirty: u32,
}

fn block() -> usize {
    let array: usize;
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    unsafe { ((array + TLS_SLOT.load(Ordering::Relaxed)) as *const usize).read() }
}

extern "win64" fn begin(entry: *const Entry) -> u32 {
    if unsafe { (*entry).dirty } != 0 {
        return 0;
    }
    let depth = DEPTH.get();
    DEPTH.set(depth + 1);
    if depth > 0 {
        return 0;
    }
    ADDED_COUNT.load(Ordering::Relaxed) as u32
}

extern "win64" fn pass(_entry: *const Entry, left: u32) {
    let count = ADDED_COUNT.load(Ordering::Relaxed);
    let Some(slot) = count.checked_sub(left as usize) else {
        return;
    };
    let block = block();
    unsafe {
        let index = (block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8;
        if slot == 0 {
            INDEX_WAS.set(index.read());
            FAKED.set(true);
            REPLAYED.fetch_add(1, Ordering::Relaxed);
        }
        index.write(ADDED[slot].load(Ordering::Relaxed));
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(1);
    }
}

extern "win64" fn restore(_entry: *const Entry) {
    if !FAKED.replace(false) {
        return;
    }
    let block = block();
    unsafe {
        ((block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8).write(INDEX_WAS.get());
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(0);
    }
}

extern "win64" fn end(entry: *const Entry) {
    let dirty = unsafe { (*entry).dirty };
    if dirty == 0 {
        DEPTH.set(DEPTH.get() - 1);
        return;
    }
    for added in &ADDED[..ADDED_COUNT.load(Ordering::Acquire)] {
        let slot = usize::from(added.load(Ordering::Relaxed)) + 1;
        for row in &DIRTY_ROWS {
            unsafe {
                (*((row.load(Ordering::Relaxed) + slot * 4) as *const AtomicU32))
                    .fetch_or(dirty, Ordering::Relaxed)
            };
        }
    }
}

macro_rules! run_original {
    () => {
        "
        lea rsi, [rbp + 0x30]
        lea rdi, [rsp + 0x20]
        mov ecx, 8
        rep movsq
        mov rcx, [rsp + 0x80]
        mov rdx, [rsp + 0x88]
        mov r8, [rsp + 0x90]
        mov r9, [rsp + 0x98]
        mov r10, [rsp + 0xA0]
        movaps xmm0, [rsp + 0xB0]
        movaps xmm1, [rsp + 0xC0]
        movaps xmm2, [rsp + 0xD0]
        movaps xmm3, [rsp + 0xE0]
        call qword ptr [rbx]
        "
    };
}

std::arch::global_asm!(
    concat!(
        "
        .globl victory_replay_thunk
        .type victory_replay_thunk, @function
    victory_replay_thunk:
        mov rax, gs:[0x58]
        add rax, [rip + {tls_slot}]
        mov rax, [rax]
        add rax, [rip + {flag_at}]
        cmp byte ptr [rax], 0
        je 2f
        jmp qword ptr [r11]
    2:
        push rbp
        mov rbp, rsp
        push rbx
        push rsi
        push rdi
        push r12
        sub rsp, 0x100
        mov [rsp + 0x80], rcx
        mov [rsp + 0x88], rdx
        mov [rsp + 0x90], r8
        mov [rsp + 0x98], r9
        mov [rsp + 0xA0], r10
        movaps [rsp + 0xB0], xmm0
        movaps [rsp + 0xC0], xmm1
        movaps [rsp + 0xD0], xmm2
        movaps [rsp + 0xE0], xmm3
        mov rbx, r11
        mov rcx, rbx
        call {begin}
        mov r12d, eax
    3:
        test r12d, r12d
        jz 4f
        mov rcx, rbx
        mov edx, r12d
        call {pass}
        ",
        run_original!(),
        "
        dec r12d
        jmp 3b
    4:
        mov rcx, rbx
        call {restore}
        ",
        run_original!(),
        "
        mov [rsp + 0xA8], rax
        movaps [rsp + 0xF0], xmm0
        mov rcx, rbx
        call {end}
        mov rax, [rsp + 0xA8]
        movaps xmm0, [rsp + 0xF0]
        add rsp, 0x100
        pop r12
        pop rdi
        pop rsi
        pop rbx
        pop rbp
        ret
        "
    ),
    tls_slot = sym TLS_SLOT,
    flag_at = sym FLAG_AT,
    begin = sym begin,
    pass = sym pass,
    restore = sym restore,
    end = sym end,
);

unsafe extern "C" {
    fn victory_replay_thunk();
}

unsafe fn displaced(target: usize, end: usize) -> Option<(Vec<u8>, Vec<usize>)> {
    if end <= target {
        return None;
    }
    let code = unsafe { std::slice::from_raw_parts(target as *const u8, end - target) };
    let mut decoder = Decoder::with_ip(64, code, target as u64, DecoderOptions::NONE);
    let mut relative = Vec::new();
    while decoder.position() < 5 {
        let at = decoder.position();
        let ins = decoder.decode();
        if ins.is_invalid() {
            return None;
        }
        match ins.flow_control() {
            FlowControl::Next if ins.is_ip_rel_memory_operand() => {
                let offsets = decoder.get_constant_offsets(&ins);
                if ins.memory_base() != Register::RIP || offsets.displacement_size() != 4 {
                    return None;
                }
                relative.push(at + offsets.displacement_offset());
            }
            FlowControl::Next => (),
            FlowControl::Call if ins.len() == 5 && code[at] == 0xE8 => relative.push(at + 1),
            _ => return None,
        }
    }
    let len = decoder.position();
    for ins in decoder {
        if ins.is_invalid() {
            break;
        }
        if matches!(ins.flow_control(), FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch)
            && (target + 1..target + len).contains(&(ins.near_branch_target() as usize))
        {
            return None;
        }
    }
    Some((code[..len].to_vec(), relative))
}

pub unsafe fn detour_found(
    target: usize,
    end: usize,
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    unsafe {
        match displaced(target, end) {
            Some((bytes, relative)) => detour(target, &bytes, &relative, hook, original),
            None => Err(DetourError::OtherCode(target)),
        }
    }
}

pub fn replay_bytes(tls_index: u32, flag_at: usize, index_at: usize) {
    TLS_SLOT.store(tls_index as usize * 8, Ordering::Relaxed);
    FLAG_AT.store(flag_at, Ordering::Relaxed);
    INDEX_AT.store(index_at, Ordering::Relaxed);
}

pub fn replay_for(index_bytes: &[u8]) {
    let count = index_bytes.len().min(MAX_ADDED);
    for (slot, &byte) in ADDED.iter().zip(&index_bytes[..count]) {
        slot.store(byte, Ordering::Relaxed);
    }
    ADDED_COUNT.store(count, Ordering::Release);
}

pub fn replay_dirty(rows: [usize; 3]) {
    for (to, row) in DIRTY_ROWS.iter().zip(rows) {
        to.store(row, Ordering::Relaxed);
    }
}

pub unsafe fn replay_install(functions: &[(usize, usize, u32)]) -> Vec<(usize, DetourError)> {
    const STUB: usize = 24;
    let entries: &'static [Entry] = Vec::leak(
        functions
            .iter()
            .map(|&(.., dirty)| Entry {
                original: AtomicUsize::new(0),
                dirty,
            })
            .collect(),
    );
    let bytes = (functions.len() * STUB)
        .max(1)
        .next_multiple_of(pengvin_linux::mem::PAGE);
    let stubs_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    let mut failed = Vec::new();
    if stubs_ptr == libc::MAP_FAILED {
        return functions
            .iter()
            .map(|&(target, ..)| (target, DetourError::NoRoom(target, target)))
            .collect();
    }
    let stubs = stubs_ptr as usize;
    for (i, entry) in entries.iter().enumerate() {
        let mut code = [0xCCu8; STUB];
        code[..2].copy_from_slice(&[0x49, 0xBB]);
        code[2..10].copy_from_slice(&(entry as *const Entry as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        code[12..20].copy_from_slice(&(victory_replay_thunk as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), (stubs + i * STUB) as *mut u8, STUB)
        };
    }
    if unsafe { libc::mprotect(stubs_ptr, bytes, libc::PROT_READ | libc::PROT_EXEC) } != 0 {
        unsafe { libc::munmap(stubs_ptr, bytes) };
        return functions
            .iter()
            .map(|&(target, ..)| (target, DetourError::NoRoom(target, target)))
            .collect();
    }
    for (i, &(target, end, _)) in functions.iter().enumerate() {
        let placed = unsafe {
            match displaced(target, end) {
                Some((bytes, relative)) => detour(
                    target,
                    &bytes,
                    &relative,
                    stubs + i * STUB,
                    &entries[i].original,
                ),
                None => Err(DetourError::OtherCode(target)),
            }
        };
        if let Err(e) = placed {
            failed.push((target, e));
        }
    }
    failed
}

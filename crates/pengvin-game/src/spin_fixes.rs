//! Spin and contention fixes on three hot title paths (retail `1.0.2.1`), ported from
//! `larp-more-better`'s `spin_fixes`. Each site compares its exact bytes before writing and is
//! left as it is, with a warning, when they differ; the three go in independently.
//!
//! 1. **`sysCriticalSectionToken::Lock`** (`+0x4B40`): its spin phase retries a blind
//!    `lock cmpxchg` on the owner word every iteration (calling a `pause; ret` leaf between), so
//!    every spinning core takes the line exclusive. The spin phase alone (`+0x4B8A..+0x4BAB`) is
//!    replaced by a jump to a stub that reads the owner word first (test-and-test-and-set), only
//!    tries the exchange when it reads free, pauses inline, and caps the spin at
//!    [`CRITICAL_SPIN_CAP`] iterations before the title's own slow wait (`+0xA7_C330`). The
//!    function's entry, thread id read, slow path and count store keep their bytes: the script
//!    hook and the mods that call the lock compare those.
//! 2. **The 2048-slot MPMC job queue pop** (`+0x4D9_DA60`): rewritten in place inside its own
//!    80 bytes (body and padding) with a `pause` before each retry, on a lost exchange and on a
//!    slot not yet published. The ordering and every result are the title's.
//! 3. **The `g_frameheap` bump allocator** (`+0x3_1E30`): runs two 64-bit `div` loops (GCD and
//!    alignment) per allocation. A detour computes the alignment's LCM without `div` for the
//!    title's power-of-two and 0x30 alignments, then bumps the heap's state word by the same
//!    `lock cmpxchg` the title uses; whatever it cannot place (out of room, a zero alignment)
//!    goes to the original, which handles it as it always did.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The most iterations the lock spins before the title's slow wait, whatever the lock's own count
/// (`[lock+0x1C]`, 1000 for the title's locks).
pub const CRITICAL_SPIN_CAP: u32 = 1024;

/// The owner word of a free lock.
const CS_FREE: u64 = 0xFFFF_FFFF_0000_0000;

const CRITICAL_SPIN_AT: usize = 0x4B8A;
/// `test ebp, ebp; je slow; movabs r14, FREE; spin: mov rax, r14; lock cmpxchg [rsi], r15;
/// je acquired; call pause; dec ebp; jne spin`.
const CRITICAL_SPIN: [u8; 33] = [
    0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C,
    0x89, 0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4, 0x04, 0xFF,
    0xCD, 0x75, 0xED,
];
/// Where the spin phase goes on: the slow phase when it runs out, the count store when it took
/// the lock.
const CRITICAL_SLOW: usize = 0x4BAB;
const CRITICAL_ACQUIRED: usize = 0x4BDF;
/// The bytes there: `movabs r14, FREE; cmp rbx, r14` and `mov dword [rsi+0x10], 1`.
const CRITICAL_SLOW_HEAD: [u8; 13] = [0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x39, 0xF3];
const CRITICAL_ACQUIRED_CODE: [u8; 7] = [0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00];

/// The spin phase's stand-in: RSI the lock, R15 the owner word wanted, EBP the lock's spin count;
/// R14 and RAX are free (the slow phase loads R14 again, nothing reads RAX).
fn critical_spin_stub(base: usize) -> Vec<u8> {
    let mut code = vec![0x85, 0xED, 0x74, 0x00]; // test ebp, ebp; jz exhausted
    let to_exhausted = code.len() - 1;
    code.push(0xB8); // mov eax, CAP
    code.extend(CRITICAL_SPIN_CAP.to_le_bytes());
    code.extend([0x39, 0xC5, 0x0F, 0x47, 0xE8]); // cmp ebp, eax; cmova ebp, eax
    code.extend([0x49, 0xBE]); // movabs r14, FREE
    code.extend(CS_FREE.to_le_bytes());
    let spin = code.len();
    code.extend([0x48, 0x8B, 0x06]); // mov rax, [rsi]
    code.extend([0x4C, 0x39, 0xF0, 0x75, 0x07]); // cmp rax, r14; jne pause
    code.extend([0xF0, 0x4C, 0x0F, 0xB1, 0x3E]); // lock cmpxchg [rsi], r15
    code.extend([0x74, 0x00]); // je acquired
    let to_acquired = code.len() - 1;
    code.extend([0xF3, 0x90, 0xFF, 0xCD, 0x75]); // pause; dec ebp; jnz spin
    code.push((spin as isize - (code.len() + 1) as isize) as i8 as u8);
    let exhausted = code.len();
    code.extend(pengvin_loader::near::absolute_jump(base + CRITICAL_SLOW));
    let acquired = code.len();
    code.extend(pengvin_loader::near::absolute_jump(base + CRITICAL_ACQUIRED));
    code[to_exhausted] = (exhausted - (to_exhausted + 1)) as u8;
    code[to_acquired] = (acquired - (to_acquired + 1)) as u8;
    code
}

const MPMC_POP_AT: usize = 0x4D9_DA60;
/// The pop and the `int3` padding up to `Lock_Leave` (`+0x4D9_DAB0`).
const MPMC_POP: [u8; 80] = [
    0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D,
    0x42, 0x01, 0x46, 0x8B, 0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44,
    0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2, 0x75, 0xDB, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00,
    0x81, 0xC2, 0x00, 0x08, 0x00, 0x00, 0x42, 0x89, 0x54, 0x81, 0x08, 0xC3, 0x79, 0xC2, 0x31, 0xC0,
    0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];
/// The same pop, its retries through `pause`:
/// ```text
/// 00 reload:    mov eax, [rcx+4]
/// 03 retry:     mov r8d, eax / mov edx, eax / and r8d, 7FFh / lea eax, [rdx+1]
/// 12            mov r9d, [rcx+r8*4+8] / cmp r9d, eax / jne unready
/// 1C            mov eax, edx / lock cmpxchg [rcx+4], r9d / cmp edx, eax / jne lost
/// 28            mov rax, [rcx+r8*8+2008h] / add edx, 800h / mov [rcx+r8*4+8], edx / ret
/// 3C unready:   js empty / pause / jmp reload
/// 42 lost:      pause / jmp retry          ; EAX holds the position the exchange found
/// 46 empty:     xor eax, eax / ret
/// ```
const MPMC_POP_PAUSED: [u8; 80] = [
    0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D,
    0x42, 0x01, 0x46, 0x8B, 0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44,
    0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2, 0x75, 0x1A, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00,
    0x81, 0xC2, 0x00, 0x08, 0x00, 0x00, 0x42, 0x89, 0x54, 0x81, 0x08, 0xC3, 0x78, 0x08, 0xF3, 0x90,
    0xEB, 0xBE, 0xF3, 0x90, 0xEB, 0xBD, 0x31, 0xC0, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];

const FRAMEHEAP_AT: usize = 0x3_1E30;
/// `push r15..rbx` (eight registers); `sub rsp, 0x38`.
const FRAMEHEAP_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38,
];
/// What the body reads after the entry, from `+0x3_1E40`: the per-class alignment table
/// (`lea rdx, [rip+0x61D_6774]` = `+0x620_85C0`), then the per-heap bias (`+0x77A_E2A0`, u32),
/// base (`+0x77A_E310`, u64), buffers (`+0x77A_E1D0`, stride 0x18) and state words
/// (`+0x77A_E340`, u64), each as a RIP-relative `lea`.
const FRAMEHEAP_LEAS: [(usize, [u8; 7], usize); 5] = [
    (0x3_1E45, [0x48, 0x8D, 0x15, 0x74, 0x67, 0x1D, 0x06], 0x620_85C0),
    (0x3_1EB2, [0x48, 0x8D, 0x0D, 0xE7, 0xC3, 0x77, 0x07], 0x77A_E2A0),
    (0x3_1EB9, [0x48, 0x8D, 0x35, 0x50, 0xC4, 0x77, 0x07], 0x77A_E310),
    (0x3_1ECE, [0x48, 0x8D, 0x0D, 0xFB, 0xC2, 0x77, 0x07], 0x77A_E1D0),
    (0x3_1EE0, [0x48, 0x8D, 0x05, 0x59, 0xC4, 0x77, 0x07], 0x77A_E340),
];
const FRAMEHEAP_BUFFER_STRIDE: usize = 0x18;
const FRAMEHEAP_TURN_AT: usize = 0x267_84B0;
const FRAMEHEAP_MATRICES: usize = 3;
const FRAMEHEAP_MATRIX_BYTES: usize = 0x77A_E2E4;
const FRAMEHEAP_TURN: [u8; 7] = [0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Placed,
    Differs,
    Failed(&'static str),
}

/// Where a 7-byte RIP-relative `lea` at `at` points.
fn lea_target(at: usize, lea: &[u8; 7]) -> usize {
    let displacement = i32::from_le_bytes([lea[3], lea[4], lea[5], lea[6]]);
    (at + lea.len()).wrapping_add_signed(displacement as isize)
}

/// # Safety
/// `base..base + size` is mapped.
unsafe fn holds(base: usize, size: usize, rva: usize, expected: &[u8]) -> bool {
    rva.checked_add(expected.len()).is_some_and(|end| end <= size)
        // SAFETY: inside the mapped image (checked first).
        && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) } == expected
}

/// # Safety
/// The retail image is mapped at `base` for `size` bytes, stays mapped, and no title thread runs.
pub unsafe fn install(base: usize, size: usize) {
    // SAFETY: the caller's promise, for all three.
    let done = unsafe {
        [
            ("critical section spin", critical_lock(base, size)),
            ("MPMC job pop", mpmc_pop(base, size)),
            ("frame heap bump", frameheap::install(base, size)),
        ]
    };
    for (what, outcome) in done {
        match outcome {
            Outcome::Placed => tracing::info!("spin fixes: {what} placed"),
            other => tracing::warn!(?other, "spin fixes: {what} left as it is"),
        }
    }
}

/// # Safety
/// As [`install`].
unsafe fn critical_lock(base: usize, size: usize) -> Outcome {
    // SAFETY: the caller's promise.
    let ours = unsafe {
        holds(base, size, CRITICAL_SPIN_AT, &CRITICAL_SPIN)
            && holds(base, size, CRITICAL_SLOW, &CRITICAL_SLOW_HEAD)
            && holds(base, size, CRITICAL_ACQUIRED, &CRITICAL_ACQUIRED_CODE)
    };
    if !ours {
        return Outcome::Differs;
    }
    // SAFETY: whole instructions no outside branch lands in (the loop's own `jne` is in them);
    // the stub keeps every register the slow phase and the count store read, and leaves through
    // absolute jumps to both; nothing runs the title yet.
    match unsafe {
        pengvin_loader::detour::jump_stub(base + CRITICAL_SPIN_AT, &CRITICAL_SPIN, &critical_spin_stub(base))
    } {
        Ok(()) => Outcome::Placed,
        Err(e) => {
            tracing::warn!(error = %e, "spin fixes: critical section stub");
            Outcome::Failed("the stub could not be placed")
        }
    }
}

/// # Safety
/// As [`install`].
unsafe fn mpmc_pop(base: usize, size: usize) -> Outcome {
    // SAFETY: the caller's promise.
    if !unsafe { holds(base, size, MPMC_POP_AT, &MPMC_POP) } {
        return Outcome::Differs;
    }
    // SAFETY: the whole leaf and its padding, compared above; only its entry is a branch target.
    match unsafe { pengvin_loader::detour::patch(base + MPMC_POP_AT, &MPMC_POP, &MPMC_POP_PAUSED) } {
        Ok(()) => Outcome::Placed,
        Err(_) => Outcome::Failed("the system would not make it writable"),
    }
}

mod frameheap {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::AtomicU32;

    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    /// The tables `FRAMEHEAP_LEAS` names, absolute: alignments, bias, base, buffers, states.
    static TABLES: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

    type Alloc = extern "win64" fn(u64, u64, u64, u64, u64) -> u64;

    static MATRIX_BYTES: AtomicUsize = AtomicUsize::new(0);
    static TURN: AtomicUsize = AtomicUsize::new(0);
    static EPOCH: AtomicU32 = AtomicU32::new(0);

    const PIECE: u32 = 8192;
    const SMALL: u32 = 1024;
    const HEAPS: usize = 6;

    #[derive(Clone, Copy)]
    struct Piece {
        epoch: u32,
        start: u32,
        end: u32,
    }

    thread_local! {
        static PIECES: [[Cell<Piece>; 2]; HEAPS] = const {
            [const { [const { Cell::new(Piece { epoch: 0, start: 0, end: 0 }) }; 2] }; HEAPS]
        };
    }

    impl Piece {
        #[inline(always)]
        fn take(&mut self, size: u32, reverse: bool, delta: u64, align: u64) -> Option<u32> {
            if reverse {
                let top = self.end.checked_sub(size)? & 0xFFFF_FF80;
                let placed = u32::try_from(align_down(u64::from(top), delta, align)).ok()?;
                if placed > top || placed < self.start {
                    return None;
                }
                self.end = placed;
                Some(placed)
            } else {
                let placed = u32::try_from(align_up(u64::from(self.start), delta, align)).ok()?;
                let end = placed.checked_add(size)?;
                if placed < self.start || end > self.end {
                    return None;
                }
                self.start = end;
                Some(placed)
            }
        }
    }

    #[inline(always)]
    fn small(
        state: &AtomicU64,
        heap: usize,
        size: u32,
        reverse: bool,
        delta: u64,
        align: u64,
    ) -> Option<u32> {
        if size == 0 || size > SMALL || align > u64::from(SMALL) || heap >= HEAPS {
            return None;
        }
        let epoch = EPOCH.load(Ordering::Acquire);
        if epoch == 0 {
            return None;
        }
        PIECES
            .try_with(|pieces| {
                let slot = &pieces[heap][usize::from(reverse)];
                let mut piece = slot.get();
                if piece.epoch == epoch
                    && let Some(placed) = piece.take(size, reverse, delta, align)
                {
                    slot.set(piece);
                    return Some(placed);
                }
                let start = bump(state, PIECE, reverse, delta, 128)?;
                piece = Piece {
                    epoch,
                    start,
                    end: start + PIECE,
                };
                let placed = piece.take(size, reverse, delta, align);
                slot.set(piece);
                placed
            })
            .ok()
            .flatten()
    }

    extern "win64" fn turn() {
        let original = unsafe { std::mem::transmute::<usize, extern "win64" fn()>(TURN.load(Ordering::Acquire)) };
        original();
        EPOCH.store(EPOCH.load(Ordering::Relaxed).wrapping_add(1).max(1), Ordering::Release);
    }

    fn gcd(mut u: u64, mut v: u64) -> u64 {
        if u == 0 || v == 0 {
            return u | v;
        }
        let shift = (u | v).trailing_zeros();
        u >>= u.trailing_zeros();
        loop {
            v >>= v.trailing_zeros();
            if u > v {
                std::mem::swap(&mut u, &mut v);
            }
            v -= u;
            if v == 0 {
                return u << shift;
            }
        }
    }

    /// `table * caller / gcd`, wrapping as the title's `imul` and `div` do; `None` for a zero
    /// alignment, which the original divides by.
    #[inline(always)]
    pub(super) fn lcm(table: u64, caller: u64) -> Option<u64> {
        if table == 0 || caller == 0 {
            return None;
        }
        if table.is_power_of_two() && caller.is_power_of_two() && table.trailing_zeros() + caller.trailing_zeros() < 64 {
            return Some(table.max(caller));
        }
        if table == 0x30 && caller.is_power_of_two() && caller <= 1 << 57 {
            return Some(if caller <= 16 { 0x30 } else { caller * 3 });
        }
        let lcm = table.wrapping_mul(caller) / gcd(table, caller);
        (lcm != 0).then_some(lcm)
    }

    #[inline(always)]
    fn rem(x: u64, align: u64) -> u64 {
        if align.is_power_of_two() { x & (align - 1) } else { x % align }
    }

    /// The title's `+0x55B_0890`: the first offset from `off` whose address (`delta + off`) is
    /// aligned.
    #[inline(always)]
    pub(super) fn align_up(off: u64, delta: u64, align: u64) -> u64 {
        let sum = delta.wrapping_add(off);
        if rem(sum, align) == 0 {
            off
        } else {
            align.wrapping_add(off).wrapping_sub(1).wrapping_sub(rem(align.wrapping_add(sum).wrapping_sub(1), align))
        }
    }

    /// The title's `+0x55B_0C00`: the last aligned offset at or below `off`.
    #[inline(always)]
    pub(super) fn align_down(off: u64, delta: u64, align: u64) -> u64 {
        off.wrapping_sub(rem(delta.wrapping_add(off), align))
    }

    /// The title's bump of a heap's state word (low half: the forward top, high half: the
    /// reverse bottom), `None` when the allocation does not fit or exceeds the signed 32-bit
    /// offset range.
    pub(super) fn bump(state: &AtomicU64, size: u32, reverse: bool, delta: u64, align: u64) -> Option<u32> {
        const MAX_OFFSET: u32 = i32::MAX as u32;
        if size > MAX_OFFSET || align == 0 || align > u64::from(MAX_OFFSET) {
            return None;
        }
        let mut seen = state.load(Ordering::Relaxed);
        loop {
            let fwd = seen as u32;
            let rev = (seen >> 32) as u32;
            if fwd > MAX_OFFSET || rev > MAX_OFFSET || fwd > rev {
                return None;
            }
            let (placed, next) = if reverse {
                let top = rev.checked_sub(size)? & 0xFFFF_FF80;
                let aligned = align_down(u64::from(top), delta, align);
                if aligned > u64::from(top) {
                    return None;
                }
                let placed = u32::try_from(aligned).ok()?;
                if placed < fwd || placed > rev {
                    return None;
                }
                (placed, u64::from(fwd) | (u64::from(placed) << 32))
            } else {
                let aligned = align_up(u64::from(fwd), delta, align);
                if aligned < u64::from(fwd) {
                    return None;
                }
                let placed = u32::try_from(aligned).ok()?;
                let end = placed.checked_add(size)?;
                if end > MAX_OFFSET || end > rev {
                    return None;
                }
                (placed, u64::from(end) | (u64::from(rev) << 32))
            };
            match state.compare_exchange_weak(seen, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some(placed),
                Err(now) => {
                    std::hint::spin_loop();
                    seen = now;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn overflow(heap: usize, size: u32, bias: u64, buffer: u64, align: u64) -> Option<u64> {
        let origin = buffer.wrapping_sub(bias);
        let epoch = EPOCH.load(Ordering::Acquire);
        let at = spare::take(epoch, size as usize, align, origin, heap)?;
        if heap == FRAMEHEAP_MATRICES {
            let end = (at + size as usize).wrapping_sub(buffer as usize);
            let seen = MATRIX_BYTES.load(Ordering::Relaxed) as *mut u32;
            if let Ok(end) = u32::try_from(end) {
                unsafe { AtomicU32::from_ptr(seen) }.fetch_max(end, Ordering::AcqRel);
            }
        }
        Some(at as u64)
    }

    #[cold]
    #[inline(never)]
    fn original(size: u64, reverse: u64, class: u64, align: u64, heap: u64) -> u64 {
        // SAFETY: `detour` published the relocated entry before the hook could be reached.
        let original = unsafe { std::mem::transmute::<usize, Alloc>(ORIGINAL.load(Ordering::Acquire)) };
        original(size, reverse, class, align, heap)
    }

    extern "win64" fn alloc(size: u64, reverse: u64, class: u64, align: u64, heap: u64) -> u64 {
        let table = |i: usize| TABLES[i].load(Ordering::Relaxed);
        let (aligns, bias, bases, buffers, states) = (table(0), table(1), table(2), table(3), table(4));
        // SAFETY: the title's alignment table, indexed by the class it passes.
        let table = unsafe { *((aligns + (class as u32 as usize) * 8) as *const u64) };
        let Some(lcm) = lcm(table, align) else {
            return original(size, reverse, class, align, heap);
        };
        let heap_at = heap as u32 as usize;
        // SAFETY: the title's per-heap arrays, indexed by the heap it passes, as its body reads them.
        let (delta, heap_base, state, bias, buffer) = unsafe {
            let bias = u64::from(*((bias + heap_at * 4) as *const u32));
            let heap_base = *((bases + heap_at * 8) as *const u64);
            let buffer = *((buffers + heap_at * FRAMEHEAP_BUFFER_STRIDE) as *const u64);
            let state = AtomicU64::from_ptr((states + heap_at * 8) as *mut u64);
            (
                bias.wrapping_add(heap_base).wrapping_sub(buffer),
                heap_base,
                state,
                bias,
                buffer,
            )
        };
        let Some(size32) = u32::try_from(size).ok().filter(|&s| s <= i32::MAX as u32) else {
            return original(size, reverse, class, align, heap);
        };
        let reverse_end = reverse as u8 != 0;
        if let Some(offset) = small(state, heap_at, size32, reverse_end, delta, lcm) {
            return u64::from(offset).wrapping_add(heap_base);
        }
        match bump(state, size32, reverse_end, delta, lcm) {
            Some(offset) => u64::from(offset).wrapping_add(heap_base),
            None => overflow(heap_at, size32, bias, buffer, lcm)
                .unwrap_or_else(|| original(size, reverse, class, align, heap)),
        }
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn install(base: usize, size: usize) -> Outcome {
        // SAFETY: the caller's promise.
        let ours = unsafe {
            holds(base, size, FRAMEHEAP_AT, &FRAMEHEAP_ENTRY)
                && FRAMEHEAP_LEAS.iter().all(|(at, lea, _)| holds(base, size, *at, lea))
        };
        if !ours || FRAMEHEAP_LEAS.iter().any(|&(at, lea, to)| lea_target(at, &lea) != to) {
            return Outcome::Differs;
        }
        for (table, &(_, _, rva)) in TABLES.iter().zip(&FRAMEHEAP_LEAS) {
            table.store(base + rva, Ordering::Relaxed);
        }
        MATRIX_BYTES.store(base + FRAMEHEAP_MATRIX_BYTES, Ordering::Relaxed);
        // SAFETY: the compared prologue, whole instructions without RIP-relative operands; `alloc`
        // has the allocator's five-argument signature; nothing runs the title yet.
        match unsafe {
            pengvin_loader::detour::detour(base + FRAMEHEAP_AT, &FRAMEHEAP_ENTRY, &[], alloc as *const () as usize, &ORIGINAL)
        } {
            Ok(()) => {
                let turned = unsafe {
                    pengvin_loader::detour::detour(
                        base + FRAMEHEAP_TURN_AT,
                        &FRAMEHEAP_TURN,
                        &[3],
                        turn as *const () as usize,
                        &TURN,
                    )
                };
                if let Err(error) = turned {
                    tracing::warn!(%error, "spin fixes: every frame heap allocation stays shared");
                }
                Outcome::Placed
            }
            Err(e) => {
                tracing::warn!(error = %e, "spin fixes: frame heap detour");
                Outcome::Failed("the detour could not be placed")
            }
        }
    }
}

#[cfg(test)]
mod tests;

mod spare;

//! Where `SuspendThread` must not stop a thread. Stopped inside `malloc` or `free` it keeps its
//! arena's lock, and every thread that needs the lock next waits until it is resumed: the one that
//! suspended it, or one that writes a log line.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The executable segment `malloc` is in, inside the C library. Empty until [`find_allocator`].
static START: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);

/// Looks the segment up, which the signal handler cannot.
pub(super) fn find_allocator() {
    if let Some(segment) = pengvin_linux::mem::host_segment(libc::malloc as *const () as usize) {
        START.store(segment.start, Ordering::Release);
        END.store(segment.end, Ordering::Release);
    }
}

/// Whether the signal caught its thread inside that segment, other than in a wait. Its functions
/// are not told apart, so a copy counts too: it is over soon. Only reads, for the signal handler.
pub(super) fn caught(at: &libc::mcontext_t) -> bool {
    let [rip, rax, rsi] =
        [libc::REG_RIP, libc::REG_RAX, libc::REG_RSI].map(|r| at.gregs[r as usize]);
    let rip = rip as usize;
    let (start, end) = (START.load(Ordering::Acquire), END.load(Ordering::Acquire));
    if !(start..end).contains(&rip) {
        return false;
    }
    // SAFETY: `start..end` is one contiguous executable `PT_LOAD` segment of the C library; the
    // bounds check keeps both bytes inside that mapped segment.
    let is_syscall = |at: usize| {
        at >= start
            && at.checked_add(2).is_some_and(|hi| hi <= end)
            && unsafe { (at as *const [u8; 2]).read_unaligned() } == [0x0f, 0x05]
    };
    // The kernel starts a futex wait again after the handler, and ends a sleep or a wait with a deadline.
    let wait = matches!(
        rsi as i32 & libc::FUTEX_CMD_MASK,
        libc::FUTEX_WAIT | libc::FUTEX_WAIT_BITSET
    );
    let starts_again = rax == libc::SYS_futex && wait && is_syscall(rip);
    let ended = rax == -i64::from(libc::EINTR) && rip >= start + 2 && is_syscall(rip - 2);
    !(starts_again || ended)
}

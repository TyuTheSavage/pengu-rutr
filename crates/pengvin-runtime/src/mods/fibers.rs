//! ABI v1.2 `fibers` table: cooperative x86-64 System V fibers resumed on the title's script
//! thread once per tick. Each fiber runs on its own anonymous stack with a low guard page and
//! yields back to the scheduler through `wait`, so thread-local native dispatch state stays intact.

use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use pengvin_mod::ext::FiberFn;

const STACK_BYTES: usize = 1024 * 1024;
const MS_PER_SEC: f64 = 1_000.0;
const READY_EPSILON: f64 = 1e-9;
const TURN_WHILE_ENDING: Duration = Duration::from_millis(500);

pub(super) unsafe extern "C" fn spawn_ffi(ctx: usize, entry: FiberFn, user: usize) -> u64 {
    // SAFETY: `ctx` is the pinned `ModContext` this table was built for.
    let Some(c) = (unsafe { super::caller(ctx) }) else {
        return 0;
    };
    c.calls.install(|| c.session.fibers.register(ctx, entry, user).map_or(0, Handle::to_u64))
}

pub(super) unsafe extern "C" fn cancel_ffi(ctx: usize, handle: u64) -> bool {
    // SAFETY: as in `spawn_ffi`.
    unsafe { super::caller(ctx) }
        .is_some_and(|c| c.session.fibers.unregister(ctx, Handle::from_u64(handle)))
}

fn page_size() -> usize {
    // SAFETY: querying `_SC_PAGESIZE` is thread-safe and has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 { size as usize } else { 4096 }
}

struct Stack {
    base: NonNull<u8>,
    guard_bytes: usize,
    total: usize,
}

// SAFETY: `Stack` exclusively owns a private anonymous mapping, only touched on the tick thread
// while its fiber runs.
unsafe impl Send for Stack {}

impl Stack {
    fn new(entry: FiberFn, user: usize) -> Option<(Self, usize)> {
        let guard = page_size();
        let usable = STACK_BYTES.next_multiple_of(guard);
        let total = guard.checked_add(usable)?;
        // SAFETY: requests a fresh kernel-placed anonymous mapping.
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
        // SAFETY: `raw` is page-aligned and `guard` bytes cover the bottom page of the mapping.
        if unsafe { libc::mprotect(raw, guard, libc::PROT_NONE) } != 0 {
            // SAFETY: unmaps the region just mapped.
            let _ = unsafe { libc::munmap(raw, total) };
            return None;
        }
        let base = NonNull::new(raw.cast::<u8>())?;
        let top = base.as_ptr() as usize + total;
        debug_assert_eq!(top % 16, 0);
        // Popped by `switch_context`: r15, r14, r13, r12, rbx, rbp, then `ret` into `fiber_start`
        // with `rsp == top` (16-byte aligned); its `call fiber_run` enters with `rsp % 16 == 8`.
        let frame: [usize; 7] = [
            0,
            0,
            user,
            entry as *const () as usize,
            0,
            0,
            fiber_start as *const () as usize,
        ];
        let initial_rsp = top - size_of_val(&frame);
        // SAFETY: `[initial_rsp, top)` lies at the top of the writable region, 8-byte aligned.
        unsafe {
            std::ptr::copy_nonoverlapping(frame.as_ptr(), initial_rsp as *mut usize, frame.len());
        }
        Some((
            Self {
                base,
                guard_bytes: guard,
                total,
            },
            initial_rsp,
        ))
    }

    fn usable_bounds(&self) -> (usize, usize) {
        let base = self.base.as_ptr() as usize;
        (base + self.guard_bytes, base + self.total)
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        // SAFETY: `base`/`total` come from `mmap`; a stack is only dropped while its fiber is
        // switched out.
        let _ = unsafe { libc::munmap(self.base.as_ptr().cast(), self.total) };
    }
}

struct ActiveCall {
    ctx: usize,
    sched_rsp: usize,
    fiber_rsp: usize,
    wait_secs: f64,
    finished: bool,
    ending_since: Option<Instant>,
}

thread_local! {
    static ACTIVE: Cell<*mut ActiveCall> = const { Cell::new(std::ptr::null_mut()) };
}

#[unsafe(naked)]
unsafe extern "C" fn switch_context(_save_rsp: *mut usize, _next_rsp: usize) {
    std::arch::naked_asm!(
        "push rbp",
        "push rbx",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov [rdi], rsp",
        "mov rsp, rsi",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
    )
}

#[unsafe(naked)]
unsafe extern "C" fn fiber_start() {
    std::arch::naked_asm!(
        "mov rdi, r12",
        "mov rsi, r13",
        "call {run}",
        "ud2",
        run = sym fiber_run,
    )
}

unsafe extern "C" fn fiber_run(entry: FiberFn, user: usize) -> ! {
    // SAFETY: `entry` and `user` are the mod's, handed to `spawn`.
    unsafe { entry(user) };
    let active = ACTIVE.get();
    debug_assert!(!active.is_null());
    // SAFETY: `active` points to the `ActiveCall` on the enclosing `Scheduler::tick` frame on
    // this OS thread; no reference to it lives across the switch.
    let sched_rsp = unsafe {
        (*active).finished = true;
        (*active).sched_rsp
    };
    let mut dead_rsp = 0usize;
    // SAFETY: restores the scheduler stack on this thread; `dead_rsp` is never resumed.
    unsafe { switch_context(&raw mut dead_rsp, sched_rsp) };
    pengvin_linux::sys::abort_now();
}

/// Yields the currently running fiber for at least `ms` without requiring the caller to pass its
/// `ctx` pointer (used by the ABI 2.x `Fibers::wait(f64)` compatibility shim).
pub(super) extern "C" fn wait_current(ms: f64) -> bool {
    let active = ACTIVE.get();
    if active.is_null() {
        return false;
    }
    // SAFETY: `active` is valid for the running fiber turn on this thread.
    let ctx = unsafe { (*active).ctx };
    wait(ctx, ms)
}

/// Yields the running fiber for at least `ms`. False outside a fiber, from another mod's fiber,
/// or for a negative or non-finite `ms`.
pub(super) extern "C" fn wait(ctx: usize, ms: f64) -> bool {
    let active = ACTIVE.get();
    if active.is_null() {
        return false;
    }
    // SAFETY: `active` is valid for the running fiber turn on this thread.
    if unsafe { (*active).ctx } != ctx || !ms.is_finite() || ms < 0.0 {
        return false;
    }
    // SAFETY: raw field accesses keep no reference alive across `switch_context`.
    unsafe {
        (*active).wait_secs = ms / MS_PER_SEC;
        let sched_rsp = (*active).sched_rsp;
        switch_context(&raw mut (*active).fiber_rsp, sched_rsp);
    }
    true
}

pub(super) fn leave_if_ending() {
    let active = ACTIVE.get();
    if active.is_null() || !pengvin_win32::psm::ending() {
        return;
    }
    unsafe {
        let Some(since) = (*active).ending_since else {
            (*active).ending_since = Some(Instant::now());
            return;
        };
        if since.elapsed() < TURN_WHILE_ENDING {
            return;
        }
        tracing::warn!("mods: a fiber still ran while the title closed, and was stopped");
        (*active).wait_secs = f64::INFINITY;
        let sched_rsp = (*active).sched_rsp;
        switch_context(&raw mut (*active).fiber_rsp, sched_rsp);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Handle {
    id: u32,
    generation: u32,
}

impl Handle {
    fn to_u64(self) -> u64 {
        (u64::from(self.generation) << 32) | u64::from(self.id)
    }

    fn from_u64(raw: u64) -> Self {
        Self {
            id: raw as u32,
            generation: (raw >> 32) as u32,
        }
    }
}

struct Fiber {
    stack: Stack,
    rsp: usize,
    remaining: f64,
}

enum SlotState {
    Suspended(Box<Fiber>),
    Running { cancelled: bool },
}

struct Slot {
    generation: u32,
    owner: usize,
    state: Option<SlotState>,
}

#[derive(Default)]
struct State {
    slots: Vec<Slot>,
    order: Vec<Handle>,
    closed: bool,
}

impl State {
    fn insert(&mut self, owner: usize, fiber: Box<Fiber>) -> Handle {
        let idx = self
            .slots
            .iter()
            .position(|s| s.state.is_none())
            .unwrap_or(self.slots.len());
        if idx == self.slots.len() {
            self.slots.push(Slot {
                generation: 0,
                owner: 0,
                state: None,
            });
        }
        let slot = &mut self.slots[idx];
        slot.generation = slot.generation.wrapping_add(1).max(1);
        slot.owner = owner;
        slot.state = Some(SlotState::Suspended(fiber));
        let handle = Handle {
            id: idx as u32 + 1,
            generation: slot.generation,
        };
        self.order.push(handle);
        handle
    }

    fn slot_mut(&mut self, h: Handle) -> Option<&mut Slot> {
        self.slots
            .get_mut(h.id.checked_sub(1)? as usize)
            .filter(|s| s.generation == h.generation)
    }

    /// Drops a suspended fiber, or marks a running one to be reclaimed at its next yield. False
    /// when there was nothing left to cancel.
    fn cancel(&mut self, h: Handle) -> (bool, Option<Box<Fiber>>) {
        let Some(slot) = self.slot_mut(h) else {
            return (false, None);
        };
        let taken = match slot.state.take() {
            None => return (false, None),
            Some(SlotState::Running { cancelled }) => {
                slot.state = Some(SlotState::Running { cancelled: true });
                if cancelled {
                    return (false, None);
                }
                None
            }
            Some(SlotState::Suspended(fiber)) => Some(fiber),
        };
        self.order.retain(|&o| o != h);
        (true, taken)
    }
}

/// Fibers of every mod in one runtime, owned by the `ctx` that spawned them.
#[derive(Default)]
pub(super) struct Scheduler {
    state: Mutex<State>,
}

impl Scheduler {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn register(&self, owner: usize, entry: FiberFn, user: usize) -> Option<Handle> {
        if self.lock().closed {
            return None;
        }
        let (stack, rsp) = Stack::new(entry, user)?;
        let fiber = Box::new(Fiber {
            stack,
            rsp,
            remaining: 0.0,
        });
        let mut state = self.lock();
        if state.closed {
            drop(state);
            return None;
        }
        Some(state.insert(owner, fiber))
    }

    /// False when `handle` is unknown, finished, already cancelled, or not `owner`'s.
    fn unregister(&self, owner: usize, handle: Handle) -> bool {
        let (cancelled, dropped) = {
            let mut state = self.lock();
            if state.slot_mut(handle).is_none_or(|s| s.owner != owner) {
                return false;
            }
            state.cancel(handle)
        };
        drop(dropped);
        cancelled
    }

    /// Cancels every fiber `owner` spawned.
    pub(super) fn cancel_owner(&self, owner: usize) {
        let dropped: Vec<Box<Fiber>> = {
            let mut state = self.lock();
            let mine: Vec<Handle> = state
                .order
                .iter()
                .copied()
                .filter(|&h| state.slots[h.id as usize - 1].owner == owner)
                .collect();
            mine.into_iter().filter_map(|h| state.cancel(h).1).collect()
        };
        drop(dropped);
    }

    /// Resumes every fiber whose wait has run out. Call on the script thread, once per tick.
    pub(super) fn tick(&self, dt: f64) {
        if !ACTIVE.get().is_null() {
            return;
        }
        let step = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let ready: Vec<Handle> = {
            let mut state = self.lock();
            if state.closed {
                return;
            }
            let order = state.order.clone();
            let mut ready = Vec::with_capacity(order.len());
            for handle in order {
                if let Some(Slot {
                    state: Some(SlotState::Suspended(fiber)),
                    ..
                }) = state.slot_mut(handle)
                {
                    fiber.remaining = (fiber.remaining - step).max(0.0);
                    if fiber.remaining <= READY_EPSILON {
                        fiber.remaining = 0.0;
                        ready.push(handle);
                    }
                }
            }
            ready
        };

        for handle in ready {
            let (mut fiber, owner) = {
                let mut state = self.lock();
                if state.closed {
                    break;
                }
                let Some(slot) = state.slot_mut(handle) else {
                    continue;
                };
                let Some(SlotState::Suspended(fiber)) = slot.state.take() else {
                    continue;
                };
                slot.state = Some(SlotState::Running { cancelled: false });
                (fiber, slot.owner)
            };

            let mut call = ActiveCall {
                ctx: owner,
                sched_rsp: 0,
                fiber_rsp: 0,
                wait_secs: 0.0,
                finished: false,
                ending_since: None,
            };
            struct ActiveGuard {
                prev_active: *mut ActiveCall,
                prev_teb_stack: Option<(usize, usize)>,
            }
            impl Drop for ActiveGuard {
                fn drop(&mut self) {
                    if let Some((low, high)) = self.prev_teb_stack {
                        // SAFETY: restores this thread's own stack bounds after the fiber yields.
                        let _ = unsafe { pengvin_loader::teb_peb::swap_teb_stack(low, high) };
                    }
                    ACTIVE.set(self.prev_active);
                }
            }
            let (low, high) = fiber.stack.usable_bounds();
            // SAFETY: `[low, high)` is the fiber's usable stack while it is switched in.
            let prev_teb_stack = unsafe { pengvin_loader::teb_peb::swap_teb_stack(low, high) };
            let guard = ActiveGuard {
                prev_active: ACTIVE.replace(std::ptr::from_mut(&mut call)),
                prev_teb_stack,
            };
            // SAFETY: `fiber.rsp` is a suspended context on `fiber.stack`; `call.sched_rsp`
            // receives this thread's scheduler context.
            unsafe { switch_context(&raw mut call.sched_rsp, fiber.rsp) };
            drop(guard);

            let reclaim = {
                let mut state = self.lock();
                let cancelled = state.closed
                    || state.slot_mut(handle).is_none_or(|slot| {
                        matches!(
                            slot.state,
                            Some(SlotState::Running { cancelled: true }) | None
                        )
                    });
                if call.finished || cancelled {
                    if let Some(slot) = state.slot_mut(handle) {
                        slot.state = None;
                    }
                    state.order.retain(|&h| h != handle);
                    Some(fiber)
                } else {
                    fiber.rsp = call.fiber_rsp;
                    fiber.remaining = if call.wait_secs <= READY_EPSILON {
                        0.0
                    } else {
                        call.wait_secs
                    };
                    if let Some(slot) = state.slot_mut(handle) {
                        slot.state = Some(SlotState::Suspended(fiber));
                    }
                    None
                }
            };
            drop(reclaim);
        }
    }

    /// Drops every fiber and refuses new ones.
    pub(super) fn shutdown(&self) {
        let mut dropped = Vec::new();
        {
            let mut state = self.lock();
            state.closed = true;
            state.order.clear();
            for slot in &mut state.slots {
                match slot.state.take() {
                    Some(SlotState::Suspended(fiber)) => dropped.push(fiber),
                    Some(SlotState::Running { .. }) => {
                        slot.state = Some(SlotState::Running { cancelled: true });
                    }
                    None => {}
                }
            }
        }
        drop(dropped);
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn(
        s: &Scheduler,
        owner: usize,
        entry: unsafe extern "C" fn(usize),
        user: usize,
    ) -> Handle {
        s.register(owner, entry, user).expect("fiber spawned")
    }

    #[repr(C)]
    struct RegReport {
        entry_mod16: u64,
        waited: u32,
        mismatch_mask: u32,
    }

    #[unsafe(naked)]
    unsafe extern "C" fn probe_callee_saved(_user: usize) {
        std::arch::naked_asm!(
            "mov rax, rsp",
            "and rax, 15",
            "mov [rdi], rax",
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 24",
            "mov [rsp + 16], rdi",
            "xorps xmm0, xmm0",
            "movaps [rsp], xmm0",
            "mov rbx, 0x1111222233334444",
            "mov rbp, 0x2222333344445555",
            "mov r12, 0x3333444455556666",
            "mov r13, 0x4444555566667777",
            "mov r14, 0x5555666677778888",
            "mov r15, 0x6666777788889999",
            "mov rdi, 1",
            "xorpd xmm0, xmm0",
            "call {wait}",
            "movaps [rsp], xmm0",
            "mov rdx, [rsp + 16]",
            "movzx eax, al",
            "mov [rdx + 8], eax",
            "xor ecx, ecx",
            "mov rax, 0x1111222233334444",
            "cmp rbx, rax",
            "setne al",
            "movzx eax, al",
            "or ecx, eax",
            "mov rax, 0x2222333344445555",
            "cmp rbp, rax",
            "setne al",
            "movzx eax, al",
            "shl eax, 1",
            "or ecx, eax",
            "mov rax, 0x3333444455556666",
            "cmp r12, rax",
            "setne al",
            "movzx eax, al",
            "shl eax, 2",
            "or ecx, eax",
            "mov rax, 0x4444555566667777",
            "cmp r13, rax",
            "setne al",
            "movzx eax, al",
            "shl eax, 3",
            "or ecx, eax",
            "mov rax, 0x5555666677778888",
            "cmp r14, rax",
            "setne al",
            "movzx eax, al",
            "shl eax, 4",
            "or ecx, eax",
            "mov rax, 0x6666777788889999",
            "cmp r15, rax",
            "setne al",
            "movzx eax, al",
            "shl eax, 5",
            "or ecx, eax",
            "mov [rdx + 12], ecx",
            "add rsp, 24",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            "ret",
            wait = sym wait,
        )
    }

    #[unsafe(naked)]
    unsafe extern "C" fn clobber_callee_saved(_user: usize) {
        std::arch::naked_asm!(
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 8",
            "mov rbx, -1",
            "mov rbp, -2",
            "mov r12, -3",
            "mov r13, -4",
            "mov r14, -5",
            "mov r15, -6",
            "mov rdi, 1",
            "xorpd xmm0, xmm0",
            "call {wait}",
            "add rsp, 8",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            "ret",
            wait = sym wait,
        )
    }

    #[test]
    fn context_switch_preserves_callee_saved_registers_and_sse_alignment() {
        let s = Scheduler::default();
        let mut report = RegReport {
            entry_mod16: u64::MAX,
            waited: 0,
            mismatch_mask: u32::MAX,
        };
        spawn(
            &s,
            1,
            probe_callee_saved,
            std::ptr::from_mut(&mut report) as usize,
        );
        spawn(&s, 1, clobber_callee_saved, 0);

        s.tick(0.016);
        assert_eq!(report.entry_mod16, 8);
        s.tick(0.016);
        assert_eq!(report.waited, 1);
        assert_eq!(report.mismatch_mask, 0);
    }

    #[test]
    fn fiber_stack_holds_deep_frames_across_a_yield() {
        unsafe extern "C" fn deep(user: usize) {
            let mut buf = [0_u8; 320 * 1024];
            buf[0] = 0x5A;
            buf[buf.len() / 2] = 0xA5;
            buf[buf.len() - 1] = 0x3C;
            let buf = std::hint::black_box(&mut buf);
            assert!(wait(1, 0.0));
            let sum =
                u32::from(buf[0]) + u32::from(buf[buf.len() / 2]) + u32::from(buf[buf.len() - 1]);
            // SAFETY: `out` outlives the ticks.
            unsafe { *(user as *mut u32) = sum };
        }

        let s = Scheduler::default();
        let mut sum = 0_u32;
        spawn(&s, 1, deep, std::ptr::from_mut(&mut sum) as usize);
        s.tick(0.016);
        assert_eq!(sum, 0);
        s.tick(0.016);
        assert_eq!(sum, 0x5A + 0xA5 + 0x3C);
    }
}

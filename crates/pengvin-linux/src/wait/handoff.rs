use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    None,
    Worker,
    Near,
    Driver,
}

const WORKER_TICKS: u32 = 36_864;

static NEAR_WINDOW: AtomicU32 = AtomicU32::new(WORKER_TICKS);
static DRIVER_WINDOW: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static ROLE: Cell<Role> = const { Cell::new(Role::None) };
    static SKIPS: Cell<bool> = const { Cell::new(false) };
    static STALLS: Cell<bool> = const { Cell::new(false) };
}

fn supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & (1 << 29) != 0
    })
}

pub fn enable_worker_handoffs(near: bool) {
    if supported() {
        ROLE.set(if near { Role::Near } else { Role::Worker });
    }
}

pub fn enable_driver_handoffs() {
    if ROLE.get() == Role::None && supported() {
        ROLE.set(Role::Driver);
    }
}

pub fn drives() -> bool {
    ROLE.get() == Role::Driver
}

pub fn set_handoff_windows(near: u32, driver: u32) {
    let set = |window: &AtomicU32, ticks| {
        if window.load(Ordering::Relaxed) != ticks {
            window.store(ticks, Ordering::Relaxed);
        }
    };
    set(&NEAR_WINDOW, near);
    set(&DRIVER_WINDOW, driver);
}

pub fn worker_window() -> u32 {
    match role() {
        role @ (Role::Worker | Role::Near) => window(role),
        _ => 0,
    }
}

pub fn skip_handoff() {
    SKIPS.set(true);
}

static STALL: OnceLock<fn()> = OnceLock::new();

pub(super) const STALL_AFTER: std::time::Duration = std::time::Duration::from_millis(40);

pub fn on_driver_stall(rescue: fn()) {
    let _ = STALL.set(rescue);
}

pub fn watch_driver_stalls() {
    STALLS.set(true);
}

pub(super) fn stall() -> Option<fn()> {
    STALLS.get().then(|| STALL.get().copied()).flatten()
}

pub(super) fn role() -> Role {
    ROLE.get()
}

pub(super) fn left(role: Role) -> u32 {
    if role != Role::None && SKIPS.replace(false) {
        0
    } else {
        window(role)
    }
}

fn window(role: Role) -> u32 {
    match role {
        Role::None => 0,
        Role::Worker => WORKER_TICKS,
        Role::Near => NEAR_WINDOW.load(Ordering::Relaxed),
        Role::Driver => DRIVER_WINDOW.load(Ordering::Relaxed),
    }
}

pub fn changed(word: &AtomicU32, seen: u32, ticks: u32) -> bool {
    let now = || unsafe { std::arch::x86_64::_rdtsc() };
    let start = now();
    loop {
        unsafe {
            std::arch::asm!("monitorx", in("rax") word.as_ptr(), in("ecx") 0, in("edx") 0, options(nostack));
        }
        if word.load(Ordering::Acquire) != seen {
            return true;
        }
        let left = u64::from(ticks).saturating_sub(now().wrapping_sub(start));
        if left == 0 {
            return false;
        }
        unsafe {
            std::arch::asm!(
                "xchg rbx, rdx",
                "mwaitx",
                "xchg rbx, rdx",
                inout("rdx") left => _,
                in("eax") 0,
                in("ecx") 2,
                options(nostack),
            );
        }
    }
}

pub fn watch(word: &AtomicU32, seen: u32, ticks: u32) -> bool {
    word.load(Ordering::Acquire) != seen || (supported() && changed(word, seen, ticks))
}

pub(super) struct Registered<'a>(&'a AtomicU32);

impl<'a> Registered<'a> {
    pub(super) fn new(count: &'a AtomicU32) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self(count)
    }
}

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

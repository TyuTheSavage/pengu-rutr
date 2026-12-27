use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Clone, Copy)]
pub enum HookKind {
    File,
    Screen,
    Audio,
    Upscale,
    Override,
    Phone,
    Overlay,
    Call,
}

#[derive(Clone)]
pub struct Callback<T> {
    owner: Arc<Callbacks>,
    function: T,
    user: usize,
}

impl<T: Copy> Callback<T> {
    pub fn dispatch<R: Default>(&self, call: impl FnOnce(T, usize) -> R) -> R {
        let Some(_call) = self.owner.enter() else {
            return R::default();
        };
        call(self.function, self.user)
    }

    pub fn belongs_to(&self, owner: &Callbacks) -> bool {
        std::ptr::eq(self.owner.as_ref(), owner)
    }

    pub fn same_owner(&self, other: &Self) -> bool {
        self.belongs_to(&other.owner)
    }

    pub fn active(&self) -> bool {
        self.owner.active()
    }
}

impl<T> From<(T, usize)> for Callback<T> {
    fn from((function, user): (T, usize)) -> Self {
        Self {
            owner: Arc::default(),
            function,
            user,
        }
    }
}

#[derive(Default)]
struct State {
    handles: [Vec<u64>; 8],
    running: usize,
}

#[derive(Default)]
pub struct Callbacks {
    phase: AtomicU8,
    state: Mutex<State>,
    drained: Condvar,
}

pub struct Call<'a>(&'a Callbacks);

const ACTIVE: u8 = 0;
const PENDING: u8 = 1;
const CLOSED: u8 = 2;
const RETIRED: u8 = 3;

impl Callbacks {
    pub fn pending() -> Arc<Self> {
        Arc::new(Self {
            phase: AtomicU8::new(PENDING),
            ..Self::default()
        })
    }

    pub fn publish(&self) {
        let _ = self
            .phase
            .compare_exchange(PENDING, ACTIVE, Ordering::Release, Ordering::Relaxed);
    }

    pub fn active(&self) -> bool {
        self.phase.load(Ordering::Acquire) == ACTIVE
    }

    pub fn closed(&self) -> bool {
        self.phase.load(Ordering::Acquire) >= CLOSED
    }

    pub fn retired(&self) -> bool {
        self.phase.load(Ordering::Acquire) == RETIRED
    }

    pub fn retire(&self) {
        self.phase.store(RETIRED, Ordering::Release);
    }

    pub fn install<R: Default>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.closed() { R::default() } else { f() }
    }

    pub fn stop(&self) -> bool {
        let _guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.phase.fetch_max(CLOSED, Ordering::AcqRel) < CLOSED
    }

    pub fn bind<T>(self: &Arc<Self>, function: T, user: usize) -> Callback<T> {
        Callback {
            owner: self.clone(),
            function,
            user,
        }
    }

    pub fn owns(&self, channel: HookKind, handle: u64) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !self.closed() && state.handles[channel as usize].contains(&handle)
    }

    pub fn register(&self, channel: HookKind, install: impl FnOnce() -> u64) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.closed() {
            return 0;
        }
        let handle = install();
        if handle != 0 {
            state.handles[channel as usize].push(handle);
        }
        handle
    }

    pub fn remove(&self, channel: HookKind, handle: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let handles = &mut state.handles[channel as usize];
        let Some(index) = handles.iter().position(|&h| h == handle) else {
            return false;
        };
        handles.swap_remove(index);
        true
    }

    pub fn enter(&self) -> Option<Call<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.active() {
            return None;
        }
        state.running += 1;
        Some(Call(self))
    }

    pub fn close(&self, channel: HookKind) -> Vec<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.phase.fetch_max(CLOSED, Ordering::Release);
        let mut state = self
            .drained
            .wait_while(state, |s| s.running != 0)
            .unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut state.handles[channel as usize])
    }
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.running -= 1;
        if self.0.closed() && state.running == 0 {
            self.0.drained.notify_all();
        }
    }
}

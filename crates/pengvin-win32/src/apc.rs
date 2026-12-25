#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use pengvin_probe::{Mutex, MutexGuard};

use pengvin_linux::clock::Deadline;
use pengvin_linux::futex::{self, Woke};

use crate::sync::HANDLE;
use crate::winerror::{ERROR_GEN_FAILURE, ERROR_INVALID_HANDLE};
use crate::{guard, locked, require};

pub type PAPCFUNC = Option<unsafe extern "win64" fn(usize)>;
/// Called with the caller's context, the status block's address and 0.
pub type IoApcRoutine = Option<unsafe extern "win64" fn(usize, usize, usize)>;

enum Apc {
    User(PAPCFUNC, usize),
    Io {
        routine: IoApcRoutine,
        context: usize,
        status: usize,
    },
    Timer(crate::sync::TimerApc),
}

pub(crate) struct ApcQueue {
    pub(crate) seq: AtomicU32,
    queue: Mutex<VecDeque<Apc>>,
}

/// An alertable wait's alert: ready while APCs are queued, never taken by the wait (they run
/// after it ends), its word `seq`.
impl pengvin_linux::wait::Waitable for ApcQueue {
    fn word(&self) -> &AtomicU32 {
        &self.seq
    }

    fn take(&self) -> pengvin_linux::wait::Taken {
        if self.is_pending() { pengvin_linux::wait::Taken::Yes } else { pengvin_linux::wait::Taken::No }
    }

    fn ready(&self) -> bool {
        self.is_pending()
    }
}

impl ApcQueue {
    pub(crate) const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            queue: Mutex::new(VecDeque::new()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<Apc>> {
        locked(&self.queue)
    }

    pub(crate) fn is_pending(&self) -> bool {
        !self.lock().is_empty()
    }

    fn push(&self, apc: Apc) {
        self.lock().push_back(apc);
        self.seq.fetch_add(1, Ordering::SeqCst);
        // Only the owning thread sleeps on `seq`.
        futex::wake(&self.seq, 1);
    }

    pub(crate) fn deliver(&self) -> bool {
        let mut ran = false;
        loop {
            let next = self.lock().pop_front();
            let Some(apc) = next else {
                return ran;
            };
            ran |= match apc {
                Apc::User(Some(func), data) => {
                    // SAFETY: the caller of `QueueUserAPC` promised a callable
                    // `PAPCFUNC`; it runs on the thread it was queued to, inside
                    // that thread's alertable wait, as on Windows.
                    unsafe { func(data) };
                    true
                }
                Apc::Io {
                    routine: Some(routine),
                    context,
                    status,
                } => {
                    // SAFETY: as above, promised by the caller of the file call.
                    unsafe { routine(context, status, 0) };
                    true
                }
                Apc::User(None, _) | Apc::Io { routine: None, .. } => true,
                Apc::Timer(timer) => timer.run(),
            };
        }
    }
}

/// Sleeps until `until` or an APC queued to this thread; whether one ran.
pub(crate) fn alertable_sleep(until: Deadline) -> bool {
    let me = crate::thread::current_thread_object();
    let apc = &me.apc;
    loop {
        let seq = apc.seq.load(Ordering::SeqCst);
        if apc.deliver() {
            return true;
        }
        if futex::wait(&apc.seq, seq, until) == Woke::TimedOut {
            return apc.deliver();
        }
    }
}

pub(crate) fn deliver_current() -> bool {
    crate::thread::current_thread_object().apc.deliver()
}

pub extern "win64" fn QueueUserAPC(pfnAPC: PAPCFUNC, hThread: HANDLE, dwData: usize) -> u32 {
    guard(0, || {
        let thread = crate::thread::resolve_thread_obj(hThread).ok_or(ERROR_INVALID_HANDLE)?;
        require(!thread.exited(), ERROR_GEN_FAILURE)?;
        queue(&thread, Apc::User(pfnAPC, dwData));
        Ok(1)
    })
}

/// A thread that ends while this queues runs nothing more.
fn queue(thread: &crate::thread::ThreadObj, apc: Apc) {
    thread.apc.push(apc);
    if thread.exited() {
        thread.apc.lock().clear();
    }
}

/// Queues a file call's completion routine to the calling thread.
pub(crate) fn queue_io(routine: IoApcRoutine, context: usize, status: usize) {
    queue(
        &crate::thread::current_thread_object(),
        Apc::Io {
            routine,
            context,
            status,
        },
    );
}

pub(crate) fn queue_timer(thread: &crate::thread::ThreadObj, timer: crate::sync::TimerApc) {
    queue(thread, Apc::Timer(timer));
}

/// Takes what `timer` queued out of `thread`'s queue.
pub(crate) fn remove_timer(
    thread: &crate::thread::ThreadObj,
    timer: *const crate::sync::WaitableTimer,
) {
    let others = |apc: &Apc| !matches!(apc, Apc::Timer(queued) if queued.is_of(timer));
    thread.apc.lock().retain(others);
}

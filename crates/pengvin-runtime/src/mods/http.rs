//! The `http` table (ABI v1.6): HTTPS GETs for a mod whose `mod.toml` says `network = true`,
//! made outside the title's network by [`super::host_net`]'s helper with curl.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

use pengvin_linux::host_fetch::{self, Answer, Get};
use pengvin_linux::host_sockets::HostSockets;
use pengvin_mod::net::{HTTP_MOST_BODY, HTTP_MOST_TIMEOUT_MS, HTTP_MOST_WAITING, HttpAnswer, HttpDoneFn, HttpGet};

use super::callbacks::Callback;

const _: () = assert!(HTTP_MOST_BODY == host_fetch::MOST_BODY && HTTP_MOST_TIMEOUT_MS == host_fetch::MOST_TIMEOUT_MS);

/// Handles of every mod's GETs, so one mod's handle never names another's.
static NEXT: AtomicI64 = AtomicI64::new(1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Waiting,
    /// `done` runs on this thread.
    Calling(ThreadId),
    Over,
}

/// One GET the helper is making.
struct Live {
    /// The title's end: shutting it cancels the GET.
    socket: OwnedFd,
    phase: Mutex<Phase>,
    changed: Condvar,
}

#[derive(Default)]
struct Gets {
    /// Every GET whose `done` may still run: it leaves once `done` returned or never will.
    live: HashMap<i64, Arc<Live>>,
    /// The mod is closing: no new GET.
    closed: bool,
}

type Table = Arc<Mutex<Gets>>;

/// A mod's GETs, cancelled when it closes.
pub(super) struct Requests {
    /// Its `mod.toml` says `network = true`.
    allowed: bool,
    live: Table,
}

impl Requests {
    pub(super) fn new(allowed: bool) -> Self {
        Self { allowed, live: Table::default() }
    }

    fn gets(&self) -> std::sync::MutexGuard<'_, Gets> {
        self.live.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts `get`, answered to `done` on a thread of its own: its handle, or `-errno`.
    fn start(&self, helper: Option<&HostSockets>, get: Result<Get, i32>, done: Callback<HttpDoneFn>) -> i64 {
        if !self.allowed {
            return -i64::from(libc::EACCES);
        }
        let get = match get {
            Ok(get) => get,
            Err(errno) => return -i64::from(errno),
        };
        let Some(helper) = helper else {
            return -i64::from(libc::ENOSYS);
        };
        let mut gets = self.gets();
        if gets.closed {
            return -i64::from(libc::ECANCELED);
        }
        if gets.live.len() >= HTTP_MOST_WAITING as usize {
            return -i64::from(libc::EAGAIN);
        }
        let socket = match helper.get(&get) {
            Ok(socket) => socket,
            Err(e) => return -i64::from(e.raw_os_error().unwrap_or(libc::EIO)),
        };
        let handle = NEXT.fetch_add(1, Ordering::Relaxed);
        let request = Arc::new(Live { socket, phase: Mutex::new(Phase::Waiting), changed: Condvar::new() });
        gets.live.insert(handle, request.clone());
        let table = self.live.clone();
        let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin mod http", 0, move || {
            answer(&request, handle, &done);
            // Only now: until `done` has returned, a cancel from any thread must find it to wait.
            table.lock().unwrap_or_else(|e| e.into_inner()).live.remove(&handle);
        });
        if let Err(e) = spawned {
            gets.live.remove(&handle);
            return -i64::from(e.raw_os_error().unwrap_or(libc::EAGAIN));
        }
        handle
    }

    /// Cancels `handle`: once this returns its `done` is not called, and is not running unless on
    /// this very thread.
    fn cancel(&self, handle: i64) {
        let mut gets = self.gets();
        let Some(request) = gets.live.get(&handle).cloned() else {
            return;
        };
        let mut phase = request.phase.lock().unwrap_or_else(|e| e.into_inner());
        match *phase {
            Phase::Waiting => {
                *phase = Phase::Over;
                // `done` will never run: the slot frees at once.
                gets.live.remove(&handle);
                // SAFETY: a plain call on a socket `request` owns.
                unsafe { libc::shutdown(request.socket.as_raw_fd(), libc::SHUT_RDWR) };
            }
            Phase::Calling(on) if on != std::thread::current().id() => {
                drop(gets);
                drop(request.changed.wait_while(phase, |p| matches!(p, Phase::Calling(_))));
            }
            Phase::Calling(_) | Phase::Over => {}
        }
    }

    /// Refuses new GETs, then cancels every one the mod still has.
    pub(super) fn close(&self) {
        let handles: Vec<i64> = {
            let mut gets = self.gets();
            gets.closed = true;
            gets.live.keys().copied().collect()
        };
        for handle in handles {
            self.cancel(handle);
        }
    }
}

/// Waits for `request`'s answer and gives it to `done`, unless it was cancelled first.
fn answer(request: &Live, handle: i64, done: &Callback<HttpDoneFn>) {
    let made = host_fetch::receive_answer(request.socket.as_raw_fd());
    {
        let mut phase = request.phase.lock().unwrap_or_else(|e| e.into_inner());
        if *phase != Phase::Waiting {
            return;
        }
        *phase = Phase::Calling(std::thread::current().id());
    }
    // The helper went away without answering.
    let made = made.unwrap_or(Answer { error: libc::EIO, status: 0, flags: 0, body: Vec::new() });
    let lent = HttpAnswer {
        error: -made.error,
        status: made.status,
        flags: made.flags,
        reserved: 0,
        body: made.body.as_ptr(),
        len: made.body.len() as u64,
    };
    // SAFETY: the mod gave `done` for this; `lent` and its body live for the call.
    done.dispatch(|done, user| unsafe { done(user, handle, &lent) });
    *request.phase.lock().unwrap_or_else(|e| e.into_inner()) = Phase::Over;
    request.changed.notify_all();
}

/// The GET `request` asks for, or the errno refusing it, and its `done`.
///
/// # Safety
/// `request` is null or a readable `HttpGet` whose strings are readable for the call.
unsafe fn read_request(request: *const HttpGet) -> Result<(Get, HttpDoneFn, usize), i32> {
    if request.is_null() || !request.is_aligned() {
        return Err(libc::EINVAL);
    }
    // SAFETY: checked non-null and aligned; the mod lends at least `size`.
    let size = unsafe { (&raw const (*request).size).read() };
    if (size as usize) < size_of::<HttpGet>() {
        return Err(libc::EINVAL);
    }
    // SAFETY: as above, and `size` covers the whole struct.
    let r = unsafe { request.read() };
    let (Some(done), 0) = (r.done, r.reserved) else {
        return Err(libc::EINVAL);
    };
    // SAFETY: the mod lends its strings for the call.
    let (url, headers) = unsafe { (r.url.text(host_fetch::MOST_URL), r.headers.text(host_fetch::MOST_HEADERS)) };
    let (Some(url), Some(headers)) = (url, headers) else {
        return Err(libc::EINVAL);
    };
    let get = Get::new(url, headers, r.timeout_ms, r.connect_timeout_ms, r.body_cap).ok_or(libc::EINVAL)?;
    Ok((get, done, r.user))
}

pub(super) unsafe extern "C" fn get_ffi(ctx: usize, request: *const HttpGet) -> i64 {
    // SAFETY: `ctx` is the mod's own context, as the host gave it.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return -i64::from(libc::EINVAL);
    };
    // SAFETY: the mod lends `request` for the call.
    let (get, done) = match unsafe { read_request(request) } {
        Ok((get, done, user)) => (Ok(get), c.calls.bind(done, user)),
        Err(errno) => (Err(errno), c.calls.bind(refused as HttpDoneFn, 0)),
    };
    c.http.start(super::host_net::helper(), get, done)
}

/// Never called: stands in for a refused request's `done`.
unsafe extern "C" fn refused(_: usize, _: i64, _: *const HttpAnswer) {}

pub(super) unsafe extern "C" fn cancel_ffi(ctx: usize, handle: i64) {
    // SAFETY: `ctx` is the mod's own context, as the host gave it.
    if let Some(c) = unsafe { super::mod_ctx(ctx) } {
        c.http.cancel(handle);
    }
}

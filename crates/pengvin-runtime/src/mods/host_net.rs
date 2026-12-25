//! The host network table (ABI v1.6): listeners on the machine's own loopback, made by
//! [`pengvin_linux::host_sockets`]'s helper, which [`start`] starts before the title cuts its
//! network, and only when a mod to load says `network = true` in its `mod.toml`.

use std::os::fd::{AsRawFd, IntoRawFd, RawFd};
use std::sync::{Mutex, OnceLock};

use pengvin_linux::host_sockets::HostSockets;

static HELPER: OnceLock<Option<HostSockets>> = OnceLock::new();

/// Starts the helper. Once; a helper that cannot start leaves listening answering `-ENOSYS`.
pub(super) fn start() {
    HELPER.get_or_init(|| match HostSockets::start() {
        Ok(helper) => Some(helper),
        Err(why) => {
            tracing::warn!("mods: no listeners on the machine's loopback for mods: {why}");
            None
        }
    });
}

pub(super) fn helper() -> Option<&'static HostSockets> {
    HELPER.get()?.as_ref()
}

/// A mod's listeners, closed when it closes.
pub(super) struct Listeners {
    /// Its `mod.toml` says `network = true`.
    allowed: bool,
    /// Each descriptor given with the socket it was, so one the mod closed and whose number came
    /// back for something else is left alone.
    open: Mutex<Vec<(RawFd, Identity)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    dev: u64,
    ino: u64,
}

fn identity(fd: RawFd) -> Option<Identity> {
    // SAFETY: zeroed `stat` is valid; `fstat` fills it.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fstat` only reads the descriptor table.
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some(Identity { dev: st.st_dev, ino: st.st_ino })
}

impl Listeners {
    pub(super) fn new(allowed: bool) -> Self {
        Self { allowed, open: Mutex::new(Vec::new()) }
    }

    /// The descriptor of a listener on the machine's 127.0.0.1:`port`, or `-errno`.
    fn listen(&self, helper: Option<&HostSockets>, port: u16, backlog: u32, out_port: *mut u16) -> i32 {
        if backlog > i32::MAX as u32 || !out_port.is_aligned() {
            return -libc::EINVAL;
        }
        if !self.allowed {
            return -libc::EACCES;
        }
        let Some(helper) = helper else {
            return -libc::ENOSYS;
        };
        let (fd, bound) = match helper.listen(port, backlog) {
            Ok(made) => made,
            Err(e) => return -e.raw_os_error().unwrap_or(libc::EIO),
        };
        let Some(id) = identity(fd.as_raw_fd()) else {
            return -libc::EIO;
        };
        let raw = fd.into_raw_fd();
        self.open.lock().unwrap_or_else(|e| e.into_inner()).push((raw, id));
        if !out_port.is_null() {
            // SAFETY: the mod lends an aligned `u16` for the call.
            unsafe { out_port.write(bound) };
        }
        raw
    }

    /// Closes every listener the mod still holds.
    pub(super) fn close(&self) {
        let open = std::mem::take(&mut *self.open.lock().unwrap_or_else(|e| e.into_inner()));
        for (fd, id) in open {
            if identity(fd) == Some(id) {
                // SAFETY: the descriptor is still the socket PengVIn gave the mod.
                unsafe { libc::close(fd) };
            }
        }
    }
}

pub(super) unsafe extern "C" fn listen_host_loopback_ffi(
    ctx: usize,
    port: u16,
    backlog: u32,
    out_port: *mut u16,
) -> i32 {
    // SAFETY: `ctx` is the mod's own context, as the host gave it.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return -libc::EINVAL;
    };
    c.host_net.listen(helper(), port, backlog, out_port)
}

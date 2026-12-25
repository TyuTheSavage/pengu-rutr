//! Cross-mod bridge for native PengVIn ABI v1 `.so` mods that plug into the VISE host (`libvise.so`
//! on the `mods` branch).
//!
//! Uses PengVIn's `host.events()` bus during `register()` so registration works regardless of
//! whether `vise` or the child mod initialized first (and `mod.toml` declares `requires = ["vise"]`).
//! Because `ViseClient::attach` emits immediately and re-emits on every `vise:ready`, the VISE host
//! treats duplicate registration events idempotently.

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};

use pengvin_mod::events::{EVENT_EXCLUDE_SELF, Events};
use pengvin_mod::{Host, LogLevel, NativeMod, Utf8};

pub const TOPIC_READY: &str = "vise:ready";
pub const TOPIC_REGISTER_PLUGIN: &str = "vise:register_plugin";
pub const TOPIC_REGISTER_SCRIPTS: &str = "vise:register_scripts";
pub const TOPIC_REGISTER_VFS: &str = "vise:register_vfs";

/// Function pointer type matching `vise_plugin_entry_fn` in `sdk/include/vise.h`.
pub type ViseInitFn = unsafe extern "C" fn(*const c_void, *mut c_void) -> i32;
/// Function pointer type matching `vise_plugin_shutdown_fn` in `sdk/include/vise.h`.
pub type ViseShutdownFn = unsafe extern "C" fn(*const c_void);

/// Registration descriptor for a native `.so` mod attaching to the VISE host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViseRegistration {
    pub name: String,
    pub mod_dir: String,
    pub init_fn: usize,
    pub shutdown_fn: usize,
    pub scripts_dir: Option<String>,
    pub vfs_dir: Option<String>,
}

struct ClientInner {
    events: Events,
    reg: ViseRegistration,
}

impl ClientInner {
    fn emit_registrations(&self) {
        if self.reg.init_fn != 0 {
            let payload = serde_json::json!({
                "name": self.reg.name,
                "dir": self.reg.mod_dir,
                "init": format!("{:#x}", self.reg.init_fn),
                "shutdown": format!("{:#x}", self.reg.shutdown_fn),
            })
            .to_string();
            let _ = self
                .events
                .emit(TOPIC_REGISTER_PLUGIN, &payload, EVENT_EXCLUDE_SELF);
        }
        if let Some(scripts) = &self.reg.scripts_dir {
            let payload = serde_json::json!({
                "name": self.reg.name,
                "dir": scripts,
            })
            .to_string();
            let _ = self
                .events
                .emit(TOPIC_REGISTER_SCRIPTS, &payload, EVENT_EXCLUDE_SELF);
        }
        if let Some(vfs) = &self.reg.vfs_dir {
            let payload = serde_json::json!({
                "name": self.reg.name,
                "dir": vfs,
            })
            .to_string();
            let _ = self
                .events
                .emit(TOPIC_REGISTER_VFS, &payload, EVENT_EXCLUDE_SELF);
        }
    }
}

/// Active subscription handle kept alive until [`ViseClient::detach`] or [`Drop`].
///
/// The callback state lives behind a heap-allocated [`Arc`], so moving `ViseClient` (or a struct
/// containing it) after [`ViseClient::attach`] keeps the callback pointer valid, and [`Drop`]
/// always unsubscribes before the allocation is freed.
pub struct ViseClient {
    inner: Arc<ClientInner>,
    ready_sub: Mutex<Option<u64>>,
}

impl ViseClient {
    pub fn new(host: Host, reg: ViseRegistration) -> Self {
        Self::from_events(host.events(), reg)
    }

    pub fn from_events(events: Events, reg: ViseRegistration) -> Self {
        Self {
            inner: Arc::new(ClientInner { events, reg }),
            ready_sub: Mutex::new(None),
        }
    }

    pub fn registration(&self) -> &ViseRegistration {
        &self.inner.reg
    }

    /// Registers with `libvise.so` immediately and subscribes (once) to re-emit whenever
    /// `vise:ready` fires.
    ///
    /// When both `vise` and the child mod are loaded during startup, VISE receives the initial
    /// registration and a re-emission on `vise:ready`; the VISE host deduplicates registrations
    /// idempotently by `(name, dir)` / entry pointer. Calling `attach` more than once re-emits
    /// registrations without leaking a duplicate subscription handle.
    pub fn attach(&self) {
        {
            let mut slot = self.ready_sub.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                let user = Arc::as_ptr(&self.inner) as usize;
                if let Some(handle) = self
                    .inner
                    .events
                    .subscribe(TOPIC_READY, on_vise_ready, user)
                {
                    *slot = Some(handle);
                }
            }
        }
        self.emit_registrations();
    }

    pub fn emit_registrations(&self) {
        self.inner.emit_registrations();
    }

    pub fn detach(&self) {
        let handle = self
            .ready_sub
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = self.inner.events.unsubscribe(handle);
        }
    }
}

impl Drop for ViseClient {
    fn drop(&mut self) {
        self.detach();
    }
}

unsafe extern "C" fn on_vise_ready(user: usize, _name: Utf8, _payload: Utf8) {
    if user == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user` is `Arc::as_ptr(&self.inner)` for a live `ViseClient`. The `Arc` keeps
        // `ClientInner` at a stable heap address across moves of `ViseClient`, and `Drop` calls
        // `detach()` to unsubscribe before `self.inner` is dropped.
        let inner = unsafe { &*(user as *const ClientInner) };
        inner.emit_registrations();
    }));
}

fn resolve_subdir_in(base: &str, subdir: &str) -> Option<String> {
    if base.is_empty() {
        return None;
    }
    let candidate = Path::new(base).join(subdir);
    candidate
        .is_dir()
        .then(|| candidate.to_string_lossy().into_owned())
}

/// Resolves an optional subdirectory relative to `host.mod_dir()`, returning its path string if it
/// exists on disk.
pub fn resolve_subdir(host: Host, subdir: &str) -> Option<String> {
    resolve_subdir_in(host.mod_dir(), subdir)
}

/// Ready-to-use `NativeMod` wrapper for any mod combining an optional VISE C/C++/Rust plugin,
/// optional Luau `scripts/` directory, and optional `vfs/` directory.
pub struct ViseBridgeMod {
    host: Host,
    client: ViseClient,
}

impl ViseBridgeMod {
    pub fn build(
        host: Host,
        name: &str,
        init_fn: Option<ViseInitFn>,
        shutdown_fn: Option<ViseShutdownFn>,
        scripts_subdir: Option<&str>,
        vfs_subdir: Option<&str>,
    ) -> Self {
        let scripts_dir = scripts_subdir.and_then(|s| resolve_subdir(host, s));
        let vfs_dir = vfs_subdir.and_then(|s| resolve_subdir(host, s));
        let reg = ViseRegistration {
            name: name.to_owned(),
            mod_dir: host.mod_dir().to_owned(),
            init_fn: init_fn.map_or(0, |f| f as usize),
            shutdown_fn: shutdown_fn.map_or(0, |f| f as usize),
            scripts_dir,
            vfs_dir,
        };
        Self {
            host,
            client: ViseClient::new(host, reg),
        }
    }

    pub fn register_bridge(&self) {
        let reg = self.client.registration();
        self.host.log(
            LogLevel::Info,
            &format!(
                "vise-bridge: registering '{}' (plugin={}, scripts={:?}, vfs={:?})",
                reg.name,
                reg.init_fn != 0,
                reg.scripts_dir,
                reg.vfs_dir,
            ),
        );
        self.client.attach();
    }

    pub fn shutdown_bridge(&self) {
        self.client.detach();
    }
}

/// Convenience trait to avoid boilerplate in simple VISE bridge mods.
pub trait ViseBridgeSpec: Send + Sync + 'static {
    const NAME: &'static str;
    const SCRIPTS_SUBDIR: Option<&'static str> = Some("scripts");
    const VFS_SUBDIR: Option<&'static str> = None;

    fn init_fn() -> Option<ViseInitFn> {
        None
    }

    fn shutdown_fn() -> Option<ViseShutdownFn> {
        None
    }
}

pub struct GenericViseMod<S: ViseBridgeSpec> {
    inner: ViseBridgeMod,
    _spec: std::marker::PhantomData<S>,
}

impl<S: ViseBridgeSpec> NativeMod for GenericViseMod<S> {
    fn init(host: Host) -> Result<Self, String> {
        Ok(Self {
            inner: ViseBridgeMod::build(
                host,
                S::NAME,
                S::init_fn(),
                S::shutdown_fn(),
                S::SCRIPTS_SUBDIR,
                S::VFS_SUBDIR,
            ),
            _spec: std::marker::PhantomData,
        })
    }

    fn register(&self, _host: Host) -> Result<(), String> {
        self.inner.register_bridge();
        Ok(())
    }

    fn shutdown(&self) {
        self.inner.shutdown_bridge();
    }
}

pub use pengvin_mod;

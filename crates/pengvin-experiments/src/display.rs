mod relay;
use anyhow::{Context, Result};
use std::{
    os::{
        fd::AsFd,
        unix::net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
};
use wayland_client::{
    Connection, Dispatch, QueueHandle, delegate_noop,
    globals::{BindError, GlobalListContents, registry_queue_init},
    protocol::wl_registry,
};
use wayland_protocols::wp::security_context::v1::client::{
    wp_security_context_manager_v1::WpSecurityContextManagerV1,
    wp_security_context_v1::WpSecurityContextV1,
};

struct State;
impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
delegate_noop!(State: ignore WpSecurityContextManagerV1);
delegate_noop!(State: ignore WpSecurityContextV1);

pub struct Display {
    _directory: tempfile::TempDir,
    _lifetime: Option<UnixStream>,
    pub relay_socket: PathBuf,
    relay: tokio::task::JoinHandle<()>,
}
impl Display {
    pub fn open() -> Result<Self> {
        let session = |key| {
            std::env::var_os(key)
                .filter(|value| !value.is_empty())
                .context("Experiments need a Wayland session.")
        };
        let runtime = PathBuf::from(session("XDG_RUNTIME_DIR")?);
        let host = runtime.join(session("WAYLAND_DISPLAY")?);
        let stream = UnixStream::connect(&host)
            .context("PengVIn couldn't connect to the Wayland display.")?;
        Self::start(&runtime, host, stream)
            .context("PengVIn couldn't open an isolated Wayland display.")
    }

    fn start(runtime: &Path, host: PathBuf, stream: UnixStream) -> Result<Self> {
        let directory = tempfile::tempdir_in(runtime)?;
        let relay_socket = directory.path().join("display");
        let listener = tokio::net::UnixListener::bind(&relay_socket)?;
        let (upstream, guard) = Self::upstream(host, stream, directory.path())?;
        Ok(Self {
            relay: tokio::spawn(relay::serve(listener, upstream)),
            _directory: directory,
            _lifetime: guard,
            relay_socket,
        })
    }

    fn upstream(
        host: PathBuf,
        stream: UnixStream,
        directory: &Path,
    ) -> Result<(PathBuf, Option<UnixStream>)> {
        let conn = Connection::from_socket(stream)?;
        let (globals, queue) = registry_queue_init::<State>(&conn)?;
        let handle = queue.handle();
        let manager: WpSecurityContextManagerV1 = match globals.bind(&handle, 1..=1, ()) {
            Ok(manager) => manager,
            Err(BindError::NotPresent) => return Ok((host, None)),
            Err(error) => return Err(error.into()),
        };
        let upstream = directory.join("compositor");
        let listener = UnixListener::bind(&upstream)?;
        let (guard, close) = UnixStream::pair()?;
        let context = manager.create_listener(listener.as_fd(), close.as_fd(), &handle, ());
        context.set_sandbox_engine("dev.pengvin.PengVIn".into());
        context.set_app_id("dev.pengvin.PengVIn.Experiment".into());
        context.commit();
        context.destroy();
        manager.destroy();
        conn.roundtrip()?;
        Ok((upstream, Some(guard)))
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        self.relay.abort();
    }
}

//! One JSON request, then a reply and any subscribed events. Only the title thread runs commands.

mod observe;
mod script;

pub(crate) use observe::changed;
use std::collections::VecDeque;
use std::fs::{self, DirBuilder, Permissions};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Duration;

use anyhow::{Context, Result};
use pengvin_core::console::{
    Dispatch, Error, JobContext, Registry, Reply, Request, VERSION, plain,
};
use pengvin_core::console_overlay as overlay;
use pengvin_linux::clock::monotonic;
use pengvin_linux::thread::{self, Class};
use pengvin_win32::psm;
use serde_json::json;

const LIMIT: u64 = 16 * 1024;
const SCRIPT_TIMEOUT: Duration = Duration::from_secs(3600);
const WAIT: Duration = Duration::from_secs(5);

fn directory() -> PathBuf {
    pengvin_core::paths::state_home().join("console")
}

fn socket(dir: &Path) -> io::Result<PathBuf> {
    let meta = fs::symlink_metadata(dir)?;
    if !meta.is_dir() || meta.uid() != pengvin_linux::sys::euid() || meta.mode() & 0o077 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Expected a private console directory",
        ));
    }
    Ok(dir.join("commands.sock"))
}

fn bind(dir: &Path) -> io::Result<UnixListener> {
    match DirBuilder::new().mode(0o700).create(dir) {
        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(e),
        _ => {}
    }
    let path = socket(dir)?;
    // The launcher holds run.lock. An abrupt exit can leave a stale socket, never replace another file.
    if let Ok(meta) = fs::symlink_metadata(&path) {
        if !meta.file_type().is_socket() || meta.uid() != pengvin_linux::sys::euid() {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        match UnixStream::connect(&path) {
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => fs::remove_file(&path)?,
            _ => return Err(io::ErrorKind::AddrInUse.into()),
        }
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(path, Permissions::from_mode(0o600))?;
    Ok(listener)
}

type Answer = (Dispatch, Option<psm::ExitDeferral>);

#[derive(serde::Serialize, serde::Deserialize)]
struct Line {
    #[serde(flatten)]
    request: Request,
    // Same host and monotonic clock on both sides. Includes time in the listen backlog.
    deadline_ms: Option<u64>,
}

struct Pending {
    id: u64,
    request: Request,
    deadline: Duration,
    reply: mpsc::Sender<Answer>,
}

fn failure(code: &str, message: &str) -> Answer {
    (Dispatch::Now(Err(Error::new(code, message)).into()), None)
}

fn expired() -> Answer {
    failure("timeout", "The title did not take the command")
}

/// One outstanding request per client. Only the title takes a request, and
/// cancellation withdraws only that caller's still-pending entry.
#[derive(Default)]
struct Queue(Mutex<VecDeque<Pending>>);

impl Queue {
    fn enqueue(&self, request: Request, deadline: Duration) -> (u64, mpsc::Receiver<Answer>) {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        self.0.lock().unwrap().push_back(Pending {
            id,
            request,
            deadline,
            reply: tx,
        });
        (id, rx)
    }

    fn submit(&self, request: Request, deadline: Duration) -> Answer {
        let (id, rx) = self.enqueue(request, deadline);
        match rx.recv_timeout(deadline.saturating_sub(monotonic())) {
            Ok(answer) => answer,
            Err(_)
                if {
                    let mut queue = self.0.lock().unwrap();
                    let old = queue.len();
                    queue.retain(|item| item.id != id);
                    queue.len() != old
                } =>
            {
                expired()
            }
            // Already executing. Don't tell the caller a mutation was cancelled.
            Err(_) => rx
                .recv()
                .unwrap_or_else(|_| failure("closed", "The title closed")),
        }
    }

    fn poll(&self, registry: &Registry) -> bool {
        let Some(Pending {
            request,
            deadline,
            reply: tx,
            ..
        }) = self.0.try_lock().ok().and_then(|mut slot| slot.pop_front())
        else {
            return false;
        };
        if monotonic() >= deadline {
            let _ = tx.send(expired());
            return true;
        }
        let Some(guard) = psm::defer_exit() else {
            let _ = tx.send(failure("closed", "The title is closing"));
            return true;
        };
        let response = registry.begin(request, || ());
        // Waiting for another frame must never keep a closing title alive.
        let guard = matches!(response, Dispatch::Now(_)).then_some(guard);
        let _ = tx.send((response, guard));
        true
    }
}

struct Server {
    queue: Queue,
    registry: Registry,
    launch: AtomicBool,
    working: AtomicBool,
}
static SERVER: OnceLock<Server> = OnceLock::new();

pub fn enabled() -> bool {
    let dev = &crate::settings::get().dev;
    dev.console_socket
        || dev.console_overlay
        || dev.console_script.is_some()
        || !dev.console_binds.is_empty()
}

pub fn poll(ready: impl FnOnce() -> bool) {
    let Some(server) = SERVER.get() else { return };
    if !ready() {
        return;
    }
    if server.queue.poll(&server.registry) || server.working.load(Ordering::Acquire) {
        return;
    }
    let response = if server.launch.swap(false, Ordering::AcqRel) {
        let path = crate::settings::get().dev.console_script.as_ref().unwrap();
        Dispatch::Later(script::run(path.to_path_buf(), true))
    } else if let Some(line) = overlay::take_command() {
        let Some(request) = script::parse(&line) else {
            return;
        };
        server
            .registry
            .begin(request, || ())
    } else {
        return;
    };
    match response {
        Dispatch::Now(reply) => {
            if let Some(error) = &reply.error {
                tracing::warn!(?error, "console command failed");
            }
            overlay::reply(reply)
        }
        Dispatch::Watch(_) => {
            overlay::reply(Err(Error::new("stream_required", "Use watch from a terminal")).into())
        }
        Dispatch::Later(job) => {
            server.working.store(true, Ordering::Release);
            if let Err(e) = thread::spawn(Class::Background, "console job", 0, move || {
                let mut context = JobContext {
                    cancelled: &|| false,
                    until_flushed: None,
                };
                let reply: Reply = job(&mut context).into();
                if let Some(error) = &reply.error {
                    tracing::warn!(?error, "console command failed");
                }
                overlay::reply(reply);
                server.working.store(false, Ordering::Release);
            }) {
                server.working.store(false, Ordering::Release);
                tracing::warn!(%e,"could not start console job");
            }
        }
    }
}

pub fn start(mut registry: Registry) -> Result<()> {
    let dev = &crate::settings::get().dev;
    observe::register(&mut registry);
    script::register(&mut registry);
    let binds = script::bindings(&dev.console_binds)?;
    if dev.console_overlay || !binds.is_empty() {
        let reply = registry.dispatch(
            Request {
                version: VERSION,
                command: "list".into(),
                args: vec![],
            },
            || {},
        );
        overlay::install(
            reply.result.context("console description")?,
            dev.console_overlay,
            binds,
        );
    }
    let server = SERVER.get_or_init(|| Server {
        queue: Queue::default(),
        registry,
        launch: AtomicBool::new(dev.console_script.is_some()),
        working: AtomicBool::new(false),
    });
    if !dev.console_socket {
        return Ok(());
    }
    let listener = bind(&directory()).context("opening the command console")?;
    thread::spawn(Class::Background, "command console", 0, move || {
        let clients = Arc::new(());
        for stream in listener.incoming() {
            match stream {
                Ok(mut stream) => {
                    if Arc::strong_count(&clients) > 12 {
                        let reply: Reply =
                            Err(Error::new("busy", "Too many console clients")).into();
                        let _ = writeln!(stream, "{}", json!(reply));
                        continue;
                    }
                    let client = Arc::clone(&clients);
                    let _ = thread::spawn(Class::Background, "console client", 0, move || {
                        let _client = client;
                        let _ = serve(stream, |request, deadline| {
                            server.queue.submit(request, deadline)
                        });
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    tracing::warn!(%e,"command console closed");
                    break;
                }
            }
        }
    })?;
    Ok(())
}

fn serve(
    mut stream: UnixStream,
    submit: impl FnOnce(Request, Duration) -> Answer,
) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut line = Vec::new();
    BufReader::new((&stream).take(LIMIT + 1)).read_until(b'\n', &mut line)?;
    let (response, _guard) = if line.len() as u64 > LIMIT || !line.ends_with(b"\n") {
        failure(
            "invalid_request",
            "Expected one JSON line of at most 16 KiB",
        )
    } else {
        match serde_json::from_slice(&line) {
            Ok(Line {
                request,
                deadline_ms,
            }) => {
                let now = monotonic();
                let limit = now + WAIT;
                let deadline = deadline_ms
                    .map(Duration::from_millis)
                    .unwrap_or(limit)
                    .min(limit);
                if deadline <= now {
                    expired()
                } else {
                    submit(request, deadline)
                }
            }
            Err(e) => failure("invalid_request", &e.to_string()),
        }
    };
    use std::os::fd::AsRawFd;
    let fd = stream.as_raw_fd();
    let mut write = |reply: Reply| {
        writeln!(stream, "{}", serde_json::to_string(&reply)?)?;
        stream.flush()
    };
    match response {
        Dispatch::Now(reply) => write(reply),
        Dispatch::Later(job) => {
            let until = monotonic() + SCRIPT_TIMEOUT - WAIT * 3;
            let cancelled = || {
                let mut state = libc::pollfd {
                    fd,
                    events: 0,
                    revents: 0,
                };
                // SAFETY: the stream remains open and state describes one pollfd.
                monotonic() >= until
                    || (unsafe { libc::poll(&mut state, 1, 0) } > 0
                        && state.revents & (libc::POLLHUP | libc::POLLERR) != 0)
            };
            let mut context = JobContext {
                cancelled: &cancelled,
                until_flushed: None,
            };
            write(job(&mut context).into())
        }
        Dispatch::Watch(mut next) => {
            write(Ok(json!({"subscribed":true})).into())?;
            loop {
                match next(WAIT) {
                    Ok(event) => {
                        write(Ok(event.unwrap_or_else(|| json!({"event":"heartbeat"}))).into())?
                    }
                    Err(error) => return write(Err(error).into()),
                }
            }
        }
    }
}

#[derive(clap::Args)]
pub struct Args {
    /// Print one JSON reply per command.
    #[arg(long)]
    json: bool,
    /// Command and arguments, such as set display.ray_tracing=off.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    words: Vec<String>,
}

fn send(dir: &Path, request: Request, json: bool, out: &mut impl Write) -> Result<bool> {
    let mut stream = UnixStream::connect(socket(dir)?)?;
    let wait = match request.command.as_str() {
        "frames.measure" | "measure" => WAIT * 3 + Duration::from_secs(300),
        "console.exec" | "exec" => SCRIPT_TIMEOUT,
        _ => WAIT * 3,
    };
    stream.set_read_timeout(Some(wait))?;
    stream.set_write_timeout(Some(WAIT))?;
    let line = serde_json::to_string(&Line {
        request,
        deadline_ms: Some((monotonic() + WAIT).as_millis() as u64),
    })?;
    anyhow::ensure!(line.len() < LIMIT as usize, "Command too long");
    writeln!(stream, "{line}")?;
    let mut reader = BufReader::new(stream);
    let mut watching = false;
    loop {
        let mut response = String::new();
        (&mut reader).take(1024 * 1024).read_line(&mut response)?;
        if watching && response.is_empty() {
            return Ok(true);
        }
        anyhow::ensure!(response.ends_with('\n'), "Incomplete response");
        let reply: Reply = serde_json::from_str(&response)?;
        anyhow::ensure!(reply.version == VERSION, "Unsupported reply version");
        watching |= reply
            .result
            .as_ref()
            .is_some_and(|v| v["subscribed"] == true);
        print_reply(&reply, json, out)?;
        if !watching || !reply.ok {
            return Ok(reply.ok);
        }
    }
}

fn print_reply(reply: &Reply, json: bool, out: &mut impl Write) -> io::Result<()> {
    if json {
        writeln!(out, "{}", serde_json::to_string(reply)?)?;
    } else if let Some(error) = &reply.error {
        writeln!(out, "{}: {}", error.code, error.message)?;
    } else if let Some(result) = &reply.result {
        plain(out, result)?;
    }
    out.flush()
}

fn execute(
    dir: &Path,
    mut words: Vec<String>,
    json: bool,
    out: &mut impl Write,
) -> io::Result<bool> {
    let json = json || words.iter().any(|word| word == "--json");
    words.retain(|word| word != "--json");
    if words.is_empty() {
        return Ok(true);
    }
    let command = words.remove(0);
    if matches!(command.as_str(), "exec" | "console.exec") && words.len() == 1 {
        words[0] = std::path::absolute(&words[0])?
            .to_string_lossy()
            .into_owned();
    }
    match send(
        dir,
        Request {
            version: VERSION,
            command,
            args: words,
        },
        json,
        out,
    ) {
        Ok(ok) => Ok(ok),
        Err(e) => {
            let absent = e.downcast_ref::<io::Error>().is_some_and(|e| {
                matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused)
            });
            let message = if absent {
                "No running title has its console on. Start one with: pengvin run --set dev.console_socket=true".to_owned()
            } else {
                format!("Cannot reach the title's console: {e}")
            };
            print_reply(
                &Err(Error::new("transport", message)).into(),
                json,
                out,
            )?;
            Ok(false)
        }
    }
}

pub fn client(args: Args) -> Result<ExitCode> {
    let dir = directory();
    let mut out = io::stdout().lock();
    let mut ok = true;
    if args.words.is_empty() {
        // A person at a terminal gets a prompt; a pipe or a file gets replies alone.
        let prompt = io::stdin().is_terminal() && io::stdout().is_terminal();
        if prompt {
            writeln!(out, "help lists commands. exit or Ctrl+D leaves; quit closes the title.")?;
        }
        let mut lines = io::stdin().lock().lines();
        loop {
            if prompt {
                write!(out, "> ")?;
                out.flush()?;
            }
            let Some(line) = lines.next() else { break };
            let words: Vec<String> = line?.split_whitespace().map(str::to_owned).collect();
            if prompt && words.len() == 1 && words[0] == "exit" {
                break;
            }
            ok &= execute(&dir, words, args.json, &mut out)?;
        }
    } else {
        ok = execute(&dir, args.words, args.json, &mut out)?;
    }
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

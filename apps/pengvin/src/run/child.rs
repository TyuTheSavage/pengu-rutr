use std::fs::File;
use std::io::{PipeReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::logging;
use serde::Serialize;

use super::channel::{self, Message};
use super::failure::{At, Failure};
use super::report::{Event, Reporter};
use super::spec::{Prepared, Spec};

static CHILD: AtomicI32 = AtomicI32::new(0);
static STOPPED: AtomicBool = AtomicBool::new(false);
static SIGNALLED: AtomicBool = AtomicBool::new(false);
static STOPS: AtomicI32 = AtomicI32::new(0);
static WATCHES: AtomicUsize = AtomicUsize::new(0);
const WATCHED: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];
const MAX_LOG_LINE: usize = 1 << 20;

/// Writes the title's output to the run log a line at a time with the colour codes removed,
/// so a code cut by the end of one read is not left half in the file.
struct PlainLog<W: Write> {
    out: W,
    pending: Vec<u8>,
    /// A line longer than this is written before it ends.
    limit: usize,
}

impl<W: Write> PlainLog<W> {
    fn new(out: W) -> Self {
        Self { out, pending: Vec::new(), limit: MAX_LOG_LINE }
    }

    fn write(&mut self, chunk: &[u8]) {
        self.pending.extend_from_slice(chunk);
        let end = self.pending.iter().rposition(|&byte| byte == b'\n').map_or(0, |at| at + 1);
        let end = if end == 0 && self.pending.len() > self.limit {
            self.pending.len()
        } else {
            end
        };
        let _ = self.out.write_all(&logging::without_codes(&self.pending[..end]));
        self.pending.drain(..end);
    }

    fn finish(mut self) -> W {
        let _ = self.out.write_all(&logging::without_codes(&self.pending));
        self.out
    }
}

pub fn stop() {
    STOPPED.store(true, Ordering::SeqCst);
    let again = STOPS.fetch_add(1, Ordering::SeqCst) > 0;
    let child = CHILD.load(Ordering::SeqCst);
    if child > 0 {
        unsafe { libc::kill(-child, if again { libc::SIGKILL } else { libc::SIGTERM }) };
    }
}

extern "C" fn on_signal(_: libc::c_int) {
    SIGNALLED.store(true, Ordering::SeqCst);
    stop();
}

fn handle(handler: libc::sighandler_t) {
    for signal in WATCHED {
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler;
            action.sa_flags = libc::SA_RESTART;
            libc::sigaction(signal, &action, std::ptr::null_mut());
        }
    }
}

pub struct Watch(());

pub fn watch() -> Watch {
    // Only the outermost watch resets the stop state and installs the handlers. A nested watch
    // (for example the one a session takes after the GUI already watches) must keep a pending
    // cancel, so a click between showing the Cancel affordance and starting the work still stops it.
    if WATCHES.fetch_add(1, Ordering::SeqCst) == 0 {
        STOPPED.store(false, Ordering::SeqCst);
        SIGNALLED.store(false, Ordering::SeqCst);
        STOPS.store(0, Ordering::SeqCst);
        handle(on_signal as extern "C" fn(libc::c_int) as usize);
    }
    Watch(())
}

impl Drop for Watch {
    fn drop(&mut self) {
        if WATCHES.fetch_sub(1, Ordering::SeqCst) == 1 {
            handle(libc::SIG_DFL);
        }
    }
}

pub fn stopped() -> bool {
    STOPPED.load(Ordering::SeqCst)
}

pub fn signalled() -> bool {
    SIGNALLED.load(Ordering::SeqCst)
}

pub struct Tracked(());

pub fn track(group: i32) -> Tracked {
    CHILD.store(group, Ordering::SeqCst);
    // A cancel that arrived between the caller's `stopped()` check and this store saw CHILD == 0,
    // so recheck it here: an unsupervised child must not outlive a click the user already made.
    if stopped() {
        unsafe { libc::kill(-group, libc::SIGTERM) };
    }
    Tracked(())
}

impl Drop for Tracked {
    fn drop(&mut self) {
        CHILD.store(0, Ordering::SeqCst);
    }
}

struct Held(libc::sigset_t);

impl Held {
    fn signals() -> Self {
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            let mut old: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            for signal in WATCHED {
                libc::sigaddset(&mut set, signal);
            }
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
            Self(old)
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, std::ptr::null_mut()) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Code(i32),
    Signal(i32),
}

impl Exit {
    pub fn code(self) -> i32 {
        match self {
            Self::Code(code) => code,
            Self::Signal(signal) => 128 + signal,
        }
    }
}

impl From<Exit> for ExitCode {
    fn from(exit: Exit) -> Self {
        ExitCode::from(u8::try_from(exit.code()).unwrap_or(u8::MAX))
    }
}

pub struct Ran {
    pub exit: Exit,
    pub said: Vec<Message>,
    pub stop: Option<Stop>,
    pub transport_errors: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    Cancelled,
    StartupTimeout,
    WarmupTimeout,
    Timeout,
}

pub(crate) type Listener<'a> = dyn Fn(&Message, u64) + Sync + 'a;

pub(crate) struct Supervision<'a> {
    pub spawned: &'a dyn Fn(i32),
    pub heard: &'a Listener<'a>,
    pub stop: &'a dyn Fn() -> Option<Stop>,
}

struct ChildPipe<'a> {
    input: PipeReader,
    ended: &'a PipeReader,
    remaining: Option<usize>,
}

impl<'a> ChildPipe<'a> {
    fn new(input: PipeReader, ended: &'a PipeReader) -> Self {
        Self { input, ended, remaining: None }
    }
}

impl Read for ChildPipe<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        if self.remaining.is_none() {
            let mut fds = [&self.input, self.ended].map(|pipe| libc::pollfd {
                fd: pipe.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            if unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) } < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if fds[1].revents == 0 {
                return self.input.read(buffer);
            }
            self.remaining = Some(rustix::io::ioctl_fionread(&self.input)? as usize);
        }
        let left = self.remaining.as_mut().unwrap();
        let len = buffer.len().min(*left);
        if len == 0 {
            return Ok(0);
        }
        let n = self.input.read(&mut buffer[..len])?;
        *left -= n;
        Ok(n)
    }
}

pub fn run<H: Serialize>(
    spec: &Spec<H>,
    reporter: &Reporter,
    log: Option<&File>,
) -> Result<Option<Ran>, Failure> {
    watched(spec, reporter, log, &|_| {})
}

pub fn watched<H: Serialize>(
    spec: &Spec<H>,
    reporter: &Reporter,
    log: Option<&File>,
    spawned: &dyn Fn(i32),
) -> Result<Option<Ran>, Failure> {
    watched_with_messages(spec, reporter, log, spawned, &|_, _| {})
}

pub(crate) fn watched_with_messages<H: Serialize>(
    spec: &Spec<H>,
    reporter: &Reporter,
    log: Option<&File>,
    spawned: &dyn Fn(i32),
    heard: &Listener<'_>,
) -> Result<Option<Ran>, Failure> {
    supervise(spec, reporter, log, spawned, heard, None)
}

pub(crate) fn supervised<H: Serialize>(
    spec: &Spec<H>,
    reporter: &Reporter,
    log: Option<&File>,
    supervision: Supervision<'_>,
) -> Result<Option<Ran>, Failure> {
    supervise(
        spec,
        reporter,
        log,
        supervision.spawned,
        supervision.heard,
        Some(supervision.stop),
    )
}

pub(super) fn supervise<H: Serialize>(
    spec: &Spec<H>,
    reporter: &Reporter,
    log: Option<&File>,
    spawned: &dyn Fn(i32),
    heard_message: &Listener<'_>,
    stop: Option<&dyn Fn() -> Option<Stop>>,
) -> Result<Option<Ran>, Failure> {
    let Prepared {
        mut command,
        files,
        note,
        channel,
    } = spec.prepare()?;
    if let Some(note) = note {
        reporter.note(note);
    }
    let (output, sink) = std::io::pipe().at("a pipe")?;
    let (ended, live) = std::io::pipe().at("child exit notification")?;
    command.stdout(sink.try_clone().at("a pipe")?).stderr(sink);
    let held = stop.is_none().then(Held::signals);
    if stopped() {
        return Ok(None);
    }
    if let Some(held) = &held {
        let original_mask = held.0;
        // The parent blocks stop signals until CHILD is set. The child needs its original mask at exec.
        // SAFETY: sigprocmask is async-signal-safe and the mask is owned by this closure.
        unsafe {
            command.pre_exec(move || {
                if libc::sigprocmask(libc::SIG_SETMASK, &original_mask, std::ptr::null_mut()) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    let mut child = command.spawn().at(format_args!(
        "starting {}",
        command.get_program().to_string_lossy()
    ))?;
    let pid = child.id() as i32;
    // A supervised run has its own watch handling the stop, so the signal handler must not kill it twice.
    let tracked = stop.is_none().then(|| track(pid));
    spawned(pid);
    drop(held);
    drop(command);
    drop(files);
    let listened = channel.map(|(reader, writer)| {
        drop(writer);
        reader
    });
    let mut said = Vec::new();
    let mut transport_errors = 0;
    let waited = std::thread::scope(|scope| {
        let notify = live;
        let mut output = ChildPipe::new(output, &ended);
        let mut log = log.and_then(|file| file.try_clone().ok()).map(PlainLog::new);
        scope.spawn(move || {
            let mut chunk = [0u8; 16384];
            loop {
                match output.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(read) => {
                        if let Some(log) = &mut log {
                            log.write(&chunk[..read]);
                        }
                        reporter.output(&chunk[..read]);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            if let Some(log) = log {
                log.finish();
            }
        });
        let heard = listened.map(|reader| {
            let reader = ChildPipe::new(reader, &ended);
            scope.spawn(move || {
                let mut heard = Vec::new();
                let lost = channel::listen(reader, |message, lost| {
                    heard_message(&message, lost);
                    match message {
                        Message::Readings { data } => {
                            super::emit(pengvin_core::measurement::Event::Readings { data })
                        }
                        Message::Progress(progress) => reporter.event(Event::Shaders(progress)),
                        Message::BenchmarkRun { .. } | Message::Performance { .. } | Message::Round(_) => {}
                        other => heard.push(other),
                    }
                });
                (heard, lost)
            })
        });
        let waited = if let Some(stop) = stop {
            let stop = watch_group(pid, stop);
            // Kill before reaping the leader so its group ID cannot have been reused.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            let status = child.wait();
            stop.and_then(|stop| status.map(|status| (status, stop)))
        } else {
            let status = child.wait();
            drop(tracked);
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            status.map(|status| (status, None))
        };
        drop(notify);
        if let Some(heard) = heard {
            (said, transport_errors) = heard.join().unwrap_or_else(|_| (Vec::new(), 1));
        }
        waited
    });
    let (status, stop) = waited.at("waiting for the child")?;
    // The launcher copies only the last 300 lines. Keep the build with the failure,
    // even if the child died partway through its last line.
    if !status.success()
        && let Some(mut log) = log
    {
        let _ = writeln!(log);
        reporter.output(b"\n");
        reporter.log_build(log);
    }
    let exit = match (status.code(), status.signal()) {
        (Some(code), _) => Exit::Code(code),
        (None, signal) => Exit::Signal(signal.unwrap_or(libc::SIGKILL)),
    };
    Ok(Some(Ran {
        exit,
        said,
        stop,
        transport_errors,
    }))
}

fn watch_group(pid: i32, stop: &dyn Fn() -> Option<Stop>) -> std::io::Result<Option<Stop>> {
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let pidfd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
    let mut poll = libc::pollfd {
        fd: pidfd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let mut stopping = None;
    loop {
        let ready = unsafe { libc::poll(&mut poll, 1, 50) };
        if ready > 0 {
            return Ok(stopping.map(|(reason, _)| reason));
        }
        if ready < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(error);
            }
        }
        if let Some((reason, deadline)) = stopping {
            if Instant::now() >= deadline {
                return Ok(Some(reason));
            }
        } else if let Some(reason) = stop() {
            unsafe { libc::kill(-pid, libc::SIGTERM) };
            let grace = pengvin_win32::psm::EXIT_DEADLINE + Duration::from_millis(250);
            stopping = Some((reason, Instant::now() + grace));
        }
    }
}
